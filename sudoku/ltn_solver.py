"""Solucionador LTN para Sudoku 4x4 (raciocínio por diferenciação).

Biblioteca: **LTNtorch** (PyPI ``LTNtorch``, importada como ``ltn``; testado
com 1.0.2). Atenção: o pacote PyPI ``ltn`` é a versão *TensorFlow* do LTN e
não serve aqui.

O ENUNCIADO escreve R1 com uma API ilustrativa (``ltn.Exists``, ``ltn.And``,
``ltn.eq`` como funções de módulo) que **não existe** no LTNtorch. Aqui a
mesma fórmula é escrita com os objetos reais da biblioteca — ``ltn.Variable``,
``ltn.Predicate``, ``ltn.Connective`` e ``ltn.Quantifier`` — preservando a
estrutura lógica, termo a termo:

    at_least = Exists(k, x(r,c,k))
    neq      = Not(eq(k1, k2))
    both     = And(x(r,c,k1), x(r,c,k2))
    at_most  = Forall(k1, Forall(k2, Implies(neq, Not(both))))
    R1       = Forall(r, Forall(c, And(at_least, at_most)))

Semântica fuzzy (operadores padrão do LTN, Badreddine et al., 2022):

* Not      : 1 - a                                (NotStandard)
* And      : a·b                                  (AndProd, produto)
* Implies  : 1 - a + a·b                          (ImpliesReichenbach)
* Forall   : 1 - (mean (1-a)^p_f)^(1/p_f), p_f=4  (AggregPMeanError)
* Exists   : (mean a^p_e)^(1/p_e),         p_e=2  (AggregPMean)
* SatAgg   : AggregPMeanError(p=2) sobre R1..R4

Por que médias generalizadas e não min/max: são suaves e dão gradiente a
todos os elementos. Por que p_f = 4 e p_e = 2: escolha EMPÍRICA, feita nos
4 tabuleiros satisfatíveis de ``data/sample_boards.csv``, 4 sementes cada.
Com p_f = 2 (média quadrática) uma violação isolada custa pouco e o gradiente
estaciona num ótimo local em que uma célula com pista acumula dois valores
(a pista e o valor que falta na linha) — 0/16 execuções resolvidas. Com
p_f ≥ 5 o Forall se aproxima do mínimo e o gradiente se concentra no pior
elemento — taxa cai. p_f ∈ {3, 4} resolveu 16/16.

Consequência importante: com p_e finito, um tabuleiro booleano válido NÃO
tem grau de verdade 1 — o Exists de um vetor one-hot de 4 posições vale
4^(-1/p_e) = 0,5 para p_e = 2. Por isso a satisfatibilidade fuzzy não serve
como critério de sucesso; ``solve`` valida a solução discreta contra a KB.

``eq`` é um predicado *crisp* (1 se os índices são iguais, 0 caso contrário):
não é aprendido, apenas codifica a condição k1 ≠ k2 da KB. Pares com
k1 = k2 tornam a implicação vacuamente verdadeira (valor 1).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import ltn
import numpy as np
import torch

from .kb import N, build_kb, validate_board

# ---------------------------------------------------------------------------
# Operadores fuzzy (API real do LTNtorch 1.0.x)
# ---------------------------------------------------------------------------
P_FORALL = 4
P_EXISTS = 2
P_SATAGG = 2


@dataclass(frozen=True)
class FuzzyOps:
    """Conectivos e quantificadores LTN com expoentes p configuráveis."""
    p_forall: float = P_FORALL
    p_exists: float = P_EXISTS
    p_satagg: float = P_SATAGG

    def __post_init__(self):
        for name in ("p_forall", "p_exists", "p_satagg"):
            if not getattr(self, name) >= 1:
                raise ValueError(f"{name} deve ser >= 1")
        set_ = object.__setattr__
        set_(self, "Not", ltn.Connective(ltn.fuzzy_ops.NotStandard()))
        set_(self, "And", ltn.Connective(ltn.fuzzy_ops.AndProd()))
        set_(self, "Implies", ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach()))
        set_(self, "Forall", ltn.Quantifier(
            ltn.fuzzy_ops.AggregPMeanError(p=self.p_forall), quantifier="f"))
        set_(self, "Exists", ltn.Quantifier(
            ltn.fuzzy_ops.AggregPMean(p=self.p_exists), quantifier="e"))
        set_(self, "SatAgg", ltn.fuzzy_ops.SatAgg(
            ltn.fuzzy_ops.AggregPMeanError(p=self.p_satagg)))


DEFAULT_OPS = FuzzyOps()

# Igualdade crisp entre índices (predicado não-treinável).
eq = ltn.Predicate(func=lambda a, b: (a == b).all(dim=-1).float())


class LTNSudoku(torch.nn.Module):
    """64 graus de verdade parametrizados por logits: x = sigmoid(x_tensor)."""

    def __init__(self):
        super().__init__()
        # Criado em ltn.device: o LTNtorch move todas as Variables para lá
        # (CUDA, se disponível), e os índices precisam estar no mesmo device.
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N, device=ltn.device))

    def _idx(self, t):
        return t.long().to(self.x_tensor.device)

    def x(self, r, c, k):
        """Grounding de x(r,c,k); r, c, k chegam como tensores (n,1) 0-indexados."""
        return torch.sigmoid(self.x_tensor[self._idx(r), self._idx(c), self._idx(k)]).squeeze(-1)

    def x_block(self, b, dr, dc, k):
        """x visto por bloco: (b, dr, dc, k) com b em 0..3 (row-major)."""
        xb = (self.x_tensor
              .reshape(2, 2, 2, 2, N)        # (br, dr, bc, dc, k)
              .permute(0, 2, 1, 3, 4)        # (br, bc, dr, dc, k)
              .reshape(4, 2, 2, N))          # (b = 2*br + bc, dr, dc, k)
        return torch.sigmoid(xb[self._idx(b), self._idx(dr), self._idx(dc), self._idx(k)]).squeeze(-1)


# ---------------------------------------------------------------------------
# Variáveis do domínio
# ---------------------------------------------------------------------------
def make_variables(device=None) -> Dict[str, ltn.Variable]:
    """Variáveis LTN usadas por R1..R4 (índices 0-indexados como float)."""
    dev = device if device is not None else ltn.device
    idx4 = torch.arange(N, dtype=torch.float32, device=dev)
    idx2 = torch.arange(2, dtype=torch.float32, device=dev)
    v = {name: ltn.Variable(name, idx4) for name in
         ("r", "c", "k", "b", "k1", "k2", "c1", "c2", "r1", "r2")}
    v.update({name: ltn.Variable(name, idx2) for name in
              ("dr", "dc", "dr1", "dc1", "dr2", "dc2")})
    return v


# ---------------------------------------------------------------------------
# Regras
# ---------------------------------------------------------------------------
def compute_R1(x_fn, r, c, k, k1, k2, ops: FuzzyOps = DEFAULT_OPS) -> ltn.LTNObject:
    """R1: cada célula tem exatamente um número (estrutura do ENUNCIADO)."""
    at_least = ops.Exists(k, x_fn(r, c, k))
    neq = ops.Not(eq(k1, k2))
    both = ops.And(x_fn(r, c, k1), x_fn(r, c, k2))
    at_most = ops.Forall(k1, ops.Forall(k2, ops.Implies(neq, ops.Not(both))))
    return ops.Forall(r, ops.Forall(c, ops.And(at_least, at_most)))


def compute_R2(x_fn, r, c, k, c1, c2, ops: FuzzyOps = DEFAULT_OPS) -> ltn.LTNObject:
    """R2: para toda linha r e número k, k aparece em exatamente uma coluna."""
    at_least = ops.Exists(c, x_fn(r, c, k))
    neq = ops.Not(eq(c1, c2))
    both = ops.And(x_fn(r, c1, k), x_fn(r, c2, k))
    at_most = ops.Forall(c1, ops.Forall(c2, ops.Implies(neq, ops.Not(both))))
    return ops.Forall(r, ops.Forall(k, ops.And(at_least, at_most)))


def compute_R3(x_fn, r, c, k, r1, r2, ops: FuzzyOps = DEFAULT_OPS) -> ltn.LTNObject:
    """R3: para toda coluna c e número k, k aparece em exatamente uma linha."""
    at_least = ops.Exists(r, x_fn(r, c, k))
    neq = ops.Not(eq(r1, r2))
    both = ops.And(x_fn(r1, c, k), x_fn(r2, c, k))
    at_most = ops.Forall(r1, ops.Forall(r2, ops.Implies(neq, ops.Not(both))))
    return ops.Forall(c, ops.Forall(k, ops.And(at_least, at_most)))


def compute_R4(x_fn_block, b, k, dr, dc, dr1, dc1, dr2, dc2, ops: FuzzyOps = DEFAULT_OPS) -> ltn.LTNObject:
    """R4: para todo bloco b e número k, k aparece em exatamente uma célula do bloco.

    Uma célula do bloco é o par (dr, dc); duas células são distintas sse
    ¬(dr1 = dr2 ∧ dc1 = dc2).
    """
    at_least = ops.Exists([dr, dc], x_fn_block(b, dr, dc, k))
    neq = ops.Not(ops.And(eq(dr1, dr2), eq(dc1, dc2)))
    both = ops.And(x_fn_block(b, dr1, dc1, k), x_fn_block(b, dr2, dc2, k))
    at_most = ops.Forall([dr1, dc1, dr2, dc2], ops.Implies(neq, ops.Not(both)))
    return ops.Forall(b, ops.Forall(k, ops.And(at_least, at_most)))


def compute_rules(model: LTNSudoku, variables: Optional[Dict] = None,
                  ops: FuzzyOps = DEFAULT_OPS) -> Dict[str, torch.Tensor]:
    """Graus de verdade (escalares) de R1..R4 para o estado atual do modelo."""
    v = variables if variables is not None else make_variables(model.x_tensor.device)
    # LTNtorch exige uma função "pura" (types.LambdaType); métodos ligados
    # são rejeitados, por isso o lambda.
    x = ltn.Predicate(func=lambda r, c, k: model.x(r, c, k))
    xb = ltn.Predicate(func=lambda b, dr, dc, k: model.x_block(b, dr, dc, k))
    return {
        "R1": compute_R1(x, v["r"], v["c"], v["k"], v["k1"], v["k2"], ops).value,
        "R2": compute_R2(x, v["r"], v["c"], v["k"], v["c1"], v["c2"], ops).value,
        "R3": compute_R3(x, v["r"], v["c"], v["k"], v["r1"], v["r2"], ops).value,
        "R4": compute_R4(xb, v["b"], v["k"], v["dr"], v["dc"],
                         v["dr1"], v["dc1"], v["dr2"], v["dc2"], ops).value,
    }


# ---------------------------------------------------------------------------
# Perda
# ---------------------------------------------------------------------------
def prefilled_mask(board, device=None) -> torch.Tensor:
    mask = torch.zeros(N, N, N, device=device)
    for r in range(N):
        for c in range(N):
            k = board[r][c]
            if k > 0:
                mask[r, c, k - 1] = 1.0
    return mask


def prefilled_loss(x_tensor, board):
    """L_prefilled = Σ_{pistas} (1 - σ(x[r,c,k*]))²."""
    mask = prefilled_mask(board, device=x_tensor.device)
    probs = torch.sigmoid(x_tensor)
    return ((1.0 - probs) * mask).pow(2).sum()


def ltn_loss(model, board, lambda_prefilled=10.0, variables=None, return_parts=False,
             ops: FuzzyOps = DEFAULT_OPS):
    """L = (1 - SatAgg(R1,R2,R3,R4)) + lambda * prefilled_loss.

    Com ``return_parts=True`` retorna (loss, sat, {R1..R4}, l_pre) para logging.
    """
    rules = compute_rules(model, variables, ops)
    sat = ops.SatAgg(rules["R1"], rules["R2"], rules["R3"], rules["R4"])
    l_pre = prefilled_loss(model.x_tensor, board)
    loss = (1.0 - sat) + lambda_prefilled * l_pre
    if return_parts:
        return loss, sat, rules, l_pre
    return loss


# ---------------------------------------------------------------------------
# Treino e extração
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_solution(model, board):
    """argmax_k sigmoid(x_tensor[r,c,k]) + 1; células com pista são preservadas."""
    validate_board(board)
    with torch.no_grad():
        pred = torch.sigmoid(model.x_tensor).argmax(dim=-1).cpu() + 1
    return [[int(board[r][c]) if board[r][c] != 0 else int(pred[r, c])
             for c in range(N)] for r in range(N)]


def raw_argmax(model):
    """argmax sem sobrescrever pistas (para auditar se o LTN as aprendeu)."""
    with torch.no_grad():
        return (torch.sigmoid(model.x_tensor).argmax(dim=-1).cpu() + 1).tolist()


def _count_violations(board, clauses) -> int:
    """Nº de cláusulas violadas por um tabuleiro COMPLETO (sem zeros).

    Num tabuleiro completo, x_{r,c,k} é verdadeiro sse board[r-1][c-1] == k.
    """
    def lit_true(lit):
        r, c, k, sign = lit
        return (board[r - 1][c - 1] == k) == (sign == +1)
    return sum(1 for cl in clauses if not any(lit_true(l) for l in cl))


def solve(board, max_iter=2000, lr=5e-2, lambda_prefilled=10.0, seed=0,
          init_std=0.1, check_every=10, early_stop=True, log_every=50,
          p_forall=P_FORALL, p_exists=P_EXISTS, p_satagg=P_SATAGG) -> dict:
    """Treina os 64 logits com Adam minimizando ``ltn_loss``.

    A cada ``check_every`` iterações a solução discreta é extraída e
    verificada contra a KB proposicional completa (R1..R5). Essa verificação
    é a única base para ``converged``: satisfatibilidade fuzzy alta não
    implica tabuleiro válido.

    Retorna dict com:
      board        tabuleiro extraído (pistas preservadas)
      sat          SatAgg(R1..R4) final (float)
      rules        graus de verdade finais de R1..R4
      iters        iterações executadas
      converged    True sse o tabuleiro extraído satisfaz todas as cláusulas
      n_viol       nº de cláusulas R1..R5 violadas pelo tabuleiro extraído
      clues_learned  True se o argmax cru (sem sobrescrita) já respeita as pistas
      loss         perda final
      trace        lista de dicts {iter, loss, sat, R1..R4, l_prefilled, n_viol},
                   registrada nas iterações de verificação múltiplas de log_every,
                   na primeira solução válida e na última iteração
      model        o LTNSudoku treinado (não serializável; para inspeção)
    """
    validate_board(board)
    if max_iter < 1:
        raise ValueError("max_iter deve ser >= 1")
    set_seed(seed)
    ops = FuzzyOps(p_forall, p_exists, p_satagg)
    clauses = build_kb(board)

    model = LTNSudoku()
    # Inicialização aleatória pequena (reprodutível pela semente): com zeros,
    # as 4 opções de uma célula vazia são simétricas e a semente seria inócua.
    with torch.no_grad():
        model.x_tensor.normal_(0.0, init_std)

    variables = make_variables(model.x_tensor.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    trace: List[dict] = []
    n_viol = None
    it = 0

    for it in range(1, max_iter + 1):
        opt.zero_grad()
        loss, sat, rules, l_pre = ltn_loss(model, board, lambda_prefilled,
                                           variables, return_parts=True, ops=ops)
        loss.backward()
        opt.step()

        check = (it % check_every == 0) or it == max_iter
        if check:
            n_viol = _count_violations(extract_solution(model, board), clauses)
        if check and (it % log_every == 0 or n_viol == 0 or it == max_iter):
            trace.append({"iter": it, "loss": loss.item(), "sat": sat.item(),
                          **{k: v.item() for k, v in rules.items()},
                          "l_prefilled": l_pre.item(), "n_viol": n_viol})
        if early_stop and check and n_viol == 0:
            break

    # Métricas finais no estado final dos parâmetros.
    with torch.no_grad():
        loss, sat, rules, l_pre = ltn_loss(model, board, lambda_prefilled,
                                           variables, return_parts=True, ops=ops)
    final = extract_solution(model, board)
    n_viol = _count_violations(final, clauses)
    raw = raw_argmax(model)
    clues_learned = all(raw[r][c] == board[r][c] for r in range(N) for c in range(N)
                        if board[r][c] != 0)
    return {"board": final, "sat": float(sat),
            "rules": {k: float(v) for k, v in rules.items()},
            "loss": float(loss), "iters": it, "converged": n_viol == 0,
            "n_viol": n_viol, "clues_learned": clues_learned, "trace": trace,
            "model": model}
