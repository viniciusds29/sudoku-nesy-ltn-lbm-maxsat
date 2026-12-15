"""Logical Boltzmann Machine (LBM) para Sudoku 4x4 — raciocínio por amostragem.

Modelo
------
Estado: x ∈ {0,1}^64, ``x[v]`` com ``v = var_index(r,c,k) - 1`` (a mesma
numeração DIMACS da KB; ``v = 4*cell + (k-1)``, ``cell = 4*(r-1) + (c-1)``).
Qualquer x ∈ {0,1}^64 é um estado válido do modelo — inclusive os que
violam R1 (célula vazia / com dois valores). É isso que permite à energia
"enxergar" as violações.

Penalidade de uma cláusula (ENUNCIADO, seção 5)::

    φ_i(x) = Π_{ℓ ∈ C_i} (1 − val_x(ℓ)),   val_x(x_v) = x_v,  val_x(¬x_v) = 1 − x_v

Auditoria da semântica CNF: uma cláusula é satisfeita sse ALGUM literal é
verdadeiro. No produto, basta um literal com val = 1 para zerar φ_i; e φ_i = 1
sse TODOS os literais são falsos. Logo, para x binário, φ_i(x) = 1 se a
cláusula é violada e 0 se é satisfeita (nunca penaliza cláusula satisfeita).
A forma "soma das falsidades dos literais" Σ_ℓ(1 − val(ℓ)) NÃO tem essa
propriedade (penalizaria uma cláusula satisfeita por 1 literal e falsa nos
outros); ela não é a do enunciado e não é usada. Nenhuma alteração da
especificação foi necessária.

Energia e distribuição::

    E(x) = Σ_i w_i φ_i(x),     w_i = λ  (regras R1–R4)
                               w_i = λ_clue (pistas R5; padrão λ_clue = λ)
    p_T(x) ∝ exp(−E(x)/T)      (T = 1 recupera p(x) ∝ exp(−E_LBM(x)))

Com w_i = λ, E(x) = λ · (nº de cláusulas violadas), contando duas vezes as 64
cláusulas de R4 que coincidem com cláusulas de R2/R3 (pares de células do mesmo
bloco que também estão na mesma linha ou coluna), pois a contagem oficial da KB
(448) as mantém.
Conceitos mantidos separados:

* penalidade de cláusula  → ``clause_penalties`` / ``clause_violation``
* energia das regras      → ``energy_rules``  (R1–R4)
* energia das pistas      → ``energy_clues``  (R5)
* energia total           → ``energy``
* validade lógica         → ``is_solution`` (n_violações == 0), que NÃO é
  "energia baixa": um estado com 1 cláusula violada tem energia baixa e é
  inválido; uma KB insatisfatível tem energia mínima > 0.

Inferência: Simulated Annealing com aceitação de Metropolis-Hastings
(``run_sa``). Detalhes, propostas e provas de balanço detalhado em
``docs/LBM.md``. Este módulo depende só de numpy (não importa torch/ltn).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .kb import (N, N_BASE_CLAUSES, N_VARS, Clause, build_kb, rule_R1, rule_R2,
                 rule_R3, rule_R4, validate_board, validate_literal)
from .maxsat_repair import count_violations as _board_count_violations

N_CELLS = N * N
# Razão de proposta log[q(x|x') / q(x'|x)]. Os três movimentos de ``MOVES``
# são simétricos (provado em docs/LBM.md e verificado por enumeração exata em
# tests/test_lbm.py::test_proposal_is_symmetric_by_enumeration), logo a
# correção de Hastings é nula. Se alguém adicionar um movimento assimétrico,
# este valor deve passar a ser calculado por movimento.
LOG_Q_RATIO = 0.0
MOVES = ("flip", "reassign", "swap")
DEFAULT_MOVE_PROBS = (0.2, 0.5, 0.3)
# Parâmetros padrão de SA, calibrados para λ = 10 (docs/LBM.md §5): a transição
# "congelado → desordenado" ocorre em T ≈ 6–10 (T/λ ≈ 0,6–1). Os valores do
# template (5 → 0,05) deixam a cadeia congelada desde o início (1/40 resolvidas).
DEFAULT_N_STEPS = 50_000
DEFAULT_TAU_INIT = 9.0
DEFAULT_TAU_FINAL = 6.0


# ---------------------------------------------------------------------------
# Resfriamento e aceitação
# ---------------------------------------------------------------------------
def temperature_schedule(n_steps: int, tau_init: float, tau_final: float,
                         kind: str = "geometric") -> np.ndarray:
    """Temperatura em cada um dos ``n_steps`` passos (decrescente).

    geometric: T_t = T0 · (Tf/T0)^(t/(n−1))   (padrão)
    linear:    T_t = T0 + (Tf − T0) · t/(n−1)
    O primeiro passo usa exatamente T0 e o último exatamente Tf.
    """
    if not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError(f"n_steps deve ser inteiro >= 1, recebido {n_steps!r}")
    if not (math.isfinite(tau_init) and math.isfinite(tau_final)):
        raise ValueError("temperaturas devem ser finitas")
    if not (tau_final > 0 and tau_init >= tau_final):
        raise ValueError("exige-se tau_init >= tau_final > 0, recebido "
                         f"{tau_init!r}, {tau_final!r}")
    if n_steps == 1:
        return np.array([float(tau_init)])
    frac = np.linspace(0.0, 1.0, int(n_steps))
    if kind == "geometric":
        return tau_init * (tau_final / tau_init) ** frac
    if kind == "linear":
        return tau_init + (tau_final - tau_init) * frac
    raise ValueError(f"schedule desconhecido: {kind!r} (use 'geometric' ou 'linear')")


def log_acceptance(delta_e: float, tau: float, log_q_ratio: float = LOG_Q_RATIO) -> float:
    """log α, com α = min(1, exp(−ΔE/T) · q(x|x')/q(x'|x)).

    Trabalha em escala logarítmica e nunca exponencia um número positivo:
    sem overflow; o underflow para 0 é o resultado correto.
    """
    if not tau > 0:
        raise ValueError(f"temperatura deve ser > 0, recebido {tau!r}")
    return min(0.0, -delta_e / tau + log_q_ratio)


def acceptance_probability(delta_e: float, tau: float,
                           log_q_ratio: float = LOG_Q_RATIO) -> float:
    """α(x, x') de Metropolis-Hastings (em [0, 1])."""
    return math.exp(log_acceptance(delta_e, tau, log_q_ratio))


# ---------------------------------------------------------------------------
# Movimentos (propostas)
# ---------------------------------------------------------------------------
def move_flips(kind: str, x: Sequence[int], a: int, b: int = 0) -> List[int]:
    """Lista de variáveis a inverter para o movimento ``kind``. Vazia = nulo.

    flip     (a = variável 0..63): inverte um bit.
    reassign (a = célula 0..15, b = novo valor 0..3): se a célula é one-hot,
             move o 1 para a posição b; senão (ou b = valor atual) é nulo.
    swap     (a ≠ b células): troca os 4 bits de a com os de b.
    """
    if kind == "flip":
        return [a]
    if kind == "reassign":
        base = 4 * a
        bits = [int(v) for v in x[base:base + 4]]
        if sum(bits) != 1:
            return []
        k = bits.index(1)
        return [] if k == b else [base + k, base + b]
    if kind == "swap":
        out: List[int] = []
        for j in range(4):
            if x[4 * a + j] != x[4 * b + j]:
                out += [4 * a + j, 4 * b + j]
        return out
    raise ValueError(f"movimento desconhecido: {kind!r}")


def draw_move(u0: float, u1: float, u2: float, cum1: float,
              cum2: float) -> Tuple[str, int, int]:
    """Mapeia três uniformes em [0,1) para (movimento, a, b).

    ``cum1 = p_flip`` e ``cum2 = p_flip + p_reassign``. Distribuição:
    flip: a ~ U{0..63}; reassign: a ~ U{0..15} (célula), b ~ U{0..3} (valor);
    swap: (a, b) ~ U{pares ordenados de células distintas} (240 pares).
    É a ÚNICA fonte de propostas do amostrador e é a distribuição que
    ``proposal_probability`` assume (verificado em tests/test_lbm.py).
    """
    if u0 < cum1:
        return "flip", int(u1 * N_VARS), 0
    if u0 < cum2:
        return "reassign", int(u1 * N_CELLS), int(u2 * N)
    a = int(u1 * N_CELLS)
    b = int(u2 * (N_CELLS - 1))
    if b >= a:
        b += 1
    return "swap", a, b


def _check_move_probs(move_probs: Sequence[float]) -> Tuple[float, float, float]:
    p = tuple(float(v) for v in move_probs)
    if len(p) != 3 or any(v < 0 for v in p) or abs(sum(p) - 1.0) > 1e-9:
        raise ValueError("move_probs deve ter 3 valores >= 0 somando 1 "
                         f"(flip, reassign, swap); recebido {move_probs!r}")
    if p[0] <= 0:
        raise ValueError("p_flip deve ser > 0: é o movimento que garante a "
                         "ergodicidade do espaço {0,1}^64")
    return p  # type: ignore[return-value]


def proposal_probability(x: Sequence[int], y: Sequence[int],
                         move_probs: Sequence[float] = DEFAULT_MOVE_PROBS) -> float:
    """q(y | x): probabilidade EXATA de propor y a partir de x.

    Enumera todos os (movimento, argumentos) possíveis, soma os que levam a y
    (inclui propostas nulas quando y == x). Usada para verificar a simetria
    q(x|x') = q(x'|x) — não é chamada pelo amostrador.
    """
    p_flip, p_re, p_sw = _check_move_probs(move_probs)
    xl = [int(v) for v in x]
    yl = [int(v) for v in y]
    total = 0.0

    def result(flips):
        z = xl[:]
        for v in flips:
            z[v] = 1 - z[v]
        return z

    for a in range(N_VARS):
        if result(move_flips("flip", xl, a)) == yl:
            total += p_flip / N_VARS
    for a in range(N_CELLS):
        for b in range(N):
            if result(move_flips("reassign", xl, a, b)) == yl:
                total += p_re / (N_CELLS * N)
    for a in range(N_CELLS):
        for b in range(N_CELLS):
            if a != b and result(move_flips("swap", xl, a, b)) == yl:
                total += p_sw / (N_CELLS * (N_CELLS - 1))
    return total


# ---------------------------------------------------------------------------
# Resultado da inferência
# ---------------------------------------------------------------------------
@dataclass
class SAResult:
    """Tudo o que o Simulated Annealing registra (ver ``run_sa``)."""
    x_best: np.ndarray                 # (64,) uint8 — menor energia visitada
    x_final: np.ndarray                # (64,) uint8 — último estado da cadeia
    e_init: float
    e_final: float
    e_best: float
    n_viol_init: int
    n_viol_final: int
    n_viol_best: int
    steps: int                         # passos executados (<= n_steps)
    accepted: int                      # propostas não nulas aceitas
    rejected: int                      # propostas não nulas rejeitadas
    null_moves: int                    # propostas nulas (estado inalterado)
    tau_init: float
    tau_final: float
    schedule: str
    seed: Optional[int]
    converged: bool                    # alcançou n_viol == 0
    stop_reason: str                   # 'solved' | 'max_steps'
    energy_drift: float                # |E acumulada − E recalculada| (auditoria)
    history: List[dict] = field(default_factory=list)
    samples: List[np.ndarray] = field(default_factory=list)
    sample_energies: List[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# O modelo
# ---------------------------------------------------------------------------
class LogicalBoltzmannMachine:
    """E(x) = Σ_i w_i φ_i(x) sobre as cláusulas de uma KB (lista de ``Clause``).

    ``clauses[:n_rules]`` são regras (peso ``lam``); o restante são pistas
    (peso ``lam_clue``, padrão = ``lam``). Por padrão ``n_rules = len(clauses)``
    (nenhuma pista). Use ``from_board`` para a KB do Sudoku (R1–R5).
    """

    def __init__(self, clauses: List[Clause], lam: float = 10.0,
                 lam_clue: Optional[float] = None, n_rules: Optional[int] = None,
                 labels: Optional[Sequence[str]] = None):
        if not (math.isfinite(lam) and lam > 0):
            raise ValueError(f"lam deve ser finito e > 0, recebido {lam!r}")
        lam_clue = lam if lam_clue is None else lam_clue
        if not (math.isfinite(lam_clue) and lam_clue > 0):
            raise ValueError(f"lam_clue deve ser finito e > 0, recebido {lam_clue!r}")
        self.clauses = clauses
        self.lam = float(lam)
        self.lam_clue = float(lam_clue)
        m = len(clauses)
        if n_rules is None:
            n_rules = m
        if not 0 <= n_rules <= m:
            raise ValueError(f"n_rules deve estar em 0..{m}, recebido {n_rules!r}")
        self.n_rules = n_rules
        if labels is not None and len(labels) != m:
            raise ValueError("labels deve ter um rótulo por cláusula")
        self.labels = list(labels) if labels is not None else ["C"] * m
        self.weights = np.array([self.lam] * n_rules + [self.lam_clue] * (m - n_rules))
        self._clause_idx = self._precompute()
        self._build_arrays()

    # -- construção ---------------------------------------------------------
    @classmethod
    def from_board(cls, board, lam: float = 10.0,
                   lam_clue: Optional[float] = None) -> "LogicalBoltzmannMachine":
        """LBM da KB do Sudoku: mesmas cláusulas do LTN (``kb.build_kb``)."""
        validate_board(board)
        clauses = build_kb(board)
        labels = (["R1"] * len(rule_R1()) + ["R2"] * len(rule_R2())
                  + ["R3"] * len(rule_R3()) + ["R4"] * len(rule_R4()))
        assert len(labels) == N_BASE_CLAUSES
        labels += ["R5"] * (len(clauses) - N_BASE_CLAUSES)
        return cls(clauses, lam=lam, lam_clue=lam_clue,
                   n_rules=N_BASE_CLAUSES, labels=labels)

    def _precompute(self) -> List[List[Tuple[int, int]]]:
        """Para cada cláusula, lista de (idx0, sign), idx0 = var_index − 1."""
        out = []
        for i, cl in enumerate(self.clauses):
            if len(cl) == 0:
                raise ValueError(f"cláusula {i} é vazia (sempre violada)")
            row = []
            for lit in cl:
                validate_literal(tuple(lit))
                r, c, k, s = lit
                row.append(((r - 1) * N * N + (c - 1) * N + (k - 1), int(s)))
            out.append(row)
        return out

    def _build_arrays(self) -> None:
        m = len(self._clause_idx)
        width = max((len(r) for r in self._clause_idx), default=1)
        # Preenchimento: índice 64 (valor fixo 0) com sinal +1 → fator (1−0) = 1.
        self._idx = np.full((m, width), N_VARS, dtype=np.int64)
        self._sgn = np.ones((m, width), dtype=np.int8)
        occ: List[List[Tuple[int, int]]] = [[] for _ in range(N_VARS)]
        for i, row in enumerate(self._clause_idx):
            for j, (v, s) in enumerate(row):
                self._idx[i, j] = v
                self._sgn[i, j] = s
                occ[v].append((i, s))
        self._occ = occ                       # var -> [(cláusula, sinal)]
        self._w = [float(w) for w in self.weights]
        self._keys = [frozenset(tuple(l) for l in cl) for cl in self.clauses]

    # -- avaliação ----------------------------------------------------------
    @staticmethod
    def _check_state(x, binary: bool) -> np.ndarray:
        xv = np.asarray(x, dtype=float)
        if xv.shape != (N_VARS,):
            raise ValueError(f"x deve ter shape ({N_VARS},), recebido {xv.shape}")
        if not np.all(np.isfinite(xv)) or xv.min() < 0 or xv.max() > 1:
            raise ValueError("x deve ter valores finitos em [0, 1]")
        if binary and not np.all((xv == 0) | (xv == 1)):
            raise ValueError("x deve ser binário (0/1) para contar violações")
        return xv

    def clause_penalties(self, x) -> np.ndarray:
        """φ_i(x) para todas as cláusulas (vetor de tamanho m). x em [0,1]^64."""
        xe = np.append(self._check_state(x, binary=False), 0.0)
        val = np.where(self._sgn > 0, xe[self._idx], 1.0 - xe[self._idx])
        return np.prod(1.0 - val, axis=1)

    def clause_violation(self, x, i: int) -> float:
        """φ_i(x) = Π_{ℓ∈C_i} (1 − val_x(ℓ))."""
        xv = self._check_state(x, binary=False)
        phi = 1.0
        for v, s in self._clause_idx[i]:
            val = xv[v] if s > 0 else 1.0 - xv[v]
            phi *= 1.0 - val
        return float(phi)

    def energy(self, x) -> float:
        """E(x) = Σ_i w_i φ_i(x) (regras com λ, pistas com λ_clue)."""
        return float(self.weights @ self.clause_penalties(x))

    def energy_rules(self, x) -> float:
        """Parte da energia vinda de R1–R4 (as primeiras ``n_rules`` cláusulas)."""
        return float(self.weights[:self.n_rules] @ self.clause_penalties(x)[:self.n_rules])

    def energy_clues(self, x) -> float:
        """Parte da energia vinda das pistas R5."""
        return float(self.weights[self.n_rules:] @ self.clause_penalties(x)[self.n_rules:])

    def violated_clauses(self, x) -> List[int]:
        """Índices das cláusulas violadas por um x BINÁRIO (φ_i = 1)."""
        phi = self.clause_penalties(self._check_state(x, binary=True))
        return [int(i) for i in np.flatnonzero(phi > 0.5)]

    def n_violations(self, x) -> int:
        """Número de cláusulas violadas (contando duplicatas), x binário."""
        return len(self.violated_clauses(x))

    def n_violations_distinct(self, x) -> int:
        """Violações contando cada cláusula distinta uma só vez (384 vs 448)."""
        return len({self._keys[i] for i in self.violated_clauses(x)})

    def violations_by_label(self, x) -> Dict[str, int]:
        """Violações por regra (R1..R5) quando criado por ``from_board``."""
        out: Dict[str, int] = {}
        for i in self.violated_clauses(x):
            out[self.labels[i]] = out.get(self.labels[i], 0) + 1
        return out

    def is_solution(self, x) -> bool:
        """Validade lógica: todas as cláusulas (R1–R5) satisfeitas."""
        return self.n_violations(x) == 0

    # -- inferência ---------------------------------------------------------
    def run_sa(self, x_init, n_steps: int = DEFAULT_N_STEPS,
               tau_init: float = DEFAULT_TAU_INIT,
               tau_final: float = DEFAULT_TAU_FINAL, rng=None, seed: Optional[int] = None,
               schedule: str = "geometric",
               move_probs: Sequence[float] = DEFAULT_MOVE_PROBS,
               log_every: int = 500, stop_when_valid: bool = True,
               collect_every: Optional[int] = None, collect_after: int = 0,
               chunk: int = 4096) -> SAResult:
        """Simulated Annealing com aceitação de Metropolis-Hastings.

        Alvo no passo t: p_{T_t}(x) ∝ exp(−E(x)/T_t). Cada passo propõe x' por
        um dos movimentos de ``MOVES`` (escolhido com ``move_probs``), calcula
        ΔE = E(x') − E(x) de forma incremental e aceita com
        α = min(1, exp(−ΔE/T)·q(x|x')/q(x'|x)) (q simétrica ⇒ razão 1).

        ``rng``: ``np.random.Generator`` ou None (usa ``seed``). Com a mesma
        semente e parâmetros o resultado é idêntico. Com ``collect_every``
        guarda o estado a cada k passos após ``collect_after`` (amostragem
        em temperatura constante quando tau_init == tau_final).
        """
        p_flip, p_re, _p_sw = _check_move_probs(move_probs)
        if not isinstance(log_every, int) or log_every < 1:
            raise ValueError("log_every deve ser inteiro >= 1")
        if collect_every is not None and collect_every < 1:
            raise ValueError("collect_every deve ser >= 1")
        if rng is None:
            rng = np.random.default_rng(seed)
        elif not isinstance(rng, np.random.Generator):
            raise TypeError("rng deve ser np.random.Generator ou None")
        temps = temperature_schedule(n_steps, tau_init, tau_final, schedule).tolist()
        x = [int(v) for v in self._check_state(x_init, binary=True)]
        w, occ = self._w, self._occ

        n_true = [0] * len(self._clause_idx)
        for i, row in enumerate(self._clause_idx):
            n_true[i] = sum(1 for v, s in row if (x[v] == 1) == (s > 0))
        energy = sum(w[i] for i, t in enumerate(n_true) if t == 0)
        n_viol = sum(1 for t in n_true if t == 0)

        def flip(v: int) -> Tuple[float, int]:
            """Inverte x[v] e atualiza contagens; devolve (ΔE, Δn_viol)."""
            new = 1 - x[v]
            x[v] = new
            d_e, d_v = 0.0, 0
            for ci, s in occ[v]:
                if (new == 1) == (s > 0):          # literal virou verdadeiro
                    n_true[ci] += 1
                    if n_true[ci] == 1:
                        d_e -= w[ci]
                        d_v -= 1
                else:                               # literal virou falso
                    n_true[ci] -= 1
                    if n_true[ci] == 0:
                        d_e += w[ci]
                        d_v += 1
            return d_e, d_v

        e_init, nv_init = energy, n_viol
        best_x, best_e, best_nv = x[:], energy, n_viol
        accepted = rejected = null = 0
        history: List[dict] = []
        samples: List[np.ndarray] = []
        sample_energies: List[float] = []
        cum1, cum2 = p_flip, p_flip + p_re

        def log_entry(step: int, tau: float) -> None:
            history.append({"step": step, "tau": tau, "energy": energy,
                            "best_energy": best_e, "n_viol": n_viol,
                            "n_viol_best": best_nv, "accepted": accepted,
                            "rejected": rejected, "null": null})

        log_entry(0, temps[0])
        step = 0
        stop_reason = "max_steps"
        done = n_viol == 0 and stop_when_valid
        if done:
            stop_reason = "solved"
        while step < n_steps and not done:
            m = min(chunk, n_steps - step)
            U = rng.random((m, 4)).tolist()
            for j in range(m):
                step += 1
                tau = temps[step - 1]
                u0, u1, u2, u3 = U[j]
                kind, a, b = draw_move(u0, u1, u2, cum1, cum2)
                flips = move_flips(kind, x, a, b)
                if not flips:
                    null += 1
                else:
                    d_e, d_v = 0.0, 0
                    for v in flips:
                        de, dv = flip(v)
                        d_e += de
                        d_v += dv
                    if math.log(1.0 - u3) <= log_acceptance(d_e, tau, LOG_Q_RATIO):
                        accepted += 1
                        energy += d_e
                        n_viol += d_v
                        if energy < best_e - 1e-9:
                            best_e, best_x, best_nv = energy, x[:], n_viol
                    else:
                        rejected += 1
                        for v in reversed(flips):
                            flip(v)
                if collect_every and step > collect_after and \
                        (step - collect_after) % collect_every == 0:
                    samples.append(np.array(x, dtype=np.uint8))
                    sample_energies.append(energy)
                if step % log_every == 0:
                    log_entry(step, tau)
                if stop_when_valid and n_viol == 0:
                    done = True
                    stop_reason = "solved"
                    break
        if history[-1]["step"] != step:
            log_entry(step, temps[max(step, 1) - 1])

        x_final = np.array(x, dtype=np.uint8)
        x_best = np.array(best_x, dtype=np.uint8)
        e_final = self.energy(x_final)
        drift = abs(e_final - energy)
        nv_best_check = self.n_violations(x_best)
        return SAResult(
            x_best=x_best, x_final=x_final, e_init=float(e_init),
            e_final=e_final, e_best=self.energy(x_best),
            n_viol_init=int(nv_init), n_viol_final=self.n_violations(x_final),
            n_viol_best=nv_best_check, steps=step,
            accepted=accepted, rejected=rejected, null_moves=null,
            tau_init=float(tau_init), tau_final=float(tau_final),
            schedule=schedule, seed=seed, converged=nv_best_check == 0,
            stop_reason=stop_reason, energy_drift=float(drift),
            history=history, samples=samples, sample_energies=sample_energies)

    def sample(self, x_init, n_steps=DEFAULT_N_STEPS, tau_init=DEFAULT_TAU_INIT,
               tau_final=DEFAULT_TAU_FINAL, rng=None, **kwargs):
        """Interface do template: devolve ``(best_x, best_energy, trace)``.

        ``trace`` é o histórico de ``run_sa`` (lista de dicts com step, tau,
        energy, best_energy, n_viol, ...). Para os demais campos use ``run_sa``.
        """
        res = self.run_sa(x_init, n_steps, tau_init, tau_final, rng=rng, **kwargs)
        return res.x_best, res.e_best, res.history

    def sample_boltzmann(self, x_init, n_samples: int, tau: float = 1.0,
                         burn_in: int = 1000, thin: int = 10, rng=None,
                         seed: Optional[int] = None) -> SAResult:
        """Cadeia de Metropolis-Hastings em temperatura CONSTANTE.

        Em estado estacionário os estados coletados seguem p_τ(x) ∝ exp(−E/τ)
        (τ = 1: a distribuição p(x) ∝ exp(−E_LBM(x)) do enunciado). Os
        estados ficam em ``result.samples`` (correlacionados; ``thin`` reduz).
        """
        n_steps = burn_in + n_samples * thin
        return self.run_sa(x_init, n_steps=n_steps, tau_init=tau, tau_final=tau,
                           rng=rng, seed=seed, stop_when_valid=False,
                           collect_every=thin, collect_after=burn_in)

    def solve(self, board, n_restarts: int = 3, n_steps: int = DEFAULT_N_STEPS,
              seed: int = 0, tau_init: float = DEFAULT_TAU_INIT,
              tau_final: float = DEFAULT_TAU_FINAL, noise: float = 0.1, fill_empty: str = "random", **sa_kwargs) -> dict:
        """Resolve ``board`` com até ``n_restarts`` execuções independentes de SA.

        A LBM deve ter sido construída com as pistas deste tabuleiro
        (``from_board(board)``); caso contrário ``ValueError``. Cada reinício
        usa um fluxo aleatório independente derivado de ``seed``; para no
        primeiro com n_viol == 0. Devolve (chaves comparáveis às do LTN):

          x, board, energy, n_viol, converged, iters, restarts_used, trace,
          seed, accepted, rejected, violations_by_rule, clues_respected,
          energy_rules, energy_clues, runs
        """
        validate_board(board)
        self._check_clues_encoded(board)
        if not isinstance(n_restarts, int) or n_restarts < 1:
            raise ValueError("n_restarts deve ser inteiro >= 1")
        children = np.random.SeedSequence(seed).spawn(n_restarts)
        best: Optional[SAResult] = None
        runs, trace = [], []
        total_steps = acc = rej = 0
        for r, child in enumerate(children):
            rng = np.random.default_rng(child)
            x0 = board_to_state(board, noise=noise, rng=rng, fill_empty=fill_empty)
            res = self.run_sa(x0, n_steps=n_steps, tau_init=tau_init,
                              tau_final=tau_final, rng=rng, seed=seed, **sa_kwargs)
            runs.append({"restart": r, "e_best": res.e_best,
                         "n_viol_best": res.n_viol_best, "steps": res.steps,
                         "stop_reason": res.stop_reason})
            trace += [dict(h, restart=r) for h in res.history]
            total_steps += res.steps
            acc += res.accepted
            rej += res.rejected
            if best is None or (res.e_best, res.n_viol_best) < (best.e_best, best.n_viol_best):
                best = res
            if res.converged:
                break
        assert best is not None
        x = best.x_best
        return {
            "x": x, "board": state_to_board(x, board), "energy": best.e_best,
            "n_viol": best.n_viol_best, "converged": best.converged,
            "iters": total_steps, "restarts_used": len(runs), "trace": trace,
            "seed": seed, "accepted": acc, "rejected": rej,
            "violations_by_rule": self.violations_by_label(x),
            "clues_respected": self._clues_respected(board, x),
            "energy_rules": self.energy_rules(x), "energy_clues": self.energy_clues(x),
            "runs": runs,
        }

    # -- auxiliares de pistas ----------------------------------------------
    def _check_clues_encoded(self, board) -> None:
        have = {tuple(tuple(l) for l in cl) for cl in self.clauses if len(cl) == 1}
        for r in range(N):
            for c in range(N):
                if board[r][c] != 0 and (((r + 1, c + 1, int(board[r][c]), +1),) not in have):
                    raise ValueError(
                        f"a LBM não contém a pista ({r + 1},{c + 1})={board[r][c]}; "
                        "construa-a com LogicalBoltzmannMachine.from_board(board)")

    @staticmethod
    def _clues_respected(board, x) -> bool:
        return all(x[4 * (4 * r + c) + int(board[r][c]) - 1] == 1
                   for r in range(N) for c in range(N) if board[r][c] != 0)


# ---------------------------------------------------------------------------
# Conversões tabuleiro <-> estado e função de conveniência
# ---------------------------------------------------------------------------
def board_to_state(board, noise: float = 0.1, rng=None,
                   fill_empty: str = "zeros") -> np.ndarray:
    """Tabuleiro 4x4 -> x ∈ {0,1}^64 (uint8), com ruído Bernoulli(noise) por bit.

    Pistas viram one-hot. Células vazias: ``fill_empty='zeros'`` (4 bits 0) ou
    ``'random'`` (one-hot de um valor sorteado). Depois cada bit é invertido
    independentemente com probabilidade ``noise`` (noise = 0: sem ruído; uma
    grade completa válida vira exatamente a solução).
    """
    validate_board(board)
    if not 0.0 <= noise <= 1.0:
        raise ValueError(f"noise deve estar em [0,1], recebido {noise!r}")
    if fill_empty not in ("zeros", "random"):
        raise ValueError("fill_empty deve ser 'zeros' ou 'random'")
    if rng is None:
        rng = np.random.default_rng()
    x = np.zeros(N_VARS, dtype=np.uint8)
    for r in range(N):
        for c in range(N):
            v = int(board[r][c])
            if v == 0 and fill_empty == "random":
                v = int(rng.integers(1, N + 1))
            if v != 0:
                x[4 * (4 * r + c) + v - 1] = 1
    if noise > 0:
        x ^= (rng.random(N_VARS) < noise).astype(np.uint8)
    return x


def state_to_board(x, original) -> List[List[int]]:
    """x ∈ {0,1}^64 -> tabuleiro 4x4, preservando as pistas de ``original``.

    Célula com exatamente um bit ligado -> esse valor; caso contrário 0
    ("o modelo não se comprometeu com um valor"). Pistas sobrescrevem. O
    tabuleiro decodificado serve para exibição; a validade lógica é decidida
    sobre ``x`` (``is_solution``), não sobre o tabuleiro decodificado.
    """
    validate_board(original)
    xv = np.asarray(x, dtype=float)
    if xv.shape != (N_VARS,) or not np.all(np.isfinite(xv)):
        raise ValueError(f"x deve ter shape ({N_VARS},) e valores finitos")
    bits = (xv >= 0.5).reshape(N_CELLS, N)
    out = [[0] * N for _ in range(N)]
    for r in range(N):
        for c in range(N):
            if original[r][c] != 0:
                out[r][c] = int(original[r][c])
            else:
                row = bits[4 * r + c]
                if row.sum() == 1:
                    out[r][c] = int(np.argmax(row)) + 1
    return out


def board_violations(board, clauses: List[Clause]) -> int:
    """Violações de um tabuleiro COMPLETO (verificação independente do estado x)."""
    if any(v == 0 for row in board for v in row):
        raise ValueError("board_violations exige tabuleiro completo (sem zeros)")
    return _board_count_violations(board, clauses)


def solve(board, n_restarts: int = 3, n_steps: int = DEFAULT_N_STEPS, seed: int = 0,
          lam: float = 10.0, lam_clue: Optional[float] = None, **kwargs) -> dict:
    """Atalho: ``LogicalBoltzmannMachine.from_board(board).solve(board, ...)``."""
    lbm = LogicalBoltzmannMachine.from_board(board, lam=lam, lam_clue=lam_clue)
    return lbm.solve(board, n_restarts=n_restarts, n_steps=n_steps, seed=seed, **kwargs)
