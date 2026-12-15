"""Laço de reparo inspirado em MaxSAT (raciocínio simbólico sobre a KB).

Hard × soft: R1–R4 (as 448 cláusulas-base) são hard e nunca saem da KB; cada
pista R5 é soft e pode ser relaxada (a célula do tabuleiro volta a 0). O laço
é uma BUSCA HEURÍSTICA por um conjunto de pistas a relaxar: não é um MaxSAT
exato e não garante preservar o máximo de pistas (ver docs/MAXSAT.md).

Política de decisão
-----------------
Uma pista só é relaxada com JUSTIFICATIVA LÓGICA: quando o conjunto de pistas
atual é provadamente inconsistente com R1–R4 (``consistency.diagnose``), e
apenas entre as pistas de um núcleo minimal de conflito. Falha do solver (não
convergiu, limite de iterações, resultado inválido, timeout) NUNCA autoriza
relaxar: com pistas consistentes o laço preserva o tabuleiro e tenta de novo
com outra semente, até ``max_iter``, parando antes se o resultado se repetir
(``no_progress``). Cada decisão fica no trace.

Uso::

    from sudoku.maxsat_repair import repair
    from sudoku.solvers import LBMSolver
    result = repair(board, LBMSolver(), heuristic="greedy", max_iter=10, seed=0)

``solver_fn`` pode ser um objeto com ``solve(board, seed)`` ou, como no
template, uma função ``f(board)``; em ambos os casos devolve um dict com ``x``
(64 bits) e/ou ``board``. A validade é sempre reavaliada aqui sobre ``x``.
Células são 1-indexadas (r, c), como na KB.
"""
from __future__ import annotations

import copy
import random
import time
import traceback
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .consistency import diagnose
from .kb import (N, N_BASE_CLAUSES, N_VARS, Clause, build_kb, validate_board,
                 var_index)

RULE_SIZE = N_BASE_CLAUSES // 4          # 112 cláusulas por regra R1..R4
SEED_STRIDE = 1_000_003                  # separa as sementes entre iterações

# Status final do laço (``result["status"]``) --------------------------------
STATUS_SOLVED = "solved"                     # solução reavaliada com 0 violações
STATUS_MAX_ITER = "max_iter"                 # orçamento esgotado com conflito PROVADO ainda sem reparo
STATUS_INFERENCE_FAILURE = "inference_failure"  # orçamento esgotado, pistas consistentes: o solver falhou
STATUS_NO_PROGRESS = "no_progress"           # mesmo resultado falho repetido no mesmo tabuleiro
STATUS_NO_ELIGIBLE = "no_eligible_clues"     # conflito provado, mas sem pista elegível (impasse)
STATUS_REPAIR_IMPOSSIBLE = "repair_impossible"  # conflito provado; limite max_repairs/seleção vazia
STATUS_SOLVER_ERROR = "solver_error"         # exceção do solver (com traceback)
STATUS_TIMEOUT = "timeout"                   # time_limit_s esgotado entre execuções

# Classificação do resultado de UMA execução do solver ------------------------
RESULT_VALID = "valid_solution"              # 0 violações reavaliadas aqui
RESULT_INVALID = "invalid_solution"          # o solver diz converged=True, mas há violações
RESULT_NOT_CONVERGED = "not_converged"       # sem solução e sem motivo específico
RESULT_ITER_LIMIT = "iteration_limit"        # orçamento interno do solver esgotado
RESULT_TIMEOUT = "timeout"                   # solver reportou/levantou timeout
RESULT_ERROR = "error"                       # exceção

def _eval_literal(board, lit):
    r, c, k, sign = lit
    cell = board[r - 1][c - 1]
    if cell == 0:
        return 0
    is_true = (cell == k)
    return int(is_true) if sign == +1 else int(not is_true)


def clause_satisfied(board, clause) -> bool:
    return any(_eval_literal(board, lit) for lit in clause)


def count_violations(board, clauses) -> int:
    return sum(1 for cl in clauses if not clause_satisfied(board, cl))


def violated_clauses(board, clauses) -> List[int]:
    return [i for i, cl in enumerate(clauses)
            if not clause_satisfied(board, cl)]


def _cells_of_clause(clause):
    seen = set()
    cells = []
    for (r, c, _, _) in clause:
        if (r, c) not in seen:
            seen.add((r, c))
            cells.append((r, c))
    return cells


# ---------------------------------------------------------------------------
# Avaliação de um estado x ∈ {0,1}^64 (representa também R1 violada)
# ---------------------------------------------------------------------------
def board_to_x(board) -> List[int]:
    """Tabuleiro -> x. Célula 0 vira quatro bits 0 (viola R1)."""
    validate_board(board)
    x = [0] * N_VARS
    for r in range(N):
        for c in range(N):
            if board[r][c]:
                x[var_index(r + 1, c + 1, int(board[r][c])) - 1] = 1
    return x


def x_to_board(x) -> List[List[int]]:
    """x -> tabuleiro; célula sem valor único vira 0 (apenas para exibição)."""
    out = []
    for r in range(N):
        row = []
        for c in range(N):
            bits = x[4 * (4 * r + c):4 * (4 * r + c) + N]
            row.append(bits.index(1) + 1 if sum(bits) == 1 else 0)
        out.append(row)
    return out


def violated_in_state(x, clauses: Sequence[Clause]) -> List[int]:
    """Índices das cláusulas sem nenhum literal verdadeiro em x."""
    return [i for i, cl in enumerate(clauses)
            if not any(x[var_index(r, c, k) - 1] == (1 if s > 0 else 0)
                       for r, c, k, s in cl)]


def rule_of(index: int) -> str:
    """Regra da cláusula ``index`` na ordem de ``build_kb``."""
    return "R5" if index >= N_BASE_CLAUSES else f"R{index // RULE_SIZE + 1}"


def clue_cells(board) -> List[Tuple[int, int]]:
    """Pistas ativas, em ordem de leitura."""
    return [(r + 1, c + 1) for r in range(N) for c in range(N) if board[r][c]]


def analyze(board, x, clauses: Optional[List[Clause]] = None) -> Dict:
    """Diagnóstico completo de um candidato contra a KB do tabuleiro.

    ``candidates`` = pistas ativas que ocorrem em alguma cláusula violada.
    Células vazias (preenchidas pelo solver) nunca são candidatas.
    """
    clauses = build_kb(board) if clauses is None else clauses
    violated = violated_in_state(x, clauses)
    details, by_rule = [], {}
    clues = set(clue_cells(board))
    for i in violated:
        rule = rule_of(i)
        cells = _cells_of_clause(clauses[i])
        by_rule[rule] = by_rule.get(rule, 0) + 1
        details.append({"index": i, "rule": rule,
                        "literals": [list(l) for l in clauses[i]],
                        "cells": [list(c) for c in cells],
                        "clue_cells": [list(c) for c in cells if c in clues]})
    degree = cell_degrees(clauses, violated)
    return {"n_viol": len(violated), "violated": violated, "details": details,
            "by_rule": by_rule,
            "n_hard": sum(1 for i in violated if i < N_BASE_CLAUSES),
            "n_soft": sum(1 for i in violated if i >= N_BASE_CLAUSES),
            "involved_cells": sorted(degree),
            "candidates": sorted(clues & set(degree))}


# ---------------------------------------------------------------------------
# Heurísticas
# ---------------------------------------------------------------------------
def cell_degrees(clauses, violadas) -> Dict[Tuple[int, int], int]:
    """Nº de cláusulas violadas em que cada célula ocorre (1 por cláusula)."""
    deg: Dict[Tuple[int, int], int] = {}
    for i in violadas:
        for cell in _cells_of_clause(clauses[i]):
            deg[cell] = deg.get(cell, 0) + 1
    return deg


def candidate_cells(board, clauses, violadas,
                    eligible=None) -> List[Tuple[int, int]]:
    """Pistas candidatas ao reset.

    Sem ``eligible`` (comportamento original): pistas que ocorrem em alguma
    cláusula violada. Com ``eligible`` (laço atual): as pistas ativas
    dessa lista — o núcleo de conflito provado —, ocorram ou não em cláusulas
    violadas do candidato; a justificativa vem da prova, não do candidato.
    """
    if eligible is not None:
        allowed = {tuple(c) for c in eligible}
        return [c for c in clue_cells(board) if c in allowed]
    degrees = cell_degrees(clauses, violadas)
    return [c for c in clue_cells(board) if c in degrees]


def greedy_scores(board, clauses, violadas, x,
                  eligible=None) -> Dict[Tuple[int, int], int]:
    """Violações restantes se cada pista candidata fosse resetada.

    Simulação sem chamar o solver: remove a unitária R5 da célula, mantém o
    resto de x fixo e dá à célula liberada o melhor conteúdo possível (o atual
    ou um dos 4 valores). Não altera ``board``, ``clauses`` nem ``x``.
    """
    scores = {}
    for (r, c) in candidate_cells(board, clauses, violadas, eligible):
        unit = [(r, c, int(board[r - 1][c - 1]), +1)]
        relaxed = [cl for cl in clauses if list(cl) != unit]
        base = 4 * (4 * (r - 1) + (c - 1))
        best = len(violated_in_state(x, relaxed))
        for k in range(N):
            trial = list(x)
            trial[base:base + N] = [int(j == k) for j in range(N)]
            best = min(best, len(violated_in_state(trial, relaxed)))
        scores[(r, c)] = best
    return scores


def _top_k(cells, key, k, rng) -> List[Tuple[int, int]]:
    """As k células de menor ``key``; empates decididos pelo RNG semeado."""
    if k < 1:
        raise ValueError("k deve ser >= 1")
    rng = random.Random(0) if rng is None else rng
    ties = {c: rng.random() for c in cells}
    return sorted(cells, key=lambda c: (key(c), ties[c]))[:k]


def heuristic_degree(board, clauses, violadas, k=1, rng=None, x=None,
                     eligible=None):
    """Reseta as k pistas presentes em mais cláusulas violadas."""
    degrees = cell_degrees(clauses, violadas)
    return _top_k(candidate_cells(board, clauses, violadas, eligible),
                  lambda c: -degrees.get(c, 0), k, rng)


def heuristic_random(board, clauses, violadas, k=1, rng=None, x=None,
                     eligible=None):
    """Escolhe k pistas ao acaso (uniforme) entre as candidatas."""
    if k < 1:
        raise ValueError("k deve ser >= 1")
    rng = random.Random(0) if rng is None else rng
    cells = candidate_cells(board, clauses, violadas, eligible)
    return rng.sample(cells, min(k, len(cells)))


def heuristic_greedy(board, clauses, violadas, k=1, rng=None, x=None,
                     scores=None, eligible=None):
    """Reseta as k pistas cujo reset simulado deixa menos violações.

    Empate: maior grau; persistindo, RNG. Se nenhuma reduzir, ainda escolhe a
    melhor (o laço precisa relaxar algo para progredir).
    """
    if x is None:
        raise ValueError("greedy exige o candidato x (64 bits)")
    scores = (greedy_scores(board, clauses, violadas, x, eligible)
              if scores is None else scores)
    degrees = cell_degrees(clauses, violadas)
    return _top_k(list(scores), lambda c: (scores[c], -degrees.get(c, 0)), k, rng)


HEURISTICS = {
    'degree': heuristic_degree,
    'random': heuristic_random,
    'greedy': heuristic_greedy,
}


# ---------------------------------------------------------------------------
# Interface com o solver e classificação do resultado
# ---------------------------------------------------------------------------
INFO_KEYS = ("iters", "converged", "n_viol", "trace", "solver_status",
             "stop_reason", "restarts_used")


def _call_solver(solver_fn, board, seed) -> Tuple[List[int], Dict]:
    if hasattr(solver_fn, "solve"):
        out = solver_fn.solve(board, seed=seed)
    else:
        out = solver_fn(board)
    if out.get("x") is not None:
        raw = list(out["x"])
        if len(raw) != N_VARS or any(v not in (0, 1) for v in raw):
            raise ValueError("solver devolveu x que não é um vetor de 64 bits")
        x = [int(v) for v in raw]
    else:
        x = board_to_x(out["board"])
    info = {key: out[key] for key in INFO_KEYS if key in out}
    return x, info


def classify_solver_result(info: Dict, n_viol: int) -> Dict:
    """Classifica UMA execução do solver; a verdade é ``n_viol`` reavaliado.

    ``info`` vem do adaptador (chaves opcionais: ``converged``,
    ``solver_status``, ``stop_reason``, ``n_viol``). O que o solver AFIRMA
    (``converged``) nunca decide: só é comparado com a reavaliação.
    """
    claimed = info.get("converged")
    solver_status = info.get("solver_status")
    if n_viol == 0:
        kind = RESULT_VALID
    elif claimed is True:
        kind = RESULT_INVALID                   # afirmou convergir, mas viola
    elif solver_status == RESULT_TIMEOUT:
        kind = RESULT_TIMEOUT
    elif solver_status == RESULT_ITER_LIMIT:
        kind = RESULT_ITER_LIMIT
    else:
        kind = RESULT_NOT_CONVERGED
    return {"classification": kind, "claimed_converged": claimed,
            "solver_status": solver_status, "stop_reason": info.get("stop_reason"),
            "solver_n_viol": info.get("n_viol"), "reevaluated_n_viol": n_viol,
            "claim_consistent": (claimed is None or bool(claimed) == (n_viol == 0))}


class _DiagnosisCache:
    """Evidência de (in)consistência por conjunto de pistas (independe do solver)."""

    def __init__(self):
        self._cache: Dict[Tuple, Dict] = {}

    def __call__(self, board) -> Dict:
        key = tuple(v for row in board for v in row)
        if key not in self._cache:
            self._cache[key] = diagnose(board)
        return self._cache[key]


def _evidence_view(diag: Dict) -> Dict:
    return {"clues_consistent": diag["consistent"],
            "core": [list(c) for c in diag["core"]],
            "core_minimal": diag["core_minimal"], "method": diag["method"],
            "explanation": diag["explanation"]}


# ---------------------------------------------------------------------------
# Laço principal
# ---------------------------------------------------------------------------
def repair(board, solver_fn: Callable, clauses=None, heuristic="degree",
           max_iter=10, k_reset=1, seed=0, verbose=True, stall_patience=2,
           max_repairs=None, time_limit_s=None) -> Dict:
    """Resolve, avalia, e relaxa pistas SÓ com justificativa lógica.

    A cada execução do solver o candidato é reavaliado contra a KB:

    * 0 violações → ``solved``.
    * Violações → classifica a execução (``classify_solver_result``) e
      diagnostica as PISTAS (``consistency.diagnose``), independente do solver:
        - pistas provadamente inconsistentes → relaxa ``k_reset`` pistas do
          núcleo minimal de conflito, escolhidas pela heurística;
        - pistas consistentes → falha de inferência: NADA é relaxado; tenta de
          novo com outra semente (``stall_patience`` resultados idênticos
          seguidos no mesmo tabuleiro encerram com ``no_progress``).

    ``max_iter`` é o número máximo de EXECUÇÕES do solver. A iteração i usa a
    semente ``seed + i * SEED_STRIDE`` (a 0 é idêntica a rodar o solver
    sozinho). Solvers passados como função simples não recebem semente.
    ``clauses``, se dado, deve ser ``build_kb(board)``. ``stall_patience``
    (>= 2 ou None para desligar), ``max_repairs`` (teto de pistas relaxadas) e
    ``time_limit_s`` (orçamento de tempo checado ENTRE execuções; não
    interrompe uma execução em curso) são opcionais.

    Retorna dict com solved, status, termination, board (último candidato),
    relaxed_board, original_board, n_viol, n_repairs, removed_clues,
    clues_total, clues_preserved, error, history, solver, heuristic, seed,
    time_s, original_diagnosis.
    """
    validate_board(board)
    if heuristic not in HEURISTICS:
        raise ValueError(f"heurística desconhecida: {heuristic!r}")
    if max_iter < 1 or k_reset < 1:
        raise ValueError("max_iter e k_reset devem ser >= 1")
    if stall_patience is not None and stall_patience < 2:
        raise ValueError("stall_patience deve ser >= 2 ou None")
    if max_repairs is not None and max_repairs < 0:
        raise ValueError("max_repairs deve ser >= 0 ou None")
    original = [[int(v) for v in row] for row in board]
    if clauses is not None and [list(c) for c in clauses] != build_kb(original):
        raise ValueError("clauses não corresponde a build_kb(board)")

    current = copy.deepcopy(original)
    rng = random.Random(seed)            # só das heurísticas
    solver_name = getattr(solver_fn, "name", "callable")
    diagnose_cached = _DiagnosisCache()
    history: List[Dict] = []
    removed: List[Dict] = []
    status, reason, error, x = STATUS_MAX_ITER, "", None, None
    n_viol = None
    last_sig, same_count = None, 0
    start = time.perf_counter()

    for it in range(max_iter):
        if (time_limit_s is not None and it > 0
                and time.perf_counter() - start >= time_limit_s):
            status = STATUS_TIMEOUT
            reason = (f"time_limit_s={time_limit_s} esgotado antes da execução "
                      f"{it}; pistas mantidas")
            break
        solver_seed = seed + it * SEED_STRIDE
        entry = {"iter": it, "solver": solver_name, "heuristic": heuristic,
                 "solver_seed": solver_seed, "board": copy.deepcopy(current),
                 "reset_cells": [], "removed_clues": []}
        history.append(entry)
        t0 = time.perf_counter()
        timed_out = False
        try:
            x, info = _call_solver(solver_fn, copy.deepcopy(current), solver_seed)
        except TimeoutError as exc:       # timeout do solver: falha de inferência
            timed_out, x, info = True, None, {"solver_status": RESULT_TIMEOUT}
            entry["solver_exception"] = {"type": "TimeoutError", "message": str(exc)}
        except Exception as exc:          # registrada, nunca silenciada
            error = {"type": type(exc).__name__, "message": str(exc),
                     "traceback": traceback.format_exc()}
            x, n_viol = None, None
            status = entry["status"] = STATUS_SOLVER_ERROR
            reason = (f"o solver levantou {error['type']}; nenhuma pista foi "
                      f"relaxada por causa disso")
            entry["error"] = error
            entry["solver_result"] = {"classification": RESULT_ERROR,
                                      "error_type": error["type"]}
            entry["decision"] = {"action": "stop", "status": status, "reason": reason}
            break
        entry["solver_time_s"] = time.perf_counter() - t0
        kb = build_kb(current)
        # Sem x (timeout) usa o estado só-com-pistas como referência de pontuação.
        ref_x = x if x is not None else board_to_x(current)
        report = analyze(current, ref_x, kb)
        n_viol = report["n_viol"] if x is not None else None
        if history[:-1] and history[-2].get("status") == "repaired":
            history[-2]["n_viol_after_repair"] = n_viol
        solver_result = (classify_solver_result(info, n_viol)
                         if x is not None else
                         {"classification": RESULT_TIMEOUT, "claimed_converged": None,
                          "solver_status": RESULT_TIMEOUT, "stop_reason": None,
                          "solver_n_viol": None, "reevaluated_n_viol": None,
                          "claim_consistent": True})
        entry.update(solver_info=info, solver_result=solver_result,
                     x=list(x) if x is not None else None,
                     candidate=x_to_board(x) if x is not None else None,
                     n_viol=n_viol, n_viol_before_repair=n_viol,
                     n_hard=report["n_hard"] if x is not None else None,
                     n_soft=report["n_soft"] if x is not None else None,
                     violations_by_rule=report["by_rule"] if x is not None else {},
                     violations=report["details"] if x is not None else [],
                     involved_cells=report["involved_cells"] if x is not None else [],
                     candidates=report["candidates"] if x is not None else [])

        # -- 1. solução válida -------------------------------------------------
        if x is not None and n_viol == 0:
            status = entry["status"] = STATUS_SOLVED
            reason = "candidato reavaliado com 0 violações em R1–R5"
            entry["decision"] = {"action": "stop", "status": status, "reason": reason}
            _report(entry, verbose)
            break

        # -- 2. falha: a evidência sobre as PISTAS decide, não o solver -------
        diag = diagnose_cached(current)
        entry["conflict_evidence"] = _evidence_view(diag)
        last = it == max_iter - 1

        if diag["consistent"]:
            # Falha de inferência: pistas satisfatíveis. Preserva tudo.
            sig = (tuple(v for row in current for v in row),
                   tuple(x) if x is not None else None)
            same_count = same_count + 1 if sig == last_sig else 1
            last_sig = sig
            kind = solver_result["classification"]
            base = (f"solver não achou solução ({kind}); pistas consistentes "
                    f"(R1–R4 + pistas é satisfatível): nenhuma pista relaxada")
            if stall_patience is not None and same_count >= stall_patience:
                status = entry["status"] = STATUS_NO_PROGRESS
                reason = (f"{base}; o mesmo resultado falho se repetiu "
                          f"{same_count}× no mesmo tabuleiro — novas tentativas "
                          f"seriam inúteis")
            elif last:
                status = entry["status"] = STATUS_INFERENCE_FAILURE
                reason = f"{base}; max_iter={max_iter} esgotado"
            else:
                entry["status"] = "retry_new_seed"
                entry["decision"] = {"action": "retry", "status": "retry_new_seed",
                                     "reason": f"{base}; tentando outra semente"}
                _report(entry, verbose)
                continue
            entry["decision"] = {"action": "stop", "status": status, "reason": reason}
            _report(entry, verbose)
            break

        # Conflito PROVADO entre as pistas: relaxar é justificado.
        core_cells = [(r, c) for r, c, _ in diag["core"]]
        last_sig, same_count = None, 0
        if last:
            status = entry["status"] = STATUS_MAX_ITER
            reason = (f"conflito provado ({diag['explanation']}) mas max_iter="
                      f"{max_iter} esgotado: sem execução restante para "
                      f"reparar e resolver; nada foi relaxado nesta rodada")
        elif not core_cells:
            status = entry["status"] = STATUS_NO_ELIGIBLE
            reason = ("conflito provado, mas nenhuma pista elegível no núcleo; "
                      "impasse — isto NÃO é prova de que o Sudoku original é "
                      "impossível")
        elif max_repairs is not None and len(removed) >= max_repairs:
            status = entry["status"] = STATUS_REPAIR_IMPOSSIBLE
            reason = (f"conflito provado ({diag['explanation']}), mas "
                      f"max_repairs={max_repairs} já foi atingido")
        if "status" in entry:
            entry["decision"] = {"action": "stop", "status": status, "reason": reason}
            _report(entry, verbose)
            break

        violated = report["violated"]
        degrees = cell_degrees(kb, violated)
        k_eff = min(k_reset, max(1, len(core_cells) - 1))
        if max_repairs is not None:
            k_eff = min(k_eff, max_repairs - len(removed))
        extra = {"x": ref_x, "eligible": core_cells}
        if heuristic == "greedy":
            scores = greedy_scores(current, kb, violated, ref_x, core_cells)
            extra["scores"] = scores
        elif heuristic == "degree":
            scores = {c: degrees.get(c, 0) for c in core_cells}
        else:
            scores = {c: 1 / len(core_cells) for c in core_cells}
        selected = HEURISTICS[heuristic](current, kb, violated, k=k_eff,
                                         rng=rng, **extra)
        entry["scores"] = [{"cell": list(c), "degree": degrees.get(c, 0),
                            "score": scores[c]} for c in core_cells]
        if heuristic == "greedy":
            entry["reduces"] = min(scores[c] for c in selected) < n_viol \
                if selected and n_viol is not None else None
        if not selected:
            status = entry["status"] = STATUS_REPAIR_IMPOSSIBLE
            reason = "conflito provado, mas a heurística não selecionou nenhuma pista"
            entry["decision"] = {"action": "stop", "status": status, "reason": reason}
            _report(entry, verbose)
            break
        justification = {"type": "proven_conflict", "method": diag["method"],
                         "core": [list(c) for c in diag["core"]],
                         "explanation": diag["explanation"]}
        entry["selection"] = {
            "heuristic": heuristic, "eligible": [list(c) for c in core_cells],
            "eligible_source": "minimal_conflict_core",
            "k_requested": k_reset, "k_effective": k_eff,
            "selected": [list(c) for c in selected],
            "reason": (f"heurística '{heuristic}' escolheu {k_eff} pista(s) do "
                       f"núcleo de conflito provado {sorted(core_cells)}; "
                       f"pistas fora do núcleo não são elegíveis")}
        for r, c in selected:
            clue = {"cell": [r, c], "value": current[r - 1][c - 1], "iter": it,
                    "justification": justification}
            current[r - 1][c - 1] = 0
            removed.append(clue)
            entry["reset_cells"].append([r, c])
            entry["removed_clues"].append(clue)
        entry["board_after"] = copy.deepcopy(current)
        entry["status"] = "repaired"
        reason = (f"relaxadas {entry['reset_cells']} por conflito provado "
                  f"({diag['explanation']})")
        entry["decision"] = {"action": "relax", "status": "repaired", "reason": reason}
        _report(entry, verbose)

    final = x_to_board(x) if x is not None else None
    total = len(clue_cells(original))
    # Preservada = a solução final satisfaz a pista (mesmo se ela foi relaxada).
    preserved = None
    if status == STATUS_SOLVED:
        preserved = sum(1 for r, c in clue_cells(original)
                        if final[r - 1][c - 1] == original[r - 1][c - 1])
    original_diag = diagnose_cached(original)
    return {"solved": status == STATUS_SOLVED, "status": status, "board": final,
            "termination": {
                "status": status, "reason": reason,
                "original_clues_proven_inconsistent": not original_diag["consistent"],
                "note": ("o status descreve por que o laço parou; só "
                         "'original_clues_proven_inconsistent' é afirmação sobre "
                         "o Sudoku original, e vem de prova lógica, não do solver")},
            "original_diagnosis": _evidence_view(original_diag),
            "relaxed_board": current, "original_board": original,
            "n_viol": n_viol, "n_repairs": len(removed),
            "removed_clues": removed, "clues_total": total,
            "clues_preserved": preserved, "error": error, "history": history,
            "solver": solver_name, "heuristic": heuristic, "seed": seed,
            "time_s": time.perf_counter() - start}


def _report(entry, verbose) -> None:
    if verbose:
        sr = entry.get("solver_result", {}).get("classification")
        print(f"[maxsat] it={entry['iter']} viol={entry.get('n_viol')} "
              f"{entry.get('violations_by_rule')} solver={sr} "
              f"reset={entry['reset_cells']} -> {entry['status']}")
