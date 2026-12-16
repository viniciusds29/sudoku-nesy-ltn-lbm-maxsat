"""Reparo de pistas inspirado em MaxSAT (extensão 9×9).

Mesma política do sistema principal 4×4: R1–R4 são hard clauses e as
pistas R5 são soft clauses, mas uma pista só é relaxada com conflito
**provado** — o diagnóstico (``exact.diagnose``) precisa mostrar que as
pistas ativas são insatisfatíveis com R1–R4, e a pista relaxada sai de um
núcleo minimal de conflito. Se as pistas são consistentes (ou o
diagnóstico estoura o orçamento de nós e fica "desconhecido"), nada é
relaxado: o solver é apenas reexecutado com outra semente. Falha do
solver não é inconsistência das pistas.

Heurísticas de escolha dentro do núcleo:
* ``degree`` — pista com mais pistas do núcleo na mesma linha, coluna ou
  bloco (empate pelo RNG semeado);
* ``random`` — sorteio uniforme no núcleo (baseline);
* ``greedy`` — prefere uma pista cuja remoção torna o tabuleiro ativo
  satisfatível (empate pelo RNG semeado).

Não é um solver MaxSAT exato: não garante o máximo de pistas preservadas.
O sucesso é decidido pela verificação independente (``verify``), nunca
pelo que o solver declara.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

from . import exact, kb, lbm, verify

HEURISTICS = ("degree", "random", "greedy")
SOLVERS = ("exact", "lbm")

Clue = Tuple[int, int, int]


def _without(board: Sequence[Sequence[int]], clue: Clue) -> List[List[int]]:
    b = [list(row) for row in board]
    b[clue[0]][clue[1]] = 0
    return b


def _degree(clue: Clue, core: Sequence[Clue]) -> int:
    r, c, _ = clue
    return sum(1 for (r2, c2, _) in core
               if (r2, c2) != (r, c)
               and (r2 == r or c2 == c or (r2 // 3, c2 // 3) == (r // 3, c // 3)))


def _choose(board, core: List[Clue], heuristic: str, rng: random.Random,
            diag_max_nodes: Optional[int]) -> Clue:
    if heuristic == "random" or len(core) == 1:
        return rng.choice(core)
    if heuristic == "degree":
        best = max(_degree(clue, core) for clue in core)
        return rng.choice([clue for clue in core if _degree(clue, core) == best])
    # greedy: prefere remoção que torna o tabuleiro ativo satisfatível
    feasible = []
    for clue in core:
        try:
            if exact.is_satisfiable(_without(board, clue), diag_max_nodes):
                feasible.append(clue)
        except exact.BudgetExceeded:
            pass  # desconhecido: não conta como viável
    return rng.choice(feasible or core)


def _attempt(active, solver: str, seed: int, solver_kwargs: dict,
             diag_max_nodes: Optional[int]):
    """Uma execução do solver; devolve o tabuleiro candidato ou None."""
    if solver == "exact":
        try:
            sols = exact.solve(active, 1, max_nodes=diag_max_nodes, **solver_kwargs)
        except exact.BudgetExceeded:
            return None
        return sols[0] if sols else None
    return lbm.solve(active, seed=seed, **solver_kwargs)["board"]


def repair_solve(board: Sequence[Sequence[int]], solver: str = "exact",
                 heuristic: str = "degree", seed: int = 0, max_rounds: int = 6,
                 solver_kwargs: Optional[dict] = None,
                 diag_max_nodes: Optional[int] = None) -> Dict:
    """Laço de reparo: diagnostica, relaxa só com conflito provado e resolve.

    Cada rodada ou relaxa uma pista do núcleo minimal (conflito provado) ou
    executa o solver sobre o tabuleiro ativo (pistas consistentes ou
    diagnóstico desconhecido), até resolver ou esgotar ``max_rounds``.
    """
    if heuristic not in HEURISTICS:
        raise ValueError(f"heurística desconhecida: {heuristic!r} (use {HEURISTICS})")
    if solver not in SOLVERS:
        raise ValueError(f"solver desconhecido: {solver!r} (use {SOLVERS})")
    if max_rounds < 1:
        raise ValueError("max_rounds deve ser >= 1")
    kb.validate_board(board)
    solver_kwargs = dict(solver_kwargs or {})
    rng = random.Random(seed)

    original = [list(row) for row in board]
    active = [list(row) for row in board]
    clues_total = len(kb.clues_of(original))
    relaxed: List[Clue] = []
    trace: List[Dict] = []
    candidate = None
    solved = False
    rounds = 0

    for round_no in range(1, max_rounds + 1):
        rounds = round_no
        diag = exact.diagnose(active, diag_max_nodes)
        entry = {"round": round_no, "clues_consistent": diag["consistent"],
                 "core": list(diag["core"]), "relaxed": None}
        trace.append(entry)
        if diag["consistent"] is False:
            clue = _choose(active, list(diag["core"]), heuristic, rng, diag_max_nodes)
            active = _without(active, clue)
            relaxed.append(clue)
            entry["relaxed"] = clue
            continue
        candidate = _attempt(active, solver, seed + round_no - 1,
                             solver_kwargs, diag_max_nodes)
        if candidate is not None and verify.is_valid_solution(candidate, active):
            solved = True
            break

    final = candidate if candidate is not None else [list(row) for row in active]
    return {
        "status": "solved" if solved else "failed_after_repair",
        "solved": solved,
        "board": final,
        "active_board": active,
        "relaxed": relaxed,
        "clues_total": clues_total,
        "clues_preserved": clues_total - len(relaxed),
        "violations_vs_original": verify.clue_violations(final, original),
        "rounds": rounds,
        "trace": trace,
    }
