"""Testes do reparo MaxSAT. Oráculos: força bruta (tests.reference) e RC2."""
from __future__ import annotations

import copy
import json

import pytest

from sudoku.kb import N_BASE_CLAUSES, base_kb, build_kb, to_dimacs_clauses
from sudoku.lbm_solver import LogicalBoltzmannMachine
from sudoku.maxsat_repair import (HEURISTICS, analyze, board_to_x,
                                  candidate_cells, cell_degrees, greedy_scores,
                                  heuristic_degree, heuristic_greedy,
                                  heuristic_random, repair, rule_of,
                                  violated_in_state, x_to_board)
from sudoku.repair_trace import save_json, to_markdown
from sudoku.solvers import LBMSolver, LTNSolver
from tests.reference import all_grids, load_samples, solutions_of

G = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
EMPTY = [[0] * 4 for _ in range(4)]


def with_cells(base, **cells):
    """with_cells(EMPTY, c12=1) -> célula (1,2) = 1."""
    out = copy.deepcopy(base)
    for name, v in cells.items():
        out[int(name[1]) - 1][int(name[2]) - 1] = v
    return out


# Duas pistas "1" na linha 1; candidato = G com (1,2) obedecendo a pista.
PAIR = with_cells(EMPTY, c11=1, c12=1)
PAIR_X = board_to_x(with_cells(G, c12=1))


def diag(board, x):
    kb = build_kb(board)
    return kb, violated_in_state(x, kb)


class PerfectSolver:
    """Grade válida que respeita o maior número de pistas ativas."""
    name = "perfect"

    def solve(self, board, seed=0):
        best = max(all_grids(), key=lambda g: sum(
            board[r][c] == g[r][c] for r in range(4) for c in range(4) if board[r][c]))
        return {"x": board_to_x(best)}


class Fixed:
    def __init__(self, x):
        self.x, self.seeds = x, []

    def solve(self, board, seed=0):
        self.seeds.append(seed)
        return {"x": list(self.x), "converged": True}


# -- identificação ------------------------------------------------------------
def test_valid_grid_has_no_violations():
    rep = analyze(with_cells(EMPTY, c11=1), board_to_x(G))
    assert rep["n_viol"] == 0 and rep["candidates"] == []


def test_violations_match_independent_lbm():
    for board, _ in load_samples():
        lbm = LogicalBoltzmannMachine.from_board(board)
        x = board_to_x(with_cells(G, c11=2, c34=1))
        assert violated_in_state(x, build_kb(board)) == lbm.violated_clauses(x)


def test_rule_labels_and_hard_soft_split():
    labels = LogicalBoltzmannMachine.from_board(PAIR).labels
    assert [rule_of(i) for i in range(len(labels))] == labels
    rep = analyze(PAIR, board_to_x(G))          # G contraria a pista (1,2)
    assert (rep["n_hard"], rep["n_soft"]) == (0, 1)
    assert rep["by_rule"] == {"R5": 1} and rep["candidates"] == [(1, 2)]
    assert rep["details"][0]["clue_cells"] == [[1, 2]]


def test_empty_cells_are_never_candidates():
    rep = analyze(PAIR, PAIR_X)
    assert set(rep["candidates"]) == {(1, 1), (1, 2)}
    assert len(rep["involved_cells"]) > 2


def test_board_state_roundtrip():
    assert x_to_board(board_to_x(G)) == G
    assert x_to_board(board_to_x(PAIR)) == PAIR


# -- heurísticas --------------------------------------------------------------
def test_degree_picks_highest_degree():
    kb, v = diag(PAIR, PAIR_X)
    deg = cell_degrees(kb, v)
    assert deg[(1, 2)] > deg[(1, 1)]
    assert heuristic_degree(PAIR, kb, v) == [(1, 2)]


def test_greedy_compares_alternatives():
    kb, v = diag(PAIR, PAIR_X)
    before = (copy.deepcopy(PAIR), list(PAIR_X), len(kb))
    scores = greedy_scores(PAIR, kb, v, PAIR_X)
    assert scores[(1, 2)] == 0 < scores[(1, 1)]
    assert heuristic_greedy(PAIR, kb, v, x=PAIR_X) == [(1, 2)]
    assert (PAIR, PAIR_X, len(kb)) == before     # simulação não altera nada


def test_greedy_requires_candidate():
    kb, v = diag(PAIR, PAIR_X)
    with pytest.raises(ValueError):
        heuristic_greedy(PAIR, kb, v)


def test_random_is_eligible_and_reproducible():
    import random
    kb, v = diag(PAIR, PAIR_X)
    seen = set()
    for s in range(40):
        a = heuristic_random(PAIR, kb, v, rng=random.Random(s))
        assert a == heuristic_random(PAIR, kb, v, rng=random.Random(s))
        assert a[0] in candidate_cells(PAIR, kb, v)
        seen.add(a[0])
    assert seen == {(1, 1), (1, 2)}


@pytest.mark.parametrize("name", list(HEURISTICS))
def test_no_candidates_and_k(name):
    kb, v = diag(EMPTY, [0] * 64)
    assert HEURISTICS[name](EMPTY, kb, v, x=[0] * 64) == []
    kb, v = diag(PAIR, PAIR_X)
    assert len(HEURISTICS[name](PAIR, kb, v, k=5, x=PAIR_X)) == 2
    with pytest.raises(ValueError):
        HEURISTICS[name](PAIR, kb, v, k=0, x=PAIR_X)


def test_degree_tie_is_seeded():
    import random
    board = with_cells(EMPTY, c11=2, c22=2)      # mesmas unidades: bloco 1
    x = board_to_x(with_cells(G, c11=2, c22=2))
    kb, v = diag(board, x)
    deg = cell_degrees(kb, v)
    picks = {heuristic_degree(board, kb, v, rng=random.Random(s))[0] for s in range(40)}
    assert picks == {c for c in ((1, 1), (2, 2)) if deg[c] == max(deg[(1, 1)], deg[(2, 2)])}


# -- laço ---------------------------------------------------------------------
@pytest.mark.parametrize("name", list(HEURISTICS))
@pytest.mark.parametrize("row", [2, 4])          # índices das linhas UNSAT
def test_repair_converges_and_preserves(name, row):
    board = load_samples()[row][0]
    original = copy.deepcopy(board)
    assert not solutions_of(board)
    res = repair(board, PerfectSolver(), heuristic=name, verbose=False)
    assert res["solved"] and res["status"] == "solved" and board == original
    assert not violated_in_state(board_to_x(res["board"]), base_kb())
    assert tuple(map(tuple, res["board"])) in all_grids()
    current = copy.deepcopy(original)
    for h in res["history"]:                     # o histórico reconstrói tudo
        assert h["board"] == current
        for clue in h["removed_clues"]:
            r, c = clue["cell"]
            assert current[r - 1][c - 1] == clue["value"] != 0
            current[r - 1][c - 1] = 0
    assert current == res["relaxed_board"]
    assert all(res["board"][r][c] == v for r, row_ in enumerate(current)
               for c, v in enumerate(row_) if v)
    json.dumps(res)


def test_max_iter_respected():
    solver = Fixed(PAIR_X)
    res = repair(PAIR, solver, max_iter=1, verbose=False)
    assert res["status"] == "max_iter" and not res["solved"]
    assert len(solver.seeds) == 1 and res["n_repairs"] == 0
    assert res["clues_preserved"] is None


def test_solver_claim_is_not_trusted_and_relaxes_only_with_proof():
    """Regressão: uma versão anterior do teste exigia relaxar as DUAS pistas de PAIR e
    terminar em ``no_eligible_clues``. Isso era o defeito: só UMA pista
    precisa sair para desfazer o conflito (1,1)=1 × (1,2)=1; relaxar a outra
    seria agir sobre falha do solver, não sobre evidência."""
    res = repair(PAIR, Fixed([0] * 64), verbose=False, max_iter=10)
    assert res["status"] == "no_progress" and not res["solved"]
    assert res["n_repairs"] == 1
    assert sum(v != 0 for row in res["relaxed_board"] for v in row) == 1
    assert res["removed_clues"][0]["justification"]["type"] == "proven_conflict"
    assert len(res["history"]) == 3     # conflito, tentativa, repetição idêntica
    # a afirmação converged=True de um solver que viola a KB não é aceita
    class Liar:
        def solve(self, board, seed=0):
            return {"x": [0] * 64, "converged": True}
    liar = repair(with_cells(EMPTY, c11=1), Liar(), verbose=False, max_iter=2)
    assert liar["history"][0]["solver_result"]["classification"] == "invalid_solution"
    assert not liar["solved"] and liar["n_repairs"] == 0


def test_solver_seeds_are_distinct_and_first_is_base():
    solver = Fixed([0] * 64)
    repair(PAIR, solver, seed=7, verbose=False)
    assert solver.seeds[0] == 7 and len(set(solver.seeds)) == len(solver.seeds)


def test_solver_error_is_reported():
    def boom(board):
        raise RuntimeError("falhou")
    res = repair(PAIR, boom, verbose=False)
    assert res["status"] == "solver_error" and res["error"]["message"] == "falhou"
    assert "RuntimeError" in res["error"]["traceback"]
    to_markdown(res)


def test_invalid_arguments():
    for kwargs in ({"heuristic": "x"}, {"max_iter": 0}, {"k_reset": 0},
                   {"clauses": base_kb()}):
        with pytest.raises(ValueError):
            repair(PAIR, PerfectSolver(), verbose=False, **kwargs)


def test_template_style_callable():
    res = repair(with_cells(EMPTY, c11=1), lambda b: {"board": G},
                 clauses=build_kb(with_cells(EMPTY, c11=1)), verbose=False)
    assert res["solved"] and res["clues_preserved"] == res["clues_total"] == 1


# -- oráculo MaxSAT exato -----------------------------------------------------
@pytest.mark.parametrize("index", range(6))
def test_rc2_hard_soft_matches_bruteforce(index):
    """R1–R4 hard + R5 soft: o ótimo do RC2 é o da força bruta."""
    from pysat.examples.rc2 import RC2
    from pysat.formula import WCNF
    board = load_samples()[index][0]
    dimacs = to_dimacs_clauses(build_kb(board))
    wcnf = WCNF()
    for cl in dimacs[:N_BASE_CLAUSES]:
        wcnf.append(cl)
    for cl in dimacs[N_BASE_CLAUSES:]:
        wcnf.append(cl, weight=1)
    with RC2(wcnf) as rc2:
        assert rc2.compute() is not None
        cost = rc2.cost
    clues = [(r, c) for r in range(4) for c in range(4) if board[r][c]]
    best = max(sum(g[r][c] == board[r][c] for r, c in clues) for g in all_grids())
    assert len(clues) - cost == best


# -- integração real ----------------------------------------------------------
@pytest.mark.parametrize("name", list(HEURISTICS))
def test_lbm_integration(name, tmp_path):
    board = load_samples()[2][0]
    res = repair(board, LBMSolver(), heuristic=name, seed=0, verbose=False)
    assert res["solved"] and tuple(map(tuple, res["board"])) in all_grids()
    # Linha 3 tem dois núcleos de conflito sobrepostos; ``random`` é o baseline
    # e pode escolher uma pista que só desfaz um deles (2 reparos, 2 pistas
    # preservadas, ambos justificados). degree/greedy preservam o ótimo (3).
    if name == "random":
        assert 2 <= res["clues_preserved"] <= 3
    else:
        assert res["clues_preserved"] == 3
    assert res["history"][0]["solver_info"]["trace"]
    assert all(c["justification"]["type"] == "proven_conflict"
               for c in res["removed_clues"])
    again = repair(board, LBMSolver(), heuristic=name, seed=0, verbose=False)
    assert again["board"] == res["board"]
    assert again["removed_clues"] == res["removed_clues"]
    save_json(res, tmp_path / "t.json")
    assert json.loads((tmp_path / "t.json").read_text())["solved"]
    assert "Iteração 1" in to_markdown(res)


@pytest.mark.slow
@pytest.mark.parametrize("name", list(HEURISTICS))
def test_ltn_integration(name):
    res = repair(load_samples()[4][0], LTNSolver(), heuristic=name, seed=0,
                 verbose=False)
    assert res["solved"] and tuple(map(tuple, res["board"])) in all_grids()
    assert res["n_repairs"] == 1 and res["clues_preserved"] == 3
