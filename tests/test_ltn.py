"""Testes do solucionador LTN (sudoku/ltn_solver.py).

A semântica fuzzy é comparada com uma implementação de referência escrita à
mão (tests/reference.py); a solução discreta é validada contra o SAT solver
(PySAT) e a força bruta — nunca apenas contra o próprio solver.
"""
from __future__ import annotations

import math

import ltn
import pytest
import torch
from pysat.solvers import Minisat22

from sudoku import kb
from sudoku import ltn_solver as L
from tests.reference import (all_grids, fuzzy_rules_reference, is_valid_grid,
                             load_samples, respects_clues, solutions_of)

SAMPLES = load_samples()
SAT_SAMPLES = [(b, d) for b, d in SAMPLES if solutions_of(b)]
UNSAT_SAMPLES = [(b, d) for b, d in SAMPLES if not solutions_of(b)]
GRID = [list(r) for r in all_grids()[0]]


def model_from_probs(x):
    m = L.LTNSudoku()
    with torch.no_grad():
        m.x_tensor.copy_(torch.logit(x.clamp(1e-6, 1 - 1e-6)).to(m.x_tensor.device))
    return m


def crisp_model(grid, logit=20.0):
    m = L.LTNSudoku()
    with torch.no_grad():
        m.x_tensor.fill_(-logit)
        for r in range(4):
            for c in range(4):
                m.x_tensor[r, c, grid[r][c] - 1] = logit
    return m


def sat_check(grid, board) -> bool:
    """Validação independente: Minisat com a KB + atribuição do tabuleiro."""
    assumptions = [kb.var_index(r, c, k) * (1 if grid[r - 1][c - 1] == k else -1)
                   for r in range(1, 5) for c in range(1, 5) for k in range(1, 5)]
    with Minisat22(bootstrap_with=kb.to_dimacs_clauses(kb.build_kb(board))) as s:
        return s.solve(assumptions=assumptions)


# ---------------------------------------------------------------- ambiente
def test_ltn_is_ltntorch_not_tensorflow():
    assert hasattr(ltn, "Quantifier") and hasattr(ltn, "fuzzy_ops")
    assert "torch" in ltn.Predicate.__module__ or isinstance(ltn.Predicate(func=lambda a: a), torch.nn.Module)
    # A API ilustrativa do ENUNCIADO não existe no LTNtorch (por isso R1 foi reescrita).
    assert not hasattr(ltn, "Exists") and not hasattr(ltn, "eq")


# ---------------------------------------------------------------- grounding
def test_x_block_matches_kb_block_cells():
    m = L.LTNSudoku()
    with torch.no_grad():
        m.x_tensor.normal_()
    for b in range(4):
        cells = kb.block_cells(b + 1)
        for i, (r, c) in enumerate(cells):
            dr, dc = divmod(i, 2)
            for k in range(4):
                t = lambda v: torch.tensor([[float(v)]])
                assert torch.allclose(m.x_block(t(b), t(dr), t(dc), t(k)),
                                      m.x(t(r - 1), t(c - 1), t(k)))


def test_predicate_grounding_shapes():
    m = L.LTNSudoku()
    v = L.make_variables()
    x = ltn.Predicate(func=lambda r, c, k: m.x(r, c, k))
    xb = ltn.Predicate(func=lambda b, dr, dc, k: m.x_block(b, dr, dc, k))
    out = x(v["r"], v["c"], v["k"])
    assert out.value.shape == (4, 4, 4) and out.free_vars == ["r", "c", "k"]
    assert torch.allclose(out.value, torch.sigmoid(m.x_tensor))
    assert xb(v["b"], v["dr"], v["dc"], v["k"]).value.shape == (4, 2, 2, 4)
    assert L.eq(v["k1"], v["k2"]).value.cpu().tolist() == torch.eye(4).tolist()


# ---------------------------------------------------------------- regras
def test_all_four_rules_are_scalars_in_unit_interval():
    m = L.LTNSudoku()
    with torch.no_grad():
        m.x_tensor.normal_()
    rules = L.compute_rules(m)
    assert set(rules) == {"R1", "R2", "R3", "R4"}
    for v in rules.values():
        assert v.shape == torch.Size([]) and 0.0 <= float(v) <= 1.0


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("p_e,p_f", [(2, 4), (2, 2), (6, 3)])
def test_rules_match_independent_reference_semantics(seed, p_e, p_f):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(4, 4, 4, generator=g)
    m = model_from_probs(x)
    got = L.compute_rules(m, ops=L.FuzzyOps(p_forall=p_f, p_exists=p_e))
    ref = fuzzy_rules_reference(torch.sigmoid(m.x_tensor.detach()).cpu(), p_e=p_e, p_f=p_f)
    for name in ("R1", "R2", "R3", "R4"):
        # tolerância cobre o eps de estabilidade (pi_0/pi_1) do LTNtorch
        assert float(got[name]) == pytest.approx(float(ref[name]), abs=2e-3), name


def test_crisp_valid_grid_scores_equally_on_all_rules():
    rules = L.compute_rules(crisp_model(GRID))
    expected = 4 ** (-1 / L.P_EXISTS)           # Exists de um one-hot de 4
    for v in rules.values():
        assert float(v) == pytest.approx(expected, abs=2e-3)


def test_each_rule_detects_its_own_violation():
    valid = {k: float(v) for k, v in L.compute_rules(crisp_model(GRID)).items()}
    # blocos quebrados, linhas/colunas/células intactas
    swapped = [GRID[0], GRID[2], GRID[1], GRID[3]]
    r = {k: float(v) for k, v in L.compute_rules(crisp_model(swapped)).items()}
    assert r["R4"] < valid["R4"] - 0.1
    for k in ("R1", "R2", "R3"):
        assert r[k] == pytest.approx(valid[k], abs=1e-4)
    # colunas quebradas, linhas intactas: linha 2 = rotação da linha 1
    bad_col = [row[:] for row in GRID]
    bad_col[1] = GRID[0][1:] + GRID[0][:1]       # linha 2 = rotação da linha 1
    r = {k: float(v) for k, v in L.compute_rules(crisp_model(bad_col)).items()}
    assert r["R3"] < valid["R3"] - 0.1 and r["R2"] == pytest.approx(valid["R2"], abs=1e-4)
    # célula com dois valores: viola R1 (no máximo um)
    m = crisp_model(GRID)
    with torch.no_grad():
        m.x_tensor[0, 0, :] = 20.0
    assert float(L.compute_rules(m)["R1"]) < valid["R1"] - 0.05
    # célula vazia (nenhum valor): viola R1 (pelo menos um)
    m = crisp_model(GRID)
    with torch.no_grad():
        m.x_tensor[0, 0, :] = -20.0
    assert float(L.compute_rules(m)["R1"]) < valid["R1"] - 0.01


# ---------------------------------------------------------------- perda
def test_loss_is_finite_matches_definition_and_has_valid_gradients():
    board = SAMPLES[0][0]
    m = L.LTNSudoku()
    with torch.no_grad():
        m.x_tensor.normal_(0, 0.1)
    loss, sat, rules, l_pre = L.ltn_loss(m, board, lambda_prefilled=10.0, return_parts=True)
    assert torch.isfinite(loss)
    manual_sat = 1 - torch.stack(list(rules.values())).sub(1).neg().pow(2).mean().sqrt()
    assert float(sat) == pytest.approx(float(manual_sat), abs=2e-3)
    assert float(loss) == pytest.approx(float(1 - sat + 10.0 * l_pre), abs=1e-6)
    loss.backward()
    grad = m.x_tensor.grad
    assert grad is not None and grad.shape == (4, 4, 4)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_each_rule_has_gradient_wrt_all_64_parameters():
    m = L.LTNSudoku()
    with torch.no_grad():
        m.x_tensor.normal_(0, 0.5)
    for name in ("R1", "R2", "R3", "R4"):
        m.x_tensor.grad = None
        L.compute_rules(m)[name].backward()
        g = m.x_tensor.grad
        assert torch.isfinite(g).all() and (g != 0).all(), name


def test_prefilled_loss():
    board = SAMPLES[0][0]
    m = crisp_model(solutions_of(board)[0])
    assert float(L.prefilled_loss(m.x_tensor, board)) < 1e-12
    m = L.LTNSudoku()  # sigmoid(0) = 0,5 em todas as pistas
    p = sum(v != 0 for row in board for v in row)
    assert float(L.prefilled_loss(m.x_tensor, board)) == pytest.approx(0.25 * p)


# ---------------------------------------------------------------- extração
def test_extract_solution_uses_argmax_and_preserves_clues():
    board = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
    wrong = [[(v % 4) + 1 for v in row] for row in GRID]   # discorda de tudo
    m = crisp_model(wrong)
    out = L.extract_solution(m, board)
    for r in range(4):
        for c in range(4):
            assert out[r][c] == (board[r][c] or wrong[r][c])
    assert L.raw_argmax(m) == wrong


# ---------------------------------------------------------------- treino
@pytest.mark.parametrize("board,diff", SAT_SAMPLES)
def test_solve_finds_valid_solution_on_satisfiable_samples(board, diff):
    res = L.solve(board, seed=0)
    assert res["converged"], (diff, res["n_viol"])
    out = res["board"]
    assert is_valid_grid(out)                         # força bruta
    assert respects_clues(out, board)
    assert tuple(map(tuple, out)) in set(solutions_of(board))
    assert sat_check(out, board)                      # Minisat
    assert res["n_viol"] == 0 and res["clues_learned"]


def test_training_improves_satisfaction_and_reduces_loss():
    res = L.solve(SAMPLES[0][0], seed=0, early_stop=False, max_iter=300,
                  log_every=10, check_every=10)
    tr = res["trace"]
    assert tr[0]["iter"] == 10 and tr[-1]["iter"] == 300
    assert tr[-1]["sat"] > tr[0]["sat"] + 0.05
    assert tr[-1]["loss"] < tr[0]["loss"]
    assert all(math.isfinite(t["loss"]) for t in tr)


def test_solve_is_deterministic_for_a_seed():
    a = L.solve(SAMPLES[5][0], seed=3, max_iter=200, early_stop=False)
    b = L.solve(SAMPLES[5][0], seed=3, max_iter=200, early_stop=False)
    assert a["board"] == b["board"] and a["sat"] == b["sat"]
    assert torch.equal(a["model"].x_tensor, b["model"].x_tensor)


@pytest.mark.parametrize("board,diff", UNSAT_SAMPLES)
def test_unsatisfiable_samples_are_reported_as_failures(board, diff):
    res = L.solve(board, seed=0, max_iter=200)
    assert not res["converged"] and res["n_viol"] > 0
    assert not sat_check(res["board"], board)
    assert respects_clues(res["board"], board)        # pistas mantidas mesmo assim


@pytest.mark.slow
def test_solve_on_random_generated_puzzles():
    """Puzzles gerados a partir de grades válidas, 4 a 8 pistas (sementes fixas)."""
    import random
    rng = random.Random(7)
    grids = all_grids()
    failures = []
    for i in range(12):
        g = rng.choice(grids)
        keep = set(rng.sample(range(16), rng.choice([4, 6, 8])))
        board = [[g[r][c] if r * 4 + c in keep else 0 for c in range(4)] for r in range(4)]
        res = L.solve(board, seed=0)
        if res["converged"]:
            assert sat_check(res["board"], board) and respects_clues(res["board"], board)
        else:
            failures.append(board)
    # Registro honesto: o LTN é heurístico; aceitamos no máximo 1 falha em 12.
    assert len(failures) <= 1, failures


@pytest.mark.parametrize("bad", [[[0] * 4] * 3, [[9, 0, 0, 0]] + [[0] * 4] * 3])
def test_solve_rejects_invalid_boards(bad):
    with pytest.raises(ValueError):
        L.solve(bad)
