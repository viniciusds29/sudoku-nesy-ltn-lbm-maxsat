"""Testes do LBM (energia lógica + Simulated Annealing / Metropolis-Hastings).

As verificações usam referências independentes do código testado: avaliação
literal-a-literal escrita aqui, as 288 grades por força bruta
(``tests/reference.py``) e o Minisat (PySAT). ``sudoku.lbm_solver`` não importa
torch/LTN, então estes testes rodam sem torch (exceto o import de
``tests.reference``, que o carrega para as regras fuzzy do LTN).
"""
from __future__ import annotations

import itertools
import math
import random
import warnings
from collections import Counter

import numpy as np
import pytest
from pysat.solvers import Minisat22

from sudoku import kb
from sudoku.lbm_solver import (
    DEFAULT_MOVE_PROBS, LogicalBoltzmannMachine, draw_move, acceptance_probability,
    board_to_state, board_violations, log_acceptance, move_flips,
    proposal_probability, solve, state_to_board, temperature_schedule)
from tests.reference import all_grids, is_valid_grid, load_samples, solutions_of

EMPTY = [[0] * 4 for _ in range(4)]
SAMPLES = load_samples()
SAT_IDX = [0, 1, 3, 5]  # linhas satisfatíveis de sample_boards.csv
UNSAT_IDX = [2, 4]


# ---------------------------------------------------------------------------
# Auxiliares independentes
# ---------------------------------------------------------------------------
def grid_to_x(grid) -> np.ndarray:
    x = np.zeros(64, dtype=np.uint8)
    for r in range(4):
        for c in range(4):
            x[16 * r + 4 * c + grid[r][c] - 1] = 1
    return x


def ref_violated(clauses, x) -> list:
    """Índices das cláusulas violadas, avaliando literais à mão."""
    out = []
    for i, cl in enumerate(clauses):
        sat = False
        for (r, c, k, s) in cl:
            bit = int(x[16 * (r - 1) + 4 * (c - 1) + (k - 1)])
            if (bit == 1) == (s == +1):
                sat = True
                break
        if not sat:
            out.append(i)
    return out


def minisat_accepts_x(x, board) -> bool:
    assum = [(v + 1) * (1 if x[v] else -1) for v in range(64)]
    with Minisat22(bootstrap_with=kb.to_dimacs_clauses(kb.build_kb(board))) as s:
        return s.solve(assumptions=assum)


def random_x(rng, p=0.5):
    return (rng.random(64) < p).astype(np.uint8)


@pytest.fixture(scope="module")
def lbm_empty():
    return LogicalBoltzmannMachine.from_board(EMPTY)


# ---------------------------------------------------------------------------
# 1. Matemática: penalidade de cláusula
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lits", [
    [(1, 1, 1, +1)],
    [(1, 1, 1, -1)],
    [(1, 1, 1, +1), (1, 1, 2, +1)],
    [(1, 1, 1, -1), (1, 1, 2, -1)],
    [(1, 1, 1, +1), (1, 1, 2, -1), (1, 1, 3, +1)],
])
def test_clause_penalty_truth_table_is_violation_indicator(lits):
    """φ = Π(1 − val(ℓ)) vale 1 sse TODOS os literais são falsos, senão 0."""
    lbm = LogicalBoltzmannMachine([lits], lam=1.0)
    for bits in itertools.product([0, 1], repeat=3):
        x = np.zeros(64)
        x[:3] = bits                      # variáveis (1,1,1), (1,1,2), (1,1,3)
        all_false = all((bits[k - 1] == 1) != (s == +1) for (_, _, k, s) in lits)
        assert lbm.clause_violation(x, 0) == (1.0 if all_false else 0.0)


def test_satisfied_clause_with_false_literals_has_zero_penalty():
    """Verificação: cláusula satisfeita por UM literal tem φ = 0 mesmo que os
    outros literais sejam falsos (a soma de falsidades daria > 0)."""
    cl = [(1, 1, 1, +1), (1, 1, 2, +1), (1, 1, 3, +1)]
    lbm = LogicalBoltzmannMachine([cl], lam=1.0)
    x = np.zeros(64)
    x[0] = 1                              # só o primeiro literal é verdadeiro
    assert lbm.clause_violation(x, 0) == 0.0
    assert sum(1 - v for v in (1, 0, 0)) == 2      # o que uma "soma" penalizaria


def test_fractional_state_uses_product_formula():
    lbm = LogicalBoltzmannMachine([[(1, 1, 1, +1), (1, 1, 2, -1)]], lam=1.0)
    x = np.zeros(64)
    x[0], x[1] = 0.25, 0.5
    assert lbm.clause_violation(x, 0) == pytest.approx((1 - 0.25) * (1 - (1 - 0.5)))


def test_clause_violation_matches_vector_and_reference_on_real_kb(lbm_empty):
    rng = np.random.default_rng(0)
    clauses = lbm_empty.clauses
    for _ in range(20):
        x = random_x(rng, 0.3)
        phi = lbm_empty.clause_penalties(x)
        assert set(np.unique(phi)) <= {0.0, 1.0}
        assert [i for i in range(len(clauses)) if phi[i] == 1.0] == ref_violated(clauses, x)
        for i in rng.integers(0, len(clauses), 10):
            assert lbm_empty.clause_violation(x, int(i)) == phi[i]


# ---------------------------------------------------------------------------
# 2. Matemática: energia
# ---------------------------------------------------------------------------
def test_all_288_valid_grids_have_zero_energy_on_empty_board(lbm_empty):
    for g in all_grids():
        x = grid_to_x(g)
        assert lbm_empty.energy(x) == 0.0
        assert lbm_empty.is_solution(x)


def test_energy_is_lambda_times_ref_violations():
    rng = np.random.default_rng(1)
    for lam in (0.5, 1.0, 10.0):
        lbm = LogicalBoltzmannMachine.from_board(SAMPLES[0][0], lam=lam)
        for _ in range(30):
            x = random_x(rng, rng.choice([0.1, 0.25, 0.5]))
            n = len(ref_violated(lbm.clauses, x))
            assert lbm.n_violations(x) == n
            assert lbm.energy(x) == pytest.approx(lam * n)


def test_lambda_scales_energy_linearly_and_keeps_distribution_ordering():
    x = random_x(np.random.default_rng(2), 0.3)
    e1 = LogicalBoltzmannMachine.from_board(EMPTY, lam=1.0).energy(x)
    e7 = LogicalBoltzmannMachine.from_board(EMPTY, lam=7.0).energy(x)
    assert e7 == pytest.approx(7.0 * e1) and e1 > 0


def test_energy_split_rules_plus_clues_and_separate_clue_weight():
    board = SAMPLES[0][0]
    lbm = LogicalBoltzmannMachine.from_board(board, lam=10.0, lam_clue=3.0)
    rng = np.random.default_rng(3)
    for _ in range(20):
        x = random_x(rng, 0.3)
        viol = ref_violated(lbm.clauses, x)
        n_rule = sum(1 for i in viol if i < kb.N_BASE_CLAUSES)
        n_clue = len(viol) - n_rule
        assert lbm.energy_rules(x) == pytest.approx(10.0 * n_rule)
        assert lbm.energy_clues(x) == pytest.approx(3.0 * n_clue)
        assert lbm.energy(x) == pytest.approx(lbm.energy_rules(x) + lbm.energy_clues(x))


def test_clue_violation_adds_exactly_one_clause_to_energy():
    """Grade válida que contradiz uma pista: energia das regras 0, das pistas λ."""
    board = [[1, 0, 0, 0]] + [[0] * 4 for _ in range(3)]
    g = next(g for g in all_grids() if g[0][0] != 1)
    lbm = LogicalBoltzmannMachine.from_board(board, lam=10.0)
    x = grid_to_x(g)
    assert lbm.energy_rules(x) == 0.0
    assert lbm.energy_clues(x) == 10.0
    assert lbm.violations_by_label(x) == {"R5": 1}
    assert not lbm.is_solution(x)


def test_solutions_have_minimum_energy_zero_and_respect_clues():
    for i in SAT_IDX:
        board = SAMPLES[i][0]
        lbm = LogicalBoltzmannMachine.from_board(board)
        sols = solutions_of(board)
        assert sols
        for g in sols:
            x = grid_to_x(g)
            assert lbm.energy(x) == 0.0 and lbm.is_solution(x)
        # grades válidas que NÃO respeitam as pistas têm energia > 0
        others = [g for g in all_grids() if g not in sols]
        assert all(lbm.energy(grid_to_x(g)) > 0 for g in others)


def test_unsat_boards_have_strictly_positive_minimum_energy():
    for i in UNSAT_IDX:
        board = SAMPLES[i][0]
        lbm = LogicalBoltzmannMachine.from_board(board)
        assert solutions_of(board) == []
        assert min(lbm.energy(grid_to_x(g)) for g in all_grids()) > 0
        with Minisat22(bootstrap_with=kb.to_dimacs_clauses(kb.build_kb(board))) as s:
            assert not s.solve()


def test_low_energy_is_not_validity():
    """Com λ minúsculo a energia fica ~0, mas o estado continua inválido."""
    lbm = LogicalBoltzmannMachine.from_board(EMPTY, lam=1e-6)
    x = grid_to_x(all_grids()[0])
    x[0] ^= 1                                   # um bit invertido
    assert lbm.energy(x) < 1e-4
    assert not lbm.is_solution(x) and lbm.n_violations(x) > 0


def test_flipping_one_bit_of_a_solution_off_violates_four_distinct_alo_clauses(lbm_empty):
    g = all_grids()[5]
    x = grid_to_x(g)
    x[0 if g[0][0] == 1 else 4 * 0 + (g[0][0] - 1)] ^= 1      # apaga o 1 da célula (1,1)
    assert lbm_empty.n_violations(x) == 4       # ALO da célula, linha, coluna e bloco
    assert lbm_empty.energy(x) == 40.0


def test_n_violations_equals_minisat_verdict_on_complete_assignments():
    rng = np.random.default_rng(4)
    board = SAMPLES[3][0]
    lbm = LogicalBoltzmannMachine.from_board(board)
    sol = grid_to_x(solutions_of(board)[0])
    cases = [sol] + [random_x(rng, 0.25) for _ in range(40)]
    for _ in range(40):                          # perturbações da solução
        y = sol.copy()
        for v in rng.integers(0, 64, int(rng.integers(1, 4))):
            y[v] ^= 1
        cases.append(y)
    for x in cases:
        assert lbm.is_solution(x) == minisat_accepts_x(x, board)
        assert lbm.n_violations(x) == len(ref_violated(lbm.clauses, x))


def test_lbm_reuses_the_mission1_kb_exactly():
    for board, _ in SAMPLES:
        lbm = LogicalBoltzmannMachine.from_board(board)
        assert lbm.clauses == kb.build_kb(board)
        assert len(lbm.clauses) == 448 + sum(v != 0 for row in board for v in row)


def test_violations_by_rule_labels_follow_kb_order():
    lbm = LogicalBoltzmannMachine.from_board(EMPTY)
    assert Counter(lbm.labels) == {"R1": 112, "R2": 112, "R3": 112, "R4": 112}
    g = all_grids()[0]
    x = grid_to_x(g)
    x[16 * 0 + 4 * 0 + (g[0][0] - 1)] = 0                      # célula (1,1) vazia
    by_rule = lbm.violations_by_label(x)
    assert by_rule == {"R1": 1, "R2": 1, "R3": 1, "R4": 1}


def test_duplicate_clauses_distinct_count():
    """As 64 cláusulas repetidas de R4 contam 2× em n_violations (448) e 1× no distinto (384)."""
    lbm = LogicalBoltzmannMachine.from_board(EMPTY)
    assert len({lbm._keys[i] for i in range(len(lbm.clauses))}) == 384
    rng = np.random.default_rng(5)
    for _ in range(30):
        x = random_x(rng, 0.3)
        viol = ref_violated(lbm.clauses, x)
        keys = Counter(frozenset(tuple(l) for l in lbm.clauses[i]) for i in viol)
        assert lbm.n_violations(x) - lbm.n_violations_distinct(x) == sum(v - 1 for v in keys.values())
        assert lbm.n_violations_distinct(x) == len(keys)


# ---------------------------------------------------------------------------
# 3. Validação de entrada e conversões
# ---------------------------------------------------------------------------
def test_state_validation_errors(lbm_empty):
    with pytest.raises(ValueError):
        lbm_empty.energy(np.zeros(63))
    with pytest.raises(ValueError):
        lbm_empty.energy(np.full(64, np.nan))
    with pytest.raises(ValueError):
        lbm_empty.energy(np.full(64, 1.5))
    with pytest.raises(ValueError):
        lbm_empty.n_violations(np.full(64, 0.5))      # contagem exige binário
    with pytest.raises(ValueError):
        LogicalBoltzmannMachine([[(1, 1, 1, +1)]], lam=0.0)
    with pytest.raises(ValueError):
        LogicalBoltzmannMachine([[(1, 1, 1, +1)]], lam=float("inf"))
    with pytest.raises(ValueError):
        LogicalBoltzmannMachine([[]])
    with pytest.raises(ValueError):
        LogicalBoltzmannMachine([[(1, 1, 5, +1)]])
    with pytest.raises(ValueError):
        LogicalBoltzmannMachine.from_board([[0] * 3] * 4)


def test_board_state_roundtrip_and_clue_preservation():
    for g in all_grids()[:20]:
        x = board_to_state(g, noise=0.0)
        assert x.dtype == np.uint8 and x.sum() == 16
        assert state_to_board(x, EMPTY) == [list(r) for r in g]
    board = SAMPLES[0][0]
    rng = np.random.default_rng(6)
    x = board_to_state(board, noise=0.3, rng=rng, fill_empty="random")
    out = state_to_board(np.zeros(64), board)           # tudo zero: só pistas sobrevivem
    for r in range(4):
        for c in range(4):
            assert out[r][c] == board[r][c]
    assert x.shape == (64,) and set(np.unique(x)) <= {0, 1}


def test_board_to_state_noise_and_validation():
    board = SAMPLES[0][0]
    x0 = board_to_state(board, noise=0.0, fill_empty="zeros")
    assert x0.sum() == sum(v != 0 for row in board for v in row)
    rng = np.random.default_rng(7)
    flips = [int((board_to_state(board, 0.1, rng) != x0).sum()) for _ in range(200)]
    assert 4.0 < np.mean(flips) < 9.0                   # E = 64·0,1 = 6,4
    assert np.array_equal(board_to_state(board, 0.1, np.random.default_rng(1)),
                          board_to_state(board, 0.1, np.random.default_rng(1)))
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            board_to_state(board, noise=bad)
    with pytest.raises(ValueError):
        board_to_state(board, fill_empty="x")
    with pytest.raises(ValueError):
        board_to_state([[9, 0, 0, 0]] + [[0] * 4] * 3)
    with pytest.raises(ValueError):
        state_to_board(np.zeros(10), board)


def test_state_to_board_marks_uncommitted_cells_as_zero():
    x = np.zeros(64, dtype=np.uint8)
    x[0] = 1                                            # (1,1)=1
    x[4] = x[5] = 1                                     # (1,2): dois bits
    out = state_to_board(x, EMPTY)
    assert out[0][0] == 1 and out[0][1] == 0 and out[0][2] == 0


# ---------------------------------------------------------------------------
# 4. Metropolis-Hastings: aceitação, resfriamento, propostas
# ---------------------------------------------------------------------------
def test_acceptance_downhill_always_and_uphill_is_boltzmann():
    assert acceptance_probability(-5.0, 1.0) == 1.0
    assert acceptance_probability(0.0, 1.0) == 1.0
    for d, t in [(10.0, 5.0), (3.0, 0.7), (20.0, 100.0)]:
        assert acceptance_probability(d, t) == pytest.approx(math.exp(-d / t))
    assert acceptance_probability(10.0, 1.0) < acceptance_probability(10.0, 10.0)


def test_acceptance_numerically_safe():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert acceptance_probability(1e300, 1e-300) == 0.0         # underflow limpo
        assert acceptance_probability(-1e300, 1e-300) == 1.0        # sem overflow
        assert acceptance_probability(5.0, 1e-12) == 0.0
        assert log_acceptance(-1e9, 1e-9) == 0.0
        assert math.isfinite(log_acceptance(1e9, 1.0))
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            acceptance_probability(1.0, bad)


def test_hastings_correction_term_enters_acceptance():
    """α = min(1, e^{-ΔE/T}·q(x|x')/q(x'|x)): a razão de propostas é respeitada."""
    assert acceptance_probability(2.0, 1.0, math.log(2.0)) == pytest.approx(2 * math.exp(-2.0))
    assert acceptance_probability(0.0, 1.0, math.log(2.0)) == 1.0
    assert acceptance_probability(0.0, 1.0, math.log(0.25)) == pytest.approx(0.25)
    assert acceptance_probability(0.0, 1.0, -math.inf) == 0.0


def test_temperature_schedule_shapes():
    for kind in ("geometric", "linear"):
        t = temperature_schedule(101, 9.0, 0.5, kind)
        assert t[0] == pytest.approx(9.0) and t[-1] == pytest.approx(0.5)
        assert np.all(np.diff(t) < 0) and np.all(t > 0) and np.all(np.isfinite(t))
    g = temperature_schedule(11, 8.0, 2.0, "geometric")
    assert np.allclose(g[1:] / g[:-1], g[1] / g[0])
    assert temperature_schedule(1, 3.0, 1.0)[0] == 3.0
    assert np.all(temperature_schedule(5, 2.0, 2.0) == 2.0)
    for args in [(0, 1.0, 0.5), (10, 0.5, 1.0), (10, 1.0, 0.0), (10, float("inf"), 1.0)]:
        with pytest.raises(ValueError):
            temperature_schedule(*args)
    with pytest.raises(ValueError):
        temperature_schedule(10, 1.0, 0.5, "cosine")


def test_proposal_is_symmetric_by_enumeration():
    """q(x'|x) = q(x|x') calculado por enumeração EXATA de todos os movimentos
    — inclusive em estados que não são one-hot (garante correção de Hastings = 0)."""
    rng = np.random.default_rng(8)
    checked = 0
    for _ in range(25):
        x = random_x(rng, rng.choice([0.0, 0.25, 0.5, 1.0]))
        if rng.random() < 0.5:                          # estados one-hot por célula
            x = grid_to_x(all_grids()[int(rng.integers(0, 288))])
        xl = [int(v) for v in x]
        proposals = []
        for kind, a, b in [("flip", int(rng.integers(64)), 0),
                           ("reassign", int(rng.integers(16)), int(rng.integers(4))),
                           ("swap", 3, 11), ("swap", int(rng.integers(8)), 8 + int(rng.integers(8)))]:
            y = xl[:]
            for v in move_flips(kind, xl, a, b):
                y[v] ^= 1
            proposals.append(y)
        for y in proposals:
            qxy, qyx = proposal_probability(xl, y), proposal_probability(y, xl)
            assert qxy == pytest.approx(qyx) and qxy > 0
            checked += 1
    assert checked >= 100


def test_sampler_draws_moves_with_the_distribution_assumed_by_the_proof():
    """``draw_move`` (usada pelo amostrador) deve ter exatamente a distribuição que
    ``proposal_probability`` supõe: sem isso a prova de simetria não vale."""
    rng = np.random.default_rng(10)
    n = 400_000
    p_flip, p_re, p_sw = DEFAULT_MOVE_PROBS
    U = rng.random((n, 3)).tolist()
    cnt = Counter(draw_move(u0, u1, u2, p_flip, p_flip + p_re) for u0, u1, u2 in U)
    expected = {}
    for a in range(64):
        expected[("flip", a, 0)] = p_flip / 64
    for a in range(16):
        for b in range(4):
            expected[("reassign", a, b)] = p_re / 64
    for a in range(16):
        for b in range(16):
            if a != b:
                expected[("swap", a, b)] = p_sw / 240
    assert set(cnt) <= set(expected) and len(expected) == 64 + 64 + 240
    for key, p in expected.items():
        sd = math.sqrt(p * (1 - p) / n)
        assert abs(cnt.get(key, 0) / n - p) < 6 * sd, key
    assert sum(expected.values()) == pytest.approx(1.0)


def test_proposal_total_probability_is_one_and_chain_is_connected(lbm_empty):
    x = [0] * 64
    ys = {tuple(x)}
    total = proposal_probability(x, x)
    for v in range(64):                                 # vizinhos de Hamming 1
        y = x[:]
        y[v] = 1
        q = proposal_probability(x, y)
        assert q >= DEFAULT_MOVE_PROBS[0] / 64          # alcançável por flip ⇒ ergódico
        total += q
        ys.add(tuple(y))
    assert total <= 1.0 + 1e-12
    for bad in [(0.5, 0.5), (0.0, 0.5, 0.5), (0.6, 0.6, 0.0), (-0.1, 0.6, 0.5)]:
        with pytest.raises(ValueError):
            proposal_probability(x, x, bad)


def test_moves_preserve_binary_state_and_validity_of_one_hot():
    rng = random.Random(9)
    x = [int(v) for v in grid_to_x(all_grids()[3])]
    for _ in range(300):
        kind = rng.choice(["reassign", "swap"])
        if kind == "reassign":
            fl = move_flips(kind, x, rng.randrange(16), rng.randrange(4))
        else:
            a, b = rng.sample(range(16), 2)
            fl = move_flips(kind, x, a, b)
        for v in fl:
            x[v] ^= 1
        assert all(sum(x[4 * c:4 * c + 4]) == 1 for c in range(16))   # segue one-hot
    with pytest.raises(ValueError):
        move_flips("teleport", x, 0)


# ---------------------------------------------------------------------------
# 5. Simulated Annealing: comportamento e contabilidade
# ---------------------------------------------------------------------------
def _run(lbm, board, seed, **kw):
    rng = np.random.default_rng(seed)
    x0 = board_to_state(board, 0.1, rng, "random")
    return lbm.run_sa(x0, rng=rng, seed=seed, **kw)


def test_reproducibility_same_seed_identical_and_different_seed_differs():
    board = SAMPLES[0][0]
    lbm = LogicalBoltzmannMachine.from_board(board)
    kw = dict(n_steps=3000, stop_when_valid=False, log_every=100)
    a, b, c = _run(lbm, board, 5, **kw), _run(lbm, board, 5, **kw), _run(lbm, board, 6, **kw)
    assert np.array_equal(a.x_final, b.x_final) and np.array_equal(a.x_best, b.x_best)
    assert a.history == b.history and a.accepted == b.accepted
    assert a.history != c.history
    s1 = solve(board, n_restarts=2, n_steps=2000, seed=11)
    s2 = solve(board, n_restarts=2, n_steps=2000, seed=11)
    s3 = solve(board, n_restarts=2, n_steps=2000, seed=12)
    assert np.array_equal(s1["x"], s2["x"]) and s1["trace"] == s2["trace"]
    assert s1["trace"] != s3["trace"]


def test_step_budget_is_respected_and_counters_add_up():
    board = SAMPLES[1][0]
    lbm = LogicalBoltzmannMachine.from_board(board)
    for n in (1, 2, 137, 4097):
        r = _run(lbm, board, 0, n_steps=n, stop_when_valid=False, tau_init=2.0,
                 tau_final=1.0, log_every=50)
        assert r.steps == n
        assert r.accepted + r.rejected + r.null_moves == n
        assert r.history[0]["step"] == 0 and r.history[-1]["step"] == n
        assert r.stop_reason == "max_steps"


def test_logging_content_and_monotonicity():
    board = SAMPLES[0][0]
    lbm = LogicalBoltzmannMachine.from_board(board)
    r = _run(lbm, board, 1, n_steps=5000, log_every=250, stop_when_valid=False)
    keys = {"step", "tau", "energy", "best_energy", "n_viol", "n_viol_best",
            "accepted", "rejected", "null"}
    assert all(keys <= set(h) for h in r.history)
    steps = [h["step"] for h in r.history]
    assert steps == sorted(set(steps)) and len(r.history) == 5000 // 250 + 1
    best = [h["best_energy"] for h in r.history]
    assert all(b2 <= b1 for b1, b2 in zip(best, best[1:]))
    taus = [h["tau"] for h in r.history]
    assert all(t2 <= t1 for t1, t2 in zip(taus, taus[1:]))
    assert r.e_init == r.history[0]["energy"] and r.n_viol_init == r.history[0]["n_viol"]
    assert r.seed == 1 and r.tau_init == 9.0 and r.tau_final == 6.0
    for h in r.history:                                  # energia = λ · violações (pesos iguais)
        assert h["energy"] == pytest.approx(10.0 * h["n_viol"])
        assert h["best_energy"] == pytest.approx(10.0 * h["n_viol_best"])


def test_no_invalid_numbers_and_energy_bookkeeping_is_exact():
    board = SAMPLES[3][0]
    for lam, lam_clue in [(10.0, None), (3.7, 1.3), (0.01, 50.0)]:
        lbm = LogicalBoltzmannMachine.from_board(board, lam=lam, lam_clue=lam_clue)
        r = _run(lbm, board, 2, n_steps=6000, stop_when_valid=False, tau_init=lam,
                 tau_final=lam / 3)
        assert r.energy_drift < 1e-6
        assert r.e_final == pytest.approx(lbm.energy(r.x_final))
        assert r.e_best == pytest.approx(lbm.energy(r.x_best))
        assert r.n_viol_best == len(ref_violated(lbm.clauses, r.x_best))
        assert r.e_best <= r.e_init + 1e-9 and r.e_best <= r.e_final + 1e-9
        vals = [v for h in r.history for k, v in h.items() if isinstance(v, float)]
        assert vals and all(math.isfinite(v) for v in vals)
        assert set(np.unique(r.x_final)) <= {0, 1} and r.x_final.dtype == np.uint8


def test_very_low_temperature_never_accepts_uphill_moves():
    board = SAMPLES[0][0]
    lbm = LogicalBoltzmannMachine.from_board(board)
    r = _run(lbm, board, 3, n_steps=5000, tau_init=1e-3, tau_final=1e-3,
             stop_when_valid=False, log_every=25)
    energies = [h["energy"] for h in r.history]
    assert all(e2 <= e1 + 1e-9 for e1, e2 in zip(energies, energies[1:]))   # só desce/fica
    assert r.e_final == r.e_best


def test_very_high_temperature_accepts_nearly_every_proposal():
    board = SAMPLES[0][0]
    lbm = LogicalBoltzmannMachine.from_board(board)
    r = _run(lbm, board, 3, n_steps=4000, tau_init=1e7, tau_final=1e7, stop_when_valid=False)
    assert r.accepted / (r.accepted + r.rejected) > 0.999


def test_temperature_controls_typical_energy():
    board = SAMPLES[0][0]
    lbm = LogicalBoltzmannMachine.from_board(board)
    mean_e = {}
    for T in (4.0, 12.0, 40.0):
        r = _run(lbm, board, 4, n_steps=20000, tau_init=T, tau_final=T, stop_when_valid=False,
                 collect_every=50, collect_after=5000)
        mean_e[T] = np.mean(r.sample_energies)
    assert mean_e[4.0] < mean_e[12.0] < mean_e[40.0]


def test_start_from_valid_solution_stops_immediately():
    board = SAMPLES[0][0]
    lbm = LogicalBoltzmannMachine.from_board(board)
    x = grid_to_x(solutions_of(board)[0])
    r = lbm.run_sa(x, n_steps=1000, seed=0)
    assert r.steps == 0 and r.converged and r.stop_reason == "solved" and r.e_best == 0.0
    r2 = lbm.run_sa(x, n_steps=300, seed=0, stop_when_valid=False)
    assert r2.steps == 300 and r2.e_best == 0.0           # best nunca piora


def test_sa_invalid_arguments():
    lbm = LogicalBoltzmannMachine.from_board(EMPTY)
    x = np.zeros(64, dtype=np.uint8)
    with pytest.raises(ValueError):
        lbm.run_sa(x, n_steps=0)
    with pytest.raises(ValueError):
        lbm.run_sa(x, n_steps=10, tau_init=1.0, tau_final=2.0)
    with pytest.raises(ValueError):
        lbm.run_sa(x, n_steps=10, move_probs=(0.0, 0.5, 0.5))
    with pytest.raises(ValueError):
        lbm.run_sa(np.full(64, 0.5), n_steps=10)
    with pytest.raises(ValueError):
        lbm.run_sa(x, n_steps=10, log_every=0)
    with pytest.raises(TypeError):
        lbm.run_sa(x, n_steps=10, rng=123)


def test_template_sample_interface():
    board = SAMPLES[0][0]
    lbm = LogicalBoltzmannMachine.from_board(board)
    best_x, best_e, trace = lbm.sample(board_to_state(board, 0.1, np.random.default_rng(0), "random"),
                                       n_steps=2000, rng=np.random.default_rng(0))
    assert best_x.shape == (64,) and best_e == lbm.energy(best_x)
    assert isinstance(trace, list) and trace[0]["step"] == 0


# ---------------------------------------------------------------------------
# 6. Estacionariedade: a cadeia de MH amostra de p(x) ∝ exp(−E/T)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("T", [1.0, 2.5])
def test_constant_temperature_chain_matches_exact_boltzmann_marginal(T):
    """KB mínima sobre 3 variáveis; as outras 61 são livres (marginal uniforme).
    Compara a frequência empírica dos 8 estados de (x0,x1,x2) com exp(−E/T)/Z."""
    lam = 1.5
    clauses = [[(1, 1, 1, +1), (1, 1, 2, +1)],            # x0 ∨ x1
               [(1, 1, 2, -1), (1, 1, 3, +1)],            # ¬x1 ∨ x2
               [(1, 1, 1, -1), (1, 1, 3, -1)]]            # ¬x0 ∨ ¬x2
    lbm = LogicalBoltzmannMachine(clauses, lam=lam)
    exact = {}
    for bits in itertools.product([0, 1], repeat=3):
        x = np.zeros(64)
        x[:3] = bits
        exact[bits] = math.exp(-lbm.energy(x) / T)
    z = sum(exact.values())
    exact = {k: v / z for k, v in exact.items()}
    res = lbm.sample_boltzmann(np.zeros(64, dtype=np.uint8), n_samples=40000, tau=T,
                               burn_in=2000, thin=5, seed=123)
    assert len(res.samples) == 40000 and res.stop_reason == "max_steps"
    freq = Counter(tuple(int(b) for b in s[:3]) for s in res.samples)
    tv = 0.5 * sum(abs(freq.get(k, 0) / 40000 - p) for k, p in exact.items())
    assert tv < 0.03, f"distância de variação total {tv:.4f}"


def test_unit_clause_marginal_follows_logistic_law():
    """E = w·[x0=0]  ⇒  P(x0=1) = 1/(1+e^{-w/T})."""
    w, T = 2.0, 1.5
    lbm = LogicalBoltzmannMachine([[(1, 1, 1, +1)]], lam=w)
    res = lbm.sample_boltzmann(np.zeros(64, dtype=np.uint8), n_samples=30000, tau=T,
                               burn_in=2000, thin=5, seed=7)
    p1 = np.mean([s[0] for s in res.samples])
    assert p1 == pytest.approx(1 / (1 + math.exp(-w / T)), abs=0.02)


def test_low_temperature_distribution_concentrates_on_valid_grids():
    """Em T baixo (mas ergódico) a massa fica em estados de energia mínima."""
    lbm = LogicalBoltzmannMachine.from_board(EMPTY)
    res = lbm.sample_boltzmann(board_to_state(EMPTY, 0.5, np.random.default_rng(0)),
                               n_samples=400, tau=6.0, burn_in=20000, thin=100, seed=0)
    hot = lbm.sample_boltzmann(board_to_state(EMPTY, 0.5, np.random.default_rng(0)),
                               n_samples=400, tau=30.0, burn_in=20000, thin=100, seed=0)
    assert np.mean(res.sample_energies) < 0.5 * np.mean(hot.sample_energies)


# ---------------------------------------------------------------------------
# 7. Funcional: solve em tabuleiros reais
# ---------------------------------------------------------------------------
def test_solve_output_contract_and_internal_consistency():
    board = SAMPLES[1][0]
    res = solve(board, n_restarts=1, n_steps=3000, seed=0)
    lbm = LogicalBoltzmannMachine.from_board(board)
    x = res["x"]
    assert res["energy"] == lbm.energy(x) and res["n_viol"] == lbm.n_violations(x)
    assert res["n_viol"] == len(ref_violated(lbm.clauses, x))
    assert res["converged"] == (res["n_viol"] == 0)
    assert res["clues_respected"] == all(
        x[16 * r + 4 * c + board[r][c] - 1] == 1
        for r in range(4) for c in range(4) if board[r][c])
    assert sum(res["violations_by_rule"].values()) == res["n_viol"]
    assert res["energy"] == pytest.approx(res["energy_rules"] + res["energy_clues"])
    assert res["restarts_used"] == 1 and res["iters"] <= 3000
    assert all(row[c] == board[r][c] for r, row in enumerate(res["board"])
               for c in range(4) if board[r][c])
    assert {"x", "board", "energy", "n_viol", "converged", "iters", "trace", "seed"} <= set(res)


def test_solve_rejects_lbm_built_for_another_board():
    lbm = LogicalBoltzmannMachine.from_board(EMPTY)
    with pytest.raises(ValueError):
        lbm.solve(SAMPLES[0][0], n_restarts=1, n_steps=10)
    with pytest.raises(ValueError):
        solve(SAMPLES[0][0], n_restarts=0)


def test_solve_independent_validation_of_a_found_solution():
    """Qualquer solução declarada convergida é aceita pelo Minisat, está entre as
    grades de força bruta, respeita pistas e tem zero violações no tabuleiro."""
    found = 0
    for i in SAT_IDX:
        board = SAMPLES[i][0]
        for seed in range(2):
            res = solve(board, n_restarts=3, n_steps=50_000, seed=seed)
            if not res["converged"]:
                continue
            found += 1
            g = tuple(tuple(r) for r in res["board"])
            assert is_valid_grid(g) and g in solutions_of(board)
            assert minisat_accepts_x(res["x"], board)
            assert board_violations(res["board"], kb.build_kb(board)) == 0
            assert res["energy"] == 0.0 and res["clues_respected"]
    assert found >= 1


@pytest.mark.slow
def test_success_rate_on_satisfiable_samples():
    """Taxa de sucesso honesta: não se exige 100%, mas o método tem que funcionar."""
    ok = total = 0
    for i in SAT_IDX:
        board = SAMPLES[i][0]
        for seed in range(3):
            res = solve(board, seed=seed)
            total += 1
            if res["converged"]:
                ok += 1
                assert res["n_viol"] == 0 and minisat_accepts_x(res["x"], board)
            else:
                assert res["n_viol"] >= 1 and res["energy"] > 0
    assert ok / total >= 0.6, f"{ok}/{total}"


@pytest.mark.slow
def test_unsat_samples_never_reported_as_solved():
    for i in UNSAT_IDX:
        board = SAMPLES[i][0]
        for seed in range(2):
            res = solve(board, n_restarts=2, n_steps=20_000, seed=seed)
            assert not res["converged"] and res["n_viol"] >= 1 and res["energy"] > 0


@pytest.mark.slow
def test_generation_from_empty_board_gives_diverse_valid_grids():
    """Caráter generativo: do tabuleiro vazio, sementes diferentes produzem
    grades válidas diferentes (amostras da distribuição, não uma saída fixa)."""
    grids = set()
    ok = 0
    for seed in range(12):
        res = solve(EMPTY, seed=seed)
        if res["converged"]:
            ok += 1
            g = tuple(tuple(r) for r in res["board"])
            assert is_valid_grid(g)
            grids.add(g)
    assert ok >= 9 and len(grids) >= 6


@pytest.mark.slow
def test_random_new_puzzles_tolerant_success_rate():
    rng = random.Random(31337)
    grids = all_grids()
    ok = total = 0
    for _ in range(8):
        g = rng.choice(grids)
        keep = set(rng.sample(range(16), 6))
        board = [[g[r][c] if 4 * r + c in keep else 0 for c in range(4)] for r in range(4)]
        res = solve(board, seed=0)
        total += 1
        if res["converged"]:
            ok += 1
            assert tuple(tuple(r) for r in res["board"]) in solutions_of(board)
    assert ok >= 5, f"{ok}/{total}"
