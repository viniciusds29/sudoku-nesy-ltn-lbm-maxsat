"""Testes da base de conhecimento (sudoku/kb.py).

A correção semântica é verificada contra duas referências independentes:
força bruta em Python puro (tests/reference.py) e o SAT solver Minisat 2.2
via PySAT, lendo o arquivo DIMACS exportado.
"""
from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pytest
from pysat.formula import CNF
from pysat.solvers import Minisat22

from sudoku import kb
from tests.reference import all_grids, is_valid_grid, load_samples, solutions_of

SAMPLES = load_samples()
EMPTY = [[0] * 4 for _ in range(4)]


def grid_to_dimacs_model(g):
    return [kb.var_index(r, c, k) * (1 if g[r - 1][c - 1] == k else -1)
            for r in range(1, 5) for c in range(1, 5) for k in range(1, 5)]


def model_to_grid(model):
    true = {v for v in model if v > 0}
    g = [[0] * 4 for _ in range(4)]
    for v in true:
        r, c, k = kb.index_to_var(v)
        assert g[r - 1][c - 1] == 0, "modelo com dois valores na mesma célula"
        g[r - 1][c - 1] = k
    return tuple(tuple(row) for row in g)


def enumerate_models(cnf_clauses):
    with Minisat22(bootstrap_with=cnf_clauses) as s:
        return [model_to_grid(m) for m in s.enum_models()]


# ---------------------------------------------------------------- contagens
@pytest.mark.parametrize("rule", [kb.rule_R1, kb.rule_R2, kb.rule_R3, kb.rule_R4])
def test_each_rule_has_112_clauses_16_long_96_binary(rule):
    clauses = rule()
    assert len(clauses) == 112
    sizes = Counter(len(cl) for cl in clauses)
    assert sizes == {4: 16, 2: 96}
    for cl in clauses:
        signs = {lit[3] for lit in cl}
        assert signs == ({+1} if len(cl) == 4 else {-1})


def test_base_kb_has_exactly_448_clauses():
    assert len(kb.base_kb()) == 448 == kb.N_BASE_CLAUSES


@pytest.mark.parametrize("board,diff", SAMPLES)
def test_build_kb_count_is_448_plus_clues(board, diff):
    p = sum(v != 0 for row in board for v in row)
    clauses = kb.build_kb(board)
    assert len(clauses) == 448 + p
    r5 = clauses[448:]
    assert r5 == kb.clause_prefilled(board)
    assert all(len(cl) == 1 and cl[0][3] == +1 for cl in r5)
    assert {(r, c, k) for [(r, c, k, _)] in r5} == {
        (r + 1, c + 1, board[r][c]) for r in range(4) for c in range(4) if board[r][c]}


def test_empty_and_full_boards():
    assert len(kb.build_kb(EMPTY)) == 448
    full = [list(row) for row in all_grids()[0]]
    assert len(kb.build_kb(full)) == 448 + 16


def test_clauses_have_no_tautologies_and_no_repeated_literals():
    clauses = kb.base_kb()
    for cl in clauses:
        assert len(set(cl)) == len(cl)                # sem literais repetidos
        vars_ = [(r, c, k) for (r, c, k, _) in cl]
        assert len(set(vars_)) == len(vars_)          # sem x ∨ ¬x
        for lit in cl:
            kb.validate_literal(lit)


def test_duplicate_clauses_are_exactly_the_64_r4_overlaps():
    """Achado: 64 binárias de R4 repetem binárias de R2/R3.

    Em cada bloco 2x2, 2 dos 6 pares estão na mesma linha (duplicam R2) e 2 na
    mesma coluna (duplicam R3): 16 (b,k) × 4 = 64. A contagem 448 do ENUNCIADO
    inclui essas repetições; há 384 cláusulas distintas. Logicamente inócuo,
    mas pesa em contagens de violação (MaxSAT) e na energia do LBM.
    """
    r2_r3 = {frozenset(cl) for cl in kb.rule_R2() + kb.rule_R3()}
    r4_dupes = [cl for cl in kb.rule_R4() if frozenset(cl) in r2_r3]
    assert len(r4_dupes) == 64
    assert all(len(cl) == 2 for cl in r4_dupes)
    assert len({frozenset(cl) for cl in kb.base_kb()}) == 448 - 64
    for rule in (kb.rule_R1, kb.rule_R2, kb.rule_R3, kb.rule_R4):
        assert len({frozenset(cl) for cl in rule()}) == 112   # sem repetição interna


def test_exactly_one_structure_per_group():
    """Cada grupo (célula, linha×k, coluna×k, bloco×k) tem 1 'ALO' + C(4,2) 'AMO'."""
    groups = (
        [[(r, c, k) for k in range(1, 5)] for r in range(1, 5) for c in range(1, 5)]
        + [[(r, c, k) for c in range(1, 5)] for r in range(1, 5) for k in range(1, 5)]
        + [[(r, c, k) for r in range(1, 5)] for c in range(1, 5) for k in range(1, 5)]
        + [[(r, c, k) for (r, c) in kb.block_cells(b)] for b in range(1, 5) for k in range(1, 5)]
    )
    expected = set()
    for g in groups:
        expected.add(frozenset((*v, +1) for v in g))
        for i in range(4):
            for j in range(i + 1, 4):
                expected.add(frozenset({(*g[i], -1), (*g[j], -1)}))
    assert {frozenset(cl) for cl in kb.base_kb()} == expected


# ---------------------------------------------------------------- indexação
def test_var_index_is_bijection_onto_1_64():
    idx = {kb.var_index(r, c, k): (r, c, k)
           for r in range(1, 5) for c in range(1, 5) for k in range(1, 5)}
    assert sorted(idx) == list(range(1, 65))
    for i, rck in idx.items():
        assert kb.index_to_var(i) == rck
    assert kb.var_index(1, 1, 1) == 1
    assert kb.var_index(1, 1, 4) == 4
    assert kb.var_index(1, 2, 1) == 5
    assert kb.var_index(2, 1, 1) == 17
    assert kb.var_index(4, 4, 4) == 64


@pytest.mark.parametrize("bad", [0, 65, -1, 1.0, True])
def test_index_to_var_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        kb.index_to_var(bad)


# ---------------------------------------------------------------- blocos
def test_block_cells_coordinates():
    assert kb.block_cells(1) == [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert kb.block_cells(2) == [(1, 3), (1, 4), (2, 3), (2, 4)]
    assert kb.block_cells(3) == [(3, 1), (3, 2), (4, 1), (4, 2)]
    assert kb.block_cells(4) == [(3, 3), (3, 4), (4, 3), (4, 4)]


def test_blocks_partition_board_and_match_block_of():
    seen = []
    for b in range(1, 5):
        for (r, c) in kb.block_cells(b):
            assert kb.block_of(r, c) == b
            seen.append((r, c))
    assert sorted(seen) == [(r, c) for r in range(1, 5) for c in range(1, 5)]


@pytest.mark.parametrize("bad", [0, 5, -1, 2.0, True])
def test_block_functions_reject_bad_indices(bad):
    with pytest.raises(ValueError):
        kb.block_cells(bad)
    with pytest.raises(ValueError):
        kb.block_of(bad, 1)


# ---------------------------------------------------------------- validação
@pytest.mark.parametrize("bad", [
    [[0] * 4] * 3,                                   # 3 linhas
    [[0] * 4] * 5,                                   # 5 linhas
    [[0] * 3] + [[0] * 4] * 3,                       # linha curta
    [[0] * 5] + [[0] * 4] * 3,                       # linha longa
    [[5, 0, 0, 0]] + [[0] * 4] * 3,                  # valor > 4
    [[-1, 0, 0, 0]] + [[0] * 4] * 3,                 # valor < 0
    [[1.5, 0, 0, 0]] + [[0] * 4] * 3,                # não inteiro
    [[1.0, 0, 0, 0]] + [[0] * 4] * 3,                # float inteiro também é rejeitado
    [["1", 0, 0, 0]] + [[0] * 4] * 3,                # string
    [[True, 0, 0, 0]] + [[0] * 4] * 3,               # bool
    [[None, 0, 0, 0]] + [[0] * 4] * 3,
    "1000004000300002",
    None,
    [1, 2, 3, 4],
])
def test_invalid_boards_are_rejected(bad):
    with pytest.raises(ValueError):
        kb.build_kb(bad)
    with pytest.raises(ValueError):
        kb.clause_prefilled(bad)


def test_numpy_integer_board_is_accepted():
    board = np.array(SAMPLES[0][0], dtype=np.int64)
    assert kb.build_kb(board) == kb.build_kb(SAMPLES[0][0])


def test_inconsistent_clues_are_accepted_but_unsat():
    board = [[1, 1, 0, 0], [0] * 4, [0] * 4, [0] * 4]  # dois "1" na linha 1
    assert len(kb.build_kb(board)) == 450
    assert enumerate_models(kb.to_dimacs_clauses(kb.build_kb(board))) == []


# ---------------------------------------------------------------- DIMACS
@pytest.mark.parametrize("board,diff", SAMPLES)
def test_dimacs_export_is_well_formed_and_round_trips(board, diff, tmp_path):
    clauses = kb.build_kb(board)
    path = tmp_path / "kb.cnf"
    kb.write_cnf(clauses, str(path))
    lines = path.read_text().splitlines()
    assert lines[0] == f"p cnf 64 {len(clauses)}"
    body = lines[1:]
    assert len(body) == len(clauses)
    parsed = []
    for line in body:
        toks = [int(t) for t in line.split()]
        assert toks[-1] == 0 and 0 not in toks[:-1]
        assert all(1 <= abs(t) <= 64 for t in toks[:-1])
        parsed.append(toks[:-1])
    assert parsed == kb.to_dimacs_clauses(clauses)
    # O próprio leitor DIMACS do PySAT deve concordar.
    cnf = CNF(from_file=str(path))
    assert cnf.nv == 64 and cnf.clauses == parsed


@pytest.mark.parametrize("bad_lit", [(1, 1, 1, 0), (1, 1, 5, 1), (0, 1, 1, -1), (1, 1, 1)])
def test_write_cnf_rejects_malformed_literals(bad_lit, tmp_path):
    with pytest.raises(ValueError):
        kb.write_cnf([[bad_lit]], str(tmp_path / "x.cnf"))


# ---------------------------------------------------------------- semântica
def test_brute_force_reference_has_288_grids():
    assert len(all_grids()) == 288  # número conhecido de Sudokus 4x4


def test_base_kb_models_are_exactly_the_288_valid_grids():
    """O conjunto de modelos de R1..R4 (Minisat) = grades válidas (força bruta)."""
    models = enumerate_models(kb.to_dimacs_clauses(kb.base_kb()))
    assert len(models) == len(set(models)) == 288
    assert set(models) == set(all_grids())


@pytest.mark.parametrize("board,diff", SAMPLES)
def test_sample_boards_solution_sets_match_brute_force(board, diff, tmp_path):
    path = tmp_path / "b.cnf"
    kb.write_cnf(kb.build_kb(board), str(path))
    models = enumerate_models(CNF(from_file=str(path)).clauses)
    assert set(models) == set(solutions_of(board))


def test_known_status_of_sample_boards():
    """Verificação: 2 dos 6 tabuleiros de exemplo são insatisfatíveis."""
    counts = [len(solutions_of(b)) for b, _ in SAMPLES]
    assert counts == [1, 1, 0, 1, 0, 2]


def test_random_boards_agree_with_brute_force():
    rng = random.Random(1234)
    grids = all_grids()
    for _ in range(60):
        if rng.random() < 0.7:   # sub-tabuleiro de uma grade válida (satisfatível)
            g = rng.choice(grids)
            keep = set(rng.sample(range(16), rng.randint(0, 10)))
            board = [[g[r][c] if r * 4 + c in keep else 0 for c in range(4)] for r in range(4)]
        else:                    # pistas aleatórias (frequentemente inconsistentes)
            board = [[0] * 4 for _ in range(4)]
            for i in rng.sample(range(16), rng.randint(1, 8)):
                board[i // 4][i % 4] = rng.randint(1, 4)
        models = enumerate_models(kb.to_dimacs_clauses(kb.build_kb(board)))
        assert set(models) == set(solutions_of(board)), board


def _violated(clauses, g):
    model = set(grid_to_dimacs_model(g))
    return [cl for cl in kb.to_dimacs_clauses(clauses) if not any(l in model for l in cl)]


def test_every_valid_grid_satisfies_all_448_clauses():
    for g in all_grids():
        assert _violated(kb.base_kb(), g) == []


def test_rule_specific_violations():
    g = [list(row) for row in all_grids()[0]]
    # Troca de duas linhas de blocos diferentes: linhas/colunas/células OK, blocos não.
    swapped = [g[0], g[2], g[1], g[3]]
    assert not is_valid_grid(swapped)
    assert _violated(kb.rule_R1(), swapped) == []
    assert _violated(kb.rule_R2(), swapped) == []
    assert _violated(kb.rule_R3(), swapped) == []
    assert _violated(kb.rule_R4(), swapped) != []
    # Uma célula alterada viola R2, R3 e R4, mas não R1.
    mutated = [row[:] for row in g]
    mutated[0][0] = mutated[0][1]
    assert _violated(kb.rule_R1(), mutated) == []
    for rule in (kb.rule_R2, kb.rule_R3, kb.rule_R4):
        assert _violated(rule(), mutated) != []
