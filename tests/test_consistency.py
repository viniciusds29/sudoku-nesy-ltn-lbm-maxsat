"""Evidência de (in)consistência das pistas: validada contra força bruta."""
from __future__ import annotations

import random

import pytest

from sudoku.consistency import (clues_of, diagnose, is_satisfiable,
                                minimal_conflict_core,
                                refuted_by_unit_propagation)
from tests.reference import load_samples, solutions_of

EMPTY = [[0] * 4 for _ in range(4)]


def board_from(clues):
    b = [[0] * 4 for _ in range(4)]
    for r, c, v in clues:
        b[r - 1][c - 1] = v
    return b


def test_empty_board_is_consistent_and_has_no_core():
    d = diagnose(EMPTY)
    assert d["consistent"] and d["core"] == [] and d["method"] is None
    with pytest.raises(ValueError):
        minimal_conflict_core([])


def test_samples_match_bruteforce_verdict():
    for board, _ in load_samples():
        assert diagnose(board)["consistent"] == bool(solutions_of(board))


def test_random_boards_match_bruteforce_and_cores_are_certificates():
    """Veredito == força bruta; todo núcleo é insatisfatível e minimal,
    verificado SEM usar o módulo testado."""
    rng = random.Random(7)
    seen_unsat = 0
    for _ in range(250):
        b = [[rng.choice([0, 0, 0, 0, 1, 2, 3, 4]) for _ in range(4)]
             for _ in range(4)]
        d = diagnose(b)
        assert d["consistent"] == bool(solutions_of(b))
        if d["consistent"]:
            continue
        seen_unsat += 1
        core = d["core"]
        assert core and set(core) <= set(clues_of(b))
        assert not solutions_of(board_from(core))                 # insatisfatível
        for clue in core:                                         # minimal
            assert solutions_of(board_from([c for c in core if c != clue]))
    assert seen_unsat > 20


@pytest.mark.parametrize("clues,expected", [
    ([(1, 1, 1), (1, 2, 1)], {(1, 1, 1), (1, 2, 1)}),            # mesma linha
    ([(1, 1, 2), (3, 1, 2), (4, 4, 1)], {(1, 1, 2), (3, 1, 2)}),  # mesma coluna
    ([(1, 1, 3), (2, 2, 3), (4, 4, 1)], {(1, 1, 3), (2, 2, 3)}),  # mesmo bloco
])
def test_known_conflicts_give_exact_core(clues, expected):
    d = diagnose(board_from(clues))
    assert not d["consistent"] and set(d["core"]) == expected
    assert d["core_minimal"] and d["method"] == "unit_propagation"


def test_unit_propagation_alone_does_not_decide_a_satisfiable_board():
    clues = [(1, 1, 1)]
    assert not refuted_by_unit_propagation(clues) and is_satisfiable(clues)


def test_overlapping_cores_on_sample_row_3():
    """A linha 3 tem dois núcleos distintos; o diagnóstico acha um deles e,
    ao retirar uma pista que só está nele, o outro continua conflitando."""
    board = load_samples()[2][0]
    core = set(diagnose(board)["core"])
    assert core in ({(2, 1, 3), (3, 2, 2), (4, 3, 3)}, {(1, 4, 1), (2, 1, 3), (4, 3, 3)})
    only_in_first = {(3, 2, 2)} if (3, 2, 2) in core else {(1, 4, 1)}
    rest = [c for c in clues_of(board) if c not in only_in_first]
    assert not is_satisfiable(rest)
