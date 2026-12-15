"""Testes do benchmark (sem dependências pesadas)."""
from pathlib import Path

from sudoku import benchmark as B

DATA = Path(__file__).resolve().parents[1] / "data"


def _main():
    return B.load_benchmark(DATA / "benchmark_main.csv")


def _unsat():
    return B.load_benchmark(DATA / "benchmark_unsat.csv")


def test_main_benchmark_is_valid():
    assert B.validate_main(_main()) == []


def test_counts_per_level():
    rows = _main()
    assert len(rows) == 30
    for lvl in B.DIFFICULTIES:
        assert sum(r["difficulty"] == lvl for r in rows) == 10


def test_every_main_instance_has_unique_valid_reference():
    for r in _main():
        ref = B.str_to_board(r["reference_solution"])
        assert B.is_complete_valid(ref)
        assert B.count_solutions(r["grid"]) == 1


def test_difficulty_follows_logical_depth_rule():
    for r in _main():
        d = B.propagation_depth(r["grid"])
        assert B.difficulty_of(d) == r["difficulty"] == B.difficulty_of(int(r["depth"]))


def test_clue_counts_vary_within_each_level():
    for lvl in B.DIFFICULTIES:
        counts = {r["n_clues"] for r in _main() if r["difficulty"] == lvl}
        assert len(counts) >= 4, (lvl, counts)


def test_difficulty_is_not_just_clue_count():
    """Há instância 'fácil' com MENOS pistas que uma 'difícil' (distribuição/profundidade contam)."""
    rows = _main()
    easy_min = min(r["n_clues"] for r in rows if r["difficulty"] == "easy")
    hard_max = max(r["n_clues"] for r in rows if r["difficulty"] == "hard")
    assert easy_min <= hard_max


def test_benchmark_is_reproducible_from_seed():
    regenerated = B.generate_main()
    assert [r["board"] for r in regenerated] == [r["board"] for r in _main()]
    assert [r["instance_id"] for r in regenerated] == [r["instance_id"] for r in _main()]


def test_unsat_set_is_separate_and_really_unsat():
    un, mn = _unsat(), _main()
    assert B.validate_unsat(un) == []
    assert all(r["instance_id"].startswith("U") and r["difficulty"] == "unsat" for r in un)
    assert not ({r["board"] for r in un} & {r["board"] for r in mn})
    assert all(0 < int(r["max_clues_keepable"]) < r["n_clues"] for r in un)


def test_unsat_has_direct_and_indirect_conflicts():
    kinds = {r["kind"] for r in _unsat()}
    assert kinds == {"duplicate", "indirect"}
    for r in _unsat():
        assert B.clues_conflict([row[:] for row in r["grid"]]) == (r["kind"] == "duplicate")


def test_domain_and_format_checks():
    import pytest
    with pytest.raises(ValueError):
        B.str_to_board("5" + "0" * 15)
    with pytest.raises(ValueError):
        B.str_to_board("0" * 15)
