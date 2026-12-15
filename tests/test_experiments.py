"""Testes do framework experimental (bateria oficial).

Os de LBM rodam só com numpy; o de LTN exige torch + LTNtorch (pula sem eles).
Os DataFrames de ``test_analysis_*`` são FIXTURES sintéticas de teste, nunca
resultados experimentais.
"""
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from sudoku import analysis, benchmark as B, experiments as E

DATA = Path(__file__).resolve().parents[1] / "data"


def _inst(iid):
    return E.find_instance(iid, DATA)


def test_row_has_all_fields_and_consistent_evaluation():
    row = E.run_one(_inst("E02"), "lbm", seed=1)
    assert set(E.RUN_FIELDS) <= set(row)
    assert row["method"] == "lbm" and row["suite"] == "main"
    assert row["solver_attempts"] == 1 and row["repairs"] == 0
    assert row["eval_agree"] == 1
    assert row["solved"] == int(row["residual_violations"] == 0)
    assert row["clues_total"] == 6


def test_solved_is_reevaluated_not_trusted():
    """Solver que AFIRMA convergir mas devolve tabuleiro inválido => não resolvido."""
    class Liar:
        name = "liar"
        def solve(self, board, seed=0):
            x = [0] * 64
            for r in range(4):
                for c in range(4):
                    x[4 * (4 * r + c)] = 1          # tudo valor 1: viola R2/R3/R4/R5
            return {"x": x, "board": [[1] * 4] * 4, "iters": 1, "converged": True,
                    "n_viol": 0, "trace": [], "solver_status": "converged",
                    "stop_reason": "solved"}
    with mock.patch.object(E, "make_solver", lambda kind: Liar()):
        row = E.run_one(_inst("E02"), "lbm", seed=0)
    assert row["solved"] == 0 and row["status"] == "invalid_solution"
    assert row["residual_violations"] > 0
    assert row["viol_R2"] + row["viol_R3"] + row["viol_R4"] + row["viol_R5"] > 0
    assert row["error"]


def test_solver_exception_is_recorded_as_error():
    class Boom:
        name = "boom"
        def solve(self, board, seed=0):
            raise RuntimeError("falhou de propósito")
    with mock.patch.object(E, "make_solver", lambda kind: Boom()):
        row = E.run_one(_inst("E02"), "lbm", seed=0)
    assert row["status"] == "error" and row["solved"] == 0
    assert "falhou de propósito" in row["error"]


def test_main_benchmark_never_relaxes_clues():
    row = E.run_one(_inst("E01"), "lbm+maxsat", seed=0, heuristic="greedy")
    assert row["repairs"] == 0 and row["heuristic_invoked"] == 0
    assert row["clues_relaxed"] == 0


def test_unsat_instance_requires_relaxation_to_be_solved():
    row = E.run_one(_inst("U01"), "lbm+maxsat", seed=0, heuristic="degree")
    assert row["suite"] == "unsat"
    if row["solved"]:
        assert row["repairs"] >= 1 and row["clues_relaxed"] == row["repairs"]
        assert row["clues_preserved"] <= int(_inst("U01")["max_clues_keepable"])
    else:
        assert row["status"] in {"failed_after_repair", "inference_failure", "no_progress",
                                 "max_iter", "timeout", "error"}


def test_task_grid_counts():
    t = E.build_tasks("all", E.METHODS, list(E.HEURISTICS), E.SEEDS, DATA)
    main = [x for x in t if x[0] == "main"]
    unsat = [x for x in t if x[0] == "unsat"]
    assert len(main) == 30 * 3 * (2 + 2 * 3) == 720
    assert len(unsat) == 12 * 3 * 2 * 3 == 216
    assert all(m.endswith("+maxsat") for _, _, m, _, _ in unsat)


def test_ltn_and_lbm_use_same_seed_in_pairs():
    t = E.build_tasks("main", ["ltn", "lbm"], ["degree"], E.SEEDS, DATA)
    by = {}
    for _, inst, m, _, seed in t:
        by.setdefault((inst["instance_id"], seed), set()).add(m)
    assert all(v == {"ltn", "lbm"} for v in by.values()) and len(by) == 90


def _fake(rows):
    df = pd.DataFrame(rows)
    for c in ("elapsed_time", "solver_time", "overhead_time", "iterations",
              "solver_attempts", "residual_violations", "repairs", "clues_total",
              "clues_preserved", "heuristic_invoked"):
        if c not in df:
            df[c] = 1
    return df


def test_analysis_paired_semantics():
    sol_a, sol_b = "1234341221434321", "1234341221434312"
    base = dict(difficulty="easy", heuristic="-", seed=0, viol_R1=0, viol_R2=0,
                viol_R3=0, viol_R4=0, viol_R5=0, status="x")
    df = _fake([
        dict(base, instance_id="E01", method="ltn", solved=1, final_board=sol_a, elapsed_time=2.0),
        dict(base, instance_id="E01", method="lbm", solved=1, final_board=sol_b, elapsed_time=1.0),
        dict(base, instance_id="E02", method="ltn", solved=0, final_board=sol_a, elapsed_time=3.0),
        dict(base, instance_id="E02", method="lbm", solved=1, final_board=sol_b, elapsed_time=1.0),
        dict(base, instance_id="E03", method="ltn", solved=0, final_board=sol_a),
        dict(base, instance_id="E03", method="lbm", solved=0, final_board=sol_b),
    ])
    p = analysis.paired(df).set_index("instance_id")
    assert p.loc["E01", "outcome"] == "both_solved" and p.loc["E01", "cells_diff"] == 2
    assert p.loc["E01", "faster"] == "lbm"
    assert p.loc["E02", "outcome"] == "only_lbm" and pd.isna(p.loc["E02", "cells_diff"])
    assert p.loc["E03", "outcome"] == "both_failed" and pd.isna(p.loc["E03", "cells_diff"])
    a = analysis.agreement(p.reset_index()).set_index("scope").loc["all"]
    assert (a.both_solved, a.only_lbm, a.both_failed, a.only_ltn) == (1, 1, 1, 0)


def test_analysis_summary_counts_failures_in_denominator():
    base = dict(difficulty="hard", heuristic="-", seed=0, method="ltn", final_board="0" * 16)
    df = _fake([dict(base, instance_id="H01", solved=1, elapsed_time=1.0),
                dict(base, instance_id="H02", solved=0, elapsed_time=3.0)])
    s = analysis.summarize(df, ["method", "difficulty"]).iloc[0]
    assert s.n_runs == 2 and s.n_solved == 1 and s.solve_rate == 0.5
    assert s.time_mean == 2.0 and s.time_mean_solved == 1.0


def test_ltn_row_when_torch_available():
    pytest.importorskip("torch")
    pytest.importorskip("ltn")
    row = E.run_one(_inst("E02"), "ltn", seed=0)
    assert set(E.RUN_FIELDS) <= set(row) and row["eval_agree"] == 1
    assert row["status"] in {"solved", "iteration_limit", "invalid_solution", "not_converged"}


# ---------------------------------------------------------------------------
# Rastros (Etapa F) — rodam só com LBM; os de LTN dependem de torch
# ---------------------------------------------------------------------------
def test_interpret_row_distinguishes_success_failure_and_relaxation():
    ok = {"solved": 1, "status": "solved", "residual_violations": 0, "clues_relaxed": 1,
          "clues_preserved": 6, "clues_total": 7, "repairs": 1, "solver_attempts": 2,
          "violations_vs_original_kb": 1, **{f"viol_R{i}": 0 for i in range(1, 6)}}
    txt = " ".join(E.interpret_row(ok))
    assert "VÁLIDA" in txt and "relaxada" in txt and "ATIVO" in txt
    bad = dict(ok, solved=0, status="iteration_limit", residual_violations=3,
               clues_relaxed=0, repairs=0, viol_R2=3, violations_vs_original_kb=3)
    txt = " ".join(E.interpret_row(bad))
    assert "SEM sucesso" in txt and "iteration_limit" in txt and "R2=3" in txt
    assert "Nenhuma pista foi relaxada" in txt and "reinício" in txt


def test_write_trace_has_required_sections(tmp_path):
    row = E.write_trace(_inst("U01"), "lbm+maxsat", 0, "greedy", tmp_path)
    md = (tmp_path / "U01_lbm_maxsat_greedy_s0.md").read_text(encoding="utf-8")
    assert (tmp_path / "U01_lbm_maxsat_greedy_s0.json").exists()
    for needle in ("Tabuleiro inicial", "lbm", "Trace completo do solver",
                   "Violações", "Pista relaxada", "justificativa",
                   "Reavaliação independente", "Interpretação"):
        assert needle in md, needle
    assert row["suite"] == "unsat"


def test_write_trace_rejects_method_without_maxsat(tmp_path):
    with pytest.raises(ValueError):
        E.write_trace(_inst("E01"), "lbm", 0, "degree", tmp_path)


def test_auto_cases_without_data_still_gives_three(tmp_path):
    cases = E.auto_cases(tmp_path)          # sem raw_*.csv: casos determinísticos
    assert len(cases) >= 3 and len(set(cases)) == len(cases)
    ids = {c[0] for c in cases}
    assert ids <= {r["instance_id"] for f in ("benchmark_main.csv", "benchmark_unsat.csv")
                   for r in B.load_benchmark(DATA / f)}
