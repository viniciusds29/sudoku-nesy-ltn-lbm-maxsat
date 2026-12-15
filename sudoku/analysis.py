"""Consolidação e verificação dos resultados (bateria oficial).

Lê ``results/raw_main.csv`` (benchmark principal, 30 instâncias) e
``results/raw_unsat.csv`` (conjunto insatisfatível, SEPARADO) e escreve tabelas
em ``results/tables/*.csv`` + ``results/tables.md``.

Convenções de denominador (todas as médias, salvo o sufixo ``_solved``):
**todas as execuções** do grupo, inclusive as que falharam. ``n_runs`` é o
denominador; ``n_solved`` é o de qualquer coluna ``*_solved``.
Desvio-padrão e variância são amostrais (ddof=1); com n=1 ficam vazios.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from . import benchmark as B

STR_COLS = {"board": str, "active_board": str, "final_board": str, "heuristic": str,
            "instance_id": str}
RULES = ("R1", "R2", "R3", "R4", "R5")
NUM_COLS = ["elapsed_time", "solver_time", "overhead_time", "iterations",
            "iterations_last_attempt", "solver_attempts", "residual_violations",
            "repairs", "clues_total", "clues_preserved", "clues_relaxed",
            "heuristic_invoked"] + [f"viol_{r}" for r in RULES]


def load_raw(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=STR_COLS, keep_default_na=False, na_values=[""])
    df["heuristic"] = df["heuristic"].fillna("-")
    for c in NUM_COLS + ["solved", "seed"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Resumos gerais
# ---------------------------------------------------------------------------
def summarize(df: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        s = g[g.solved == 1]
        t = g["elapsed_time"]
        rows.append({
            **dict(zip(by, key)),
            "n_runs": len(g), "n_solved": int(g.solved.sum()),
            "solve_rate": g.solved.mean(),
            "time_mean": t.mean(), "time_median": t.median(),
            "time_std": t.std(ddof=1) if len(g) > 1 else np.nan,
            "time_var": t.var(ddof=1) if len(g) > 1 else np.nan,
            "time_mean_solved": s["elapsed_time"].mean() if len(s) else np.nan,
            "solver_time_mean": g.solver_time.mean(),
            "overhead_time_mean": g.overhead_time.mean(),
            "iterations_mean": g.iterations.mean(),
            "iterations_mean_solved": s.iterations.mean() if len(s) else np.nan,
            "attempts_mean": g.solver_attempts.mean(),
            "residual_violations_mean": g.residual_violations.mean(),
            "repairs_mean": g.repairs.mean(),
            "clues_preserved_mean": g.clues_preserved.mean(),
            "clues_total_mean": g.clues_total.mean(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# LTN × LBM pareado (benchmark principal, métodos SEM reparo)
# ---------------------------------------------------------------------------
def cells_diff(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def paired(main: pd.DataFrame) -> pd.DataFrame:
    keys = ["instance_id", "difficulty", "seed"]
    cols = keys + ["solved", "elapsed_time", "iterations", "residual_violations",
                   "final_board", "status"] + [f"viol_{r}" for r in RULES]
    a = main[main.method == "ltn"][cols]
    b = main[main.method == "lbm"][cols]
    m = a.merge(b, on=keys, suffixes=("_ltn", "_lbm"))
    if m.empty:
        return m
    def outcome(r):
        l, b_ = r.solved_ltn == 1, r.solved_lbm == 1
        return ("both_solved" if l and b_ else "only_ltn" if l else
                "only_lbm" if b_ else "both_failed")
    m["outcome"] = m.apply(outcome, axis=1)
    # Só compara tabuleiros quando AMBOS são soluções válidas.
    m["cells_diff"] = [cells_diff(r.final_board_ltn, r.final_board_lbm)
                       if r.outcome == "both_solved" else np.nan for r in m.itertuples()]
    m["faster"] = [("ltn" if r.elapsed_time_ltn < r.elapsed_time_lbm else
                    "lbm" if r.elapsed_time_lbm < r.elapsed_time_ltn else "tie")
                   if r.outcome == "both_solved" else "" for r in m.itertuples()]
    m["time_ratio_ltn_over_lbm"] = m.elapsed_time_ltn / m.elapsed_time_lbm
    return m


def agreement(p: pd.DataFrame) -> pd.DataFrame:
    order = ["both_solved", "only_ltn", "only_lbm", "both_failed"]
    parts = []
    for name, g in [("all", p)] + [(d, p[p.difficulty == d]) for d in B.DIFFICULTIES]:
        c = g.outcome.value_counts()
        parts.append({"scope": name, **{o: int(c.get(o, 0)) for o in order},
                      "n_pairs": len(g)})
    for s in sorted(p.seed.unique()):
        c = p[p.seed == s].outcome.value_counts()
        parts.append({"scope": f"seed={int(s)}", **{o: int(c.get(o, 0)) for o in order},
                      "n_pairs": int((p.seed == s).sum())})
    return pd.DataFrame(parts)


def instance_concordance(p: pd.DataFrame) -> pd.DataFrame:
    g = p.groupby(["instance_id", "difficulty"]).agg(
        n_seeds=("seed", "nunique"), ltn_solved_seeds=("solved_ltn", "sum"),
        lbm_solved_seeds=("solved_lbm", "sum")).reset_index()
    g["pattern"] = np.select(
        [(g.ltn_solved_seeds == g.n_seeds) & (g.lbm_solved_seeds == g.n_seeds),
         (g.ltn_solved_seeds == 0) & (g.lbm_solved_seeds == 0),
         (g.ltn_solved_seeds > 0) & (g.lbm_solved_seeds == 0),
         (g.lbm_solved_seeds > 0) & (g.ltn_solved_seeds == 0)],
        ["both_always", "both_never", "only_ltn_ever", "only_lbm_ever"], "mixed")
    return g


def diff_table(p: pd.DataFrame) -> pd.DataFrame:
    """Tabuleiro × semente: nº de células diferentes ('-' = sem comparação válida)."""
    t = p.pivot_table(index=["instance_id", "difficulty"], columns="seed",
                      values="cells_diff", aggfunc="first", dropna=False)
    t.columns = [f"cells_diff_seed{int(c)}" for c in t.columns]
    return t.reset_index()


def stability(main: pd.DataFrame) -> pd.DataFrame:
    """Estabilidade entre sementes de LTN e LBM (e variações com reparo)."""
    rows = []
    for (method, heur), gm in main.groupby(["method", "heuristic"]):
        for diff, g in [("all", gm)] + [(d, gm[gm.difficulty == d]) for d in B.DIFFICULTIES]:
            if g.empty:
                continue
            per_inst = g.groupby("instance_id")
            within_t = per_inst["elapsed_time"].var(ddof=1)
            within_v = per_inst["residual_violations"].var(ddof=1)
            mean_t = per_inst["elapsed_time"].mean()
            mean_v = per_inst["residual_violations"].mean()
            changed_outcome = per_inst["solved"].nunique().gt(1).sum()
            changed_board = per_inst["final_board"].nunique().gt(1).sum()
            valid_distinct = g[g.solved == 1].groupby("instance_id")["final_board"].nunique()
            rec = {"method": method, "heuristic": heur, "difficulty": diff,
                   "n_instances": g.instance_id.nunique(),
                   "n_seeds": g.seed.nunique(),
                   "time_var_within_instance_mean": within_t.mean(),
                   "time_var_between_instance_means": mean_t.var(ddof=1),
                   "time_var_total": g.elapsed_time.var(ddof=1),
                   "viol_var_within_instance_mean": within_v.mean(),
                   "viol_var_between_instance_means": mean_v.var(ddof=1),
                   "viol_var_total": g.residual_violations.var(ddof=1),
                   "instances_outcome_changes_across_seeds": int(changed_outcome),
                   "instances_final_board_changes_across_seeds": int(changed_board),
                   "max_distinct_valid_solutions_per_instance":
                       int(valid_distinct.max()) if len(valid_distinct) else 0}
            for s, gs in g.groupby("seed"):
                rec[f"solve_rate_seed{int(s)}"] = gs.solved.mean()
            rows.append(rec)
    return pd.DataFrame(rows)


def rule_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Regras violadas nas execuções que FALHARAM (denominador = execuções falhas)."""
    rows = []
    for (method, heur), gm in df.groupby(["method", "heuristic"]):
        for diff, g in [("all", gm)] + [(d, gm[gm.difficulty == d]) for d in B.DIFFICULTIES]:
            f = g[(g.solved == 0) & g[[f"viol_{r}" for r in RULES]].notna().all(axis=1)]
            rec = {"method": method, "heuristic": heur, "difficulty": diff,
                   "n_runs": len(g), "n_failed": len(f),
                   "residual_mean_failed": f.residual_violations.mean() if len(f) else np.nan}
            for r in RULES:
                v = f[f"viol_{r}"]
                rec[f"sum_{r}"] = int(v.sum())
                rec[f"share_failed_with_{r}"] = (v > 0).mean() if len(f) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Heurísticas do MaxSAT
# ---------------------------------------------------------------------------
def heuristics_table(df: pd.DataFrame, keepable: Dict[str, int] = None) -> pd.DataFrame:
    rep = df[df.method.str.endswith("+maxsat")].copy()
    if keepable is not None:
        rep["max_keepable"] = rep.instance_id.map(keepable)
        rep["gap_to_optimum"] = rep.max_keepable - rep.clues_preserved
    rows = []
    for (method, heur), g in rep.groupby(["method", "heuristic"]):
        s = g[g.solved == 1]
        per_seed_rate = g.groupby("seed").solved.mean()
        per_seed_time = g.groupby("seed").elapsed_time.mean()
        rec = {"method": method, "heuristic": heur, "n_runs": len(g),
               "n_solved": int(g.solved.sum()), "solve_rate": g.solved.mean(),
               "repairs_mean": g.repairs.mean(),
               "repairs_mean_solved": s.repairs.mean() if len(s) else np.nan,
               "time_mean": g.elapsed_time.mean(),
               "solver_time_mean": g.solver_time.mean(),
               "overhead_time_mean": g.overhead_time.mean(),
               "attempts_mean": g.solver_attempts.mean(),
               "clues_preserved_mean": g.clues_preserved.mean(),
               "clues_preserved_mean_solved": s.clues_preserved.mean() if len(s) else np.nan,
               "residual_violations_mean": g.residual_violations.mean(),
               "invoked_rate": g.heuristic_invoked.mean(),
               "solve_rate_std_across_seeds": per_seed_rate.std(ddof=1)
               if len(per_seed_rate) > 1 else np.nan,
               "time_mean_std_across_seeds": per_seed_time.std(ddof=1)
               if len(per_seed_time) > 1 else np.nan}
        if keepable is not None:
            rec["gap_to_optimum_mean_solved"] = s.gap_to_optimum.mean() if len(s) else np.nan
            rec["optimal_rate_among_solved"] = (s.gap_to_optimum == 0).mean() if len(s) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def heuristic_pairwise(df: pd.DataFrame) -> pd.DataFrame:
    """Vitórias/empates/derrotas par a par entre heurísticas (mesma instância,
    solver e semente), em reparos (menos = melhor) e pistas preservadas (mais = melhor),
    só entre pares em que AMBAS resolveram."""
    rep = df[df.method.str.endswith("+maxsat")]
    rows = []
    pairs = [("greedy", "degree"), ("greedy", "random"), ("degree", "random")]
    for method, gm in rep.groupby("method"):
        piv = gm.pivot_table(index=["instance_id", "seed"], columns="heuristic",
                             values=["repairs", "clues_preserved", "solved"],
                             aggfunc="first")
        for a, b in pairs:
            if a not in piv["repairs"] or b not in piv["repairs"]:
                continue
            both = (piv["solved"][a] == 1) & (piv["solved"][b] == 1)
            ra, rb = piv["repairs"][a][both], piv["repairs"][b][both]
            ca, cb = piv["clues_preserved"][a][both], piv["clues_preserved"][b][both]
            rows.append({"method": method, "a": a, "b": b, "n_pairs_both_solved": int(both.sum()),
                         "a_fewer_repairs": int((ra < rb).sum()), "ties_repairs": int((ra == rb).sum()),
                         "b_fewer_repairs": int((ra > rb).sum()),
                         "a_more_clues": int((ca > cb).sum()), "ties_clues": int((ca == cb).sum()),
                         "b_more_clues": int((ca < cb).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    if df.empty:
        return "_(sem dados)_\n"
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in row) + " |"
                            for row in df.itertuples(index=False)) + "\n"


def write_all(out_dir: Path) -> None:
    out_dir = Path(out_dir)
    tdir = out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    md: List[str] = ["# Tabelas consolidadas (geradas por `python -m sudoku.experiments summarize`)\n",
                     "Denominador: todas as execuções do grupo (inclui falhas). "
                     "Colunas `*_solved` usam só as execuções resolvidas.\n"]
    tables: Dict[str, pd.DataFrame] = {}
    main_p, unsat_p = out_dir / "raw_main.csv", out_dir / "raw_unsat.csv"
    main = load_raw(main_p) if main_p.exists() else None
    unsat = load_raw(unsat_p) if unsat_p.exists() else None
    if main is not None:
        tables["main_by_method_difficulty"] = summarize(main, ["method", "heuristic", "difficulty"])
        tables["main_by_method"] = summarize(main, ["method", "heuristic"])
        tables["main_by_method_difficulty_seed"] = summarize(
            main, ["method", "heuristic", "difficulty", "seed"])
        tables["main_by_method_instance"] = summarize(
            main, ["method", "heuristic", "difficulty", "instance_id"])
        tables["main_stability"] = stability(main)
        tables["main_rule_patterns"] = rule_patterns(main)
        tables["main_heuristics"] = heuristics_table(main)
        p = paired(main)
        if not p.empty:
            tables["paired_ltn_lbm"] = p
            tables["paired_agreement_matrix"] = agreement(p)
            tables["paired_instance_concordance"] = instance_concordance(p)
            tables["paired_cells_diff"] = diff_table(p)
            fast = p[p.outcome == "both_solved"].groupby("difficulty").agg(
                n_both_solved=("seed", "size"), ltn_time_mean=("elapsed_time_ltn", "mean"),
                lbm_time_mean=("elapsed_time_lbm", "mean"),
                ltn_faster=("faster", lambda s: int((s == "ltn").sum())),
                lbm_faster=("faster", lambda s: int((s == "lbm").sum()))).reset_index()
            tables["paired_time_when_both_solved"] = fast
    if unsat is not None:
        keep = None
        up = Path("data/benchmark_unsat.csv")
        if up.exists():
            ub = B.load_benchmark(up)
            keep = {r["instance_id"]: int(r["max_clues_keepable"]) for r in ub}
        tables["unsat_heuristics"] = heuristics_table(unsat, keep)
        tables["unsat_heuristic_pairwise"] = heuristic_pairwise(unsat)
        tables["unsat_by_method_heuristic_seed"] = summarize(unsat, ["method", "heuristic", "seed"])
        tables["unsat_rule_patterns"] = rule_patterns(unsat)
    for name, t in tables.items():
        t.to_csv(tdir / f"{name}.csv", index=False)
        md += [f"\n## {name}\n", md_table(t)]
    (out_dir / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print(f"{len(tables)} tabelas em {tdir} e {out_dir / 'tables.md'}")


# ---------------------------------------------------------------------------
# Verificação de integridade
# ---------------------------------------------------------------------------
def verify(out_dir: Path, data_dir: Path) -> bool:
    """Confere integridade e coerência. Imprime PASS/FAIL/WARN; True se sem FAIL."""
    import json
    out_dir, data_dir = Path(out_dir), Path(data_dir)
    fails = 0

    def check(ok, msg, warn=False):
        nonlocal fails
        tag = "PASS" if ok else ("WARN" if warn else "FAIL")
        fails += (not ok) and not warn
        print(f"[{tag}] {msg}")

    for f in ("env.json", "params.json"):
        check((out_dir / f).exists(), f"{f} presente")
    mp, up = data_dir / "benchmark_main.csv", data_dir / "benchmark_unsat.csv"
    mrows, urows = B.load_benchmark(mp), B.load_benchmark(up)
    errs = B.validate_main(mrows) + B.validate_unsat(urows)
    check(not errs, f"benchmark válido ({len(mrows)} principais + {len(urows)} insatisfatórias) {errs[:3]}")
    man = data_dir / "benchmark_manifest.json"
    if man.exists():
        mj = json.loads(man.read_text())
        check(mj["main"]["sha256"] == B.sha256_file(mp) and mj["unsat"]["sha256"] == B.sha256_file(up),
              "hash do benchmark confere com o manifesto")
    ref = {r["instance_id"]: r["reference_solution"] for r in mrows}
    keep = {r["instance_id"]: int(r["max_clues_keepable"]) for r in urows}

    expected = {"main": len(mrows) * 3 * (2 + 2 * 3), "unsat": len(urows) * 3 * 2 * 3}
    for suite in ("main", "unsat"):
        path = out_dir / f"raw_{suite}.csv"
        if not path.exists():
            check(False, f"raw_{suite}.csv existe")
            continue
        df = load_raw(path)
        check(len(df) == expected[suite], f"raw_{suite}: {len(df)} linhas (esperado {expected[suite]})")
        key = ["instance_id", "method", "heuristic", "seed"]
        check(not df.duplicated(key).any(), f"raw_{suite}: sem execuções duplicadas")
        check(set(df.seed.unique()) == {0, 1, 2}, f"raw_{suite}: sementes {sorted(int(x) for x in df.seed.unique())} == [0, 1, 2]")
        req = ["status", "solved", "elapsed_time", "iterations", "solver_attempts",
               "residual_violations", "repairs", "clues_preserved", "final_board"]
        miss = {c: int(df[c].isna().sum()) for c in req if df[c].isna().any()}
        check(not miss, f"raw_{suite}: campos obrigatórios sem nulos {miss}")
        # reavaliação independente do sucesso a partir do tabuleiro final
        redo = []
        for r in df.itertuples():
            if not isinstance(r.final_board, str) or not isinstance(r.active_board, str):
                redo.append(0)
                continue
            fb, ab = B.str_to_board(r.final_board), B.str_to_board(r.active_board)
            redo.append(int(B.is_complete_valid(fb) and all(
                ab[i][j] in (0, fb[i][j]) for i in range(4) for j in range(4))))
        check((np.array(redo) == df.solved.values).all(),
              f"raw_{suite}: `solved` reproduzido a partir de final_board/active_board")
        check((df.eval_agree == 1).all(), f"raw_{suite}: KB e checagem direta concordam em todas as execuções")
        check(((df.status == "solved") == (df.solved == 1)).all(), f"raw_{suite}: status=='solved' ⇔ solved==1")
        check(((df.solved == 1) <= (df.residual_violations == 0)).all(), f"raw_{suite}: solved ⇒ 0 violações")
        check((df.clues_preserved <= df.clues_total).all(), f"raw_{suite}: pistas preservadas ≤ total")
        if suite == "main":
            ok_ref = all(r.final_board == ref[r.instance_id] for r in df[df.solved == 1].itertuples())
            check(ok_ref, "main: toda solução encontrada == solução de referência (solução única)")
            check((df.repairs == 0).all() and (df.heuristic_invoked == 0).all(),
                  "main: nenhum relaxamento (pistas consistentes) — heurísticas nunca invocadas")
            check(((df.solved == 1) <= (df.clues_preserved == df.clues_total)).all(),
                  "main: solved ⇒ todas as pistas preservadas")
            rp = df[df.method.str.endswith("+maxsat")].copy()
            if not rp.empty:
                rp["base"] = rp.method
                g = rp.groupby(["instance_id", "base", "seed"])["solved"].nunique()
                check((g <= 1).all(), "main: heurísticas dão o mesmo resultado quando não são invocadas "
                      f"({int((g > 1).sum())} grupos divergentes)", warn=True)
            pr = paired(df)
            check(len(pr) == len(mrows) * 3, f"main: {len(pr)} pares LTN×LBM (esperado {len(mrows) * 3})")
        else:
            s = df[df.solved == 1]
            check((s.clues_relaxed >= 1).all(), "unsat: toda solução exigiu ≥ 1 pista relaxada")
            check((s.apply(lambda r: r.clues_preserved <= keep[r.instance_id], axis=1)).all(),
                  "unsat: pistas preservadas ≤ ótimo possível (max_clues_keepable)")
    print("\nRESULTADO:", "OK" if fails == 0 else f"{fails} verificação(ões) FALHARAM")
    return fails == 0
