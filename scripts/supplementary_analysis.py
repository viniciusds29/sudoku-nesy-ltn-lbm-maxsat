#!/usr/bin/env python3
"""Cálculos suplementares citados em ``docs/ANALISE.md`` (reproduzíveis).

Lê SOMENTE dados versionados (``data/*.csv`` e ``results/raw_*.csv``) e grava CSVs e um
resumo em ``results/supplementary/``. Não altera nenhum resultado oficial e usa apenas
numpy/pandas (nem torch nem PySAT). Os resultados NÃO fazem parte das 936 execuções
oficiais nem das tabelas de ``results/tables/``: são análises descritivas posteriores.

    python scripts/supplementary_analysis.py            # grava em results/supplementary/
    python scripts/supplementary_analysis.py --check    # compara com os CSVs já gravados

Saídas
------
valid_grids.csv           as 288 grades válidas de Sudoku 4×4 (enumeração por força bruta)
cells_diff_failures.csv   células diferentes nas falhas do LBM (vs. solução única e vs. LTN)
near_solutions.csv        por instância principal: nº de "quase-soluções" e falhas do LBM
u01_minimal_cores.csv     núcleos minimais de conflito entre as pistas de U01
u05_relaxation.csv        U05: satisfatibilidade e nº de soluções ao relaxar cada pista
u05_failure_boards.csv    U05: tabuleiro final das execuções LTN + MaxSAT que falharam
time_pairs.csv            razão de tempo LTN/LBM nos pares em que ambos resolveram
summary.txt               estatísticas agregadas (correlação, médias, medianas etc.)
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "supplementary"


# --------------------------------------------------------------------------- grades
def valid_grids() -> list[str]:
    """As 288 grades 4×4 válidas, como strings de 16 dígitos (ordem de leitura)."""
    rows = list(permutations("1234"))
    out = []
    for a in rows:
        for b in rows:
            for c in rows:
                for d in rows:
                    g = (a, b, c, d)
                    if all(len({g[r][c_] for r in range(4)}) == 4 for c_ in range(4)) and all(
                        len({g[br + i][bc + j] for i in range(2) for j in range(2)}) == 4
                        for br in (0, 2) for bc in (0, 2)
                    ):
                        out.append("".join("".join(r) for r in g))
    return out


def clues(board: str) -> list[tuple[int, str]]:
    """Pistas como (índice 0..15, dígito)."""
    return [(i, ch) for i, ch in enumerate(board) if ch != "0"]


def satisfies(grid: str, cl) -> bool:
    return all(grid[i] == d for i, d in cl)


def solutions(board: str, grids: list[str]) -> list[str]:
    cl = clues(board)
    return [g for g in grids if satisfies(g, cl)]


def label(i: int) -> str:
    return f"({i // 4 + 1},{i % 4 + 1})"


def n_diff(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


# --------------------------------------------------------------------------- análises
def near_solutions(board: str, grids: list[str]) -> int:
    """Grades válidas que respeitam todas as pistas menos exatamente uma."""
    cl = clues(board)
    return sum(1 for g in grids if sum(g[i] != d for i, d in cl) == 1)


def minimal_cores(board: str, grids: list[str]) -> list[list[tuple[int, str]]]:
    """Subconjuntos minimais de pistas inconsistentes com R1–R4 (por enumeração)."""
    cl = clues(board)
    sat = lambda sub: any(satisfies(g, sub) for g in grids)
    cores: list[tuple] = []
    for k in range(1, len(cl) + 1):
        for sub in combinations(cl, k):
            if any(set(c) <= set(sub) for c in cores):
                continue  # contém um núcleo menor
            if not sat(sub):
                cores.append(sub)
    return [list(c) for c in cores]


def run(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    grids = valid_grids()
    assert len(grids) == 288
    pd.DataFrame({"grid_id": range(288), "grid": grids}).to_csv(out / "valid_grids.csv", index=False)

    main = pd.read_csv(ROOT / "data" / "benchmark_main.csv", dtype=str)
    unsat = pd.read_csv(ROOT / "data" / "benchmark_unsat.csv", dtype=str)
    raw = pd.read_csv(ROOT / "results" / "raw_main.csv", dtype={"board": str, "final_board": str, "active_board": str})
    raw_u = pd.read_csv(ROOT / "results" / "raw_unsat.csv", dtype={"board": str, "final_board": str, "active_board": str})

    # solução única de cada instância principal (recalculada por enumeração)
    sol = {}
    for _, r in main.iterrows():
        s = solutions(r["board"], grids)
        assert len(s) == 1, r["instance_id"]
        sol[r["instance_id"]] = s[0]

    # --- 1/3. falhas do LBM: células diferentes -------------------------------
    lbm = raw[(raw.method == "lbm") & (raw.solved == 0)].copy()
    ltn = raw[raw.method == "ltn"].set_index(["instance_id", "seed"])
    rows = []
    for _, r in lbm.iterrows():
        ltn_board = ltn.loc[(r.instance_id, r.seed), "final_board"]
        rows.append(dict(
            instance_id=r.instance_id, seed=r.seed, final_board_lbm=r.final_board,
            cells_diff_vs_solution=n_diff(r.final_board, sol[r.instance_id]),
            cells_diff_vs_ltn=n_diff(r.final_board, ltn_board),
            viol_R1=r.viol_R1, viol_R2=r.viol_R2, viol_R3=r.viol_R3, viol_R4=r.viol_R4, viol_R5=r.viol_R5,
            is_valid_grid=int(r.final_board in set(grids)),
        ))
    fail = pd.DataFrame(rows)
    fail.to_csv(out / "cells_diff_failures.csv", index=False)

    # --- 2. quase-soluções ------------------------------------------------------
    nfail = raw[(raw.method == "lbm") & (raw.solved == 0)].groupby("instance_id").size()
    ns = pd.DataFrame({
        "instance_id": main.instance_id,
        "difficulty": main.difficulty,
        "n_clues": [len(clues(b)) for b in main.board],
        "near_solutions": [near_solutions(b, grids) for b in main.board],
    })
    ns["lbm_failures"] = ns.instance_id.map(nfail).fillna(0).astype(int)
    ns.to_csv(out / "near_solutions.csv", index=False)
    failed = ns[ns.lbm_failures > 0]
    never = ns[ns.lbm_failures == 0]
    r_corr = float(np.corrcoef(ns.near_solutions, ns.lbm_failures)[0, 1])

    # --- 4. núcleos minimais de U01 ---------------------------------------------
    u01 = unsat[unsat.instance_id == "U01"].iloc[0].board
    cores = minimal_cores(u01, grids)
    pd.DataFrame([dict(core_id=i + 1, size=len(c), clues=" ".join(f"{label(p)}={d}" for p, d in c))
                  for i, c in enumerate(cores)]).to_csv(out / "u01_minimal_cores.csv", index=False)
    in_all = set.intersection(*[{p for p, _ in c} for c in cores]) if cores else set()

    # --- 5. U05: relaxamento de pistas ------------------------------------------
    u05 = unsat[unsat.instance_id == "U05"].iloc[0].board
    cl05 = clues(u05)
    rel = [dict(relaxed="(nenhuma)", n_clues=len(cl05), n_solutions=len(solutions(u05, grids)), satisfiable=int(bool(solutions(u05, grids))))]
    for p, d in cl05:
        b = "".join("0" if i == p else ch for i, ch in enumerate(u05))
        s = solutions(b, grids)
        rel.append(dict(relaxed=f"{label(p)}={d}", n_clues=len(cl05) - 1, n_solutions=len(s), satisfiable=int(bool(s))))
    pd.DataFrame(rel).to_csv(out / "u05_relaxation.csv", index=False)
    u05_fail = raw_u[(raw_u.instance_id == "U05") & (raw_u.solved == 0)][
        ["method", "heuristic", "seed", "status", "repair_status", "clues_preserved", "active_board", "final_board"]]
    u05_fail.to_csv(out / "u05_failure_boards.csv", index=False)

    # --- tempo LTN/LBM ----------------------------------------------------------
    lbm_all = raw[raw.method == "lbm"].set_index(["instance_id", "seed"])
    pairs = []
    for (iid, sd), r in ltn.iterrows():
        o = lbm_all.loc[(iid, sd)]
        if r.solved == 1 and o.solved == 1:
            pairs.append(dict(instance_id=iid, seed=sd, t_ltn=r.elapsed_time, t_lbm=o.elapsed_time,
                              ratio_ltn_over_lbm=r.elapsed_time / o.elapsed_time,
                              cells_diff=n_diff(r.final_board, o.final_board)))
    tp = pd.DataFrame(pairs)
    tp.to_csv(out / "time_pairs.csv", index=False)

    s = {
        "grades_validas": len(grids),
        "falhas_lbm_principal": len(fail),
        "falhas_lbm_todas_grade_valida": int(fail.is_valid_grid.all()) if len(fail) else None,
        "falhas_lbm_R1_a_R4_zero": int(((fail[["viol_R1", "viol_R2", "viol_R3", "viol_R4"]].sum(axis=1)) == 0).all()),
        "falhas_lbm_so_R5": int(((fail.viol_R5 == 1)).all()),
        "cells_diff_vs_solucao_min_max": (int(fail.cells_diff_vs_solution.min()), int(fail.cells_diff_vs_solution.max())),
        "cells_diff_vs_ltn_min_max": (int(fail.cells_diff_vs_ltn.min()), int(fail.cells_diff_vs_ltn.max())),
        "instancias_com_falha_lbm": sorted(failed.instance_id),
        "quase_solucoes_instancias_com_falha": (int(failed.near_solutions.min()), int(failed.near_solutions.max()), round(float(failed.near_solutions.mean()), 2)),
        "quase_solucoes_media_sem_falha": round(float(never.near_solutions.mean()), 2),
        "n_instancias_sem_falha": len(never),
        "correlacao_pearson_quase_solucoes_x_falhas": round(r_corr, 3),
        "U01_n_nucleos_minimais": len(cores),
        "U01_pistas_em_todos_os_nucleos": sorted(label(p) for p in in_all),
        "U05_solucoes_do_tabuleiro_original": len(solutions(u05, grids)),
        "U05_remocoes_unicas_que_tornam_satisfazivel": [r["relaxed"] for r in rel[1:] if r["satisfiable"]],
        "U05_solucoes_apos_relaxar_otimo": [r["n_solutions"] for r in rel[1:] if r["satisfiable"]],
        "U05_falhas_ltn_maxsat": len(u05_fail),
        "U05_tabuleiros_finais_distintos_nas_falhas": int(u05_fail.final_board.nunique()),
        "pares_ambos_resolveram": len(tp),
        "pares_cells_diff_zero": int((tp.cells_diff == 0).sum()),
        "pares_lbm_mais_rapido": int((tp.ratio_ltn_over_lbm > 1).sum()),
        "razao_tempo_mediana_ltn_sobre_lbm": round(float(tp.ratio_ltn_over_lbm.median()), 2),
    }
    with open(out / "summary.txt", "w", encoding="utf-8") as f:
        f.write("# Cálculos suplementares (gerados por scripts/supplementary_analysis.py)\n")
        for k, v in s.items():
            f.write(f"{k}: {v}\n")
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="recalcula em diretório temporário e compara com results/supplementary/")
    a = ap.parse_args()
    if not a.check:
        s = run(OUT)
        print(open(OUT / "summary.txt", encoding="utf-8").read())
        return 0
    import filecmp
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        run(Path(t))
        bad = [p.name for p in sorted(Path(t).iterdir())
               if not (OUT / p.name).exists() or not filecmp.cmp(p, OUT / p.name, shallow=False)]
    print("IGUAL aos arquivos versionados" if not bad else f"DIFERENÇAS: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
