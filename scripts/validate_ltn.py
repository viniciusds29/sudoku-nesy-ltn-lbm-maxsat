"""Validação complementar do LTN (NÃO é o benchmark oficial do trabalho).

Gera puzzles satisfatíveis a partir das 288 grades válidas, com 4/6/8 pistas,
roda o LTN com 2 sementes e valida cada saída com Minisat (PySAT).

    python scripts/validate_ltn.py --n 10 --out results/validate_ltn.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pysat.solvers import Minisat22  # noqa: E402

from sudoku import kb  # noqa: E402
from sudoku.ltn_solver import solve  # noqa: E402


def valid_grids():
    rows = list(permutations(range(1, 5)))
    out = []
    for g in ((a, b, c, d) for a in rows for b in rows for c in rows for d in rows):
        cols_ok = all(len({g[r][c] for r in range(4)}) == 4 for c in range(4))
        blk_ok = all(len({g[br + i][bc + j] for i in range(2) for j in range(2)}) == 4
                     for br in (0, 2) for bc in (0, 2))
        if cols_ok and blk_ok:
            out.append(g)
    return out


def minisat_accepts(grid, board):
    assum = [kb.var_index(r, c, k) * (1 if grid[r - 1][c - 1] == k else -1)
             for r in range(1, 5) for c in range(1, 5) for k in range(1, 5)]
    with Minisat22(bootstrap_with=kb.to_dimacs_clauses(kb.build_kb(board))) as s:
        return s.solve(assumptions=assum)


def n_solutions(board):
    with Minisat22(bootstrap_with=kb.to_dimacs_clauses(kb.build_kb(board))) as s:
        return sum(1 for _ in s.enum_models())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="puzzles por nº de pistas")
    ap.add_argument("--clues", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--gen-seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=Path("results/validate_ltn.csv"))
    args = ap.parse_args()

    rng = random.Random(args.gen_seed)
    grids = valid_grids()
    assert len(grids) == 288
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for n_clues in args.clues:
        for i in range(args.n):
            g = rng.choice(grids)
            keep = set(rng.sample(range(16), n_clues))
            board = [[g[r][c] if r * 4 + c in keep else 0 for c in range(4)] for r in range(4)]
            nsol = n_solutions(board)
            for seed in args.seeds:
                t = time.perf_counter()
                res = solve(board, seed=seed)
                dt = time.perf_counter() - t
                ok = minisat_accepts(res["board"], board)
                assert ok == res["converged"], "validação interna diverge do Minisat"
                rows.append({"clues": n_clues, "puzzle": i, "seed": seed, "n_solutions": nsol,
                             "solved": ok, "iters": res["iters"], "n_viol": res["n_viol"],
                             "time_s": round(dt, 3), "sat": round(res["sat"], 4),
                             "board": "".join(str(v) for row in board for v in row)})
                print(rows[-1], flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nnº pistas | resolvidos | iters médias (resolvidos) | tempo médio (s)")
    for n_clues in args.clues:
        sub = [r for r in rows if r["clues"] == n_clues]
        solved = [r for r in sub if r["solved"]]
        it = sum(r["iters"] for r in solved) / max(1, len(solved))
        tm = sum(r["time_s"] for r in sub) / len(sub)
        print(f"{n_clues:9d} | {len(solved):3d}/{len(sub):<3d}    | {it:8.1f}                  | {tm:.2f}")


if __name__ == "__main__":
    main()
