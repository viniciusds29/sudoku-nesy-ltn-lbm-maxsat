"""Executa o reparo MaxSAT sobre linhas do CSV e grava os traces.

    python scripts/run_maxsat.py --solver lbm --heuristic greedy --rows 3 5
    python scripts/run_maxsat.py --matrix --seeds 0 1 2

``otimo`` é o máximo de pistas preserváveis, obtido por força bruta sobre as
288 grades. Serve só para AUDITAR o resultado; o reparo não o usa.
"""
from __future__ import annotations

import argparse
import csv
import sys
from itertools import permutations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sudoku.maxsat_repair import HEURISTICS, repair           # noqa: E402
from sudoku.repair_trace import save_json, to_markdown           # noqa: E402
from sudoku.solvers import SOLVERS                               # noqa: E402


def valid_grids():
    """As 288 grades: permutações nas linhas, filtradas por colunas e blocos."""
    rows = [list(p) for p in permutations(range(1, 5))]
    out = []
    for a, b, c, d in product(rows, repeat=4):
        g = [a, b, c, d]
        if all(len(set(col)) == 4 for col in zip(*g)) and all(
                len({g[i][j], g[i][j + 1], g[i + 1][j], g[i + 1][j + 1]}) == 4
                for i in (0, 2) for j in (0, 2)):
            out.append(g)
    assert len(out) == 288
    return out


def optimum(board, grids) -> int:
    return max(sum(1 for r in range(4) for c in range(4)
                   if board[r][c] and board[r][c] == g[r][c]) for g in grids)


def load(path):
    with open(path) as f:
        return [[[int(v) for v in row[i * 4:i * 4 + 4]] for i in range(4)]
                for row in csv.reader(f) if row]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=ROOT / "data" / "sample_boards.csv")
    ap.add_argument("--rows", nargs="+", type=int, default=[3, 5])
    ap.add_argument("--solver", choices=list(SOLVERS), default="lbm")
    ap.add_argument("--heuristic", choices=list(HEURISTICS), default="degree")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--matrix", action="store_true", help="todas as 6 combinações")
    ap.add_argument("--out", type=Path, help="diretório para traces JSON e Markdown")
    args = ap.parse_args()

    boards, grids = load(args.csv), valid_grids()
    combos = ([(s, h) for s in SOLVERS for h in HEURISTICS] if args.matrix
              else [(args.solver, args.heuristic)])
    print("linha,solver,heuristica,semente,status,execucoes,reparos,preservadas,otimo,tempo_s")
    for row in args.rows:
        board = boards[row - 1]
        for s, h in combos:
            for seed in args.seeds:
                res = repair(board, SOLVERS[s](), heuristic=h, seed=seed,
                             max_iter=args.max_iter, verbose=False)
                print(f"{row},{s},{h},{seed},{res['status']},{len(res['history'])},"
                      f"{res['n_repairs']},{res['clues_preserved']},"
                      f"{optimum(board, grids)},{res['time_s']:.2f}", flush=True)
                if args.out:
                    stem = args.out / f"linha{row}_{s}_{h}_s{seed}"
                    save_json(res, stem.with_suffix(".json"))
                    stem.with_suffix(".md").write_text(
                        to_markdown(res, f"Linha {row}"), encoding="utf-8")


if __name__ == "__main__":
    main()
