"""Experimento COMPLEMENTAR do 9×9 (não faz parte da bateria oficial do 4×4).

Gera puzzles de solução única a partir de uma grade fixa por transformações que preservam
as regras (semente fixa), roda o LBM 9×9 (várias sementes) e o reparo com as três
heurísticas em versões inconsistentes dos puzzles. Resultados em ``sudoku_9x9/results/``:

    python -m sudoku_9x9.experiment [--out-dir sudoku_9x9/results]

Amostras pequenas; resultados descritivos, sem teste estatístico.
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

from . import exact, kb, lbm, repair, verify
from .examples import EXAMPLES

CLUE_TARGETS = (45, 36, 30)  # "fácil", "médio", "difícil" (apenas rótulos pela nº de pistas)
GEN_SEED = 20261214
LBM_SEEDS = range(5)
REPAIR_SEEDS = range(3)
NODE_BUDGET = 300_000  # nós de busca por chamada exata no reparo


def transform(grid, rng):
    """Embaralha uma grade válida preservando as regras (dígitos, linhas/colunas em faixas)."""
    perm = list(range(1, 10))
    rng.shuffle(perm)
    g = [[perm[v - 1] for v in row] for row in grid]
    bands = list(range(3)); rng.shuffle(bands)
    rows = [3 * b + i for b in bands for i in rng.sample(range(3), 3)]
    stacks = list(range(3)); rng.shuffle(stacks)
    cols = [3 * s + i for s in stacks for i in rng.sample(range(3), 3)]
    return [[g[r][c] for c in cols] for r in rows]


def make_puzzle(solution, n_clues, rng):
    """Remove pistas em ordem aleatória mantendo solução única, até ``n_clues`` (ou até não poder)."""
    p = [row[:] for row in solution]
    cells = [(r, c) for r in range(9) for c in range(9)]
    rng.shuffle(cells)
    n = 81
    for r, c in cells:
        if n <= n_clues:
            break
        v = p[r][c]
        p[r][c] = 0
        if exact.count_solutions(p, 2) == 1:
            n -= 1
        else:
            p[r][c] = v
    return p


def _sat(b):
    try:
        return exact.is_satisfiable(b, NODE_BUDGET)
    except exact.BudgetExceeded:
        return True  # desconhecido: não usa como variante inconsistente


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "results"))
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(GEN_SEED)
    base = kb.board_from_string(EXAMPLES["classico_solucao"])

    puzzles = []  # (id, board, solution)
    classic = kb.board_from_string(EXAMPLES["classico"])
    puzzles.append(("P00_classico", classic, exact.solve(classic, 1)[0]))
    for i, n in enumerate(CLUE_TARGETS, 1):
        sol = transform(base, rng)
        puz = make_puzzle(sol, n, rng)
        assert exact.count_solutions(puz, 2) == 1
        puzzles.append((f"P{i:02d}_{n}", puz, sol))

    with open(out / "puzzles.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["puzzle_id", "n_clues", "board", "solution"])
        for pid, b, s in puzzles:
            w.writerow([pid, len(kb.clues_of(b)), kb.board_to_string(b), kb.board_to_string(s)])

    rows = []
    print("LBM 9×9 (5 reinícios × 400 000 passos por semente; sucesso = verificação independente)")
    for pid, b, s in puzzles:
        for seed in LBM_SEEDS:
            t = time.time()
            r = lbm.solve(b, seed=seed)
            ok = verify.is_valid_solution(r["board"], b)
            rows.append(dict(puzzle_id=pid, n_clues=len(kb.clues_of(b)), seed=seed, solved=int(ok),
                             same_as_reference=int(r["board"] == s), converged=int(r["converged"]),
                             energy=r["energy"], iterations=r["iterations"], restarts=r["restarts"],
                             elapsed_time=round(time.time() - t, 3)))
        sub = [x for x in rows if x["puzzle_id"] == pid]
        print(f"  {pid:14s} pistas={len(kb.clues_of(b)):2d}  resolvidos {sum(x['solved'] for x in sub)}/{len(sub)}  "
              f"tempo médio {sum(x['elapsed_time'] for x in sub) / len(sub):.2f}s")
    with open(out / "lbm_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # versões inconsistentes: troca o valor de uma pista por outro (só mantém se ficar insatisfatível)
    rrows = []
    r2 = random.Random(GEN_SEED + 1)
    variants = []
    for pid, b, s in puzzles:
        cl = kb.clues_of(b)
        for _ in range(50):
            r_, c_, k = r2.choice(cl)
            nb = [row[:] for row in b]
            nb[r_][c_] = r2.choice([v for v in range(1, 10) if v != k])
            if not _sat(nb):
                variants.append((f"{pid}_x", nb, b, (r_, c_, k)))
                break
    print("\nReparo (backend exato) em versões inconsistentes (1 pista alterada)")
    for vid, nb, orig, changed in variants:
        for h in repair.HEURISTICS:
            for seed in REPAIR_SEEDS:
                t = time.time()
                res = repair.repair_solve(nb, solver="exact", heuristic=h, seed=seed,
                                           diag_max_nodes=NODE_BUDGET)
                rrows.append(dict(variant_id=vid, heuristic=h, seed=seed, status=res["status"],
                                  clues_total=res["clues_total"], clues_preserved=res["clues_preserved"],
                                  n_relaxed=len(res["relaxed"]), rounds=res["rounds"],
                                  valid=int(verify.is_valid_solution(res["board"], res["active_board"])),
                                  elapsed_time=round(time.time() - t, 3)))
        print(f"  {vid} concluído", flush=True)
    with open(out / "repair_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rrows[0]))
        w.writeheader()
        w.writerows(rrows)
    for h in repair.HEURISTICS:
        sub = [x for x in rrows if x["heuristic"] == h]
        print(f"  {h:7s} resolvidos {sum(x['valid'] for x in sub)}/{len(sub)}  "
              f"pistas preservadas (média) {sum(x['clues_preserved'] for x in sub) / len(sub):.2f} "
              f"de {sum(x['clues_total'] for x in sub) / len(sub):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
