"""Validações complementares do LBM (NÃO fazem parte do benchmark oficial nem da comparação LTN × LBM).

Subcomandos (cada um imprime uma tabela e grava um CSV em ``results/``):

  puzzles   taxa de sucesso em puzzles NOVOS (gerados de grades válidas, 4/6/8 pistas),
            cada saída checada no Minisat.
  samples   os 6 tabuleiros de data/sample_boards.csv (inclui os 2 insatisfatíveis).
  ablation  parâmetros do template (5→0,05) vs calibrados; mistura de movimentos.
  generate  caráter generativo: do tabuleiro VAZIO, N execuções independentes;
            quantas das 288 grades aparecem e quão uniforme é a distribuição.
  chain     cadeia de temperatura constante: energia média/violações × T.

    python scripts/validate_lbm.py puzzles --n 10
    python scripts/validate_lbm.py generate --n 300
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pysat.solvers import Minisat22  # noqa: E402

from sudoku import kb  # noqa: E402
from sudoku.lbm_solver import LogicalBoltzmannMachine, board_to_state  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def valid_grids():
    from itertools import permutations
    rows = list(permutations(range(1, 5)))
    out = []
    for g in ((a, b, c, d) for a in rows for b in rows for c in rows for d in rows):
        if (all(len({g[r][c] for r in range(4)}) == 4 for c in range(4))
                and all(len({g[br + i][bc + j] for i in range(2) for j in range(2)}) == 4
                        for br in (0, 2) for bc in (0, 2))):
            out.append(g)
    return out


def minisat_accepts(x, board) -> bool:
    assum = [(v + 1) * (1 if x[v] else -1) for v in range(64)]
    with Minisat22(bootstrap_with=kb.to_dimacs_clauses(kb.build_kb(board))) as s:
        return s.solve(assumptions=assum)


def n_solutions(board) -> int:
    with Minisat22(bootstrap_with=kb.to_dimacs_clauses(kb.build_kb(board))) as s:
        return sum(1 for _ in s.enum_models())


def load_samples():
    out = []
    with open(ROOT / "data" / "sample_boards.csv") as f:
        for row in csv.reader(f):
            v = [int(t) for t in row[:16]]
            out.append(([v[i * 4:(i + 1) * 4] for i in range(4)], row[16].strip()))
    return out


def save(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"[gravado] {path}")


def cmd_puzzles(a):
    rng = random.Random(a.gen_seed)
    grids = valid_grids()
    rows = []
    for n_clues in a.clues:
        for i in range(a.n):
            g = rng.choice(grids)
            keep = set(rng.sample(range(16), n_clues))
            board = [[g[r][c] if 4 * r + c in keep else 0 for c in range(4)] for r in range(4)]
            nsol = n_solutions(board)
            lbm = LogicalBoltzmannMachine.from_board(board)
            for seed in a.seeds:
                t = time.time()
                res = lbm.solve(board, seed=seed)
                dt = time.time() - t
                valid = res["converged"] and minisat_accepts(res["x"], board)
                assert res["converged"] == valid or not res["converged"]
                rows.append(dict(clues=n_clues, puzzle=i, n_solutions=nsol, seed=seed,
                                 solved=int(res["converged"]), minisat_ok=int(valid),
                                 steps=res["iters"], restarts=res["restarts_used"],
                                 n_viol=res["n_viol"], energy=res["energy"],
                                 time_s=round(dt, 3),
                                 R1=res["violations_by_rule"].get("R1", 0),
                                 R2=res["violations_by_rule"].get("R2", 0),
                                 R3=res["violations_by_rule"].get("R3", 0),
                                 R4=res["violations_by_rule"].get("R4", 0),
                                 R5=res["violations_by_rule"].get("R5", 0)))
    print("pistas | resolvidos | passos médios | tempo médio (s)")
    for nc in a.clues:
        sub = [r for r in rows if r["clues"] == nc]
        print(f"{nc:6d} | {sum(r['solved'] for r in sub):2d}/{len(sub):<2d}"
              f"     | {np.mean([r['steps'] for r in sub]):9.0f}     | "
              f"{np.mean([r['time_s'] for r in sub]):.2f}")
    fails = [r for r in rows if not r["solved"]]
    print("falhas:", [(r["clues"], r["puzzle"], r["seed"], r["n_solutions"], r["n_viol"]) for r in fails])
    print("violações residuais nas falhas (R1..R5):",
          {k: sum(r[k] for r in fails) for k in ("R1", "R2", "R3", "R4", "R5")})
    save(rows, a.out or ROOT / "results" / "validate_lbm_puzzles.csv")


def cmd_samples(a):
    rows = []
    for idx, (board, label) in enumerate(load_samples(), 1):
        nsol = n_solutions(board)
        lbm = LogicalBoltzmannMachine.from_board(board)
        for seed in a.seeds:
            t = time.time()
            res = lbm.solve(board, seed=seed)
            rows.append(dict(row=idx, label=label, n_solutions=nsol, seed=seed,
                             solved=int(res["converged"]), steps=res["iters"],
                             restarts=res["restarts_used"], n_viol=res["n_viol"],
                             energy=res["energy"], time_s=round(time.time() - t, 3),
                             by_rule=res["violations_by_rule"]))
            print(rows[-1])
    save(rows, a.out or ROOT / "results" / "validate_lbm_samples.csv")


def cmd_ablation(a):
    sat = [b for i, (b, _) in enumerate(load_samples()) if i in (0, 1, 3, 5)]
    configs = [
        ("template (T 5→0,05, 20k passos)", dict(n_steps=20_000, tau_init=5.0, tau_final=0.05)),
        ("calibrado 20k passos", dict(n_steps=20_000)),
        ("calibrado 50k passos (padrão)", dict(n_steps=50_000)),
        ("só flip (1,0,0), 50k", dict(n_steps=50_000, move_probs=(1.0, 0.0, 0.0))),
        ("sem swap (0.3,0.7,0), 50k", dict(n_steps=50_000, move_probs=(0.3, 0.7, 0.0))),
        ("sem reassign (0.3,0,0.7), 50k", dict(n_steps=50_000, move_probs=(0.3, 0.0, 0.7))),
        ("linear 9→6, 50k", dict(n_steps=50_000, schedule="linear")),
    ]
    rows = []
    print("configuração (1 reinício por execução; 4 tabuleiros × 10 sementes)")
    for name, kw in configs:
        ok = tot = 0
        t = time.time()
        for b in sat:
            lbm = LogicalBoltzmannMachine.from_board(b)
            for s in range(a.seeds_n):
                r = lbm.solve(b, n_restarts=1, seed=s, **kw)
                ok += r["converged"]
                tot += 1
        rows.append(dict(config=name, solved=ok, total=tot, time_s=round(time.time() - t, 1)))
        print(f"  {name:36s} {ok:2d}/{tot}  ({time.time() - t:.1f}s)")
    save(rows, a.out or ROOT / "results" / "validate_lbm_ablation.csv")


def cmd_generate(a):
    grids = valid_grids()
    index = {g: i for i, g in enumerate(grids)}
    empty = [[0] * 4 for _ in range(4)]
    lbm = LogicalBoltzmannMachine.from_board(empty)
    counts = Counter()
    ok = 0
    t = time.time()
    for seed in range(a.n):
        res = lbm.solve(empty, seed=seed)
        if res["converged"]:
            ok += 1
            g = tuple(tuple(r) for r in res["board"])
            assert g in index and lbm.is_solution(res["x"])
            counts[index[g]] += 1
    n = sum(counts.values())
    exp = n / 288
    chi2 = sum((counts.get(i, 0) - exp) ** 2 / exp for i in range(288))
    # distribuição nula do chi² sob uniformidade, por simulação (n amostras, 288 grades)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(2000):
        c = np.bincount(rng.integers(0, 288, n), minlength=288)
        null.append(((c - exp) ** 2 / exp).sum())
    pval = float(np.mean(np.array(null) >= chi2))
    first_cell = Counter(grids[i][0][0] for i in counts.elements())
    print(f"execuções: {a.n}, grades válidas geradas: {ok}, distintas: {len(counts)}/288 "
          f"({time.time() - t:.0f}s)")
    print(f"esperado por grade sob uniformidade: {exp:.2f}; máx observado: {max(counts.values())}")
    print(f"chi² = {chi2:.1f} (287 g.l.), p (Monte Carlo) = {pval:.3f}")
    print("valor da célula (1,1):", dict(sorted(first_cell.items())))
    save([dict(grid_index=i, count=counts.get(i, 0)) for i in range(288)],
         a.out or ROOT / "results" / "validate_lbm_generate.csv")


def cmd_chain(a):
    board = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
    lbm = LogicalBoltzmannMachine.from_board(board)
    rows = []
    print("T | viol. média | viol. mín | aceitação | P(estado válido)")
    for T in a.temps:
        rng = np.random.default_rng(0)
        x0 = board_to_state(board, 0.1, rng, "random")
        r = lbm.run_sa(x0, n_steps=a.steps, tau_init=T, tau_final=T, rng=rng,
                       stop_when_valid=False, collect_every=100, collect_after=a.steps // 5)
        nv = [lbm.n_violations(s) for s in r.samples]
        rows.append(dict(T=T, mean_viol=float(np.mean(nv)), min_viol=min(nv),
                         accept=r.accepted / max(1, r.accepted + r.rejected),
                         frac_valid=float(np.mean([v == 0 for v in nv]))))
        print(f"{T:4} | {rows[-1]['mean_viol']:6.1f} | {rows[-1]['min_viol']:3d} | "
              f"{rows[-1]['accept']:.3f} | {rows[-1]['frac_valid']:.3f}")
    save(rows, a.out or ROOT / "results" / "validate_lbm_chain.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("puzzles")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--clues", type=int, nargs="+", default=[4, 6, 8])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--gen-seed", type=int, default=2027)
    p.set_defaults(fn=cmd_puzzles)
    p = sub.add_parser("samples")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.set_defaults(fn=cmd_samples)
    p = sub.add_parser("ablation")
    p.add_argument("--seeds-n", type=int, default=10)
    p.set_defaults(fn=cmd_ablation)
    p = sub.add_parser("generate")
    p.add_argument("--n", type=int, default=300)
    p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("chain")
    p.add_argument("--temps", type=float, nargs="+", default=[3, 5, 6, 7, 8, 9, 10, 12, 15, 20])
    p.add_argument("--steps", type=int, default=100_000)
    p.set_defaults(fn=cmd_chain)
    for q in sub.choices.values():
        q.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
