"""Linha de comando: ``python -m sudoku_9x9 <comando>``.

  kb                         contagem de cláusulas da KB base
  solve  [--example NOME | --board 81chars] [--method exact|lbm] [--seed N]
  repair [--example NOME | --board 81chars] [--solver lbm|exact] [--heuristic H] [--seed N]
"""
from __future__ import annotations

import argparse
import sys

from . import exact, kb, lbm, repair, verify
from .examples import EXAMPLES


def _board(a):
    return kb.board_from_string(a.board if a.board else EXAMPLES[a.example])


def _show(b):
    return "\n".join(" ".join(str(v) if v else "." for v in row) for row in b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sudoku_9x9", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("kb")
    for name in ("solve", "repair"):
        p = sub.add_parser(name)
        p.add_argument("--example", choices=sorted(EXAMPLES), default="classico")
        p.add_argument("--board")
        p.add_argument("--seed", type=int, default=0)
        if name == "solve":
            p.add_argument("--method", choices=["exact", "lbm"], default="exact")
        else:
            p.add_argument("--solver", choices=["lbm", "exact"], default="lbm")
            p.add_argument("--heuristic", choices=repair.HEURISTICS, default="degree")
    a = ap.parse_args(argv)
    if a.cmd == "kb":
        print(f"variáveis={kb.N_VARS} cláusulas-base={len(kb.base_kb())} "
              f"(R1..R4 = {kb.N_CLAUSES_PER_RULE} cada)")
        return 0
    b = _board(a)
    print("Tabuleiro:\n" + _show(b))
    if a.cmd == "solve":
        if a.method == "exact":
            sols = exact.solve(b, 1)
            out = sols[0] if sols else None
        else:
            out = lbm.solve(b, seed=a.seed)["board"]
        ok = out is not None and verify.is_valid_solution(out, b)
        print("\nSolução:\n" + (_show(out) if out else "(nenhuma)"))
        print(f"\nválida (checagem independente): {ok}")
        return 0 if ok else 1
    r = repair.repair_solve(b, solver=a.solver, heuristic=a.heuristic, seed=a.seed)
    print(f"\nstatus={r['status']} rodadas={r['rounds']} pistas preservadas "
          f"{r['clues_preserved']}/{r['clues_total']} relaxadas={r['relaxed']}")
    print(_show(r["board"]))
    return 0 if r["solved"] else 1


if __name__ == "__main__":
    sys.exit(main())
