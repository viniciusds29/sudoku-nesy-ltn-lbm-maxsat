"""Referências INDEPENDENTES do código testado (não importam sudoku.kb).

* ``all_grids``  — força bruta: os 288 Sudokus 4x4 completos válidos.
* ``is_valid_grid`` / ``solutions_of`` — verificação direta das regras.
* ``fuzzy_rules_reference`` — semântica fuzzy de R1..R4 escrita à mão em
  PyTorch puro, para comparar com a implementação via LTNtorch.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from itertools import permutations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "data" / "sample_boards.csv"


def is_valid_grid(g) -> bool:
    """Grade completa 4x4 satisfaz linhas, colunas e blocos?"""
    full = [1, 2, 3, 4]
    for i in range(4):
        if sorted(g[i]) != full or sorted(g[r][i] for r in range(4)) != full:
            return False
    for br in (0, 2):
        for bc in (0, 2):
            if sorted(g[br + a][bc + b] for a in range(2) for b in range(2)) != full:
                return False
    return True


@lru_cache(maxsize=1)
def all_grids():
    rows = list(permutations(range(1, 5)))
    return tuple(g for a in rows for b in rows for c in rows for d in rows
                 for g in [(a, b, c, d)] if is_valid_grid(g))


def respects_clues(g, board) -> bool:
    return all(board[r][c] in (0, g[r][c]) for r in range(4) for c in range(4))


def solutions_of(board):
    return [g for g in all_grids() if respects_clues(g, board)]


def load_samples():
    out = []
    with open(SAMPLE_CSV) as f:
        for row in csv.reader(f):
            v = [int(t) for t in row[:16]]
            out.append(([v[i * 4:(i + 1) * 4] for i in range(4)], row[16].strip()))
    return out


# ---------------------------------------------------------------------------
# Semântica fuzzy de referência
# ---------------------------------------------------------------------------
def _pmean(a, p, dims):
    return a.pow(p).mean(dims).pow(1 / p)


def _pmean_error(a, p, dims):
    return 1 - (1 - a).pow(p).mean(dims).pow(1 / p)


def _exactly_one(g, p_e, p_f):
    """g: (G1, G2, 4) — dois índices de grupo e o eixo 'membro do grupo'."""
    import torch  # import tardio: o resto do módulo roda sem torch
    off = 1 - torch.eye(4)
    at_least = _pmean(g, p_e, -1)
    both = g.unsqueeze(-1) * g.unsqueeze(-2)
    implies = 1 - off + off * (1 - both)          # Reichenbach(neq, ¬both)
    at_most = _pmean_error(implies, p_f, (-1, -2))
    return _pmean_error(at_least * at_most, p_f, (0, 1))


def fuzzy_rules_reference(x, p_e=2, p_f=4):
    """x: (4,4,4) graus de verdade x[r,c,k] (0-indexado)."""
    import torch
    blocks = torch.stack([x[br:br + 2, bc:bc + 2].reshape(4, 4)
                          for br in (0, 2) for bc in (0, 2)])   # (b, cell, k)
    return {
        "R1": _exactly_one(x, p_e, p_f),                     # (r, c | k)
        "R2": _exactly_one(x.permute(0, 2, 1), p_e, p_f),    # (r, k | c)
        "R3": _exactly_one(x.permute(1, 2, 0), p_e, p_f),    # (c, k | r)
        "R4": _exactly_one(blocks.permute(0, 2, 1), p_e, p_f),  # (b, k | cell)
    }
