"""Solver simbólico exato (busca com máscaras de bits e heurística MRV).

Serve a dois papéis: (i) contar/obter soluções de um tabuleiro (unicidade, verificação de
referência) e (ii) diagnosticar se as PISTAS são consistentes com as regras e, se não,
extrair um núcleo minimal de conflito. É independente do LBM.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

ALL = 0b111111111  # bits 0..8 = valores 1..9

_ROW = [r for r in range(9) for _ in range(9)]
_COL = [c for _ in range(9) for c in range(9)]
_BLK = [(r // 3) * 3 + c // 3 for r in range(9) for c in range(9)]


class BudgetExceeded(Exception):
    """O limite de nós de busca foi atingido (resultado desconhecido)."""


def _search(board: Sequence[Sequence[int]], limit: int, max_nodes: Optional[int]):
    g = [board[r][c] for r in range(9) for c in range(9)]
    row, col, blk = [0] * 9, [0] * 9, [0] * 9
    for i, v in enumerate(g):
        if v:
            b = 1 << (v - 1)
            if row[_ROW[i]] & b or col[_COL[i]] & b or blk[_BLK[i]] & b:
                return [], 0  # pistas duplicadas: nenhuma solução
            row[_ROW[i]] |= b
            col[_COL[i]] |= b
            blk[_BLK[i]] |= b
    sols: List[List[int]] = []
    nodes = 0

    def rec() -> bool:
        nonlocal nodes
        nodes += 1
        if max_nodes is not None and nodes > max_nodes:
            raise BudgetExceeded()
        best, best_mask, best_n = -1, 0, 10
        for i in range(81):
            if g[i]:
                continue
            m = ALL & ~(row[_ROW[i]] | col[_COL[i]] | blk[_BLK[i]])
            n = bin(m).count("1")
            if n < best_n:
                best, best_mask, best_n = i, m, n
                if n <= 1:
                    break
        if best < 0:
            sols.append(g[:])
            return len(sols) >= limit
        if best_n == 0:
            return False
        m = best_mask
        while m:
            b = m & -m
            m ^= b
            g[best] = b.bit_length()
            row[_ROW[best]] |= b
            col[_COL[best]] |= b
            blk[_BLK[best]] |= b
            stop = rec()
            row[_ROW[best]] &= ~b
            col[_COL[best]] &= ~b
            blk[_BLK[best]] &= ~b
            g[best] = 0
            if stop:
                return True
        return False

    rec()
    return sols, nodes


def solve(board: Sequence[Sequence[int]], limit: int = 1,
          max_nodes: Optional[int] = None) -> List[List[List[int]]]:
    """Até ``limit`` soluções (listas 9×9). Lista vazia = sem solução."""
    sols, _ = _search(board, limit, max_nodes)
    return [[s[r * 9:(r + 1) * 9] for r in range(9)] for s in sols]


def count_solutions(board: Sequence[Sequence[int]], limit: int = 2,
                    max_nodes: Optional[int] = None) -> int:
    """Número de soluções, truncado em ``limit`` (use limit=2 para testar unicidade)."""
    return len(_search(board, limit, max_nodes)[0])


def is_satisfiable(board: Sequence[Sequence[int]], max_nodes: Optional[int] = None) -> bool:
    return count_solutions(board, 1, max_nodes) >= 1


def _without(board: Sequence[Sequence[int]], drop) -> List[List[int]]:
    b = [list(r) for r in board]
    for r, c in drop:
        b[r][c] = 0
    return b


def _direct_conflict(board):
    """Primeiro par de pistas iguais na mesma linha, coluna ou bloco (ou None)."""
    for unit in (lambda i: [(i, c) for c in range(9)], lambda i: [(r, i) for r in range(9)],
                 lambda i: [(3 * (i // 3) + a, 3 * (i % 3) + b) for a in range(3) for b in range(3)]):
        for i in range(9):
            seen = {}
            for r, c in unit(i):
                v = board[r][c]
                if v:
                    if v in seen:
                        return [seen[v], (r, c)]
                    seen[v] = (r, c)
    return None


def minimal_conflict_core(board: Sequence[Sequence[int]],
                          max_nodes: Optional[int] = None) -> List[Tuple[int, int, int]]:
    """Subconjunto minimal de pistas insatisfatível com R1–R4 (por eliminação sucessiva:
    cada pista é removida se o restante continua insatisfatível). Exige que ``board`` seja
    insatisfatível; levanta ValueError caso contrário e BudgetExceeded se o limite de nós
    de uma chamada for atingido."""
    if is_satisfiable(board, max_nodes):
        raise ValueError("o tabuleiro é satisfatível: não há núcleo de conflito")
    # Atalho sólido: duas pistas com o mesmo valor na mesma unidade já formam um núcleo
    # minimal de tamanho 2 (cada uma, sozinha, é satisfatível).
    pair = _direct_conflict(board)
    if pair is not None:
        return [(r, c, board[r][c]) for r, c in pair]
    core = [(r, c) for r in range(9) for c in range(9) if board[r][c]]
    for cell in list(core):
        trial = [x for x in core if x != cell]
        keep = set(trial)
        b = [[board[r][c] if (r, c) in keep else 0 for c in range(9)] for r in range(9)]
        if not is_satisfiable(b, max_nodes):
            core = trial
    return [(r, c, board[r][c]) for r, c in core]


def diagnose(board: Sequence[Sequence[int]], max_nodes: Optional[int] = None) -> Dict:
    """Diagnóstico das PISTAS, independente de qualquer solver heurístico."""
    try:
        if is_satisfiable(board, max_nodes):
            return {"consistent": True, "core": []}
        return {"consistent": False, "core": minimal_conflict_core(board, max_nodes)}
    except BudgetExceeded:
        return {"consistent": None, "core": []}
