"""Verificação INDEPENDENTE de tabuleiros 9×9 (não importa ``sudoku_9x9.kb``).

Usada para decidir sucesso: um solver nunca é aceito pelo que declara, e sim por esta
checagem direta das regras de Sudoku.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

DIGITS = range(1, 10)


def _units() -> Dict[str, List[List[Tuple[int, int]]]]:
    rows = [[(r, c) for c in range(9)] for r in range(9)]
    cols = [[(r, c) for r in range(9)] for c in range(9)]
    blocks = [[(3 * br + i, 3 * bc + j) for i in range(3) for j in range(3)]
              for br in range(3) for bc in range(3)]
    return {"R2": rows, "R3": cols, "R4": blocks}


def rule_violations(board: Sequence[Sequence[int]]) -> Dict[str, int]:
    """Violações por regra num tabuleiro, contadas como nº de pares (unidade, valor) com
    contagem ≠ 1. R1 conta células sem valor ou fora de 1..9. R5 não se aplica (ver
    :func:`clue_violations`)."""
    out = {"R1": sum(1 for row in board for v in row if v not in DIGITS)}
    for name, units in _units().items():
        n = 0
        for u in units:
            vals = [board[r][c] for r, c in u]
            n += sum(1 for k in DIGITS if vals.count(k) != 1)
        out[name] = n
    return out


def clue_violations(board: Sequence[Sequence[int]], puzzle: Sequence[Sequence[int]]) -> int:
    """Pistas de ``puzzle`` (valores ≠ 0) que ``board`` contradiz."""
    return sum(1 for r in range(9) for c in range(9) if puzzle[r][c] and board[r][c] != puzzle[r][c])


def is_valid_grid(board: Sequence[Sequence[int]]) -> bool:
    return (len(board) == 9 and all(len(r) == 9 for r in board)
            and sum(rule_violations(board).values()) == 0)


def is_valid_solution(board: Sequence[Sequence[int]], puzzle: Sequence[Sequence[int]]) -> bool:
    """Grade completa válida que respeita todas as pistas de ``puzzle``."""
    return is_valid_grid(board) and clue_violations(board, puzzle) == 0


def clue_conflicts(puzzle: Sequence[Sequence[int]]) -> List[Tuple[Tuple[int, int], Tuple[int, int], int]]:
    """Pares de pistas com o mesmo valor na mesma linha, coluna ou bloco."""
    out = []
    for units in _units().values():
        for u in units:
            seen: Dict[int, Tuple[int, int]] = {}
            for r, c in u:
                v = puzzle[r][c]
                if not v:
                    continue
                if v in seen:
                    out.append((seen[v], (r, c), v))
                else:
                    seen[v] = (r, c)
    # remove duplicatas (o mesmo par pode aparecer em duas unidades: ex. linha e bloco)
    uniq = {(min(a, b), max(a, b), v) for a, b, v in out}
    return sorted(uniq)
