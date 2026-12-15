"""Geração programática da KB do Sudoku 4x4.

Convenções (válidas em todo o pacote):

* Coordenadas da KB são **1-indexadas**: r, c, k, b ∈ {1, 2, 3, 4}.
  (O tabuleiro Python ``board[r-1][c-1]`` e o tensor do LTN são 0-indexados.)
* Um literal é a tupla ``(r, c, k, sign)``, com ``sign = +1`` para x_{r,c,k}
  e ``sign = -1`` para ¬x_{r,c,k}.
* Uma cláusula é uma disjunção de literais (``List[Literal]``); a KB é a
  conjunção das cláusulas (CNF).
* Blocos 2x2 numerados em ordem de leitura (row-major):

      b=1 | b=2
      ----+----
      b=3 | b=4

Contagem: R1..R4 têm, cada uma, 16 cláusulas "pelo menos um" (tamanho 4)
+ 16·C(4,2) = 96 cláusulas "no máximo um" (tamanho 2) = 112 cláusulas.
Total-base = 4 · 112 = 448; R5 acrescenta uma unitária por pista.
"""
from __future__ import annotations

from itertools import combinations
from numbers import Integral
from typing import List, Sequence, Tuple

N = 4
BLOCK = 2
N_BLOCKS = 4
N_VARS = N * N * N           # 64 variáveis proposicionais
N_BASE_CLAUSES = 448          # |R1| + |R2| + |R3| + |R4|

Literal = Tuple[int, int, int, int]
Clause = List[Literal]

_RANGE = range(1, N + 1)


def block_cells(b: int) -> List[Tuple[int, int]]:
    """Retorna as 4 células (r, c), 1-indexadas, do bloco b (1..4)."""
    _check_index(b, "b")
    r0 = ((b - 1) // BLOCK) * BLOCK
    c0 = ((b - 1) % BLOCK) * BLOCK
    return [(r0 + dr, c0 + dc) for dr in range(1, BLOCK + 1)
                                 for dc in range(1, BLOCK + 1)]


def block_of(r: int, c: int) -> int:
    """Bloco b (1..4) que contém a célula (r, c)."""
    _check_index(r, "r")
    _check_index(c, "c")
    return ((r - 1) // BLOCK) * BLOCK + ((c - 1) // BLOCK) + 1


# ---------------------------------------------------------------------------
# Padrão "exatamente um" (usado por R1..R4)
# ---------------------------------------------------------------------------
def _at_least_one(lits: Sequence[Tuple[int, int, int]]) -> Clause:
    """OR_i x_i  — uma cláusula positiva."""
    return [(r, c, k, +1) for (r, c, k) in lits]


def _at_most_one(lits: Sequence[Tuple[int, int, int]]) -> List[Clause]:
    """AND_{i<j} ¬(x_i ∧ x_j) ≡ AND_{i<j} (¬x_i ∨ ¬x_j)  — codificação pareada."""
    return [[(*a, -1), (*b, -1)] for a, b in combinations(lits, 2)]


# R1 — cada célula tem exatamente um número
def clause_cell_has_value(r: int, c: int) -> Clause:
    """R1a: x_{r,c,1} OR x_{r,c,2} OR x_{r,c,3} OR x_{r,c,4}."""
    return _at_least_one([(r, c, k) for k in _RANGE])


def clause_cell_unique(r: int, c: int) -> List[Clause]:
    """R1b: C(4,2) = 6 cláusulas binárias NOT(x_{r,c,k1} AND x_{r,c,k2})."""
    return _at_most_one([(r, c, k) for k in _RANGE])


# R2 — cada número exatamente uma vez por linha
def clause_row_has_value(r: int, k: int) -> Clause:
    """R2a: x_{r,1,k} OR x_{r,2,k} OR x_{r,3,k} OR x_{r,4,k}."""
    return _at_least_one([(r, c, k) for c in _RANGE])


def clause_row_unique(r: int, k: int) -> List[Clause]:
    """R2b: 6 cláusulas binárias sobre pares de colunas."""
    return _at_most_one([(r, c, k) for c in _RANGE])


# R3 — cada número exatamente uma vez por coluna
def clause_col_has_value(c: int, k: int) -> Clause:
    """R3a: x_{1,c,k} OR x_{2,c,k} OR x_{3,c,k} OR x_{4,c,k}."""
    return _at_least_one([(r, c, k) for r in _RANGE])


def clause_col_unique(c: int, k: int) -> List[Clause]:
    """R3b: 6 cláusulas binárias sobre pares de linhas."""
    return _at_most_one([(r, c, k) for r in _RANGE])


# R4 — cada número exatamente uma vez por bloco 2x2
def clause_block_has_value(b: int, k: int) -> Clause:
    """R4a: OR_{(r,c) em block(b)} x_{r,c,k}."""
    return _at_least_one([(r, c, k) for (r, c) in block_cells(b)])


def clause_block_unique(b: int, k: int) -> List[Clause]:
    """R4b: 6 cláusulas binárias para pares distintos do bloco."""
    return _at_most_one([(r, c, k) for (r, c) in block_cells(b)])


# R5 — pistas
def clause_prefilled(board: List[List[int]]) -> List[Clause]:
    """R5: para cada (r,c) com board[r-1][c-1] = k != 0, emite [(r,c,k,+1)]."""
    validate_board(board)
    return [[(r, c, int(board[r - 1][c - 1]), +1)]
            for r in _RANGE for c in _RANGE if board[r - 1][c - 1] != 0]


# ---------------------------------------------------------------------------
# Regras agrupadas
# ---------------------------------------------------------------------------
def rule_R1() -> List[Clause]:
    return [cl for r in _RANGE for c in _RANGE
            for cl in [clause_cell_has_value(r, c)] + clause_cell_unique(r, c)]


def rule_R2() -> List[Clause]:
    return [cl for r in _RANGE for k in _RANGE
            for cl in [clause_row_has_value(r, k)] + clause_row_unique(r, k)]


def rule_R3() -> List[Clause]:
    return [cl for c in _RANGE for k in _RANGE
            for cl in [clause_col_has_value(c, k)] + clause_col_unique(c, k)]


def rule_R4() -> List[Clause]:
    return [cl for b in _RANGE for k in _RANGE
            for cl in [clause_block_has_value(b, k)] + clause_block_unique(b, k)]


def base_kb() -> List[Clause]:
    """R1 ∪ R2 ∪ R3 ∪ R4 (independente do tabuleiro): 448 cláusulas."""
    kb = rule_R1() + rule_R2() + rule_R3() + rule_R4()
    assert len(kb) == N_BASE_CLAUSES
    return kb


def build_kb(board: List[List[int]]) -> List[Clause]:
    """KB = R1 U R2 U R3 U R4 U R5. Contagem: 448 + p (p = nº de pistas).

    A ordem é estável: primeiro as 448 cláusulas-base (R1, R2, R3, R4, nessa
    ordem), depois as unitárias R5 em ordem de leitura do tabuleiro.

    Pistas contraditórias (ex.: dois "1" na mesma linha) NÃO são rejeitadas:
    a KB resultante é apenas insatisfatível. Isso é intencional — o laço
    MaxSAT das próximas etapas precisa raciocinar sobre esses tabuleiros.
    """
    validate_board(board)
    return base_kb() + clause_prefilled(board)


# ---------------------------------------------------------------------------
# Validação de entrada
# ---------------------------------------------------------------------------
def _check_index(v, name: str) -> None:
    if isinstance(v, bool) or not isinstance(v, Integral) or not 1 <= v <= N:
        raise ValueError(f"{name} deve ser inteiro em 1..{N}, recebido {v!r}")


def validate_board(board) -> None:
    """Exige tabuleiro 4x4 de inteiros em {0,1,2,3,4}; caso contrário, ValueError."""
    if isinstance(board, (str, bytes)):
        raise ValueError("tabuleiro deve ser uma sequência 4x4 de inteiros")
    try:
        rows = list(board)
    except TypeError as exc:
        raise ValueError("tabuleiro deve ser uma sequência 4x4 de inteiros") from exc
    if len(rows) != N:
        raise ValueError(f"tabuleiro deve ter {N} linhas, tem {len(rows)}")
    for i, row in enumerate(rows):
        if isinstance(row, (str, bytes)):
            raise ValueError(f"linha {i} não é uma sequência de inteiros")
        try:
            row = list(row)
        except TypeError as exc:
            raise ValueError(f"linha {i} não é uma sequência de inteiros") from exc
        if len(row) != N:
            raise ValueError(f"linha {i} deve ter {N} colunas, tem {len(row)}")
        for j, v in enumerate(row):
            if isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v <= N:
                raise ValueError(
                    f"valor inválido {v!r} em ({i},{j}); esperado inteiro em 0..{N}")


def validate_literal(lit) -> None:
    """Valida um literal (r, c, k, sign)."""
    if not isinstance(lit, tuple) or len(lit) != 4:
        raise ValueError(f"literal deve ser tupla (r,c,k,sign), recebido {lit!r}")
    r, c, k, sign = lit
    _check_index(r, "r")
    _check_index(c, "c")
    _check_index(k, "k")
    if sign not in (+1, -1) or isinstance(sign, bool):
        raise ValueError(f"sign deve ser +1 ou -1, recebido {sign!r}")


# ---------------------------------------------------------------------------
# DIMACS
# ---------------------------------------------------------------------------
def var_index(r: int, c: int, k: int) -> int:
    """(r,c,k) 1-indexado -> inteiro 1..64 para DIMACS."""
    return (r - 1) * (N * N) + (c - 1) * N + k


def index_to_var(idx: int) -> Tuple[int, int, int]:
    """Inversa de var_index: 1..64 -> (r, c, k) 1-indexado."""
    if isinstance(idx, bool) or not isinstance(idx, Integral) or not 1 <= idx <= N_VARS:
        raise ValueError(f"índice DIMACS deve estar em 1..{N_VARS}, recebido {idx!r}")
    i = idx - 1
    return i // (N * N) + 1, (i // N) % N + 1, i % N + 1


def literal_to_dimacs(lit: Literal) -> int:
    validate_literal(lit)
    r, c, k, sign = lit
    return sign * var_index(r, c, k)


def to_dimacs_clauses(clauses: List[Clause]) -> List[List[int]]:
    """Converte a KB para listas de inteiros DIMACS (formato aceito pelo PySAT)."""
    return [[literal_to_dimacs(lit) for lit in cl] for cl in clauses]


def write_cnf(clauses: List[Clause], path: str) -> None:
    """Exporta a KB para o formato DIMACS CNF.

    Formato de cada linha do arquivo:
        <lit1> <lit2> ... <litn> 0
    onde lit > 0 codifica x_{r,c,k} e lit < 0 codifica NOT x_{r,c,k}.

    Uso típico (validação cruzada com SAT solver externo):
        from sudoku.kb import build_kb, write_cnf
        kb = build_kb(board)
        write_cnf(kb, "sudoku.cnf")
        # depois: minisat sudoku.cnf resultado.txt

    Compatível com Minisat, Glucose, CryptoMiniSat e pySAT.
    Literais malformados (ex.: sign = 0) geram ValueError em vez de serem
    exportados silenciosamente como negativos.
    """
    dimacs = to_dimacs_clauses(clauses)
    with open(path, "w") as f:
        f.write(f"p cnf {N_VARS} {len(dimacs)}\n")
        for lits in dimacs:
            f.write(" ".join(map(str, lits)) + " 0\n")


if __name__ == "__main__":
    demo = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
    kb = build_kb(demo)
    for name, rule in [("R1", rule_R1), ("R2", rule_R2), ("R3", rule_R3), ("R4", rule_R4)]:
        print(f"{name}: {len(rule())} cláusulas")
    print(f"R5: {len(clause_prefilled(demo))} cláusulas")
    print(f"Total: {len(kb)} cláusulas")
