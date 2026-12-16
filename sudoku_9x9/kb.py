"""KB proposicional do Sudoku 9×9 em CNF (extensão bônus).

Convenções: coordenadas 0-indexadas (r, c ∈ 0..8) e valores k ∈ 1..9.
A variável ``x[r,c,k]`` ("a célula (r,c) contém k") é codificada pelo
inteiro DIMACS ``var_index(r, c, k)`` em 1..729; uma cláusula é uma lista
de literais DIMACS (positivo = x, negativo = ¬x).

R1 (célula), R2 (linha), R3 (coluna) e R4 (bloco 3×3) são restrições de
"exatamente um": cada uma tem 81 grupos com 1 cláusula "pelo menos um"
(9 literais) + C(9,2) = 36 cláusulas binárias "no máximo um", totalizando
81 · 37 = 2997 cláusulas por regra e **11 988** na base. R5 acrescenta uma
cláusula unitária por pista. Pistas contraditórias não são rejeitadas: a
KB resultante é apenas insatisfatível (o reparo raciocina sobre isso).
"""
from __future__ import annotations

from itertools import combinations
from numbers import Integral
from typing import List, Sequence, Tuple

N = 9
BLOCK = 3
N_VARS = N * N * N                    # 729 variáveis proposicionais
N_CLAUSES_PER_RULE = 81 * 37          # 2997
N_BASE_CLAUSES = 4 * N_CLAUSES_PER_RULE   # 11 988

Clause = List[int]
Board = List[List[int]]


def var_index(r: int, c: int, k: int) -> int:
    """(r, c, k) com r, c ∈ 0..8 e k ∈ 1..9 -> inteiro DIMACS em 1..729."""
    for name, v, lo, hi in (("r", r, 0, 8), ("c", c, 0, 8), ("k", k, 1, 9)):
        if isinstance(v, bool) or not isinstance(v, Integral) or not lo <= v <= hi:
            raise ValueError(f"{name} deve ser inteiro em {lo}..{hi}, recebido {v!r}")
    return r * (N * N) + c * N + k


def decode(idx: int) -> Tuple[int, int, int]:
    """Inversa de ``var_index``: inteiro em 1..729 -> (r, c, k)."""
    if isinstance(idx, bool) or not isinstance(idx, Integral) or not 1 <= idx <= N_VARS:
        raise ValueError(f"índice deve estar em 1..{N_VARS}, recebido {idx!r}")
    i = idx - 1
    return i // (N * N), (i // N) % N, i % N + 1


def _exactly_one(variables: Sequence[int]) -> List[Clause]:
    """1 cláusula "pelo menos um" + cláusulas binárias "no máximo um"."""
    return [list(variables)] + [[-a, -b] for a, b in combinations(variables, 2)]


def rule_R1() -> List[Clause]:
    """Cada célula contém exatamente um valor."""
    return [cl for r in range(N) for c in range(N)
            for cl in _exactly_one([var_index(r, c, k) for k in range(1, 10)])]


def rule_R2() -> List[Clause]:
    """Cada valor aparece exatamente uma vez em cada linha."""
    return [cl for r in range(N) for k in range(1, 10)
            for cl in _exactly_one([var_index(r, c, k) for c in range(N)])]


def rule_R3() -> List[Clause]:
    """Cada valor aparece exatamente uma vez em cada coluna."""
    return [cl for c in range(N) for k in range(1, 10)
            for cl in _exactly_one([var_index(r, c, k) for r in range(N)])]


def rule_R4() -> List[Clause]:
    """Cada valor aparece exatamente uma vez em cada bloco 3×3."""
    out: List[Clause] = []
    for br in range(BLOCK):
        for bc in range(BLOCK):
            cells = [(BLOCK * br + dr, BLOCK * bc + dc)
                     for dr in range(BLOCK) for dc in range(BLOCK)]
            for k in range(1, 10):
                out += _exactly_one([var_index(r, c, k) for r, c in cells])
    return out


def base_kb() -> List[Clause]:
    """R1 ∪ R2 ∪ R3 ∪ R4 (independente do tabuleiro): 11 988 cláusulas."""
    kb = rule_R1() + rule_R2() + rule_R3() + rule_R4()
    assert len(kb) == N_BASE_CLAUSES
    return kb


def clues_of(board: Sequence[Sequence[int]]) -> List[Tuple[int, int, int]]:
    """Pistas do tabuleiro como lista de (r, c, k), em ordem de leitura."""
    validate_board(board)
    return [(r, c, int(board[r][c])) for r in range(N) for c in range(N) if board[r][c]]


def build_kb(board: Sequence[Sequence[int]]) -> List[Clause]:
    """KB = base (R1–R4) + R5, uma unitária por pista: 11 988 + nº de pistas."""
    return base_kb() + [[var_index(r, c, k)] for r, c, k in clues_of(board)]


# ---------------------------------------------------------------------------
# Tabuleiros: validação, leitura e escrita
# ---------------------------------------------------------------------------
def validate_board(board) -> None:
    """Exige tabuleiro 9×9 de inteiros em {0..9}; caso contrário, ValueError."""
    if isinstance(board, (str, bytes)):
        raise ValueError("tabuleiro deve ser uma sequência 9×9 de inteiros")
    try:
        rows = [list(row) for row in board]
    except TypeError as exc:
        raise ValueError("tabuleiro deve ser uma sequência 9×9 de inteiros") from exc
    if len(rows) != N or any(len(row) != N for row in rows):
        raise ValueError(f"tabuleiro deve ter {N} linhas de {N} colunas")
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            if isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v <= N:
                raise ValueError(f"valor inválido {v!r} em ({r},{c}); esperado inteiro em 0..{N}")


def board_from_string(s: str) -> Board:
    """81 caracteres ('0' ou '.' = vazio, '1'..'9' = pista) -> tabuleiro 9×9."""
    if not isinstance(s, str):
        raise ValueError("tabuleiro em texto deve ser uma string de 81 caracteres")
    txt = "".join(s.split())
    if len(txt) != N * N or any(ch not in "0123456789." for ch in txt):
        raise ValueError("esperados 81 caracteres em '0'..'9' ou '.'")
    vals = [0 if ch in "0." else int(ch) for ch in txt]
    return [vals[r * N:(r + 1) * N] for r in range(N)]


def board_to_string(board: Sequence[Sequence[int]]) -> str:
    """Tabuleiro 9×9 -> 81 caracteres ('0' = vazio)."""
    validate_board(board)
    return "".join(str(int(board[r][c])) for r in range(N) for c in range(N))


# ---------------------------------------------------------------------------
# Avaliação de atribuições e DIMACS
# ---------------------------------------------------------------------------
def board_to_assignment(board: Sequence[Sequence[int]]) -> List[bool]:
    """Atribuição booleana das 729 variáveis a partir de um tabuleiro.

    ``assignment[var_index(r,c,k) - 1]`` é True sse ``board[r][c] == k``
    (célula vazia deixa os 9 literais da célula falsos).
    """
    validate_board(board)
    assignment = [False] * N_VARS
    for r in range(N):
        for c in range(N):
            if board[r][c]:
                assignment[var_index(r, c, int(board[r][c])) - 1] = True
    return assignment


def violated_clauses(clauses: Sequence[Clause], assignment) -> int:
    """Nº de cláusulas violadas pela atribuição (lista de bool ou conjunto
    de variáveis verdadeiras, em numeração DIMACS)."""
    if isinstance(assignment, (set, frozenset)):
        true_vars = assignment
        def lit_true(lit: int) -> bool:
            return (abs(lit) in true_vars) == (lit > 0)
    else:
        def lit_true(lit: int) -> bool:
            return bool(assignment[abs(lit) - 1]) == (lit > 0)
    return sum(1 for cl in clauses if not any(lit_true(lit) for lit in cl))


def to_dimacs(clauses: Sequence[Clause]) -> str:
    """KB em formato DIMACS CNF (cabeçalho ``p cnf 729 <nº de cláusulas>``)."""
    lines = [f"p cnf {N_VARS} {len(clauses)}"]
    lines += [" ".join(map(str, cl)) + " 0" for cl in clauses]
    return "\n".join(lines) + "\n"


def write_cnf(clauses: Sequence[Clause], path: str) -> None:
    """Grava a KB em DIMACS no caminho dado (conferível com um solver SAT)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_dimacs(clauses))
