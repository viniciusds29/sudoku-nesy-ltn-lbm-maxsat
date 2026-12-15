"""Evidência lógica de (in)consistência das pistas — independente do solver.

Por que existe: a falha de um solver (LTN/LBM) em achar solução
NÃO é evidência de que as pistas sejam conflitantes. O reparo só pode relaxar
uma pista quando há JUSTIFICATIVA verificável: um subconjunto de pistas que,
junto com as cláusulas hard R1–R4, é insatisfatível.

Este módulo é só DIAGNÓSTICO. Ele devolve um veredito (consistente /
inconsistente) e, no segundo caso, um núcleo minimal de pistas conflitantes
(MUS: nenhuma pista do núcleo pode ser retirada sem que o conflito suma). Ele
nunca devolve nem usa uma solução do Sudoku: quem resolve continua sendo o
LTN ou o LBM.

Método: DPLL minúsculo (propagação unitária + ramificação) sobre R1–R4 + as
unitárias R5 das pistas do conjunto testado; o núcleo é minimizado por
eliminação (deletion-based). A propagação unitária sozinha já refuta o caso
típico (duas pistas iguais na mesma linha); quando só a busca refuta, o
método é registrado como ``"search"``.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from .kb import N, N_VARS, base_kb, validate_board, var_index

Cell = Tuple[int, int]
Clue = Tuple[int, int, int]                     # (r, c, valor), 1-indexado

METHOD_UP = "unit_propagation"
METHOD_SEARCH = "search"


def _dimacs(clauses) -> List[List[int]]:
    return [[(var_index(r, c, k) if s > 0 else -var_index(r, c, k))
             for r, c, k, s in cl] for cl in clauses]


_BASE: Optional[List[List[int]]] = None


def _base() -> List[List[int]]:
    global _BASE
    if _BASE is None:
        _BASE = _dimacs(base_kb())
    return _BASE


def _unit_propagate(clauses, assign: Dict[int, bool]) -> bool:
    """Propaga unitárias em ``assign`` (in-place). False se houver conflito."""
    changed = True
    while changed:
        changed = False
        for cl in clauses:
            unassigned, sat = None, False
            n_un = 0
            for lit in cl:
                v = assign.get(abs(lit))
                if v is None:
                    n_un += 1
                    unassigned = lit
                elif v == (lit > 0):
                    sat = True
                    break
            if sat:
                continue
            if n_un == 0:
                return False
            if n_un == 1:
                assign[abs(unassigned)] = unassigned > 0
                changed = True
    return True


def _dpll(clauses, assign: Dict[int, bool], allow_search: bool) -> Optional[bool]:
    """True = satisfatível, False = insatisfatível, None = só UP, indeciso."""
    if not _unit_propagate(clauses, assign):
        return False
    free = next((v for v in range(1, N_VARS + 1) if v not in assign), None)
    if free is None:
        return True
    if not allow_search:
        return None
    for value in (True, False):
        trial = dict(assign)
        trial[free] = value
        res = _dpll(clauses, trial, True)
        if res:
            return True
    return False


def _clue_units(clues: Sequence[Clue]) -> List[List[int]]:
    return [[var_index(r, c, v)] for r, c, v in clues]


def clues_of(board) -> List[Clue]:
    validate_board(board)
    return [(r + 1, c + 1, int(board[r][c])) for r in range(N) for c in range(N)
            if board[r][c]]


def is_satisfiable(clues: Sequence[Clue]) -> bool:
    """R1–R4 + estas pistas têm modelo? (decisão completa)."""
    return bool(_dpll(_base() + _clue_units(clues), {}, True))


def refuted_by_unit_propagation(clues: Sequence[Clue]) -> bool:
    """Só a propagação unitária já deriva a cláusula vazia?"""
    return _dpll(_base() + _clue_units(clues), {}, False) is False


def minimal_conflict_core(clues: Sequence[Clue]) -> List[Clue]:
    """MUS de pistas por eliminação. Exige ``clues`` insatisfatível.

    Determinístico (ordem de leitura). Todo núcleo devolvido é verificável:
    insatisfatível, e satisfatível ao retirar qualquer uma de suas pistas.
    """
    core = list(clues)
    if is_satisfiable(core):
        raise ValueError("as pistas são consistentes: não há núcleo de conflito")
    for clue in list(core):
        rest = [c for c in core if c != clue]
        if not is_satisfiable(rest):
            core = rest
    return core


def diagnose(board) -> Dict:
    """Diagnóstico de consistência do conjunto de pistas de ``board``.

    Retorna::

        {"consistent": bool, "n_clues": int,
         "core": [(r, c, v), ...]   # [] se consistente
         "core_minimal": bool,
         "method": "unit_propagation" | "search" | None,
         "explanation": str}

    ``consistent=False`` é uma PROVA sobre as pistas (R1–R4 + R5 insatisfatível),
    independente de qualquer solver.
    """
    clues = clues_of(board)
    if is_satisfiable(clues):
        return {"consistent": True, "n_clues": len(clues), "core": [],
                "core_minimal": False, "method": None,
                "explanation": "R1–R4 + pistas é satisfatível: não há conflito "
                               "entre as pistas; falha do solver não é inconsistência."}
    core = minimal_conflict_core(clues)
    method = METHOD_UP if refuted_by_unit_propagation(core) else METHOD_SEARCH
    cells = ", ".join(f"({r},{c})={v}" for r, c, v in core)
    return {"consistent": False, "n_clues": len(clues), "core": core,
            "core_minimal": True, "method": method,
            "explanation": f"núcleo minimal de pistas conflitantes {{{cells}}}: "
                           f"R1–R4 + estas pistas é insatisfatível "
                           f"(refutação por {method})."}
