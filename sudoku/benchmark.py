"""Benchmark do Trabalho 3: geração, carga e validação.

Dois conjuntos, SEMPRE separados:

* ``data/benchmark_main.csv``  — 30 instâncias (10 fácil, 10 média, 10 difícil),
  todas com pistas CONSISTENTES e solução ÚNICA. É o benchmark de resolução.
* ``data/benchmark_unsat.csv`` — tabuleiros com pistas provadamente
  INCONSISTENTES. Existem só para exercitar o relaxamento de pistas do MaxSAT
  Repair (nos 30 casos principais o reparo nunca relaxa nada: ver
  docs/MAXSAT.md). Nunca entram nas taxas do benchmark principal.

Este módulo usa só a biblioteca padrão (nem numpy/torch), para o benchmark
poder ser gerado e validado em qualquer ambiente.

Classificação de dificuldade (lógica, não só nº de pistas)
----------------------------------------------------------
Em Sudoku 4×4 com solução única, a propagação de "naked singles" sempre
completa o tabuleiro (verificado empiricamente em ~20 mil tabuleiros). O que
varia é a PROFUNDIDADE: quantas rodadas simultâneas de propagação são
necessárias (``depth``). Cada rodada preenche, de uma vez, todas as células que
têm um único candidato dado o estado da rodada anterior.

    fácil    depth <= 2
    média    depth == 3
    difícil  depth >= 4

A quantidade de pistas varia DENTRO de cada nível (alvos em ``TARGET_CLUES``),
e a distribuição é registrada por ``empty_units`` (nº de linhas/colunas/blocos
sem nenhuma pista) e ``clue_rows`` (pistas por linha). O nível é, portanto,
uma propriedade da instância (profundidade de dedução), não do solver.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

N = 4
DIFFICULTIES = ("easy", "medium", "hard")
BENCH_SEED = 20260412           # semente de geração do benchmark principal
UNSAT_SEED = 20260413           # semente de geração do conjunto insatisfatível
PER_LEVEL = 10

# nº de pistas alvo por instância dentro de cada nível (ordem = ordem dos ids)
TARGET_CLUES = {
    "easy":   [5, 6, 6, 7, 7, 7, 8, 8, 9, 9],
    "medium": [4, 5, 5, 5, 6, 6, 6, 7, 7, 8],
    "hard":   [4, 4, 4, 4, 5, 5, 5, 5, 6, 7],
}

Board = List[List[int]]


# ---------------------------------------------------------------------------
# Representação
# ---------------------------------------------------------------------------
def board_to_str(board: Sequence[Sequence[int]]) -> str:
    """16 dígitos em ordem de leitura ('0' = vazio)."""
    return "".join(str(int(v)) for row in board for v in row)


def str_to_board(s: str) -> Board:
    s = s.strip()
    if len(s) != 16 or any(ch not in "01234" for ch in s):
        raise ValueError(f"string de tabuleiro inválida: {s!r}")
    return [[int(s[4 * r + c]) for c in range(N)] for r in range(N)]


# ---------------------------------------------------------------------------
# Regras e contagem de soluções (backtracking independente do SAT/DPLL)
# ---------------------------------------------------------------------------
def _can_place(b, r, c, v) -> bool:
    for i in range(N):
        if b[r][i] == v or b[i][c] == v:
            return False
    r0, c0 = r // 2 * 2, c // 2 * 2
    return all(b[r0 + i][c0 + j] != v for i in range(2) for j in range(2))


def clues_conflict(board) -> bool:
    """Há duas pistas iguais na mesma linha/coluna/bloco?"""
    for r in range(N):
        for c in range(N):
            v = board[r][c]
            if v:
                board[r][c] = 0
                bad = not _can_place(board, r, c, v)
                board[r][c] = v
                if bad:
                    return True
    return False


def count_solutions(board, limit: int = 3) -> int:
    """Nº de soluções (truncado em ``limit``) por backtracking."""
    b = [list(row) for row in board]
    if clues_conflict(b):
        return 0
    n = 0

    def rec(pos):
        nonlocal n
        if n >= limit:
            return
        if pos == N * N:
            n += 1
            return
        r, c = divmod(pos, N)
        if b[r][c]:
            rec(pos + 1)
            return
        for v in range(1, N + 1):
            if _can_place(b, r, c, v):
                b[r][c] = v
                rec(pos + 1)
                b[r][c] = 0

    rec(0)
    return n


def find_solution(board) -> Optional[Board]:
    """Uma solução (só para a coluna ``reference_solution`` e a validação)."""
    b = [list(row) for row in board]
    if clues_conflict(b):
        return None

    def rec(pos):
        if pos == N * N:
            return True
        r, c = divmod(pos, N)
        if b[r][c]:
            return rec(pos + 1)
        for v in range(1, N + 1):
            if _can_place(b, r, c, v):
                b[r][c] = v
                if rec(pos + 1):
                    return True
                b[r][c] = 0
        return False

    return b if rec(0) else None


def random_solution(rng: random.Random) -> Board:
    b = [[0] * N for _ in range(N)]

    def rec(pos):
        if pos == N * N:
            return True
        r, c = divmod(pos, N)
        vs = list(range(1, N + 1))
        rng.shuffle(vs)
        for v in vs:
            if _can_place(b, r, c, v):
                b[r][c] = v
                if rec(pos + 1):
                    return True
                b[r][c] = 0
        return False

    rec(0)
    return b


def is_complete_valid(board) -> bool:
    """Tabuleiro completo que satisfaz linhas, colunas e blocos (checagem direta)."""
    if any(not (1 <= board[r][c] <= N) for r in range(N) for c in range(N)):
        return False
    full = set(range(1, N + 1))
    rows = all(set(board[r]) == full for r in range(N))
    cols = all({board[r][c] for r in range(N)} == full for c in range(N))
    blks = all({board[r0 + i][c0 + j] for i in range(2) for j in range(2)} == full
               for r0 in (0, 2) for c0 in (0, 2))
    return rows and cols and blks


# ---------------------------------------------------------------------------
# Características lógicas
# ---------------------------------------------------------------------------
def _units():
    u = [[(r, c) for c in range(N)] for r in range(N)]
    u += [[(r, c) for r in range(N)] for c in range(N)]
    u += [[(r0 + i, c0 + j) for i in range(2) for j in range(2)]
          for r0 in (0, 2) for c0 in (0, 2)]
    return u


_UNITS = _units()


def propagation_depth(board) -> Optional[int]:
    """Rodadas de naked singles (simultâneas) até completar; None se travar."""
    b = [list(row) for row in board]
    rounds = 0
    while any(0 in row for row in b):
        new = {}
        for r in range(N):
            for c in range(N):
                if b[r][c] == 0:
                    cand = [v for v in range(1, N + 1) if _can_place(b, r, c, v)]
                    if not cand:
                        return None
                    if len(cand) == 1:
                        new[(r, c)] = cand[0]
        if not new:
            return None
        for (r, c), v in new.items():
            b[r][c] = v
        rounds += 1
    return rounds


def empty_units(board) -> int:
    """Linhas, colunas e blocos sem nenhuma pista (0..12)."""
    return sum(1 for u in _UNITS if all(board[r][c] == 0 for r, c in u))


def n_clues(board) -> int:
    return sum(1 for row in board for v in row if v)


def difficulty_of(depth: Optional[int]) -> Optional[str]:
    if depth is None:
        return None
    return "easy" if depth <= 2 else "medium" if depth == 3 else "hard"


def features(board) -> Dict:
    depth = propagation_depth(board)
    return {"n_clues": n_clues(board), "depth": depth,
            "empty_units": empty_units(board),
            "clue_rows": "".join(str(sum(1 for v in row if v)) for row in board),
            "n_solutions": count_solutions(board)}


# ---------------------------------------------------------------------------
# Geração do benchmark principal (determinística)
# ---------------------------------------------------------------------------
def _mask(sol: Board, cells: Sequence[int]) -> Board:
    b = [[0] * N for _ in range(N)]
    for p in cells:
        b[p // N][p % N] = sol[p // N][p % N]
    return b


def generate_main(seed: int = BENCH_SEED) -> List[Dict]:
    """30 instâncias (10 por nível) com solução única e a profundidade-alvo."""
    rng = random.Random(seed)
    used_boards, used_solutions = set(), Counter()
    rows: List[Dict] = []
    for level in DIFFICULTIES:
        for i, target in enumerate(TARGET_CLUES[level], start=1):
            found = None
            for attempt in range(200_000):
                sol = random_solution(rng)
                cells = list(range(N * N))
                rng.shuffle(cells)
                b = _mask(sol, cells[:target])
                key = board_to_str(b)
                if key in used_boards:
                    continue
                if difficulty_of(propagation_depth(b)) != level:
                    continue
                if count_solutions(b) != 1:
                    continue
                # prefere soluções-gabarito diferentes entre as instâncias
                if used_solutions[board_to_str(sol)] and attempt < 50_000:
                    continue
                found = (b, sol, attempt)
                break
            if found is None:
                raise RuntimeError(f"não gerou {level} #{i} (alvo {target} pistas)")
            b, sol, attempt = found
            used_boards.add(board_to_str(b))
            used_solutions[board_to_str(sol)] += 1
            f = features(b)
            rows.append({
                "instance_id": f"{level[0].upper()}{i:02d}",
                "difficulty": level,
                "board": board_to_str(b),
                "n_clues": f["n_clues"], "depth": f["depth"],
                "empty_units": f["empty_units"], "clue_rows": f["clue_rows"],
                "n_solutions": f["n_solutions"],
                "reference_solution": board_to_str(find_solution(b)),
                "origin": f"generated(seed={seed}, target_clues={target}, attempt={attempt})",
            })
    return rows


# ---------------------------------------------------------------------------
# Conjunto insatisfatível (separado)
# ---------------------------------------------------------------------------
def generate_unsat(seed: int = UNSAT_SEED, n: int = 12) -> List[Dict]:
    """Tabuleiros com pistas inconsistentes, de dois tipos:

    * ``duplicate``: parte de um tabuleiro satisfatível e acrescenta uma pista
      que repete valor na linha/coluna/bloco (núcleo de conflito = 2 pistas);
    * ``indirect``: nenhum par de pistas conflita diretamente, mas o conjunto
      não tem solução (núcleo ≥ 3 pistas; conflito só por dedução).

    ``max_clues_keepable`` é o máximo de pistas que se pode manter com
    solução (força bruta sobre subconjuntos): o ótimo do relaxamento.
    """
    from itertools import combinations
    rng = random.Random(seed)
    rows: List[Dict] = []
    seen = set()
    kinds = ["duplicate"] * (n // 2) + ["indirect"] * (n - n // 2)
    for kind in kinds:
        for _ in range(500_000):
            sol = random_solution(rng)
            cells = list(range(N * N))
            rng.shuffle(cells)
            k = rng.randint(4, 6)
            b = _mask(sol, cells[:k])
            empties = [p for p in range(N * N) if b[p // N][p % N] == 0]
            if kind == "duplicate":
                p = rng.choice(empties)
                r, c = divmod(p, N)
                peers = [(r, j) for j in range(N) if j != c and b[r][j]]
                peers += [(i, c) for i in range(N) if i != r and b[i][c]]
                if not peers:
                    continue
                pr, pc = rng.choice(peers)
                b[r][c] = b[pr][pc]
                if not clues_conflict(b):
                    continue
            else:
                # 2 pistas adicionais com valores aleatórios, sem conflito direto
                for p in rng.sample(empties, 2):
                    b[p // N][p % N] = rng.randint(1, N)
                if clues_conflict(b) or count_solutions(b) != 0:
                    continue
            key = board_to_str(b)
            if key in seen or count_solutions(b) != 0:
                continue
            clues = [(r, c) for r in range(N) for c in range(N) if b[r][c]]
            keep = 0
            for size in range(len(clues) - 1, 0, -1):
                for sub in combinations(clues, size):
                    t = [[0] * N for _ in range(N)]
                    for r, c in sub:
                        t[r][c] = b[r][c]
                    if count_solutions(t, 1) >= 1:
                        keep = size
                        break
                if keep:
                    break
            seen.add(key)
            rows.append({"instance_id": f"U{len(rows) + 1:02d}", "difficulty": "unsat",
                         "board": key, "n_clues": len(clues), "kind": kind,
                         "n_solutions": 0, "max_clues_keepable": keep,
                         "origin": f"generated(seed={seed}, kind={kind})"})
            break
        else:
            raise RuntimeError(f"não gerou tabuleiro insatisfatível do tipo {kind}")
    return rows


# ---------------------------------------------------------------------------
# E/S
# ---------------------------------------------------------------------------
MAIN_FIELDS = ["instance_id", "difficulty", "board", "n_clues", "depth",
               "empty_units", "clue_rows", "n_solutions", "reference_solution", "origin"]
UNSAT_FIELDS = ["instance_id", "difficulty", "board", "n_clues", "kind",
                "n_solutions", "max_clues_keepable", "origin"]


def save_csv(rows: List[Dict], path, fields: Sequence[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_benchmark(path) -> List[Dict]:
    """Lê um CSV de benchmark; cada item ganha a chave ``grid`` (4×4 de ints)."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["grid"] = str_to_board(r["board"])
        r["n_clues"] = int(r["n_clues"])
    return rows


# ---------------------------------------------------------------------------
# Validação independente
# ---------------------------------------------------------------------------
def validate_main(rows: List[Dict]) -> List[str]:
    """Lista de problemas (vazia = benchmark íntegro).

    Cruza três verificações independentes: backtracking (aqui), DPLL
    (``sudoku.consistency``) e avaliação da solução de referência pela KB
    (``sudoku.kb`` + ``maxsat_repair.count_violations``).
    """
    from .consistency import clues_of, is_satisfiable
    from .kb import build_kb
    from .maxsat_repair import count_violations
    errs: List[str] = []
    ids = [r["instance_id"] for r in rows]
    if len(set(ids)) != len(ids):
        errs.append("instance_id duplicado")
    if len({r["board"] for r in rows}) != len(rows):
        errs.append("tabuleiros duplicados")
    for lvl in DIFFICULTIES:
        n = sum(1 for r in rows if r["difficulty"] == lvl)
        if n != PER_LEVEL:
            errs.append(f"{lvl}: {n} instâncias (esperado {PER_LEVEL})")
    if len(rows) < 30:
        errs.append(f"apenas {len(rows)} instâncias (mínimo 30)")
    for r in rows:
        i = r["instance_id"]
        try:
            b = str_to_board(r["board"])
        except ValueError as exc:
            errs.append(f"{i}: {exc}")
            continue
        ref = str_to_board(r["reference_solution"])
        if int(r["n_clues"]) != n_clues(b):
            errs.append(f"{i}: n_clues inconsistente")
        if not is_complete_valid(ref):
            errs.append(f"{i}: solução de referência inválida (checagem direta)")
        if any(b[x][y] and b[x][y] != ref[x][y] for x in range(N) for y in range(N)):
            errs.append(f"{i}: referência não respeita as pistas")
        if count_solutions(b) != 1 or int(r["n_solutions"]) != 1:
            errs.append(f"{i}: não tem solução única")
        if not is_satisfiable(clues_of(b)):
            errs.append(f"{i}: DPLL diz que as pistas são insatisfatíveis")
        if count_violations(ref, build_kb(b)) != 0:
            errs.append(f"{i}: referência viola a KB")
        d = propagation_depth(b)
        if difficulty_of(d) != r["difficulty"] or d != int(r["depth"]):
            errs.append(f"{i}: dificuldade/profundidade inconsistente (depth={d})")
    return errs


def validate_unsat(rows: List[Dict]) -> List[str]:
    from .consistency import clues_of, is_satisfiable
    errs: List[str] = []
    for r in rows:
        i = r["instance_id"]
        b = str_to_board(r["board"])
        if count_solutions(b) != 0 or is_satisfiable(clues_of(b)):
            errs.append(f"{i}: deveria ser insatisfatível")
        if r["difficulty"] != "unsat":
            errs.append(f"{i}: rótulo deve ser 'unsat'")
    return errs


def manifest(main_path, unsat_path) -> Dict:
    return {"main": {"file": "data/" + Path(main_path).name, "sha256": sha256_file(main_path),
                     "seed": BENCH_SEED, "target_clues": TARGET_CLUES},
            "unsat": {"file": "data/" + Path(unsat_path).name, "sha256": sha256_file(unsat_path),
                      "seed": UNSAT_SEED},
            "difficulty_rule": {"easy": "depth<=2", "medium": "depth==3",
                                "hard": "depth>=4"}}
