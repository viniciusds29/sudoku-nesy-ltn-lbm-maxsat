"""LBM 9×9: energia lógica + recozimento simulado com aceitação de Metropolis-Hastings.

Mesma ideia do 4×4: ``E(x) = λ · (nº de cláusulas violadas da KB)`` define
``p(x) ∝ exp(−E(x))`` sobre ``x ∈ {0,1}^729``; a inferência é amostragem por
recozimento (Metropolis-Hastings, **não** Gibbs). Sem unidades ocultas nem pesos
aprendidos (só o termo lógico, como no 4×4).

Diferença deliberada em relação ao 4×4 (ver README do 9×9): a cadeia opera num
SUBESPAÇO de estados em que R1, R2 e R5 valem por construção — cada linha é uma
permutação de 1..9 que contém as pistas fixas, e o movimento troca os valores de duas
células LIVRES da mesma linha. A proposta é simétrica (escolha uniforme da linha e do
par), então a aceitação de Metropolis-Hastings é válida nesse subespaço. Nele a energia
reduz-se às cláusulas de R3 e R4: para cada (unidade, valor) com ``n`` ocorrências,
custo ``[n=0] + n(n−1)/2`` (cláusula "pelo menos um" + pares violados de "no máximo um").
``tests`` confere essa fórmula contra a contagem direta de cláusulas violadas da KB.
Variáveis soltas em 729 bits (como no 4×4) não convergem em tempo razoável em 9×9.
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Sequence

# custo por (unidade, valor) com n ocorrências: [n=0] + n(n-1)/2
_F = [1 + 0, 0, 1, 3, 6, 10, 15, 21, 28, 36]


class LBM9:
    def __init__(self, board: Sequence[Sequence[int]], lam: float = 1.0):
        self.puzzle = [list(r) for r in board]
        self.lam = lam
        self.free: List[List[int]] = [[c for c in range(9) if not board[r][c]] for r in range(9)]
        self.movable_rows = [r for r in range(9) if len(self.free[r]) >= 2]
        # pistas repetidas na mesma linha: não existe permutação inicial (R2 insatisfatível)
        self.row_feasible = all(
            len({v for v in board[r] if v}) == sum(1 for v in board[r] if v) for r in range(9))

    # ----- estado ---------------------------------------------------------------
    def _init_state(self, rng: random.Random):
        g = [list(r) for r in self.puzzle]
        for r in range(9):
            used = {v for v in g[r] if v}
            missing = [k for k in range(1, 10) if k not in used]
            rng.shuffle(missing)
            for c, k in zip(self.free[r], missing):
                g[r][c] = k
        col = [[0] * 10 for _ in range(9)]
        blk = [[0] * 10 for _ in range(9)]
        for r in range(9):
            for c in range(9):
                col[c][g[r][c]] += 1
                blk[(r // 3) * 3 + c // 3][g[r][c]] += 1
        return g, col, blk

    @staticmethod
    def raw_energy(col, blk) -> int:
        return sum(_F[col[u][k]] + _F[blk[u][k]] for u in range(9) for k in range(1, 10))

    def energy_of(self, grid: Sequence[Sequence[int]]) -> int:
        """Energia (nº de cláusulas violadas de R3 e R4) de uma grade com linhas permutadas."""
        col = [[0] * 10 for _ in range(9)]
        blk = [[0] * 10 for _ in range(9)]
        for r in range(9):
            for c in range(9):
                col[c][grid[r][c]] += 1
                blk[(r // 3) * 3 + c // 3][grid[r][c]] += 1
        return self.raw_energy(col, blk)

    # ----- inferência -------------------------------------------------------------
    def run_sa(self, rng: random.Random, n_steps: int, t_init: float, t_final: float):
        g, col, blk = self._init_state(rng)
        E = self.raw_energy(col, blk)
        best_E, best_g = E, [r[:] for r in g]
        if E == 0:
            return best_g, 0, 0
        alpha = (t_final / t_init) ** (1.0 / max(1, n_steps - 1))
        T = t_init
        rows, free, F, lam = self.movable_rows, self.free, _F, self.lam
        exp, rand = math.exp, rng.random
        step = 0
        for step in range(1, n_steps + 1):
            r = rows[int(rand() * len(rows))]
            fr = free[r]
            i = int(rand() * len(fr))
            j = int(rand() * (len(fr) - 1))
            if j >= i:
                j += 1
            c1, c2 = fr[i], fr[j]
            a, b = g[r][c1], g[r][c2]
            if a != b:
                b1, b2 = (r // 3) * 3 + c1 // 3, (r // 3) * 3 + c2 // 3
                cc1, cc2 = col[c1], col[c2]
                bb1, bb2 = blk[b1], blk[b2]
                # custo antes/depois, atualizando as contagens sequencialmente (blocos podem coincidir)
                dE = 0
                for cnt, k, d in ((cc1, a, -1), (cc1, b, 1), (cc2, b, -1), (cc2, a, 1),
                                  (bb1, a, -1), (bb1, b, 1), (bb2, b, -1), (bb2, a, 1)):
                    dE += F[cnt[k] + d] - F[cnt[k]]
                    cnt[k] += d
                if dE <= 0 or rand() < exp(-lam * dE / T):
                    g[r][c1], g[r][c2] = b, a
                    E += dE
                    if E < best_E:
                        best_E = E
                        best_g = [x[:] for x in g]
                        if E == 0:
                            break
                else:  # rejeita: desfaz as contagens
                    for cnt, k, d in ((cc1, a, 1), (cc1, b, -1), (cc2, b, 1), (cc2, a, -1),
                                      (bb1, a, 1), (bb1, b, -1), (bb2, b, 1), (bb2, a, -1)):
                        cnt[k] += d
            T *= alpha
        return best_g, best_E, step

    def solve(self, seed: int = 0, n_restarts: int = 5, n_steps: int = 400_000,
              t_init: float = 0.6, t_final: float = 0.1) -> Dict:
        """Resolve com até ``n_restarts`` execuções independentes de SA (para no 1º E=0).

        Devolve ``board`` (melhor grade encontrada), ``energy`` (= nº de cláusulas
        violadas dentro do subespaço), ``converged`` (E = 0) e ``iterations`` (propostas
        totais). Se as pistas repetem valor numa linha, devolve ``status='infeasible_rows'``
        sem buscar. O sucesso oficial deve ser decidido por ``sudoku_9x9.verify``."""
        t0 = time.time()
        if not self.row_feasible:
            return dict(board=[r[:] for r in self.puzzle], energy=None, converged=False,
                        iterations=0, restarts=0, status="infeasible_rows",
                        elapsed_time=time.time() - t0)
        best_E, best_g, total, used = None, None, 0, 0
        for k in range(n_restarts):
            rng = random.Random(f"{seed}:{k}")
            g, E, it = self.run_sa(rng, n_steps, t_init, t_final)
            total += it
            used = k + 1
            if best_E is None or E < best_E:
                best_E, best_g = E, g
            if E == 0:
                break
        return dict(board=best_g, energy=best_E, converged=(best_E == 0), iterations=total,
                    restarts=used, status="solved" if best_E == 0 else "not_converged",
                    elapsed_time=time.time() - t0)


def solve(board: Sequence[Sequence[int]], seed: int = 0, **kw) -> Dict:
    return LBM9(board).solve(seed=seed, **kw)
