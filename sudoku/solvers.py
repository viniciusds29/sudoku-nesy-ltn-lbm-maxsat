"""Adaptadores de LTN e LBM para a interface do laço de reparo.

Contrato: ``solve(board, seed) -> {"x": 64 bits, "board", "iters",
"converged", "n_viol", "trace", "solver_status", "stop_reason"}``.

``solver_status`` diz COMO a execução terminou, em vocabulário comum aos dois
solvers (o laço ainda reavalia a solução por conta própria; ``converged`` é só
uma afirmação do solver):

* ``"converged"``       — o solver reporta solução (o laço confere).
* ``"iteration_limit"`` — o orçamento interno acabou sem solução
  (LTN: ``max_iter`` passos de Adam; LBM: todos os reinícios em ``max_steps``).
* ``"not_converged"``   — sem solução e sem limite esgotado.

Imports tardios: usar só o LBM não exige torch. Nenhum parâmetro matemático
dos solvers é alterado aqui.
"""
from __future__ import annotations

import inspect

from .maxsat_repair import board_to_x

STATUS_CONVERGED = "converged"
STATUS_ITER_LIMIT = "iteration_limit"
STATUS_NOT_CONVERGED = "not_converged"


class LTNSolver:
    """``params`` são repassados a ``ltn_solver.solve`` (max_iter, lr, ...)."""
    name = "ltn"

    def __init__(self, **params):
        self.params = params

    def solve(self, board, seed: int = 0) -> dict:
        from .ltn_solver import solve
        out = solve(board, seed=seed, **self.params)
        budget = self.params.get("max_iter")
        if budget is None:
            budget = inspect.signature(solve).parameters["max_iter"].default
        if out["converged"]:
            status, stop = STATUS_CONVERGED, "solved"
        elif out["iters"] >= budget:
            status, stop = STATUS_ITER_LIMIT, "max_iter"
        else:
            status, stop = STATUS_NOT_CONVERGED, "stopped_early"
        return {"x": board_to_x(out["board"]), "board": out["board"],
                "iters": out["iters"], "converged": out["converged"],
                "n_viol": out["n_viol"], "trace": out["trace"],
                "solver_status": status, "stop_reason": stop}


class LBMSolver:
    """``lam``/``lam_clue`` vão ao modelo; ``params`` vão a ``LBM.solve``."""
    name = "lbm"

    def __init__(self, lam: float = 10.0, lam_clue=None, **params):
        self.lam, self.lam_clue, self.params = lam, lam_clue, params

    def solve(self, board, seed: int = 0) -> dict:
        from .lbm_solver import LogicalBoltzmannMachine
        lbm = LogicalBoltzmannMachine.from_board(board, lam=self.lam,
                                                 lam_clue=self.lam_clue)
        out = lbm.solve(board, seed=seed, **self.params)
        reasons = [r["stop_reason"] for r in out.get("runs", [])]
        if out["converged"]:
            status, stop = STATUS_CONVERGED, "solved"
        elif reasons and all(r == "max_steps" for r in reasons):
            status, stop = STATUS_ITER_LIMIT, "max_steps"
        else:
            status, stop = STATUS_NOT_CONVERGED, ",".join(sorted(set(reasons))) or "unknown"
        return {"x": [int(v) for v in out["x"]], "board": out["board"],
                "iters": out["iters"], "converged": out["converged"],
                "n_viol": out["n_viol"], "trace": out["trace"],
                "restarts_used": out.get("restarts_used"),
                "solver_status": status, "stop_reason": stop}


SOLVERS = {"ltn": LTNSolver, "lbm": LBMSolver}
