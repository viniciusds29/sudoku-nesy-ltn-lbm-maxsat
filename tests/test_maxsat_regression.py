"""Regressão — correção conceitual do reparo MaxSAT.

Problemas cobertos:
  P1  encerramento prematuro / pistas relaxadas sem justificativa (caso ``r10``);
  P2  falha de convergência do solver tratada como inconsistência das pistas.

Princípio testado: uma pista só é relaxada com PROVA de conflito entre pistas
(núcleo minimal); falha de solver preserva as pistas. Os oráculos aqui são
independentes do código testado (``tests.reference``: força bruta).

A: caso r10 | B: solver sem convergência | C: solução válida
D: inconsistência comprovada | E: limite de iterações | F: heurísticas
"""
from __future__ import annotations

import copy
import json

import pytest

from sudoku.maxsat_repair import (HEURISTICS, STATUS_INFERENCE_FAILURE,
                                  STATUS_MAX_ITER, STATUS_NO_ELIGIBLE,
                                  STATUS_NO_PROGRESS, STATUS_SOLVED,
                                  STATUS_SOLVER_ERROR, STATUS_TIMEOUT,
                                  board_to_x, build_kb, classify_solver_result,
                                  heuristic_degree, heuristic_greedy,
                                  heuristic_random, repair, violated_in_state)
from sudoku.consistency import is_satisfiable, clues_of
from sudoku.repair_trace import to_markdown
from tests.reference import all_grids, load_samples, solutions_of

EMPTY = [[0] * 4 for _ in range(4)]
R10 = [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
G = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
ROW1 = load_samples()[0][0]      # satisfatível, solução única
ROW3 = load_samples()[2][0]      # INSATISFATÍVEL, dois núcleos sobrepostos
ROW5 = load_samples()[4][0]      # INSATISFATÍVEL


# ---------------------------------------------------------------------------
# Solvers controlados
# ---------------------------------------------------------------------------
class NeverSolvedSolver:
    """Sempre devolve o vetor nulo, sem convergir (caso extremo de falha total)."""
    name = "never"

    def __init__(self):
        self.calls = 0

    def solve(self, board, seed=0):
        self.calls += 1
        return {"x": [0] * 64, "converged": False}


class NonConvergingSolver:
    """Simula LTN sem convergência: devolve um candidato inválido DIFERENTE a
    cada semente, reportando ``iteration_limit`` (sem repetição → sem stall)."""
    name = "ltn-sim"

    def __init__(self, status="iteration_limit"):
        self.calls, self.seeds, self.status = 0, [], status

    def solve(self, board, seed=0):
        self.calls += 1
        self.seeds.append(seed)
        grid = copy.deepcopy(G)
        grid[0][0] = 1 + seed % 4          # tabuleiro incompleto/errado, varia
        grid[0][1] = 1 + (seed // 4) % 4
        return {"x": board_to_x(grid), "board": grid, "converged": False,
                "solver_status": self.status, "stop_reason": "max_iter"}


class PerfectSolver:
    """Grade válida que respeita o maior número de pistas (sempre acha o ótimo)."""
    name = "perfect"

    def __init__(self):
        self.calls = 0

    def solve(self, board, seed=0):
        self.calls += 1
        best = max(all_grids(), key=lambda g: sum(
            board[r][c] == g[r][c] for r in range(4) for c in range(4) if board[r][c]))
        return {"x": board_to_x(best), "converged": True}


class FailsThenSolves:
    """Falha ``n_fail`` vezes (sem convergir) e então resolve — pistas consistentes."""
    name = "flaky"

    def __init__(self, n_fail):
        self.n_fail, self.calls, self.boards = n_fail, 0, []

    def solve(self, board, seed=0):
        self.calls += 1
        self.boards.append(copy.deepcopy(board))
        if self.calls <= self.n_fail:
            return {"x": [0] * 64 if self.calls % 2 else board_to_x(G),
                    "converged": False, "solver_status": "iteration_limit"}
        g = next(g for g in all_grids()
                 if all(board[r][c] in (0, g[r][c]) for r in range(4) for c in range(4)))
        return {"x": board_to_x(g), "converged": True}


def justified(res):
    """Toda pista removida carrega uma prova de conflito que a contém."""
    for clue in res["removed_clues"]:
        j = clue["justification"]
        assert j["type"] == "proven_conflict" and j["core"]
        r, c = clue["cell"]
        assert [r, c, clue["value"]] in j["core"]
    return True


def oracle_core_ok(core):
    """Certificado de conflito verificado por força bruta (sem o módulo testado)."""
    def board_of(cs):
        b = [[0] * 4 for _ in range(4)]
        for r, c, v in cs:
            b[r - 1][c - 1] = v
        return b
    core = [tuple(c) for c in core]
    return (not solutions_of(board_of(core)) and
            all(solutions_of(board_of([c for c in core if c != k])) for k in core))


# ---------------------------------------------------------------------------
# Teste A — caso de encerramento prematuro (r10)
# ---------------------------------------------------------------------------
def test_A_r10_premature_termination():
    r10 = repair([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                 NeverSolvedSolver(), heuristic="degree", max_iter=3, k_reset=1,
                 seed=0, verbose=False)
    # (a) não é classificado como impasse de pistas elegíveis nem "Sudoku impossível"
    assert r10["status"] != STATUS_NO_ELIGIBLE
    assert r10["status"] in (STATUS_NO_PROGRESS, STATUS_INFERENCE_FAILURE)
    # (b) motivo coerente e explicado: o solver falhou numa instância já consistente
    assert "pistas consistentes" in r10["termination"]["reason"]
    assert "nenhuma pista relaxada" in r10["termination"]["reason"]
    # (c) limite de iterações respeitado (e usado: 1 reparo + 2 tentativas)
    assert len(r10["history"]) == 3
    # (d) nenhum relaxamento sem justificativa: UM (antes eram 2), com prova
    assert r10["n_repairs"] == 1 and justified(r10)
    assert oracle_core_ok(r10["removed_clues"][0]["justification"]["core"])
    kept = [(r, c) for r in range(4) for c in range(4) if r10["relaxed_board"][r][c]]
    assert len(kept) == 1                       # a outra pista foi preservada
    assert is_satisfiable(clues_of(r10["relaxed_board"]))
    # o relatório diz que o ORIGINAL é inconsistente por PROVA (de fato: 0 soluções)
    assert not solutions_of(R10)
    assert r10["termination"]["original_clues_proven_inconsistent"] is True
    json.dumps(r10)


def test_A_consistent_clues_and_dead_solver_never_relax():
    """Mesmo solver nulo, mas com pistas CONSISTENTES: zero relaxamentos."""
    board = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    solver = NeverSolvedSolver()
    res = repair(board, solver, max_iter=10, verbose=False)
    assert res["status"] == STATUS_NO_PROGRESS      # resultado idêntico repetido
    assert res["n_repairs"] == 0 and res["relaxed_board"] == board
    assert solver.calls == 2 < 10                   # parou cedo, sem laço inútil
    assert res["termination"]["original_clues_proven_inconsistent"] is False


# ---------------------------------------------------------------------------
# Teste B — solver (tipo LTN) sem convergência
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(HEURISTICS))
def test_B_nonconvergence_preserves_original_clues(name):
    solver = NonConvergingSolver()
    res = repair(ROW1, solver, heuristic=name, max_iter=6, seed=3, verbose=False)
    assert res["status"] == STATUS_INFERENCE_FAILURE and not res["solved"]
    assert res["n_repairs"] == 0 and res["removed_clues"] == []
    assert res["relaxed_board"] == ROW1             # pistas originais intactas
    assert solver.calls == 6                        # usou o orçamento, sem relaxar
    for h in res["history"]:
        assert h["solver_result"]["classification"] == "iteration_limit"
        assert h["conflict_evidence"]["clues_consistent"] is True
        assert h["reset_cells"] == [] and h["removed_clues"] == []
        assert h["decision"]["action"] in ("retry", "stop")
        assert "nenhuma pista relaxada" in h["decision"]["reason"]
    assert "falha" in to_markdown(res).lower() or "não achou" in to_markdown(res)


@pytest.mark.parametrize("name", list(HEURISTICS))
def test_B_nonconvergence_on_unsat_board_relaxes_only_the_proven_conflict(name):
    """Cenário de regressão (linha 3, LTN): o código antigo relaxava as 4 pistas.
    Agora só as justificadas por prova, e ao ficar consistente, para de relaxar."""
    solver = NonConvergingSolver()
    res = repair(ROW3, solver, heuristic=name, max_iter=8, seed=0, verbose=False)
    assert not solutions_of(ROW3)                           # 1º relaxamento é devido
    assert res["status"] == STATUS_INFERENCE_FAILURE
    assert justified(res)
    assert 1 <= res["n_repairs"] <= 2 < res["clues_total"]  # antes: 4 de 4
    assert is_satisfiable(clues_of(res["relaxed_board"]))   # parou ao ficar SAT
    # depois do último reparo, as iterações restantes não relaxam nada
    last_repair = max(c["iter"] for c in res["removed_clues"])
    assert all(not h["removed_clues"] for h in res["history"][last_repair + 1:])
    assert len(res["history"]) == 8 and solver.calls == 8
    # trace: cada relaxamento aponta o núcleo; falhas posteriores citam o motivo
    for h in res["history"]:
        assert h["conflict_evidence"]["explanation"]
        assert h["decision"]["reason"]


def test_B_retry_with_new_seed_recovers_without_touching_clues():
    solver = FailsThenSolves(n_fail=3)
    res = repair(ROW1, solver, max_iter=6, verbose=False)
    assert res["solved"] and len(res["history"]) == 4
    assert res["n_repairs"] == 0
    assert all(b == ROW1 for b in solver.boards)    # o tabuleiro nunca mudou
    assert [h["status"] for h in res["history"][:3]] == ["retry_new_seed"] * 3
    assert res["clues_preserved"] == res["clues_total"]


def test_B_timeout_is_failure_of_inference_not_inconsistency():
    class TimesOut:
        name = "slow"
        calls = 0

        def solve(self, board, seed=0):
            TimesOut.calls += 1
            raise TimeoutError("estourou o tempo")
    res = repair(ROW1, TimesOut(), max_iter=3, verbose=False, stall_patience=None)
    assert res["status"] == STATUS_INFERENCE_FAILURE and res["n_repairs"] == 0
    assert all(h["solver_result"]["classification"] == "timeout"
               for h in res["history"])
    assert res["relaxed_board"] == ROW1
    to_markdown(res)                                # trace sem candidato não quebra


def test_B_time_limit_between_runs():
    res = repair(ROW1, NonConvergingSolver(), max_iter=50, verbose=False,
                 time_limit_s=0.0)
    assert res["status"] == STATUS_TIMEOUT and len(res["history"]) == 1
    assert res["n_repairs"] == 0 and "pistas mantidas" in res["termination"]["reason"]


# ---------------------------------------------------------------------------
# Teste C — solver encontra solução válida
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(HEURISTICS))
def test_C_valid_solution_ends_successfully_without_repairs(name):
    solver = PerfectSolver()
    res = repair(ROW1, solver, heuristic=name, max_iter=10, verbose=False)
    assert res["solved"] and res["status"] == STATUS_SOLVED
    assert solver.calls == 1 and len(res["history"]) == 1
    assert res["n_repairs"] == 0 and res["removed_clues"] == []
    assert res["relaxed_board"] == ROW1
    assert res["clues_preserved"] == res["clues_total"] == 4
    assert tuple(map(tuple, res["board"])) in all_grids()
    assert res["history"][0]["solver_result"]["classification"] == "valid_solution"
    assert "conflict_evidence" not in res["history"][0]   # nem diagnosticou: não precisou


def test_C_validity_is_reevaluated_not_claimed():
    """Válida mesmo que o solver não diga ``converged``; inválida se mentir."""
    x = board_to_x(G)
    ok = repair(with_clue(1, 1, 1), lambda b: {"x": x, "converged": False},
                verbose=False)
    assert ok["solved"]
    assert ok["history"][0]["solver_result"]["claim_consistent"] is False

    liar = repair(ROW1, lambda b: {"x": [0] * 64, "converged": True},
                  verbose=False, max_iter=2)
    assert not liar["solved"] and liar["n_repairs"] == 0
    assert liar["history"][0]["solver_result"]["classification"] == "invalid_solution"


def with_clue(r, c, v):
    b = copy.deepcopy(EMPTY)
    b[r - 1][c - 1] = v
    return b


# ---------------------------------------------------------------------------
# Teste D — inconsistência comprovada
# ---------------------------------------------------------------------------
UNRELATED = with_clue(4, 4, 1)
CONFLICT = copy.deepcopy(UNRELATED)
CONFLICT[0][0], CONFLICT[0][1] = 1, 1        # (1,1)=1 e (1,2)=1: mesma linha
CORE = {(1, 1, 1), (1, 2, 1)}


@pytest.mark.parametrize("name", list(HEURISTICS))
def test_D_proven_inconsistency_identified_selected_repaired_traced(name):
    solver = PerfectSolver()
    res = repair(CONFLICT, solver, heuristic=name, max_iter=5, seed=1, verbose=False)
    first = res["history"][0]
    # identifica o conflito, com certificado verificável por força bruta
    ev = first["conflict_evidence"]
    assert ev["clues_consistent"] is False
    assert {tuple(c) for c in ev["core"]} == CORE and ev["core_minimal"]
    assert oracle_core_ok(ev["core"])
    # seleciona pistas justificadamente: só do núcleo, nunca a pista alheia (4,4)
    sel = first["selection"]
    assert {tuple(c) for c in sel["eligible"]} == {(1, 1), (1, 2)}
    assert set(map(tuple, sel["selected"])) <= {(1, 1), (1, 2)} and sel["reason"]
    assert first["status"] == "repaired" and first["decision"]["action"] == "relax"
    # executa o reparo e resolve; registra no trace
    assert res["solved"] and res["n_repairs"] == 1 and justified(res)
    assert res["relaxed_board"][3][3] == 1                     # (4,4) preservada
    assert res["clues_preserved"] == 2                         # ótimo: 2 de 3
    assert first["n_viol_before_repair"] > 0
    assert first["n_viol_after_repair"] == 0                   # violações antes → depois
    assert res["termination"]["original_clues_proven_inconsistent"] is True
    md = to_markdown(res)
    assert "conflito provado" in md and "Pista relaxada" in md
    json.dumps(res)


def test_D_is_not_confused_with_solver_failure():
    """Mesma instância, solver que só falha: relaxa 1 (prova), nunca a pista alheia."""
    res = repair(CONFLICT, NonConvergingSolver(), max_iter=6, verbose=False)
    assert res["n_repairs"] == 1 and res["status"] == STATUS_INFERENCE_FAILURE
    assert res["relaxed_board"][3][3] == 1


def test_D_conflict_on_last_iteration_is_reported_without_blind_relaxation():
    res = repair(CONFLICT, NonConvergingSolver(), max_iter=1, verbose=False)
    assert res["status"] == STATUS_MAX_ITER and res["n_repairs"] == 0
    assert "conflito provado" in res["termination"]["reason"]


def test_D_max_repairs_cap():
    res = repair(ROW3, NonConvergingSolver(), max_iter=6, max_repairs=0,
                 verbose=False)
    assert res["status"] == "repair_impossible" and res["n_repairs"] == 0


def test_D_k_reset_never_destroys_a_whole_core():
    """k_reset=3 num núcleo de 2 pistas relaxa no máximo 1 (basta para desfazê-lo)."""
    res = repair(CONFLICT, PerfectSolver(), max_iter=5, k_reset=3, verbose=False)
    assert res["n_repairs"] == 1 and res["history"][0]["selection"]["k_effective"] == 1


# ---------------------------------------------------------------------------
# Teste E — limite de iterações
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("max_iter", [1, 2, 3, 5, 8])
def test_E_max_iter_respected_without_convergence_nor_progress(max_iter):
    # sem convergência, pistas consistentes, resultados variados, sem stall
    solver = NonConvergingSolver()
    res = repair(ROW1, solver, max_iter=max_iter, verbose=False)
    assert solver.calls == len(res["history"]) == max_iter
    assert res["status"] == STATUS_INFERENCE_FAILURE and res["n_repairs"] == 0
    # resultados idênticos: encerra por no_progress, nunca excede max_iter
    dead = NeverSolvedSolver()
    res2 = repair(ROW1, dead, max_iter=max_iter, verbose=False)
    assert dead.calls <= max_iter and dead.calls == min(max_iter, 2)
    assert res2["status"] == (STATUS_NO_PROGRESS if max_iter >= 2
                              else STATUS_INFERENCE_FAILURE)
    # com a detecção desligada, o orçamento inteiro é usado — e só ele
    dead2 = NeverSolvedSolver()
    res3 = repair(ROW1, dead2, max_iter=max_iter, verbose=False, stall_patience=None)
    assert dead2.calls == max_iter and res3["status"] == STATUS_INFERENCE_FAILURE


@pytest.mark.parametrize("max_iter", [1, 2, 4])
def test_E_max_iter_with_repairs_in_the_loop(max_iter):
    solver = NeverSolvedSolver()
    res = repair(ROW3, solver, max_iter=max_iter, verbose=False, stall_patience=None)
    assert solver.calls == max_iter == len(res["history"])
    assert res["n_repairs"] <= max_iter - 1         # reparar exige re-executar
    assert res["status"] in (STATUS_MAX_ITER, STATUS_INFERENCE_FAILURE)
    assert justified(res)


def test_E_solver_error_is_reported_and_preserves_clues():
    def boom(board):
        raise RuntimeError("falhou")
    res = repair(ROW3, boom, verbose=False)
    assert res["status"] == STATUS_SOLVER_ERROR and res["n_repairs"] == 0
    assert res["relaxed_board"] == ROW3 and res["error"]["message"] == "falhou"
    assert res["history"][0]["solver_result"]["classification"] == "error"
    to_markdown(res)


# ---------------------------------------------------------------------------
# Teste F — heurísticas
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(HEURISTICS))
@pytest.mark.parametrize("board", [ROW3, ROW5])
def test_F_all_heuristics_functional_and_justified(name, board):
    res = repair(board, PerfectSolver(), heuristic=name, max_iter=8, verbose=False)
    assert res["solved"] and res["heuristic"] == name and justified(res)
    assert res["clues_preserved"] == 3                      # ótimo (PerfectSolver)
    assert 1 <= res["n_repairs"] <= 2
    first = res["history"][0]
    assert first["selection"]["heuristic"] == name
    assert {tuple(s["cell"]) for s in first["scores"]} == \
        {tuple(c) for c in first["selection"]["eligible"]}
    if name == "greedy":
        assert "reduces" in first


def test_F_random_is_reproducible_by_seed_and_varies_across_seeds():
    def run(seed):
        return repair(CONFLICT_SYM, NeverSolvedSolver(), heuristic="random",
                      max_iter=2, seed=seed, verbose=False)
    for seed in range(5):
        a, b = run(seed), run(seed)
        assert a["removed_clues"] == b["removed_clues"]
        assert [h["selection"] for h in a["history"] if "selection" in h] == \
            [h["selection"] for h in b["history"] if "selection" in h]
    picks = {tuple(run(s)["removed_clues"][0]["cell"]) for s in range(30)}
    assert picks == {(1, 1), (1, 2)}                        # ambas ocorrem


CONFLICT_SYM = copy.deepcopy(R10)


def test_F_degree_and_greedy_are_deterministic_and_distinct_in_logic():
    for name in ("degree", "greedy"):
        runs = [repair(ROW3, PerfectSolver(), heuristic=name, seed=s, verbose=False)
                for s in (0, 0)]
        assert runs[0]["removed_clues"] == runs[1]["removed_clues"]
    # greedy usa simulação (scores = violações restantes); degree usa o grau
    d = repair(ROW3, NeverSolvedSolver(), heuristic="degree", max_iter=2,
               verbose=False)
    g = repair(ROW3, NeverSolvedSolver(), heuristic="greedy", max_iter=2,
               verbose=False)
    assert d["history"][0]["scores"] != g["history"][0]["scores"]


def test_F_eligible_restriction_in_direct_heuristic_calls():
    kb = build_kb(R10)
    x = board_to_x(G)
    v = violated_in_state(x, kb)
    for fn in (heuristic_degree, heuristic_random, heuristic_greedy):
        assert fn(R10, kb, v, x=x, eligible=[(1, 2)]) == [(1, 2)]
        assert fn(R10, kb, v, x=x, eligible=[(1, 1)]) == [(1, 1)]
        assert fn(R10, kb, v, x=x, eligible=[(3, 3)]) == []    # célula sem pista


# ---------------------------------------------------------------------------
# Classificação dos resultados do solver
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("info,n_viol,expected", [
    ({"converged": True}, 0, "valid_solution"),
    ({"converged": False}, 0, "valid_solution"),        # a reavaliação manda
    ({}, 0, "valid_solution"),
    ({"converged": True}, 5, "invalid_solution"),
    ({"converged": False}, 5, "not_converged"),
    ({}, 5, "not_converged"),
    ({"converged": False, "solver_status": "iteration_limit"}, 5, "iteration_limit"),
    ({"converged": False, "solver_status": "timeout"}, 5, "timeout"),
])
def test_classify_solver_result(info, n_viol, expected):
    assert classify_solver_result(info, n_viol)["classification"] == expected


def test_markdown_trace_explains_decisions():
    res = repair(ROW3, PerfectSolver(), heuristic="degree", verbose=False)
    md = to_markdown(res)
    for needle in ("Resultado do solver", "Evidência sobre as pistas",
                   "núcleo minimal", "Pistas elegíveis", "Seleção:",
                   "justificativa: proven_conflict", "Decisão:", "**Final:**"):
        assert needle in md


# ---------------------------------------------------------------------------
# Adaptadores reais: vocabulário comum de ``solver_status`` (LBM e LTN)
# ---------------------------------------------------------------------------
def test_lbm_adapter_reports_status_and_repair_classifies_it():
    from sudoku.solvers import LBMSolver
    out = LBMSolver().solve(ROW1, seed=1)       # a semente 0 falha: ver teste abaixo
    assert out["converged"] and out["solver_status"] == "converged"
    assert out["stop_reason"] == "solved"
    # UNSAT: nenhum reinício acha solução; todos esgotam os passos
    out = LBMSolver(n_restarts=1, n_steps=200).solve(ROW3, seed=0)
    assert not out["converged"] and out["solver_status"] == "iteration_limit"
    res = repair(ROW1, LBMSolver(), seed=1, max_iter=3, verbose=False)
    assert res["solved"] and res["n_repairs"] == 0 and len(res["history"]) == 1
    assert res["history"][0]["solver_result"]["classification"] == "valid_solution"


@pytest.mark.parametrize("row,name", [(0, "degree"), (0, "random"), (0, "greedy"),
                                      (1, "degree"), (3, "greedy")])
def test_real_lbm_failure_on_satisfiable_board_does_not_relax(row, name):
    """Caso REAL observado durante o desenvolvimento: o LBM (padrão, semente 0) NÃO resolve as
    linhas 1, 2 e 4 — todas satisfatíveis — e uma versão anterior do laço relaxava uma pista
    delas por isso (ex.: linha 2 perdia 1 de 5; linha 4, 1 de 4). Agora: a falha
    é classificada, as pistas ficam, e outra semente resolve."""
    from sudoku.solvers import LBMSolver
    board = load_samples()[row][0]
    assert solutions_of(board)                                    # satisfatível
    first = LBMSolver().solve(board, seed=0)
    if first["converged"]:
        pytest.skip("pré-condição: o LBM falha com a semente 0 nesta plataforma")
    res = repair(board, LBMSolver(), heuristic=name, seed=0, max_iter=10,
                 verbose=False)
    assert res["solved"] and res["n_repairs"] == 0
    assert res["relaxed_board"] == board and res["clues_preserved"] == res["clues_total"]
    h0 = res["history"][0]
    assert h0["solver_result"]["classification"] == "iteration_limit"
    assert h0["conflict_evidence"]["clues_consistent"] is True
    assert h0["decision"]["action"] == "retry" and h0["removed_clues"] == []


def test_lbm_exhausted_budget_on_consistent_board_keeps_every_clue():
    """LBM com orçamento minúsculo num tabuleiro SATISFATÍVEL: falha de inferência."""
    from sudoku.solvers import LBMSolver
    res = repair(ROW1, LBMSolver(n_restarts=1, n_steps=1), max_iter=3, verbose=False,
                 stall_patience=None)
    if res["solved"]:                      # o LBM pode acertar por sorte em 1 passo
        pytest.skip("LBM resolveu com n_steps=1")
    assert res["status"] == STATUS_INFERENCE_FAILURE
    assert res["n_repairs"] == 0 and res["relaxed_board"] == ROW1
    assert {h["solver_result"]["classification"] for h in res["history"]} == \
        {"iteration_limit"}


def test_ltn_adapter_reports_iteration_limit():
    from sudoku.solvers import LTNSolver
    out = LTNSolver(max_iter=3).solve(ROW1, seed=0)
    assert not out["converged"] and out["solver_status"] == "iteration_limit"
    assert out["stop_reason"] == "max_iter"
    res = repair(ROW1, LTNSolver(max_iter=3), max_iter=2, verbose=False,
                 stall_patience=None)
    assert res["status"] == STATUS_INFERENCE_FAILURE and res["n_repairs"] == 0
    assert res["relaxed_board"] == ROW1
    assert {h["solver_result"]["classification"] for h in res["history"]} == \
        {"iteration_limit"}


@pytest.mark.slow
def test_ltn_real_nonconvergence_on_row3_does_not_strip_all_clues():
    """Cenário de regressão (linha 3, LTN, degree, semente 0).
    Antes: LTN falhava, as 4 pistas eram relaxadas, ``no_eligible_clues``, ~92 s.
    Agora: só relaxa o que a prova de conflito justifica; ao ficar consistente,
    preserva as pistas restantes mesmo que o LTN siga falhando."""
    from sudoku.solvers import LTNSolver
    res = repair(ROW3, LTNSolver(), heuristic="degree", seed=0, max_iter=6,
                 verbose=False)
    assert res["status"] != STATUS_NO_ELIGIBLE
    assert justified(res)
    assert res["n_repairs"] <= 2 < res["clues_total"]
    assert is_satisfiable(clues_of(res["relaxed_board"]))
    if not res["solved"]:
        assert res["status"] in (STATUS_INFERENCE_FAILURE, STATUS_NO_PROGRESS)
        assert all(h["solver_result"]["classification"] in
                   ("iteration_limit", "not_converged", "invalid_solution")
                   for h in res["history"])


def test_no_eligible_clues_is_an_explained_impasse_not_a_proof(monkeypatch):
    """Ramo defensivo (inalcançável com entrada real: um conflito sempre tem
    núcleo não vazio). Simulado: diagnóstico 'inconsistente' com núcleo vazio.
    O laço deve declarar impasse, não relaxar nada e NÃO afirmar que o Sudoku
    original é impossível por causa do impasse em si."""
    import sudoku.maxsat_repair as mr
    fake = {"consistent": False, "n_clues": 1, "core": [], "core_minimal": False,
            "method": None, "explanation": "conflito simulado sem núcleo"}
    monkeypatch.setattr(mr, "diagnose", lambda board: fake)
    res = repair(ROW1, NeverSolvedSolver(), max_iter=5, verbose=False)
    assert res["status"] == STATUS_NO_ELIGIBLE and res["n_repairs"] == 0
    assert res["relaxed_board"] == ROW1
    assert "impasse" in res["termination"]["reason"]
    assert "NÃO é prova" in res["termination"]["reason"]
    assert res["history"][0]["decision"]["action"] == "stop"
