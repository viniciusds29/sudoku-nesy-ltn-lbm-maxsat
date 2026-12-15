"""Testes da extensão 9×9 (``unittest``; também executáveis com ``pytest``).

    python -m unittest discover -s sudoku_9x9/tests -t .        # ou:  python -m pytest sudoku_9x9/tests

Só dependem de biblioteca padrão. Referências independentes: ``verify`` (checagem direta
de Sudoku) e a solução conhecida do exemplo clássico, nunca o próprio solver sob teste.
"""
import io
import random
import unittest
from contextlib import redirect_stdout

from sudoku_9x9 import exact, kb, lbm, repair, verify
from sudoku_9x9.__main__ import main as cli_main
from sudoku_9x9.examples import EXAMPLES

PUZ = kb.board_from_string(EXAMPLES["classico"])
SOL = kb.board_from_string(EXAMPLES["classico_solucao"])
LINE = kb.board_from_string(EXAMPLES["conflito_linha"])
SUBTLE = kb.board_from_string(EXAMPLES["conflito_sutil"])


class TestKB(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(kb.rule_R1()), 2997)
        self.assertEqual(len(kb.rule_R2()), 2997)
        self.assertEqual(len(kb.rule_R3()), 2997)
        self.assertEqual(len(kb.rule_R4()), 2997)
        self.assertEqual(len(kb.base_kb()), 11988)
        self.assertEqual(kb.N_VARS, 729)

    def test_clause_sizes(self):
        sizes = {}
        for cl in kb.base_kb():
            sizes[len(cl)] = sizes.get(len(cl), 0) + 1
        self.assertEqual(sizes, {9: 4 * 81, 2: 4 * 81 * 36})

    def test_var_index_bijection(self):
        seen = set()
        for r in range(9):
            for c in range(9):
                for k in range(1, 10):
                    v = kb.var_index(r, c, k)
                    self.assertEqual(kb.decode(v), (r, c, k))
                    seen.add(v)
        self.assertEqual(seen, set(range(1, 730)))
        with self.assertRaises(ValueError):
            kb.var_index(9, 0, 1)
        with self.assertRaises(ValueError):
            kb.var_index(0, 0, 0)

    def test_r5_one_unit_clause_per_clue(self):
        full = kb.build_kb(PUZ)
        self.assertEqual(len(full), 11988 + 30)
        self.assertTrue(all(len(c) == 1 and c[0] > 0 for c in full[11988:]))

    def test_known_solution_satisfies_kb_and_wrong_grid_does_not(self):
        clauses = kb.build_kb(PUZ)
        self.assertEqual(kb.violated_clauses(clauses, kb.board_to_assignment(SOL)), 0)
        bad = [row[:] for row in SOL]
        bad[0][0], bad[0][1] = bad[0][1], bad[0][0]
        self.assertGreater(kb.violated_clauses(clauses, kb.board_to_assignment(bad)), 0)

    def test_dimacs(self):
        txt = kb.to_dimacs(kb.build_kb(PUZ))
        lines = txt.strip().split("\n")
        self.assertEqual(lines[0], "p cnf 729 12018")
        self.assertEqual(len(lines), 12019)
        self.assertTrue(all(l.endswith(" 0") for l in lines[1:]))

    def test_board_parsing_and_validation(self):
        self.assertEqual(kb.board_to_string(PUZ), EXAMPLES["classico"])
        self.assertEqual(kb.board_from_string("." * 81), [[0] * 9 for _ in range(9)])
        for bad in ("1" * 80, "x" * 81):
            with self.assertRaises(ValueError):
                kb.board_from_string(bad)
        with self.assertRaises(ValueError):
            kb.validate_board([[0] * 9] * 8)
        b = [[0] * 9 for _ in range(9)]
        b[3][3] = 10
        with self.assertRaises(ValueError):
            kb.validate_board(b)
        b[3][3] = True
        with self.assertRaises(ValueError):
            kb.validate_board(b)

    def test_conflicting_clues_are_not_rejected(self):
        self.assertEqual(len(kb.build_kb(LINE)), 11988 + 30)


class TestVerify(unittest.TestCase):
    def test_known_solution(self):
        self.assertTrue(verify.is_valid_grid(SOL))
        self.assertTrue(verify.is_valid_solution(SOL, PUZ))
        self.assertEqual(sum(verify.rule_violations(SOL).values()), 0)

    def test_swap_breaks_rules(self):
        bad = [row[:] for row in SOL]
        bad[4][0], bad[4][1] = bad[4][1], bad[4][0]
        self.assertFalse(verify.is_valid_grid(bad))
        v = verify.rule_violations(bad)
        self.assertEqual(v["R1"], 0)
        self.assertEqual(v["R2"], 0)  # trocar na mesma linha preserva a linha
        self.assertGreater(v["R3"], 0)

    def test_empty_cells_are_R1_violations(self):
        self.assertEqual(verify.rule_violations(PUZ)["R1"], 81 - 30)
        self.assertFalse(verify.is_valid_grid(PUZ))

    def test_wrong_clue(self):
        other = [row[:] for row in SOL]
        self.assertEqual(verify.clue_violations(other, PUZ), 0)
        other[0][0] = 9  # (0,0) era a pista 5
        self.assertEqual(verify.clue_violations(other, PUZ), 1)
        self.assertFalse(verify.is_valid_solution(other, PUZ))

    def test_clue_conflicts(self):
        self.assertEqual(verify.clue_conflicts(PUZ), [])
        self.assertEqual(verify.clue_conflicts(LINE), [((0, 0), (0, 1), 5)])
        self.assertEqual(verify.clue_conflicts(SUBTLE), [])

    def test_independent_of_kb_module(self):
        with open(verify.__file__, encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("import kb", src)
        self.assertNotIn("from . import kb", src)


class TestExact(unittest.TestCase):
    def test_classic_unique_and_known_solution(self):
        sols = exact.solve(PUZ, 2)
        self.assertEqual(len(sols), 1)
        self.assertEqual(sols[0], SOL)
        self.assertEqual(exact.count_solutions(PUZ, 2), 1)

    def test_complete_board_and_empty_board(self):
        self.assertEqual(exact.solve(SOL, 2), [SOL])
        empty = [[0] * 9 for _ in range(9)]
        self.assertEqual(exact.count_solutions(empty, 2), 2)
        sol = exact.solve(empty, 1)[0]
        self.assertTrue(verify.is_valid_grid(sol))

    def test_unsatisfiable(self):
        self.assertEqual(exact.solve(LINE, 1), [])
        self.assertEqual(exact.count_solutions(SUBTLE, 2), 0)
        self.assertFalse(exact.is_satisfiable(SUBTLE))

    def test_budget(self):
        empty = [[0] * 9 for _ in range(9)]
        with self.assertRaises(exact.BudgetExceeded):
            exact.count_solutions(empty, 2, max_nodes=5)
        self.assertIsNone(exact.diagnose(empty, max_nodes=5)["consistent"])

    def test_core_direct_pair(self):
        d = exact.diagnose(LINE)
        self.assertFalse(d["consistent"])
        self.assertEqual(sorted(d["core"]), [(0, 0, 5), (0, 1, 5)])

    def test_core_is_minimal_and_unsat_for_subtle_conflict(self):
        d = exact.diagnose(SUBTLE)
        self.assertFalse(d["consistent"])
        core = d["core"]
        self.assertEqual(len(core), 9)  # todas as 9 pistas são necessárias
        for p in core:  # minimalidade: sem qualquer uma delas, fica satisfatível
            b = [row[:] for row in SUBTLE]
            b[p[0]][p[1]] = 0
            self.assertTrue(exact.is_satisfiable(b), p)

    def test_core_requires_unsat(self):
        with self.assertRaises(ValueError):
            exact.minimal_conflict_core(PUZ)
        self.assertEqual(exact.diagnose(PUZ), {"consistent": True, "core": []})


class TestLBM(unittest.TestCase):
    def test_energy_matches_cnf_violations(self):
        """Dentro do subespaço (R1, R2, R5 por construção) a energia = nº de cláusulas
        da KB violadas (contagem direta sobre as 11 988 + R5 cláusulas)."""
        clauses = kb.build_kb(PUZ)
        m = lbm.LBM9(PUZ)
        for seed in range(3):
            g, col, blk = m._init_state(random.Random(seed))
            e = m.raw_energy(col, blk)
            self.assertEqual(e, m.energy_of(g))
            self.assertEqual(e, kb.violated_clauses(clauses, kb.board_to_assignment(g)))
            self.assertGreater(e, 0)

    def test_energy_zero_iff_valid_solution(self):
        m = lbm.LBM9(PUZ)
        self.assertEqual(m.energy_of(SOL), 0)
        bad = [row[:] for row in SOL]
        bad[0][0], bad[0][2] = bad[0][2], bad[0][0]
        self.assertGreater(m.energy_of(bad), 0)

    def test_solves_classic_with_independent_check(self):
        r = lbm.solve(PUZ, seed=1)
        self.assertTrue(r["converged"])
        self.assertEqual(r["energy"], 0)
        self.assertTrue(verify.is_valid_solution(r["board"], PUZ))
        self.assertEqual(r["board"], SOL)  # solução única

    def test_deterministic_given_seed(self):
        a = lbm.solve(PUZ, seed=3, n_restarts=1, n_steps=2000)
        b = lbm.solve(PUZ, seed=3, n_restarts=1, n_steps=2000)
        self.assertEqual(a["board"], b["board"])
        self.assertEqual(a["energy"], b["energy"])
        self.assertEqual(a["iterations"], b["iterations"])

    def test_clues_fixed_and_rows_permutations_even_when_not_converged(self):
        r = lbm.solve(PUZ, seed=0, n_restarts=1, n_steps=300)
        self.assertFalse(r["converged"])
        for i in range(9):
            for j in range(9):
                if PUZ[i][j]:
                    self.assertEqual(r["board"][i][j], PUZ[i][j])
            self.assertEqual(sorted(r["board"][i]), list(range(1, 10)))
        self.assertFalse(verify.is_valid_solution(r["board"], PUZ))

    def test_row_duplicate_clues_are_infeasible(self):
        r = lbm.solve(LINE, seed=0)
        self.assertEqual(r["status"], "infeasible_rows")
        self.assertFalse(r["converged"])
        self.assertEqual(r["iterations"], 0)

    def test_unsatisfiable_clues_never_converge(self):
        r = lbm.solve(SUBTLE, seed=0, n_restarts=1, n_steps=3000)
        self.assertFalse(r["converged"])
        self.assertGreater(r["energy"], 0)
        self.assertFalse(verify.is_valid_solution(r["board"], SUBTLE))


class TestRepair(unittest.TestCase):
    def test_consistent_puzzle_relaxes_nothing(self):
        r = repair.repair_solve(PUZ, solver="exact", heuristic="degree")
        self.assertEqual(r["status"], "solved")
        self.assertEqual(r["relaxed"], [])
        self.assertEqual(r["clues_preserved"], 30)
        self.assertEqual(r["violations_vs_original"], 0)
        self.assertEqual(r["board"], SOL)

    def test_solver_failure_on_consistent_puzzle_is_not_conflict(self):
        r = repair.repair_solve(PUZ, solver="lbm", heuristic="greedy", seed=0, max_rounds=3,
                                solver_kwargs=dict(n_restarts=1, n_steps=50))
        self.assertEqual(r["status"], "failed_after_repair")
        self.assertEqual(r["relaxed"], [])
        self.assertEqual(r["clues_preserved"], 30)
        self.assertEqual(r["rounds"], 3)
        self.assertTrue(all(t["clues_consistent"] is True and t["relaxed"] is None for t in r["trace"]))

    def test_all_heuristics_repair_direct_conflict(self):
        for h in repair.HEURISTICS:
            r = repair.repair_solve(LINE, solver="exact", heuristic=h, seed=0)
            self.assertEqual(r["status"], "solved", h)
            self.assertTrue(verify.is_valid_grid(r["board"]), h)
            self.assertEqual(verify.clue_violations(r["board"], r["active_board"]), 0, h)
            self.assertGreaterEqual(len(r["relaxed"]), 1, h)
            self.assertEqual(r["clues_preserved"], 30 - len(r["relaxed"]), h)
            self.assertEqual(r["violations_vs_original"], len(r["relaxed"]) - sum(
                1 for p in r["relaxed"] if r["board"][p[0]][p[1]] == p[2]), h)
            # a primeira pista relaxada pertence ao núcleo de conflito provado
            self.assertIn(r["relaxed"][0], r["trace"][0]["core"], h)

    def test_greedy_finds_single_relaxation(self):
        r = repair.repair_solve(LINE, solver="exact", heuristic="greedy")
        self.assertEqual(len(r["relaxed"]), 1)
        self.assertEqual(r["clues_preserved"], 29)

    def test_subtle_conflict_relaxes_one_clue_of_the_core(self):
        for h in repair.HEURISTICS:
            r = repair.repair_solve(SUBTLE, solver="exact", heuristic=h, seed=0)
            self.assertEqual(r["status"], "solved", h)
            self.assertEqual(len(r["relaxed"]), 1, h)
            self.assertEqual(r["clues_preserved"], 8, h)

    def test_lbm_backend_repairs_direct_conflict(self):
        r = repair.repair_solve(SUBTLE, solver="lbm", heuristic="greedy", seed=0,
                                solver_kwargs=dict(n_restarts=2, n_steps=20000))
        self.assertTrue(r["solved"])
        self.assertTrue(verify.is_valid_solution(r["board"], r["active_board"]))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            repair.repair_solve(PUZ, heuristic="nope")
        with self.assertRaises(ValueError):
            repair.repair_solve(PUZ, solver="nope")


class TestCLI(unittest.TestCase):
    def _run(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(argv)
        return code, buf.getvalue()

    def test_kb(self):
        code, out = self._run(["kb"])
        self.assertEqual(code, 0)
        self.assertIn("11988", out)

    def test_solve_exact_and_lbm(self):
        for m in ("exact", "lbm"):
            code, out = self._run(["solve", "--method", m, "--seed", "1"])
            self.assertEqual(code, 0, m)
            self.assertIn("True", out)

    def test_solve_inconsistent_fails(self):
        code, out = self._run(["solve", "--example", "conflito_linha"])
        self.assertEqual(code, 1)
        self.assertIn("(nenhuma)", out)

    def test_repair(self):
        code, out = self._run(["repair", "--example", "conflito_linha", "--solver", "exact",
                               "--heuristic", "greedy"])
        self.assertEqual(code, 0)
        self.assertIn("status=solved", out)


if __name__ == "__main__":
    unittest.main()
