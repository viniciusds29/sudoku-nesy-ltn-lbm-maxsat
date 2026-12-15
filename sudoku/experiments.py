"""Experimentos do Trabalho 3 (bateria oficial).

Comandos (a partir da raiz do projeto)::

    python -m sudoku.experiments env       --out-dir results
    python -m sudoku.experiments run       --suite all --out-dir results --resume
    python -m sudoku.experiments summarize --out-dir results
    python -m sudoku.experiments verify    --out-dir results
    python -m sudoku.experiments traces    --out-dir results --auto

Princípios (ver docs/ANALISE.md, seção 2):

* O sucesso (``solved``) é SEMPRE reavaliado aqui, pela KB (R1–R5 da KB ATIVA)
  e por uma checagem direta de Sudoku. O ``converged`` do solver nunca decide.
* Toda execução vira UMA linha do CSV bruto, inclusive as que falham; nada é
  descartado. Médias usam todas as execuções, salvo quando o nome diz ``_solved``.
* Os parâmetros dos solvers são os PADRÕES do código (não há ajuste por método);
  o orçamento do laço de reparo é idêntico para LTN e LBM e fica registrado.
* ``elapsed_time`` é o tempo de parede da execução completa (um solver sozinho,
  ou o laço de reparo inteiro, incluindo diagnóstico e heurística).
  ``solver_time`` soma só as chamadas ao solver.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import platform
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import benchmark as B
from .kb import build_kb
from .maxsat_repair import (HEURISTICS, classify_solver_result, repair, rule_of,
                            violated_in_state, x_to_board)

METHODS = ("ltn", "lbm", "ltn+maxsat", "lbm+maxsat")
SEEDS = (0, 1, 2)
RULES = ("R1", "R2", "R3", "R4", "R5")
REPAIR_DEFAULTS = {"max_iter": 6, "k_reset": 1, "stall_patience": 2,
                   "time_limit_s": 600.0}

RUN_FIELDS = [
    "suite", "instance_id", "difficulty", "method", "heuristic", "seed",
    "status", "solved", "elapsed_time", "solver_time", "overhead_time",
    "iterations", "iterations_last_attempt", "solver_attempts",
    "residual_violations", "viol_R1", "viol_R2", "viol_R3", "viol_R4", "viol_R5",
    "violations_vs_original_kb", "repairs", "heuristic_invoked",
    "clues_total", "clues_preserved", "clues_relaxed",
    "last_solver_classification", "repair_status", "solver_stop_reason",
    "eval_agree", "board", "active_board", "final_board", "error", "timestamp",
]


# ---------------------------------------------------------------------------
# Carga (compatível com a assinatura do esqueleto original)
# ---------------------------------------------------------------------------
def load_benchmark(path) -> List[Dict]:
    """CSV de benchmark -> lista de instâncias (ver ``sudoku.benchmark``)."""
    return B.load_benchmark(path)


# ---------------------------------------------------------------------------
# Solvers (parâmetros = padrões do código; só são lidos, nunca ajustados)
# ---------------------------------------------------------------------------
def make_solver(kind: str):
    from .solvers import LBMSolver, LTNSolver
    return LTNSolver() if kind == "ltn" else LBMSolver()


def default_params() -> Dict:
    """Parâmetros efetivos (introspecção das assinaturas reais)."""
    def defaults(fn):
        return {k: v.default for k, v in inspect.signature(fn).parameters.items()
                if v.default is not inspect.Parameter.empty}
    from .lbm_solver import LogicalBoltzmannMachine
    out = {"lbm": defaults(LogicalBoltzmannMachine.solve),
           "lbm_model": {"lam": 10.0, "lam_clue": None},
           "lbm_run_sa_defaults": defaults(LogicalBoltzmannMachine.run_sa),
           "repair": dict(REPAIR_DEFAULTS), "seeds": list(SEEDS),
           "heuristics": list(HEURISTICS)}
    try:
        from .ltn_solver import solve as ltn_solve
        out["ltn"] = defaults(ltn_solve)
    except ImportError as exc:                                  # sem torch/ltn
        out["ltn"] = f"indisponível: {exc}"
    return out


# ---------------------------------------------------------------------------
# Reavaliação independente
# ---------------------------------------------------------------------------
def kb_eval(x: Sequence[int], active_board) -> Tuple[int, Dict[str, int]]:
    """Violações de ``x`` contra a KB (R1–R5) do tabuleiro ATIVO, por regra."""
    viol = violated_in_state(list(x), build_kb(active_board))
    by = Counter(rule_of(i) for i in viol)
    return len(viol), {r: by.get(r, 0) for r in RULES}


def plain_ok(board, active_board) -> bool:
    """Checagem direta (sem KB): tabuleiro completo, válido e com as pistas ativas."""
    return (B.is_complete_valid(board)
            and all(active_board[r][c] in (0, board[r][c])
                    for r in range(4) for c in range(4)))


def _blank_row(inst: Dict, suite: str, method: str, heuristic, seed: int) -> Dict:
    row = {k: "" for k in RUN_FIELDS}
    row.update(suite=suite, instance_id=inst["instance_id"],
               difficulty=inst["difficulty"], method=method,
               heuristic=heuristic or "", seed=seed, board=inst["board"],
               timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return row


def _fill_eval(row: Dict, original, active, x) -> None:
    n_viol, by = kb_eval(x, active)
    final = x_to_board(list(x))
    ok = plain_ok(final, active)
    row.update(residual_violations=n_viol, final_board=B.board_to_str(final),
               active_board=B.board_to_str(active),
               violations_vs_original_kb=kb_eval(x, original)[0],
               eval_agree=int((n_viol == 0) == ok),
               solved=int(n_viol == 0 and ok),
               clues_total=B.n_clues(original),
               clues_preserved=sum(1 for r in range(4) for c in range(4)
                                   if original[r][c] and final[r][c] == original[r][c]),
               clues_relaxed=B.n_clues(original) - B.n_clues(active))
    for rule in RULES:
        row[f"viol_{rule}"] = by[rule]


def _execute(inst: Dict, method: str, seed: int, heuristic: Optional[str],
             repair_params: Optional[Dict] = None, verbose: bool = False):
    """Roda UMA configuração. Devolve (linha do CSV, resultado cru do reparo|None)."""
    kind = method.split("+")[0]
    with_repair = method.endswith("+maxsat")
    suite = "unsat" if inst["difficulty"] == "unsat" else "main"
    row = _blank_row(inst, suite, method, heuristic if with_repair else None, seed)
    board = inst["grid"]
    solver = make_solver(kind)
    raw = None
    t0 = time.perf_counter()
    try:
        if not with_repair:
            out = solver.solve([list(r) for r in board], seed=seed)
            row["elapsed_time"] = row["solver_time"] = time.perf_counter() - t0
            row["overhead_time"] = 0.0
            _fill_eval(row, board, board, out["x"])
            cls = classify_solver_result(out, row["residual_violations"])
            row.update(iterations=out["iters"], iterations_last_attempt=out["iters"],
                       solver_attempts=1, repairs=0, heuristic_invoked=0,
                       last_solver_classification=cls["classification"],
                       solver_stop_reason=out.get("stop_reason", ""),
                       status="solved" if row["solved"] else cls["classification"])
            if not row["solved"]:
                row["error"] = (f"{cls['classification']}: {row['residual_violations']} "
                                f"cláusulas violadas, stop={out.get('stop_reason')}")
        else:
            rp = dict(REPAIR_DEFAULTS, **(repair_params or {}))
            raw = repair(board, solver, heuristic=heuristic, seed=seed,
                         verbose=verbose, **rp)
            row["elapsed_time"] = time.perf_counter() - t0
            hist = raw["history"]
            ran = [h for h in hist if "solver_time_s" in h]
            row["solver_time"] = sum(h["solver_time_s"] for h in ran)
            row["overhead_time"] = row["elapsed_time"] - row["solver_time"]
            infos = [h.get("solver_info") or {} for h in ran]
            row["iterations"] = sum(i.get("iters", 0) for i in infos)
            row["iterations_last_attempt"] = infos[-1].get("iters", 0) if infos else 0
            row["solver_attempts"] = len(ran)
            row["repairs"] = raw["n_repairs"]
            row["heuristic_invoked"] = int(raw["n_repairs"] > 0)
            row["repair_status"] = raw["status"]
            last = next((h for h in reversed(hist) if h.get("x") is not None), None)
            if last is not None:
                _fill_eval(row, board, raw["relaxed_board"], last["x"])
                row["last_solver_classification"] = last["solver_result"]["classification"]
                row["solver_stop_reason"] = last["solver_result"].get("stop_reason") or ""
            else:
                row.update(solved=0, clues_total=B.n_clues(board),
                           active_board=B.board_to_str(raw["relaxed_board"]))
            if row["solved"]:
                row["status"] = "solved"
            elif raw["status"] == "solver_error":
                row["status"] = "error"
                err = raw["error"] or {}
                row["error"] = f"{err.get('type', '')}: {err.get('message', '')}"
            elif raw["n_repairs"] > 0:
                row["status"] = "failed_after_repair"
            else:
                row["status"] = raw["status"]
            if not row["solved"] and not row["error"]:
                row["error"] = raw["termination"]["reason"]
    except Exception as exc:                                   # registrado, nunca engolido
        row["elapsed_time"] = time.perf_counter() - t0
        row["status"] = "error"
        row["solved"] = 0
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["_traceback"] = traceback.format_exc()
    return row, raw


def run_one(inst: Dict, method: str, seed: int = 0, heuristic: str = "degree",
            **kw) -> Dict:
    """Interface pública: devolve a linha (dict) de uma execução."""
    return _execute(inst, method, seed, heuristic, **kw)[0]


def run_key(r: Dict) -> Tuple:
    return (r["suite"], r["instance_id"], r["method"], str(r["heuristic"]), str(r["seed"]))


# ---------------------------------------------------------------------------
# Ambiente e parâmetros
# ---------------------------------------------------------------------------
def environment() -> Dict:
    from importlib import metadata
    pk = {}
    for name in ("torch", "LTNtorch", "numpy", "scipy", "pandas", "pytest", "python-sat"):
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pk[name] = None
    cpu, mem = None, None
    try:
        with open("/proc/cpuinfo") as fh:
            cpu = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
    except Exception:
        cpu = platform.processor() or None
    try:
        with open("/proc/meminfo") as fh:
            mem = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("MemTotal"))
    except Exception:
        pass
    env = {"python": sys.version, "platform": platform.platform(),
           "machine": platform.machine(), "cpu_model": cpu, "cpu_count": os.cpu_count(),
           "mem_total": mem, "packages": pk,
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        import torch
        env["torch_threads"] = torch.get_num_threads()
        env["torch_cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        pass
    return env


def write_env(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "env.json").write_text(json.dumps(environment(), indent=1), encoding="utf-8")
    (out_dir / "params.json").write_text(
        json.dumps(default_params(), indent=1, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------
# Execução em lote
# ---------------------------------------------------------------------------
def build_tasks(suite: str, methods, heuristics, seeds, data_dir: Path,
                instances: Optional[Sequence[str]] = None, limit: Optional[int] = None):
    """Lista ordenada (suíte, instância, método, heurística, semente).

    Ordem: semente → instância → método, com ltn e lbm intercalados (mesmas
    condições de máquina para os dois). Na suíte insatisfatível só entram
    métodos com reparo (sem reparo não há o que avaliar).
    """
    tasks = []
    suites = ["main", "unsat"] if suite == "all" else [suite]
    for s in suites:
        path = data_dir / ("benchmark_main.csv" if s == "main" else "benchmark_unsat.csv")
        insts = B.load_benchmark(path)
        if instances:
            insts = [i for i in insts if i["instance_id"] in instances]
        if limit:
            insts = insts[:limit]
        ms = [m for m in methods if s == "main" or m.endswith("+maxsat")]
        for seed in seeds:
            for inst in insts:
                for m in ms:
                    for h in (heuristics if m.endswith("+maxsat") else [None]):
                        tasks.append((s, inst, m, h, seed))
    return tasks


def _read_done(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as fh:
        return {run_key(r) for r in csv.DictReader(fh)}


def warmup(methods) -> None:
    """Uma execução curta e DESCARTADA por solver (custo do 1º uso: imports, alocação).

    Não entra nos dados; evita que a primeira execução do LTN pague a
    inicialização do torch/LTNtorch.
    """
    g = B.str_to_board("1000004000300002")
    for kind in sorted({m.split("+")[0] for m in methods}):
        if kind == "ltn":
            from .solvers import LTNSolver
            LTNSolver(max_iter=20).solve(g, seed=0)
        else:
            from .solvers import LBMSolver
            LBMSolver(n_restarts=1, n_steps=500).solve(g, seed=0)


def run_batch(args) -> None:
    out_dir = Path(args.out_dir)
    data_dir = Path(args.data_dir)
    REPAIR_DEFAULTS.update(max_iter=args.repair_max_iter, time_limit_s=args.time_limit)
    write_env(out_dir)
    tasks = build_tasks(args.suite, args.methods, args.heuristics, args.seeds,
                        data_dir, args.instances, args.limit)
    if not args.no_warmup:
        warmup(args.methods)
    files = {"main": out_dir / "raw_main.csv", "unsat": out_dir / "raw_unsat.csv"}
    done = {s: (_read_done(p) if args.resume else set()) for s, p in files.items()}
    if not args.resume:
        for p in files.values():
            if p.exists():
                print(f"AVISO: {p} existe e será sobrescrito (use --resume para continuar).")
    handles, writers = {}, {}
    t_start = time.perf_counter()
    n_done = 0
    try:
        for idx, (s, inst, m, h, seed) in enumerate(tasks, 1):
            probe = {"suite": s, "instance_id": inst["instance_id"], "method": m,
                     "heuristic": h or "", "seed": str(seed)}
            if run_key(probe) in done[s]:
                continue
            if s not in handles:
                new = not (args.resume and files[s].exists())
                handles[s] = open(files[s], "w" if new else "a", newline="",
                                  encoding="utf-8")
                writers[s] = csv.DictWriter(handles[s], fieldnames=RUN_FIELDS,
                                            extrasaction="ignore", lineterminator="\n")
                if new:
                    writers[s].writeheader()
            row = run_one(inst, m, seed, h or "degree")
            if row.get("_traceback"):
                print(row["_traceback"], file=sys.stderr)
            writers[s].writerow(row)
            handles[s].flush()
            n_done += 1
            el = time.perf_counter() - t_start
            print(f"[{idx}/{len(tasks)}] {s} {inst['instance_id']} {m:11s} "
                  f"{h or '-':6s} seed={seed} -> {row['status']:<20s} "
                  f"{float(row['elapsed_time']):7.2f}s  (decorrido {el/60:.1f} min)",
                  flush=True)
    finally:
        for fh in handles.values():
            fh.close()
    total = time.perf_counter() - t_start
    print(f"\n{n_done} execuções novas em {total/60:.1f} min "
          f"(registrado em {out_dir}/run_log.txt)")
    with open(out_dir / "run_log.txt", "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} "
                 f"suite={args.suite} novas={n_done} tempo_s={total:.1f} "
                 f"repair={REPAIR_DEFAULTS} argv={sys.argv[1:]}\n")


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------
def _trace_table(info: Dict) -> str:
    """Tabela completa do trace interno de UMA execução do solver."""
    tr = info.get("trace") or []
    if not tr:
        return "(sem trace)"
    keys = [k for k in ("restart", "iter", "step", "tau", "loss", "sat", "R1", "R2",
                        "R3", "R4", "l_prefilled", "energy", "e_best", "n_viol")
            if k in tr[0]]
    out = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for h in tr:
        out.append("| " + " | ".join(
            f"{h[k]:.4g}" if isinstance(h.get(k), float) else str(h.get(k, ""))
            for k in keys) + " |")
    return "\n".join(out)


def interpret_row(row: Dict) -> List[str]:
    """Interpretação FACTUAL de uma execução, derivada só dos campos medidos.

    Não faz inferência causal: descreve o que a linha do CSV registra. A
    interpretação científica fica para docs/ANALISE.md, com os dados completos.
    """
    out = []
    viol = ", ".join(f"{r}={row[f'viol_{r}']}" for r in RULES)
    if row["solved"]:
        out.append("Solução VÁLIDA: o tabuleiro final tem 0 violações de R1–R5 da KB ativa "
                   "e passou na checagem direta (completo, linhas/colunas/blocos sem repetição, "
                   "pistas ativas respeitadas).")
    else:
        out.append(f"Execução SEM sucesso (status `{row['status']}`): "
                   f"{row['residual_violations']} cláusulas violadas ({viol}).")
    n_rel = int(row["clues_relaxed"] or 0)
    if n_rel == 0:
        out.append("Nenhuma pista foi relaxada: o tabuleiro ativo é igual ao original.")
    else:
        out.append(f"{n_rel} pista(s) relaxada(s); só são elegíveis pistas do núcleo de um "
                   "conflito PROVADO (R1–R4 + pistas insatisfatível). Pistas preservadas: "
                   f"{row['clues_preserved']}/{row['clues_total']}.")
    if int(row["repairs"] or 0) == 0 and int(row["solver_attempts"] or 0) > 1:
        out.append("Houve nova tentativa do solver SEM relaxamento: o efeito é de "
                   "reinício com outra semente, não de reparo simbólico.")
    if row["solved"] and int(row["violations_vs_original_kb"] or 0) > 0:
        out.append("A solução satisfaz o tabuleiro ATIVO, mas viola pistas do tabuleiro "
                   "original (consequência do relaxamento).")
    return out


def write_trace(inst: Dict, method: str, seed: int, heuristic: str, out_dir: Path,
                repair_params=None) -> Dict:
    """Re-executa uma configuração e grava JSON + Markdown completos do trace."""
    from .repair_trace import save_json, to_markdown
    row, raw = _execute(inst, method, seed, heuristic, repair_params)
    if raw is None:
        raise ValueError("traces exigem um método com MaxSAT (ex.: lbm+maxsat)")
    name = f"{inst['instance_id']}_{method.replace('+', '_')}_{heuristic}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({**raw, "csv_row": row}, out_dir / f"{name}.json")
    md = [f"# Trace {name}", "",
          f"Instância **{inst['instance_id']}** ({inst['difficulty']}, "
          f"{inst['n_clues']} pistas), método `{method}`, heurística `{heuristic}`, "
          f"semente {seed}.", "",
          "Execução REAL, re-executada pelo comando `traces` (compare a linha "
          "correspondente em `raw_*.csv`; tempos podem diferir levemente).", "",
          to_markdown(raw, title=name), "", "## Trace completo do solver por tentativa"]
    for h in raw["history"]:
        info = h.get("solver_info")
        if info:
            md += ["", f"### Tentativa {h['iter']} (semente do solver {h['solver_seed']})",
                   _trace_table(info)]
    md += ["", "## Reavaliação independente (KB + checagem direta)", "",
           f"* solved = **{row['solved']}**, violações residuais = "
           f"{row['residual_violations']} (por regra: "
           + ", ".join(f"{r}={row[f'viol_{r}']}" for r in RULES) + ")",
           f"* pistas preservadas {row['clues_preserved']}/{row['clues_total']}, "
           f"relaxadas {row['clues_relaxed']}, reparos {row['repairs']}",
           f"* tempo total {float(row['elapsed_time']):.3f} s "
           f"(solver {float(row['solver_time']):.3f} s, "
           f"tentativas {row['solver_attempts']})",
           "", "## Interpretação (factual, derivada dos campos medidos)", ""]
    md += [f"* {t}" for t in interpret_row(row)]
    (out_dir / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return row


def auto_cases(out_dir: Path) -> List[Tuple[str, str, str, int]]:
    """Escolhe casos representativos A PARTIR DOS DADOS REAIS (raw_*.csv).

    (instance_id, método, heurística, semente). Critérios, nesta ordem:
    (1)/(2) reparo COM relaxamento que resolve (suíte unsat) para LTN+MaxSAT e
    LBM+MaxSAT; (3) caso do benchmark principal que falhou ou exigiu nova
    tentativa, no nível mais difícil que tiver; (4) sucesso fácil/médio.
    Critério sem candidato é omitido (e o fato aparece na saída).
    """
    import pandas as pd
    p_un, p_mn = out_dir / "raw_unsat.csv", out_dir / "raw_main.csv"
    un = pd.read_csv(p_un) if p_un.exists() else None
    mn = pd.read_csv(p_mn) if p_mn.exists() else None
    cases: List[Tuple[str, str, str, int]] = []
    if un is not None:
        for m in ("ltn+maxsat", "lbm+maxsat"):
            c = un[(un.method == m) & (un.heuristic == "greedy") & (un.seed == 0)
                   & (un.solved == 1) & (un.repairs >= 1)]
            if len(c):
                cases.append((c.iloc[0].instance_id, m, "greedy", 0))
    if mn is not None:
        r = mn[mn.method.str.endswith("+maxsat") & (mn.heuristic == "degree") & (mn.seed == 0)]
        for lvl in ("hard", "medium", "easy"):
            c = r[(r.difficulty == lvl) & ((r.solved == 0) | (r.solver_attempts >= 2))]
            if len(c):
                cases.append((c.iloc[0].instance_id, c.iloc[0].method, "degree", 0))
                break
        for lvl in ("easy", "medium"):
            c = r[(r.difficulty == lvl) & (r.solved == 1)]
            if len(c):
                cases.append((c.iloc[0].instance_id, c.iloc[0].method, "degree", 0))
    out: List[Tuple[str, str, str, int]] = []
    for c in cases:
        if c not in out:
            out.append(c)
    # Complemento: o enunciado exige >= 3 rastros. Se os critérios acima não
    # bastarem, completa com casos determinísticos (instância difícil H01 e
    # insatisfatória U01) para os dois solvers; a escolha é registrada no nome.
    for iid, m, h in (("H01", "ltn+maxsat", "degree"), ("H01", "lbm+maxsat", "degree"),
                      ("U01", "ltn+maxsat", "greedy"), ("U01", "lbm+maxsat", "greedy")):
        if len(out) >= 3:
            break
        if (iid, m, h, 0) not in out:
            out.append((iid, m, h, 0))
    return out


def find_instance(iid: str, data_dir: Path) -> Dict:
    for f in ("benchmark_main.csv", "benchmark_unsat.csv"):
        for r in B.load_benchmark(data_dir / f):
            if r["instance_id"] == iid:
                return r
    raise KeyError(iid)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("env", "run", "summarize", "verify", "traces"):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", default="results")
        p.add_argument("--data-dir", default="data")
        if name == "run":
            p.add_argument("--suite", choices=["main", "unsat", "all"], default="all")
            p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
            p.add_argument("--heuristics", nargs="+", default=list(HEURISTICS),
                           choices=list(HEURISTICS))
            p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
            p.add_argument("--instances", nargs="+")
            p.add_argument("--limit", type=int, help="só as N primeiras instâncias (teste rápido)")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--no-warmup", action="store_true")
            p.add_argument("--repair-max-iter", type=int, default=REPAIR_DEFAULTS["max_iter"])
            p.add_argument("--time-limit", type=float, default=REPAIR_DEFAULTS["time_limit_s"])
        if name == "traces":
            p.add_argument("--auto", action="store_true")
            p.add_argument("--case", action="append", default=[],
                           help="ID:método:heurística:semente (ex.: M03:lbm+maxsat:degree:0)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.cmd == "env":
        write_env(out_dir)
        print(json.dumps(environment(), indent=1))
    elif args.cmd == "run":
        run_batch(args)
    elif args.cmd == "summarize":
        from . import analysis
        analysis.write_all(out_dir)
    elif args.cmd == "verify":
        from . import analysis
        sys.exit(0 if analysis.verify(out_dir, Path(args.data_dir)) else 1)
    elif args.cmd == "traces":
        cases = [tuple(c.split(":")) for c in args.case]
        cases = [(i, m, h, int(s)) for i, m, h, s in cases]
        if args.auto:
            cases += auto_cases(out_dir)
        if not cases:
            print("nenhum caso (use --auto com dados em results/ ou --case ...)")
            sys.exit(1)
        for iid, m, h, s in cases:
            row = write_trace(find_instance(iid, Path(args.data_dir)), m, s, h,
                              out_dir / "traces")
            print(f"trace {iid} {m} {h} s={s}: {row['status']} "
                  f"reparos={row['repairs']} t={float(row['elapsed_time']):.2f}s")


if __name__ == "__main__":
    main()
