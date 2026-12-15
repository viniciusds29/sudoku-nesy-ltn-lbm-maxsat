"""Gravação dos traces do reparo: JSON (completo) e Markdown (legível).

O trace permite reconstruir cada decisão: o que o solver devolveu e como foi
classificado, quais cláusulas foram violadas (por regra), qual a evidência
lógica sobre as pistas, quem era elegível, o que foi escolhido e por quê, e por
que o laço continuou ou parou.
"""
from __future__ import annotations

import json
from pathlib import Path


def save_json(result: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, ensure_ascii=False, indent=1),
                          encoding="utf-8")


def _grid(board) -> str:
    rows = [" ".join(str(v) if v else "." for v in row) for row in board]
    return "```\n" + "\n".join(rows) + "\n```"


def _solver_trace(info: dict, last: int = 5) -> str:
    """Últimas amostras do trace interno (o JSON guarda todas)."""
    lines = []
    for h in info.get("trace", [])[-last:]:
        lines.append("  ".join(
            f"{k}={h[k]:.4g}" if isinstance(h[k], float) else f"{k}={h[k]}"
            for k in ("restart", "iter", "step", "tau", "loss", "sat",
                      "energy", "n_viol") if k in h))
    return "```\n" + "\n".join(lines) + "\n```" if lines else "(sem trace)"


def _cells(cells) -> str:
    return "{" + ", ".join(f"({c[0]},{c[1]})" for c in cells) + "}"


def to_markdown(result: dict, title: str = "Execução") -> str:
    out = [f"## {title}: {result['solver']} + {result['heuristic']} "
           f"(semente {result['seed']})", "", "Tabuleiro inicial:",
           _grid(result["original_board"])]
    for h in result["history"]:
        out += ["", f"### Iteração {h['iter']}", "Tabuleiro recebido:",
                _grid(h["board"])]
        if "error" in h:
            out.append(f"Erro do solver: {h['error']['type']}: {h['error']['message']}")
            out.append(f"\nDecisão: {h['decision']['reason']}")
            continue
        sr = h["solver_result"]
        out.append(f"Resultado do solver: `{sr['classification']}` "
                   f"(afirma converged={sr['claimed_converged']}, "
                   f"status={sr['solver_status']}, parada={sr['stop_reason']}; "
                   f"violações reavaliadas={sr['reevaluated_n_viol']}, "
                   f"reportadas pelo solver={sr['solver_n_viol']})")
        if h.get("solver_info"):
            out += ["Trace do solver (final):", _solver_trace(h["solver_info"])]
        if h.get("candidate"):
            out += ["Candidato:", _grid(h["candidate"]),
                    f"Violações: {h['n_viol']} (hard {h['n_hard']}, soft "
                    f"{h['n_soft']}) {h['violations_by_rule']}"]
        ev = h.get("conflict_evidence")
        if ev:
            if ev["clues_consistent"]:
                out.append("Evidência sobre as pistas: **consistentes** — "
                           + ev["explanation"])
            else:
                out.append(f"Evidência sobre as pistas: **conflito provado** "
                           f"({ev['method']}) — núcleo minimal "
                           f"{_cells(ev['core'])}")
        if h.get("scores"):
            out += ["", "Pistas elegíveis (núcleo do conflito):",
                    "| pista | grau | pontuação |", "|---|---|---|"]
            out += [f"| {tuple(s['cell'])} | {s['degree']} | {s['score']:.3g} |"
                    for s in h["scores"]]
        if h.get("selection"):
            out.append(f"\nSeleção: {h['selection']['reason']}")
        for clue in h["removed_clues"]:
            out.append(f"Pista relaxada: {tuple(clue['cell'])} = {clue['value']} "
                       f"— justificativa: {clue['justification']['type']} "
                       f"({clue['justification']['method']})")
        if "n_viol_after_repair" in h:
            out.append(f"Violações antes → depois do reparo: {h['n_viol_before_repair']}"
                       f" → {h['n_viol_after_repair']}")
        out.append(f"\nDecisão: **{h['decision']['action']}** — {h['decision']['reason']}")
        out.append(f"Estado: `{h['status']}`")
    term = result["termination"]
    out += ["", f"**Final:** `{result['status']}`, reparos: {result['n_repairs']}, "
                f"pistas preservadas: {result['clues_preserved']}/{result['clues_total']}",
            f"Motivo: {term['reason']}",
            f"Pistas originais provadamente inconsistentes: "
            f"{term['original_clues_proven_inconsistent']}"]
    if result["solved"]:
        out.append(_grid(result["board"]))
    return "\n".join(out) + "\n"
