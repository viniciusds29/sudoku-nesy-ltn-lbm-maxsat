# Reparo inspirado em MaxSAT

## Hard × soft
- Hard: as 448 cláusulas R1–R4. Nunca são removidas nem repesadas.
- Soft: cada pista R5. Relaxar = zerar a célula no tabuleiro; a KB é reconstruída com `build_kb`.
- O laço é uma **heurística**, não um MaxSAT exato: não garante o máximo de pistas preservadas.
  O ótimo é calculado só para auditoria (força bruta em `scripts/run_maxsat.py`;
  RC2 com R1–R4 hard nos testes).

## Princípio
**Falha do solver não é inconsistência das pistas.** Um solver pode não achar solução por otimização
difícil, inicialização ruim, limite de iterações ou instabilidade numérica. Por isso o laço separa:

| Pergunta | Quem responde |
|---|---|
| O candidato é solução? | reavaliação do próprio laço sobre `x` (0 violações em R1–R5); o `converged` do solver é só uma afirmação |
| Como o solver terminou? | `classify_solver_result` + `solver_status` dos adaptadores |
| As **pistas** são inconsistentes? | `consistency.diagnose`: R1–R4 + pistas é satisfatível? Independente do solver |

Uma pista só é relaxada se `diagnose` provar conflito, e só entre as pistas de um **núcleo minimal**
(MUS: insatisfatível, e satisfatível ao retirar qualquer pista dele). A prova é verificável:
o teste D confere cada núcleo por força bruta. `consistency.py` é só diagnóstico: devolve veredito e núcleo,
nunca uma solução do Sudoku (quem resolve continua sendo o LTN ou o LBM).

## Resultado de uma execução do solver (`solver_result.classification`)
| Valor | Significado |
|---|---|
| `valid_solution` | 0 violações reavaliadas (mesmo que o solver não afirme `converged`) |
| `invalid_solution` | o solver afirma `converged=True`, mas o candidato viola a KB |
| `iteration_limit` | orçamento interno esgotado sem solução (LTN: `max_iter`; LBM: todos os reinícios em `max_steps`) |
| `timeout` | o solver levantou `TimeoutError` ou reportou `timeout` |
| `not_converged` | sem solução e sem motivo específico |
| `error` | exceção (traceback no trace) |

## Decisão a cada execução não resolvida
1. **Pistas consistentes** → falha de inferência. **Nada é relaxado.** Tenta de novo com outra semente.
   Se o mesmo candidato falho se repete `stall_patience` vezes (padrão 2) no mesmo tabuleiro → `no_progress`.
2. **Conflito provado** → elegíveis = pistas do núcleo. A heurística escolhe `min(k_reset, |núcleo|−1)` delas
   (relaxar o núcleo inteiro nunca é necessário). Cada pista removida guarda a `justification`
   (tipo, método, núcleo, explicação). Na última execução disponível não se relaxa (não haveria como re-resolver).

## Status final (`result["status"]`, `result["termination"]["reason"]`)
| Status | Quando |
|---|---|
| `solved` | candidato reavaliado com 0 violações |
| `inference_failure` | `max_iter` esgotado, pistas consistentes: o **solver** falhou; nenhuma pista relaxada sem prova |
| `no_progress` | mesmo resultado falho repetido no mesmo tabuleiro; novas tentativas seriam inúteis |
| `max_iter` | `max_iter` esgotado com conflito provado ainda sem reparo (sem execução restante) |
| `no_eligible_clues` | conflito provado mas núcleo vazio — impasse defensivo; não prova que o Sudoku é impossível |
| `repair_impossible` | conflito provado, mas `max_repairs` atingido ou heurística sem seleção |
| `solver_error` | exceção do solver (traceback no trace); nenhuma pista relaxada por isso |
| `timeout` | `time_limit_s` esgotado entre execuções (não interrompe uma execução em curso) |

Só `termination.original_clues_proven_inconsistent` afirma algo sobre o Sudoku original, e vem de prova lógica.

## Heurísticas (inalteradas na lógica; recebem `eligible`)
| Nome | Escolha | Empate |
|---|---|---|
| degree | pista em mais cláusulas violadas do candidato | RNG semeado |
| random | uniforme entre as elegíveis (baseline) | — |
| greedy | menor nº de violações após o reset simulado | maior grau, depois RNG |

Sem `eligible` elas mantêm o comportamento original (pistas que ocorrem em cláusulas violadas).
Simulação do greedy: remove a unitária da pista, mantém o resto de x e dá à célula liberada o melhor
conteúdo (o atual ou um dos 4 valores). Não chama o solver. `random` é reproduzível pela `seed`.

## Trace (por iteração, em `history`)
`solver_result` (classificação, `converged` afirmado, violações reavaliadas × reportadas) ·
`violations` + `violations_by_rule` (R1–R5, hard/soft) · `conflict_evidence` (consistente? núcleo, método) ·
`scores` (elegíveis com grau e pontuação) · `selection` (elegíveis, selecionadas, motivo) ·
`removed_clues` (com `justification`) · `n_viol_before_repair` / `n_viol_after_repair` ·
`decision` (`relax` | `retry` | `stop` + motivo) · `status`.

## Laço
`max_iter` = máximo de execuções do solver. Semente da iteração i: `seed + i*1000003`.
`clues_preserved` conta as pistas originais satisfeitas pela solução, mesmo se relaxadas.

## Uso
```bash
python scripts/run_maxsat.py --solver lbm --heuristic greedy --rows 3 5 --out results/traces
python scripts/run_maxsat.py --matrix --seeds 0 1 2     # lento com LTN
pytest tests/test_maxsat.py tests/test_maxsat_regression.py tests/test_consistency.py
```
