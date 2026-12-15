# Trace U01_ltn_maxsat_greedy_s0

Instância **U01** (unsat, 7 pistas), método `ltn+maxsat`, heurística `greedy`, semente 0.

Execução REAL, re-executada pelo comando `traces` (compare a linha correspondente em `raw_*.csv`; tempos podem diferir levemente).

## U01_ltn_maxsat_greedy_s0: ltn + greedy (semente 0)

Tabuleiro inicial:
```
2 . . .
2 . 1 3
. 1 . 2
. . 4 .
```

### Iteração 0
Tabuleiro recebido:
```
2 . . .
2 . 1 3
. 1 . 2
. . 4 .
```
Resultado do solver: `iteration_limit` (afirma converged=False, status=iteration_limit, parada=max_iter; violações reavaliadas=6, reportadas pelo solver=6)
Trace do solver (final):
```
iter=1800  loss=0.5281  sat=0.4763  n_viol=6
iter=1850  loss=0.5278  sat=0.4763  n_viol=6
iter=1900  loss=0.5276  sat=0.4763  n_viol=6
iter=1950  loss=0.5274  sat=0.4763  n_viol=6
iter=2000  loss=0.5272  sat=0.4763  n_viol=6
```
Candidato:
```
2 3 2 4
2 4 1 3
4 1 3 2
3 2 4 1
```
Violações: 6 (hard 6, soft 0) {'R2': 2, 'R3': 2, 'R4': 2}
Evidência sobre as pistas: **conflito provado** (unit_propagation) — núcleo minimal {(1,1), (2,3), (3,4)}

Pistas elegíveis (núcleo do conflito):
| pista | grau | pontuação |
|---|---|---|
| (1, 1) | 6 | 0 |
| (2, 3) | 0 | 6 |
| (3, 4) | 0 | 6 |

Seleção: heurística 'greedy' escolheu 1 pista(s) do núcleo de conflito provado [(1, 1), (2, 3), (3, 4)]; pistas fora do núcleo não são elegíveis
Pista relaxada: (1, 1) = 2 — justificativa: proven_conflict (unit_propagation)
Violações antes → depois do reparo: 6 → 0

Decisão: **relax** — relaxadas [[1, 1]] por conflito provado (núcleo minimal de pistas conflitantes {(1,1)=2, (2,3)=1, (3,4)=2}: R1–R4 + estas pistas é insatisfatível (refutação por unit_propagation).)
Estado: `repaired`

### Iteração 1
Tabuleiro recebido:
```
. . . .
2 . 1 3
. 1 . 2
. . 4 .
```
Resultado do solver: `valid_solution` (afirma converged=True, status=converged, parada=solved; violações reavaliadas=0, reportadas pelo solver=0)
Trace do solver (final):
```
iter=40  loss=2.334  sat=0.397  n_viol=0
```
Candidato:
```
1 3 2 4
2 4 1 3
4 1 3 2
3 2 4 1
```
Violações: 0 (hard 0, soft 0) {}

Decisão: **stop** — candidato reavaliado com 0 violações em R1–R5
Estado: `solved`

**Final:** `solved`, reparos: 1, pistas preservadas: 6/7
Motivo: candidato reavaliado com 0 violações em R1–R5
Pistas originais provadamente inconsistentes: True
```
1 3 2 4
2 4 1 3
4 1 3 2
3 2 4 1
```


## Trace completo do solver por tentativa

### Tentativa 0 (semente do solver 0)
| iter | loss | sat | R1 | R2 | R3 | R4 | l_prefilled | n_viol |
|---|---|---|---|---|---|---|---|---|
| 50 | 1.852 | 0.3956 | 0.3965 | 0.3968 | 0.3946 | 0.3948 | 0.1248 | 6 |
| 100 | 1.027 | 0.4037 | 0.4063 | 0.4046 | 0.4013 | 0.4029 | 0.04304 | 6 |
| 150 | 0.7825 | 0.4569 | 0.4554 | 0.4555 | 0.4581 | 0.4586 | 0.02394 | 6 |
| 200 | 0.6876 | 0.4687 | 0.4674 | 0.4673 | 0.4702 | 0.4703 | 0.01563 | 6 |
| 250 | 0.6405 | 0.4712 | 0.4699 | 0.4699 | 0.4724 | 0.4725 | 0.01117 | 6 |
| 300 | 0.6122 | 0.4724 | 0.4713 | 0.4713 | 0.4735 | 0.4736 | 0.008458 | 6 |
| 350 | 0.5935 | 0.4731 | 0.4722 | 0.4721 | 0.4742 | 0.4743 | 0.006669 | 6 |
| 400 | 0.5805 | 0.4737 | 0.4728 | 0.4728 | 0.4747 | 0.4747 | 0.005419 | 6 |
| 450 | 0.571 | 0.4741 | 0.4732 | 0.4732 | 0.475 | 0.475 | 0.004505 | 6 |
| 500 | 0.5638 | 0.4744 | 0.4736 | 0.4736 | 0.4752 | 0.4753 | 0.003814 | 6 |
| 550 | 0.5581 | 0.4746 | 0.4739 | 0.4739 | 0.4754 | 0.4755 | 0.003277 | 6 |
| 600 | 0.5537 | 0.4748 | 0.4742 | 0.4741 | 0.4756 | 0.4756 | 0.002851 | 6 |
| 650 | 0.55 | 0.475 | 0.4744 | 0.4744 | 0.4757 | 0.4758 | 0.002505 | 6 |
| 700 | 0.5471 | 0.4751 | 0.4745 | 0.4745 | 0.4758 | 0.4759 | 0.002221 | 6 |
| 750 | 0.5446 | 0.4753 | 0.4747 | 0.4747 | 0.4759 | 0.476 | 0.001984 | 6 |
| 800 | 0.5425 | 0.4754 | 0.4748 | 0.4748 | 0.476 | 0.476 | 0.001784 | 6 |
| 850 | 0.5407 | 0.4755 | 0.4749 | 0.4749 | 0.4761 | 0.4761 | 0.001613 | 6 |
| 900 | 0.5391 | 0.4756 | 0.4751 | 0.4751 | 0.4761 | 0.4762 | 0.001467 | 6 |
| 950 | 0.5378 | 0.4756 | 0.4752 | 0.4751 | 0.4762 | 0.4762 | 0.001339 | 6 |
| 1000 | 0.5366 | 0.4757 | 0.4752 | 0.4752 | 0.4762 | 0.4763 | 0.001228 | 6 |
| 1050 | 0.5356 | 0.4758 | 0.4753 | 0.4753 | 0.4763 | 0.4763 | 0.00113 | 6 |
| 1100 | 0.5346 | 0.4758 | 0.4754 | 0.4754 | 0.4763 | 0.4763 | 0.001044 | 6 |
| 1150 | 0.5338 | 0.4759 | 0.4755 | 0.4754 | 0.4763 | 0.4764 | 0.0009668 | 6 |
| 1200 | 0.5331 | 0.4759 | 0.4755 | 0.4755 | 0.4764 | 0.4764 | 0.0008981 | 6 |
| 1250 | 0.5324 | 0.4759 | 0.4756 | 0.4756 | 0.4764 | 0.4764 | 0.0008363 | 6 |
| 1300 | 0.5318 | 0.476 | 0.4756 | 0.4756 | 0.4764 | 0.4765 | 0.0007806 | 6 |
| 1350 | 0.5313 | 0.476 | 0.4757 | 0.4757 | 0.4764 | 0.4765 | 0.0007303 | 6 |
| 1400 | 0.5308 | 0.4761 | 0.4757 | 0.4757 | 0.4765 | 0.4765 | 0.0006845 | 6 |
| 1450 | 0.5303 | 0.4761 | 0.4758 | 0.4758 | 0.4765 | 0.4765 | 0.0006428 | 6 |
| 1500 | 0.5299 | 0.4761 | 0.4758 | 0.4758 | 0.4765 | 0.4766 | 0.0006047 | 6 |
| 1550 | 0.5296 | 0.4761 | 0.4758 | 0.4758 | 0.4765 | 0.4766 | 0.0005698 | 6 |
| 1600 | 0.5292 | 0.4762 | 0.4759 | 0.4759 | 0.4765 | 0.4766 | 0.0005377 | 6 |
| 1650 | 0.5289 | 0.4762 | 0.4759 | 0.4759 | 0.4766 | 0.4766 | 0.0005081 | 6 |
| 1700 | 0.5286 | 0.4762 | 0.4759 | 0.4759 | 0.4766 | 0.4766 | 0.0004808 | 6 |
| 1750 | 0.5283 | 0.4762 | 0.476 | 0.476 | 0.4766 | 0.4766 | 0.0004556 | 6 |
| 1800 | 0.5281 | 0.4763 | 0.476 | 0.476 | 0.4766 | 0.4766 | 0.0004321 | 6 |
| 1850 | 0.5278 | 0.4763 | 0.476 | 0.476 | 0.4766 | 0.4767 | 0.0004104 | 6 |
| 1900 | 0.5276 | 0.4763 | 0.476 | 0.476 | 0.4766 | 0.4767 | 0.0003901 | 6 |
| 1950 | 0.5274 | 0.4763 | 0.4761 | 0.4761 | 0.4766 | 0.4767 | 0.0003712 | 6 |
| 2000 | 0.5272 | 0.4763 | 0.4761 | 0.4761 | 0.4766 | 0.4767 | 0.0003535 | 6 |

### Tentativa 1 (semente do solver 1000003)
| iter | loss | sat | R1 | R2 | R3 | R4 | l_prefilled | n_viol |
|---|---|---|---|---|---|---|---|---|
| 40 | 2.334 | 0.397 | 0.3969 | 0.3972 | 0.3968 | 0.3971 | 0.1731 | 0 |

## Reavaliação independente (KB + checagem direta)

* solved = **1**, violações residuais = 0 (por regra: R1=0, R2=0, R3=0, R4=0, R5=0)
* pistas preservadas 6/7, relaxadas 1, reparos 1
* tempo total 17.287 s (solver 17.283 s, tentativas 2)

## Interpretação (factual, derivada dos campos medidos)

* Solução VÁLIDA: o tabuleiro final tem 0 violações de R1–R5 da KB ativa e passou na checagem direta (completo, linhas/colunas/blocos sem repetição, pistas ativas respeitadas).
* 1 pista(s) relaxada(s); só são elegíveis pistas do núcleo de um conflito PROVADO (R1–R4 + pistas insatisfatível). Pistas preservadas: 6/7.
* A solução satisfaz o tabuleiro ATIVO, mas viola pistas do tabuleiro original (consequência do relaxamento).
