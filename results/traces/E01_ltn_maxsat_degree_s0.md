# Trace E01_ltn_maxsat_degree_s0

Instância **E01** (easy, 5 pistas), método `ltn+maxsat`, heurística `degree`, semente 0.

Execução REAL, re-executada pelo comando `traces` (compare a linha correspondente em `raw_*.csv`; tempos podem diferir levemente).

## E01_ltn_maxsat_degree_s0: ltn + degree (semente 0)

Tabuleiro inicial:
```
. . . 2
1 . . .
2 . . 4
. 3 . .
```

### Iteração 0
Tabuleiro recebido:
```
. . . 2
1 . . .
2 . . 4
. 3 . .
```
Resultado do solver: `valid_solution` (afirma converged=True, status=converged, parada=solved; violações reavaliadas=0, reportadas pelo solver=0)
Trace do solver (final):
```
iter=50  loss=1.596  sat=0.3971  n_viol=0
```
Candidato:
```
3 4 1 2
1 2 4 3
2 1 3 4
4 3 2 1
```
Violações: 0 (hard 0, soft 0) {}

Decisão: **stop** — candidato reavaliado com 0 violações em R1–R5
Estado: `solved`

**Final:** `solved`, reparos: 0, pistas preservadas: 5/5
Motivo: candidato reavaliado com 0 violações em R1–R5
Pistas originais provadamente inconsistentes: False
```
3 4 1 2
1 2 4 3
2 1 3 4
4 3 2 1
```


## Trace completo do solver por tentativa

### Tentativa 0 (semente do solver 0)
| iter | loss | sat | R1 | R2 | R3 | R4 | l_prefilled | n_viol |
|---|---|---|---|---|---|---|---|---|
| 50 | 1.596 | 0.3971 | 0.3968 | 0.3969 | 0.3972 | 0.3974 | 0.09928 | 0 |

## Reavaliação independente (KB + checagem direta)

* solved = **1**, violações residuais = 0 (por regra: R1=0, R2=0, R3=0, R4=0, R5=0)
* pistas preservadas 5/5, relaxadas 0, reparos 0
* tempo total 0.361 s (solver 0.360 s, tentativas 1)

## Interpretação (factual, derivada dos campos medidos)

* Solução VÁLIDA: o tabuleiro final tem 0 violações de R1–R5 da KB ativa e passou na checagem direta (completo, linhas/colunas/blocos sem repetição, pistas ativas respeitadas).
* Nenhuma pista foi relaxada: o tabuleiro ativo é igual ao original.
