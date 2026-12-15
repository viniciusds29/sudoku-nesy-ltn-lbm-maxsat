# Extensão Sudoku 9×9 (bônus)

Extensão **separada** do sistema principal 4×4 (a entrega obrigatória, em `sudoku/`). Código, testes e
resultados são independentes: nada aqui entra nas 936 execuções oficiais nem nas tabelas do `README.md` e do
`docs/ANALISE.md` do projeto principal. Usa apenas a biblioteca padrão do Python (3.12.3 no desenvolvimento).

## O que foi implementado

| Módulo | Conteúdo |
|---|---|
| `kb.py` | KB proposicional em CNF: 729 variáveis `x[r,c,k]`; R1 (célula), R2 (linha), R3 (coluna), R4 (bloco 3×3), cada uma com 81 grupos "exatamente um" (1 cláusula "pelo menos um" + 36 "no máximo um") = 2997 cláusulas por regra, **11 988** na base; R5 = uma unitária por pista. Exportação DIMACS, contagem de cláusulas violadas, leitura/validação de tabuleiros (81 caracteres). Pistas contraditórias não são rejeitadas. |
| `verify.py` | Verificação **independente** (não importa `kb`): violações por regra, pistas contraditas, conflitos diretos entre pistas, `is_valid_solution`. O sucesso é sempre decidido aqui. |
| `exact.py` | Solver simbólico exato (bitmasks + MRV): contagem/obtenção de soluções, unicidade, diagnóstico de consistência das pistas e núcleo minimal de conflito (par direto, ou eliminação sucessiva), com limite opcional de nós. |
| `lbm.py` | LBM 9×9: `E(x) = λ·(nº de cláusulas violadas)`, recozimento simulado com aceitação de Metropolis-Hastings (não é Gibbs), reinícios. Ver "Diferença em relação ao 4×4". |
| `repair.py` | Reparo de pistas inspirado em MaxSAT com `degree`, `random` e `greedy`, backends `exact` e `lbm`. Mesma política do 4×4: só relaxa pista com conflito **provado**; falha do solver com pistas consistentes apenas reexecuta com outra semente. |
| `examples.py` | Exemplos: `classico` (30 pistas, solução única), `classico_solucao` (grade completa), `conflito_linha` (dois 5 na linha 1) e `conflito_sutil` (sem duplicatas diretas, mas a célula (1,1) fica sem candidato). |
| `experiment.py` | Experimento complementar (abaixo). |
| `tests/` | 39 testes (`unittest`). |

**Não há versão LTN do 9×9.** O LTN depende de torch/LTNtorch, indisponíveis no ambiente em que a extensão foi
construída e validada, e uma versão não testada não seria entregue como concluída.

## Diferença em relação ao 4×4

No 4×4 o LBM opera sobre os 64 bits livres. No 9×9 essa cadeia não é viável em tempo razoável, então
`lbm.py` restringe a cadeia a um **subespaço**: cada linha é uma permutação de 1..9 que contém as pistas fixas, e o
movimento troca os valores de duas células livres da mesma linha (proposta simétrica, logo a aceitação de
Metropolis-Hastings é válida nesse subespaço). R1, R2 e R5 valem por construção; a energia reduz-se às cláusulas de
R3 e R4, e os testes conferem que ela coincide com a contagem direta de cláusulas violadas da KB. Se as pistas
repetem valor numa linha, o LBM devolve `infeasible_rows` sem buscar (o reparo então diagnostica o conflito).
Como no 4×4, o LBM não tem unidades ocultas nem pesos aprendidos.

O reparo **não** é um solver MaxSAT exato e, como no 4×4, difere da Figura 1 do enunciado (relaxa pistas, não
reseta células de cláusulas violadas). A heurística `degree` escolhe a pista do núcleo com mais pistas do núcleo na
mesma linha/coluna/bloco; `greedy` prefere uma pista cuja remoção torna o tabuleiro satisfatível; `random` sorteia.

## Execução

A partir da raiz do repositório:

```bash
python -m sudoku_9x9 kb                                              # contagem de cláusulas
python -m sudoku_9x9 solve --example classico --method exact         # solver exato
python -m sudoku_9x9 solve --example classico --method lbm --seed 1  # LBM
python -m sudoku_9x9 repair --example conflito_linha --solver exact --heuristic greedy
python -m sudoku_9x9 solve --board 530070000600195000098000060800060003400803001700020006060000280000419005000080079
python -m sudoku_9x9.experiment                                      # experimento complementar (~2 min)
python -m unittest discover -s sudoku_9x9/tests -t .                 # testes (também: python -m pytest sudoku_9x9/tests)
```

Os testes cobrem: contagem de cláusulas e variáveis, bijeção de `var_index`, DIMACS, validação de entradas, solução
conhecida contra a KB e contra `verify`, tabuleiros e pistas inválidos, unicidade, núcleos minimais (inclusive o caso
sem duplicatas diretas, com minimalidade verificada), igualdade entre energia do LBM e cláusulas violadas, determinismo
por semente, pistas fixas, reparo com as três heurísticas, política de não relaxar pistas consistentes e a CLI.

## Experimento complementar (`sudoku_9x9/results/`)

Gerado por `python -m sudoku_9x9.experiment` (semente de geração 20261214). Quatro puzzles de solução única (o exemplo
clássico e três gerados com 45, 36 e 30 pistas por transformações da grade clássica que preservam as regras) e
versões inconsistentes obtidas trocando o valor de uma pista. **Amostras pequenas; resultados descritivos, sem teste
estatístico, em uma máquina e versões específicas.** Os tempos variam entre execuções.

LBM (5 sementes por puzzle, 5 reinícios × 400 000 passos; sucesso = `verify`): 19 de 20 execuções resolvidas; todas as
soluções coincidem com a de referência (solução única). A única falha foi o puzzle de 36 pistas com a semente 2
(energia final 4, isto é, 4 cláusulas violadas). Detalhe por puzzle em `lbm_runs.csv`.

Reparo com backend exato, 4 variantes inconsistentes × 3 heurísticas × 3 sementes = 36 execuções, `max_rounds = 6` e
limite de 300 000 nós por chamada exata:

| Heurística | Resolvidas / execuções | Pistas preservadas (média) |
|---|---|---|
| `greedy` | 12 / 12 | 34,25 de 35,25 |
| `random` | 7 / 12 | 34,08 de 35,25 |
| `degree` | 6 / 12 | 33,00 de 35,25 |

As não resolvidas esgotaram as 6 rodadas: com `degree` e `random`, a pista escolhida do núcleo nem sempre desfaz o
conflito, e em uma variante o limite de nós do solver exato foi atingido depois do primeiro relaxamento (diagnóstico
"desconhecido", nenhuma pista relaxada nas rodadas seguintes). Isso descreve esta amostra e estes limites, e não
estabelece a superioridade geral de uma heurística. Não foi testado o reparo com o backend LBM em puzzles grandes.

## Limitações

* Sem LTN. O LBM usa o subespaço de permutações por linha (acima) e é estocástico: não garante convergência.
* A KB é gerada e conferida por contagem e por avaliação direta de cláusulas; não foi alimentada a um solver SAT
  externo nesta validação (PySAT indisponível no ambiente). O arquivo DIMACS pode ser gerado com `kb.write_cnf`.
* O solver exato é uma busca com propagação por bitmasks, não um solver CDCL; tabuleiros muito difíceis e o
  diagnóstico de núcleos podem exigir o limite de nós (`BudgetExceeded`).
* Experimento pequeno e complementar; não há benchmark 9×9 padronizado nem comparação com o 4×4.
