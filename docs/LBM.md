# LBM — energia lógica, Simulated Annealing e caráter generativo

Implementação: `sudoku/lbm_solver.py`. Testes: `tests/test_lbm.py`.
Experimentos de validação: `scripts/validate_lbm.py` (não é o benchmark final).

## 1. Variáveis e estado

`x ∈ {0,1}^64`, com `x[v]` = valor de `x_{r,c,k}` e `v = var_index(r,c,k) − 1`
(`v = 4·cell + (k−1)`, `cell = 4(r−1) + (c−1)`). É a mesma numeração DIMACS da KB. **Todo** `x ∈ {0,1}^64` é um estado do modelo, inclusive os que violam R1
(célula vazia ou com dois valores): é o que deixa a energia "enxergar" violações.

## 2. Energia

### 2.1 Penalidade de uma cláusula

Do enunciado (seção 5):

    φ_i(x) = Π_{ℓ ∈ C_i} (1 − val_x(ℓ)),   val_x(x_v) = x_v,  val_x(¬x_v) = 1 − x_v.

**Auditoria da semântica CNF.** Uma cláusula é satisfeita sse *algum* literal é
verdadeiro. No produto, um único literal com `val = 1` zera `φ_i`; e `φ_i = 1` sse
*todos* os literais são falsos. Logo, para `x` binário:

    φ_i(x) = 1  se C_i é violada,      φ_i(x) = 0  se C_i é satisfeita.

A fórmula do enunciado **está correta** para CNF e não foi alterada. A forma
"soma das falsidades dos literais", `Σ_ℓ (1 − val(ℓ))`, *não* seria correta
(penalizaria uma cláusula satisfeita por um só literal) e **não** é a do PDF nem a do
código. O teste `test_clause_penalty_truth_table_is_violation_indicator` verifica a
tabela-verdade; `test_satisfied_clause_with_false_literals_has_zero_penalty` fixa o
contraexemplo da soma; uma mutação do código para a soma é pega por 17 testes.
Para `x` fracionário (não usado no SA) `φ_i` é o produto multilinear.

### 2.2 Energia total, pistas e validade — conceitos separados

| conceito | definição | código |
|---|---|---|
| penalidade de cláusula | `φ_i(x)` | `clause_penalties`, `clause_violation` |
| energia das regras | `λ · Σ_{i∈R1..R4} φ_i` | `energy_rules` |
| energia das pistas | `λ_clue · Σ_{i∈R5} φ_i` (padrão `λ_clue = λ`) | `energy_clues` |
| energia total | `E(x) = Σ_i w_i φ_i(x)` | `energy` |
| validade lógica | `#cláusulas violadas = 0` (R1–R5) | `is_solution`, `n_violations` |

Com `w_i = λ`, `E(x) = λ · #violadas`, e a distribuição é
`p(x) ∝ exp(−E(x))` (temperatura 1); o amostrador usa `p_T(x) ∝ exp(−E(x)/T)`.

* **Energia baixa ≠ solução válida.** Um estado com 1 cláusula violada tem energia `λ`
  (baixa) e é inválido; com `λ → 0` a energia some, a invalidez não
  (`test_low_energy_is_not_validity`). Uma KB insatisfatível tem energia mínima > 0
  (`test_unsat_boards_have_strictly_positive_minimum_energy`). A validade é decidida
  *só* por `n_violations(x) == 0`, avaliada literal a literal e conferida com o
  Minisat (`test_n_violations_equals_minisat_verdict_on_complete_assignments`).
* **Pistas na energia (R5).** As pistas são cláusulas unitárias dentro de `E`, não
  restrições rígidas. Assim uma pista pode ser violada (custo `λ_clue`) e o estado
  continua representável; é isso que permite que o reparo MaxSAT relaxe pistas
  sem mexer no modelo: basta reconstruir a LBM com o tabuleiro relaxado.
  `from_board` marca cláusulas R1..R5 em `labels` (`violations_by_label`).
* **Duplicatas.** A KB oficial tem 448 cláusulas, 64 delas repetidas.
  `E` e `n_violations` contam sobre as 448 (as repetidas pesam 2×);
  `n_violations_distinct` conta sobre as 384 distintas. Decisão: manter 448 por fidelidade
  ao enunciado; a escolha só muda *pesos relativos* dentro de R4 e não muda quais
  estados têm energia 0.
* **Reuso da KB.** `from_board` usa `kb.build_kb(board)`; o teste
  `test_lbm_reuses_the_mission1_kb_exactly` compara a lista de cláusulas com a do LTN.
  Não há segunda implementação das regras.

## 3. Simulated Annealing com Metropolis-Hastings (`run_sa`)

Estado inicial `x0` (`board_to_state`: pistas one-hot, células vazias com dígito
sorteado, ruído Bernoulli por bit), temperatura `T_t` decrescente
(`temperature_schedule`: geométrica por padrão, linear opcional), `n_steps` passos.

Cada passo:

1. sorteia um movimento (`draw_move`) e obtém o conjunto de bits a inverter;
2. calcula `ΔE = E(x') − E(x)` **incrementalmente** (contagem de literais verdadeiros por
   cláusula; custo ~16 cláusulas por bit invertido, sem recalcular os 448 termos);
3. aceita com `α = min(1, exp(−ΔE/T_t) · q(x|x')/q(x'|x))`, comparando
   `log u ≤ log α` (escala logarítmica: nunca há `exp` de número positivo ⇒ sem
   overflow; o underflow para 0 é o valor correto);
4. se rejeitado, desfaz os bits; atualiza o melhor estado visitado e os contadores.

Parada: `n_viol == 0` (`stop_reason="solved"`, desligável com `stop_when_valid=False`)
ou `n_steps` (`"max_steps"`). Reprodutibilidade: `np.random.default_rng(seed)`; no
`solve`, cada reinício usa um fluxo independente de `SeedSequence(seed).spawn`.

**Registro** (`SAResult.history`, a cada `log_every` passos e no início/fim): passo,
temperatura, energia atual, melhor energia, nº de violações atual/melhor, aceitos,
rejeitados, movimentos nulos; além de energia inicial/final/melhor, semente,
`converged`, `stop_reason` e `energy_drift` (|energia acumulada − recalculada|,
auditoria do cálculo incremental; testado < 1e-6 com pesos arbitrários).

### 3.1 Propostas e a correção de Hastings

Três movimentos, escolhidos com probabilidades `(0,2; 0,5; 0,3)`:

| movimento | proposta | por que existe |
|---|---|---|
| `flip` | inverte 1 dos 64 bits | garante ergodicidade |
| `reassign` | célula one-hot sorteada → outro valor uniforme (2 bits) | passa de um valor a outro sem atravessar o estado "célula vazia" |
| `swap` | troca o conteúdo (4 bits) de duas células distintas | desloca valores entre células sem mudar contagens |

*Não presumimos simetria: provamos e testamos.*

* `flip`: `q(x'|x) = q(x|x') = p_flip/64` (o mesmo bit desfaz o movimento).
* `reassign`: só é proposto se a célula é one-hot (senão a proposta é nula, `x' = x`).
  De `x` (célula = k) para `x'` (célula = k'≠k) a probabilidade é `p_re/(16·4)`, e a
  reversa (célula one-hot k' → k) também. Simétrico.
* `swap`: involução (`swap(swap(x)) = x`) para qualquer `x`, e cada par de células
  desordenado tem 2 pares ordenados: `q = 2·p_sw/240` nos dois sentidos. Simétrico.
* Os conjuntos de imagem dos três movimentos são disjuntos (um `flip` muda 1 bit; um
  `reassign` efetivo parte de célula one-hot e termina one-hot, mudando 2 bits na mesma
  célula; um `swap` efetivo muda 2 células), então `q(x'|x)` é a soma de uma única
  parcela.

Logo `q(x|x')/q(x'|x) = 1` e `α = min(1, exp(−ΔE/T))`; no código, `LOG_Q_RATIO = 0.0` e
`log_acceptance` aceita um termo de Hastings qualquer (testado com razões 2, 1/4 e 0).
Verificações: `test_proposal_is_symmetric_by_enumeration` (enumeração **exata** de
todos os 64+64+240 movimentos, inclusive em estados que não são one-hot) e
`test_sampler_draws_moves_with_the_distribution_assumed_by_the_proof` (a função que o
amostrador realmente usa, `draw_move`, tem a distribuição que a prova supõe; uma
mutação com sorteio enviesado é detectada).

### 3.2 O que o algoritmo garante (e o que não)

* **Temperatura constante `τ`**: a cadeia é irredutível (os `flip` conectam todo
  `{0,1}^64`, e com `τ > 0` toda transição tem α > 0), aperiódica (há rejeição
  possível) e reversível em relação a `p_τ`, pois `p_τ(x) q(x'|x) α(x,x') =
  p_τ(x') q(x|x') α(x',x)`. Logo `p_τ` é a distribuição estacionária.
  Verificação numérica: com uma KB de 3 variáveis a frequência empírica dos 8 estados
  bate com `exp(−E/τ)/Z` (variação total < 0,03, τ = 1 e 2,5) e `P(x0=1)` segue a lei
  logística (`test_constant_temperature_chain_matches_exact_boltzmann_marginal`,
  `test_unit_clause_marginal_follows_logistic_law`).
* **Temperatura decrescente**: a cadeia é não homogênea. Cada passo é um núcleo de
  Metropolis-Hastings válido para `p_{T_t}`, mas a lei da saída **não** é exatamente
  `p`. O resultado do annealing é uma amostra aproximada concentrada em baixa
  energia, sem garantia de convergência em tempo finito (a garantia clássica exige
  resfriamento logarítmico, que seria inviável aqui). Por isso reportamos taxas de
  sucesso, não certezas.

## 4. Caráter generativo

O modelo define uma **distribuição** `p(x) ∝ exp(−E(x))` sobre `{0,1}^64`, e o código
sabe *amostrar* dela. Para o tabuleiro vazio, todas as 288 grades válidas têm energia
0 (as de menor energia, igual entre si) e todo outro estado tem energia ≥ `λ`; logo,
quando `T → 0`, `p_T` tende à distribuição **uniforme sobre as 288 grades**. Gerar uma
grade nova é, portanto, tirar uma amostra, e sementes diferentes dão grades diferentes.

As cinco operações são distintas no código:

| operação | função | muda estado? | aleatória? |
|---|---|---|---|
| avaliar | `energy`, `clause_penalties`, `n_violations` | não | não |
| atualizar | um passo do `run_sa` (proposta + aceitação MH) | sim | sim |
| amostrar | `sample_boltzmann` (T constante) / `run_sa` (annealing) | gera uma trajetória | sim |
| identificar baixa energia | `x_best`, `e_best`, `history` | não | não |
| extrair solução candidata | `x_best` → `state_to_board`; **validada** por `is_solution`/Minisat | não | não |

Evidência experimental (`validate_lbm.py generate`, 300 execuções independentes do
tabuleiro vazio): 300/300 grades válidas, **184 das 288 distintas**. Sob amostragem
uniforme de 300 itens esperam-se ≈ 186 distintas; `χ² = 283,7` (287 g.l.), p = 0,55
por Monte Carlo (não rejeita uniformidade); o valor da célula (1,1) aparece
76/77/78/69 vezes para 1/2/3/4. Isso **não prova** uniformidade exata (poder
limitado com 300 amostras e o annealing não amostra exatamente); mostra que o
mecanismo gera configurações variadas e válidas, não uma saída fixa.
Dados brutos: `results/validate_lbm_generate.csv` (contagem por grade) e saída do comando em
`results/validate_lbm_generate.txt`; é um experimento complementar, fora das 936 execuções oficiais.

**Limite honesto do que foi implementado.** O enunciado diz que a LBM *estende* uma RBM.
Aqui implementamos o termo lógico `E_LBM(x) = λΣφ_i` sobre as unidades visíveis (como a
seção 5 do enunciado define), sem unidades ocultas nem pesos aprendidos: é um modelo
baseado em energia (Boltzmann) cujo parâmetro é só `λ`. A afirmação "é generativo"
vale no sentido de modelo de distribuição `p(x) ∝ exp(−E)` com amostrador; não há
componente RBM treinada.

## 5. Calibração dos parâmetros (evidência)

Parâmetros do template (T: 5 → 0,05, 20 000 passos) deixam a cadeia **congelada**: a
barreira entre grades de Sudoku vale dezenas de `λ`, e em `T ≤ 5` quase nada é aceito.
Cadeia de temperatura constante, pistas do tabuleiro 1, 100 000 passos
(`validate_lbm.py chain`):

| T | viol. média | viol. mín | aceitação |
|---|---|---|---|
| 3 | 4,5 | 2 | 0,001 |
| 6 | 2,7 | 2 | 0,004 |
| 8 | 9,3 | 0 | 0,047 |
| 10 | 14,4 | 0 | 0,112 |
| 15 | 25,6 | 9 | 0,298 |
| 20 | 32,0 | 15 | 0,416 |

A região útil é `T ≈ 6–10` (`T/λ ≈ 0,6–1`): abaixo, congela; acima, desordena. O padrão
é `T: 9 → 6`, 50 000 passos por reinício, 3 reinícios (`DEFAULT_*` no módulo).
Comparação (1 reinício, 4 tabuleiros satisfatíveis × 10 sementes, `ablation`):

| configuração | resolvidas |
|---|---|
| template (5 → 0,05, 20k) | 1/40 |
| 9 → 6, 20k | 10/40 |
| 9 → 6, 50k (padrão) | 20/40 |
| só `flip` | 18/40 |
| sem `swap` | 18/40 |
| sem `reassign` | 23/40 |
| resfriamento linear | 19/40 |

Os movimentos `reassign`/`swap` **não mostraram ganho distinguível** (diferenças dentro
do ruído de ±8 execuções); foram mantidos por serem válidos e simétricos, não por
evidência de melhora. Os parâmetros foram ajustados nesses mesmos 4 tabuleiros (viés
de seleção). A validação em puzzles novos pode ser feita com `validate_lbm.py puzzles`.
