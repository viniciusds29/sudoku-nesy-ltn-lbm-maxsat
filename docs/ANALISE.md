# Análise Crítica — Trabalho 3

**Equipe:** Ana S. B. Silva · Davi T. de Moraes · Gabriel J. L. dos Santos · Sebastian L. Guedes · Vinicius O. de Souza

> **Escopo e origem dos dados.** Todos os números deste documento vêm da bateria oficial
> de 936 execuções, rodada uma única vez em 14/12/2026 pelo script `scripts/run_experiments.sh`
> (arquivos em `results/`: `raw_main.csv`, `raw_unsat.csv`, `tables/*.csv`, `verify.txt`,
> `traces/`). Os valores foram conferidos contra os CSVs brutos. Indicadores que não existem
> nas tabelas oficiais mas foram **calculados a partir dos CSVs** estão assinalados como
> "cálculo suplementar". O comando `verify` terminou com `RESULTADO: OK`, o que atesta a
> **integridade e a consistência** dos dados (contagens, ausência de duplicatas, reavaliação
> independente das soluções); **não** significa que todas as execuções resolveram o
> tabuleiro: 13 das 936 não resolveram e estão discutidas na seção 3.3.

## Resumo dos resultados

| Benchmark | Método | Execuções | Resolvidas |
|---|---|---|---|
| Principal (30 instâncias) | LTN | 90 | 90 |
| Principal | LBM | 90 | 84 |
| Principal | LTN + MaxSAT | 270 | 270 |
| Principal | LBM + MaxSAT | 270 | 270 |
| Suplementar insatisfatório (12 instâncias) | LTN + MaxSAT | 108 | 101 |
| Suplementar insatisfatório | LBM + MaxSAT | 108 | 108 |

As taxas dos dois benchmarks **não são somadas**: o suplementar contém tabuleiros
deliberadamente impossíveis e responde a outra pergunta (o que o reparo faz quando é
realmente necessário). "Resolvida" significa tabuleiro final com 0 violações de R1–R5 e
aprovado em checagem direta independente, e não que o solver tenha declarado convergência.

## 1. Contexto e abordagens

O Sudoku 4×4 é um problema de **raciocínio**, e não de busca cega, porque seu
conteúdo é uma base de conhecimento declarativa: as regras R1 (cada célula tem
exatamente um valor), R2 (cada valor ocorre exatamente uma vez por linha), R3 (idem por
coluna) e R4 (idem por bloco 2×2). As pistas funcionam como fatos adicionais (R5, uma
cláusula unitária por pista). A solução é um modelo da base: uma atribuição às 64 variáveis
proposicionais `x[r,c,k]` que satisfaz todas as 448 cláusulas-base mais as unitárias das
pistas. Os três mecanismos avaliados raciocinam sobre **a mesma KB**, de formas diferentes:

* **LTN (Logic Tensor Networks, LTNtorch).** As regras viram fórmulas de lógica fuzzy
  (quantificadores como agregadores de média generalizada) e os 64 graus de verdade são
  parâmetros otimizados por gradiente (Adam). É raciocínio por **diferenciação**. Alta
  satisfatibilidade fuzzy não implica tabuleiro válido; por isso a solução discreta é
  extraída e verificada contra a KB proposicional.
* **LBM (Logical Boltzmann Machine).** As cláusulas definem uma energia sobre
  configurações binárias; a busca é feita por *simulated annealing* com aceitação de
  **Metropolis-Hastings** (não é amostragem de Gibbs): a cada passo propõe-se uma
  modificação simétrica do estado (inverter um bit, reatribuir o valor de uma célula ou trocar
  dois bits) e aceita-se com probabilidade min(1, exp(−ΔE/T)), com temperatura decrescente
  e reinícios. É raciocínio por **amostragem**. É dito
  generativo porque modela uma distribuição de probabilidade sobre configurações, que
  concentra massa nos modelos da KB, e produz tabuleiros por amostragem, inclusive a
  partir de um tabuleiro vazio. A implementação usa apenas o termo lógico de energia sobre as
  unidades visíveis, **sem unidades ocultas nem pesos aprendidos** (ver `docs/LBM.md`).
* **Reparo inspirado em MaxSAT.** Raciocínio **simbólico**. Quando o solver neural não entrega solução
  válida, o módulo (DPLL + núcleo minimal de conflito) decide se as pistas são
  *provadamente* inconsistentes com R1–R4. Só então relaxa pistas do núcleo, escolhidas
  pela heurística (`degree`, `random` ou `greedy`), e reinvoca o solver. Se as pistas
  são consistentes, **nunca** relaxa nada: o solver apenas é reexecutado com outra semente.

**Assimetria estrutural entre as saídas de LTN e LBM (afeta a pergunta 5).** O LTN otimiza
64 graus de verdade contínuos e o candidato é extraído por `argmax_k σ(x[r,c,k])` em cada
célula, **com as pistas sobrescritas** no tabuleiro extraído (`extract_solution`). Esse
tabuleiro é sempre completo, com exatamente um valor por célula e com todas as pistas
respeitadas; ao ser convertido em 64 bits (`board_to_x`), as regras **R1 e R5 não podem ser
violadas por construção**, e as falhas do LTN só podem aparecer em R2, R3 e R4. O LBM, em
contrapartida, opera diretamente sobre x ∈ {0,1}⁶⁴ e **pode** violar R1 (célula vazia ou com dois
valores) e R5 (pista não respeitada). Portanto, a comparação dos padrões de erro R1–R4 entre
os dois métodos **não é simétrica**: ausência de violação de R1 no LTN é um efeito da
decodificação, não uma propriedade aprendida, e não deve ser lida como "o LTN entende melhor R1".

**O que o "reparo MaxSAT" realmente é.** O laço não é um solver MaxSAT exato. É uma
heurística de relaxamento de pistas: (i) diagnostica, por DPLL próprio e núcleo minimal de
conflito (`sudoku/consistency.py`), se R1–R4 + pistas é insatisfatível; (ii) se for, escolhe
pistas **do núcleo** pela heurística e reinvoca o solver; (iii) se as pistas forem
consistentes, **nada é relaxado** e o solver apenas é reexecutado com outra semente. O
RC2 (PySAT) é usado somente nos testes, como auditoria do ótimo. As heurísticas só são
acionadas no caso (ii). Esse desenho **difere do fluxograma da Figura 1 do enunciado**, em que
as células envolvidas em cláusulas violadas são resetadas a cada iteração: aqui o que se
relaxa são pistas, e só quando o conflito entre elas está provado, para que uma falha do solver
nunca seja confundida com inconsistência do problema (`docs/MAXSAT.md`).

## 2. Metodologia, benchmark e protocolo

### 2.0 Benchmark

O benchmark principal (`data/benchmark_main.csv`) tem **30 instâncias**: E01–E10 (fáceis),
M01–M10 (médias) e H01–H10 (difíceis). Todas têm pistas consistentes e **solução única**.
Cada linha guarda identificador, dificuldade, tabuleiro inicial, número de pistas,
profundidade de dedução, solução de referência, número de soluções e origem
(sementes de geração `20260412`/`20260413`; SHA-256 em `data/benchmark_manifest.json`).
As soluções de referência foram validadas por procedimentos **independentes dos métodos
avaliados**: enumeração por *backtracking* (conta soluções), DPLL próprio
(`sudoku.consistency`) para a satisfatibilidade das pistas, e avaliação da solução pela
KB. Nenhum deles usa LTN ou LBM.

**Critério de dificuldade.** Em 4×4 com solução única, a propagação de *naked singles*
sempre completa o tabuleiro; o que varia é a **profundidade** (número de rodadas
simultâneas). Fácil: profundidade ≤ 2; média: = 3; difícil: ≥ 4. O número de pistas varia
dentro de cada nível (fácil 5–9, média 4–8, difícil 4–7; médias de 7,2, 5,9 e 4,9). **Limitação:** essa escala é
uma proposta deste trabalho, não um padrão da literatura, e nada garante que um solver
neural-simbólico "sinta" a dificuldade da mesma forma. Além disso, a dificuldade está
**confundida com o número de pistas**: os tabuleiros difíceis têm, em média, menos pistas.

**Conjunto suplementar.** `data/benchmark_unsat.csv` (U01–U12) reúne 12 tabuleiros
**insatisfatórios**: 6 com pista duplicada (núcleo de 2 pistas) e 6 com conflito apenas
dedutivo (núcleo ≥ 3). Cada um registra `max_clues_keepable`, o ótimo do relaxamento por
força bruta. Ele existe porque, nos 30 casos principais, o laço de reparo jamais relaxa
pista; assim, ali as três heurísticas nunca são invocadas e só nele elas diferem. Os
resultados do conjunto suplementar são reportados em tabelas próprias (`unsat_*`) e **nunca**
entram nas taxas do benchmark principal.

### 2.1 Métodos, parâmetros e sementes

Quatro métodos: `ltn`, `lbm`, `ltn+maxsat`, `lbm+maxsat`. Sementes: **0, 1, 2**. Em cada
par (instância, semente), LTN e LBM recebem a **mesma** semente; isso garante o mesmo
controle de reprodutibilidade, mas **não** trajetórias comparáveis, pois os mecanismos
estocásticos são distintos. Parâmetros (padrões do código, sem ajuste por método;
gravados em `results/params.json`): LTN `max_iter=2000`, `lr=0,05`, `lambda_prefilled=10`,
`init_std=0,1`, `check_every=10`, `p_forall=4`, `p_exists=2`, `p_satagg=2`; LBM
`lam=10`, `n_restarts=3`, `n_steps=50000`, `tau_init=9`, `tau_final=6`, `noise=0,1`.
O laço de reparo usa, para os dois solvers, `max_iter=6` execuções, `k_reset=1`,
`stall_patience=2` e `time_limit_s=600` (verificado entre execuções; não preemptivo,
então um solver em andamento não é interrompido). A bateria tem 720 execuções no
principal (30 × 3 sementes × [2 sem reparo + 2 solvers × 3 heurísticas]) e 216 no suplementar
(12 × 3 sementes × 2 solvers × 3 heurísticas), totalizando 936.

### 2.1.1 Ambiente efetivamente utilizado

Execução em CPU (`CUDA_VISIBLE_DEVICES=""`; `torch.cuda.is_available() == False`), em uma
máquina virtual Linux x86_64 com 2 vCPUs (Intel Xeon @ 2,3 GHz), 8 GB de RAM e 2 *threads* do
torch. Versões (`results/env.json`, `requirements-lock.txt`): **Python 3.13.18**, torch 2.15.0
(build `+cu132`, instalado do PyPI porque o índice CPU do PyTorch não estava acessível; nenhum
código CUDA foi usado na execução), LTNtorch 1.0.2, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2,
pytest 9.2.0, python-sat 1.9.dev27 (Minisat 2.2). As versões de referência de desenvolvimento
eram Python 3.12.3, numpy 2.5.4 e pandas 3.0.6; **Python 3.13, numpy 2.5.5 e pandas 3.1.2 diferem
delas**, e nada foi verificado em outras versões. A suíte de testes (284 testes) passou integralmente
nesse ambiente: 0 falhas, 0 ignorados. Os tempos valem para esta máquina e só são comparáveis dentro da
mesma bateria.

### 2.2 Critério de sucesso e classes de resultado

Uma execução só conta como **sucesso** (`solved=1`) se o tabuleiro final tiver **0 violações**
das cláusulas R1–R4 e das pistas ativas (R5) e passar numa checagem direta, sem KB
(completo, sem repetição em linhas, colunas e blocos, pistas ativas respeitadas). O campo
`converged` do solver **nunca** decide. As demais execuções recebem um estado explícito:
`invalid_solution` (afirmou convergir, mas viola), `not_converged`, `iteration_limit`,
`timeout`, `error` (exceção, com mensagem), `failed_after_repair` (houve ao menos um
relaxamento e ainda assim falhou) e os estados do laço de reparo (`inference_failure`,
`no_progress`, `no_eligible_clues`, ...). **Nenhuma falha é descartada** e nenhuma pista é
relaxada só porque o LTN não convergiu.

### 2.3 Métricas e denominadores

Todas as médias usam como denominador **todas as execuções do grupo** (`n_runs`), incluindo
falhas; colunas com sufixo `_solved` usam só as execuções resolvidas (`n_solved`). Taxa de
sucesso = `n_solved / n_runs`. Tempo = tempo de parede da execução completa (`elapsed_time`),
com `solver_time` e `overhead_time` separados. Desvio-padrão e variância são amostrais
(ddof=1). Também são coletados: iterações (somadas entre tentativas, mais a da última),
violações residuais (total e por regra R1–R5), reparos, pistas preservadas/relaxadas e
tentativas do solver. **Iterações de LTN e LBM não são unidades equivalentes** (uma é passo de gradiente do Adam,
a outra é proposta de Metropolis-Hastings); portanto elas são reportadas por método e
**nunca comparadas diretamente entre LTN e LBM**. Com 10 instâncias × 3 sementes por nível, as amostras são pequenas e as
sementes não são independentes entre instâncias; não se declara significância estatística.

### 2.4 Protocolo de verificação

`python -m sudoku.experiments verify` confere: benchmark íntegro (hash), número esperado de
linhas (720 e 216), ausência de duplicatas, `solved` reproduzido a partir de `final_board`/`active_board`,
concordância KB × checagem direta, e (no principal) que toda solução coincide com a de
referência e que nenhuma pista foi relaxada. Todos os 29 itens resultaram `[PASS]`, com `RESULTADO: OK`.
Uma bateria incompleta ou inconsistente faz o comando falhar.

## 2.5 Resultados

*Iterações: soma entre tentativas do solver; LTN conta passos de gradiente, LBM conta propostas de
Metropolis-Hastings, e as duas **não são comparáveis**.

### 2.5.1 Benchmark principal — visão geral por configuração (todas as 30 instâncias × 3 sementes)

| Configuração | Execuções | Resolvidas | Taxa | Tempo médio (s) | Mediana (s) | Iterações médias* | Violações residuais (média) |
|---|---|---|---|---|---|---|---|
| LTN | 90 | 90 | 100,0% | 0,604 | 0,569 | 80 | 0,000 |
| LBM | 90 | 84 | 93,3% | 0,264 | 0,161 | 42792 | 0,067 |
| LTN + MaxSAT (degree) | 90 | 90 | 100,0% | 0,603 | 0,587 | 80 | 0,000 |
| LTN + MaxSAT (random) | 90 | 90 | 100,0% | 0,591 | 0,573 | 80 | 0,000 |
| LTN + MaxSAT (greedy) | 90 | 90 | 100,0% | 0,596 | 0,573 | 80 | 0,000 |
| LBM + MaxSAT (degree) | 90 | 90 | 100,0% | 0,311 | 0,156 | 48956 | 0,000 |
| LBM + MaxSAT (random) | 90 | 90 | 100,0% | 0,320 | 0,177 | 48956 | 0,000 |
| LBM + MaxSAT (greedy) | 90 | 90 | 100,0% | 0,305 | 0,158 | 48956 | 0,000 |

As três heurísticas dão **resultados idênticos** no benchmark principal: o mesmo `final_board` em
todas as execuções (verificado nos CSVs), e as pequenas diferenças de tempo médio (por exemplo
0,305 a 0,320 s no LBM+MaxSAT) são ruído de medição. A razão é estrutural: em nenhuma das 720 execuções
principais houve relaxamento de pista (`repairs = 0`, `heuristic_invoked = 0` em todas), porque as pistas
são sempre consistentes e o reparo, nesse caso, apenas reexecuta o solver. Não há, portanto,
nada a escolher por uma heurística. As diferenças entre elas só podem ser analisadas no
benchmark suplementar (seção 2.5.4).

### 2.5.2 Benchmark principal — por nível de dificuldade

| Método | Nível | Resolvidas | Tempo médio (s) | Mediana (s) | Iterações médias* | Violações residuais (média) |
|---|---|---|---|---|---|---|
| LTN | easy | 30/30 | 0,406 | 0,379 | 52 | 0,00 |
| LTN | medium | 30/30 | 0,619 | 0,586 | 83 | 0,00 |
| LTN | hard | 30/30 | 0,789 | 0,757 | 105 | 0,00 |
| LBM | easy | 30/30 | 0,161 | 0,130 | 23822 | 0,00 |
| LBM | medium | 30/30 | 0,266 | 0,181 | 42714 | 0,00 |
| LBM | hard | 24/30 | 0,364 | 0,215 | 61840 | 0,20 |
| LTN + MaxSAT (degree) | easy | 30/30 | 0,413 | 0,391 | 52 | 0,00 |
| LTN + MaxSAT (degree) | medium | 30/30 | 0,609 | 0,609 | 83 | 0,00 |
| LTN + MaxSAT (degree) | hard | 30/30 | 0,788 | 0,760 | 105 | 0,00 |
| LBM + MaxSAT (degree) | easy | 30/30 | 0,151 | 0,118 | 23822 | 0,00 |
| LBM + MaxSAT (degree) | medium | 30/30 | 0,279 | 0,184 | 42714 | 0,00 |
| LBM + MaxSAT (degree) | hard | 30/30 | 0,505 | 0,245 | 80333 | 0,00 |

(`LTN + MaxSAT` e `LBM + MaxSAT` mostrados com `degree`; `random` e `greedy` são idênticos em desfecho.)

### 2.5.3 O que o reparo mudou no benchmark principal

* **LTN + MaxSAT**: o LTN já resolve 90/90 sozinho; nenhuma das 270 execuções precisou de uma segunda
  tentativa. O reparo não alterou nada.
* **LBM + MaxSAT**: das 90 execuções por heurística, 6 precisaram de nova tentativa (exatamente as 6 em que o
  LBM puro falhou); 5 resolveram na 2ª tentativa e 1 (H03, semente 2) na 3ª. O ganho (84 → 90 de 90, em cada heurística) foi
  obtido **sem relaxar nenhuma pista**: é um **efeito de reinício com outra semente**, e não de reparo simbólico.
  O custo foi um tempo médio maior (0,31 s contra 0,26 s) e 6.164 iterações a mais por execução, em média.

### 2.5.4 Benchmark suplementar insatisfatório (12 instâncias × 3 sementes)

Aqui o relaxamento é indispensável, porque toda instância viola R1–R4 + pistas. Resultados por heurística
(`tables/unsat_heuristics.csv`; "ótimo" = número de pistas igual a `max_clues_keepable`, calculado por força bruta):

| Método | Heurística | Execuções | Resolvidas | Reparos (média) | Pistas preservadas (média) | Resolvidas com nº ótimo de pistas | Tentativas do solver (média) | Tempo médio (s) |
|---|---|---|---|---|---|---|---|---|
| LBM + MaxSAT | degree | 36 | 36 | 1,11 | 5,31 | 35/36 | 2,14 | 1,25 |
| LBM + MaxSAT | greedy | 36 | 36 | 1,11 | 5,31 | 35/36 | 2,14 | 1,26 |
| LBM + MaxSAT | random | 36 | 36 | 1,44 | 5,00 | 25/36 | 2,44 | 1,55 |
| LTN + MaxSAT | degree | 36 | 33 | 1,28 | 5,19 | 28/33 | 2,47 | 22,87 |
| LTN + MaxSAT | greedy | 36 | 33 | 1,28 | 5,19 | 28/33 | 2,47 | 23,10 |
| LTN + MaxSAT | random | 36 | 35 | 1,44 | 5,00 | 24/35 | 2,53 | 23,19 |

Detalhe por instância (`data/benchmark_unsat.csv` e `raw_unsat.csv`):

| Instância | Tipo | Pistas | Ótimo (`max_clues_keepable`) | LBM+MaxSAT: tempo médio (s) | LTN+MaxSAT: resolvidas / 9 | LTN+MaxSAT: tempo médio (s) |
|---|---|---|---|---|---|---|
| U01 | duplicate | 7 | 6 | 1,24 | 9/9 | 15,7 |
| U02 | duplicate | 6 | 5 | 1,41 | 9/9 | 16,3 |
| U03 | duplicate | 7 | 6 | 1,15 | 9/9 | 23,1 |
| U04 | duplicate | 5 | 4 | 1,13 | 9/9 | 22,6 |
| U05 | duplicate | 5 | 4 | 1,38 | 2/9 | 56,0 |
| U06 | duplicate | 7 | 6 | 1,23 | 9/9 | 18,3 |
| U07 | indirect | 6 | 5 | 1,27 | 9/9 | 15,1 |
| U08 | indirect | 6 | 5 | 1,35 | 9/9 | 15,2 |
| U09 | indirect | 8 | 7 | 1,95 | 9/9 | 34,8 |
| U10 | indirect | 6 | 5 | 1,15 | 9/9 | 15,5 |
| U11 | indirect | 6 | 5 | 1,04 | 9/9 | 15,0 |
| U12 | indirect | 8 | 6 | 1,91 | 9/9 | 29,0 |

## 3. Discussão

### 3.1 Comparação direta LTN × LBM

Os dados vêm dos pares (instância, semente) dos métodos **sem reparo**
(`paired_ltn_lbm.csv`; 90 pares, com a mesma semente para os dois). Como cada instância principal tem solução única, quando ambos
resolvem o tabuleiro final tem de ser idêntico à referência; portanto a pergunta 1 só
discrimina quando há falhas, e isso decorre do desenho do benchmark, não é um achado.

#### 3.1.1 Pergunta 1 — LTN e LBM produziram soluções idênticas? Quais diferenças ocorreram entre as células?

**Resposta.** Quando ambos resolveram (84 dos 90 pares), as soluções foram **idênticas em todos os casos: 0 células
diferentes** (`paired_cells_diff.csv`), e iguais à solução única de referência. Nos outros 6 pares o LBM falhou e o LTN
resolveu, de modo que a comparação oficial é "sem comparação" (`n/c`). Como cálculo suplementar, contei as células em que o tabuleiro
final (inválido) do LBM difere do tabuleiro do LTN: 4 a 13 de 16 células (†). Tabela "tabuleiro × células diferentes":

| Instância | Nível | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| E01 | easy | 0 | 0 | 0 |
| E02 | easy | 0 | 0 | 0 |
| E03 | easy | 0 | 0 | 0 |
| E04 | easy | 0 | 0 | 0 |
| E05 | easy | 0 | 0 | 0 |
| E06 | easy | 0 | 0 | 0 |
| E07 | easy | 0 | 0 | 0 |
| E08 | easy | 0 | 0 | 0 |
| E09 | easy | 0 | 0 | 0 |
| E10 | easy | 0 | 0 | 0 |
| M01 | medium | 0 | 0 | 0 |
| M02 | medium | 0 | 0 | 0 |
| M03 | medium | 0 | 0 | 0 |
| M04 | medium | 0 | 0 | 0 |
| M05 | medium | 0 | 0 | 0 |
| M06 | medium | 0 | 0 | 0 |
| M07 | medium | 0 | 0 | 0 |
| M08 | medium | 0 | 0 | 0 |
| M09 | medium | 0 | 0 | 0 |
| M10 | medium | 0 | 0 | 0 |
| H01 | hard | 0 | 0 | n/c (LBM falhou; †13) |
| H02 | hard | n/c (LBM falhou; †10) | 0 | 0 |
| H03 | hard | 0 | n/c (LBM falhou; †10) | n/c (LBM falhou; †4) |
| H04 | hard | 0 | n/c (LBM falhou; †10) | 0 |
| H05 | hard | 0 | 0 | 0 |
| H06 | hard | n/c (LBM falhou; †7) | 0 | 0 |
| H07 | hard | 0 | 0 | 0 |
| H08 | hard | 0 | 0 | 0 |
| H09 | hard | 0 | 0 | 0 |
| H10 | hard | 0 | 0 | 0 |

† cálculo suplementar a partir de `final_board_ltn` × `final_board_lbm` em `paired_ltn_lbm.csv`, reproduzido por `scripts/supplementary_analysis.py` (`results/supplementary/cells_diff_failures.csv`); não consta das tabelas oficiais.
A discrepância não é pequena: as grades erradas do LBM diferem muito da solução (a mais próxima, H03 com semente 2, difere em 4 células; a mais distante, em 13).

#### 3.1.2 Pergunta 2 — Qual método convergiu primeiro? Como a dificuldade afetou a convergência?

**Resposta.** O **LBM foi mais rápido em tempo de parede**: em 79 dos 84 pares em que ambos resolveram. O LTN foi mais rápido em 5 pares
(E06 s0, M01 s0 e s2, E01 s1, M07 s1), todos com diferença pequena (razão LTN/LBM entre 0,47 e 0,96). A razão mediana de tempo
LTN/LBM nos pares em que ambos resolveram foi **4,1** (média 6,7).

| Nível | Pares (ambos resolveram) | Tempo médio LTN (s) | Tempo médio LBM (s) | Razão LTN/LBM (média; mediana) | LBM mais rápido / LTN mais rápido |
|---|---|---|---|---|---|
| fácil | 30 | 0,406 | 0,161 | 5,89; 3,67 | 28 / 2 |
| médio | 30 | 0,619 | 0,266 | 7,20; 3,66 | 27 / 3 |
| difícil | 24 | 0,798 | 0,239 | 7,09; 5,34 | 24 / 0 |

(`paired_time_when_both_solved.csv` e `paired_ltn_lbm.csv`.) **Efeito da dificuldade:** o tempo médio sobre **todas as execuções**
cresce de forma monótona com o nível nos dois métodos (LTN: 0,41 → 0,62 → 0,79 s; LBM: 0,16 → 0,27 → 0,36 s, tabela da seção 2.5.2), e o número de
iterações do LTN também (52 → 83 → 105 passos). O LBM, porém, é **o único que deixa de resolver** quando o nível sobe (30/30, 30/30, 24/30). Ressalvas:
(i) entre as execuções resolvidas, o tempo do LBM no nível difícil (0,239 s) é *menor* que no médio (0,266 s), um viés de sobrevivência, pois as
falhas (150.000 passos, ≈ 0,8 a 1,0 s cada) ficam fora dessa média e puxam a média geral para cima (0,364 s); (ii) como a dificuldade está confundida com o número de pistas
(seção 2.0), não é possível atribuir o efeito apenas à profundidade lógica. Iterações **não** servem para comparar os dois métodos (seção 2.3).

#### 3.1.3 Pergunta 3 — Estabilidade: as soluções variam com a semente? Variância do tempo e das violações residuais

**Resposta.** O **LTN é mais estável**. Indicadores calculados a partir de `raw_main.csv` (métodos sem reparo; 30 instâncias × 3 sementes):

| Indicador | LTN | LBM |
|---|---|---|
| Taxa de sucesso por semente (0 / 1 / 2) | 30/30, 30/30, 30/30 | 28/30, 28/30, 28/30 |
| Instâncias cujo desfecho mudou entre sementes | 0 | 5 (H01, H02, H03, H04, H06) |
| Variância do tempo entre sementes, média das 30 instâncias (s²) | 0,0162 | 0,0488 |
| Coeficiente de variação médio do tempo entre sementes | 0,14 | 0,74 |
| Variância das violações residuais entre sementes, média das 30 instâncias | 0 | 0,0556 |
| Variância total do tempo, 90 execuções (s²) | 0,0515 | 0,0667 |
| Variância total das violações residuais, 90 execuções | 0 | 0,0629 |
| Desvio-padrão do nº de iterações entre sementes (média; média das iterações) | 3,9 (79,9) | 30.029 (42.792) |
| Tabuleiros finais distintos entre as execuções resolvidas de uma instância | 1 | 1 |

Em relação às soluções, nenhuma instância teve duas soluções diferentes: ambos os métodos, quando resolveram, chegaram sempre à solução única.
O que varia entre sementes é **se** e **quanto tempo** o LBM leva. A variância das violações do LBM vem só dos 6 casos de falha (cada instância com uma falha em
3 execuções contribui com variância amostral 1/3). Para o LTN, a variância do tempo entre sementes é cerca de 31% da variância total (a maior parte vem da diferença
entre instâncias), enquanto para o LBM é cerca de 73% (a maior parte vem da semente). Com apenas 3 sementes, cada variância tem 2 graus de liberdade; os valores
descrevem a bateria, não são estimativas precisas, e não foi feito teste de hipótese.

#### 3.1.4 Pergunta 4 — Qualidade e concordância entre as soluções

**Resposta.** Matriz de concordância (`paired_agreement_matrix.csv`; pares instância × semente, métodos sem reparo):

| Escopo | Ambos resolveram | Só LTN | Só LBM | Ambos falharam | Pares |
|---|---|---|---|---|---|
| Todos | 84 | 6 | 0 | 0 | 90 |
| Fácil | 30 | 0 | 0 | 0 | 30 |
| Médio | 30 | 0 | 0 | 0 | 30 |
| Difícil | 24 | 6 | 0 | 0 | 30 |
| semente 0 / 1 / 2 | 28 / 28 / 28 | 2 / 2 / 2 | 0 | 0 | 30 cada |

Quando ambos resolvem, as soluções são **igualmente válidas** (0 violações em R1–R5, mesma solução única). Quando um falha, **é sempre o LBM**: nunca houve
par em que o LTN falhasse e o LBM resolvesse, nem em que ambos falhassem. Por instância (`paired_instance_concordance.csv`): em 25 instâncias os dois resolveram nas 3 sementes
(`both_always`) e em 5 (todas difíceis: H01, H02, H03, H04, H06) o padrão foi misto, com o LTN resolvendo 3/3 e o LBM 2/3, 2/3, 1/3, 2/3 e 2/3, respectivamente. A concordância é, portanto,
total quando ambos resolvem e assimétrica nas falhas. Com reparo MaxSAT, os dois métodos resolveram as 270 execuções cada, e a concordância é trivial.

#### 3.1.5 Pergunta 5 — Padrões de violações R1–R4

**Resposta.** Violações residuais por regra nas execuções malsucedidas (`main_rule_patterns.csv`, `unsat_rule_patterns.csv`; contagem das violações na tabela final avaliada contra a KB ativa):

| Método (benchmark) | Execuções malsucedidas | R1 | R2 | R3 | R4 | R5 (pistas) |
|---|---|---|---|---|---|---|
| LTN (principal) | 0 | — | — | — | — | — |
| LBM (principal) | 6 | 0 | 0 | 0 | 0 | 6 (1 por execução) |
| LBM + MaxSAT (principal e suplementar) | 0 | — | — | — | — | — |
| LTN + MaxSAT (suplementar, instância U05) | 7 | 0 | 14 (2 por execução) | 14 (2 por execução) | 14 (2 por execução) | 0 |

* **LBM:** em todas as 6 falhas, R1–R4 estão **satisfeitas** (0 violações) e a única violação é uma pista (R5): o candidato é uma **grade de Sudoku válida que contradiz exatamente uma pista**.
  Nos traces, a cadeia termina presa em `energy=10`, `n_viol=1` (um passo de custo λ=10, igual a qualquer outra cláusula); isso é compatível com um mínimo local profundo, mas essa
  explicação não foi testada isoladamente. Como cálculo suplementar, enumerei as 288 grades válidas de 4×4 e contei, em cada instância, as grades que respeitam todas as pistas menos uma
  ("quase-soluções"): as 5 instâncias onde o LBM falhou têm de 13 a 23 delas (média 18,0), contra média 5,4 nas 25 que nunca falharam; a correlação com o nº de falhas por instância é r = 0,74 (n = 30, descritiva).
  A relação não é determinística: M01 tem 14 e nunca falhou.
* **LTN:** no benchmark principal, não falhou nenhuma vez, então não há padrão a descrever ali. As 7 falhas ocorreram no suplementar: cada candidato final tem 2 violações em R2, 2 em R3 e 2 em R4 (**R1 e R5 nulas por construção**, ver assimetria na seção 1); o erro está espalhado por linhas, colunas e blocos, o que é típico de um otimizador
  contínuo que minimiza uma agregação suave de todas as regras sem impor nenhuma delas como restrição rígida.
* **O que isso revela:** os dois mecanismos falham de formas qualitativamente diferentes. O LBM respeita a estrutura (R1–R4) e sacrifica uma **pista**; o LTN, quando falha, deixa resíduos em R2–R4 e nunca contradiz uma pista, porque a decodificação as sobrescreve. A comparação direta de R1 e R5 não é válida (assimetria da seção 1); só R2–R4 são comparáveis, e nelas os dados do LBM (zero) e do LTN (6 por execução) vêm de benchmarks e condições diferentes (principal vs. suplementar), de modo que **não** permitem concluir que um método "entende melhor" essas regras.

### 3.2 Discussão geral

6. **Quando o LTN foi melhor? Por quê?** Em confiabilidade nos tabuleiros difíceis do benchmark principal: 30/30 contra 24/30, e as 6 diferenças são todas a favor do LTN. Uma explicação coerente com os dados (não testada isoladamente) é que o LTN não pode terminar em uma grade que contradiz uma pista, pois as pistas são sobrescritas na decodificação, enquanto o LBM pode ficar preso em grades válidas com uma pista violada (seção 3.1.5). O preço é o tempo: ≈ 4 vezes mais lento na mediana dos pares.
7. **Quando o LBM foi melhor? Por quê?** Em velocidade (79 de 84 pares) e, no suplementar, em robustez e custo: 108/108 contra 101/108, com tempo médio de 1,3 a 1,6 s contra ≈ 23 s. No suplementar, o LTN gasta uma execução inteira de 2.000 iterações (≈ 17 s no trace U01) cada vez que recebe um tabuleiro inconsistente, pois não converge, enquanto o LBM esgota seu orçamento de 3 × 50.000 passos em ≈ 1 s.
8. **Qual heurística do MaxSAT foi melhor? Por quê?** Só o suplementar discrimina. `degree` e `greedy` produziram **exatamente o mesmo** tabuleiro relaxado nas 72 execuções comparáveis (36 por método), e tiveram os melhores resultados em pistas preservadas (5,31 com LBM e 5,19 com LTN, contra 5,00 de `random`) e em solução ótima (LBM: 35/36 contra 25/36 de `random`; LTN: 28/33 contra 24/35). Na comparação pareada (contando também as execuções malsucedidas), `degree` preserva mais pistas que `random` em 10 de 36 pares no LBM (0 vezes menos) e em 8 de 36 no LTN (1 vez menos). Há um contraponto: no LTN, `random` resolveu 35/36 contra 33/36, justamente porque em U05 relaxou **duas** pistas (menos pistas preservadas: 3 em vez de 4), tornando o tabuleiro mais fácil para o LTN. Conclusão: nenhuma heurística domina; `degree`/`greedy` preservam mais informação, e `random` pode resolver mais quando o solver é o gargalo. Com 12 instâncias, 3 sementes não independentes e **uma única instância** (U05) respondendo por todo o contraste de taxa de sucesso, a conclusão é descritiva. A coincidência entre `degree` e `greedy` ocorre neste benchmark e não deve ser generalizada.
9. **Qual método se beneficia mais do MaxSAT?** No principal, o **LBM** (84 → 90 de 90 por heurística), por reinício e sem relaxar pistas (seção 2.5.3). O LTN não tinha ganho a obter ali. No suplementar ambos precisam de relaxamento; o LBM chega a 108/108 e o LTN a 101/108.
10. **O LBM gerou soluções a partir do vazio?** Sim, em um **experimento complementar** que **não faz parte das 936 execuções oficiais**: `python scripts/validate_lbm.py generate --n 300` (sementes 0–299, tabuleiro vazio, parâmetros padrão), reexecutado na preparação final do pacote com resultado idêntico ao registrado em `docs/LBM.md`. Dados brutos: `results/validate_lbm_generate.csv` (contagem por grade, 288 linhas) e saída do comando em `results/validate_lbm_generate.txt`. Resultado: 300 amostras, **300 grades válidas** (verificadas por `is_solution`), **184 grades distintas** das 288; o valor esperado de grades distintas sob amostragem uniforme de 300 itens é ≈ 186; χ² = 283,7 (287 g.l.), valor-p por simulação de Monte Carlo = 0,549 (não rejeita uniformidade); a célula (1,1) recebeu o valor 1, 2, 3 e 4 em 76, 77, 78 e 69 amostras, respectivamente. Isso mostra o caráter generativo (configurações variadas e válidas amostradas de `p(x) ∝ exp(−E(x))`), mas **não prova** uniformidade exata: 300 amostras têm poder limitado e o recozimento não amostra exatamente a distribuição. Ressalva já feita: o modelo implementado não tem unidades ocultas nem pesos aprendidos.
11. **Limitações de cada abordagem:** ver seção 5.

### 3.3 Discussão das falhas

Em todos os casos, "falha" significa tabuleiro final reavaliado com violações, e não apenas ausência de convergência declarada.

**(a) Seis execuções de LBM sem MaxSAT, no limite de iterações, em instâncias difíceis.** H02 e H06 (semente 0), H03 e H04 (semente 1), H01 e H03 (semente 2); `status = iteration_limit`, 150.000 passos
(3 reinícios × 50.000), 1 violação residual cada, sempre em R5. Cinco instâncias distintas, nenhuma falha repetida em duas sementes, exceto H03 (2 de 3). O que isso revela:
a falha do LBM é de **busca**, não de modelagem: os modelos da KB são mínimos globais de energia (E = 0) e o amostrador não os atinge dentro do orçamento, ficando em uma grade de energia λ (no trace H02, `energy=10`, `n_viol=1`) mesmo estando a 4 a 13 células da solução. Os 3 reinícios de 50.000 passos são
um orçamento fixo e pequeno, e a taxa de sucesso dele depende da paisagem de energia (mais quase-soluções onde há menos pistas, seção 3.1.5). O reparo contornou essas falhas só reexecutando com outra semente (seção 2.5.3): isso é compatível com falha de busca e não com inconsistência das pistas, e o diagnóstico DPLL do trace H02 mostra pistas consistentes (nas 6 execuções correspondentes de LBM + MaxSAT, nenhuma pista foi relaxada).

**(b) Sete execuções LTN + MaxSAT na instância U05 (suplementar).** `status = failed_after_repair`, `repair_status = no_progress`: `degree` (sementes 0, 1, 2), `greedy` (0, 1, 2) e `random` (semente 0); `random` com sementes 1 e 2 resolveu, em ambos os casos relaxando duas pistas.
U05 (`0010000300022002`) tem 5 pistas com duas duplicatas que compartilham a pista (4,4)=2: uma na coluna 4 com (3,4)=2 e outra na linha 4 com (4,1)=2. Relaxar (4,4) resolve os dois conflitos e é o ótimo (`max_clues_keepable = 4`; verificação suplementar por força bruta: o tabuleiro de 4 pistas resultante tem 3 soluções, e nenhuma
outra remoção única o torna satisfatível). `degree` e `greedy` fizeram exatamente isso, em todas as sementes (confirmado em `active_board`). Mesmo assim o LTN **não encontrou nenhuma das 3 soluções**: terminou em `iteration_limit` e,
nas 7 execuções, no **mesmo tabuleiro candidato inválido** (`3214142341422431`, com 2 violações em cada de R2, R3 e R4), independentemente da semente e da heurística. Depois de repetir o mesmo resultado falho
2 vezes (`stall_patience = 2`), o laço declarou `no_progress`, com 3 a 5 execuções do solver e de 42 a 75 s. O que isso revela: (i) a falha do LTN não é aleatória, mas parece um **ponto de atração determinístico** do gradiente neste tabuleiro, de modo que reiniciar com outras
sementes não ajuda; (ii) o laço, por projeto, **não relaxa mais nada** quando as pistas já são consistentes (o ótimo já havia sido atingido) e portanto não "escapa" relaxando outra pista, como o `random` fez por acaso; (iii) o ótimo simbólico
(maximizar pistas preservadas) e a facilidade para o solver neural (poucas pistas, 3 soluções possíveis) podem estar em tensão. Que a causa seja a **ambiguidade de soluções** (3 soluções) ou a esparsidade (4 pistas) **não foi testado**; é uma hipótese. O LBM resolveu U05 nas 9 execuções, com 4 pistas preservadas em 7 delas (`random` preservou 3 em 2).

**Síntese.** As 13 falhas estão concentradas em duas causas específicas (5 instâncias difíceis para o LBM; 1 instância, U05, para o LTN), são preservadas nos CSVs e, no caso do LBM, o reparo as corrige sem relaxar pistas. No caso do LTN, o reparo não as corrige.

## 4. Rastros de resolução (obrigatório)

Os rastros abaixo são **reexecuções reais** produzidas pelo comando oficial `python -m sudoku.experiments traces --out-dir results --auto` (`results/traces/*.md` e `.json`), e não extratos
das linhas dos CSVs. Eles reproduzem o **mesmo resultado** da linha correspondente de `raw_*.csv` (confirmado: `status`, número de iterações, tentativas, reparos, pistas preservadas e tabuleiro final idênticos), mas os **tempos diferem**,
porque o tempo de parede varia entre execuções:

| Trace | Tempo na reexecução do trace | Tempo na bateria (`raw_*.csv`) |
|---|---|---|
| U01 · LTN + MaxSAT · greedy · semente 0 | 17,29 s | 14,73 s |
| U01 · LBM + MaxSAT · greedy · semente 0 | 1,47 s | 1,36 s |
| H02 · LBM + MaxSAT · degree · semente 0 | 1,13 s | 1,36 s |

Cada trace contém o tabuleiro inicial, o método, a evolução do solver, as violações por regra, o diagnóstico das pistas, a decisão do reparo (com pistas relaxadas e justificativa), o tabuleiro final e a validação.
As células "resetadas" por iteração, pedidas no enunciado, correspondem aqui às **pistas relaxadas** (seção 1). Abaixo, o conteúdo dos três rastros (sem o apêndice de milhares de linhas de energia, disponível nos arquivos `.md` completos de `results/traces/`). Há ainda
dois rastros simples (`E01` e `M01`, LTN + MaxSAT, resolvidos na 1ª iteração, sem violações).

### 4.1 Trace U01 — LTN + MaxSAT (greedy, semente 0): conflito provado e relaxamento de pista

Escolhido por ser um caso de **conflito entre pistas** com o LTN. O tabuleiro tem pistas duplicadas na coluna 1 ((1,1)=2 e (2,1)=2) e outros conflitos dedutivos; o diagnóstico devolveu o núcleo minimal {(1,1), (2,3), (3,4)}. Em verificação suplementar por força bruta, U01 tem quatro núcleos minimais ({(1,1),(2,1)}, {(1,1),(2,3),(2,4)}, {(1,1),(2,3),(3,2)} e {(1,1),(2,3),(3,4)}), todos contendo (1,1); relaxar essa pista elimina todos os conflitos de uma vez.

*Fonte: `results/traces/U01_ltn_maxsat_greedy_s0.md` (e `.json`), conteúdo reproduzido sem o apêndice de energia.*

Tabuleiro inicial:
```
2 . . .
2 . 1 3
. 1 . 2
. . 4 .
```

#### Iteração 0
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

#### Iteração 1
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

**Interpretação.** O LTN recebe um tabuleiro impossível e não converge (6 violações: 2 em cada de R2, R3, R4; R1 e R5 nulas por construção). O diagnóstico prova o conflito por propagação unitária; `greedy` relaxa (1,1), e com o tabuleiro de 6 pistas o LTN resolve em 40 iterações. Validação: 0 violações, 6 de 7 pistas preservadas (o ótimo, `max_clues_keepable = 6`).

### 4.2 Trace U01 — LBM + MaxSAT (greedy, semente 0): o mesmo conflito com outro solver

Mesmo tabuleiro e mesma heurística, para permitir a comparação entre solvers.

*Fonte: `results/traces/U01_lbm_maxsat_greedy_s0.md` (e `.json`), conteúdo reproduzido sem o apêndice de energia.*

Tabuleiro inicial:
```
2 . . .
2 . 1 3
. 1 . 2
. . 4 .
```

#### Iteração 0
Tabuleiro recebido:
```
2 . . .
2 . 1 3
. 1 . 2
. . 4 .
```
Resultado do solver: `iteration_limit` (afirma converged=False, status=iteration_limit, parada=max_steps; violações reavaliadas=1, reportadas pelo solver=1)
Trace do solver (final):
```
restart=2  step=48000  tau=6.098  energy=40  n_viol=4
restart=2  step=48500  tau=6.073  energy=80  n_viol=8
restart=2  step=49000  tau=6.049  energy=40  n_viol=4
restart=2  step=49500  tau=6.024  energy=30  n_viol=3
restart=2  step=50000  tau=6  energy=30  n_viol=3
```
Candidato:
```
1 3 2 4
2 4 1 3
4 1 3 2
3 2 4 1
```
Violações: 1 (hard 0, soft 1) {'R5': 1}
Evidência sobre as pistas: **conflito provado** (unit_propagation) — núcleo minimal {(1,1), (2,3), (3,4)}

Pistas elegíveis (núcleo do conflito):
| pista | grau | pontuação |
|---|---|---|
| (1, 1) | 1 | 0 |
| (2, 3) | 0 | 1 |
| (3, 4) | 0 | 1 |

Seleção: heurística 'greedy' escolheu 1 pista(s) do núcleo de conflito provado [(1, 1), (2, 3), (3, 4)]; pistas fora do núcleo não são elegíveis
Pista relaxada: (1, 1) = 2 — justificativa: proven_conflict (unit_propagation)
Violações antes → depois do reparo: 1 → 0

Decisão: **relax** — relaxadas [[1, 1]] por conflito provado (núcleo minimal de pistas conflitantes {(1,1)=2, (2,3)=1, (3,4)=2}: R1–R4 + estas pistas é insatisfatível (refutação por unit_propagation).)
Estado: `repaired`

#### Iteração 1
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
restart=1  step=31000  tau=7  energy=20  n_viol=2
restart=1  step=31500  tau=6.971  energy=60  n_viol=6
restart=1  step=32000  tau=6.943  energy=50  n_viol=5
restart=1  step=32500  tau=6.915  energy=90  n_viol=9
restart=1  step=32952  tau=6.89  energy=0  n_viol=0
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

**Interpretação.** Diferentemente do LTN, o candidato do LBM no 1º passo tem 1 única violação, e em R5 (a pista contradita), seguindo o padrão da seção 3.1.5. O mesmo núcleo {(1,1), (2,3), (3,4)} é provado e a mesma pista (1,1) é relaxada; o LBM resolve na 2ª iteração. Mesmo resultado final, 6/7 pistas, mas com o custo de ≈ 233.000 propostas de Metropolis-Hastings contra 2.040 passos de gradiente no LTN (**unidades não comparáveis**).

### 4.3 Trace H02 — LBM + MaxSAT (degree, semente 0): falha de busca, pistas consistentes, nenhuma pista relaxada

Escolhido por ilustrar o caso do **benchmark principal**: a falha do LBM puro (que aparece nas 6 execuções da seção 3.3a) e o reparo por reinício.

*Fonte: `results/traces/H02_lbm_maxsat_degree_s0.md` (e `.json`), conteúdo reproduzido sem o apêndice de energia.*

Tabuleiro inicial:
```
. 3 2 .
. . . .
. . . .
. . 1 4
```

#### Iteração 0
Tabuleiro recebido:
```
. 3 2 .
. . . .
. . . .
. . 1 4
```
Resultado do solver: `iteration_limit` (afirma converged=False, status=iteration_limit, parada=max_steps; violações reavaliadas=1, reportadas pelo solver=1)
Trace do solver (final):
```
restart=2  step=48000  tau=6.098  energy=10  n_viol=1
restart=2  step=48500  tau=6.073  energy=10  n_viol=1
restart=2  step=49000  tau=6.049  energy=10  n_viol=1
restart=2  step=49500  tau=6.024  energy=10  n_viol=1
restart=2  step=50000  tau=6  energy=10  n_viol=1
```
Candidato:
```
2 3 4 1
1 4 3 2
4 1 2 3
3 2 1 4
```
Violações: 1 (hard 0, soft 1) {'R5': 1}
Evidência sobre as pistas: **consistentes** — R1–R4 + pistas é satisfatível: não há conflito entre as pistas; falha do solver não é inconsistência.

Decisão: **retry** — solver não achou solução (iteration_limit); pistas consistentes (R1–R4 + pistas é satisfatível): nenhuma pista relaxada; tentando outra semente
Estado: `retry_new_seed`

#### Iteração 1
Tabuleiro recebido:
```
. 3 2 .
. . . .
. . . .
. . 1 4
```
Resultado do solver: `valid_solution` (afirma converged=True, status=converged, parada=solved; violações reavaliadas=0, reportadas pelo solver=0)
Trace do solver (final):
```
restart=0  step=46000  tau=6.198  energy=80  n_viol=8
restart=0  step=46500  tau=6.173  energy=40  n_viol=4
restart=0  step=47000  tau=6.148  energy=40  n_viol=4
restart=0  step=47500  tau=6.123  energy=40  n_viol=4
restart=0  step=47940  tau=6.101  energy=0  n_viol=0
```
Candidato:
```
4 3 2 1
2 1 4 3
1 4 3 2
3 2 1 4
```
Violações: 0 (hard 0, soft 0) {}

Decisão: **stop** — candidato reavaliado com 0 violações em R1–R5
Estado: `solved`

**Final:** `solved`, reparos: 0, pistas preservadas: 4/4
Motivo: candidato reavaliado com 0 violações em R1–R5
Pistas originais provadamente inconsistentes: False
```
4 3 2 1
2 1 4 3
1 4 3 2
3 2 1 4
```

**Interpretação.** O LBM não resolve na 1ª tentativa (`iteration_limit`), com um candidato que viola uma pista (R5). O diagnóstico conclui que as pistas são **consistentes**; logo, **nenhuma pista é relaxada** e `degree` não é invocada. O laço apenas
reexecuta com outra semente, e a 2ª tentativa resolve, com todas as 4 pistas preservadas e 0 violações. Este é o efeito de reinício descrito na seção 2.5.3.

## 5. Limitações

* O LTN pode falhar em tabuleiros esparsos mesmo com pistas consistentes (U05); o LBM falha em
  parte das execuções por inferência estocástica (hard). O reparo **não** relaxa pista por isso, e portanto não corrige a falha do LTN em U05.
* Solução única em todo o principal: a pergunta "solução idêntica?" é pouco discriminante.
* A dificuldade é lógica (profundidade), proposta deste trabalho, não validada contra a
  literatura nem contra o comportamento dos solvers, e está confundida com o número de pistas e com o número de quase-soluções.
* O suplementar é sintético (12 instâncias geradas), e **uma só instância (U05)** responde por todas as falhas de LTN + MaxSAT; os contrastes entre heurísticas dependem dela.
* `time_limit_s` não interrompe uma execução em curso; `timeout` só ocorre entre tentativas.
* Poucas observações (30 instâncias × 3 sementes); tempos dependem da máquina e do número
  de *threads* do torch (aqui, 2 vCPUs); sementes iguais em LTN e LBM não equivalem a trajetórias iguais. Não foram aplicados testes estatísticos.
* O ambiente efetivo (Python 3.13.18, torch 2.15.0+cu132 rodando em CPU, numpy 2.5.5, pandas 3.1.2) difere das versões de referência de desenvolvimento (Python 3.12.3, numpy 2.5.4, pandas 3.0.6); não se declara compatibilidade com versões não testadas.
* Os resultados valem para os parâmetros padrão, sem ajuste por método; outros parâmetros
  podem alterar as conclusões. A calibração do LBM (`docs/LBM.md`, seção 5) usou poucos tabuleiros de teste; este documento não reaudita se algum deles coincide com instâncias do benchmark.
* O LBM implementado não tem unidades ocultas nem pesos aprendidos (apenas o termo lógico de energia), então "estende uma RBM" vale só em sentido limitado.
* O experimento do tabuleiro vazio (pergunta 10) é complementar e não integra a bateria oficial. A extensão 9×9 (`sudoku_9x9/`, bônus) tem README, testes e experimento próprios e **não** entra nas tabelas deste documento; o relatório em formato SBC (`relatorio.pdf`) resume este documento.
* Os rastros são reexecuções (mesmo resultado, tempos diferentes), e não os registros originais da bateria.
* Os **cálculos suplementares** (diferenças de células nas falhas do LBM, enumeração das 288 grades e contagem de quase-soluções, núcleos minimais do U01, soluções do tabuleiro relaxado do U05 e razões de tempo) são reproduzidos por `scripts/supplementary_analysis.py`, que lê apenas dados versionados e grava `results/supplementary/*.csv` e `summary.txt` (`--check` compara com os arquivos versionados). **Não fazem parte das tabelas oficiais** (`results/tables/*.csv`, reproduzíveis por `summarize`). As estatísticas descritivas (r de Pearson entre quase-soluções e falhas, n = 30) usam o mesmo script.

## 6. Conclusão

Com base nas 936 execuções oficiais e na verificação independente das soluções, os dados sustentam as seguintes afirmações, todas limitadas ao ambiente e ao benchmark descritos:

1. **No benchmark principal, os dois métodos chegam à mesma solução quando ambos resolvem** (84 de 84 pares, 0 células diferentes). O **LTN foi mais confiável** (90/90 contra 84/90) e mais estável entre sementes, e o **LBM foi mais rápido** (mediana 4,1 vezes, 79 de 84 pares). As 6 falhas do LBM concentram-se nas instâncias difíceis e consistem em grades válidas que contradizem uma pista.
2. **O reparo, no benchmark principal, funciona como reinício**: levou o LBM de 84 a 90 de 90 sem relaxar nenhuma pista, e não alterou o LTN. As três heurísticas são indistinguíveis ali, porque nunca são invocadas.
3. **No benchmark suplementar, o relaxamento simbólico é necessário e funciona**: o LBM resolveu 108/108 e o LTN 101/108. `degree` e `greedy` preservaram mais pistas do que `random` (5,31 e 5,19 contra 5,00, por solver) e atingiram o ótimo com mais frequência; `random` resolveu duas execuções a mais no LTN, às custas de relaxar mais pistas do que o necessário.
4. **O limite do mecanismo de reparo ficou explícito em U05**: quando o ótimo simbólico já foi atingido, as pistas são consistentes e o solver neural ainda falha, nada mais é relaxado, e o LTN permanece preso no mesmo candidato inválido. As 13 falhas estão preservadas nos CSVs.
5. Os dois mecanismos de raciocínio exibem **modos de falha diferentes**: o LBM, uma grade válida com uma pista violada (R5); o LTN, resíduos distribuídos em R2–R4. Pela assimetria das saídas, R1 e R5 não são comparáveis entre eles.

Essas conclusões descrevem esta amostra (30 + 12 instâncias, 3 sementes, parâmetros padrão) e **não** estabelecem superioridade geral de um método. Os pontos que dependem de hipóteses não testadas (a causa do atrator do LTN em U05, o mínimo local do LBM, e a relação com o número de quase-soluções) foram marcados como tal.

## 7. Referências

Fontes efetivamente utilizadas ou citadas neste trabalho:

- Enunciado do Trabalho 3 (`ENUNCIADO.pdf`): especificação do problema, da KB (R1–R5), das métricas e das perguntas de comparação.
- Tran, S., Mota, E., & d'Avila Garcez, A. (2026). *Reasoning in Neurosymbolic AI: Logical Boltzmann Machines*. Base conceitual do LBM indicada no enunciado (energia lógica sobre as unidades visíveis).
- Badreddine et al. (2022). Logic Tensor Networks. *AI*, 303. Semântica fuzzy e operadores usados no LTN (`sudoku/ltn_solver.py`).
- LTNtorch 1.0.2, implementação de LTN em PyTorch (<https://github.com/logictensornetworks/ltn>), utilizada no solver LTN.

Declaração de uso de ferramenta: um assistente de IA (Claude, da Anthropic) foi usado na implementação, na revisão, na execução dos experimentos e na redação da documentação. Os números deste documento vêm dos arquivos de `results/` e foram conferidos contra eles.
