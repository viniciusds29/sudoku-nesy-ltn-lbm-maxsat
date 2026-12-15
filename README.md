# Trabalho 3 — Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT

**Disciplina:** Fundamentos de IA — ICOMP/UFAM · **Professor:** Edjard Mota
**Equipe:** Ana S. B. Silva · Davi T. de Moraes · Gabriel J. L. dos Santos · Sebastian L. Guedes · Vinicius O. de Souza
**Enunciado:** [`ENUNCIADO.pdf`](ENUNCIADO.pdf)
**Análise completa:** [`docs/ANALISE.md`](docs/ANALISE.md) · **Relatório (SBC):** [`relatorio.pdf`](relatorio.pdf) · **Extensão 9×9 (bônus):** [`sudoku_9x9/`](sudoku_9x9/README.md)

---

## 1. Resumo do projeto

O trabalho codifica as regras do Sudoku 4×4 como uma base de conhecimento (KB) proposicional e raciocina
sobre **a mesma KB** de três formas, comparando-as criticamente:

1. **LTN** — raciocínio por diferenciação (gradiente sobre lógica fuzzy);
2. **LBM** — raciocínio por amostragem (*simulated annealing* com Metropolis-Hastings sobre uma energia lógica);
3. **Reparo inspirado em MaxSAT** — raciocínio simbólico que relaxa pistas e reinvoca o solver, com as
   heurísticas `degree`, `random` e `greedy`.

A bateria experimental oficial (936 execuções) foi **executada e verificada**: os resultados estão em
[`results/`](results/) e analisados em [`docs/ANALISE.md`](docs/ANALISE.md).

## 2. Fundamentação resumida

* **KB.** 64 variáveis `x[r,c,k]` ("a célula (r,c) contém k"). R1–R4 (célula, linha, coluna, bloco 2×2)
  somam **448 cláusulas**; R5 acrescenta uma cláusula unitária por pista.
* **LTN (Logic Tensor Networks).** As regras viram fórmulas de lógica fuzzy e os 64 graus de verdade são
  otimizados por gradiente (Adam) com perda `1 − SatAgg(R1..R4) + λ·L_prefilled`. A solução é
  `argmax_k σ(x[r,c,k])`; alta satisfatibilidade fuzzy **não** implica tabuleiro válido, por isso o
  resultado discreto é sempre verificado contra a KB.
* **LBM (Logical Boltzmann Machine).** Cada cláusula vira uma penalidade `φ_i(x) = Π(1 − val(ℓ))` e
  `E(x) = λ Σ φ_i(x)`, definindo `p(x) ∝ exp(−E(x))` sobre `x ∈ {0,1}^64`. É generativo porque define uma
  distribuição de probabilidade cuja massa se concentra nos modelos da KB; amostrar dela gera tabuleiros.
  A inferência é *simulated annealing* com aceitação de **Metropolis-Hastings** (propostas simétricas:
  inverter um bit, reatribuir uma célula, trocar dois bits) — **não** é amostragem de Gibbs. A implementação
  usa só o termo lógico de energia nas unidades visíveis, **sem unidades ocultas nem pesos aprendidos**.
* **Reparo "MaxSAT".** Não é um solver MaxSAT exato: é uma **heurística** que (i) diagnostica, por DPLL e
  núcleo minimal de conflito, se as pistas são *provadamente* inconsistentes com R1–R4; (ii) só então
  relaxa pistas do núcleo escolhidas por `degree`/`random`/`greedy` e reinvoca o solver; (iii) se as pistas
  são consistentes, **não relaxa nada** — apenas reexecuta o solver com outra semente. Falha do solver
  não é tratada como inconsistência das pistas. Difere do fluxograma da Figura 1 do enunciado (que reseta
  células de cláusulas violadas): aqui se relaxam pistas, e só com conflito provado.
  Detalhes: [`docs/MAXSAT.md`](docs/MAXSAT.md).
* **Assimetria LTN × LBM.** O LTN entrega um tabuleiro decodificado por argmax, completo e com as pistas
  sobrescritas, então R1 e R5 não podem ser violadas por ele; o LBM trabalha em 64 bits e pode violá-las.
  Iterações de LTN (passos de gradiente) e de LBM (propostas MH) **não são comparáveis**.

## 3. Arquitetura e organização

```
Trabalho3-Sudoku-NeSyAI/
├── README.md · ENUNCIADO.pdf · relatorio.pdf · relatorio/ (fonte LaTeX SBC) · pytest.ini
├── requirements.txt · requirements-dev.txt · requirements-lock.txt
├── sudoku/               sistema principal 4×4 (entrega obrigatória)
│   ├── kb.py             KB proposicional R1–R5 (448 cláusulas-base) e exportação DIMACS
│   ├── ltn_solver.py     LTN (LTNtorch)
│   ├── lbm_solver.py     LBM (numpy): energia + simulated annealing (Metropolis-Hastings)
│   ├── consistency.py    DPLL + núcleo minimal de conflito entre pistas
│   ├── maxsat_repair.py  laço de reparo e heurísticas degree/random/greedy
│   ├── solvers.py        adaptadores LTNSolver/LBMSolver (interface comum)
│   ├── repair_trace.py   rastros de reparo
│   ├── benchmark.py      geração/validação do benchmark
│   ├── experiments.py    bateria, reavaliação independente, CSV bruto, rastros
│   └── analysis.py       tabelas, comparação par a par LTN×LBM, verificação
├── sudoku_9x9/           extensão 9×9 (bônus; código, testes e experimento próprios)
├── data/                 benchmark_main.csv (30) · benchmark_unsat.csv (12, separado) · manifesto SHA-256
├── scripts/              build_benchmark.py · check_env.py · run_experiments.sh · run_maxsat.py ·
│                         supplementary_analysis.py · validate_ltn.py · validate_lbm.py
├── tests/                284 testes (KB, LTN, LBM, MaxSAT, consistência, benchmark, experimentos)
├── docs/                 ANALISE.md · MAXSAT.md · LBM.md
└── results/              resultados oficiais: raw_main.csv · raw_unsat.csv · tables/ · tables.md ·
                          traces/ · verify.txt · env.json · params.json · logs de testes e da bateria
                          complementares (fora das 936 execuções): supplementary/ · validate_lbm_generate.*
```

## 4. Métodos implementados

| Método | Módulo | Descrição |
|---|---|---|
| `ltn` | `sudoku/ltn_solver.py` | LTNtorch, otimização por Adam, extração por argmax com pistas sobrescritas |
| `lbm` | `sudoku/lbm_solver.py` | energia lógica + SA com Metropolis-Hastings, reinícios |
| `ltn+maxsat`, `lbm+maxsat` | `sudoku/maxsat_repair.py` | laço de reparo com diagnóstico de consistência e heurísticas `degree`, `random`, `greedy` |

## 5. Dependências

Python, PyTorch, **LTNtorch 1.0.2** (importado como `import ltn`), NumPy, SciPy, pandas; para testes,
pytest e python-sat. Especificações em [`requirements.txt`](requirements.txt) e
[`requirements-dev.txt`](requirements-dev.txt); versões efetivamente instaladas em
[`requirements-lock.txt`](requirements-lock.txt). O LBM, o benchmark, a KB e a consistência usam só NumPy/pandas.

> O pacote correto é `LTNtorch`. O pacote PyPI `ltn` é a versão TensorFlow e **não** funciona aqui.

### Ambiente efetivamente utilizado nos resultados oficiais

Execução em **CPU** (`CUDA_VISIBLE_DEVICES=""`), Linux x86_64, 2 vCPUs, 8 GB de RAM (detalhes em
[`results/env.json`](results/env.json)):

| Pacote | Versão |
|---|---|
| Python | **3.13.18** |
| torch | 2.15.0 (build `+cu132` do PyPI, executado em CPU) |
| LTNtorch | 1.0.2 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| pandas | 3.1.2 |
| pytest | 9.2.0 |
| python-sat | 1.9.dev27 (Minisat 2.2) |

As versões de referência de desenvolvimento eram Python 3.12.3, numpy 2.5.4 e pandas 3.0.6. **Python 3.13.18,
numpy 2.5.5 e pandas 3.1.2 diferem delas** e foram os efetivamente usados; outras versões não foram testadas
e não se declara compatibilidade com elas. O build `+cu132` do torch foi usado porque o índice CPU do
PyTorch não estava acessível ao ambiente de execução; recomenda-se instalar a distribuição CPU quando possível.

## 6. Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
# recomendado (evita baixar pacotes CUDA):
# pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt    # inclui requirements.txt
python scripts/check_env.py            # deve terminar com AMBIENTE OK
```

## 7. Execução

```bash
python -m sudoku.kb                    # R1..R4 = 112 cláusulas cada (448 no total), R5 e o total
python3 - <<'PY'
from sudoku.ltn_solver import solve as ltn
from sudoku.lbm_solver import solve as lbm
T = [[1,0,0,0],[0,0,4,0],[0,3,0,0],[0,0,0,2]]
for f in (ltn, lbm):
    r = f(T, seed=0); print(f.__module__, r["converged"], r["n_viol"], r["board"])
PY
python scripts/run_maxsat.py --solver lbm --heuristic greedy --rows 3 5   # reparo em exemplos
```

O LBM é estocástico: neste tabuleiro, com `seed=0`, o LTN converge (0 violações) e o LBM termina **sem convergir**
(1 cláusula violada), o que o campo `converged` reflete. Esta execução isolada **não** é resultado experimental oficial.

Opcional (validação cruzada da KB): `sudoku.kb.write_cnf(build_kb(board), "x.cnf")` gera DIMACS, que pode ser
conferido com Minisat/PySAT.

## 8. Testes

```bash
python -m pytest -m "not slow"     # rápida
python -m pytest -q -ra            # completa (inclui LTN real; exige torch + LTNtorch + python-sat)
python scripts/build_benchmark.py --check    # benchmark versionado == regenerado → True
```

Resultado da suíte completa no ambiente acima: **284 testes aprovados, 0 falhas, 0 ignorados** em 228 s
([`results/pytest_output.txt`](results/pytest_output.txt), [`results/pytest_junit.xml`](results/pytest_junit.xml)).
Os testes da extensão 9×9 são independentes e não entram nessa contagem
(`python -m unittest discover -s sudoku_9x9/tests -t .`; ver [`sudoku_9x9/README.md`](sudoku_9x9/README.md)).

## 9. Reprodução experimental

```bash
export CUDA_VISIBLE_DEVICES=""
./scripts/run_experiments.sh all       # setup + testes + benchmark + bateria + verificação + relatório
# ou etapa a etapa (cada uma retomável; `run` usa --resume):
python -m sudoku.experiments env       --out-dir results
python -m sudoku.experiments run       --suite all --out-dir results --resume
python -m sudoku.experiments verify    --out-dir results      # deve terminar com RESULTADO: OK
python -m sudoku.experiments summarize --out-dir results      # results/tables/*.csv e tables.md
python -m sudoku.experiments traces    --out-dir results --auto   # rastros reais
```

### Cálculos e experimento complementares (fora das 936 execuções oficiais)

```bash
python scripts/supplementary_analysis.py           # grava results/supplementary/*.csv e summary.txt (numpy/pandas)
python scripts/supplementary_analysis.py --check   # confere com os arquivos versionados
python scripts/validate_lbm.py generate --n 300    # LBM a partir do tabuleiro vazio (exige python-sat instalado)
```

`supplementary_analysis.py` lê só dados versionados e reproduz os "cálculos suplementares" de
[`docs/ANALISE.md`](docs/ANALISE.md): as 288 grades válidas, as diferenças de células nas 6 falhas do LBM, as
quase-soluções por instância, os 4 núcleos minimais de U01, o relaxamento de pistas em U05 e as razões de tempo
LTN/LBM. O experimento do tabuleiro vazio (300 amostras, 300 grades válidas, 184 distintas, χ² = 283,7, p = 0,549)
está em [`results/validate_lbm_generate.csv`](results/validate_lbm_generate.csv) e
[`results/validate_lbm_generate.txt`](results/validate_lbm_generate.txt).

**Atenção:** rodar `run`/`all` em um diretório `results/` já preenchido com `--resume` não refaz execuções
gravadas; use outro `--out-dir` para reproduzir do zero sem sobrescrever os resultados oficiais.
No ambiente acima, a bateria completa levou ≈ 49 min e o estágio `report` ≈ 23 s.

**Protocolo:** 30 instâncias (10 fáceis, 10 médias, 10 difíceis; solução única; SHA-256 no manifesto) × sementes
0, 1, 2 × {LTN, LBM, LTN+MaxSAT, LBM+MaxSAT} × heurísticas {degree, random, greedy} nos métodos com reparo = **720**
execuções; mais **216** no conjunto suplementar de 12 tabuleiros insatisfatórios (onde as heurísticas realmente
diferem), totalizando **936**. **Sucesso** = 0 violações de R1–R5 (da KB ativa) e checagem direta do tabuleiro; o `converged`
do solver nunca decide, e nenhuma falha é descartada. Parâmetros e definições: [`docs/ANALISE.md`](docs/ANALISE.md), seção 2.

## 10. Resumo dos resultados oficiais

Bateria concluída: **936 de 936 execuções**, 0 pendentes. `python -m sudoku.experiments verify` terminou com
`RESULTADO: OK` ([`results/verify.txt`](results/verify.txt)), o que atesta a integridade e a consistência dos
dados, **não** que todas as execuções resolveram o tabuleiro: 13 não resolveram e foram preservadas.

**Benchmark principal** (30 instâncias × 3 sementes; os benchmarks principal e suplementar **não** são agregados):

| Método | Resolvidas / execuções | Taxa | Tempo médio (s) |
|---|---|---|---|
| LTN | 90 / 90 | 100% | 0,60 |
| LBM | 84 / 90 | 93,3% | 0,26 |
| LTN + MaxSAT (cada heurística) | 90 / 90 | 100% | 0,59–0,60 |
| LBM + MaxSAT (cada heurística) | 90 / 90 | 100% | 0,31–0,32 |

Por nível de dificuldade (resolvidas / execuções; 10 instâncias × 3 sementes = 30 por célula):

| Método | Fáceis | Médias | Difíceis |
|---|---|---|---|
| LTN | 30/30 | 30/30 | 30/30 |
| LBM | 30/30 | 30/30 | **24/30** |
| LTN + MaxSAT | 30/30 | 30/30 | 30/30 |
| LBM + MaxSAT | 30/30 | 30/30 | 30/30 |

**Benchmark suplementar insatisfatório** (12 instâncias × 3 sementes):

| Método | Resolvidas / execuções | Taxa |
|---|---|---|
| LTN + MaxSAT | 101 / 108 | 93,5% |
| LBM + MaxSAT | 108 / 108 | 100% |

Pontos principais (detalhes e ressalvas em [`docs/ANALISE.md`](docs/ANALISE.md)):

* Quando LTN e LBM resolvem, chegam à **mesma solução** (84 de 84 pares, 0 células diferentes). O LTN foi mais
  confiável e estável entre sementes; o LBM, mais rápido (79 de 84 pares; razão mediana de tempo LTN/LBM 4,1).
* As 6 falhas do LBM sem reparo (todas em instâncias difíceis) são grades válidas que contradizem uma pista.
* No principal as três heurísticas dão resultados **idênticos**, porque nenhuma pista é relaxada (o reparo age como
  reinício com outra semente). Elas só diferem no suplementar: `degree` e `greedy` preservam mais pistas que `random`.
* As 7 falhas de LTN + MaxSAT estão todas na instância U05 e não são corrigidas pelo reparo.

Limitações principais: no benchmark principal o reparo nunca relaxa pistas; com solução única, "solução idêntica?" só
discrimina quando há falhas; a escala de dificuldade é uma proposta deste trabalho e está confundida com o nº de pistas;
amostras pequenas (3 sementes), sem testes estatísticos; os resultados valem para o ambiente descrito na seção 5.

### Rastros de resolução

Três rastros completos estão reproduzidos em [`docs/ANALISE.md`](docs/ANALISE.md), seção 4 (`U01` com LTN e com LBM, e `H02` com LBM),
a partir de [`results/traces/`](results/traces/). São **reexecuções reais** geradas pelo comando `traces --auto`: reproduzem o resultado
da bateria, mas com tempos diferentes.

## 11. Análise completa

[`docs/ANALISE.md`](docs/ANALISE.md) — metodologia, protocolo, resultados, comparação LTN × LBM (seção 3.1, com as cinco perguntas
do enunciado), heurísticas, discussão das falhas, rastros e limitações. Documentos de apoio:
[`docs/MAXSAT.md`](docs/MAXSAT.md), [`docs/LBM.md`](docs/LBM.md).

## 12. Itens opcionais (bônus)

* **Relatório SBC:** [`relatorio.pdf`](relatorio.pdf) (4 páginas; limite de 6), formatado com o estilo oficial da SBC, baseado nos resultados oficiais e em [`docs/ANALISE.md`](docs/ANALISE.md). Fonte e instruções de compilação em [`relatorio/`](relatorio/LEIAME.md).
* **Sudoku 9×9:** [`sudoku_9x9/`](sudoku_9x9/README.md), extensão separada do sistema 4×4 (KB, verificação independente, solver exato,
  LBM por recozimento simulado, reparo de pistas com as três heurísticas e testes). **Não há versão LTN do 9×9.** Seus resultados
  não se misturam aos das tabelas acima.
