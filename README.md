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

## 10. Resultados experimentais

A avaliação experimental compreendeu 936 execuções, distribuídas entre o benchmark principal e um conjunto suplementar de instâncias insatisfatíveis. Todas as execuções foram concluídas e os resultados foram preservados, incluindo os casos em que os métodos não encontraram uma solução válida.

A verificação automatizada dos resultados foi concluída com `RESULTADO: OK`. Esse procedimento confirma a integridade e a consistência dos dados registrados, não implicando que todas as instâncias tenham sido resolvidas.

### 10.1. Benchmark principal

O benchmark principal contém 30 instâncias, distribuídas igualmente entre três níveis de dificuldade, avaliadas com três sementes aleatórias.

| Método | Soluções válidas | Taxa de sucesso | Tempo médio |
|---|---:|---:|---:|
| LTN | 90/90 | 100% | 0,60 s |
| LBM | 84/90 | 93,3% | 0,26 s |
| LTN + MaxSAT | 90/90 | 100% | 0,59–0,60 s |
| LBM + MaxSAT | 90/90 | 100% | 0,31–0,32 s |

A distribuição dos resultados por nível de dificuldade é apresentada a seguir.

| Método | Fácil | Médio | Difícil |
|---|---:|---:|---:|
| LTN | 30/30 | 30/30 | 30/30 |
| LBM | 30/30 | 30/30 | 24/30 |
| LTN + MaxSAT | 30/30 | 30/30 | 30/30 |
| LBM + MaxSAT | 30/30 | 30/30 | 30/30 |

Os resultados indicam maior taxa de sucesso do LTN em relação à LBM sem reparo, enquanto a LBM apresentou menor tempo médio de execução. A aplicação do mecanismo de reparo permitiu alcançar 100% de sucesso no benchmark principal para ambos os métodos.

### 10.2. Benchmark suplementar

O conjunto suplementar contém 12 instâncias insatisfatíveis, avaliadas com três sementes, totalizando 108 execuções para cada configuração de método.

| Método | Soluções válidas | Taxa de sucesso |
|---|---:|---:|
| LTN + MaxSAT | 101/108 | 93,5% |
| LBM + MaxSAT | 108/108 | 100% |

Esse conjunto também permitiu observar diferenças entre as heurísticas de seleção de pistas. No benchmark principal, nenhuma pista foi relaxada, de modo que as três heurísticas produziram resultados idênticos. As diferenças de comportamento foram observadas no conjunto suplementar, no qual `degree` e `greedy` apresentaram maior preservação de pistas em comparação com `random`.

### 10.3. Comparação entre LTN e LBM

Nas 84 instâncias-semente em que ambos os métodos encontraram soluções válidas, os tabuleiros resultantes foram idênticos, sem diferenças entre células. A LBM apresentou menor tempo de execução em 79 desses 84 pares, com razão mediana entre os tempos de execução de aproximadamente 4,1 em favor da LBM.

As seis falhas da LBM sem reparo ocorreram em instâncias classificadas como difíceis. Nesses casos, as atribuições satisfaziam as restrições estruturais R1–R4, mas violavam uma ou mais pistas de entrada, representadas por R5.

No caso do LTN com reparo, as sete falhas do benchmark suplementar concentraram-se na instância U05. Esses resultados evidenciam que a aplicação do mecanismo de reparo não garante, por si só, a convergência de todos os métodos em todas as instâncias.

Os resultados completos, incluindo métricas por instância, sementes, configurações e falhas, estão disponíveis no diretório [`results/`](results/).

### 10.4. Rastros de resolução

Foram documentados rastros completos de resolução para três casos representativos, contemplando execuções com LTN e LBM e o comportamento do mecanismo de reparo. Os rastros apresentam os estados intermediários, as violações identificadas e os resultados obtidos.

A documentação correspondente encontra-se na seção 4 de [`docs/ANALISE.md`](docs/ANALISE.md), com os registros de execução disponíveis em [`results/traces/`](results/traces/).

### 10.5. Limitações experimentais

Os resultados devem ser interpretados considerando as seguintes limitações:

- O benchmark principal utiliza 30 instâncias de Sudoku 4×4, restringindo a generalização dos resultados para problemas de maior dimensão.
- A avaliação de estabilidade utiliza três sementes aleatórias por instância, número limitado para inferências estatísticas mais abrangentes.
- A classificação de dificuldade adotada é uma definição operacional deste trabalho e está associada à quantidade de pistas fornecidas.
- Como nenhuma pista foi relaxada no benchmark principal, a comparação entre as heurísticas de reparo depende do conjunto suplementar.
- A implementação do mecanismo de reparo utiliza diagnóstico de inconsistência lógica para selecionar pistas a relaxar, diferindo do procedimento de reset de células descrito na Figura 1 do enunciado.
- A causa específica das falhas observadas na instância U05 não foi determinada.

Essas limitações delimitam o alcance das conclusões e indicam possibilidades de investigação futura, especialmente quanto à ampliação dos benchmarks, à análise estatística e à comparação entre diferentes estratégias de reparo.

## 11. Documentação técnica e reprodutibilidade

A documentação complementar apresenta os fundamentos teóricos, as decisões de implementação e os procedimentos utilizados na avaliação experimental.

| Documento | Conteúdo |
|---|---|
| [`docs/ANALISE.md`](docs/ANALISE.md) | Metodologia, protocolo experimental, resultados, comparação LTN × LBM, análise das heurísticas, rastros e limitações. |
| [`docs/MAXSAT.md`](docs/MAXSAT.md) | Formulação e funcionamento do mecanismo de reparo e das heurísticas de seleção. |
| [`docs/LBM.md`](docs/LBM.md) | Formulação da energia lógica, distribuição de probabilidade e procedimento de amostragem. |
| [`relatorio.pdf`](relatorio.pdf) | Relatório acadêmico elaborado conforme o modelo SBC. |
| [`results/env.json`](results/env.json) | Informações sobre o ambiente computacional utilizado. |
| [`results/params.json`](results/params.json) | Parâmetros empregados nas execuções experimentais. |
| [`results/verify.txt`](results/verify.txt) | Registro da verificação de integridade e consistência dos resultados. |

Os scripts de execução, validação e análise estão disponíveis em [`scripts/`](scripts/). As instruções para instalação, execução dos testes e reprodução dos experimentos encontram-se nas seções anteriores deste README.

## 12. Extensões e materiais complementares

### 12.1. Extensão para Sudoku 9×9

Como extensão do projeto, foi desenvolvida uma implementação independente para Sudoku 9×9, disponível em [`sudoku_9x9/`](sudoku_9x9/).

A extensão contempla:

- Representação da base de conhecimento e das restrições do Sudoku 9×9.
- Verificação independente da validade das soluções.
- Solucionador exato.
- Implementação de LBM baseada em recozimento simulado.
- Mecanismo de reparo de pistas com as heurísticas `degree`, `random` e `greedy`.
- Interface de linha de comando e testes automatizados.

A extensão não contempla uma implementação LTN para Sudoku 9×9. Seus experimentos e resultados são independentes do benchmark principal de Sudoku 4×4 e não foram incorporados às métricas comparativas apresentadas neste README.

### 12.2. Relatório acadêmico

O relatório [`relatorio.pdf`](relatorio.pdf) apresenta uma síntese do desenvolvimento e da avaliação do projeto, seguindo o modelo de formatação da Sociedade Brasileira de Computação (SBC). O documento possui quatro páginas, respeitando o limite estabelecido no enunciado.

Os arquivos-fonte e as instruções de compilação estão disponíveis no diretório [`relatorio/`](relatorio/).

## 13. Uso de ferramentas de inteligência artificial

Durante o desenvolvimento deste trabalho, foram utilizadas ferramentas de inteligência artificial generativa como recursos auxiliares em atividades de apoio técnico e documental.

Sua utilização compreendeu, principalmente:

- **Revisão textual:** apoio à correção gramatical, clareza, coesão e adequação da linguagem acadêmica dos documentos.
- **Formatação acadêmica:** auxílio na organização e adequação do relatório às normas e ao modelo de publicação da Sociedade Brasileira de Computação (SBC), incluindo ajustes no código LaTeX.
- **Documentação técnica:** apoio à organização do README, à descrição dos módulos, à elaboração de instruções de instalação e execução e à apresentação dos resultados experimentais.
- **Apoio à programação:** auxílio na interpretação de mensagens de erro, investigação de problemas e discussão de possíveis correções durante o desenvolvimento.
- **Organização e revisão do projeto:** auxílio na estruturação das etapas de desenvolvimento, na elaboração de procedimentos de verificação e na identificação de inconsistências documentais.

As ferramentas de IA foram utilizadas como apoio ao processo de desenvolvimento, sem substituir a análise crítica e a validação dos resultados pela equipe. Os integrantes permanecem responsáveis pelo conteúdo entregue, pelas decisões de implementação, pela interpretação dos resultados e pela veracidade das informações apresentadas.
---

**Instituto de Computação — Universidade Federal do Amazonas (ICOMP/UFAM)**

Disciplina: Fundamentos de Inteligência Artificial  
Professor: Edjard Mota

