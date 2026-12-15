#!/usr/bin/env bash
# Execução completa da bateria experimental em um ambiente COM internet (Python 3.12.x).
# Uso: ./scripts/run_experiments.sh [setup|test|bench|run|report|all]   (padrão: all)
# Cada etapa é retomável: `run` usa --resume e não refaz execuções já gravadas.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
PY=${PY:-python3}

setup() {
  $PY -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -r requirements-dev.txt
  pip freeze > requirements-lock.txt          # versões efetivamente instaladas
  python scripts/check_env.py | tee results/check_env.txt
}
activate() { source .venv/bin/activate; }

test_suite() {
  activate
  # Suíte completa (inclui os testes marcados `slow`; não há filtro em pytest.ini).
  python -m pytest -q -ra --durations=10 --junitxml=results/pytest_junit.xml \
    2>&1 | tee results/pytest_output.txt
}

bench() {
  activate
  python scripts/build_benchmark.py --check | tee results/benchmark_check.txt
}

run_all() {
  activate
  python -m sudoku.experiments env --out-dir results > /dev/null
  python -m sudoku.experiments run --suite all --out-dir results --resume \
    2>&1 | tee -a results/run_stdout.txt
}

report() {
  activate
  python -m sudoku.experiments verify    --out-dir results | tee results/verify.txt
  python -m sudoku.experiments summarize --out-dir results
  python -m sudoku.experiments traces    --out-dir results --auto
}

stage=${1:-all}
start=$(date +%s)
case "$stage" in
  setup)  setup ;;
  test)   test_suite ;;
  bench)  bench ;;
  run)    run_all ;;
  report) report ;;
  all)    setup; test_suite; bench; run_all; report ;;
  *) echo "etapa desconhecida: $stage"; exit 2 ;;
esac
end=$(date +%s)
echo "etapa '$stage' concluída em $((end - start)) s" | tee -a results/tempo_total.txt
