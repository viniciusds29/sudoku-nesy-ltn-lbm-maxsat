"""Gera e valida o benchmark (determinístico). Uso: python scripts/build_benchmark.py [--check]

Sem --check: gera data/benchmark_main.csv, data/benchmark_unsat.csv e
data/benchmark_manifest.json. Com --check: só regenera em memória e confirma que
os arquivos versionados são idênticos (reprodutibilidade) e válidos.
"""
import argparse, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sudoku import benchmark as B

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    main_rows, unsat_rows = B.generate_main(), B.generate_unsat()
    errs = B.validate_main(main_rows) + B.validate_unsat(unsat_rows)
    if errs:
        print("FALHA na validação:\n" + "\n".join(errs)); sys.exit(1)
    if args.check:
        with tempfile.TemporaryDirectory() as t:
            B.save_csv(main_rows, Path(t, "m.csv"), B.MAIN_FIELDS)
            B.save_csv(unsat_rows, Path(t, "u.csv"), B.UNSAT_FIELDS)
            ok = (B.sha256_file(Path(t, "m.csv")) == B.sha256_file(DATA / "benchmark_main.csv")
                  and B.sha256_file(Path(t, "u.csv")) == B.sha256_file(DATA / "benchmark_unsat.csv"))
        print("benchmark versionado == regenerado:", ok)
        sys.exit(0 if ok else 1)
    B.save_csv(main_rows, DATA / "benchmark_main.csv", B.MAIN_FIELDS)
    B.save_csv(unsat_rows, DATA / "benchmark_unsat.csv", B.UNSAT_FIELDS)
    (DATA / "benchmark_manifest.json").write_text(json.dumps(
        B.manifest(DATA / "benchmark_main.csv", DATA / "benchmark_unsat.csv"),
        indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(main_rows)} instâncias principais + {len(unsat_rows)} insatisfatíveis; validação OK")


if __name__ == "__main__":
    main()
