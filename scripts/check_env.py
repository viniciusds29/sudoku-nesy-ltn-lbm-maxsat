"""Pré-checagem do ambiente (rode ANTES dos testes/experimentos).

Confere Python, importações e a identidade do pacote `ltn` (LTNtorch, não o LTN
de TensorFlow). Não instala nada. Sai com código != 0 se algo essencial faltar.
"""
import sys
from importlib import metadata

EXPECTED = {  # versões de referência do desenvolvimento (não são exigência)
    "torch": "2.15.0", "LTNtorch": "1.0.2", "numpy": "2.5.x", "scipy": "1.18.1",
    "pandas": "3.x", "pytest": "9.2.0", "python-sat": "1.9.dev27"}
problems = 0
print(f"Python {sys.version.split()[0]}  (referência: 3.12.3)")
if sys.version_info[:2] != (3, 12):
    print("  AVISO: o projeto foi validado em Python 3.12.x")
for dist, ref in EXPECTED.items():
    try:
        v = metadata.version(dist)
        print(f"  OK     {dist:11s} {v:14s} (referência {ref})")
    except metadata.PackageNotFoundError:
        print(f"  FALTA  {dist:11s} (referência {ref})")
        problems += 1
try:
    import ltn
    assert hasattr(ltn, "Predicate") and hasattr(ltn, "device"), "API de LTN inesperada"
    import torch
    assert "tensorflow" not in (getattr(ltn, "__file__", "") or "").lower()
    print(f"  OK     `import ltn` é o LTNtorch (device={ltn.device}, torch={torch.__version__})")
except Exception as exc:
    print(f"  FALHA  import ltn/torch: {exc}")
    problems += 1
try:
    from pysat.solvers import Minisat22
    print("  OK     pysat.solvers.Minisat22")
except Exception as exc:
    print(f"  FALHA  pysat: {exc}")
    problems += 1
try:
    if metadata.version("LTNtorch") != "1.0.2":
        print("  AVISO: LTNtorch != 1.0.2 (o código usa a API interna da série 1.0.x)")
except metadata.PackageNotFoundError:
    pass
print("\nAMBIENTE", "OK" if problems == 0 else f"INCOMPLETO ({problems} problema(s))")
sys.exit(1 if problems else 0)
