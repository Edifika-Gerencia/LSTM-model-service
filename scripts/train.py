"""Entrenamiento por linea de comandos.

  python scripts/train.py --synthetic            # datos sinteticos (solo prueba tecnica)
  python scripts/train.py --token <JWT ADMIN>    # datos reales de Edifika
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.data.extraction import fetch_expenses  # noqa: E402
from app.data.preprocessing import clean_records  # noqa: E402
from app.data.synthetic import synthetic_expense_records  # noqa: E402
from app.services.training_service import InsufficientDataError, train  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--synthetic", action="store_true")
p.add_argument("--token")
a = p.parse_args()
if not a.synthetic and not a.token:
    sys.exit("Indique --synthetic o --token <JWT de ADMIN>.")
records = synthetic_expense_records() if a.synthetic else fetch_expenses(a.token)
monthly, rep = clean_records(records)
try:
    meta = train(monthly, rep, synthetic=a.synthetic)
except InsufficientDataError as e:
    sys.exit(f"{e} {json.dumps(e.detail)}")
print(json.dumps({k: meta[k] for k in ("version", "syntheticData", "selected", "metrics", "data")}, indent=2, default=str))
