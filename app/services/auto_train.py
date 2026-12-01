"""Entrenamiento automatico: sin modelo, o cuando un edificio tiene datos que el modelo aun no vio."""
import logging
import time
from datetime import datetime, timezone

import jwt

from app.core.config import get_settings
from app.data.extraction import fetch_expenses
from app.data.preprocessing import clean_records
from app.models.predictor import predictor
from app.services import training_service as ts

log = logging.getLogger("edifika.ai.auto")
COOLDOWN = 600        # segundos entre intentos automaticos (evita reentrenar en cada consulta)
_last = 0.0


def _job():
    # el modelo es comun a todos los edificios: se leen todos los gastos con un token interno de solo 5 minutos
    token = jwt.encode({"sub": "lstm@edifika.interno", "roles": ["SUPERADMIN"], "exp": int(time.time()) + 300},
                       get_settings().jwt_secret.encode(), algorithm="HS256")
    monthly, report = clean_records(fetch_expenses(token))
    meta = ts.train(monthly, report, synthetic=False)
    predictor.load(force=True)
    return meta


def start() -> bool:
    """True si hay un entrenamiento en curso (recien lanzado o previo)."""
    global _last
    if ts.STATE.get("status") == "running":
        return True
    if time.time() - _last < COOLDOWN:
        return False
    _last = time.time()
    log.info("entrenamiento automatico %s", datetime.now(timezone.utc).isoformat())
    return ts.run_async(_job)


def retrain_if_new_data(building_id: int, records: list[dict]) -> None:
    monthly, _ = clean_records(records)
    if monthly.empty or len(monthly) < get_settings().min_months_train:
        return
    seen = (predictor.meta or {}).get("building_stats", {}).get(str(building_id))
    if seen is None or seen["lastPeriod"] < str(monthly["period"].max()):
        start()
