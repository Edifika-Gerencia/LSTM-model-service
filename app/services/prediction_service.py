import logging
import time

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.data.preprocessing import CleanReport, clean_records, continuous_series
from app.data.synthetic import synthetic_monthly
from app.models.predictor import ModelNotTrained, predictor
from app.schemas.prediction import ForecastPoint, HistoryPoint, PredictionResponse
from app.services.training_service import InsufficientDataError

log = logging.getLogger("edifika.ai.prediction")
DISCLAIMER = ("Estimación de apoyo basada en el historial registrado; no es un valor garantizado. "
              "Incluye solo gastos recurrentes (también en los montos reales mostrados): no reparaciones ni obras extraordinarias.")


def _respond(series: pd.Series, building_id: int, horizon: int, demo: bool, t0: float) -> PredictionResponse:
    s = get_settings()
    try:
        predictor.load()
    except ModelNotTrained as e:
        raise InsufficientDataError(str(e), {"reason": "MODEL_NOT_TRAINED"}) from e
    meta = predictor.meta
    pts, source = predictor.forecast(series, building_id, horizon)
    sig = meta.get("log_rmse_by_horizon") or [0.15] * len(pts)
    forecast = []
    for h, (p, v) in enumerate(pts):
        k = 1.96 * sig[min(h, len(sig) - 1)]        # rango ~95 % proporcional al monto (escala log): nunca llega a 0
        lo, hi = float(np.expm1(np.log1p(v) - k)), float(np.expm1(np.log1p(v) + k))
        forecast.append(ForecastPoint(period=str(p), predictedExpense=round(v, 2), lower=round(lo, 2), upper=round(hi, 2)))
    warnings = []
    if meta.get("syntheticData"):
        warnings.append("El modelo fue entrenado con datos sintéticos: la proyección no es válida para decisiones reales.")
    if demo:
        warnings.append("Demostración: el historial mostrado es sintético, no pertenece a ningún edificio real.")
    gap = (pd.Period(pd.Timestamp.today(), "M") - series.index[-1]).n
    if gap > 2:
        warnings.append(f"El último gasto registrado es de hace {gap} meses; la proyección parte de ese punto.")
    if source != "entrenamiento" and not demo:
        warnings.append("Edificio no incluido en el entrenamiento: se normalizó con su propio historial.")
    hist = series.iloc[-24:]
    return PredictionResponse(
        buildingId=building_id, currency=s.currency, demo=demo,
        modelTrainedOnSyntheticData=bool(meta.get("syntheticData")), modelTrainedAt=meta["trainedAt"],
        modelVersion=meta["version"], statsSource=source, dataUpToPeriod=str(series.index[-1]),
        history=[HistoryPoint(period=str(p), amount=round(float(v), 2)) for p, v in hist.items()],
        forecast=forecast, metrics=meta["metrics"], warnings=warnings, disclaimer=DISCLAIMER,
        latencyMs=round((time.perf_counter() - t0) * 1000, 1))


def predict_for_building(records: list[dict], building_id: int, horizon: int) -> PredictionResponse:
    t0 = time.perf_counter()
    s = get_settings()
    own = [r for r in records if r.get("buildingId") == building_id]      # nunca mezclar edificios
    monthly, rep = clean_records(own)
    series = continuous_series(monthly, building_id, s.max_gap_fill, rep) if not monthly.empty else pd.Series(dtype=float)
    if len(series) < s.window:
        raise InsufficientDataError(
            f"El edificio tiene {len(series)} mes(es) cerrados de gastos registrados y se necesitan al menos {s.window} meses consecutivos (el mes en curso no cuenta hasta que termine).",
            {"reason": "INSUFFICIENT_DATA", "available_months": int(len(series)), "required_months": s.window})
    return _respond(series, building_id, horizon, False, t0)


def predict_demo(horizon: int) -> PredictionResponse:
    t0 = time.perf_counter()
    df = synthetic_monthly(n_buildings=1, months=30, seed=99)
    series = continuous_series(df.assign(building_id=0), 0, 2)
    return _respond(series, 0, horizon, True, t0)
