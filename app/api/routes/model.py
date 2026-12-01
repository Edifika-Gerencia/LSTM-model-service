import logging

from fastapi import APIRouter, Depends, HTTPException

from app.core.security import require_admin, require_internal_key
from app.data.extraction import ExtractionError, fetch_expenses
from app.data.preprocessing import clean_records
from app.data.synthetic import synthetic_expense_records
from app.models.predictor import ModelNotTrained, predictor
from app.schemas.prediction import TrainRequest
from app.services import training_service as ts

router = APIRouter(prefix="/model", tags=["modelo"])
log = logging.getLogger("edifika.ai.model")

_INFO_KEYS = ("version", "trainedAt", "syntheticData", "currency", "architecture", "hyperparameter_search",
              "selected", "metrics", "metrics_per_building", "limitations")


@router.get("", dependencies=[Depends(require_internal_key)])
def info():
    """Informacion del modelo vigente (sin pesos ni datos de usuarios)."""
    try:
        predictor.load()
    except ModelNotTrained:
        raise HTTPException(404, {"code": "MODEL_NOT_TRAINED",
                                  "message": "Aun no hay un modelo entrenado. Un administrador debe entrenarlo."})
    m = predictor.meta
    out = {k: m[k] for k in _INFO_KEYS}
    out["data"] = {k: v for k, v in m["data"].items() if k != "ranges"}
    out["ranges"] = m["data"]["ranges"]
    return out


@router.get("/train/status", dependencies=[Depends(require_internal_key)])
def train_status():
    return ts.STATE


def _job_real(token: str):
    monthly, rep = clean_records(fetch_expenses(token))
    meta = ts.train(monthly, rep, synthetic=False)
    predictor.load(force=True)
    return meta


def _job_synthetic():
    monthly, rep = clean_records(synthetic_expense_records())
    meta = ts.train(monthly, rep, synthetic=True)
    predictor.load(force=True)
    return meta


@router.post("/train", status_code=202)
def train(body: TrainRequest, token: str = Depends(require_admin)):
    """Entrenamiento controlado: solo ADMIN (JWT) llamado desde el backend Java. Corre en segundo plano."""
    if not body.synthetic:
        try:  # falla rapido si no hay datos o permisos
            monthly, _ = clean_records(fetch_expenses(token))
        except ExtractionError as e:
            raise HTTPException(502, {"code": "EXTRACTION_FAILED", "message": str(e)})
        if monthly.empty:
            raise HTTPException(422, {"code": "INSUFFICIENT_DATA", "message": "No hay gastos registrados (de meses cerrados) para entrenar."})
    started = ts.run_async(_job_synthetic) if body.synthetic else ts.run_async(_job_real, token)
    if not started:
        raise HTTPException(409, {"code": "TRAINING_IN_PROGRESS", "message": "Ya hay un entrenamiento en curso."})
    log.info("entrenamiento solicitado (synthetic=%s)", body.synthetic)
    return {"status": "running", "synthetic": body.synthetic}
