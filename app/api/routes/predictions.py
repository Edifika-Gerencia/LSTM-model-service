import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Query

from app.core.config import get_settings
from app.core.security import bearer_token, require_internal_key
from app.data.extraction import ExtractionError, fetch_expenses
from app.schemas.prediction import PredictionResponse
from app.services import auto_train, prediction_service as ps
from app.services import training_service as ts
from app.services.training_service import InsufficientDataError

router = APIRouter(prefix="/predictions", tags=["predicciones"], dependencies=[Depends(require_internal_key)])
log = logging.getLogger("edifika.ai.api")
MAX_H = get_settings().max_horizon


def _fail(e: InsufficientDataError) -> HTTPException:
    code = e.detail.get("reason", "INSUFFICIENT_DATA")
    return HTTPException(503 if code == "MODEL_NOT_TRAINED" else 422, {"code": code, "message": str(e), "detail": e.detail})


def _preparing(e: InsufficientDataError) -> HTTPException:
    """Sin modelo: se entrena solo. Si no se puede (pocos datos), se explica por que."""
    if auto_train.start():
        return HTTPException(503, {"code": "TRAINING", "message": "Estamos preparando la proyección por primera vez. Tarda alrededor de un minuto."})
    if ts.STATE.get("status") == "failed":
        return HTTPException(422, {"code": "INSUFFICIENT_DATA", "message": ts.STATE.get("error")})
    return _fail(e)


@router.get("/buildings/{building_id}", response_model=PredictionResponse)
def predict(building_id: int, horizon: int = Query(3, ge=1, le=MAX_H), authorization: str | None = Header(default=None)):
    if building_id < 1:
        raise HTTPException(422, {"code": "INVALID_BUILDING", "message": "Edificio invalido."})
    token = bearer_token(authorization)
    try:
        records = fetch_expenses(token, building_id)  # el permiso lo valida Payment (solo ADMIN ve gastos)
    except ExtractionError as e:
        raise HTTPException(e.status, {"code": "FORBIDDEN" if e.status == 403 else "EXTRACTION_FAILED", "message": str(e)})
    try:
        result = ps.predict_for_building(records, building_id, horizon)
    except InsufficientDataError as e:
        if e.detail.get("reason") == "MODEL_NOT_TRAINED":
            raise _preparing(e)
        raise _fail(e)
    auto_train.retrain_if_new_data(building_id, records)     # en segundo plano; esta respuesta usa el modelo vigente
    return result


@router.get("/demo", response_model=PredictionResponse)
def demo(horizon: int = Query(3, ge=1, le=MAX_H)):
    """Prueba tecnica con una serie sintetica. No corresponde a ningun edificio real."""
    try:
        return ps.predict_demo(horizon)
    except InsufficientDataError as e:
        raise _fail(e)
