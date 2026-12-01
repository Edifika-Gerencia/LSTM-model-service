from fastapi import APIRouter, Depends

from app.core.security import require_internal_key
from app.models.predictor import ModelNotTrained, predictor

router = APIRouter(tags=["estado"])


@router.get("/health")
def health():
    """Publico: solo indica si el proceso esta vivo (sin datos sensibles)."""
    return {"status": "UP", "service": "edifika-lstm"}


@router.get("/status", dependencies=[Depends(require_internal_key)])
def status():
    try:
        predictor.load()
    except ModelNotTrained:
        pass
    return {"status": "UP", "modelLoaded": predictor.loaded}
