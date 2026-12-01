from pydantic import BaseModel, Field


class HistoryPoint(BaseModel):
    period: str
    amount: float


class ForecastPoint(BaseModel):
    period: str
    predictedExpense: float
    lower: float
    upper: float


class PredictionResponse(BaseModel):
    buildingId: int
    currency: str
    model: str = "LSTM"
    status: str = "success"
    demo: bool = False
    modelTrainedOnSyntheticData: bool
    modelTrainedAt: str
    modelVersion: str
    statsSource: str
    dataUpToPeriod: str
    history: list[HistoryPoint]
    forecast: list[ForecastPoint]
    metrics: dict
    warnings: list[str] = []
    disclaimer: str
    latencyMs: float = 0


class TrainRequest(BaseModel):
    synthetic: bool = Field(default=False, description="Entrena con datos SINTETICOS (solo pruebas tecnicas).")


class ErrorBody(BaseModel):
    code: str
    message: str
    detail: dict = {}
