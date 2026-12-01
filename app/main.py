import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import health, model, predictions

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(title="Edifika LSTM - Proyeccion de gastos", version="1.0.0", docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(health.router)
app.include_router(model.router)
app.include_router(predictions.router)


@app.exception_handler(StarletteHTTPException)
async def http_error(_: Request, exc: StarletteHTTPException):
    d = exc.detail if isinstance(exc.detail, dict) else {"code": "ERROR", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content={"status": "error", **d})


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"status": "error", "code": "VALIDATION_ERROR",
                                                  "message": "Parametros invalidos.",
                                                  "detail": {"fields": [str(e["loc"][-1]) for e in exc.errors()]}})


@app.exception_handler(Exception)
async def unexpected(_: Request, exc: Exception):
    logging.getLogger("edifika.ai").error("error no controlado: %s", type(exc).__name__)  # sin datos sensibles
    return JSONResponse(status_code=500, content={"status": "error", "code": "INTERNAL_ERROR",
                                                  "message": "Error interno del servicio de IA."})
