"""Extraccion de gastos. No se accede a la BD de otro servicio: se consulta al servicio Payment
(dueno de la tabla `expenses`) a traves del API Gateway, con el token del administrador."""
import httpx

from app.core.config import get_settings


class ExtractionError(Exception):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def fetch_expenses(token: str, building_id: int | None = None) -> list[dict]:
    """GET /api/v1/payments/expenses[?buildingId=]. Campos usados: id, buildingId, category, amount, expenseDate."""
    s = get_settings()
    params = {"buildingId": building_id} if building_id is not None else {}
    try:
        r = httpx.get(f"{s.gateway_url}/api/v1/payments/expenses", params=params,
                      headers={"Authorization": f"Bearer {token}"}, timeout=15)
    except httpx.HTTPError as e:
        raise ExtractionError(f"No se pudo consultar los gastos: {type(e).__name__}") from e
    if r.status_code in (401, 403):
        raise ExtractionError("Solo el administrador o un propietario del edificio puede ver su proyeccion de gastos.", 403)
    if r.status_code != 200:
        raise ExtractionError(f"El servicio de pagos respondio {r.status_code}.")
    data = r.json()
    return data if isinstance(data, list) else data.get("content", [])
