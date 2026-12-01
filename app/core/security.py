"""Control de acceso. El servicio solo es alcanzable desde el backend Java (clave interna)
y el entrenamiento ademas exige un JWT de ADMIN valido (mismo secreto que IAM)."""
import hmac

import jwt
from fastapi import Header, HTTPException

from app.core.config import get_settings


def require_internal_key(x_internal_key: str | None = Header(default=None)) -> None:
    expected = get_settings().ai_internal_key
    if not expected or not x_internal_key or not hmac.compare_digest(x_internal_key, expected):
        raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED", "message": "Llamada no autorizada al servicio de IA."})


def bearer_token(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED", "message": "Falta el token del usuario."})
    return authorization[7:].strip()


def roles_of(token: str) -> list[str]:
    s = get_settings()
    try:
        claims = jwt.decode(token, s.jwt_secret.encode(), algorithms=["HS256", "HS384", "HS512"])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED", "message": "Token invalido o vencido."})
    return [str(r).replace("ROLE_", "") for r in (claims.get("roles") or [])]


def require_admin(authorization: str | None = Header(default=None), x_internal_key: str | None = Header(default=None)) -> str:
    """Devuelve el token del administrador (se reutiliza para leer los gastos por el gateway)."""
    require_internal_key(x_internal_key)
    token = bearer_token(authorization)
    if "SUPERADMIN" not in roles_of(token):
        raise HTTPException(status_code=403, detail={"code": "FORBIDDEN", "message": "Solo el superadministrador puede entrenar el modelo."})
    return token
