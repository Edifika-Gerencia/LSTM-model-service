"""Configuracion del servicio. Los secretos vienen del entorno / .env, nunca del codigo."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # .env propio y, como respaldo, el .env compartido de Edifika (JWT_SECRET)
    model_config = SettingsConfigDict(env_file=(ROOT.parent / ".env", ROOT / ".env"), extra="ignore")

    gateway_url: str = "http://localhost:8080"
    jwt_secret: str = ""
    ai_internal_key: str = ""
    ai_port: int = 8090
    currency: str = "PEN"
    artifacts_dir: Path = ROOT / "artifacts"

    # --- Parametros del modelo / datos ---
    window: int = 12              # meses de entrada
    max_horizon: int = 6          # meses maximos a proyectar
    min_months_train: int = 30    # historial minimo por edificio para entrenar y evaluar con ventanas de 12 + 6 meses
    max_gap_fill: int = 2         # meses vacios consecutivos que se interpolan; mas que eso corta la serie
    train_ratio: float = 0.70
    seed: int = 42

    @property
    def model_path(self) -> Path:
        return Path(self.artifacts_dir) / "lstm_model.keras"

    @property
    def metadata_path(self) -> Path:
        return Path(self.artifacts_dir) / "metadata.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
