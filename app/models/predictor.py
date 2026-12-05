"""Inferencia con el modelo ya entrenado (carga unica en memoria; no se entrena al consultar)."""
import json
import threading

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.data.preprocessing import encode, zstats


class ModelNotTrained(Exception):
    pass


class Predictor:
    def __init__(self):
        self._lock = threading.Lock()
        self.model = None
        self.meta: dict | None = None

    def load(self, force: bool = False) -> None:
        s = get_settings()
        with self._lock:
            if self.model is not None and not force:
                return
            if not s.model_path.exists() or not s.metadata_path.exists():
                self.model, self.meta = None, None
                raise ModelNotTrained("Aun no hay un modelo entrenado.")
            from app.models import lstm_model  # noqa: F401  (configura TF antes de importar keras)
            import keras
            self.model = keras.models.load_model(s.model_path, compile=False)
            self.meta = json.loads(s.metadata_path.read_text(encoding="utf-8"))
            self.model(np.zeros((1, s.window, 3), "float32"), training=False)   # calentamiento

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def forecast(self, series: pd.Series, building_id: int, horizon: int) -> tuple[list[tuple[pd.Period, float]], str]:
        """series: importes mensuales continuos (PeriodIndex). Devuelve [(periodo, importe)] y el origen de los estadisticos."""
        self.load()
        s = get_settings()
        W = s.window
        logv = np.log1p(series.to_numpy(dtype=float))
        st = self.meta["building_stats"].get(str(building_id))
        if st:
            mean, std, source = st["mean"], st["std"], "entrenamiento"
        else:
            mean, std = zstats(logv)                      # edificio no visto: estadisticos de su propio historial
            source = "historial del edificio"
        x = encode(logv[-W:], series.index[-W:], mean, std)[None]
        out_z = self.model(x, training=False).numpy().reshape(-1)
        z = x[0, :len(out_z), 0] + out_z                    # mismo mes del anio anterior + cambio (proyeccion directa)
        out = [(series.index[-1] + (h + 1), float(np.expm1(z[h] * std + mean))) for h in range(horizon)]
        return out, source


predictor = Predictor()
