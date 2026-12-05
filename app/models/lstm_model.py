"""Arquitectura LSTM.

Salida   : 6 valores (proyeccion directa de los 6 meses siguientes) como cambio respecto al mismo mes del anio anterior.
Entrada  : (12 meses, 3 caracteristicas) = [log-importe en z-score, sin(mes), cos(mes)]
Capas    : LSTM(u1, return_sequences) -> Dropout(0.1) -> LSTM(u2) -> Dense(16, relu) -> Dense(6, lineal)
Perdida  : MSE (sobre la variable normalizada)     Optimizador: Adam (lr configurable, clipnorm=1.0)
Regulariz: Dropout + EarlyStopping(patience=15, restore_best_weights) sobre la validacion cronologica.
Los candidatos de hiperparametros se comparan con la perdida de validacion (ultimo 20 % del tramo de
entrenamiento); el conjunto de prueba (30 % mas reciente) no interviene en la seleccion.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import keras  # noqa: E402
from keras import layers  # noqa: E402

CANDIDATES = [
    {"name": "small", "units": (16, 8), "learning_rate": 1e-3, "batch_size": 16},
    {"name": "medium", "units": (32, 16), "learning_rate": 1e-3, "batch_size": 16},
    {"name": "large", "units": (64, 32), "learning_rate": 5e-4, "batch_size": 16},
]
MAX_EPOCHS = 150
PATIENCE = 15


def build_model(window: int, n_features: int, units: tuple[int, int], learning_rate: float, horizon: int = 6) -> keras.Model:
    m = keras.Sequential([
        layers.Input(shape=(window, n_features)),
        layers.LSTM(units[0], return_sequences=True),
        layers.Dropout(0.1),
        layers.LSTM(units[1]),
        layers.Dense(16, activation="relu"),
        layers.Dense(horizon),
    ])
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0), loss="mse")
    return m


def early_stopping() -> keras.callbacks.EarlyStopping:
    return keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
