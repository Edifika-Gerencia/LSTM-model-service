"""Preparacion de datos.

Transformaciones (en orden):
 1. Limpieza: se descartan registros sin fecha valida, con importe nulo/<=0 o duplicados (mismo `id`), y los gastos
    EXTRAORDINARIOS (reparaciones y obras): solo se proyectan los recurrentes.
 2. Agregacion: suma de egresos por (edificio, mes calendario). El mes en curso se excluye (esta incompleto).
 3. Meses sin registros dentro del rango: la ausencia NO se interpreta como gasto 0 (no hay forma de saber si
    no hubo gasto o si no se registro). Huecos de hasta `max_gap_fill` meses se interpolan linealmente (en log);
    un hueco mas largo corta la serie y se usa solo el tramo continuo mas reciente.
 4. Transformacion log1p (los egresos son positivos y asimetricos; estabiliza la varianza).
 5. Z-score por edificio con media/desviacion calculadas SOLO con los meses de entrenamiento (sin data leakage).
 6. Caracteristicas por mes: z-score del log-importe + seno/coseno del mes del anio (estacionalidad).
 7. Ventanas moviles de 12 meses -> los 6 meses siguientes (proyeccion DIRECTA, sin recursion); nunca se mezclan edificios.
 8. El objetivo es el cambio respecto al mismo mes del anio anterior; prediccion = ese mes + salida del modelo.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

N_FEATURES = 3


@dataclass
class CleanReport:
    received: int = 0
    invalid_dropped: int = 0
    duplicates_dropped: int = 0
    extraordinary_dropped: int = 0
    interpolated_months: int = 0
    segments_cut: int = 0


def clean_records(records: list[dict], today: pd.Timestamp | None = None) -> tuple[pd.DataFrame, CleanReport]:
    rep = CleanReport(received=len(records))
    if not records:
        return pd.DataFrame(columns=["building_id", "period", "amount"]), rep
    df = pd.DataFrame(records)
    for c in ("buildingId", "amount", "expenseDate", "category"):
        if c not in df:
            df[c] = None
    if "id" in df:
        before = len(df)
        df = df.drop_duplicates(subset="id")
        rep.duplicates_dropped = before - len(df)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["date"] = pd.to_datetime(df["expenseDate"], errors="coerce")
    df["building_id"] = pd.to_numeric(df["buildingId"], errors="coerce")
    ok = df["amount"].gt(0) & df["date"].notna() & df["building_id"].notna() & np.isfinite(df["amount"])
    rep.invalid_dropped = int((~ok).sum())
    df = df[ok].copy()
    df["building_id"] = df["building_id"].astype(int)
    # shortcut: "obra" = mantenimiento de mas de 3 veces la mediana del edificio; usar un campo propio si Payment lo agrega
    maint = df["category"].eq("MAINTENANCE")
    usual = df["amount"].where(maint).groupby(df["building_id"]).transform("median")
    extra = df["category"].eq("REPAIRS") | (maint & df["amount"].gt(3 * usual))
    rep.extraordinary_dropped = int(extra.sum())
    df = df[~extra].copy()
    df["period"] = df["date"].dt.to_period("M")
    current = pd.Period(today if today is not None else pd.Timestamp.today(), "M")
    df = df[df["period"] < current]                       # solo meses cerrados
    out = df.groupby(["building_id", "period"], as_index=False)["amount"].sum()
    return out, rep


def continuous_series(monthly: pd.DataFrame, building_id: int, max_gap: int, rep: CleanReport | None = None) -> pd.Series:
    """Serie mensual continua (indice PeriodIndex) del edificio, tramo mas reciente sin huecos largos."""
    sub = monthly[monthly["building_id"] == building_id].set_index("period")["amount"].sort_index()
    if sub.empty:
        return sub
    full = sub.reindex(pd.period_range(sub.index.min(), sub.index.max(), freq="M"))
    missing = full.isna()
    # tramo mas reciente: se corta antes del ultimo hueco > max_gap
    run, cut_after = 0, -1
    for i, m in enumerate(missing.to_numpy()):
        run = run + 1 if m else 0
        if run > max_gap:
            cut_after = i
    if cut_after >= 0:
        full = full.iloc[cut_after + 1:]
        missing = missing.iloc[cut_after + 1:]
        if rep:
            rep.segments_cut += 1
    full = full.loc[full.first_valid_index():]            # no empezar con NaN
    n_missing = int(full.isna().sum())
    if rep:
        rep.interpolated_months += n_missing
    return np.expm1(np.log1p(full).interpolate(limit_direction="both"))


def month_features(periods: pd.PeriodIndex | list) -> np.ndarray:
    m = np.array([p.month for p in periods], dtype=float)
    return np.stack([np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)], axis=1)


def zstats(log_values: np.ndarray) -> tuple[float, float]:
    mean, std = float(np.mean(log_values)), float(np.std(log_values))
    return mean, (std if std > 1e-8 else 1.0)


def encode(log_values: np.ndarray, periods, mean: float, std: float) -> np.ndarray:
    """(n,) log-importes -> (n, 3) caracteristicas."""
    return np.column_stack([(log_values - mean) / std, month_features(periods)]).astype("float32")


def make_windows(feats: np.ndarray, window: int, horizon: int, first_target: int = 0, last_target: int | None = None):
    """Para cada t: X = feats[t-window:t]; y[h] = z[t+h] - z[t+h-12], h = 0..horizon-1 (requiere window = 12).

    El modelo parte del mismo mes del anio anterior y aprende solo cuanto cambia.
    t va de max(window, first_target) a last_target (por defecto n - horizon)."""
    n = len(feats)
    last = n - horizon if last_target is None else last_target
    ts = list(range(max(window, first_target), last + 1))
    if not ts:
        return np.empty((0, window, feats.shape[1]), "float32"), np.empty((0, horizon), "float32"), []
    X = np.stack([feats[t - window:t] for t in ts])
    anchor = X[:, :horizon, 0]                           # mismos meses, un anio antes
    y = np.stack([feats[t:t + horizon, 0] for t in ts]) - anchor
    return X, y.astype("float32"), ts
