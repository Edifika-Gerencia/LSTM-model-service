"""Datos SINTETICOS. Solo sirven para comprobar tecnicamente el pipeline; no son historia real
de ningun edificio y los resultados que producen no son validos para produccion."""
import numpy as np
import pandas as pd


def synthetic_monthly(n_buildings: int = 8, months: int = 48, end: str | None = None, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end_p = pd.Period(end, "M") if end else pd.Period(pd.Timestamp.today(), "M") - 1
    periods = pd.period_range(end=end_p, periods=months, freq="M")
    rows = []
    for b in range(1, n_buildings + 1):
        base = rng.uniform(1800, 6500)
        trend = rng.uniform(0.002, 0.012)
        amp = rng.uniform(0.05, 0.18)
        phase = rng.uniform(0, 2 * np.pi)
        for i, p in enumerate(periods):
            seasonal = 1 + amp * np.sin(2 * np.pi * p.month / 12 + phase)
            spike = rng.uniform(1.3, 1.9) if rng.random() < 0.06 else 1.0   # reparaciones ocasionales
            val = base * (1 + trend) ** i * seasonal * spike * rng.lognormal(0, 0.05)
            rows.append({"building_id": b, "period": p, "amount": round(float(val), 2)})
    return pd.DataFrame(rows)


def synthetic_expense_records(**kw) -> list[dict]:
    """Mismo formato que devuelve Payment, para ejercitar tambien la ruta de limpieza."""
    df = synthetic_monthly(**kw)
    return [{"id": i, "buildingId": int(r.building_id), "category": "OTHER", "amount": r.amount,
             "expenseDate": r.period.start_time.date().isoformat()} for i, r in enumerate(df.itertuples(), 1)]
