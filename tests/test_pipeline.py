import os

os.environ["AI_INTERNAL_KEY"] = "test-key"
os.environ["JWT_SECRET"] = "x" * 48

import jwt
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.data.preprocessing import clean_records, continuous_series, encode, make_windows, zstats
from app.data.synthetic import synthetic_expense_records, synthetic_monthly
from app.models.predictor import predictor
from app.services import prediction_service as ps
from app.services import training_service as ts

TODAY = pd.Timestamp("2026-11-08")


def rec(i, b, date, amount):
    return {"id": i, "buildingId": b, "expenseDate": date, "amount": amount, "category": "OTHER"}


# ---------- preparacion de datos ----------
def test_clean_drops_invalid_duplicates_and_current_month():
    r = [rec(1, 1, "2026-01-10", 100), rec(1, 1, "2026-01-10", 100),  # duplicado por id
         rec(2, 1, "2026-01-20", 50), rec(3, 1, "2026-02-01", -5), rec(4, 1, "no-fecha", 10),
         rec(5, 1, "2026-11-02", 999)]                                  # mes en curso: excluido
    m, rep = clean_records(r, today=TODAY)
    assert rep.duplicates_dropped == 1 and rep.invalid_dropped == 2
    assert len(m) == 1 and m.iloc[0]["amount"] == 150                  # suma mensual por edificio


def test_missing_month_is_interpolated_not_zero_and_long_gap_cuts_series():
    r = [rec(i, 1, d, a) for i, (d, a) in enumerate([("2025-01-05", 100), ("2025-03-05", 300)], 1)]
    m, rep = clean_records(r, today=TODAY)
    s = continuous_series(m, 1, max_gap=2, rep=rep)
    assert len(s) == 3 and rep.interpolated_months == 1 and s.iloc[1] > 0
    r2 = [rec(1, 1, "2025-01-05", 100), rec(2, 1, "2025-08-05", 300), rec(3, 1, "2025-09-05", 310)]
    m2, rep2 = clean_records(r2, today=TODAY)
    s2 = continuous_series(m2, 1, max_gap=2, rep=rep2)
    assert rep2.segments_cut == 1 and len(s2) == 2                      # solo el tramo continuo reciente


def test_windows_are_12_months_and_never_mix_buildings():
    df = synthetic_monthly(n_buildings=2, months=30)
    ser = continuous_series(df, 1, 2)
    logv = np.log1p(ser.to_numpy())
    mean, std = zstats(logv)
    feats = encode(logv, ser.index, mean, std)
    X, y, ts_ = make_windows(feats, 12, 6)
    assert X.shape == (30 - 12 - 6 + 1, 12, 3) and y.shape == (13, 6)
    # objetivo h = z[t+h] - z del mismo mes un anio antes, del MISMO edificio
    assert np.isclose(y[0, 0], feats[12, 0] - feats[0, 0])
    assert np.isclose(y[0, 5], feats[17, 0] - feats[5, 0])


def test_extraordinary_expenses_are_excluded():
    r = [{**rec(i, 1, "2026-01-05", a), "category": c} for i, (c, a) in enumerate(
        [("MAINTENANCE", 500), ("MAINTENANCE", 520), ("MAINTENANCE", 5200), ("REPAIRS", 90), ("INSURANCE", 4000)], 1)]
    m, rep = clean_records(r, today=TODAY)
    assert rep.extraordinary_dropped == 2 and m.iloc[0]["amount"] == 500 + 520 + 4000


def test_zscore_uses_only_training_months(monkeypatch):
    """36 meses -> 70 % = 25 meses de entrenamiento -> estadisticos con 25 meses (no 36)."""
    seen = []

    def spy(v):
        seen.append(len(v))
        raise RuntimeError("stop")        # basta con observar cuantos meses recibe

    monkeypatch.setattr(ts, "zstats", spy)
    with pytest.raises(RuntimeError):
        ts.train(synthetic_monthly(n_buildings=1, months=36), synthetic=True)
    assert seen == [25]


# ---------- entrenamiento, evaluacion, guardado y prediccion ----------
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    s = get_settings()
    s.artifacts_dir = tmp_path_factory.mktemp("artifacts")
    monthly, rep = clean_records(synthetic_expense_records(n_buildings=3, months=30))
    meta = ts.train(monthly, rep, synthetic=True)
    predictor.load(force=True)
    return meta


def test_training_and_metrics(trained):
    m = trained["metrics"]
    assert trained["syntheticData"] is True
    assert m["lstm"]["mae"] > 0 and m["lstm"]["rmse"] >= m["lstm"]["mae"]
    assert {"last_value", "moving_average_12", "seasonal_naive"} <= set(m["baselines"])
    assert trained["data"]["buildings_used"] == 3 and trained["data"]["test_windows"] > 0


def test_model_saved_and_reloaded(trained):
    s = get_settings()
    assert s.model_path.exists() and s.metadata_path.exists()
    predictor.model = None
    predictor.load()
    assert predictor.loaded and predictor.meta["version"] == trained["version"]


def test_prediction_and_latency(trained):
    import time
    recs = synthetic_expense_records(n_buildings=1, months=18)
    t = time.perf_counter()
    r = ps.predict_for_building(recs, 1, 3)
    assert time.perf_counter() - t < 2
    assert len(r.forecast) == 3 and all(f.lower <= f.predictedExpense <= f.upper for f in r.forecast)
    assert r.modelTrainedOnSyntheticData and any("sintéticos" in w for w in r.warnings)


def test_insufficient_data_for_prediction(trained):
    with pytest.raises(ts.InsufficientDataError) as e:
        ps.predict_for_building(synthetic_expense_records(n_buildings=1, months=6), 1, 3)
    assert e.value.detail["available_months"] == 6


def test_prediction_uses_only_requested_building(trained):
    recs = synthetic_expense_records(n_buildings=2, months=18)
    only1 = [r for r in recs if r["buildingId"] == 1]
    a = ps.predict_for_building(recs, 1, 2)
    b = ps.predict_for_building(only1, 1, 2)
    assert [f.predictedExpense for f in a.forecast] == [f.predictedExpense for f in b.forecast]


def test_training_insufficient_data():
    monthly, rep = clean_records(synthetic_expense_records(n_buildings=2, months=10))
    with pytest.raises(ts.InsufficientDataError):
        ts.train(monthly, rep, synthetic=True)


# ---------- API ----------
def _token(roles):
    return jwt.encode({"sub": "a@b.c", "roles": roles}, "x" * 48, algorithm="HS384")


@pytest.fixture
def client(trained):
    from app.main import app
    return TestClient(app)


def test_api_requires_internal_key(client):
    assert client.get("/predictions/demo").status_code == 401
    assert client.get("/predictions/demo", headers={"X-Internal-Key": "mala"}).status_code == 401
    assert client.get("/health").status_code == 200


def test_api_demo_and_model_info(client):
    h = {"X-Internal-Key": "test-key"}
    r = client.get("/predictions/demo?horizon=3", headers=h)
    assert r.status_code == 200 and r.json()["demo"] is True and len(r.json()["forecast"]) == 3
    assert client.get("/model", headers=h).json()["syntheticData"] is True
    assert client.get("/predictions/demo?horizon=99", headers=h).status_code == 422


def test_training_protected(client):
    h = {"X-Internal-Key": "test-key"}
    assert client.post("/model/train", json={"synthetic": True}, headers=h).status_code == 401           # sin token
    r = client.post("/model/train", json={"synthetic": True}, headers={**h, "Authorization": "Bearer " + _token(["ADMIN"])})
    assert r.status_code == 403                                                                          # ni un admin de edificio
    r = client.post("/model/train", json={"synthetic": True}, headers={"Authorization": "Bearer " + _token(["SUPERADMIN"])})
    assert r.status_code == 401                                                                          # sin clave interna


def test_api_insufficient_data_message(client, monkeypatch):
    import app.api.routes.predictions as pr
    monkeypatch.setattr(pr, "fetch_expenses", lambda token, b: [rec(1, b, "2026-10-01", 100)])
    r = client.get("/predictions/buildings/1", headers={"X-Internal-Key": "test-key", "Authorization": "Bearer t"})
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and "12 meses" in r.json()["message"]


def test_without_model_it_trains_by_itself(trained, monkeypatch, tmp_path):
    import app.api.routes.predictions as pr
    from app.main import app
    from app.services import auto_train
    s = get_settings()
    monkeypatch.setattr(s, "artifacts_dir", tmp_path)              # carpeta sin modelo
    monkeypatch.setattr(predictor, "model", None)
    monkeypatch.setattr(auto_train, "_last", 0.0)
    monkeypatch.setattr(ts, "STATE", {"status": "idle"})
    started = []
    monkeypatch.setattr(ts, "run_async", lambda job: started.append(job) or True)
    monkeypatch.setattr(pr, "fetch_expenses", lambda token, b: synthetic_expense_records(n_buildings=1, months=18))
    client, h = TestClient(app), {"X-Internal-Key": "test-key", "Authorization": "Bearer t"}
    r = client.get("/predictions/buildings/1", headers=h)
    assert r.status_code == 503 and r.json()["code"] == "TRAINING" and len(started) == 1
    client.get("/predictions/buildings/1", headers=h)
    assert len(started) == 1                                        # no relanza en cada consulta
