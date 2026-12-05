"""Entrenamiento y evaluacion. Se ejecuta bajo demanda (no en cada consulta de prediccion)."""
import json
import logging
import os
import threading
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.data.preprocessing import N_FEATURES, CleanReport, continuous_series, encode, make_windows, zstats
from app.models import lstm_model

log = logging.getLogger("edifika.ai.training")
_lock = threading.Lock()
STATE: dict = {"status": "idle"}   # idle | running | done | failed


class InsufficientDataError(Exception):
    def __init__(self, message: str, detail: dict | None = None):
        super().__init__(message)
        self.detail = detail or {}


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((y - y.mean()) ** 2))
    return {"mae": round(float(np.mean(np.abs(err))), 2), "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "r2": round(1 - ss_res / ss_tot, 4) if ss_tot > 0 else None}


def train(monthly: pd.DataFrame, report: CleanReport | None = None, synthetic: bool = False) -> dict:
    """monthly: columnas building_id, period (Period[M]), amount. Devuelve y guarda los metadatos."""
    s = get_settings()
    W = s.window
    report = report or CleanReport()
    np.random.seed(s.seed)
    import keras
    keras.utils.set_random_seed(s.seed)

    skipped, per_b = [], {}
    for b in sorted(monthly["building_id"].unique()):
        ser = continuous_series(monthly, int(b), s.max_gap_fill, report)
        if len(ser) < s.min_months_train:
            skipped.append({"buildingId": int(b), "months": int(len(ser)), "required": s.min_months_train})
            continue
        per_b[int(b)] = ser
    if not per_b:
        raise InsufficientDataError(
            f"Ningun edificio tiene el historial minimo ({s.min_months_train} meses consecutivos de gastos).",
            {"required_months": s.min_months_train, "buildings": skipped})

    Hn = s.max_horizon
    Xtr, ytr, Xva, yva, Xte, yte = [], [], [], [], [], []
    test_ctx, stats, b_ranges = [], {}, {}
    for b, ser in per_b.items():
        n = len(ser)
        logv = np.log1p(ser.to_numpy(dtype=float))
        train_end = int(np.floor(s.train_ratio * n))    # meses [0, train_end) = 70 % mas antiguo
        mean, std = zstats(logv[:train_end])            # estadisticos SOLO con entrenamiento
        feats = encode(logv, ser.index, mean, std)
        stats[str(b)] = {"mean": mean, "std": std, "lastPeriod": str(ser.index[-1])}
        b_ranges[b] = (str(ser.index[0]), str(ser.index[train_end - 1]), str(ser.index[train_end]), str(ser.index[-1]))
        # entrenamiento: ventana y horizonte completos dentro de los meses de entrenamiento
        X, y, _ = make_windows(feats, W, Hn, W, train_end - Hn)
        n_val = max(1, int(round(0.2 * len(X))))        # validacion cronologica: ultimos ventanas del tramo
        Xtr.append(X[:-n_val]); ytr.append(y[:-n_val]); Xva.append(X[-n_val:]); yva.append(y[-n_val:])
        # prueba: objetivos solo en el 30 % mas reciente (ningun mes objetivo cae en el tramo de entrenamiento)
        X2, y2, ts = make_windows(feats, W, Hn, train_end, n - Hn)
        Xte.append(X2); yte.append(y2)
        vals = ser.to_numpy(dtype=float)
        for t in ts:
            test_ctx.append({"b": b, "mean": mean, "std": std,
                             "actual": vals[t:t + Hn],
                             "last": np.full(Hn, vals[t - 1]),
                             "avg": np.full(Hn, vals[t - W:t].mean()),
                             "seasonal": vals[[t + h - 12 for h in range(Hn)]]})
    Xtr, ytr, Xva, yva, Xte, yte = (np.concatenate(a) for a in (Xtr, ytr, Xva, yva, Xte, yte))
    if len(Xte) == 0 or len(Xtr) < 8:
        raise InsufficientDataError("No hay suficientes ventanas para entrenar y evaluar: con un solo edificio se necesitan al menos 40 meses de gastos; con varios, 30 cada uno.", {"train": int(len(Xtr)), "test": int(len(Xte))})

    # --- seleccion de hiperparametros por perdida de validacion ---
    trials, best = [], None
    for cand in lstm_model.CANDIDATES:
        keras.utils.set_random_seed(s.seed)
        m = lstm_model.build_model(W, N_FEATURES, cand["units"], cand["learning_rate"], Hn)
        h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=lstm_model.MAX_EPOCHS, batch_size=cand["batch_size"],
                  callbacks=[lstm_model.early_stopping()], verbose=0, shuffle=True)
        vl = float(min(h.history["val_loss"]))
        trials.append({**cand, "units": list(cand["units"]), "val_loss": round(vl, 5), "epochs_run": len(h.history["loss"])})
        log.info("candidato %s val_loss=%.5f epocas=%d", cand["name"], vl, len(h.history["loss"]))
        if best is None or vl < best[0]:
            best = (vl, cand, m, len(h.history["loss"]))
    _, cand, model, epochs_run = best

    # --- evaluacion en unidades monetarias sobre el 30 % mas reciente (todos los horizontes 1..6) ---
    pz = Xte[:, :Hn, 0] + model.predict(Xte, verbose=0)    # mismo mes del anio anterior + salida
    mean = np.array([c["mean"] for c in test_ctx])[:, None]; std = np.array([c["std"] for c in test_ctx])[:, None]
    pred = np.expm1(pz * std + mean)
    actual = np.stack([c["actual"] for c in test_ctx])
    base = {k: np.stack([c[key] for c in test_ctx]) for k, key in
            (("last_value", "last"), ("moving_average_12", "avg"), ("seasonal_naive", "seasonal"))}
    flat = lambda a: a.reshape(-1)  # noqa: E731
    res = {
        "lstm": _metrics(flat(actual), flat(pred)),
        "baselines": {k: _metrics(flat(actual), flat(v)) for k, v in base.items()},
    }
    best_base = min(res["baselines"].items(), key=lambda kv: kv[1]["mae"])
    res["improves_on_best_baseline"] = bool(res["lstm"]["mae"] < best_base[1]["mae"])
    res["best_baseline"] = best_base[0]
    # error relativo por horizonte (en escala log): da bandas proporcionales al tamano de cada edificio
    log_err = np.log1p(pred) - np.log1p(actual)
    log_rmse_h = [round(float(np.sqrt(np.mean(log_err[:, h] ** 2))), 4) for h in range(Hn)]
    per_building = []
    for b in per_b:
        idx = [i for i, c in enumerate(test_ctx) if c["b"] == b]
        per_building.append({"buildingId": b, "test_windows": len(idx),
                             "mae": round(float(np.mean(np.abs(pred[idx] - actual[idx]))), 2)})
    bb = base[res["best_baseline"]]
    res["by_horizon"] = [{"horizon": h + 1, "lstm_mae": round(float(np.mean(np.abs(pred[:, h] - actual[:, h]))), 2),
                          "best_baseline_mae": round(float(np.mean(np.abs(bb[:, h] - actual[:, h]))), 2)} for h in range(Hn)]

    os.makedirs(s.artifacts_dir, exist_ok=True)
    tmp = s.model_path.with_suffix(".tmp.keras")
    model.save(tmp)
    os.replace(tmp, s.model_path)
    meta = {
        "version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "syntheticData": synthetic,
        "currency": s.currency,
        "architecture": {"window": W, "features": ["log1p(importe) en z-score", "sin(mes)", "cos(mes)"],
                         "target": "cambio respecto al mismo mes del año anterior (solo gastos recurrentes)",
                         "layers": f"LSTM({cand['units'][0]}) > Dropout(0.1) > LSTM({cand['units'][1]}) > Dense(16, relu) > Dense({Hn})",
                         "loss": "mse", "optimizer": "Adam", "learning_rate": cand["learning_rate"],
                         "batch_size": cand["batch_size"], "max_epochs": lstm_model.MAX_EPOCHS,
                         "early_stopping_patience": lstm_model.PATIENCE, "epochs_run": epochs_run, "seed": s.seed},
        "hyperparameter_search": trials,
        "selected": cand["name"],
        "data": {"buildings_used": len(per_b), "buildings_skipped": skipped,
                 "train_windows": int(len(Xtr)), "validation_windows": int(len(Xva)), "test_windows": int(len(Xte)),
                 "split": "70 % de los meses de cada edificio para entrenar / 30 % mas reciente para evaluar; proyeccion directa a 6 meses; las metricas agregan los horizontes 1 a 6",
                 "ranges": {str(b): {"train": [r[0], r[1]], "test": [r[2], r[3]]} for b, r in b_ranges.items()},
                 "cleaning": asdict(report)},
        "metrics": res,
        "metrics_per_building": per_building,
        "residual_rmse": res["lstm"]["rmse"],
        "log_rmse_by_horizon": log_rmse_h,
        "building_stats": stats,
        "limitations": [
            "Los egresos reales son pocos y ruidosos; el LSTM puede no superar a una línea base simple.",
            "Las proyecciones son estimaciones de apoyo, no valores garantizados.",
            "Solo proyecta gastos recurrentes: excluye reparaciones y obras extraordinarias.",
        ] + (["MODELO ENTRENADO CON DATOS SINTÉTICOS: solo válido para probar el pipeline, no para decisiones reales."] if synthetic else []),
    }
    tmp_m = s.metadata_path.with_suffix(".tmp")
    tmp_m.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_m, s.metadata_path)
    return meta


def run_async(job, *args) -> bool:
    """Lanza un entrenamiento en segundo plano. Devuelve False si ya hay uno en curso."""
    if not _lock.acquire(blocking=False):
        return False

    def work():
        STATE.update({"status": "running", "startedAt": datetime.now(timezone.utc).isoformat(), "error": None})
        try:
            meta = job(*args)
            STATE.update({"status": "done", "finishedAt": datetime.now(timezone.utc).isoformat(), "version": meta["version"]})
        except InsufficientDataError as e:
            STATE.update({"status": "failed", "error": str(e), "detail": e.detail})
        except Exception as e:                       # noqa: BLE001  (no se exponen trazas ni datos al cliente)
            log.exception("entrenamiento fallido")
            STATE.update({"status": "failed", "error": f"Error interno al entrenar ({type(e).__name__})."})
        finally:
            _lock.release()

    threading.Thread(target=work, daemon=True).start()
    return True
