"""
Training, evaluasi, dan persistence model.

Menyimpan: model (.keras), scaler (.joblib), dan metadata (.json) per run.
Manager dashboard memuat model "current" (file `current.json` menunjuk ke run aktif).
"""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_PATIENCE,
    DEFAULT_VAL_SPLIT,
    MODELS_DIR,
)
from src.feature_engineering import WindowConfig, build_windows, prepare_for_training
from src.models.architectures import MODEL_BUILDERS


@dataclass
class TrainResult:
    run_id: str
    model_type: str        # "GRU" atau "BiLSTM"
    metrics: dict          # MAE, RMSE, MAPE (skala asli)
    history: dict          # history.history (list per epoch)
    config: dict           # WindowConfig + hyperparams
    n_samples: int
    trained_at: str
    artefak_path: str      # path direktori model


# =========================================================
# Evaluasi
# =========================================================
def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE yang tahan-banting terhadap nilai nol (skip baris dengan y=0)."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate(
    y_true_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
    scaler_y: MinMaxScaler,
) -> dict:
    """Inverse scale lalu hitung MAE, RMSE, MAPE pada skala asli."""
    y_true = scaler_y.inverse_transform(y_true_scaled.reshape(-1, 1)).flatten()
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": _mape(y_true, y_pred),
    }


# =========================================================
# Training pipeline
# =========================================================
def train_model(
    daily_df: pd.DataFrame,
    model_type: str = "GRU",
    *,
    lookback: int = 30,
    horizon: int = 14,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    val_split: float = DEFAULT_VAL_SPLIT,
    patience: int = DEFAULT_PATIENCE,
    progress_callback: Optional[Callable[[int, int, dict], None]] = None,
) -> TrainResult:
    """Latih model dari DataFrame agregat harian, simpan artefak.

    progress_callback(epoch, total, logs) dipanggil tiap akhir epoch — berguna
    untuk progress bar Streamlit.
    """
    if model_type not in MODEL_BUILDERS:
        raise ValueError(f"Model tidak dikenal: {model_type}. Pilih GRU / BiLSTM.")

    # 1) Siapkan data
    cfg = WindowConfig(lookback=lookback, horizon=horizon)
    df_feat, cfg = prepare_for_training(daily_df, cfg)
    X, y, scaler_X, scaler_y = build_windows(df_feat, cfg)

    # Train/val split temporal (jangan acak — ini deret waktu!)
    n = len(X)
    n_val = max(int(n * val_split), 1)
    X_train, X_val = X[:-n_val], X[-n_val:]
    y_train, y_val = y[:-n_val], y[-n_val:]

    # 2) Bangun model
    builder = MODEL_BUILDERS[model_type]
    model = builder(
        lookback=cfg.lookback,
        n_features=X.shape[2],
        horizon=cfg.horizon,
    )

    # 3) Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience,
            restore_best_weights=True, verbose=0,
        )
    ]
    if progress_callback is not None:
        class _Cb(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progress_callback(epoch + 1, epochs, logs or {})
        callbacks.append(_Cb())

    # 4) Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )

    # 5) Evaluate on val set
    y_val_pred = model.predict(X_val, verbose=0)
    metrics = evaluate(y_val.flatten(), y_val_pred.flatten(), scaler_y)

    # 6) Persist
    run_id = f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = MODELS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    model.save(run_dir / "model.keras")
    joblib.dump(scaler_X, run_dir / "scaler_X.joblib")
    joblib.dump(scaler_y, run_dir / "scaler_y.joblib")
    joblib.dump(list(cfg.feature_cols), run_dir / "feature_cols.joblib")

    meta = {
        "run_id": run_id,
        "model_type": model_type,
        "metrics": metrics,
        "config": {**asdict(cfg), "epochs": epochs, "batch_size": batch_size},
        "n_samples": int(n),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    history_dict = {k: [float(x) for x in v] for k, v in history.history.items()}
    (run_dir / "history.json").write_text(json.dumps(history_dict, indent=2))

    return TrainResult(
        run_id=run_id,
        model_type=model_type,
        metrics=metrics,
        history=history_dict,
        config=meta["config"],
        n_samples=int(n),
        trained_at=meta["trained_at"],
        artefak_path=str(run_dir),
    )


# =========================================================
# Manajemen run aktif
# =========================================================
def set_active_run(run_id: str) -> None:
    """Tandai run sebagai model aktif untuk dashboard manajer."""
    pointer = MODELS_DIR / "current.json"
    if not (MODELS_DIR / run_id / "model.keras").exists():
        raise FileNotFoundError(f"Run {run_id} tidak ditemukan.")
    pointer.write_text(json.dumps({"active_run_id": run_id}))


def get_active_run_id() -> Optional[str]:
    pointer = MODELS_DIR / "current.json"
    if not pointer.exists():
        return None
    return json.loads(pointer.read_text()).get("active_run_id")


def list_runs() -> list[dict]:
    """List semua run yang sudah dilatih, terbaru di atas."""
    runs = []
    active = get_active_run_id()
    for d in sorted(MODELS_DIR.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        meta_path = d / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        meta["aktif"] = (d.name == active)
        runs.append(meta)
    return runs


def delete_run(run_id: str) -> None:
    """Hapus run (kecuali yang aktif)."""
    if get_active_run_id() == run_id:
        raise ValueError("Tidak bisa hapus run aktif. Aktifkan run lain dulu.")
    target = MODELS_DIR / run_id
    if target.exists():
        shutil.rmtree(target)
