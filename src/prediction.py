"""
Inference: load model aktif → prediksi ke depan.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from config import MODELS_DIR
from src.feature_engineering import WindowConfig, build_inference_window, prepare_for_training
from src.models.trainer import get_active_run_id


def _load_run(run_id: str):
    """Load model + scaler + config dari direktori run."""
    run_dir = MODELS_DIR / run_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Run {run_id} tidak ada.")
    model = tf.keras.models.load_model(run_dir / "model.keras", compile=False)
    scaler_X = joblib.load(run_dir / "scaler_X.joblib")
    scaler_y = joblib.load(run_dir / "scaler_y.joblib")
    feature_cols = joblib.load(run_dir / "feature_cols.joblib")
    meta = json.loads((run_dir / "meta.json").read_text())
    return model, scaler_X, scaler_y, feature_cols, meta


def forecast_next(
    daily_df: pd.DataFrame,
    *,
    run_id: Optional[str] = None,
) -> pd.DataFrame:
    """Prediksi `horizon` hari ke depan menggunakan run aktif (atau yang dipilih).

    Returns
    -------
    DataFrame dengan kolom: tanggal, prediksi_tiket
    """
    run_id = run_id or get_active_run_id()
    if run_id is None:
        raise RuntimeError(
            "Belum ada model aktif. Latih model di halaman Admin terlebih dahulu."
        )
    model, scaler_X, scaler_y, feature_cols, meta = _load_run(run_id)

    cfg = WindowConfig(
        lookback=meta["config"]["lookback"],
        horizon=meta["config"]["horizon"],
        target_col=meta["config"]["target_col"],
        feature_cols=tuple(feature_cols),
    )
    df_feat, _ = prepare_for_training(daily_df, cfg)
    df_feat = df_feat.dropna(subset=feature_cols)

    X_infer = build_inference_window(df_feat, cfg, scaler_X)
    y_pred_scaled = model.predict(X_infer, verbose=0).flatten()
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_pred = np.clip(y_pred, 0, None)  # Tiket tidak mungkin negatif

    last_date = pd.to_datetime(df_feat["tgl_penjualan"].max())
    future_dates = pd.date_range(
        last_date + pd.Timedelta(days=1), periods=cfg.horizon, freq="D"
    )
    return pd.DataFrame(
        {"tanggal": future_dates, "prediksi_tiket": np.round(y_pred, 1)}
    )
