"""
Baseline forecasting methods untuk benchmark vs model deep learning.

Setiap fungsi mengikuti signature `forecast_next(daily_df, run_id=None)` sehingga
bisa di-drop-in ke `backtest_walkforward()` di `decision_support.py`.

Posisi narasi (Bab IV proposal):
    Baseline ini bukan competitor — melainkan **justifikasi** pilihan model
    deep learning. Klaim yang divalidasi: "GRU/Bi-LSTM lebih akurat
    dibanding metode naif (SNaive, MA-7) dan klasik (Holt-Winters) pada
    kasus ini."

Metode:
    1. Seasonal Naive (period=7)   — besok = 7 hari yang lalu
    2. Moving Average (7-hari)     — prediksi flat = rata2 7 hari terakhir
    3. Holt-Winters (ETS)          — exponential smoothing + seasonality 7
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _next_dates(daily_df: pd.DataFrame, horizon: int) -> pd.DatetimeIndex:
    """Generate sequence tanggal H hari setelah hari terakhir di daily_df."""
    last_date = pd.to_datetime(daily_df["tgl_penjualan"].max())
    return pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")


# =========================================================
# 1) Seasonal Naive (period=7)
# =========================================================
def forecast_snaive_7(
    daily_df: pd.DataFrame,
    *,
    run_id: Optional[str] = None,
    horizon: int = 7,
    target_col: str = "jumlah_tiket",
) -> pd.DataFrame:
    """Seasonal Naive — prediksi hari ke-t = nilai 7 hari sebelumnya.

    Baseline paling lemah untuk data dengan pola mingguan. Threshold
    minimum yang harus dilewati oleh model yang lebih kompleks.
    """
    df = daily_df.sort_values("tgl_penjualan").reset_index(drop=True)
    series = df[target_col].astype(float).values

    if len(series) == 0:
        preds = np.zeros(horizon)
    else:
        last_7 = series[-7:] if len(series) >= 7 else series
        preds = np.array([last_7[i % len(last_7)] for i in range(horizon)])

    preds = np.clip(preds, 0, None)
    return pd.DataFrame({
        "tanggal": _next_dates(df, horizon),
        "prediksi_tiket": np.round(preds, 1),
    })


# =========================================================
# 2) Moving Average (7-hari)
# =========================================================
def forecast_ma_7(
    daily_df: pd.DataFrame,
    *,
    run_id: Optional[str] = None,
    horizon: int = 7,
    target_col: str = "jumlah_tiket",
) -> pd.DataFrame:
    """Moving Average 7 — prediksi flat = rata-rata 7 hari terakhir.

    Smoothing sederhana; tidak menangkap pola seasonal sama sekali.
    Mengukur kontribusi 'level' tanpa pattern recognition.
    """
    df = daily_df.sort_values("tgl_penjualan").reset_index(drop=True)
    series = df[target_col].astype(float).values

    if len(series) == 0:
        val = 0.0
    else:
        window = series[-7:] if len(series) >= 7 else series
        val = float(np.mean(window))

    preds = np.clip(np.full(horizon, val), 0, None)
    return pd.DataFrame({
        "tanggal": _next_dates(df, horizon),
        "prediksi_tiket": np.round(preds, 1),
    })


# =========================================================
# 3) Holt-Winters (Triple Exponential Smoothing)
# =========================================================
def forecast_holt_winters(
    daily_df: pd.DataFrame,
    *,
    run_id: Optional[str] = None,
    horizon: int = 7,
    target_col: str = "jumlah_tiket",
    seasonal_periods: int = 7,
) -> pd.DataFrame:
    """Holt-Winters Triple Exponential Smoothing dengan pola mingguan.

    Klasik time-series — menangkap level, trend, dan seasonality. Sering
    jadi baseline 'terkuat' dalam paper forecasting sebelum era deep learning.

    Fallback: jika statsmodels tidak terinstall atau data terlalu pendek,
    auto-fallback ke MA-7 supaya benchmark tidak crash.
    """
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
    except ImportError:
        return forecast_ma_7(daily_df, horizon=horizon, target_col=target_col)

    df = daily_df.sort_values("tgl_penjualan").reset_index(drop=True)
    series = df[target_col].astype(float).values

    # HW butuh minimum 2 musim (idealnya 2-3). Fallback bila terlalu pendek.
    if len(series) < seasonal_periods * 2:
        return forecast_ma_7(df, horizon=horizon, target_col=target_col)

    try:
        model = ExponentialSmoothing(
            series,
            seasonal_periods=seasonal_periods,
            trend="add",
            seasonal="add",
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True)
        preds = np.array(fit.forecast(horizon))
    except Exception:
        # Optimisasi gagal — fallback ke MA-7
        return forecast_ma_7(df, horizon=horizon, target_col=target_col)

    preds = np.clip(preds, 0, None)
    return pd.DataFrame({
        "tanggal": _next_dates(df, horizon),
        "prediksi_tiket": np.round(preds, 1),
    })


# =========================================================
# Registry — dipakai panel Benchmark di Admin page
# =========================================================
BASELINES = {
    "Seasonal Naive (7-hari)": forecast_snaive_7,
    "Moving Average (7-hari)": forecast_ma_7,
    "Holt-Winters (ETS)": forecast_holt_winters,
}
