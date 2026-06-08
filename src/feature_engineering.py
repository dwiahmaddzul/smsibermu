"""
Feature engineering & windowing untuk model deret waktu (GRU & Bi-LSTM).

Input  : DataFrame agregat harian (kolom: tgl_penjualan, jumlah_tiket, ...).
Output : Numpy array X (shape: [n_samples, lookback, n_features])
                  y (shape: [n_samples, horizon])
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

try:
    import holidays
    _ID_HOLIDAYS = holidays.country_holidays("ID")
except Exception:  # pragma: no cover
    _ID_HOLIDAYS = {}


# =========================================================
# 1) Kalender features
# =========================================================
def add_calendar_features(df: pd.DataFrame, date_col: str = "tgl_penjualan") -> pd.DataFrame:
    """Tambah fitur kalender: hari, bulan, akhir pekan, libur nasional."""
    df = df.copy()
    d = pd.to_datetime(df[date_col])
    df["dayofweek"] = d.dt.dayofweek                  # 0=Senin .. 6=Minggu
    df["bulan"] = d.dt.month
    df["hari_bulan"] = d.dt.day
    df["minggu_tahun"] = d.dt.isocalendar().week.astype(int)
    df["akhir_pekan"] = (df["dayofweek"] >= 5).astype(int)
    df["libur_nasional"] = d.apply(lambda x: int(x in _ID_HOLIDAYS)).values
    return df


def add_lag_features(
    df: pd.DataFrame,
    target_col: str = "jumlah_tiket",
    lags: tuple[int, ...] = (1, 7, 14, 30),
) -> pd.DataFrame:
    """Tambah fitur lag pada kolom target."""
    df = df.copy().sort_values("tgl_penjualan").reset_index(drop=True)
    for lag in lags:
        df[f"{target_col}_lag{lag}"] = df[target_col].shift(lag)
    # Rolling mean fitur
    df[f"{target_col}_ma7"] = df[target_col].rolling(7, min_periods=1).mean()
    df[f"{target_col}_ma30"] = df[target_col].rolling(30, min_periods=1).mean()
    return df


# =========================================================
# 2) Reindex ke deret hari penuh (isi tanggal kosong dengan 0)
# =========================================================
def reindex_full_days(
    df: pd.DataFrame,
    date_col: str = "tgl_penjualan",
    fill_zero_cols: tuple[str, ...] = (
        "jumlah_tiket", "total_penjualan", "total_komisi"
    ),
) -> pd.DataFrame:
    """Pastikan setiap hari ada baris (tanggal kosong → 0 penjualan)."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
    if df.empty:
        return df
    full = pd.date_range(df[date_col].min(), df[date_col].max(), freq="D")
    df = df.set_index(date_col).reindex(full)
    df.index.name = date_col
    for c in fill_zero_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0)
    df = df.reset_index()
    return df


# =========================================================
# 3) Sliding-window generator
# =========================================================
@dataclass
class WindowConfig:
    lookback: int = 30
    horizon: int = 14
    target_col: str = "jumlah_tiket"
    feature_cols: tuple[str, ...] = (
        "jumlah_tiket", "dayofweek", "bulan", "akhir_pekan", "libur_nasional",
        "jumlah_tiket_lag1", "jumlah_tiket_lag7", "jumlah_tiket_ma7",
    )


def build_windows(
    df: pd.DataFrame,
    cfg: WindowConfig,
) -> tuple[np.ndarray, np.ndarray, MinMaxScaler, MinMaxScaler]:
    """Bangun sliding window untuk training.

    Returns
    -------
    X : (n_samples, lookback, n_features)
    y : (n_samples, horizon)
    scaler_X, scaler_y : fitted MinMaxScalers untuk inverse_transform.
    """
    df = df.copy().dropna(subset=list(cfg.feature_cols))
    feats = df[list(cfg.feature_cols)].values.astype("float32")
    target = df[cfg.target_col].values.astype("float32").reshape(-1, 1)

    scaler_X = MinMaxScaler()
    feats_scaled = scaler_X.fit_transform(feats)
    scaler_y = MinMaxScaler()
    target_scaled = scaler_y.fit_transform(target).flatten()

    X, y = [], []
    n = len(df)
    for i in range(n - cfg.lookback - cfg.horizon + 1):
        X.append(feats_scaled[i : i + cfg.lookback])
        y.append(target_scaled[i + cfg.lookback : i + cfg.lookback + cfg.horizon])
    if not X:
        raise ValueError(
            f"Data tidak cukup untuk windowing: butuh minimal "
            f"{cfg.lookback + cfg.horizon} hari, tersedia {n}."
        )
    return np.array(X), np.array(y), scaler_X, scaler_y


def build_inference_window(
    df: pd.DataFrame,
    cfg: WindowConfig,
    scaler_X: MinMaxScaler,
) -> np.ndarray:
    """Ambil `lookback` baris terakhir untuk inference (forecasting maju)."""
    feats = df[list(cfg.feature_cols)].values.astype("float32")
    if len(feats) < cfg.lookback:
        raise ValueError(
            f"Butuh minimal {cfg.lookback} hari historis, tersedia {len(feats)}."
        )
    last = feats[-cfg.lookback:]
    last_scaled = scaler_X.transform(last)
    return last_scaled.reshape(1, cfg.lookback, -1)


def prepare_for_training(
    daily_df: pd.DataFrame,
    cfg: WindowConfig | None = None,
) -> tuple[pd.DataFrame, WindowConfig]:
    """Pipeline lengkap: reindex → kalender → lag.

    Returns DataFrame siap di-window dan WindowConfig final.
    """
    cfg = cfg or WindowConfig()
    df = reindex_full_days(daily_df)
    df = add_calendar_features(df)
    df = add_lag_features(df, target_col=cfg.target_col, lags=(1, 7, 14, 30))
    return df, cfg
