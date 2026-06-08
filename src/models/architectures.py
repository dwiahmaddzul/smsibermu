"""
Arsitektur GRU & Bi-LSTM untuk prediksi penjualan tiket harian.

Sesuai proposal Bab II §2.5: dua model deep learning yang dipilih karena
karakteristik data deret waktu agen tiket: pola mingguan, musiman, dan
event-driven (hari libur, peak season).
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

from config import (
    DEFAULT_BILSTM_UNITS,
    DEFAULT_DROPOUT,
    DEFAULT_GRU_UNITS,
    DEFAULT_LEARNING_RATE,
)


def build_gru(
    lookback: int,
    n_features: int,
    horizon: int,
    *,
    units: int = DEFAULT_GRU_UNITS,
    dropout: float = DEFAULT_DROPOUT,
    lr: float = DEFAULT_LEARNING_RATE,
) -> tf.keras.Model:
    """Arsitektur GRU 2-layer untuk multi-step forecasting."""
    inputs = layers.Input(shape=(lookback, n_features), name="input")
    x = layers.GRU(units, return_sequences=True, name="gru_1")(inputs)
    x = layers.Dropout(dropout)(x)
    x = layers.GRU(units // 2, return_sequences=False, name="gru_2")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(units // 2, activation="relu", name="dense")(x)
    outputs = layers.Dense(horizon, name="forecast")(x)

    model = models.Model(inputs, outputs, name="GRU_Forecaster")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_bilstm(
    lookback: int,
    n_features: int,
    horizon: int,
    *,
    units: int = DEFAULT_BILSTM_UNITS,
    dropout: float = DEFAULT_DROPOUT,
    lr: float = DEFAULT_LEARNING_RATE,
) -> tf.keras.Model:
    """Arsitektur Bi-LSTM 2-layer untuk multi-step forecasting."""
    inputs = layers.Input(shape=(lookback, n_features), name="input")
    x = layers.Bidirectional(
        layers.LSTM(units, return_sequences=True), name="bilstm_1"
    )(inputs)
    x = layers.Dropout(dropout)(x)
    x = layers.Bidirectional(
        layers.LSTM(units // 2, return_sequences=False), name="bilstm_2"
    )(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(units, activation="relu", name="dense")(x)
    outputs = layers.Dense(horizon, name="forecast")(x)

    model = models.Model(inputs, outputs, name="BiLSTM_Forecaster")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"],
    )
    return model


MODEL_BUILDERS = {
    "GRU": build_gru,
    "BiLSTM": build_bilstm,
}
