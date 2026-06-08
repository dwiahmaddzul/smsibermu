"""
Logika pendukung keputusan untuk EMPAT dimensi manajerial CV. Eka Surya
(sesuai Bab I proposal):

    1. Penerimaan Booking (Booking Acceptance)
       — Berapa risiko menerima komitmen booking untuk tanggal X?

    2. Perencanaan Komisi (Commission Planning)
       — Proyeksi pendapatan komisi N hari ke depan untuk cashflow.

    3. Penjadwalan Promosi (Promotion Timing)
       — Identifikasi hari dengan prediksi permintaan rendah → kandidat promo.

    4. Kesiapan Operasional (Operational Readiness)
       — Identifikasi hari peak → tambah staf, siapkan loket ekstra.

Catatan: agen TIDAK mengontrol kapasitas armada/jadwal/tarif (itu domain DLU).
Modul ini hanya memberi sinyal pada KEPUTUSAN YANG DIKONTROL AGEN.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# =========================================================
# Helper umum
# =========================================================
def _ringkasan_statistik(series: pd.Series) -> dict:
    return {
        "rata2": float(series.mean()),
        "median": float(series.median()),
        "p25": float(series.quantile(0.25)),
        "p75": float(series.quantile(0.75)),
        "p90": float(series.quantile(0.90)),
        "min": float(series.min()),
        "max": float(series.max()),
    }


# =========================================================
# 1) Penerimaan Booking
# =========================================================
@dataclass
class BookingAcceptanceSignal:
    tanggal: pd.Timestamp
    prediksi: float
    rata2_historis: float
    persentil_historis: float    # posisi prediksi relatif terhadap histori
    kategori: str                # "RENDAH" / "NORMAL" / "TINGGI" / "SANGAT_TINGGI"
    rekomendasi: str


def signal_booking_acceptance(
    forecast_df: pd.DataFrame,
    historical_daily: pd.DataFrame,
    *,
    target_col_hist: str = "jumlah_tiket",
) -> pd.DataFrame:
    """Untuk tiap hari yang diprediksi, kategorisasi tingkat permintaan
    relatif terhadap distribusi historis."""
    hist = historical_daily[target_col_hist].dropna()
    stats = _ringkasan_statistik(hist)

    def _kategori(pred: float) -> tuple[str, str]:
        if pred <= stats["p25"]:
            return ("RENDAH",
                    "Permintaan diprediksi rendah. Agen aman menerima komitmen booking "
                    "grup tambahan atau menerima tiket OTS (on-the-spot).")
        elif pred <= stats["p75"]:
            return ("NORMAL",
                    "Permintaan diprediksi normal. Terima booking biasa, konfirmasi standar.")
        elif pred <= stats["p90"]:
            return ("TINGGI",
                    "Permintaan diprediksi tinggi. Hati-hati menerima booking grup besar "
                    "tanpa konfirmasi alokasi dari DLU. Disarankan verifikasi terlebih dahulu.")
        else:
            return ("SANGAT_TINGGI",
                    "Permintaan sangat tinggi. Tunda komitmen booking grup baru "
                    "sampai ada konfirmasi alokasi seat/kendaraan dari DLU. "
                    "Risiko overbooking dan wanprestasi tinggi.")

    rows = []
    for _, r in forecast_df.iterrows():
        pred = float(r["prediksi_tiket"])
        kategori, rekom = _kategori(pred)
        # Persentil prediksi terhadap distribusi historis
        pctile = float((hist < pred).mean() * 100)
        rows.append(BookingAcceptanceSignal(
            tanggal=r["tanggal"],
            prediksi=pred,
            rata2_historis=stats["rata2"],
            persentil_historis=pctile,
            kategori=kategori,
            rekomendasi=rekom,
        ))
    return pd.DataFrame([s.__dict__ for s in rows])


# =========================================================
# 2) Perencanaan Komisi
# =========================================================
def projek_komisi(
    forecast_df: pd.DataFrame,
    historical_daily: pd.DataFrame,
    *,
    target_col_hist: str = "jumlah_tiket",
    komisi_col_hist: str = "total_komisi",
) -> pd.DataFrame:
    """Proyeksi komisi harian = prediksi_tiket × (komisi rata2 per tiket historis).

    Cashflow-friendly: agen bisa lihat estimasi penerimaan komisi N hari ke depan.
    """
    hist = historical_daily.copy()
    hist = hist[hist[target_col_hist] > 0]
    if hist.empty:
        komisi_per_tiket = 0.0
    else:
        komisi_per_tiket = float(
            (hist[komisi_col_hist].sum()) / (hist[target_col_hist].sum())
        )

    df = forecast_df.copy()
    df["komisi_per_tiket_estimasi"] = komisi_per_tiket
    df["proyeksi_komisi"] = df["prediksi_tiket"] * komisi_per_tiket
    df["proyeksi_komisi_kumulatif"] = df["proyeksi_komisi"].cumsum()
    return df


# =========================================================
# 3) Penjadwalan Promosi
# =========================================================
def identifikasi_kandidat_promosi(
    forecast_df: pd.DataFrame,
    historical_daily: pd.DataFrame,
    *,
    target_col_hist: str = "jumlah_tiket",
    threshold_pct: float = 25.0,   # tanggal di bawah persentil ini = sepi
) -> pd.DataFrame:
    """Tag tanggal sepi (di bawah `threshold_pct` persentil) sebagai kandidat promo."""
    hist = historical_daily[target_col_hist].dropna()
    threshold = float(np.percentile(hist, threshold_pct))

    df = forecast_df.copy()
    df["batas_sepi"] = threshold
    df["selisih_dari_batas"] = df["prediksi_tiket"] - threshold
    df["kandidat_promosi"] = df["prediksi_tiket"] < threshold
    df["alasan"] = np.where(
        df["kandidat_promosi"],
        f"Prediksi < persentil {int(threshold_pct)} historis ({threshold:.0f} tiket). "
        "Pertimbangkan kampanye promosi via WA/sosmed untuk dorong penjualan.",
        "Permintaan cukup; promosi tidak prioritas.",
    )
    return df


# =========================================================
# 4) Kesiapan Operasional
# =========================================================
def identifikasi_hari_sibuk(
    forecast_df: pd.DataFrame,
    historical_daily: pd.DataFrame,
    *,
    target_col_hist: str = "jumlah_tiket",
    threshold_pct: float = 75.0,
) -> pd.DataFrame:
    """Tag tanggal sibuk (di atas persentil 75) untuk kesiapan operasional."""
    hist = historical_daily[target_col_hist].dropna()
    threshold = float(np.percentile(hist, threshold_pct))

    df = forecast_df.copy()
    df["batas_sibuk"] = threshold
    df["selisih_dari_batas"] = df["prediksi_tiket"] - threshold
    df["hari_sibuk"] = df["prediksi_tiket"] > threshold
    df["tingkat_kesibukan"] = pd.cut(
        df["prediksi_tiket"],
        bins=[-np.inf,
              float(np.percentile(hist, 50)),
              float(np.percentile(hist, 75)),
              float(np.percentile(hist, 90)),
              np.inf],
        labels=["Sepi", "Normal", "Sibuk", "Sangat Sibuk"],
    )
    df["rekomendasi_operasional"] = df["tingkat_kesibukan"].map({
        "Sepi": "Operasi normal; staf reguler cukup.",
        "Normal": "Operasi normal; pastikan loket siap pada jam ramai.",
        "Sibuk": "Siapkan staf tambahan untuk customer service & cetak tiket; "
                 "pastikan stok kertas tiket cukup.",
        "Sangat Sibuk": "Aktifkan jam kerja extended; siapkan staf cadangan; "
                        "koordinasi awal dengan DLU untuk antisipasi waiting list.",
    })
    return df


# =========================================================
# Ringkasan terpadu — untuk dashboard utama
# =========================================================
def ringkasan_keputusan(
    forecast_df: pd.DataFrame,
    historical_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Gabung sinyal 4 dimensi dalam satu tabel ringkas."""
    booking = signal_booking_acceptance(forecast_df, historical_daily)
    komisi = projek_komisi(forecast_df, historical_daily)
    promo = identifikasi_kandidat_promosi(forecast_df, historical_daily)
    operasi = identifikasi_hari_sibuk(forecast_df, historical_daily)

    out = forecast_df.copy()
    out["kategori_permintaan"] = booking["kategori"]
    out["proyeksi_komisi"] = komisi["proyeksi_komisi"].round(0)
    out["kandidat_promosi"] = promo["kandidat_promosi"]
    out["tingkat_kesibukan"] = operasi["tingkat_kesibukan"]
    out["rekomendasi_singkat"] = operasi["rekomendasi_operasional"]
    return out


# =========================================================
# 5) Pita Kemungkinan (Prediction Interval)
# =========================================================
def hitung_pita_kemungkinan(
    forecast_df: pd.DataFrame,
    historical_daily: pd.DataFrame,
    *,
    residual_std: Optional[float] = None,
    confidence: float = 0.80,
    target_col_hist: str = "jumlah_tiket",
) -> pd.DataFrame:
    """Tambah kolom pita_bawah/pita_atas ke forecast.

    Bila `residual_std` tidak diberikan (mis. hasil backtest belum dihitung),
    gunakan std historis sebagai pendekatan konservatif. Pita melebar
    seiring horizon (uncertainty tumbuh ~ sqrt(step)).
    """
    import math
    if residual_std is None:
        # Fallback: pakai std dari residual moving average historis.
        # Tidak ideal, tapi lebih baik daripada std raw.
        hist = historical_daily[target_col_hist].dropna()
        ma7 = hist.rolling(7, min_periods=1).mean()
        residual_std = float((hist - ma7).std())
        if pd.isna(residual_std) or residual_std == 0:
            residual_std = float(hist.std()) * 0.5  # cushion

    # Z-score untuk confidence level
    Z_TABLE = {0.50: 0.674, 0.68: 1.000, 0.80: 1.282, 0.90: 1.645, 0.95: 1.960}
    z = Z_TABLE.get(round(confidence, 2), 1.282)

    df = forecast_df.copy()
    # Std membesar dengan akar horizon-step
    steps = np.arange(1, len(df) + 1)
    sigma_t = residual_std * np.sqrt(steps)
    df["pita_bawah"] = np.clip(df["prediksi_tiket"] - z * sigma_t, 0, None).round(1)
    df["pita_atas"] = (df["prediksi_tiket"] + z * sigma_t).round(1)
    df["sigma_estimasi"] = sigma_t.round(2)
    return df


# =========================================================
# 6) Akurasi Historis (Backtest)
# =========================================================
def backtest_walkforward(
    daily_df: pd.DataFrame,
    *,
    forecast_fn,
    run_id: Optional[str] = None,
    n_anchors: int = 4,
    target_col: str = "jumlah_tiket",
) -> pd.DataFrame:
    """Walk-forward backtest: untuk N anchor di periode terakhir, prediksi
    horizon hari dan bandingkan dengan aktual.

    Parameters
    ----------
    daily_df : agregat harian lengkap (training + test)
    forecast_fn : fungsi forecast(daily_df, run_id) -> DataFrame[tanggal, prediksi_tiket]
    run_id : run yang dievaluasi
    n_anchors : jumlah titik anchor walk-forward (lebih banyak = lebih akurat tapi lambat)

    Returns
    -------
    DataFrame dengan kolom: tanggal, aktual, prediksi, error, error_abs, error_pct
    """
    daily_sorted = daily_df.sort_values("tgl_penjualan").reset_index(drop=True)
    n_total = len(daily_sorted)
    if n_total < 30:
        return pd.DataFrame(columns=["tanggal", "aktual", "prediksi", "error", "error_abs", "error_pct"])

    # Anchor di 1/3 terakhir data, evenly spaced
    test_start = int(n_total * 0.7)
    if test_start >= n_total - 7:
        test_start = max(n_total - 30, 7)

    anchor_idxs = np.linspace(test_start, n_total - 7, n_anchors, dtype=int)
    anchor_idxs = sorted(set(anchor_idxs.tolist()))

    results = []
    for anchor in anchor_idxs:
        train_slice = daily_sorted.iloc[:anchor].copy()
        if len(train_slice) < 30:
            continue
        try:
            fc = forecast_fn(train_slice, run_id=run_id)
        except Exception:
            continue
        # Bandingkan dengan aktual setelah anchor
        actual_slice = daily_sorted.iloc[anchor:anchor + len(fc)].copy()
        actual_slice = actual_slice.reset_index(drop=True)
        fc = fc.reset_index(drop=True)
        n_eval = min(len(fc), len(actual_slice))
        for i in range(n_eval):
            aktual = float(actual_slice.iloc[i][target_col])
            pred = float(fc.iloc[i]["prediksi_tiket"])
            error = pred - aktual
            err_pct = (abs(error) / aktual * 100) if aktual > 0 else np.nan
            results.append({
                "tanggal": actual_slice.iloc[i]["tgl_penjualan"],
                "aktual": aktual,
                "prediksi": pred,
                "error": error,
                "error_abs": abs(error),
                "error_pct": err_pct,
            })
    out = pd.DataFrame(results)
    if not out.empty:
        out = out.sort_values("tanggal").reset_index(drop=True)
    return out


def metrik_backtest(backtest_df: pd.DataFrame) -> dict:
    """Hitung metrik agregat dari hasil backtest."""
    if backtest_df.empty:
        return {"mae": np.nan, "rmse": np.nan, "mape": np.nan,
                "residual_std": np.nan, "bias": np.nan, "n": 0}
    err = backtest_df["error"].values
    err_abs = backtest_df["error_abs"].values
    err_pct = backtest_df["error_pct"].dropna().values
    return {
        "mae": float(np.mean(err_abs)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape": float(np.mean(err_pct)) if len(err_pct) else np.nan,
        "residual_std": float(np.std(err, ddof=1)) if len(err) > 1 else float(np.std(err)),
        "bias": float(np.mean(err)),
        "n": int(len(err)),
    }


# =========================================================
# 7) Simulasi Booking — What-if Capacity Planning
# =========================================================
def simulasi_booking(
    forecast_df: pd.DataFrame,
    pita_df: pd.DataFrame,
    *,
    komitmen_per_hari: dict[pd.Timestamp, int],
    safety_margin_pct: float = 10.0,
) -> pd.DataFrame:
    """Untuk setiap hari, evaluasi rencana komitmen booking terhadap prediksi.

    Parameters
    ----------
    forecast_df : prediksi base (kolom tanggal, prediksi_tiket)
    pita_df : output hitung_pita_kemungkinan (kolom pita_atas)
    komitmen_per_hari : dict {tanggal: jumlah_booking_yang_ingin_dikomit}
    safety_margin_pct : buffer keamanan dalam %

    Returns
    -------
    DataFrame dengan kolom: tanggal, prediksi, pita_atas, komitmen,
        kapasitas_aman, sisa_kapasitas, status, alasan
    """
    df = forecast_df[["tanggal", "prediksi_tiket"]].copy()
    df = df.merge(pita_df[["tanggal", "pita_atas"]], on="tanggal", how="left")

    df["komitmen"] = df["tanggal"].map(komitmen_per_hari).fillna(0).astype(int)
    # Kapasitas aman = prediksi base * (1 - safety_margin); konservatif: pakai prediksi base, bukan pita atas
    df["kapasitas_aman"] = (df["prediksi_tiket"] * (1 - safety_margin_pct / 100)).round(1)
    df["sisa_kapasitas"] = (df["kapasitas_aman"] - df["komitmen"]).round(1)

    def _eval(row):
        if row["komitmen"] == 0:
            return ("⚪ Belum ada komitmen", "Belum ada rencana booking untuk hari ini.")
        ratio = row["komitmen"] / row["prediksi_tiket"] if row["prediksi_tiket"] > 0 else float("inf")
        if row["komitmen"] <= row["kapasitas_aman"]:
            return ("🟢 AMAN", f"Komitmen {row['komitmen']} tiket di bawah kapasitas aman "
                                f"({row['kapasitas_aman']:.0f}). Risiko gagal-konfirmasi rendah.")
        elif row["komitmen"] <= row["prediksi_tiket"]:
            return ("🟡 HATI-HATI",
                    f"Komitmen {row['komitmen']} tiket di atas batas aman tapi masih di bawah "
                    f"prediksi ({row['prediksi_tiket']:.0f}). Pastikan konfirmasi alokasi dari DLU.")
        elif row["komitmen"] <= row["pita_atas"]:
            return ("🟠 BERISIKO",
                    f"Komitmen {row['komitmen']} melebihi prediksi base ({row['prediksi_tiket']:.0f}). "
                    f"Masih dalam pita kemungkinan atas, tapi mengandalkan skenario optimis.")
        else:
            return ("🔴 SANGAT BERISIKO",
                    f"Komitmen {row['komitmen']} melebihi pita kemungkinan atas "
                    f"({row['pita_atas']:.0f}). Tinggi risiko wanprestasi — tunda atau kurangi.")

    df[["status", "alasan"]] = df.apply(lambda r: pd.Series(_eval(r)), axis=1)
    return df


# =========================================================
# 8) Ringkasan Eksekutif — Natural Language Summary
# =========================================================
def ringkasan_eksekutif(
    forecast_df: pd.DataFrame,
    historical_daily: pd.DataFrame,
    *,
    komisi_per_tiket: Optional[float] = None,
) -> dict:
    """Generate natural-language summary untuk header dashboard.

    Returns dict dengan keys: paragraf, total_prediksi, delta_pct, hari_peak,
    hari_sepi, kategori_dominan, proyeksi_komisi.
    """
    n = len(forecast_df)
    hist = historical_daily["jumlah_tiket"].dropna()
    last_n_hist = hist.tail(n)

    total_pred = float(forecast_df["prediksi_tiket"].sum())
    total_last = float(last_n_hist.sum()) if len(last_n_hist) > 0 else 0
    delta_pct = ((total_pred - total_last) / total_last * 100) if total_last > 0 else 0

    idx_peak = forecast_df["prediksi_tiket"].idxmax()
    idx_sepi = forecast_df["prediksi_tiket"].idxmin()
    peak_row = forecast_df.loc[idx_peak]
    sepi_row = forecast_df.loc[idx_sepi]

    # Kategori dominan via booking acceptance
    booking_sig = signal_booking_acceptance(forecast_df, historical_daily)
    kat_counts = booking_sig["kategori"].value_counts()
    kategori_dominan = kat_counts.idxmax()
    n_dominan = int(kat_counts.iloc[0])

    # Komisi
    if komisi_per_tiket is None:
        hist_filt = historical_daily[historical_daily["jumlah_tiket"] > 0]
        komisi_per_tiket = float(
            hist_filt["total_komisi"].sum() / hist_filt["jumlah_tiket"].sum()
        ) if not hist_filt.empty else 0
    proyeksi_komisi = total_pred * komisi_per_tiket

    arrow = "🔺 naik" if delta_pct > 2 else ("🔻 turun" if delta_pct < -2 else "➡️ stabil")
    komisi_fmt = f"{proyeksi_komisi:,.0f}".replace(",", ".")
    paragraf = (
        f"Selama **{n} hari ke depan** "
        f"({pd.to_datetime(forecast_df['tanggal'].iloc[0]).strftime('%d %b')} – "
        f"{pd.to_datetime(forecast_df['tanggal'].iloc[-1]).strftime('%d %b %Y')}), "
        f"diperkirakan terjual **{total_pred:.0f} tiket** "
        f"({arrow} {abs(delta_pct):.1f}% vs {n} hari sebelumnya). "
        f"Hari teramai diprediksi **{pd.to_datetime(peak_row['tanggal']).strftime('%A, %d %b')}** "
        f"(≈{peak_row['prediksi_tiket']:.0f} tiket); "
        f"hari tersepi **{pd.to_datetime(sepi_row['tanggal']).strftime('%A, %d %b')}** "
        f"(≈{sepi_row['prediksi_tiket']:.0f} tiket). "
        f"Dominasi kategori: **{kategori_dominan}** ({n_dominan}/{n} hari). "
        f"Proyeksi komisi total: **Rp {komisi_fmt}**."
    )

    return {
        "paragraf": paragraf,
        "total_prediksi": total_pred,
        "delta_pct": delta_pct,
        "hari_peak": peak_row.to_dict(),
        "hari_sepi": sepi_row.to_dict(),
        "kategori_dominan": kategori_dominan,
        "proyeksi_komisi": proyeksi_komisi,
    }
