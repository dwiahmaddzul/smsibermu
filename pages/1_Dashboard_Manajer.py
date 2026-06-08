"""
Dashboard Manajer — Antarmuka Pengambilan Keputusan Harian.

Empat dimensi keputusan (sesuai Bab I proposal):
    1. Penerimaan Booking
    2. Perencanaan Komisi
    3. Penjadwalan Promosi
    4. Kesiapan Operasional

Plus dua tab pendukung:
    5. Simulasi Booking (what-if capacity planning)
    6. Akurasi Historis (backtest model)
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import AGEN_NAMA, CABANG_HOME_LONG, DECISION_DIMENSIONS
from src.auth import require_auth, sidebar_user_info
from src.data_store import db_summary, load_all_tiket, load_daily_aggregate
from src.decision_support import (
    backtest_walkforward,
    hitung_pita_kemungkinan,
    identifikasi_hari_sibuk,
    identifikasi_kandidat_promosi,
    metrik_backtest,
    projek_komisi,
    ringkasan_eksekutif,
    signal_booking_acceptance,
    simulasi_booking,
)
from src.prediction import forecast_next
from src.models.trainer import get_active_run_id


st.set_page_config(
    page_title="Dashboard Manajer · CV. Eka Surya",
    page_icon="📊",
    layout="wide",
)

# Gate: manager atau admin
require_auth(allowed_roles=["manager", "admin"])
sidebar_user_info()


# =========================================================
# Header + cek prasyarat
# =========================================================
st.title("📊 Dashboard Manajer")
st.caption(f"{AGEN_NAMA} · {CABANG_HOME_LONG}")

summary = db_summary()
active_run = get_active_run_id()

if summary["total_tiket"] == 0:
    st.warning("Belum ada data. Upload terlebih dahulu di halaman **⚙️ Admin & Training**.")
    st.stop()
if active_run is None:
    st.warning(
        "Belum ada model aktif. Latih dan aktifkan model di halaman "
        "**⚙️ Admin & Training** untuk melihat prediksi."
    )
    st.stop()


# =========================================================
# Sidebar — filter & kontrol
# =========================================================
with st.sidebar:
    st.markdown("### 🎛️ Kontrol")

    df_all = load_all_tiket()
    lintasan_options = ["(semua)"] + sorted(df_all["lintasan"].dropna().unique().tolist())
    lintasan_pilih = st.selectbox("Filter Lintasan", lintasan_options)

    tgl_min = pd.to_datetime(summary["tgl_mulai"]).date()
    tgl_max = pd.to_datetime(summary["tgl_selesai"]).date()
    rentang = st.date_input(
        "Rentang Data Historis",
        value=(tgl_min, tgl_max),
        min_value=tgl_min,
        max_value=tgl_max,
    )

    st.divider()
    confidence_level = st.select_slider(
        "Tingkat Keyakinan Pita",
        options=[0.50, 0.68, 0.80, 0.90, 0.95],
        value=0.80,
        format_func=lambda x: f"{int(x*100)}%",
        help="Lebar pita kemungkinan: makin tinggi makin lebar (lebih hati-hati).",
    )

    st.divider()
    st.markdown("### 🤖 Model Aktif")
    st.code(active_run, language=None)


# =========================================================
# Ambil data + prediksi
# =========================================================
lintasan_filter = None if lintasan_pilih == "(semua)" else [lintasan_pilih]
tgl_mulai = rentang[0].isoformat() if isinstance(rentang, tuple) else None
tgl_selesai = rentang[1].isoformat() if isinstance(rentang, tuple) and len(rentang) > 1 else None

daily = load_daily_aggregate(
    lintasan=lintasan_filter,
    tgl_mulai=tgl_mulai,
    tgl_selesai=tgl_selesai,
)

with st.spinner("Menghitung prediksi..."):
    try:
        forecast_df = forecast_next(daily)
    except Exception as e:
        st.error(f"Gagal melakukan prediksi: {e}")
        st.stop()

# Pita kemungkinan — pakai residual_std dari backtest cache (kalau ada)
backtest_cache_key = f"backtest_{active_run}_{lintasan_pilih}_{tgl_mulai}_{tgl_selesai}"
residual_std = st.session_state.get(backtest_cache_key, {}).get("residual_std")

pita_df = hitung_pita_kemungkinan(
    forecast_df, daily, residual_std=residual_std, confidence=confidence_level
)


# =========================================================
# Ringkasan Eksekutif (NEW)
# =========================================================
ringkasan = ringkasan_eksekutif(forecast_df, daily)
st.info(f"📝 **Ringkasan Eksekutif** — {ringkasan['paragraf']}")


# =========================================================
# KPI Cards
# =========================================================
last_30_days = daily.tail(30)
kpi_tiket = int(last_30_days["jumlah_tiket"].sum())
kpi_komisi = float(last_30_days["total_komisi"].sum())
kpi_avg_lt = float(last_30_days["lead_time_rata2"].mean())
kpi_forecast_total = int(forecast_df["prediksi_tiket"].sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Tiket 30 Hari Terakhir", f"{kpi_tiket:,}".replace(",", "."))
c2.metric("Komisi 30 Hari (Rp)", f"{kpi_komisi:,.0f}".replace(",", "."))
c3.metric("Lead Time Rata-rata", f"{kpi_avg_lt:.1f} hari")
c4.metric(
    f"Prediksi {len(forecast_df)} Hari ke Depan",
    f"{kpi_forecast_total} tiket",
    delta=f"{ringkasan['delta_pct']:+.1f}% vs periode sebelumnya",
    help="Total tiket yang diprediksi terjual pada periode forecast.",
)

st.divider()


# =========================================================
# Time-series: Historis + Prediksi + Pita Kemungkinan
# =========================================================
st.subheader("Tren Penjualan: Historis & Prediksi")

fig = go.Figure()
# Pita kemungkinan (background)
fig.add_trace(go.Scatter(
    x=pita_df["tanggal"], y=pita_df["pita_atas"],
    mode="lines", name="Pita Atas",
    line=dict(width=0), showlegend=False, hoverinfo="skip",
))
fig.add_trace(go.Scatter(
    x=pita_df["tanggal"], y=pita_df["pita_bawah"],
    mode="lines", name=f"Pita Kemungkinan {int(confidence_level*100)}%",
    line=dict(width=0),
    fill="tonexty", fillcolor="rgba(225,29,72,0.15)",
    hovertemplate="Pita bawah: %{y:.0f}<extra></extra>",
))
# Historis
fig.add_trace(go.Scatter(
    x=daily["tgl_penjualan"], y=daily["jumlah_tiket"],
    mode="lines", name="Historis",
    line=dict(color="#0E6BA8", width=2),
))
# Prediksi base
fig.add_trace(go.Scatter(
    x=forecast_df["tanggal"], y=forecast_df["prediksi_tiket"],
    mode="lines+markers", name="Prediksi (titik)",
    line=dict(color="#E11D48", width=2, dash="dash"),
    marker=dict(size=8),
))
fig.update_layout(
    height=400, margin=dict(l=10, r=10, t=10, b=10),
    xaxis_title="Tanggal", yaxis_title="Jumlah Tiket",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("ℹ️ Apa itu Pita Kemungkinan?"):
    st.markdown(
        f"Garis merah putus-putus adalah **prediksi titik** (estimasi tunggal terbaik). "
        f"Area merah muda di sekitarnya adalah **pita kemungkinan {int(confidence_level*100)}%** "
        f"— rentang di mana nilai aktual diperkirakan berada dengan tingkat keyakinan tersebut. "
        f"Pita melebar seiring jaraknya dari hari ini karena ketidakpastian bertambah. "
        f"Sumber estimasi lebar pita: hasil backtest (bila sudah dijalankan di tab "
        f"**Akurasi Historis**), atau std deviasi residual moving-average historis."
    )

st.divider()


# =========================================================
# Analisis Keputusan — 4 Dimensi + 2 Tab Tambahan
# =========================================================
st.subheader("Analisis Keputusan Manajerial")

t1, t2, t3, t4, t5, t6 = st.tabs([
    f"🎫 {DECISION_DIMENSIONS['booking_acceptance']}",
    f"💰 {DECISION_DIMENSIONS['commission_planning']}",
    f"📣 {DECISION_DIMENSIONS['promotion_timing']}",
    f"🛠️ {DECISION_DIMENSIONS['operational_readiness']}",
    "🎯 Simulasi Booking",
    "📐 Akurasi Historis",
])

# ---------------------------------------------------------
# 1) Penerimaan Booking
# ---------------------------------------------------------
with t1:
    st.markdown(
        "Untuk setiap tanggal yang diprediksi, sistem memberi kategori "
        "**RENDAH / NORMAL / TINGGI / SANGAT TINGGI** berdasarkan posisi "
        "prediksi terhadap distribusi historis. Kategori ini menjadi panduan "
        "apakah agen aman menerima komitmen booking baru."
    )

    booking_df = signal_booking_acceptance(forecast_df, daily)
    booking_view = booking_df.copy()
    booking_view["tanggal"] = booking_view["tanggal"].dt.strftime("%a, %d %b %Y")
    booking_view["prediksi"] = booking_view["prediksi"].round(1)
    booking_view["persentil_historis"] = booking_view["persentil_historis"].round(1)

    color_map = {
        "RENDAH": "background-color: #DCFCE7; color: #166534;",
        "NORMAL": "background-color: #DBEAFE; color: #1E40AF;",
        "TINGGI": "background-color: #FEF3C7; color: #92400E;",
        "SANGAT_TINGGI": "background-color: #FEE2E2; color: #991B1B;",
    }
    def _style(s): return [color_map.get(v, "") for v in s]

    styled = booking_view[[
        "tanggal", "prediksi", "persentil_historis", "kategori", "rekomendasi"
    ]].rename(columns={
        "tanggal": "Tanggal",
        "prediksi": "Prediksi Tiket",
        "persentil_historis": "Persentil Historis (%)",
        "kategori": "Kategori",
        "rekomendasi": "Rekomendasi",
    }).style.apply(_style, subset=["Kategori"])

    st.dataframe(styled, use_container_width=True, hide_index=True)

    fig_b = px.bar(
        booking_df, x="tanggal", y="prediksi", color="kategori",
        color_discrete_map={
            "RENDAH": "#22C55E", "NORMAL": "#3B82F6",
            "TINGGI": "#F59E0B", "SANGAT_TINGGI": "#EF4444",
        },
        labels={"tanggal": "Tanggal", "prediksi": "Prediksi Tiket"},
    )
    fig_b.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_b, use_container_width=True)


# ---------------------------------------------------------
# 2) Perencanaan Komisi
# ---------------------------------------------------------
with t2:
    st.markdown(
        "Proyeksi pendapatan komisi harian dan kumulatif untuk perencanaan "
        "cashflow. Estimasi komisi per tiket dihitung dari rata-rata historis."
    )

    komisi_df = projek_komisi(forecast_df, daily)
    komisi_per_tiket = komisi_df["komisi_per_tiket_estimasi"].iloc[0]

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Komisi/Tiket (rata2 historis)",
        f"Rp {komisi_per_tiket:,.0f}".replace(",", "."),
    )
    k2.metric(
        "Total Proyeksi Komisi",
        f"Rp {komisi_df['proyeksi_komisi'].sum():,.0f}".replace(",", "."),
    )
    k3.metric(
        "Rata-rata Komisi Harian",
        f"Rp {komisi_df['proyeksi_komisi'].mean():,.0f}".replace(",", "."),
    )

    fig_k = go.Figure()
    fig_k.add_trace(go.Bar(
        x=komisi_df["tanggal"], y=komisi_df["proyeksi_komisi"],
        name="Komisi Harian", marker_color="#10B981",
    ))
    fig_k.add_trace(go.Scatter(
        x=komisi_df["tanggal"], y=komisi_df["proyeksi_komisi_kumulatif"],
        name="Kumulatif", yaxis="y2",
        line=dict(color="#6366F1", width=3),
    ))
    fig_k.update_layout(
        height=350, margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Tanggal",
        yaxis=dict(title="Komisi Harian (Rp)"),
        yaxis2=dict(title="Komisi Kumulatif (Rp)", overlaying="y", side="right"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_k, use_container_width=True)

    tabel_komisi = komisi_df[["tanggal", "prediksi_tiket", "proyeksi_komisi", "proyeksi_komisi_kumulatif"]].copy()
    tabel_komisi.columns = ["Tanggal", "Prediksi Tiket", "Proyeksi Komisi (Rp)", "Kumulatif (Rp)"]
    tabel_komisi["Tanggal"] = pd.to_datetime(tabel_komisi["Tanggal"]).dt.strftime("%a, %d %b %Y")
    st.dataframe(tabel_komisi, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# 3) Penjadwalan Promosi (enhanced: kapan mulai promo)
# ---------------------------------------------------------
with t3:
    st.markdown(
        "Identifikasi **tanggal sepi** sebagai kandidat untuk kampanye promosi "
        "(misalnya WhatsApp blast ke pelanggan loyal, posting media sosial, "
        "atau penawaran khusus). Sistem juga merekomendasikan **kapan promosi "
        "harus dimulai** berdasarkan lead time pemesanan historis."
    )

    threshold_pct = st.slider(
        "Ambang batas 'sepi' (persentil)",
        min_value=10, max_value=40, value=25, step=5,
    )
    promo_df = identifikasi_kandidat_promosi(
        forecast_df, daily, threshold_pct=float(threshold_pct)
    )

    lead_time_rata = float(daily.tail(60)["lead_time_rata2"].mean())
    buffer_hari = 3
    saran_lead = max(int(round(lead_time_rata + buffer_hari)), 3)

    n_kandidat = int(promo_df["kandidat_promosi"].sum())
    p1, p2, p3 = st.columns(3)
    p1.metric("Tanggal Sepi (kandidat promosi)", n_kandidat)
    p2.metric("Ambang Batas Sepi", f"{promo_df['batas_sepi'].iloc[0]:.0f} tiket")
    p3.metric(
        "Lead Time Pemesanan (rata2)",
        f"{lead_time_rata:.1f} hari",
        help=f"Berdasarkan lead time historis, mulai promosi {saran_lead} hari sebelum target.",
    )

    fig_p = go.Figure()
    fig_p.add_trace(go.Bar(
        x=promo_df["tanggal"], y=promo_df["prediksi_tiket"],
        marker_color=[
            "#EF4444" if k else "#94A3B8" for k in promo_df["kandidat_promosi"]
        ],
        name="Prediksi",
    ))
    fig_p.add_hline(
        y=promo_df["batas_sepi"].iloc[0],
        line=dict(color="#F59E0B", dash="dash"),
        annotation_text=f"Ambang sepi: {promo_df['batas_sepi'].iloc[0]:.0f}",
    )
    fig_p.update_layout(
        height=320, margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Tanggal", yaxis_title="Prediksi Tiket",
        showlegend=False,
    )
    st.plotly_chart(fig_p, use_container_width=True)

    if n_kandidat > 0:
        st.markdown(f"**📅 Rencana Promosi (mulai ~{saran_lead} hari sebelum target):**")
        kandidat = promo_df[promo_df["kandidat_promosi"]][
            ["tanggal", "prediksi_tiket", "selisih_dari_batas"]
        ].copy()
        kandidat["mulai_promosi"] = pd.to_datetime(kandidat["tanggal"]) - pd.Timedelta(days=saran_lead)
        kandidat["Tanggal Sepi"] = pd.to_datetime(kandidat["tanggal"]).dt.strftime("%a, %d %b %Y")
        kandidat["Mulai Promosi"] = kandidat["mulai_promosi"].dt.strftime("%a, %d %b %Y")
        kandidat["Prediksi Tiket"] = kandidat["prediksi_tiket"].round(1)
        kandidat["Selisih dari Batas"] = kandidat["selisih_dari_batas"].round(1)
        st.dataframe(
            kandidat[["Mulai Promosi", "Tanggal Sepi", "Prediksi Tiket", "Selisih dari Batas"]],
            use_container_width=True, hide_index=True,
        )
    else:
        st.success(
            "Tidak ada tanggal sepi pada periode prediksi — semua hari "
            "diperkirakan memiliki permintaan di atas ambang batas."
        )


# ---------------------------------------------------------
# 4) Kesiapan Operasional
# ---------------------------------------------------------
with t4:
    st.markdown(
        "Antisipasi **hari peak** untuk persiapan staf, stok kertas tiket, "
        "dan koordinasi awal dengan DLU. Tingkat kesibukan dibagi 4 level "
        "berdasarkan persentil historis."
    )

    operasi_df = identifikasi_hari_sibuk(forecast_df, daily)

    o1, o2, o3, o4 = st.columns(4)
    counts = operasi_df["tingkat_kesibukan"].value_counts()
    o1.metric("Sepi", int(counts.get("Sepi", 0)))
    o2.metric("Normal", int(counts.get("Normal", 0)))
    o3.metric("Sibuk", int(counts.get("Sibuk", 0)))
    o4.metric("Sangat Sibuk", int(counts.get("Sangat Sibuk", 0)))

    fig_o = px.bar(
        operasi_df, x="tanggal", y="prediksi_tiket",
        color="tingkat_kesibukan",
        color_discrete_map={
            "Sepi": "#22C55E", "Normal": "#3B82F6",
            "Sibuk": "#F59E0B", "Sangat Sibuk": "#EF4444",
        },
        labels={"tanggal": "Tanggal", "prediksi_tiket": "Prediksi Tiket"},
    )
    fig_o.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_o, use_container_width=True)

    tabel_op = operasi_df[[
        "tanggal", "prediksi_tiket", "tingkat_kesibukan", "rekomendasi_operasional"
    ]].copy()
    tabel_op["tanggal"] = pd.to_datetime(tabel_op["tanggal"]).dt.strftime("%A, %d %B %Y")
    tabel_op.columns = ["Tanggal", "Prediksi Tiket", "Tingkat Kesibukan", "Rekomendasi"]
    st.dataframe(tabel_op, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# 5) Simulasi Booking (NEW)
# ---------------------------------------------------------
with t5:
    st.markdown(
        "**Skenario *what-if*** — masukkan rencana komitmen booking per hari, "
        "sistem akan mengevaluasinya terhadap prediksi base dan pita kemungkinan. "
        "Gunakan ini sebelum konfirmasi tiket grup atau menerima reservasi besar."
    )

    safety_margin = st.slider(
        "Safety Margin Kapasitas (%)",
        min_value=0, max_value=30, value=10, step=5,
        help="Buffer keamanan dari prediksi base. Misal 10% = anggap kapasitas aman = 90% dari prediksi.",
    )

    st.markdown("##### Masukkan rencana komitmen booking per tanggal:")

    editor_df = forecast_df[["tanggal", "prediksi_tiket"]].copy()
    editor_df["tanggal_str"] = pd.to_datetime(editor_df["tanggal"]).dt.strftime("%a, %d %b %Y")
    editor_df["Rencana Komitmen"] = 0
    editor_df = editor_df.rename(columns={
        "tanggal_str": "Tanggal",
        "prediksi_tiket": "Prediksi Base",
    })[["Tanggal", "Prediksi Base", "Rencana Komitmen"]]

    edited = st.data_editor(
        editor_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Tanggal": st.column_config.TextColumn(disabled=True),
            "Prediksi Base": st.column_config.NumberColumn(
                disabled=True, format="%.1f",
            ),
            "Rencana Komitmen": st.column_config.NumberColumn(
                min_value=0, step=1, format="%d",
                help="Jumlah tiket yang Anda rencanakan komit/terima untuk tanggal ini.",
            ),
        },
        key="booking_simulator",
    )

    komitmen_map = {
        pd.to_datetime(forecast_df.iloc[i]["tanggal"]): int(edited.iloc[i]["Rencana Komitmen"])
        for i in range(len(edited))
    }

    sim_df = simulasi_booking(
        forecast_df, pita_df,
        komitmen_per_hari=komitmen_map,
        safety_margin_pct=safety_margin,
    )

    total_komitmen = int(sim_df["komitmen"].sum())
    total_kapasitas_aman = sim_df["kapasitas_aman"].sum()
    total_prediksi = forecast_df["prediksi_tiket"].sum()

    s1, s2, s3 = st.columns(3)
    s1.metric("Total Rencana Komitmen", f"{total_komitmen} tiket")
    s2.metric(
        "Total Kapasitas Aman",
        f"{total_kapasitas_aman:.0f} tiket",
        help=f"= {(1 - safety_margin/100)*100:.0f}% dari total prediksi base ({total_prediksi:.0f}).",
    )
    s3.metric(
        "Sisa Ruang Aman",
        f"{(total_kapasitas_aman - total_komitmen):.0f} tiket",
        delta=f"{((total_kapasitas_aman - total_komitmen) / max(total_kapasitas_aman, 1) * 100):+.1f}%",
        delta_color="normal",
    )

    if total_komitmen > 0:
        fig_sim = go.Figure()
        fig_sim.add_trace(go.Scatter(
            x=pita_df["tanggal"], y=pita_df["pita_atas"],
            mode="lines", name="Pita Atas",
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        ))
        fig_sim.add_trace(go.Scatter(
            x=pita_df["tanggal"], y=pita_df["pita_bawah"],
            mode="lines", name="Pita Kemungkinan",
            line=dict(width=0),
            fill="tonexty", fillcolor="rgba(99,102,241,0.15)",
        ))
        fig_sim.add_trace(go.Scatter(
            x=sim_df["tanggal"], y=sim_df["kapasitas_aman"],
            mode="lines", name="Kapasitas Aman",
            line=dict(color="#10B981", width=2, dash="dot"),
        ))
        fig_sim.add_trace(go.Scatter(
            x=sim_df["tanggal"], y=sim_df["prediksi_tiket"],
            mode="lines+markers", name="Prediksi Base",
            line=dict(color="#6366F1", width=2),
        ))
        fig_sim.add_trace(go.Bar(
            x=sim_df["tanggal"], y=sim_df["komitmen"],
            name="Rencana Komitmen",
            marker_color="rgba(225,29,72,0.6)",
        ))
        fig_sim.update_layout(
            height=380, margin=dict(l=10, r=10, t=20, b=10),
            xaxis_title="Tanggal", yaxis_title="Tiket",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified", barmode="overlay",
        )
        st.plotly_chart(fig_sim, use_container_width=True)

        st.markdown("##### Evaluasi per tanggal:")
        eval_view = sim_df.copy()
        eval_view["Tanggal"] = pd.to_datetime(eval_view["tanggal"]).dt.strftime("%a, %d %b %Y")
        eval_view["Prediksi"] = eval_view["prediksi_tiket"].round(1)
        eval_view["Kapasitas Aman"] = eval_view["kapasitas_aman"].round(0)
        eval_view["Komitmen"] = eval_view["komitmen"]
        eval_view["Status"] = eval_view["status"]
        eval_view["Catatan"] = eval_view["alasan"]
        st.dataframe(
            eval_view[["Tanggal", "Prediksi", "Kapasitas Aman", "Komitmen", "Status", "Catatan"]],
            use_container_width=True, hide_index=True,
        )
    else:
        st.info(
            "Masukkan angka pada kolom **Rencana Komitmen** di tabel di atas "
            "untuk melihat evaluasi risiko per tanggal."
        )


# ---------------------------------------------------------
# 6) Akurasi Historis (NEW — Backtest)
# ---------------------------------------------------------
with t6:
    st.markdown(
        f"Validasi seberapa akurat model **`{active_run}`** dalam memprediksi periode masa lalu. "
        "Sistem mengambil beberapa titik di akhir data historis, lalu meminta model "
        "memprediksi seolah-olah belum tahu apa yang terjadi setelahnya — kemudian "
        "membandingkannya dengan nilai aktual."
    )

    col_bt1, col_bt2 = st.columns([1, 3])
    with col_bt1:
        n_anchors = st.number_input(
            "Jumlah Titik Uji",
            min_value=2, max_value=8, value=4,
            help="Lebih banyak titik = estimasi akurasi lebih stabil, tapi lebih lambat.",
        )
        run_backtest = st.button("🔍 Jalankan Backtest", type="primary")

    with col_bt2:
        st.markdown(
            "**Cara membaca**: titik biru = aktual, garis merah = prediksi model pada saat itu. "
            "Semakin kedua kurva berimpit, semakin akurat model. Hasil backtest juga "
            "**mengkalibrasi lebar pita kemungkinan** di chart utama dan tab Simulasi."
        )

    if run_backtest:
        with st.spinner(f"Menjalankan backtest pada {n_anchors} titik anchor..."):
            bt_df = backtest_walkforward(
                daily, forecast_fn=forecast_next, run_id=active_run,
                n_anchors=int(n_anchors),
            )
        metrik = metrik_backtest(bt_df)
        metrik["_detail"] = bt_df.to_dict("records")  # simpan detail
        st.session_state[backtest_cache_key] = metrik
        st.rerun()

    bt_state = st.session_state.get(backtest_cache_key)
    if bt_state and bt_state.get("n", 0) > 0:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE (Rata-rata Error)", f"{bt_state['mae']:.2f} tiket")
        m2.metric("RMSE (Error Quadratic)", f"{bt_state['rmse']:.2f} tiket")
        if not pd.isna(bt_state['mape']):
            m3.metric("MAPE (Error Persentase)", f"{bt_state['mape']:.1f}%")
        else:
            m3.metric("MAPE", "n/a")
        m4.metric(
            "Bias (over/under-predict)",
            f"{bt_state['bias']:+.2f} tiket",
            help="Positif = model cenderung over-predict; negatif = under-predict.",
        )

        bt_detail = pd.DataFrame(bt_state.get("_detail", []))
        if not bt_detail.empty:
            bt_detail["tanggal"] = pd.to_datetime(bt_detail["tanggal"])

            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(
                x=bt_detail["tanggal"], y=bt_detail["aktual"],
                mode="markers", name="Aktual",
                marker=dict(color="#0E6BA8", size=10),
            ))
            fig_bt.add_trace(go.Scatter(
                x=bt_detail["tanggal"], y=bt_detail["prediksi"],
                mode="lines+markers", name="Prediksi Model",
                line=dict(color="#E11D48", width=2, dash="dash"),
                marker=dict(size=6),
            ))
            fig_bt.update_layout(
                height=380, margin=dict(l=10, r=10, t=20, b=10),
                xaxis_title="Tanggal", yaxis_title="Jumlah Tiket",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified",
            )
            st.plotly_chart(fig_bt, use_container_width=True)

            fig_err = px.histogram(
                bt_detail, x="error", nbins=20,
                title="Distribusi Error (Prediksi − Aktual)",
                labels={"error": "Error (tiket)"},
            )
            fig_err.update_layout(
                height=300, margin=dict(l=10, r=10, t=40, b=10),
                showlegend=False,
            )
            fig_err.update_traces(marker_color="#6366F1")
            fig_err.add_vline(x=0, line=dict(color="#0E6BA8", dash="dash"))
            st.plotly_chart(fig_err, use_container_width=True)

            with st.expander("📋 Tabel detail per tanggal"):
                view = bt_detail.copy()
                view["Tanggal"] = view["tanggal"].dt.strftime("%a, %d %b %Y")
                view["Aktual"] = view["aktual"].round(0).astype(int)
                view["Prediksi"] = view["prediksi"].round(1)
                view["Error"] = view["error"].round(1)
                view["|Error|"] = view["error_abs"].round(1)
                view["Error %"] = view["error_pct"].round(1)
                st.dataframe(
                    view[["Tanggal", "Aktual", "Prediksi", "Error", "|Error|", "Error %"]],
                    use_container_width=True, hide_index=True,
                )

        st.success(
            f"✅ Backtest selesai. Std deviasi residual ({bt_state['residual_std']:.2f} tiket) "
            f"sekarang digunakan untuk mengkalibrasi **pita kemungkinan** di chart utama dan tab Simulasi."
        )
    else:
        st.info(
            "👆 Klik **Jalankan Backtest** untuk mengukur akurasi historis model aktif. "
            "Hasilnya akan otomatis dipakai untuk mengkalibrasi lebar pita kemungkinan pada "
            "chart utama dan tab Simulasi."
        )


# =========================================================
# Footer
# =========================================================
st.divider()
st.caption(
    "⚠️ Dashboard ini menyajikan informasi pendukung keputusan pada area yang "
    "**dikontrol oleh agen** (booking, komisi, promosi, kesiapan operasional). "
    "Keputusan terkait jadwal, armada, dan tarif tetap berada pada wewenang DLU. "
    "Prediksi memiliki ketidakpastian — gunakan sebagai panduan, bukan kepastian."
)
