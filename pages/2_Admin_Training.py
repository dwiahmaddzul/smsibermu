"""
Halaman Admin — Upload Data, Cleaning, Training, & Manajemen Model.

Workflow:
1. Upload satu/lebih file `.xls` ekspor DLU
2. Preview hasil cleaning otomatis
3. Konfirmasi → masuk ke database
4. Pilih hyperparameter → Train GRU / Bi-LSTM
5. Lihat metrik & history loss
6. Aktifkan model untuk dashboard manajer
"""
import os
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    AGEN_NAMA,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_HORIZON,
    DEFAULT_LOOKBACK,
    RAW_DIR,
)
from src.auth import (
    add_user,
    change_password,
    current_user,
    delete_user,
    list_users,
    require_auth,
    sidebar_user_info,
)
from src.baselines import BASELINES
from src.data_cleaning import clean_dlu_file
from src.data_store import (
    db_summary,
    load_daily_aggregate,
    reset_db,
    upsert_tiket,
)
from src.decision_support import backtest_walkforward, metrik_backtest
from src.models.trainer import (
    delete_run,
    get_active_run_id,
    list_runs,
    set_active_run,
    train_model,
)
from src.prediction import forecast_next


st.set_page_config(page_title="Admin · CV. Eka Surya", page_icon="⚙️", layout="wide")

# Gate: admin-only
require_auth(allowed_roles=["admin"])
sidebar_user_info()

st.title("⚙️ Admin & Training")
st.caption(f"Pengelolaan data dan model AI untuk {AGEN_NAMA}")

tab_data, tab_train, tab_models, tab_bench, tab_users, tab_danger = st.tabs(
    ["📥 Data & Upload", "🧠 Training Model", "🗂️ Riwayat Model",
     "🏆 Benchmark Baseline", "👥 Pengguna", "⚠️ Reset"]
)


# =========================================================
# TAB 1 — DATA & UPLOAD
# =========================================================
with tab_data:
    st.subheader("Status Database")

    summary = db_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tiket", f"{summary['total_tiket']:,}".replace(",", "."))
    c2.metric(
        "Rentang Data",
        f"{summary['tgl_mulai']} → {summary['tgl_selesai']}"
        if summary["tgl_mulai"] else "—",
    )
    c3.metric("Jumlah Lintasan", summary["jumlah_lintasan"])
    c4.metric("Jumlah Kapal", summary["jumlah_kapal"])

    if summary["total_tiket"] > 0:
        with st.expander("📊 Distribusi per Lintasan"):
            st.dataframe(
                summary["per_lintasan"],
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("📜 Log Impor (20 terakhir)"):
            if not summary["log_impor"].empty:
                st.dataframe(
                    summary["log_impor"],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Belum ada log impor.")

    st.divider()

    # ----- Upload -----
    st.subheader("Upload File Laporan DLU")
    st.markdown("""
    Upload satu atau lebih file **`Laporan_Penjualan_Tiket_*.xls`** yang
    diunduh dari **tiket.dlu.id**. Format `.xls` legacy maupun `.xlsx`
    didukung. Cleaning otomatis akan menjalankan:
    
    - Membuang baris metadata header (Cabang, Agen, Tgl, dll.)
    - Mendeteksi & membuang baris agregat footer (Jumlah PNP, Jumlah Total)
    - Parsing tanggal dan nilai numerik
    - Penghitungan fitur turunan: lead time, komisi nominal, arah perjalanan
    - Deduplikasi berdasarkan `No. Tiket`
    """)

    uploaded = st.file_uploader(
        "Pilih file `.xls` / `.xlsx`",
        type=["xls", "xlsx"],
        accept_multiple_files=True,
        help="Bisa upload banyak file sekaligus (mis. 2024.xls, 2025.xls, dst.)",
    )

    if uploaded:
        if st.button("🧹 Proses & Masukkan ke Database", type="primary"):
            results = []
            for uf in uploaded:
                with st.spinner(f"Memproses {uf.name}..."):
                    # Simpan ke raw/ supaya ada audit trail
                    save_path = RAW_DIR / uf.name
                    save_path.write_bytes(uf.getbuffer())

                    try:
                        df_clean, meta = clean_dlu_file(save_path)
                        result = upsert_tiket(df_clean, sumber_file=uf.name)
                        result["status"] = "✅ Sukses"
                        result["meta"] = meta
                    except Exception as e:
                        result = {
                            "nama_file": uf.name,
                            "status": f"❌ Gagal: {e}",
                            "baris_baru": 0,
                        }
                    results.append(result)

            for r in results:
                if "❌" in r["status"]:
                    st.error(f"**{r['nama_file']}** — {r['status']}")
                else:
                    st.success(
                        f"**{r['nama_file']}** — {r['baris_baru']} baris baru "
                        f"({r['baris_duplikat_direplace']} duplikat di-replace), "
                        f"rentang {r['rentang_mulai']} → {r['rentang_selesai']}"
                    )

            st.toast("Proses upload selesai!", icon="🎉")
            time.sleep(1)
            st.rerun()


# =========================================================
# TAB 2 — TRAINING MODEL
# =========================================================
with tab_train:
    st.subheader("Training Model Deret Waktu")

    summary = db_summary()
    if summary["total_tiket"] == 0:
        st.warning("Belum ada data. Silakan upload dulu di tab **Data & Upload**.")
        st.stop()

    st.markdown(
        "Latih model **GRU** atau **Bi-LSTM** untuk memprediksi jumlah tiket "
        "harian. Model akan disimpan dengan versi (run-ID) dan bisa diaktifkan "
        "untuk dipakai di Dashboard Manajer."
    )

    col_left, col_right = st.columns([1, 1])
    with col_left:
        model_type = st.selectbox(
            "Arsitektur Model",
            ["GRU", "BiLSTM"],
            help="GRU lebih cepat; Bi-LSTM lebih akurat pada pola kompleks.",
        )
        lookback = st.slider(
            "Lookback (hari historis sebagai input)",
            min_value=7, max_value=60, value=DEFAULT_LOOKBACK, step=1,
        )
        horizon = st.slider(
            "Horizon Prediksi (hari ke depan)",
            min_value=3, max_value=30, value=DEFAULT_HORIZON, step=1,
        )

    with col_right:
        epochs = st.number_input(
            "Epoch maksimum",
            min_value=10, max_value=300, value=DEFAULT_EPOCHS, step=10,
            help="Early-stopping akan menghentikan training otomatis bila val_loss tidak membaik.",
        )
        batch_size = st.selectbox("Batch Size", [8, 16, 32, 64], index=2)
        st.info(
            f"📅 Estimasi: dengan {summary['total_tiket']:,} tiket dan rentang "
            f"{summary['tgl_mulai']} → {summary['tgl_selesai']}, training {model_type} "
            "biasanya selesai dalam 1–5 menit pada CPU standar."
            .replace(",", ".")
        )

    if st.button("🚀 Mulai Training", type="primary"):
        daily = load_daily_aggregate()

        progress = st.progress(0.0, text="Inisialisasi...")
        metric_holder = st.empty()
        chart_holder = st.empty()

        loss_history = []
        val_loss_history = []

        def _on_epoch(epoch: int, total: int, logs: dict):
            loss_history.append(logs.get("loss", 0.0))
            val_loss_history.append(logs.get("val_loss", 0.0))
            progress.progress(
                epoch / total,
                text=f"Epoch {epoch}/{total} · loss={logs.get('loss',0):.4f} · val_loss={logs.get('val_loss',0):.4f}",
            )
            metric_holder.metric(
                "Val Loss (terbaru)", f"{logs.get('val_loss', 0):.4f}"
            )
            # Live chart
            fig = go.Figure()
            xs = list(range(1, len(loss_history) + 1))
            fig.add_trace(go.Scatter(x=xs, y=loss_history, name="train loss"))
            fig.add_trace(go.Scatter(x=xs, y=val_loss_history, name="val loss"))
            fig.update_layout(
                height=280, margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="epoch", yaxis_title="MSE loss",
            )
            chart_holder.plotly_chart(fig, use_container_width=True)

        try:
            result = train_model(
                daily,
                model_type=model_type,
                lookback=lookback,
                horizon=horizon,
                epochs=int(epochs),
                batch_size=int(batch_size),
                progress_callback=_on_epoch,
            )
            progress.progress(1.0, text="Selesai!")

            st.success(f"✅ Training selesai — Run ID: `{result.run_id}`")
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("MAE", f"{result.metrics['MAE']:.2f} tiket")
            mc2.metric("RMSE", f"{result.metrics['RMSE']:.2f} tiket")
            mape = result.metrics["MAPE"]
            mc3.metric("MAPE", f"{mape:.1f}%" if pd.notna(mape) else "—")

            if st.button("⭐ Aktifkan run ini untuk Dashboard Manajer"):
                set_active_run(result.run_id)
                st.toast("Model aktif diperbarui!", icon="✨")
                st.rerun()

        except Exception as e:
            st.error(f"Training gagal: {e}")


# =========================================================
# TAB 3 — RIWAYAT MODEL
# =========================================================
with tab_models:
    st.subheader("Riwayat Model Terlatih")

    runs = list_runs()
    if not runs:
        st.info("Belum ada model terlatih. Lakukan training di tab **Training Model**.")
    else:
        active_id = get_active_run_id()
        st.caption(
            f"Model aktif saat ini: **{active_id or 'tidak ada'}**"
        )

        for run in runs:
            with st.container(border=True):
                cols = st.columns([2, 1, 1, 1, 1])
                badge = "⭐ AKTIF" if run["aktif"] else ""
                cols[0].markdown(
                    f"**{run['run_id']}** {badge}  \n"
                    f"<span style='color:#6B7280;font-size:0.9em;'>"
                    f"{run['model_type']} · {run['trained_at']} · {run['n_samples']} samples"
                    f"</span>",
                    unsafe_allow_html=True,
                )
                cols[1].metric("MAE", f"{run['metrics']['MAE']:.2f}")
                cols[2].metric("RMSE", f"{run['metrics']['RMSE']:.2f}")
                mape = run["metrics"]["MAPE"]
                cols[3].metric("MAPE", f"{mape:.1f}%" if pd.notna(mape) else "—")

                with cols[4]:
                    if not run["aktif"]:
                        if st.button("Aktifkan", key=f"act_{run['run_id']}"):
                            set_active_run(run["run_id"])
                            st.rerun()
                        if st.button("🗑️ Hapus", key=f"del_{run['run_id']}"):
                            delete_run(run["run_id"])
                            st.toast("Model dihapus", icon="🗑️")
                            st.rerun()
                    else:
                        st.caption("Model aktif tidak bisa dihapus.")


# =========================================================
# TAB 4 — BENCHMARK BASELINE
# =========================================================
with tab_bench:
    st.subheader("Benchmark Model vs Baseline Klasik")
    st.markdown(
        "Bandingkan performa model deep learning aktif (**GRU/Bi-LSTM**) terhadap "
        "tiga metode baseline klasik:\n\n"
        "- **Seasonal Naive (SN-7)** — besok = nilai 7 hari lalu (baseline minimum)\n"
        "- **Moving Average (MA-7)** — rata-rata 7 hari terakhir (smoothing sederhana)\n"
        "- **Holt-Winters (ETS)** — exponential smoothing dengan seasonality mingguan\n\n"
        "Semua model dievaluasi pada **anchor walk-forward yang sama** sehingga "
        "perbandingan fair. Tabel & grafik hasilnya bisa langsung dipakai untuk "
        "_Tabel Komparasi Model_ di Bab IV."
    )

    bench_summary = db_summary()
    active = get_active_run_id()

    if bench_summary["total_tiket"] == 0:
        st.warning("Belum ada data. Upload terlebih dahulu di tab **Data & Upload**.")
    elif not active:
        st.warning(
            "Belum ada model deep learning aktif. Latih dan aktifkan model di tab "
            "**Training Model** terlebih dahulu untuk perbandingan."
        )
    else:
        col_bn1, col_bn2 = st.columns([1, 3])
        with col_bn1:
            n_anchors_bn = st.number_input(
                "Jumlah Anchor Walk-Forward",
                min_value=2, max_value=10, value=4,
                help="Lebih banyak = perbandingan lebih stabil, tapi lambat.",
            )
            run_bench = st.button(
                "🏁 Jalankan Benchmark",
                type="primary",
                use_container_width=True,
            )

        with col_bn2:
            st.info(
                f"📌 Model aktif: **`{active}`**\n\n"
                "Klik tombol di kiri. Backtest walk-forward akan dijalankan pada "
                "model aktif + 3 baseline pada anchor yang sama. Mungkin perlu "
                "10-30 detik tergantung jumlah anchor."
            )

        bench_state_key = f"benchmark_{active}"

        if run_bench:
            with st.spinner("Menjalankan benchmark pada semua model..."):
                # 1) Backtest DL model
                results = {}
                dl_bt = backtest_walkforward(
                    load_daily_aggregate(),
                    forecast_fn=forecast_next,
                    run_id=active,
                    n_anchors=int(n_anchors_bn),
                )
                results[f"🧠 {active} (aktif)"] = {
                    "metrik": metrik_backtest(dl_bt),
                    "detail": dl_bt,
                }

                # 2) Backtest each baseline pada anchor yang sama
                #    backtest_walkforward deterministic berdasarkan n_total + n_anchors,
                #    jadi anchor-nya identik antar pemanggilan
                daily_full = load_daily_aggregate()
                for name, fn in BASELINES.items():
                    try:
                        bt = backtest_walkforward(
                            daily_full,
                            forecast_fn=fn,
                            run_id=None,
                            n_anchors=int(n_anchors_bn),
                        )
                        results[name] = {
                            "metrik": metrik_backtest(bt),
                            "detail": bt,
                        }
                    except Exception as e:
                        st.warning(f"Baseline `{name}` gagal: {e}")

                st.session_state[bench_state_key] = results
            st.rerun()

        # ----- Tampilkan hasil bila ada -----
        bench_results = st.session_state.get(bench_state_key)
        if bench_results:
            # Tabel komparasi
            rows = []
            for model_name, payload in bench_results.items():
                m = payload["metrik"]
                rows.append({
                    "Model": model_name,
                    "MAE (tiket)": round(m["mae"], 2),
                    "RMSE (tiket)": round(m["rmse"], 2),
                    "MAPE (%)": round(m["mape"], 1) if not pd.isna(m["mape"]) else None,
                    "Bias (tiket)": round(m["bias"], 2),
                    "N Sampel": m["n"],
                })
            comp_df = pd.DataFrame(rows).sort_values("MAE (tiket)").reset_index(drop=True)

            # Sorot model terbaik (MAE terkecil)
            def _highlight_best(row):
                if row.name == 0:  # baris pertama setelah sort = MAE terkecil
                    return ["background-color: #DCFCE7; color: #166534; font-weight: 600;"] * len(row)
                return [""] * len(row)

            st.markdown("##### 📊 Tabel Komparasi Performa")
            st.dataframe(
                comp_df.style.apply(_highlight_best, axis=1),
                use_container_width=True, hide_index=True,
            )

            best_model = comp_df.iloc[0]["Model"]
            best_mae = comp_df.iloc[0]["MAE (tiket)"]
            worst_mae = comp_df.iloc[-1]["MAE (tiket)"]
            improvement = (worst_mae - best_mae) / worst_mae * 100 if worst_mae > 0 else 0

            st.success(
                f"🏆 **Model terbaik (MAE terkecil)**: `{best_model}` dengan MAE "
                f"{best_mae:.2f} tiket — {improvement:.1f}% lebih rendah dari model terburuk."
            )

            # Bar chart MAE
            st.markdown("##### 📉 Visualisasi MAE per Model")
            fig_bn = go.Figure()
            colors = ["#0E6BA8" if "aktif" in m.lower() else "#94A3B8"
                      for m in comp_df["Model"]]
            fig_bn.add_trace(go.Bar(
                x=comp_df["Model"], y=comp_df["MAE (tiket)"],
                marker_color=colors, text=comp_df["MAE (tiket)"],
                texttemplate="%{text:.2f}", textposition="outside",
            ))
            fig_bn.update_layout(
                height=320, margin=dict(l=10, r=10, t=20, b=10),
                yaxis_title="MAE (tiket)", showlegend=False,
            )
            st.plotly_chart(fig_bn, use_container_width=True)

            # Plot prediksi vs aktual (overlay semua model)
            st.markdown("##### 📈 Prediksi vs Aktual (overlay semua model)")
            fig_overlay = go.Figure()

            # Ambil aktual dari hasil backtest pertama yang punya data
            any_detail = next(
                (v["detail"] for v in bench_results.values() if not v["detail"].empty),
                None,
            )
            if any_detail is not None:
                fig_overlay.add_trace(go.Scatter(
                    x=any_detail["tanggal"], y=any_detail["aktual"],
                    mode="markers", name="Aktual",
                    marker=dict(color="#000000", size=12, symbol="circle-open",
                                line=dict(width=2)),
                ))

            color_palette = ["#0E6BA8", "#E11D48", "#10B981", "#F59E0B", "#6366F1"]
            for i, (model_name, payload) in enumerate(bench_results.items()):
                detail = payload["detail"]
                if detail.empty:
                    continue
                fig_overlay.add_trace(go.Scatter(
                    x=detail["tanggal"], y=detail["prediksi"],
                    mode="lines+markers", name=model_name,
                    line=dict(color=color_palette[i % len(color_palette)],
                              width=2, dash="dash"),
                    marker=dict(size=6),
                ))
            fig_overlay.update_layout(
                height=400, margin=dict(l=10, r=10, t=20, b=10),
                xaxis_title="Tanggal", yaxis_title="Jumlah Tiket",
                legend=dict(orientation="h", yanchor="bottom", y=1.02,
                            xanchor="right", x=1),
                hovermode="x unified",
            )
            st.plotly_chart(fig_overlay, use_container_width=True)

            # Export CSV untuk thesis
            st.markdown("##### 💾 Ekspor Tabel Komparasi")
            csv_bytes = comp_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download CSV (untuk Bab IV thesis)",
                data=csv_bytes,
                file_name=f"benchmark_{active}.csv",
                mime="text/csv",
                use_container_width=True,
            )

            with st.expander("📝 Suggested narasi untuk Bab IV thesis"):
                st.markdown(
                    f"""
Berdasarkan hasil benchmark pada {comp_df.iloc[0]['N Sampel']} titik evaluasi
walk-forward, **`{best_model}`** menunjukkan performa terbaik dengan MAE
{best_mae:.2f} tiket. Dibandingkan dengan baseline klasik:

- **Seasonal Naive (SN-7)**: MAE
  {comp_df[comp_df['Model'].str.contains('Naive')]['MAE (tiket)'].iloc[0]
   if any(comp_df['Model'].str.contains('Naive')) else 'n/a'} tiket
- **Moving Average (MA-7)**: MAE
  {comp_df[comp_df['Model'].str.contains('Average')]['MAE (tiket)'].iloc[0]
   if any(comp_df['Model'].str.contains('Average')) else 'n/a'} tiket
- **Holt-Winters (ETS)**: MAE
  {comp_df[comp_df['Model'].str.contains('Holt')]['MAE (tiket)'].iloc[0]
   if any(comp_df['Model'].str.contains('Holt')) else 'n/a'} tiket

Hasil ini memvalidasi pilihan arsitektur deep learning untuk kasus prediksi
penjualan tiket pada CV. Eka Surya — model deep learning mampu menangkap pola
non-linear yang tidak tertangkap oleh metode statistik klasik.
                    """
                )
        else:
            st.info(
                "👆 Klik **🏁 Jalankan Benchmark** untuk membandingkan model aktif "
                "vs 3 baseline klasik. Hasil akan tersimpan di session untuk "
                "tetap terlihat selama Anda di halaman ini."
            )


# =========================================================
# TAB 5 — PENGGUNA
# =========================================================
with tab_users:
    st.subheader("Manajemen Pengguna")
    st.caption(
        "Kelola akun yang dapat mengakses dashboard. Admin punya akses ke "
        "semua halaman; manajer hanya ke Dashboard Manajer."
    )

    users = list_users()
    df_users = pd.DataFrame(users)
    df_users["Role"] = df_users["role"].map({"admin": "🔑 Admin", "manager": "👤 Manajer"})
    df_users = df_users.rename(columns={"username": "Username"})[["Username", "Role"]]
    st.dataframe(df_users, use_container_width=True, hide_index=True)

    me = current_user()

    st.divider()
    cu1, cu2 = st.columns(2)

    # ----- Tambah user -----
    with cu1:
        st.markdown("##### ➕ Tambah Pengguna")
        with st.form("add_user_form", clear_on_submit=True):
            new_username = st.text_input("Username baru", key="new_un")
            new_password = st.text_input("Password", type="password", key="new_pw")
            new_role = st.selectbox("Role", ["manager", "admin"], key="new_role")
            submit_add = st.form_submit_button("Tambah", use_container_width=True)
            if submit_add:
                if not new_username.strip() or not new_password:
                    st.error("Username dan password tidak boleh kosong.")
                elif len(new_password) < 6:
                    st.error("Password minimal 6 karakter.")
                else:
                    try:
                        add_user(new_username.strip(), new_password, new_role)
                        st.success(f"User **{new_username}** ditambahkan.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Gagal: {e}")

    # ----- Ganti password -----
    with cu2:
        st.markdown("##### 🔑 Ganti Password")
        with st.form("change_pw_form", clear_on_submit=True):
            target_user = st.selectbox(
                "Pengguna",
                [u["username"] for u in users],
                key="chg_target",
            )
            new_pw = st.text_input("Password baru", type="password", key="chg_pw")
            confirm_pw = st.text_input("Konfirmasi password", type="password", key="chg_pw2")
            submit_chg = st.form_submit_button("Update", use_container_width=True)
            if submit_chg:
                if not new_pw or len(new_pw) < 6:
                    st.error("Password minimal 6 karakter.")
                elif new_pw != confirm_pw:
                    st.error("Konfirmasi password tidak cocok.")
                else:
                    try:
                        change_password(target_user, new_pw)
                        st.success(f"Password **{target_user}** berhasil diubah.")
                    except Exception as e:
                        st.error(f"Gagal: {e}")

    # ----- Hapus user -----
    st.divider()
    st.markdown("##### 🗑️ Hapus Pengguna")
    deletable = [u["username"] for u in users if u["username"] != me["username"]]
    if not deletable:
        st.caption("Tidak ada pengguna lain yang bisa dihapus.")
    else:
        col_del1, col_del2 = st.columns([3, 1])
        with col_del1:
            target_del = st.selectbox("Pilih pengguna", deletable, key="del_target")
        with col_del2:
            st.write("")  # spacer
            if st.button("Hapus", type="secondary", use_container_width=True):
                try:
                    delete_user(target_del)
                    st.success(f"User **{target_del}** dihapus.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Gagal: {e}")

    st.caption(
        "⚠️ Anda tidak bisa menghapus akun yang sedang Anda gunakan, "
        "dan tidak bisa menghapus admin terakhir."
    )


# =========================================================
# TAB 6 — ZONA BAHAYA
# =========================================================
with tab_danger:
    st.subheader("⚠️ Reset Database")
    st.error(
        "Tindakan di bawah akan **menghapus seluruh data tiket dan log impor**. "
        "Model yang sudah dilatih tetap aman, namun perlu retraining karena "
        "datanya hilang. Tindakan tidak bisa dibatalkan."
    )

    confirm = st.text_input(
        "Ketik **HAPUS SEMUA** untuk konfirmasi:",
        placeholder="HAPUS SEMUA",
    )
    if st.button("Reset Database", disabled=(confirm != "HAPUS SEMUA")):
        reset_db()
        st.success("Database telah di-reset.")
        time.sleep(1)
        st.rerun()
