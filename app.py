"""
Landing page — Dashboard Prediktif CV. Eka Surya.

Streamlit otomatis memuat halaman dari folder `pages/`. File ini hanya
menampilkan ringkasan & navigasi.
"""
import streamlit as st

from config import APP_NAME, APP_TAGLINE, APP_VERSION, AGEN_NAMA, CABANG_HOME_LONG
from src.auth import require_auth, sidebar_user_info, current_user
from src.data_store import db_summary, init_db


st.set_page_config(
    page_title=APP_NAME,
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

# Gate: butuh login (role apa saja)
require_auth()
sidebar_user_info()
user = current_user()

# ---------- Header ----------
col1, col2 = st.columns([3, 1])
with col1:
    st.title(f"⚓ {APP_NAME}")
    st.markdown(f"**{APP_TAGLINE}**")
    st.caption(f"{AGEN_NAMA} · Agen Resmi PT. Dharma Lautan Utama · {CABANG_HOME_LONG}")
with col2:
    st.markdown(f"<div style='text-align:right; padding-top:1rem; color:#6B7280;'>"
                f"v{APP_VERSION}</div>", unsafe_allow_html=True)

st.divider()

# ---------- Status data ----------
summary = db_summary()

if summary["total_tiket"] == 0:
    st.warning(
        "🚀 **Belum ada data di sistem.** Buka halaman **⚙️ Admin & Training** "
        "di sidebar untuk meng-upload file laporan penjualan dari tiket.dlu.id."
    )
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tiket Tersimpan", f"{summary['total_tiket']:,}".replace(",", "."))
    c2.metric("Rentang Data",
              f"{summary['tgl_mulai']} → {summary['tgl_selesai']}"
              if summary["tgl_mulai"] else "—")
    c3.metric("Lintasan", summary["jumlah_lintasan"])
    c4.metric("Kapal", summary["jumlah_kapal"])

st.divider()

# ---------- Navigasi ----------
st.subheader("Navigasi Aplikasi")

col_a, col_b = st.columns(2)
with col_a:
    st.markdown("""
    ### 📊 Dashboard Manajer
    Antarmuka utama untuk **pengambilan keputusan manajerial** harian.
    
    Mencakup empat dimensi keputusan:
    - **Penerimaan Booking** — pertimbangan menerima komitmen tiket baru
    - **Perencanaan Komisi** — proyeksi pendapatan untuk cashflow
    - **Penjadwalan Promosi** — identifikasi tanggal sepi
    - **Kesiapan Operasional** — antisipasi hari peak
    """)
    if summary["total_tiket"] > 0:
        st.success("✓ Data siap dianalisis")
    else:
        st.info("Tersedia setelah ada data & model aktif")

with col_b:
    st.markdown("""
    ### ⚙️ Admin & Training
    Panel backend untuk **pengelolaan data dan model AI**.
    
    Fitur:
    - Upload file `.xls` ekspor laporan penjualan DLU
    - Pembersihan otomatis (auto-cleaning) format DLU
    - Training model **GRU** & **Bi-LSTM**
    - Manajemen versi model (aktifkan/hapus)
    - Reset database
    """)
    st.info("Akses utama untuk operator/admin agen")

st.divider()

# ---------- Latar belakang penelitian ----------
with st.expander("📖 Tentang Penelitian Ini"):
    st.markdown(f"""
    Dashboard ini merupakan implementasi dari skripsi:
    > *Pemanfaatan Dashboard Prediktif Berbasis AI untuk Mendukung Keputusan
    > Manajerial Agen Tiket Kapal*
    
    Studi kasus pada **{AGEN_NAMA}**, agen resmi PT. Dharma Lautan Utama di
    {CABANG_HOME_LONG}. Penelitian ini berfokus pada perspektif **UMKM agen
    tiket sebagai reseller** — sebuah sudut pandang yang masih jarang
    dieksplorasi dibandingkan riset pada operator kapal atau pelabuhan.
    
    Model time-series yang digunakan: **GRU** dan **Bi-LSTM**, yang dilatih
    pada data penjualan historis dari sistem reservasi DLU.
    
    **Penting:** dashboard ini hanya menyajikan informasi pendukung pada
    keputusan yang dikontrol oleh agen — yaitu booking acceptance, perencanaan
    komisi, penjadwalan promosi, dan kesiapan operasional. Keputusan terkait
    armada, jadwal, dan tarif tetap berada pada wewenang DLU.
    """)

st.markdown(
    "<div style='text-align:center; color:#9CA3AF; padding-top:2rem;'>"
    f"© 2026 {AGEN_NAMA} · Tugas Akhir S1 Manajemen, SiberMu"
    "</div>",
    unsafe_allow_html=True,
)
