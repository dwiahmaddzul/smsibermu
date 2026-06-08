# Dashboard Prediktif CV. Eka Surya

> Sistem Pendukung Keputusan Manajerial untuk Agen Tiket Kapal

Implementasi tugas akhir S1 Manajemen — **Pemanfaatan Dashboard Prediktif Berbasis AI untuk Mendukung Keputusan Manajerial Agen Tiket Kapal**. Studi kasus pada CV. Eka Surya (Agen Resmi DLU, Kumai).

## Fitur Utama

Aplikasi dibagi menjadi **dua antarmuka terpisah**:

### 📊 Dashboard Manajer
Antarmuka utama untuk pengambilan keputusan harian, mencakup empat dimensi keputusan manajerial:

1. **Penerimaan Booking** — kategorisasi risiko menerima komitmen tiket baru (RENDAH/NORMAL/TINGGI/SANGAT TINGGI)
2. **Perencanaan Komisi** — proyeksi komisi harian dan kumulatif untuk cashflow
3. **Penjadwalan Promosi** — identifikasi tanggal sepi sebagai kandidat kampanye promosi
4. **Kesiapan Operasional** — antisipasi hari peak untuk persiapan staf

### ⚙️ Admin & Training
Panel backend untuk pengelolaan data dan model:

- Upload file `.xls` ekspor laporan penjualan dari **tiket.dlu.id** (multi-file)
- **Pembersihan otomatis** format DLU (auto-detect header & footer, parsing tanggal, feature engineering)
- Training model **GRU** & **Bi-LSTM** dengan progress real-time
- Manajemen versi model: aktifkan, hapus, bandingkan metrik
- Database SQLite untuk persistensi data

## Arsitektur

```
eka-surya-dashboard/
├── app.py                              # Landing page
├── config.py                           # Konfigurasi global
├── requirements.txt
├── pages/
│   ├── 1_📊_Dashboard_Manajer.py       # UI untuk manajer
│   └── 2_⚙️_Admin_Training.py          # UI untuk admin
├── src/
│   ├── data_cleaning.py                # Cleaner otomatis format DLU
│   ├── data_store.py                   # Persistensi SQLite
│   ├── feature_engineering.py          # Lag, kalender, windowing
│   ├── prediction.py                   # Inference forecast
│   ├── decision_support.py             # Logika 4 dimensi keputusan
│   └── models/
│       ├── architectures.py            # GRU & Bi-LSTM
│       └── trainer.py                  # Training, evaluasi, persistence
├── data/
│   ├── raw/                            # Audit trail file upload
│   ├── processed/
│   └── eka_surya.db                    # SQLite (auto-generated)
└── models/                             # Saved models per run
```

## Setup

### Prasyarat
- Python 3.10+
- LibreOffice (untuk konversi `.xls` legacy DLU yang OLE2-quirky)
  - Ubuntu/Debian: `sudo apt install libreoffice`
  - macOS: `brew install --cask libreoffice`
  - Windows: download dari https://www.libreoffice.org

### Instalasi
```bash
# Clone / extract project
cd eka-surya-dashboard

# Buat virtual environment (rekomendasi)
python3 -m venv venv
source venv/bin/activate          # Linux/macOS
# venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Menjalankan Aplikasi
```bash
streamlit run app.py
```
Aplikasi otomatis terbuka di `http://localhost:8501`.

## Workflow Penggunaan

### Pertama Kali
1. Buka **⚙️ Admin & Training**
2. Tab **Data & Upload** → upload file `.xls` historis (mis. data 2024 dan 2025)
3. Tab **Training Model** → pilih GRU atau Bi-LSTM, atur lookback & horizon, klik **Mulai Training**
4. Setelah training selesai, klik **Aktifkan run ini**
5. Buka **📊 Dashboard Manajer** untuk melihat prediksi dan rekomendasi

### Update Berkala
- Cukup upload file baru di tab **Data & Upload** — data lama tidak hilang (deduplikasi otomatis via `No. Tiket`)
- Re-train model secara periodik (mis. bulanan) di tab **Training Model**

## Format Data DLU yang Didukung

File `.xls` / `.xlsx` ekspor "Laporan Penjualan Tiket" dari tiket.dlu.id dengan kolom standar:

```
No., Pesanan, No. Tiket, Nopol/ID, Kelas, Gol., Gender, Penumpang,
Tgl Lahir, Asal, Telp., Muatan, Cabang, Agen, Subagen, Ekspedisi,
Kapal, Lintasan, Voyage, Jadwal, Log, Penjualan, Tarif, %, Subtotal,
Pass, Total, Ket
```

Cleaner otomatis menangani:
- Metadata header 12 baris (filter cabang, agen, tanggal)
- Footer agregat (`Jumlah PNP …`, `Jumlah Total`, `PNP Laki-Laki/Perempuan`)
- Format `.xls` legacy yang tidak terbaca xlrd langsung (auto-konversi via LibreOffice)

## Catatan Lingkup

Sesuai prinsip riset, dashboard ini **hanya** memberikan informasi pendukung pada keputusan yang dikontrol agen:

- ✅ **Dikontrol agen**: penerimaan booking, perencanaan komisi, penjadwalan promosi, kesiapan operasional
- ❌ **Domain DLU (tidak dianalisis)**: penjadwalan kapal, alokasi armada, penetapan tarif, manajemen rute

## Kontak

Tugas Akhir S1 Manajemen — Universitas Muhammadiyah Siber (SiberMu).
