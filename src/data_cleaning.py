"""
Auto-cleaning untuk file ekspor `Laporan Penjualan Tiket` dari tiket.dlu.id.

Format mentah dari DLU memiliki karakteristik berikut:
    Baris 0–10  : metadata filter (Cabang, Agen, rentang tanggal, dst.)
    Baris 11    : judul laporan
    Baris 12    : header kolom asli (28 kolom)
    Baris 13–N  : data transaksi tiket
    Baris N+1...: agregat footer ("Jumlah PNP ...", "Jumlah Total", "PNP Laki-Laki", "PNP Perempuan")

File .xls dari DLU adalah OLE2 dengan struktur non-standar — `xlrd` murni gagal
membacanya dengan `Workbook corruption`. Cleaner di sini memakai LibreOffice
(`soffice`) untuk mengonversi ke `.xlsx` lebih dulu bila perlu, lalu memparsing
dengan openpyxl/pandas.
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd


@contextlib.contextmanager
def _silence_stdio():
    """Redirect stdout/stderr ke /dev/null (xlrd suka nge-print diagnostic
    saat OLE2 dari DLU dianggap corrupt — silent supaya log bersih)."""
    devnull = open(os.devnull, "w")
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = devnull, devnull
    try:
        yield
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        devnull.close()

# ---------------------------------------------------------
# Konstanta sesuai struktur ekspor DLU
# ---------------------------------------------------------
EXPECTED_COLUMNS = [
    "No.", "Pesanan", "No. Tiket", "Nopol / ID", "Kelas", "Gol.", "Gender",
    "Penumpang", "Tgl Lahir", "Asal", "Telp.", "Muatan", "Cabang", "Agen",
    "Subagen", "Ekspedisi", "Kapal", "Lintasan", "Voyage", "Jadwal", "Log",
    "Penjualan", "Tarif", "%", "Subtotal", "Pass", "Total", "Ket",
]

# Penanda baris footer yang harus dibuang
FOOTER_MARKERS = (
    "Jumlah PNP", "Jumlah Total", "PNP Laki-Laki", "PNP Perempuan",
    "Jumlah Komisi", "Jumlah Pass", "Total ",
)


# =========================================================
# 1) Pembacaan file (handle .xls legacy + .xlsx)
# =========================================================
def _find_soffice() -> Optional[str]:
    """Cari executable LibreOffice di PATH atau lokasi standar Windows/macOS."""
    import shutil
    # 1) Cari di PATH (Linux/macOS biasanya ke-detect)
    for name in ("soffice", "soffice.exe", "libreoffice"):
        path = shutil.which(name)
        if path:
            return path
    # 2) Lokasi standar Windows
    candidates = [
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        # 3) Lokasi standar macOS
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def _convert_xls_to_xlsx(xls_path: Path) -> Path:
    """Konversi .xls legacy ke .xlsx via LibreOffice (soffice).

    DLU mengekspor OLE2 yang sering ditolak xlrd. Konversi via soffice
    selalu berhasil karena LO menggunakan parser sendiri yang lebih toleran.
    """
    soffice = _find_soffice()
    if not soffice:
        raise RuntimeError(
            "LibreOffice (soffice) tidak ditemukan. Install dulu:\n"
            "  - Windows: download dari https://www.libreoffice.org/download/\n"
            "  - macOS:   brew install --cask libreoffice\n"
            "  - Linux:   sudo apt install libreoffice"
        )

    out_dir = Path(tempfile.mkdtemp(prefix="dlu_conv_"))
    try:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "xlsx",
             "--outdir", str(out_dir), str(xls_path)],
            check=True, capture_output=True, timeout=120,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Konversi LibreOffice gagal: {e.stderr.decode(errors='replace')}"
        ) from e

    out_path = out_dir / (xls_path.stem + ".xlsx")
    if not out_path.exists():
        raise RuntimeError(f"File hasil konversi tidak ditemukan: {out_path}")
    return out_path


def _read_xls_via_xlrd_lenient(xls_path: Path) -> pd.DataFrame:
    """Baca .xls langsung via xlrd dengan flag tolerant.

    `ignore_workbook_corruption=True` melewati cek integritas xlrd yang
    sering false-positive di file ekspor DLU. Bila berhasil, kita gak perlu
    LibreOffice sama sekali — ideal untuk user Windows tanpa soffice.
    """
    import xlrd
    with _silence_stdio():
        book = xlrd.open_workbook(str(xls_path), ignore_workbook_corruption=True)
        sheet = book.sheet_by_index(0)
        data = [
            [sheet.cell_value(r, c) for c in range(sheet.ncols)]
            for r in range(sheet.nrows)
        ]
    return pd.DataFrame(data)


def read_dlu_raw(file_path: str | Path) -> pd.DataFrame:
    """Baca file mentah DLU (.xls atau .xlsx) tanpa header — semua kolom ke-N."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    suffix = file_path.suffix.lower()
    if suffix == ".xls":
        # Strategy 1: xlrd standar (paling cepat — sering gagal di file DLU)
        try:
            with _silence_stdio():
                return pd.read_excel(file_path, header=None, engine="xlrd")
        except Exception:
            pass
        # Strategy 2: xlrd dengan ignore_workbook_corruption (works tanpa LibreOffice)
        try:
            return _read_xls_via_xlrd_lenient(file_path)
        except Exception:
            pass
        # Strategy 3: konversi via LibreOffice (paling robust, tapi butuh install)
        xlsx_path = _convert_xls_to_xlsx(file_path)
        return pd.read_excel(xlsx_path, header=None, engine="openpyxl")
    elif suffix == ".xlsx":
        return pd.read_excel(file_path, header=None, engine="openpyxl")
    else:
        raise ValueError(f"Format tidak didukung: {suffix}. Gunakan .xls atau .xlsx")


# =========================================================
# 2) Deteksi & potong header + footer
# =========================================================
def _find_header_row(df_raw: pd.DataFrame) -> int:
    """Cari baris header yang dimulai dengan 'No.' di kolom 0."""
    for i in range(min(30, len(df_raw))):
        cell = str(df_raw.iat[i, 0]).strip() if pd.notna(df_raw.iat[i, 0]) else ""
        if cell == "No.":
            return i
    # Fallback: asumsi baris 12 (struktur standar DLU)
    return 12


def _drop_footer_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Buang baris agregat di akhir laporan (Jumlah PNP, dll)."""
    no_col = df["No."].astype(str)
    is_footer = no_col.str.startswith(FOOTER_MARKERS, na=False) | (no_col == "nan")
    # Juga buang baris yang No.-nya kosong namun ada teks di kolom lain (NaN row)
    is_empty_no = df["No."].isna()
    return df.loc[~(is_footer | is_empty_no)].copy()


# =========================================================
# 3) Type coercion & feature engineering dasar
# =========================================================
def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Konversi tipe kolom + buang whitespace pada kategori."""
    # Tanggal/waktu
    for col in ("Jadwal", "Log", "Penjualan", "Tgl Lahir"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Numerik
    for col in ("Tarif", "%", "Subtotal", "Pass", "Total", "Voyage", "No."):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Strip whitespace pada kategori
    for col in ("Kelas", "Gol.", "Kapal", "Lintasan", "Cabang", "Agen", "Subagen"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    return df


def _add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tambah fitur turunan yang dibutuhkan analisis & model."""
    # Tanggal saja (tanpa jam) — untuk agregasi harian
    df["tgl_penjualan"] = df["Penjualan"].dt.normalize()
    df["tgl_keberangkatan"] = df["Jadwal"].dt.normalize()

    # Lead time: berapa hari sebelum keberangkatan tiket dibeli
    df["lead_time_hari"] = (
        df["tgl_keberangkatan"] - df["tgl_penjualan"]
    ).dt.days

    # Komisi nominal: Tarif - Subtotal (Subtotal = tarif setelah dipotong %)
    df["komisi_nominal"] = df["Tarif"] - df["Subtotal"]

    # Origin–destination dari Lintasan (KUM-SUB → asal=KUM, tujuan=SUB)
    lintasan = df["Lintasan"].astype("string").fillna("")
    df["pelabuhan_asal"] = lintasan.str.split("-").str[0]
    df["pelabuhan_tujuan"] = lintasan.str.split("-").str[1]

    # Apakah outbound (dari Kumai) atau inbound (menuju Kumai)
    df["arah"] = "lain"
    df.loc[df["pelabuhan_asal"] == "KUM", "arah"] = "outbound"   # KUM ke luar
    df.loc[df["pelabuhan_tujuan"] == "KUM", "arah"] = "inbound"  # masuk ke KUM

    # Tipe tiket: penumpang (P/L gender ada) vs kendaraan (Gol mengandung 'GOL')
    gol = df["Gol."].astype("string").fillna("")
    df["tipe_tiket"] = "penumpang"
    df.loc[gol.str.contains("GOL", na=False), "tipe_tiket"] = "kendaraan"

    return df


# =========================================================
# 4) Pipeline utama: clean()
# =========================================================
def clean_dlu_file(
    file_path: str | Path,
    *,
    verbose: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Pipeline cleaning lengkap untuk satu file ekspor DLU.

    Returns
    -------
    df : pd.DataFrame
        Data tiket yang sudah bersih + fitur turunan.
    meta : dict
        Ringkasan: jumlah baris awal, jumlah footer dibuang, rentang tanggal, dll.
    """
    file_path = Path(file_path)
    df_raw = read_dlu_raw(file_path)

    # 1. Temukan header & potong
    hdr_row = _find_header_row(df_raw)
    df = df_raw.iloc[hdr_row + 1:].copy()
    df.columns = df_raw.iloc[hdr_row].tolist()
    df = df.reset_index(drop=True)

    # 2. Normalisasi nama kolom (jaga-jaga ada whitespace)
    df.columns = [str(c).strip() for c in df.columns]

    # 3. Pastikan kolom yang diharapkan ada (boleh ada tambahan)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Kolom yang diharapkan tidak ditemukan: {missing}. "
            f"Format file mungkin sudah berubah dari standar DLU."
        )

    rows_before_footer = len(df)
    df = _drop_footer_rows(df)
    rows_after_footer = len(df)

    # 4. Type coercion
    df = _coerce_types(df)

    # 5. Buang baris yang masih invalid (tanpa tanggal penjualan/jadwal)
    rows_before_valid = len(df)
    df = df.dropna(subset=["Penjualan", "Jadwal", "Lintasan", "Kapal"])
    rows_after_valid = len(df)

    # 6. Fitur turunan
    df = _add_derived_features(df)

    # 7. Metadata laporan
    meta = {
        "nama_file": file_path.name,
        "baris_mentah": len(df_raw),
        "footer_dibuang": rows_before_footer - rows_after_footer,
        "baris_invalid_dibuang": rows_before_valid - rows_after_valid,
        "total_tiket_bersih": len(df),
        "rentang_penjualan_mulai": df["Penjualan"].min(),
        "rentang_penjualan_selesai": df["Penjualan"].max(),
        "lintasan_unik": sorted(df["Lintasan"].dropna().unique().tolist()),
        "kapal_unik": sorted(df["Kapal"].dropna().unique().tolist()),
        "kelas_unik": sorted(df["Kelas"].dropna().unique().tolist()),
    }

    if verbose:
        print(f"[clean] {file_path.name}")
        for k, v in meta.items():
            print(f"  {k}: {v}")

    return df, meta


# =========================================================
# 5) Agregasi harian (input untuk model deret waktu)
# =========================================================
def aggregate_daily(
    df: pd.DataFrame,
    by: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Agregasi harian berdasarkan tanggal penjualan.

    Parameters
    ----------
    by : list[str] | None
        Kolom tambahan untuk groupby (mis. ["Lintasan"] atau
        ["Lintasan", "Kelas"]). Jika None → agregat total per hari.
    """
    group_cols = ["tgl_penjualan"] + (by or [])
    agg = (
        df.groupby(group_cols, dropna=False)
        .agg(
            jumlah_tiket=("No. Tiket", "count"),
            total_penjualan=("Total", "sum"),
            total_komisi=("komisi_nominal", "sum"),
            tarif_rata2=("Tarif", "mean"),
            lead_time_rata2=("lead_time_hari", "mean"),
        )
        .reset_index()
        .sort_values(group_cols)
    )
    return agg


def combine_files(
    file_paths: list[str | Path],
    *,
    verbose: bool = False,
) -> tuple[pd.DataFrame, list[dict]]:
    """Clean & gabungkan beberapa file. Berguna saat admin upload multiple file."""
    frames, metas = [], []
    for p in file_paths:
        df, meta = clean_dlu_file(p, verbose=verbose)
        frames.append(df)
        metas.append(meta)
    if not frames:
        return pd.DataFrame(), []
    combined = pd.concat(frames, ignore_index=True)
    # Dedup berdasarkan No. Tiket (unik di sistem DLU)
    combined = combined.drop_duplicates(subset=["No. Tiket"]).reset_index(drop=True)
    return combined, metas


if __name__ == "__main__":
    # Smoke test manual
    import sys
    if len(sys.argv) > 1:
        df, meta = clean_dlu_file(sys.argv[1], verbose=True)
        print(f"\nDaily aggregate sample:")
        print(aggregate_daily(df).head(10).to_string())
