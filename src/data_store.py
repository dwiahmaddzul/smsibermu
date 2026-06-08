"""
Penyimpanan data persisten menggunakan SQLite.

Admin meng-upload file ekspor DLU secara bertahap (2024, 2025, dst.).
Data dibersihkan oleh `data_cleaning.clean_dlu_file()` lalu di-upsert ke
SQLite dengan kunci unik `No. Tiket`. Dashboard manajer menarik data
agregat dari DB ini.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

from config import DB_PATH


SCHEMA_TIKET = """
CREATE TABLE IF NOT EXISTS tiket (
    no_tiket        TEXT PRIMARY KEY,
    pesanan         TEXT,
    nopol_id        TEXT,
    kelas           TEXT,
    golongan        TEXT,
    gender          TEXT,
    penumpang       TEXT,
    asal            TEXT,
    muatan          TEXT,
    cabang          TEXT,
    agen            TEXT,
    subagen         TEXT,
    kapal           TEXT,
    lintasan        TEXT,
    voyage          INTEGER,
    pelabuhan_asal  TEXT,
    pelabuhan_tujuan TEXT,
    arah            TEXT,
    tipe_tiket      TEXT,
    jadwal          TEXT,         -- ISO datetime
    penjualan       TEXT,         -- ISO datetime
    tgl_penjualan   TEXT,         -- YYYY-MM-DD
    tgl_keberangkatan TEXT,
    lead_time_hari  INTEGER,
    tarif           REAL,
    persen          REAL,
    subtotal        REAL,
    pass_fee        REAL,
    total           REAL,
    komisi_nominal  REAL,
    sumber_file     TEXT,         -- audit trail
    diimpor_pada    TEXT          -- timestamp impor
);
CREATE INDEX IF NOT EXISTS ix_tiket_tgl_jual ON tiket(tgl_penjualan);
CREATE INDEX IF NOT EXISTS ix_tiket_lintasan ON tiket(lintasan);
CREATE INDEX IF NOT EXISTS ix_tiket_kapal ON tiket(kapal);
"""

SCHEMA_IMPORT_LOG = """
CREATE TABLE IF NOT EXISTS import_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    nama_file       TEXT,
    diimpor_pada    TEXT,
    baris_baru      INTEGER,
    baris_duplikat  INTEGER,
    rentang_mulai   TEXT,
    rentang_selesai TEXT,
    catatan         TEXT
);
"""

# Mapping nama kolom DataFrame → kolom SQLite
COLUMN_MAP = {
    "No. Tiket": "no_tiket",
    "Pesanan": "pesanan",
    "Nopol / ID": "nopol_id",
    "Kelas": "kelas",
    "Gol.": "golongan",
    "Gender": "gender",
    "Penumpang": "penumpang",
    "Asal": "asal",
    "Muatan": "muatan",
    "Cabang": "cabang",
    "Agen": "agen",
    "Subagen": "subagen",
    "Kapal": "kapal",
    "Lintasan": "lintasan",
    "Voyage": "voyage",
    "pelabuhan_asal": "pelabuhan_asal",
    "pelabuhan_tujuan": "pelabuhan_tujuan",
    "arah": "arah",
    "tipe_tiket": "tipe_tiket",
    "Jadwal": "jadwal",
    "Penjualan": "penjualan",
    "tgl_penjualan": "tgl_penjualan",
    "tgl_keberangkatan": "tgl_keberangkatan",
    "lead_time_hari": "lead_time_hari",
    "Tarif": "tarif",
    "%": "persen",
    "Subtotal": "subtotal",
    "Pass": "pass_fee",
    "Total": "total",
    "komisi_nominal": "komisi_nominal",
}


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    """Context manager koneksi SQLite (auto-commit/close)."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Inisialisasi skema DB (idempoten)."""
    with get_conn() as conn:
        conn.executescript(SCHEMA_TIKET)
        conn.executescript(SCHEMA_IMPORT_LOG)


def _df_to_sql_records(df: pd.DataFrame, sumber_file: str) -> pd.DataFrame:
    """Rename kolom DataFrame agar match skema SQLite."""
    cols_present = {src: dst for src, dst in COLUMN_MAP.items() if src in df.columns}
    out = df[list(cols_present.keys())].rename(columns=cols_present).copy()

    # Convert datetime → ISO string (SQLite tidak punya tipe datetime native)
    for c in ("jadwal", "penjualan", "tgl_penjualan", "tgl_keberangkatan"):
        if c in out.columns:
            out[c] = pd.to_datetime(out[c], errors="coerce").astype(str)
            out.loc[out[c] == "NaT", c] = None

    out["sumber_file"] = sumber_file
    out["diimpor_pada"] = pd.Timestamp.now().isoformat(timespec="seconds")

    # SQLite tidak mengenal pandas NA / NaN — konversi ke None
    out = out.astype(object).where(pd.notnull(out), None)
    return out


def upsert_tiket(
    df_clean: pd.DataFrame,
    *,
    sumber_file: str,
    catatan: Optional[str] = None,
) -> dict:
    """Upsert (insert-or-replace) data tiket bersih ke DB.

    Returns
    -------
    dict — ringkasan impor (baris baru, duplikat, dst).
    """
    init_db()
    records = _df_to_sql_records(df_clean, sumber_file=sumber_file)

    with get_conn() as conn:
        # Hitung berapa no_tiket yang sudah ada (= duplikat akan di-replace)
        ids = records["no_tiket"].tolist()
        if ids:
            placeholders = ",".join("?" for _ in ids)
            existing = conn.execute(
                f"SELECT COUNT(*) FROM tiket WHERE no_tiket IN ({placeholders})",
                ids,
            ).fetchone()[0]
        else:
            existing = 0
        baris_baru = len(records) - existing

        # Insert-or-replace
        cols = list(records.columns)
        placeholders = ",".join("?" for _ in cols)
        sql = f"INSERT OR REPLACE INTO tiket ({','.join(cols)}) VALUES ({placeholders})"
        conn.executemany(sql, records.itertuples(index=False, name=None))

        # Log impor
        rentang_mulai = records["tgl_penjualan"].dropna().min() if "tgl_penjualan" in records else None
        rentang_selesai = records["tgl_penjualan"].dropna().max() if "tgl_penjualan" in records else None
        conn.execute(
            """INSERT INTO import_log
            (nama_file, diimpor_pada, baris_baru, baris_duplikat,
             rentang_mulai, rentang_selesai, catatan)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                sumber_file,
                pd.Timestamp.now().isoformat(timespec="seconds"),
                int(baris_baru),
                int(existing),
                rentang_mulai,
                rentang_selesai,
                catatan,
            ),
        )

    return {
        "nama_file": sumber_file,
        "total_baris": len(records),
        "baris_baru": int(baris_baru),
        "baris_duplikat_direplace": int(existing),
        "rentang_mulai": rentang_mulai,
        "rentang_selesai": rentang_selesai,
    }


# =========================================================
# Query helpers untuk dashboard manajer
# =========================================================
def load_all_tiket() -> pd.DataFrame:
    """Ambil semua data tiket sebagai DataFrame siap analisis."""
    init_db()
    with get_conn() as conn:
        df = pd.read_sql(
            "SELECT * FROM tiket ORDER BY tgl_penjualan",
            conn,
            parse_dates=["jadwal", "penjualan", "tgl_penjualan", "tgl_keberangkatan"],
        )
    return df


def load_daily_aggregate(
    *,
    lintasan: Optional[list[str]] = None,
    tgl_mulai: Optional[str] = None,
    tgl_selesai: Optional[str] = None,
    group_by_lintasan: bool = False,
) -> pd.DataFrame:
    """Agregat harian: tiket terjual, total penjualan, komisi."""
    init_db()
    select_cols = ["tgl_penjualan"]
    if group_by_lintasan:
        select_cols.append("lintasan")
    select_str = ",".join(select_cols)

    where_clauses, params = [], []
    if lintasan:
        where_clauses.append(f"lintasan IN ({','.join('?' for _ in lintasan)})")
        params.extend(lintasan)
    if tgl_mulai:
        where_clauses.append("tgl_penjualan >= ?")
        params.append(tgl_mulai)
    if tgl_selesai:
        where_clauses.append("tgl_penjualan <= ?")
        params.append(tgl_selesai)
    where = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    sql = f"""
        SELECT {select_str},
               COUNT(*) AS jumlah_tiket,
               SUM(total) AS total_penjualan,
               SUM(komisi_nominal) AS total_komisi,
               AVG(tarif) AS tarif_rata2,
               AVG(lead_time_hari) AS lead_time_rata2
        FROM tiket
        {where}
        GROUP BY {select_str}
        ORDER BY {select_str}
    """
    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=params, parse_dates=["tgl_penjualan"])
    return df


def db_summary() -> dict:
    """Ringkasan database untuk halaman admin."""
    init_db()
    with get_conn() as conn:
        cur = conn.cursor()
        total = cur.execute("SELECT COUNT(*) FROM tiket").fetchone()[0]
        rentang = cur.execute(
            "SELECT MIN(tgl_penjualan), MAX(tgl_penjualan) FROM tiket"
        ).fetchone()
        n_lintasan = cur.execute(
            "SELECT COUNT(DISTINCT lintasan) FROM tiket"
        ).fetchone()[0]
        n_kapal = cur.execute(
            "SELECT COUNT(DISTINCT kapal) FROM tiket"
        ).fetchone()[0]
        per_lintasan = pd.read_sql(
            """SELECT lintasan, COUNT(*) AS jml_tiket,
                      SUM(total) AS total_penjualan,
                      SUM(komisi_nominal) AS total_komisi
               FROM tiket
               WHERE lintasan IS NOT NULL
               GROUP BY lintasan
               ORDER BY jml_tiket DESC""",
            conn,
        )
        log = pd.read_sql(
            "SELECT * FROM import_log ORDER BY id DESC LIMIT 20", conn
        )
    return {
        "total_tiket": total,
        "tgl_mulai": rentang[0],
        "tgl_selesai": rentang[1],
        "jumlah_lintasan": n_lintasan,
        "jumlah_kapal": n_kapal,
        "per_lintasan": per_lintasan,
        "log_impor": log,
    }


def reset_db() -> None:
    """Hapus semua data tiket (jangan keseringan)."""
    init_db()
    with get_conn() as conn:
        conn.execute("DELETE FROM tiket")
        conn.execute("DELETE FROM import_log")
