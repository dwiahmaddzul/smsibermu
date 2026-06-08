"""
Konfigurasi global aplikasi.

Lokasi data, model, dan parameter default untuk pipeline training & prediksi.
"""
from pathlib import Path

# ============================================================
# Lokasi direktori
# ============================================================
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = DATA_DIR / "eka_surya.db"

# Pastikan direktori ada
for _p in (RAW_DIR, PROCESSED_DIR, MODELS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ============================================================
# Identitas Agen
# ============================================================
AGEN_NAMA = "CV. EKA SURYA"
CABANG_HOME = "KUM"  # Kumai
CABANG_HOME_LONG = "Kumai, Kotawaringin Barat"

# ============================================================
# Konfigurasi model time-series (default)
# ============================================================
DEFAULT_LOOKBACK = 30        # n hari historis sebagai input sekuens
DEFAULT_HORIZON = 14         # n hari prediksi ke depan
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 50
DEFAULT_VAL_SPLIT = 0.15
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_PATIENCE = 8         # early-stopping patience

# Hyperparameter arsitektur default
DEFAULT_GRU_UNITS = 64
DEFAULT_BILSTM_UNITS = 64
DEFAULT_DROPOUT = 0.20

# ============================================================
# Empat dimensi keputusan manajerial (sesuai proposal)
# ============================================================
DECISION_DIMENSIONS = {
    "booking_acceptance": "Penerimaan Booking",
    "commission_planning": "Perencanaan Komisi",
    "promotion_timing": "Penjadwalan Promosi",
    "operational_readiness": "Kesiapan Operasional",
}

# ============================================================
# Versi
# ============================================================
APP_VERSION = "0.1.0"
APP_NAME = "Dashboard Prediktif CV. Eka Surya"
APP_TAGLINE = "Sistem Pendukung Keputusan Manajerial Agen Tiket Kapal"
