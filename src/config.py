"""Project-wide constants: paths, seed, variable groups, hospital labels.

Every other module imports paths, seeds and column groups from here, so a change
(e.g. a new output folder) is made in exactly one place.
"""
from pathlib import Path

SEED: int = 2027

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
HOURLY_PARQUET = PROCESSED_DIR / "hourly.parquet"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
FIG_DPI = 300

# --- Hospitals ---------------------------------------------------------------
# Raw sub-folder name for each hospital label (layout from scripts/download_data.sh).
HOSPITAL_DIRS = {"A": "training_setA", "B": "training_setB"}
EXPECTED_PATIENTS = {"A": 20_336, "B": 20_000}
# Okabe-Ito blue / vermillion: distinguishable with common colour-vision deficiencies.
HOSPITAL_COLORS = {"A": "#0072B2", "B": "#D55E00"}

# --- Variable groups (order matches the raw .psv header exactly) --------------
VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
# Constant within each patient (verified on all 40,336 files on 2026-12-15).
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
TIME_COL = "ICULOS"      # hours since ICU admission; the time index t
LABEL_COL = "SepsisLabel"
RAW_COLUMNS = VITALS + LABS + STATIC + [TIME_COL, LABEL_COL]  # 41 columns
MEASURED = VITALS + LABS  # time-varying measurements

# SepsisLabel = 1 from (onset - 6 h) onwards, so onset = first positive ICULOS + 6.
LABEL_SHIFT_HOURS = 6
