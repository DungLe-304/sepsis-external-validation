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
FEATURES_PARQUET = PROCESSED_DIR / "features.parquet"
SPLITS_PARQUET = PROCESSED_DIR / "splits.parquet"
PREDICTIONS_DIR = PROCESSED_DIR / "predictions"  # row-level OOF/test predictions (gitignored)
MODELS_DIR = ROOT / "models"                      # fitted model files (gitignored)
FROZEN_DIR = ROOT / "results" / "frozen"          # frozen configs/thresholds (committed; no patient IDs)
DEV_DIR = ROOT / "results" / "dev"                # development-run outputs (gitignored)
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
SUMMARY_DIR = ROOT / "results" / "summary"        # README figure and table (src/summary.py)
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

# --- Cleaning (decisions 0007, 0008) -----------------------------------------
# Fixed, domain-based valid ranges (inclusive). Values outside become NaN; nothing is
# clipped. None = no bound. Not fitted to data, so applying them to the external
# hospital does not violate "no preprocessing fitted on the external hospital".
PLAUSIBLE_RANGES: dict[str, tuple[float | None, float | None]] = {
    "Temp": (25.0, 45.0),          # deg C; removes 50 and 20.9
    "FiO2": (0.20, 1.00),          # fraction; 0.02-0.06 look like L/min, 4000 / -50 are errors
    "BaseExcess": (-40.0, 40.0),   # mmol/L
    "HCO3": (2.0, None),           # mmol/L; 0 is impossible
    "Calcium": (4.0, 20.0),        # mg/dL total calcium; < 4 = ionized Ca in mmol/L (0008)
    "Resp": (None, 80.0),          # breaths/min
}
AGE_CAP = 89  # A is de-identified at 89; cap B the same way

# --- Features (Phase 2 plan, decision 0006) ----------------------------------
HOURS_SINCE_CAP = 48  # hours; caps <var>__hours_since so it cannot act as a record-length clock
COUNT_WINDOW = 24     # rows (= hours, ICULOS has no gaps) for <var>__count24h

# --- Utility score (PhysioNet 2019; decision 0017) ----------------------------
# Same constants as the official evaluate_sepsis_score.py (commit 467c49b). Time is
# measured as ICULOS - onset_iculos (decision 0004).
UTILITY: dict[str, float] = dict(
    dt_early=-12, dt_optimal=-6, dt_late=3,
    max_u_tp=1.0, min_u_fn=-2.0, u_fp=-0.05, u_tn=0.0,
)

# --- Models (decision 0014) and tuning (decision 0015) ------------------------
# LightGBM, scikit-learn API names: colsample_bytree = feature_fraction,
# reg_lambda = lambda_l2, subsample = bagging_fraction, n_jobs = num_threads.
LGBM_THREADS = 4  # fixed in Phase 3 Task 8: 4 threads as fast as 8 (decision 0014); never change after the freeze
LGBM_FIXED: dict[str, object] = dict(
    objective="binary", learning_rate=0.05, subsample=0.8, subsample_freq=1,
    deterministic=True, force_row_wise=True, random_state=SEED, n_jobs=LGBM_THREADS, verbose=-1,
)
LGBM_GRID: dict[str, list] = dict(
    num_leaves=[15, 31, 63, 127],
    min_child_samples=[50, 200, 1000],
    colsample_bytree=[0.5, 0.8, 1.0],
    reg_lambda=[0.0, 1.0, 10.0],
)
LGBM_N_CONFIGS = 12
LR_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # inverse L2 strength; passed to sklearn as alpha = 1/C
LR_MAX_ITER = 2000
ES_INNER_FRAC = 0.10  # inner patient split for LightGBM early stopping
ES_ROUNDS = 100
MAX_TREES = 3000

# --- Phase 4 (decisions 0018-0023; all designed after the Phase 3 test results) ---
# Output folders are derived at run time by src.guards.phase4_dirs(), so tests can
# redirect them by patching P4_RESULTS_DIR, MODELS_DIR and PREDICTIONS_DIR.
P4_RESULTS_DIR = ROOT / "results" / "phase4"     # frozen/, tables/, figures/ (committed), dev/ (gitignored)
PHASE3_MANIFEST_NAME = "phase3_manifest.json"     # sha256 of every Phase 3 artifact (decision 0020)
P4_EVAL_LOG = "phase4_eval_run.json"             # run log of src/phase4_eval.py, in the Phase 4 frozen dir

ARMS = ("no_missing", "vitals_only", "no_unit", "iculos")   # retrained per hospital (decisions 0018, 0022)
POOLED = "pooled"                                            # retrained on A80 + B80
LABEL_FIX_ARMS = ("threshold", "recal_int", "recal_int_slope")
BUDGETS: tuple = (250, 1000, 4000, "all")         # target-label budgets (decision 0019)
TEST20_BUDGETS: tuple = (1000, "all")
DRAWS_PER_FOLD_CHEAP = 10    # label fixes: 5 folds x 10 = 50 repeats per budget
DRAWS_PER_FOLD_FIT = 2       # pooled_n / local_n: 5 folds x 2 = 10 repeats
N_DRAWS_TEST20 = 50
IMPUTATION_SEEDS = (2027, 2028, 2029, 2030, 2031)   # no_missing scoring seeds; 2027 = primary
LOCAL_N_MIN_SEPTIC = 10      # local_n falls back to the imported model below this
LOCAL_N_INNER_FOLDS = 5
DONOR_POOL_MIN = 100         # a variable with fewer complete donor rows is dropped from no_missing
H2_TOP_K = 10
H2_MIN_MEASUREMENT = 5
EXPLORE_N_BOOT = 200         # paired bootstrap for exploration tables on the 80%
H2_N_BOOT = 1000
DETECT_PARAMS: dict[str, object] = dict(n_estimators=100, num_leaves=15)   # missingness detectability
