"""
config.py
Central configuration — all thresholds, paths, and model parameters live here.
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).resolve().parent
DATA_RAW    = ROOT_DIR / "data" / "raw"
PLOTS_DIR   = ROOT_DIR / "outputs" / "plots"
REPORTS_DIR = ROOT_DIR / "outputs" / "reports"
MODELS_DIR  = ROOT_DIR / "outputs" / "models"

for _dir in [DATA_RAW, PLOTS_DIR, REPORTS_DIR, MODELS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ── Data ──────────────────────────────────────────────────────────────────────
TARGET_COL          = "TARGET"
ID_COL              = "SK_ID_CURR"
RANDOM_STATE        = 42
TEST_SIZE           = 0.2

# ── Preprocessing ─────────────────────────────────────────────────────────────
MISSING_DROP_THRESHOLD  = 0.40   # Drop columns with >40% missing
NEAR_ZERO_VAR_THRESHOLD = 0.01   # Drop columns where >99% of values are identical

# ── WoE / IV ──────────────────────────────────────────────────────────────────
IV_WEAK_THRESHOLD        = 0.02  # IV < 0.02  → useless predictor
IV_STRONG_THRESHOLD      = 0.50  # IV > 0.50  → suspiciously strong (possible leakage)
WOE_BINS                 = 10    # Number of bins for continuous features

# ── Model ─────────────────────────────────────────────────────────────────────
LOGISTIC_MAX_ITER   = 1000
LGBM_PARAMS = {
    "objective":        "binary",
    "metric":           "auc",
    "learning_rate":    0.05,
    "num_leaves":       31,
    "min_child_samples": 50,
    "n_estimators":     500,
    "early_stopping_rounds": 50,
    "random_state":     RANDOM_STATE,
    "verbose":          -1,
}

# ── Evaluation ────────────────────────────────────────────────────────────────
# Gini = 2 * AUC - 1; KS = max separation between TPR and FPR curves
# These are the standard credit risk reporting metrics
EVAL_METRICS = ["roc_auc", "gini", "ks_statistic", "average_precision"]