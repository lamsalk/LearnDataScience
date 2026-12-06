"""Central configuration: paths, column definitions and constants."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "raw" / "credit_risk_dataset.csv"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
MODEL_PATH = MODELS_DIR / "loan_default_model.joblib"   # preprocessing pipeline + threshold
XGB_MODEL_PATH = MODELS_DIR / "xgb_model.json"           # XGBoost model in its portable JSON format
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "loan_status"  # 1 = defaulted, 0 = repaid

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
]

# loan_grade is ordinal (A = best ... G = worst), so it is encoded as 0..6
ORDINAL_FEATURES = ["loan_grade"]
GRADE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]

# Extra features created in features.add_engineered_features
ENGINEERED_FEATURES = [
    "log_income",
    "log_loan_amnt",
    "income_per_year_of_credit",
    "emp_length_missing",
    "int_rate_missing",
]

RAW_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ORDINAL_FEATURES

# Business cost assumption used to pick the decision threshold.
# Approving a loan that later defaults (false negative) loses much of the principal;
# rejecting a good customer (false positive) only loses the interest margin.
# We assume a missed default costs 5x as much as a wrongly rejected good loan.
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0
