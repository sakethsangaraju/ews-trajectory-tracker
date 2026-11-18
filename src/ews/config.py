"""Central configuration. Everything tunable lives here."""
from pathlib import Path

# ---- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = DATA_DIR / "artifacts"
SIM_CSV = DATA_DIR / "CS101_Student_Behavior.csv"       # simulated training set
RUKMINI_CSV = DATA_DIR / "rukmini_sheet1.csv"           # unlabeled scoring sheet
MODEL_PATH = ARTIFACT_DIR / "ews_model.joblib"

# ---- Model (kept identical to Final_Code_EWS) ------------------------------
RANDOM_STATE = 42
TRAIN_WEEK = 8                  # model is trained on week-8 features
N_ESTIMATORS = 300
CALIBRATION_CV = 3
CALIBRATION_METHOD = "sigmoid"
TEST_SIZE = 0.2

GRADE_MAP = {"A": 4, "B": 3, "C": 2, "D": 1, "E": 0.5, "F": 0}
LIST_COLUMNS = ["Weekly_Attendance", "Weekly_Logins", "Assignments",
                "Quizzes", "Programming_Projects"]
CAT_FEATURES = ["Gender", "Ethnicity", "Scholarship"]
NUMERIC_FEATURES = [
    "Avg_Attendance", "Avg_Logins", "Pct_OnTime_Assignments",
    "Avg_Quiz_Grade", "Avg_Project_Grade",
    "Trend_Attendance", "Trend_Logins", "Trend_Quiz", "Trend_OnTime",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CAT_FEATURES   # same order as the notebook
CLASSES_ORDER = ["Crisis", "Drift", "Normal"]      # LabelEncoder (alphabetical)

# ---- Dashboard / dataset ---------------------------------------------------
MIN_WEEK, MAX_WEEK = 4, 16
WEEKS_IN_TERM = 16

# Risk = 1 - P(Normal). Tiers are applied to the *calibrated* risk.
RISK_HIGH = 0.50
RISK_MEDIUM = 0.25

# ---- Explainability --------------------------------------------------------
SHAP_BACKGROUND_SIZE = 40
SHAP_MAX_EVALS = 360            # permutation evaluations per student

# ---- Recommendation engine -------------------------------------------------
REC_TOP_K = 3
REC_PARTIAL_STEP = 0.5          # "realistic" scenario: close 50% of the gap
REC_MIN_DELTA = 0.01

# ---- TNA -------------------------------------------------------------------
TNA_STATES = ["Engaged", "Steady", "Quiet", "Late", "Missed", "Struggling"]
TNA_LOGIN_HIGH = 6              # logins >= 6 -> high
TNA_LOGIN_LOW = 2               # logins <= 2 -> low
TNA_STRUGGLE_QUIZ = 1.0         # numeric quiz grade <= 1 (D/E/F)
TNA_PRUNE = 0.05
TNA_N_PERM = 1000
