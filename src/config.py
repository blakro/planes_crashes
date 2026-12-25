"""Central configuration for the aviation-crash severity project.

Every path, constant and modelling hyper-parameter that is shared across the
pipeline lives here so that the audit trail has a single source of truth.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
MODELS_DIR = REPORTS_DIR / "models"

RAW_CSV = RAW_DIR / "Airplane_Crashes_and_Fatalities_Since_1908.csv"
CLEAN_CSV = PROCESSED_DIR / "crashes_clean.csv"
FEATURES_CSV = PROCESSED_DIR / "crashes_features.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"

DOWNLOAD_MANIFEST = METADATA_DIR / "download_manifest.json"
DATA_QUALITY_REPORT = METADATA_DIR / "data_quality_report.json"

for _d in (RAW_DIR, PROCESSED_DIR, METADATA_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Data source
# --------------------------------------------------------------------------- #
# Kaggle dataset: "Airplane Crashes and Fatalities Since 1908"
# (https://www.kaggle.com/datasets/saurograndi/airplane-crashes-since-1908).
# The Kaggle CLI requires credentials that are not available in every CI
# environment, so the loader falls back to public verbatim mirrors of the very
# same CSV. All mirrors are checked against the expected schema and row count.
KAGGLE_DATASET_SLUG = "saurograndi/airplane-crashes-since-1908"
KAGGLE_SOURCE_URL = (
    "https://www.kaggle.com/datasets/saurograndi/airplane-crashes-since-1908"
)

MIRROR_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/prasertcbs/basic-dataset/master/"
    "Airplane_Crashes_and_Fatalities_Since_1908.csv",
    "https://raw.githubusercontent.com/MYCIN-AI-Club/Data-Analysis-Projects/main/"
    "Airplane_Crashes_and_Fatalities_Since_1908.csv",
    "https://raw.githubusercontent.com/emmaribeiro/DatabaseFinalProject/main/"
    "Airplane_Crashes_and_Fatalities_Since_1908.csv",
)

# Canonical Kaggle schema, used to validate whichever source answered.
EXPECTED_RAW_COLUMNS: tuple[str, ...] = (
    "Date", "Time", "Location", "Operator", "Flight #", "Route", "Type",
    "Registration", "cn/In", "Aboard", "Fatalities", "Ground", "Summary",
)
MIN_EXPECTED_ROWS = 5000

# --------------------------------------------------------------------------- #
# Target definition
# --------------------------------------------------------------------------- #
# Binary target: did the occurrence kill *everyone* on board?
# Chosen because it is unambiguous, derivable for ~99% of records, and is the
# operational question a safety board cares about (survivable vs non-survivable
# accident).
TARGET = "no_survivors"

# --------------------------------------------------------------------------- #
# Train / test partitioning
# --------------------------------------------------------------------------- #
# Primary protocol is an out-of-time split: the model is trained on the past and
# validated on the future, which is how it would be deployed. 1997 yields an
# ~85/15 partition on this dataset.
SPLIT_YEAR = 1997
RANDOM_STATE = 42
CV_FOLDS = 5

# --------------------------------------------------------------------------- #
# Operating point
# --------------------------------------------------------------------------- #
# With a 67% positive prevalence, maximising F1 degenerates: it pushes the
# cut-off down until the model predicts "no survivors" for nearly every
# occurrence (recall ~0.99, balanced accuracy ~0.52), which discriminates
# nothing while scoring well on F1. Youden's J (max TPR - FPR) is scored
# symmetrically across both classes and is the reported operating point.
# Both are computed and both are reported; only this one is used.
THRESHOLD_POLICY = "youden"

# --------------------------------------------------------------------------- #
# Feature groups
# --------------------------------------------------------------------------- #
# Columns that encode the outcome and must never reach a model.
LEAKY_OUTCOME_COLUMNS: tuple[str, ...] = (
    "fatalities", "ground", "survivors", "fatality_rate", "no_survivors",
    "any_survivor", "total_victims",
)

# Narrative-derived features. The Summary field is written *after* the
# investigation and routinely states the death toll, so these are quarantined
# from the production feature set and used only for descriptive analytics and
# for the leakage stress test in the validation dossier.
NARRATIVE_FEATURE_PREFIX = "nar_"
