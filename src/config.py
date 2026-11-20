from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_VERSION = "0.2.0"
DATASET_URL = "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/refs/heads/master/data/emp_attrition.csv"
TARGET_COLUMN = "Attrition"
RANDOM_STATE = 42

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENTS_DIR = MODELS_DIR / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"

EXCLUDED_COLUMNS = [
    "EmployeeNumber",
    "EmployeeCount",
    "Over18",
    "StandardHours",
    "Age",
    "Gender",
    "MaritalStatus",
]
