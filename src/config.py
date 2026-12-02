# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: общие настройки проекта, пути хранения и параметры воспроизводимости.

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_VERSION = "0.3.2"
STUDENT_NAME = "Корзинов Егор Юрьевич"
THESIS_TITLE = "Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению"
DATASET_URL = "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/refs/heads/master/data/emp_attrition.csv"
TARGET_COLUMN = "Attrition"
RANDOM_STATE = 42

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATASET_PATH = RAW_DATA_DIR / "ibm_hr_attrition.csv"
DB_PATH = PROCESSED_DATA_DIR / "hr_attrition.sqlite3"
MODELS_DIR = PROJECT_ROOT / "models"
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
