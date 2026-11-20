from pathlib import Path
import pandas as pd

from src.config import DATASET_URL, RAW_DATA_DIR, TARGET_COLUMN


def validate_dataset(data: pd.DataFrame) -> None:
    if data.empty:
        raise ValueError("Таблица не содержит строк.")
    if data.columns.duplicated().any():
        raise ValueError("В таблице обнаружены повторяющиеся названия столбцов.")
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"В таблице отсутствует целевой столбец {TARGET_COLUMN}.")

    target = data[TARGET_COLUMN]
    values = set(target.dropna().astype(str).str.strip().str.lower())
    if target.isna().any() or not values or not values.issubset({"yes", "no"}):
        raise ValueError("В Attrition должны содержаться только значения Yes и No без пропусков.")


def load_dataset(source=DATASET_URL) -> pd.DataFrame:
    if hasattr(source, "seek"):
        source.seek(0)
    try:
        data = pd.read_csv(source, encoding="utf-8-sig")
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        data = pd.read_csv(source, encoding="cp1251")

    data.columns = [str(column).strip() for column in data.columns]
    validate_dataset(data)
    return data


def download_default_dataset(destination=None) -> Path:
    data = load_dataset(DATASET_URL)
    path = Path(destination) if destination else RAW_DATA_DIR / "ibm_hr_attrition.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, encoding="utf-8-sig")
    return path


if __name__ == "__main__":
    print(f"Датасет сохранён: {download_default_dataset()}")
