# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: получение, проверка и локальное сохранение исходных HR-данных.

"""Загрузка, проверка и локальное сохранение HR-датасетов."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATASET_PATH, DATASET_URL, RAW_DATA_DIR, TARGET_COLUMN


def validate_dataset(data: pd.DataFrame) -> None:
    """Проверяет минимальные требования к таблице для обучения."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Загруженный объект не является таблицей pandas.DataFrame.")
    if data.empty:
        raise ValueError("Таблица не содержит строк.")
    if data.columns.duplicated().any():
        raise ValueError("В таблице обнаружены повторяющиеся названия столбцов.")
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"В таблице отсутствует целевой столбец {TARGET_COLUMN}.")
    target = data[TARGET_COLUMN]
    values = set(target.dropna().astype(str).str.strip().str.lower())
    if target.isna().any() or not values or not values.issubset({"yes", "no"}):
        raise ValueError(
            "В Attrition должны содержаться только значения Yes и No без пропусков."
        )
    if len(values) != 2:
        raise ValueError("В Attrition должны присутствовать оба класса Yes и No.")


def _read_csv_with_fallback(source: Any) -> pd.DataFrame:
    """Пробует распространённые кодировки CSV и возвращает первую успешную таблицу."""
    errors = []
    encodings = ["utf-8-sig", "utf-8", "cp1251", "latin-1"]
    for encoding in encodings:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, encoding=encoding)
        except UnicodeDecodeError as error:
            errors.append(str(error))
        except pd.errors.ParserError as error:
            raise ValueError(f"Не удалось разобрать CSV: {error}") from error
    raise ValueError(
        "Не удалось определить кодировку CSV. Сохраните файл в UTF-8 и повторите загрузку."
    )


def load_dataset(source: Any = DATASET_URL) -> pd.DataFrame:
    """Загружает таблицу из URL, локального пути или загруженного файла."""
    if source is None:
        raise ValueError("Источник данных не задан.")
    if isinstance(source, (str, Path)):
        source_text = str(source)
        if source_text.startswith(("http://", "https://")):
            data = _read_csv_with_fallback(source_text)
        else:
            path = Path(source_text)
            if not path.exists():
                raise FileNotFoundError(f"Файл данных не найден: {path}")
            data = _read_csv_with_fallback(path)
    else:
        data = _read_csv_with_fallback(source)
    data.columns = [str(column).strip() for column in data.columns]
    validate_dataset(data)
    return data


def save_dataset_copy(
    data: pd.DataFrame,
    destination: str | Path = DATASET_PATH,
) -> Path:
    """Сохраняет проверенный набор данных в локальный CSV-файл."""
    validate_dataset(data)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def download_default_dataset(
    destination: str | Path = DATASET_PATH,
) -> Path:
    """Загружает открытый IBM HR Analytics по прямой ссылке и сохраняет файл."""
    data = load_dataset(DATASET_URL)
    return save_dataset_copy(data, destination)


def load_default_dataset(
    save_local_copy: bool = True,
    destination: str | Path = DATASET_PATH,
) -> pd.DataFrame:
    """Загружает локальную копию, а при её отсутствии обращается к источнику."""
    path = Path(destination)
    if path.exists():
        return load_dataset(path)
    data = load_dataset(DATASET_URL)
    if save_local_copy:
        save_dataset_copy(data, path)
    return data


def dataset_file_metadata(path: str | Path) -> dict[str, Any]:
    """Формирует технические сведения о сохранённом CSV без вывода строк."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Файл данных не найден: {file_path}")
    data = load_dataset(file_path)
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
    return {
        "file_name": file_path.name,
        "file_size_bytes": int(file_path.stat().st_size),
        "sha256": digest,
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1]),
        "column_names": data.columns.tolist(),
        "target_distribution": data[TARGET_COLUMN].value_counts().to_dict(),
    }


def default_dataset_status(
    path: str | Path = DATASET_PATH,
) -> dict[str, Any]:
    """Показывает, сохранён ли учебный набор данных в проекте."""
    file_path = Path(path)
    if not file_path.exists():
        return {
            "available": False,
            "path": str(file_path),
            "message": "Локальная копия датасета ещё не сохранена.",
        }
    try:
        metadata = dataset_file_metadata(file_path)
        return {
            "available": True,
            "path": str(file_path),
            "metadata": metadata,
        }
    except Exception as error:
        return {
            "available": False,
            "path": str(file_path),
            "message": f"Файл найден, но не прошёл проверку: {error}",
        }


def load_uploaded_dataset(uploaded_file) -> pd.DataFrame:
    """Проверяет загруженный через Streamlit CSV-файл."""
    if uploaded_file is None:
        raise ValueError("Файл для загрузки не выбран.")
    name = getattr(uploaded_file, "name", "uploaded.csv")
    if Path(name).suffix.lower() != ".csv":
        raise ValueError("Для обучения поддерживаются CSV-файлы.")
    return load_dataset(uploaded_file)


def download_dataset_to_project() -> dict[str, Any]:
    """Загружает стандартный датасет и возвращает краткий результат операции."""
    path = download_default_dataset()
    metadata = dataset_file_metadata(path)
    return {
        "path": str(path),
        "rows": metadata["rows"],
        "columns": metadata["columns"],
        "sha256": metadata["sha256"],
    }


if __name__ == "__main__":
    result = download_dataset_to_project()
    print(f"Датасет сохранён: {result['path']}")
    print(f"Размер таблицы: {result['rows']} строк, {result['columns']} столбцов.")
    print(f"SHA-256: {result['sha256']}")
