# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: проверка входных файлов, структуры признаков и артефактов моделей.

"""Проверка входных данных, структуры признаков и сохранённых артефактов."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.config import EXCLUDED_COLUMNS, TARGET_COLUMN
from src.feature_engineering import DERIVED_FEATURES
from src.preprocessing import prepare_prediction_features


ALLOWED_TARGET_VALUES = {"yes", "no"}


def validate_dataframe_structure(data: pd.DataFrame) -> list[str]:
    """Возвращает ошибки структуры таблицы в удобном для интерфейса виде."""
    issues = []
    if not isinstance(data, pd.DataFrame):
        return ["Вместо таблицы получен объект другого типа."]
    if data.empty:
        issues.append("Таблица не содержит записей.")
    if data.columns.duplicated().any():
        repeated = data.columns[data.columns.duplicated()].tolist()
        issues.append("Повторяются названия столбцов: " + ", ".join(map(str, repeated)))
    blank_columns = [str(column) for column in data.columns if not str(column).strip()]
    if blank_columns:
        issues.append("В таблице есть столбцы без названий.")
    if len(data.columns) == 0:
        issues.append("В таблице отсутствуют столбцы.")
    return issues


def validate_target_column(
    data: pd.DataFrame,
    target_column: str = "Attrition",
) -> list[str]:
    """Проверяет наличие и допустимые значения целевой переменной."""
    if target_column not in data.columns:
        return [f"Не найден целевой столбец {target_column}."]
    target = data[target_column]
    issues = []
    if target.isna().any():
        issues.append("В целевом столбце есть пропущенные значения.")
    values = set(target.dropna().astype(str).str.strip().str.lower())
    invalid = sorted(values - ALLOWED_TARGET_VALUES)
    if invalid:
        issues.append("Недопустимые значения целевого класса: " + ", ".join(invalid))
    if len(values) < 2:
        issues.append("В целевом столбце должны присутствовать оба класса Yes и No.")
    return issues


def validate_training_input(
    data: pd.DataFrame,
    target_column: str = "Attrition",
    minimum_records: int = 30,
    minimum_per_class: int = 10,
) -> dict[str, Any]:
    """Проверяет таблицу перед запуском обучения моделей."""
    issues = validate_dataframe_structure(data)
    if not issues:
        issues.extend(validate_target_column(data, target_column))
    if len(data) < minimum_records:
        issues.append(
            f"Для обучения рекомендуется не менее {minimum_records} записей."
        )
    if target_column in data.columns:
        target = data[target_column].astype(str).str.strip().str.lower()
        counts = target.value_counts()
        for label in ALLOWED_TARGET_VALUES:
            count = int(counts.get(label, 0))
            if count < minimum_per_class:
                issues.append(
                    f"Для класса {label} найдено {count} записей; "
                    f"минимум — {minimum_per_class}."
                )
    all_empty = [column for column in data.columns if data[column].isna().all()]
    if all_empty:
        issues.append(
            "Полностью пустые столбцы: " + ", ".join(map(str, all_empty))
        )
    return {
        "valid": not issues,
        "issues": issues,
        "row_count": int(len(data)),
        "column_count": int(len(data.columns)),
        "duplicate_rows": int(data.duplicated().sum()),
        "missing_cells": int(data.isna().sum().sum()),
    }


def validate_prediction_input(
    data: pd.DataFrame,
    required_features: Iterable[str],
    required_input_columns: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Проверяет исходный CSV и возможность сформировать признаки модели.

    ``required_features`` содержит признаки после Feature Engineering. Для
    пользовательского CSV требуются исходные поля, из которых эти признаки
    рассчитываются, а не сами производные столбцы.
    """
    issues = validate_dataframe_structure(data)
    if not isinstance(data, pd.DataFrame):
        return {
            "valid": False,
            "issues": issues,
            "required_count": len(list(required_features)),
            "present_count": 0,
            "extra_columns": [],
        }
    required = list(required_features)
    raw_required = (
        list(required_input_columns)
        if required_input_columns is not None
        else [column for column in required if column not in DERIVED_FEATURES]
    )

    missing = [column for column in raw_required if column not in data.columns]
    if missing:
        issues.append("Отсутствуют обязательные исходные поля: " + ", ".join(missing))

    empty_required = [
        column
        for column in raw_required
        if column in data.columns and data[column].isna().all()
    ]
    if empty_required:
        issues.append(
            "Полностью пустые обязательные поля: " + ", ".join(empty_required)
        )

    # Проверяем, что из исходных полей действительно формируется полный
    # набор признаков, ожидаемый сохранённой моделью.
    if not issues and not data.empty:
        try:
            prepare_prediction_features(data, required)
        except (TypeError, ValueError) as error:
            issues.append(f"Не удалось подготовить признаки для модели: {error}")

    allowed_columns = set(raw_required) | set(EXCLUDED_COLUMNS) | {TARGET_COLUMN}
    allowed_columns.update(DERIVED_FEATURES)
    extra = [column for column in data.columns if column not in allowed_columns]
    if extra:
        issues.append(
            "Дополнительные столбцы не будут использоваться: " + ", ".join(extra)
        )

    fatal_prefixes = (
        "Таблица не содержит",
        "Вместо таблицы",
        "Повторяются названия",
        "Столбцы без названий",
        "В таблице отсутствуют столбцы",
        "В таблице есть столбцы без названий",
        "Отсутствуют обязательные исходные поля",
        "Полностью пустые обязательные поля",
        "Не удалось подготовить признаки для модели",
    )
    return {
        "valid": not any(item.startswith(fatal_prefixes) for item in issues),
        "issues": issues,
        "required_count": len(raw_required),
        "present_count": len([column for column in raw_required if column in data.columns]),
        "extra_columns": extra,
    }


def validate_numeric_ranges(
    data: pd.DataFrame,
    expected_ranges: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """Ищет значения за пределами заданных предметных диапазонов."""
    rows = []
    for column, bounds in expected_ranges.items():
        if column not in data.columns:
            continue
        lower, upper = bounds
        values = pd.to_numeric(data[column], errors="coerce")
        invalid = values.notna() & ((values < lower) | (values > upper))
        rows.append(
            {
                "Признак": column,
                "Минимум": lower,
                "Максимум": upper,
                "Количество вне диапазона": int(invalid.sum()),
                "Найденные значения": ", ".join(
                    str(value) for value in values[invalid].head(10).tolist()
                ),
            }
        )
    return pd.DataFrame(rows)


def validate_model_metadata(metadata: dict[str, Any]) -> list[str]:
    """Проверяет обязательные поля метаданных сохранённой модели."""
    required = [
        "model_name",
        "target_column",
        "threshold",
        "feature_columns",
        "test_metrics",
    ]
    missing = [field for field in required if field not in metadata]
    issues = []
    if missing:
        issues.append("В метаданных отсутствуют поля: " + ", ".join(missing))
    if "threshold" in metadata:
        threshold = metadata["threshold"]
        if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            issues.append("Порог модели должен быть числом от 0 до 1.")
    if "feature_columns" in metadata:
        features = metadata["feature_columns"]
        if not isinstance(features, list) or not features:
            issues.append("Список признаков модели пуст или имеет неверный формат.")
    return issues


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Рассчитывает SHA-256 файла потоковым чтением."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Файл не найден: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_file_upload(
    file_name: str,
    file_size: int,
    allowed_extensions: set[str] | None = None,
    maximum_size_mb: int = 50,
) -> list[str]:
    """Проверяет расширение и размер файла, поступившего через интерфейс."""
    allowed = allowed_extensions or {".csv"}
    issues = []
    extension = Path(file_name).suffix.lower()
    if extension not in allowed:
        issues.append(
            "Недопустимое расширение файла. Разрешены: "
            + ", ".join(sorted(allowed))
        )
    maximum_bytes = maximum_size_mb * 1024 * 1024
    if file_size > maximum_bytes:
        issues.append(
            f"Размер файла превышает ограничение {maximum_size_mb} МБ."
        )
    if file_size <= 0:
        issues.append("Загруженный файл пуст.")
    return issues


def compare_feature_schema(
    expected_features: Iterable[str],
    received_features: Iterable[str],
) -> dict[str, list[str] | bool]:
    """Сопоставляет состав признаков при повторном использовании модели."""
    expected = list(expected_features)
    received = list(received_features)
    missing = [column for column in expected if column not in received]
    additional = [column for column in received if column not in expected]
    return {
        "compatible": len(missing) == 0,
        "missing": missing,
        "additional": additional,
        "expected_count": len(expected),
        "received_count": len(received),
    }


def validate_probability_vector(probabilities: Any) -> list[str]:
    """Проверяет корректность массива вероятностей перед экспортом."""
    values = np.asarray(probabilities, dtype=float)
    issues = []
    if values.ndim != 1:
        issues.append("Вектор вероятностей должен быть одномерным.")
    elif not np.isfinite(values).all():
        issues.append("Вектор вероятностей содержит неопределённые значения.")
    elif ((values < 0) | (values > 1)).any():
        issues.append("Вероятности должны находиться в диапазоне от 0 до 1.")
    return issues


def summarize_validation_issues(issues: list[str]) -> str:
    """Формирует понятное сообщение для пользователя приложения."""
    if not issues:
        return "Проверка пройдена. Структура данных соответствует требованиям."
    return "Обнаружены замечания:\n" + "\n".join(
        f"— {issue}" for issue in issues
    )


def expected_ibm_ranges() -> dict[str, tuple[float, float]]:
    """Возвращает ориентировочные диапазоны числовых полей IBM HR Analytics."""
    return {
        "Age": (18, 65),
        "DailyRate": (0, 1500),
        "DistanceFromHome": (1, 30),
        "Education": (1, 5),
        "EnvironmentSatisfaction": (1, 4),
        "HourlyRate": (0, 100),
        "JobInvolvement": (1, 4),
        "JobLevel": (1, 5),
        "JobSatisfaction": (1, 4),
        "MonthlyIncome": (0, 20000),
        "MonthlyRate": (0, 27000),
        "NumCompaniesWorked": (0, 10),
        "PercentSalaryHike": (0, 30),
        "PerformanceRating": (1, 4),
        "RelationshipSatisfaction": (1, 4),
        "StockOptionLevel": (0, 3),
        "TotalWorkingYears": (0, 50),
        "TrainingTimesLastYear": (0, 10),
        "WorkLifeBalance": (1, 4),
        "YearsAtCompany": (0, 45),
        "YearsInCurrentRole": (0, 20),
        "YearsSinceLastPromotion": (0, 20),
        "YearsWithCurrManager": (0, 20),
    }
