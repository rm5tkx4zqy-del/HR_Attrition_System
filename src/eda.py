# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: разведочный анализ, описательная статистика и контроль данных.

"""Функции разведочного анализа и проверки качества HR-данных."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMN


@dataclass
class DatasetProfile:
    """Структурированное описание загруженного набора данных."""

    rows: int
    columns: int
    numeric_columns: list[str]
    categorical_columns: list[str]
    target_column: str | None
    missing_cells: int
    duplicate_rows: int
    memory_megabytes: float


def _safe_percentage(part: int | float, total: int | float) -> float:
    """Рассчитывает долю в процентах с защитой от нулевого знаменателя."""
    if not total:
        return 0.0
    return float(part / total * 100)


def create_dataset_profile(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> DatasetProfile:
    """Собирает основные характеристики таблицы без изменения исходных данных."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Ожидалась таблица pandas.DataFrame.")
    if data.empty:
        raise ValueError("Невозможно анализировать пустой набор данных.")
    numeric_columns = data.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [
        column for column in data.columns if column not in numeric_columns
    ]
    return DatasetProfile(
        rows=int(data.shape[0]),
        columns=int(data.shape[1]),
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        target_column=target_column if target_column in data.columns else None,
        missing_cells=int(data.isna().sum().sum()),
        duplicate_rows=int(data.duplicated().sum()),
        memory_megabytes=float(
            data.memory_usage(index=True, deep=True).sum() / (1024 ** 2)
        ),
    )


def missing_values_report(data: pd.DataFrame) -> pd.DataFrame:
    """Возвращает число и долю пропусков в каждом столбце."""
    counts = data.isna().sum()
    report = pd.DataFrame(
        {
            "Столбец": counts.index,
            "Количество пропусков": counts.values,
            "Доля пропусков, %": [
                round(_safe_percentage(value, len(data)), 2) for value in counts.values
            ],
        }
    )
    return report.sort_values(
        ["Количество пропусков", "Столбец"],
        ascending=[False, True],
        ignore_index=True,
    )


def duplicate_rows_report(data: pd.DataFrame) -> dict[str, Any]:
    """Описывает полные дубликаты строк в наборе."""
    duplicate_mask = data.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())
    return {
        "total_rows": int(len(data)),
        "duplicate_rows": duplicate_count,
        "unique_rows": int(len(data) - duplicate_count),
        "duplicate_share_percent": round(
            _safe_percentage(duplicate_count, len(data)),
            3,
        ),
    }


def target_distribution(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Формирует частотное распределение целевого класса."""
    if target_column not in data.columns:
        raise ValueError(f"В таблице отсутствует столбец {target_column}.")
    labels = data[target_column].astype(str).str.strip()
    counts = labels.value_counts(dropna=False)
    result = counts.rename_axis("Класс").reset_index(name="Количество")
    result["Доля, %"] = (
        result["Количество"] / max(int(result["Количество"].sum()), 1) * 100
    ).round(2)
    return result


def numeric_descriptive_statistics(data: pd.DataFrame) -> pd.DataFrame:
    """Рассчитывает описательные статистики числовых признаков."""
    numeric = data.select_dtypes(include=["number", "bool"])
    if numeric.empty:
        return pd.DataFrame(
            columns=[
                "Признак",
                "Количество",
                "Среднее",
                "Стандартное отклонение",
                "Минимум",
                "Медиана",
                "Максимум",
                "Асимметрия",
            ]
        )
    description = numeric.describe().T
    result = pd.DataFrame(
        {
            "Признак": description.index,
            "Количество": description["count"].values,
            "Среднее": description["mean"].values,
            "Стандартное отклонение": description["std"].values,
            "Минимум": description["min"].values,
            "Медиана": description["50%"].values,
            "Максимум": description["max"].values,
            "Асимметрия": numeric.skew(numeric_only=True).reindex(description.index).values,
        }
    )
    return result.reset_index(drop=True)


def categorical_descriptive_statistics(
    data: pd.DataFrame,
    max_categories: int = 20,
) -> pd.DataFrame:
    """Показывает количество уникальных значений и наиболее частую категорию."""
    categorical = data.select_dtypes(exclude=["number", "bool"])
    rows = []
    for column in categorical.columns:
        series = categorical[column].astype("string")
        frequencies = series.value_counts(dropna=False)
        if frequencies.empty:
            most_common = None
            common_count = 0
        else:
            most_common = str(frequencies.index[0])
            common_count = int(frequencies.iloc[0])
        rows.append(
            {
                "Признак": column,
                "Количество категорий": int(series.nunique(dropna=True)),
                "Наиболее частое значение": most_common,
                "Частота": common_count,
                "Доля наиболее частого значения, %": round(
                    _safe_percentage(common_count, len(series)),
                    2,
                ),
                "Первые категории": ", ".join(
                    str(value) for value in frequencies.index[:max_categories]
                ),
            }
        )
    return pd.DataFrame(rows)


def outlier_report_iqr(
    data: pd.DataFrame,
    multiplier: float = 1.5,
) -> pd.DataFrame:
    """Находит потенциальные выбросы числовых признаков методом IQR."""
    if multiplier <= 0:
        raise ValueError("Множитель IQR должен быть положительным.")
    numeric = data.select_dtypes(include=["number"])
    rows = []
    for column in numeric.columns:
        values = numeric[column].dropna()
        if values.empty:
            continue
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        count = int(((values < lower) | (values > upper)).sum())
        rows.append(
            {
                "Признак": column,
                "Нижняя граница": lower,
                "Верхняя граница": upper,
                "Потенциальные выбросы": count,
                "Доля выбросов, %": round(_safe_percentage(count, len(values)), 2),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "Потенциальные выбросы",
        ascending=False,
        ignore_index=True,
    )


def correlation_matrix(
    data: pd.DataFrame,
    method: str = "spearman",
    minimum_columns: int = 2,
) -> pd.DataFrame:
    """Строит корреляционную матрицу для числовых столбцов."""
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("Неизвестный метод расчёта корреляции.")
    numeric = data.select_dtypes(include=["number", "bool"])
    if numeric.shape[1] < minimum_columns:
        return pd.DataFrame()
    return numeric.corr(method=method, min_periods=2)


def strongest_correlations(
    data: pd.DataFrame,
    method: str = "spearman",
    limit: int = 20,
) -> pd.DataFrame:
    """Возвращает пары признаков с наибольшей абсолютной корреляцией."""
    matrix = correlation_matrix(data, method=method)
    if matrix.empty:
        return pd.DataFrame(columns=["Признак 1", "Признак 2", "Корреляция"])
    rows = []
    columns = matrix.columns.tolist()
    for index, first in enumerate(columns):
        for second in columns[index + 1:]:
            value = matrix.loc[first, second]
            if pd.notna(value):
                rows.append(
                    {
                        "Признак 1": first,
                        "Признак 2": second,
                        "Корреляция": float(value),
                        "Абсолютная корреляция": abs(float(value)),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["Признак 1", "Признак 2", "Корреляция"])
    return (
        pd.DataFrame(rows)
        .sort_values("Абсолютная корреляция", ascending=False)
        .head(limit)
        .drop(columns=["Абсолютная корреляция"])
        .reset_index(drop=True)
    )


def numeric_group_comparison(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    positive_label: str = "Yes",
) -> pd.DataFrame:
    """Сравнивает числовые характеристики по классам целевой переменной."""
    if target_column not in data.columns:
        raise ValueError(f"В таблице отсутствует столбец {target_column}.")
    numeric_columns = data.select_dtypes(include=["number"]).columns.tolist()
    rows = []
    labels = data[target_column].astype(str).str.strip().str.lower()
    positive = labels.eq(positive_label.lower())
    negative = labels.ne(positive_label.lower())
    for column in numeric_columns:
        values = pd.to_numeric(data[column], errors="coerce")
        positive_values = values[positive].dropna()
        negative_values = values[negative].dropna()
        rows.append(
            {
                "Признак": column,
                "Среднее для Attrition=Yes": (
                    float(positive_values.mean()) if len(positive_values) else np.nan
                ),
                "Среднее для Attrition=No": (
                    float(negative_values.mean()) if len(negative_values) else np.nan
                ),
                "Медиана для Attrition=Yes": (
                    float(positive_values.median()) if len(positive_values) else np.nan
                ),
                "Медиана для Attrition=No": (
                    float(negative_values.median()) if len(negative_values) else np.nan
                ),
                "Разница средних": (
                    float(positive_values.mean() - negative_values.mean())
                    if len(positive_values) and len(negative_values)
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def categorical_target_rates(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    maximum_categories: int = 30,
) -> dict[str, pd.DataFrame]:
    """Рассчитывает долю положительного класса по категориям каждого признака."""
    if target_column not in data.columns:
        raise ValueError(f"В таблице отсутствует столбец {target_column}.")
    result = {}
    labels = data[target_column].astype(str).str.strip().str.lower()
    working = data.drop(columns=[target_column])
    categorical = working.select_dtypes(exclude=["number", "bool"])
    for column in categorical.columns:
        grouped = pd.DataFrame(
            {
                "Категория": working[column].astype("string").fillna("Не указано"),
                "Положительный класс": labels.eq("yes").astype(int),
            }
        )
        summary = (
            grouped.groupby("Категория", dropna=False)["Положительный класс"]
            .agg(["count", "sum", "mean"])
            .rename(
                columns={
                    "count": "Количество записей",
                    "sum": "Attrition = Yes",
                    "mean": "Доля Attrition = Yes",
                }
            )
            .reset_index()
        )
        summary["Доля Attrition = Yes, %"] = (
            summary["Доля Attrition = Yes"] * 100
        ).round(2)
        result[column] = summary.sort_values(
            "Доля Attrition = Yes",
            ascending=False,
        ).head(maximum_categories)
    return result


def build_eda_package(data: pd.DataFrame) -> dict[str, Any]:
    """Формирует комплект таблиц, который можно использовать в приложении."""
    profile = create_dataset_profile(data)
    return {
        "profile": profile,
        "missing_values": missing_values_report(data),
        "duplicates": duplicate_rows_report(data),
        "target_distribution": (
            target_distribution(data) if TARGET_COLUMN in data.columns else pd.DataFrame()
        ),
        "numeric_statistics": numeric_descriptive_statistics(data),
        "categorical_statistics": categorical_descriptive_statistics(data),
        "outliers": outlier_report_iqr(data),
        "correlations": strongest_correlations(data),
        "numeric_target_comparison": (
            numeric_group_comparison(data)
            if TARGET_COLUMN in data.columns
            else pd.DataFrame()
        ),
        "categorical_target_rates": (
            categorical_target_rates(data)
            if TARGET_COLUMN in data.columns
            else {}
        ),
    }
