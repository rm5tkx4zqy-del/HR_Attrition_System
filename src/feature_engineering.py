# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: расчёт производных признаков на основе характеристик занятости.

"""Формирование дополнительных признаков для анализа HR-оттока."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Параметры построения производных HR-признаков."""

    add_tenure_ratios: bool = True
    add_income_indicators: bool = True
    add_workload_indicators: bool = True
    add_career_indicators: bool = True
    minimum_denominator: float = 1.0


DERIVED_FEATURES = (
    "Доля стажа в компании от общего стажа",
    "Доля стажа в текущей должности",
    "Доля работы с текущим руководителем",
    "Отношение периода после повышения к стажу",
    "Компаний на год общего стажа",
    "Доход на уровень должности",
    "Отношение месячного дохода к месячной ставке",
    "Стаж вне текущей компании",
    "Индикатор частой смены работы",
    "Индикатор сверхурочной работы",
    "Сочетание командировок и сверхурочной работы",
    "Баланс стажа и карьерного роста",
)


def _numeric_series(data: pd.DataFrame, column: str) -> pd.Series | None:
    """Возвращает числовой столбец или None, если поле отсутствует."""
    if column not in data.columns:
        return None
    return pd.to_numeric(data[column], errors="coerce")


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    minimum_denominator: float = 1.0,
) -> pd.Series:
    """Делит ряды без деления на ноль и без бесконечных значений."""
    # Нижняя граница знаменателя исключает деление на ноль.
    denominator = denominator.astype(float).clip(lower=minimum_denominator)
    result = numerator.astype(float) / denominator
    return result.replace([np.inf, -np.inf], np.nan)


def _add_if_available(
    result: pd.DataFrame,
    name: str,
    numerator_name: str,
    denominator_name: str,
    minimum_denominator: float,
) -> bool:
    """Добавляет отношение, только если оба исходных поля доступны."""
    numerator = _numeric_series(result, numerator_name)
    denominator = _numeric_series(result, denominator_name)
    if numerator is None or denominator is None:
        return False
    result[name] = _safe_ratio(numerator, denominator, minimum_denominator)
    return True


def engineer_tenure_features(
    data: pd.DataFrame,
    minimum_denominator: float = 1.0,
) -> pd.DataFrame:
    """Создаёт показатели, описывающие стаж и стабильность карьеры."""
    result = data.copy()
    _add_if_available(
        result,
        "Доля стажа в компании от общего стажа",
        "YearsAtCompany",
        "TotalWorkingYears",
        minimum_denominator,
    )
    _add_if_available(
        result,
        "Доля стажа в текущей должности",
        "YearsInCurrentRole",
        "YearsAtCompany",
        minimum_denominator,
    )
    _add_if_available(
        result,
        "Доля работы с текущим руководителем",
        "YearsWithCurrManager",
        "YearsAtCompany",
        minimum_denominator,
    )
    _add_if_available(
        result,
        "Отношение периода после повышения к стажу",
        "YearsSinceLastPromotion",
        "YearsAtCompany",
        minimum_denominator,
    )
    _add_if_available(
        result,
        "Компаний на год общего стажа",
        "NumCompaniesWorked",
        "TotalWorkingYears",
        minimum_denominator,
    )
    if {"TotalWorkingYears", "YearsAtCompany"}.issubset(result.columns):
        total = _numeric_series(result, "TotalWorkingYears")
        current = _numeric_series(result, "YearsAtCompany")
        result["Стаж вне текущей компании"] = (total - current).clip(lower=0)
    return result


def engineer_income_features(
    data: pd.DataFrame,
    minimum_denominator: float = 1.0,
) -> pd.DataFrame:
    """Формирует относительный показатель дохода с учётом уровня должности."""
    result = data.copy()
    _add_if_available(
        result,
        "Доход на уровень должности",
        "MonthlyIncome",
        "JobLevel",
        minimum_denominator,
    )
    if {"MonthlyIncome", "MonthlyRate"}.issubset(result.columns):
        income = _numeric_series(result, "MonthlyIncome")
        rate = _numeric_series(result, "MonthlyRate")
        result["Отношение месячного дохода к месячной ставке"] = _safe_ratio(
            income,
            rate,
            minimum_denominator,
        )
    return result


def engineer_workload_features(data: pd.DataFrame) -> pd.DataFrame:
    """Добавляет бинарные индикаторы по режиму работы."""
    result = data.copy()
    if "OverTime" in result.columns:
        overtime = result["OverTime"].astype(str).str.strip().str.lower()
        result["Индикатор сверхурочной работы"] = overtime.isin(
            {"yes", "true", "1", "да"}
        ).astype(int)
    if "BusinessTravel" in result.columns and "OverTime" in result.columns:
        travel = result["BusinessTravel"].astype(str).str.strip().str.lower()
        overtime = result["OverTime"].astype(str).str.strip().str.lower()
        frequent_travel = travel.eq("travel_frequently")
        overtime_flag = overtime.isin({"yes", "true", "1", "да"})
        result["Сочетание командировок и сверхурочной работы"] = (
            frequent_travel & overtime_flag
        ).astype(int)
    return result


def engineer_career_features(data: pd.DataFrame) -> pd.DataFrame:
    """Описывает частоту смены работодателей и карьерный рост."""
    result = data.copy()
    if {"NumCompaniesWorked", "TotalWorkingYears"}.issubset(result.columns):
        companies = _numeric_series(result, "NumCompaniesWorked")
        years = _numeric_series(result, "TotalWorkingYears")
        result["Индикатор частой смены работы"] = (
            (companies >= 4) & (years > 0)
        ).astype(int)
    if {"YearsAtCompany", "YearsSinceLastPromotion"}.issubset(result.columns):
        tenure = _numeric_series(result, "YearsAtCompany")
        promotion = _numeric_series(result, "YearsSinceLastPromotion")
        result["Баланс стажа и карьерного роста"] = (
            tenure.fillna(0) - promotion.fillna(0)
        ).clip(lower=0)
    return result


def engineer_hr_features(
    data: pd.DataFrame,
    config: FeatureEngineeringConfig | None = None,
) -> pd.DataFrame:
    """Применяет согласованный набор преобразований к обучающим и новым данным."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Для формирования признаков требуется pandas.DataFrame.")
    if data.empty:
        raise ValueError("Нельзя формировать признаки для пустой таблицы.")
    settings = config or FeatureEngineeringConfig()
    result = data.copy()
    if settings.add_tenure_ratios:
        result = engineer_tenure_features(
            result,
            minimum_denominator=settings.minimum_denominator,
        )
    if settings.add_income_indicators:
        result = engineer_income_features(
            result,
            minimum_denominator=settings.minimum_denominator,
        )
    if settings.add_workload_indicators:
        result = engineer_workload_features(result)
    if settings.add_career_indicators:
        result = engineer_career_features(result)
    result = result.replace([np.inf, -np.inf], np.nan)
    return result


def list_engineered_features(data: pd.DataFrame) -> list[str]:
    """Возвращает только те производные признаки, которые реально созданы."""
    return [column for column in DERIVED_FEATURES if column in data.columns]


def summarize_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """Готовит сводку по добавленным признакам для интерфейса и отчёта."""
    features = list_engineered_features(data)
    if not features:
        return pd.DataFrame(
            columns=["Признак", "Количество значений", "Среднее", "Минимум", "Максимум"]
        )
    rows = []
    for feature in features:
        values = pd.to_numeric(data[feature], errors="coerce")
        rows.append(
            {
                "Признак": feature,
                "Количество значений": int(values.notna().sum()),
                "Среднее": float(values.mean()) if values.notna().any() else np.nan,
                "Минимум": float(values.min()) if values.notna().any() else np.nan,
                "Максимум": float(values.max()) if values.notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def validate_feature_columns(
    data: pd.DataFrame,
    required_columns: Iterable[str],
) -> list[str]:
    """Проверяет наличие исходных полей, нужных сохранённой модели."""
    missing = [column for column in required_columns if column not in data.columns]
    return missing


def feature_engineering_description() -> pd.DataFrame:
    """Возвращает пояснения к производным признакам для отчётной документации."""
    rows = [
        {
            "Признак": "Доля стажа в компании от общего стажа",
            "Расчёт": "YearsAtCompany / max(TotalWorkingYears, 1)",
            "Назначение": "Оценка доли профессионального стажа, приходящейся на текущую организацию.",
        },
        {
            "Признак": "Доля стажа в текущей должности",
            "Расчёт": "YearsInCurrentRole / max(YearsAtCompany, 1)",
            "Назначение": "Описание продолжительности работы в текущей роли относительно стажа в компании.",
        },
        {
            "Признак": "Доля работы с текущим руководителем",
            "Расчёт": "YearsWithCurrManager / max(YearsAtCompany, 1)",
            "Назначение": "Относительный показатель продолжительности взаимодействия с руководителем.",
        },
        {
            "Признак": "Отношение периода после повышения к стажу",
            "Расчёт": "YearsSinceLastPromotion / max(YearsAtCompany, 1)",
            "Назначение": "Описание периода после последнего повышения относительно стажа.",
        },
        {
            "Признак": "Компаний на год общего стажа",
            "Расчёт": "NumCompaniesWorked / max(TotalWorkingYears, 1)",
            "Назначение": "Приближённая характеристика частоты смены работодателей.",
        },
        {
            "Признак": "Доход на уровень должности",
            "Расчёт": "MonthlyIncome / max(JobLevel, 1)",
            "Назначение": "Относительный показатель месячного дохода с учётом уровня должности.",
        },
        {
            "Признак": "Отношение месячного дохода к месячной ставке",
            "Расчёт": "MonthlyIncome / max(MonthlyRate, 1)",
            "Назначение": "Сопоставление месячного дохода с месячной ставкой, указанной в исходном наборе.",
        },
        {
            "Признак": "Стаж вне текущей компании",
            "Расчёт": "max(TotalWorkingYears - YearsAtCompany, 0)",
            "Назначение": "Оценка продолжительности работы до перехода в текущую организацию.",
        },
        {
            "Признак": "Индикатор частой смены работы",
            "Расчёт": "1, если NumCompaniesWorked >= 4 и TotalWorkingYears > 0",
            "Назначение": "Выделение записей с относительно большим количеством предыдущих работодателей.",
        },
        {
            "Признак": "Индикатор сверхурочной работы",
            "Расчёт": "1, если OverTime = Yes",
            "Назначение": "Преобразование категориального признака в числовой индикатор.",
        },
        {
            "Признак": "Сочетание командировок и сверхурочной работы",
            "Расчёт": "1, если частые командировки сочетаются со сверхурочной работой",
            "Назначение": "Проверка совместного проявления двух характеристик режима работы.",
        },
        {
            "Признак": "Баланс стажа и карьерного роста",
            "Расчёт": "max(YearsAtCompany - YearsSinceLastPromotion, 0)",
            "Назначение": "Относительная характеристика периода работы в компании до последнего повышения.",
        },
    ]
    return pd.DataFrame(rows)
