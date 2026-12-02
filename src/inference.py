# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: применение сохранённой модели к новым записям.

"""Применение сохранённой модели к новым наборам HR-признаков."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMN
from src.preprocessing import prepare_prediction_features
from src.validation import validate_probability_vector


def probability_category(probability: float) -> str:
    """Относит вероятность к условной категории для визуального представления."""
    if not 0 <= probability <= 1:
        raise ValueError("Вероятность должна находиться в диапазоне от 0 до 1.")
    if probability < 0.30:
        return "Низкая"
    if probability < 0.60:
        return "Средняя"
    return "Повышенная"


def predict_dataframe(
    model,
    incoming: pd.DataFrame,
    feature_columns,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Формирует прогнозы по строкам входной таблицы."""
    if not isinstance(incoming, pd.DataFrame):
        raise TypeError("Для прогнозирования требуется таблица pandas.DataFrame.")
    if incoming.empty:
        raise ValueError("Файл для прогнозирования не содержит записей.")
    if not 0 <= threshold <= 1:
        raise ValueError("Порог классификации должен находиться между 0 и 1.")
    features = prepare_prediction_features(incoming, feature_columns)
    probabilities = np.asarray(model.predict_proba(features)[:, 1], dtype=float)
    issues = validate_probability_vector(probabilities)
    if issues:
        raise ValueError("Некорректный результат модели: " + "; ".join(issues))
    predictions = (probabilities >= threshold).astype(int)
    result = incoming.drop(columns=[TARGET_COLUMN], errors="ignore").copy()
    result["Вероятность Attrition=Yes, %"] = (probabilities * 100).round(2)
    result["Прогноз класса"] = np.where(
        predictions == 1,
        "Attrition=Yes",
        "Attrition=No",
    )
    result["Демонстрационная категория"] = [
        probability_category(float(value)) for value in probabilities
    ]
    result["Использованный порог, %"] = round(float(threshold) * 100, 2)
    return result


def prediction_summary(predictions: pd.DataFrame) -> dict[str, float | int]:
    """Рассчитывает общие показатели сформированного пакета прогнозов."""
    probability_column = "Вероятность Attrition=Yes, %"
    class_column = "Прогноз класса"
    if predictions.empty:
        raise ValueError("Таблица прогнозов пуста.")
    if probability_column not in predictions.columns or class_column not in predictions.columns:
        raise ValueError("В таблице отсутствуют необходимые поля прогнозирования.")
    probabilities = pd.to_numeric(
        predictions[probability_column],
        errors="coerce",
    ).dropna()
    if probabilities.empty:
        raise ValueError("Не удалось определить прогнозные вероятности.")
    positive = int(predictions[class_column].eq("Attrition=Yes").sum())
    return {
        "record_count": int(len(predictions)),
        "positive_predictions": positive,
        "negative_predictions": int(len(predictions) - positive),
        "positive_share_percent": float(positive / len(predictions) * 100),
        "mean_probability_percent": float(probabilities.mean()),
        "minimum_probability_percent": float(probabilities.min()),
        "maximum_probability_percent": float(probabilities.max()),
    }


def compare_predictions_with_actual(
    predictions: pd.DataFrame,
    actual: pd.Series,
) -> dict[str, float | int]:
    """Оценивает прогнозы, если в контрольном наборе известны фактические классы."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    if len(predictions) != len(actual):
        raise ValueError("Количество прогнозов и фактических значений не совпадает.")
    if "Прогноз класса" not in predictions.columns:
        raise ValueError("В таблице отсутствует столбец с прогнозируемым классом.")
    actual_values = actual.astype(str).str.strip().str.lower().map(
        {"no": 0, "yes": 1}
    )
    if actual_values.isna().any():
        raise ValueError("Фактическая целевая переменная содержит неизвестные значения.")
    predicted_values = predictions["Прогноз класса"].map(
        {"Attrition=No": 0, "Attrition=Yes": 1}
    )
    return {
        "accuracy": float(accuracy_score(actual_values, predicted_values)),
        "precision": float(
            precision_score(actual_values, predicted_values, zero_division=0)
        ),
        "recall": float(recall_score(actual_values, predicted_values, zero_division=0)),
        "f1": float(f1_score(actual_values, predicted_values, zero_division=0)),
        "records": int(len(actual_values)),
    }


def build_prediction_examples(
    predictions: pd.DataFrame,
    limit: int = 20,
    sort_descending: bool = True,
) -> pd.DataFrame:
    """Выделяет записи с наибольшими или наименьшими прогнозными вероятностями."""
    if "Вероятность Attrition=Yes, %" not in predictions.columns:
        raise ValueError("В таблице отсутствует столбец прогнозной вероятности.")
    return predictions.sort_values(
        "Вероятность Attrition=Yes, %",
        ascending=not sort_descending,
    ).head(limit).reset_index(drop=True)
