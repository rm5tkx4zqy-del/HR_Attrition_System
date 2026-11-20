import numpy as np
import pandas as pd

from src.config import TARGET_COLUMN
from src.preprocessing import prepare_prediction_features


def probability_category(probability: float) -> str:
    if probability < 0.30:
        return "Низкая"
    if probability < 0.60:
        return "Средняя"
    return "Повышенная"


def predict_dataframe(model, incoming: pd.DataFrame, feature_columns, threshold=0.5):
    features = prepare_prediction_features(incoming, feature_columns)
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    result = incoming.drop(columns=[TARGET_COLUMN], errors="ignore").copy()
    result["Вероятность Attrition=Yes, %"] = (probabilities * 100).round(2)
    result["Прогноз класса"] = np.where(predictions == 1, "Attrition=Yes", "Attrition=No")
    result["Демонстрационная категория"] = [
        probability_category(float(value)) for value in probabilities
    ]
    return result
