import numpy as np
import pandas as pd

from src.inference import predict_dataframe, probability_category
from src.preprocessing import prepare_training_data


class FixedProbabilityModel:
    def predict_proba(self, features):
        probabilities = np.full(len(features), 0.4)
        return np.column_stack([1 - probabilities, probabilities])


def test_probability_categories():
    assert probability_category(0.10) == "Низкая"
    assert probability_category(0.45) == "Средняя"
    assert probability_category(0.75) == "Повышенная"


def test_prediction_adds_result_columns():
    incoming = pd.DataFrame(
        {
            "Department": ["Sales", "Research"],
            "MonthlyIncome": [2500, 4200],
            "EmployeeNumber": [10, 11],
        }
    )
    result = predict_dataframe(
        FixedProbabilityModel(),
        incoming,
        ["Department", "MonthlyIncome"],
        threshold=0.3,
    )
    assert len(result) == 2
    assert "Вероятность Attrition=Yes, %" in result.columns
    assert "Прогноз класса" in result.columns
    assert "Демонстрационная категория" in result.columns
    assert result["Прогноз класса"].tolist() == ["Attrition=Yes", "Attrition=Yes"]


def test_prediction_accepts_original_hr_dataset_and_builds_engineered_features(
    sample_hr_data,
):
    feature_frame, _, _ = prepare_training_data(sample_hr_data)
    incoming = sample_hr_data.drop(columns=["Attrition"])
    result = predict_dataframe(
        FixedProbabilityModel(),
        incoming,
        feature_frame.columns,
        threshold=0.5,
    )
    assert len(result) == len(incoming)
    assert "Прогноз класса" in result.columns
