from io import BytesIO

import pandas as pd
from openpyxl import load_workbook

from src.reporting import (
    create_prediction_summary,
    export_experiment_excel,
    export_predictions_excel,
)


def test_experiment_report_is_valid_xlsx():
    results = {
        "results": pd.DataFrame({"Модель": ["A"], "F1": [0.5]}),
        "best_metrics": {"accuracy": 0.8, "f1": 0.5},
        "feature_importance": pd.DataFrame({"Признак": ["A"], "Важность": [0.2]}),
        "metadata": {"model_name": "A"},
    }
    content = export_experiment_excel(results)
    workbook = load_workbook(BytesIO(content), read_only=True)
    assert "Сравнение моделей" in workbook.sheetnames


def test_prediction_summary_uses_result_columns():
    predictions = pd.DataFrame(
        {
            "Вероятность Attrition=Yes, %": [10.0, 80.0],
            "Прогноз класса": ["Attrition=No", "Attrition=Yes"],
        }
    )
    summary = create_prediction_summary(predictions)
    assert summary["Количество обработанных записей"] == 2
    assert summary["Количество прогнозов класса «Да»"] == 1


def test_prediction_excel_is_valid():
    predictions = pd.DataFrame(
        {
            "Вероятность Attrition=Yes, %": [20.0],
            "Прогноз класса": ["Attrition=No"],
        }
    )
    content = export_predictions_excel(predictions)
    workbook = load_workbook(BytesIO(content), read_only=True)
    assert "Прогнозы" in workbook.sheetnames
