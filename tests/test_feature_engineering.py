import pandas as pd

from src.feature_engineering import (
    engineer_hr_features,
    feature_engineering_description,
    list_engineered_features,
)


def test_tenure_features_are_created():
    data = pd.DataFrame(
        {
            "YearsAtCompany": [5, 10],
            "TotalWorkingYears": [10, 20],
            "YearsInCurrentRole": [2, 5],
            "YearsWithCurrManager": [3, 6],
            "YearsSinceLastPromotion": [1, 2],
            "NumCompaniesWorked": [2, 4],
        }
    )
    result = engineer_hr_features(data)
    assert "Доля стажа в компании от общего стажа" in result
    assert result["Доля стажа в компании от общего стажа"].tolist() == [0.5, 0.5]


def test_zero_denominators_do_not_create_infinity():
    data = pd.DataFrame(
        {
            "YearsAtCompany": [0],
            "TotalWorkingYears": [0],
            "MonthlyIncome": [2500],
            "JobLevel": [0],
        }
    )
    result = engineer_hr_features(data)
    assert result.select_dtypes(include="number").replace(
        [float("inf"), float("-inf")], pd.NA
    ).notna().all().all()


def test_feature_description_contains_formulas():
    description = feature_engineering_description()
    assert not description.empty
    assert "Расчёт" in description.columns


def test_list_engineered_features_reports_existing_columns():
    result = engineer_hr_features(
        pd.DataFrame({"OverTime": ["Yes", "No"]})
    )
    assert "Индикатор сверхурочной работы" in list_engineered_features(result)


def test_all_twelve_engineered_features_are_documented(sample_hr_data):
    data = sample_hr_data.copy()
    data["MonthlyRate"] = 15000 + data["MonthlyIncome"]
    result = engineer_hr_features(data.drop(columns=["Attrition"]))
    features = list_engineered_features(result)
    description = feature_engineering_description()
    assert len(features) == 12
    assert len(description) == 12
    assert set(features) == set(description["Признак"])


def test_all_twelve_engineered_features_are_documented(sample_hr_data):
    data = sample_hr_data.copy()
    data["MonthlyRate"] = 15000 + data["MonthlyIncome"]
    result = engineer_hr_features(data.drop(columns=["Attrition"]))
    features = list_engineered_features(result)
    description = feature_engineering_description()
    assert len(features) == 12
    assert len(description) == 12
    assert set(features) == set(description["Признак"])
