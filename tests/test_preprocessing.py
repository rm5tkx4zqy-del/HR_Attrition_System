import pandas as pd

from src.preprocessing import prepare_prediction_features, prepare_training_data


def sample_data():
    return pd.DataFrame(
        {
            "Attrition": ["Yes", "No", "No", "Yes", "No", "No"],
            "Age": [24, 31, 42, 29, 37, 45],
            "Gender": ["F", "M", "M", "F", "M", "F"],
            "MaritalStatus": ["S", "M", "S", "S", "M", "D"],
            "EmployeeNumber": [1, 2, 3, 4, 5, 6],
            "Department": ["Sales", "HR", "Sales", "HR", "Sales", "HR"],
            "MonthlyIncome": [2000, 3000, 4000, 2500, 3500, 4500],
            "ConstantField": [1, 1, 1, 1, 1, 1],
        }
    )


def test_sensitive_and_constant_columns_are_excluded():
    X, y, excluded = prepare_training_data(sample_data())
    assert "Age" not in X.columns
    assert "Gender" not in X.columns
    assert "MaritalStatus" not in X.columns
    assert "EmployeeNumber" not in X.columns
    assert "ConstantField" not in X.columns
    assert "Department" in X.columns
    assert "MonthlyIncome" in X.columns
    assert set(y.unique()) == {0, 1}
    assert "Age" in excluded


def test_prediction_schema_matches_training_schema():
    data = sample_data()
    X, _, _ = prepare_training_data(data)
    prediction = prepare_prediction_features(
        data.drop(columns=["Attrition"]),
        X.columns.tolist(),
    )
    assert prediction.columns.tolist() == X.columns.tolist()
