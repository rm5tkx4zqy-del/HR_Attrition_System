import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor
from src.tuning import (
    compare_resampling_strategies,
    resample_training_data,
    tune_single_estimator,
    parameter_search_spaces,
)


def test_resampling_changes_class_counts(sample_hr_data):
    X = sample_hr_data.drop(columns=["Attrition"])
    y = sample_hr_data["Attrition"].map({"No": 0, "Yes": 1})
    balanced_X, balanced_y = resample_training_data(
        X,
        y,
        strategy="random_oversampling",
    )
    assert len(balanced_X) >= len(X)
    assert balanced_y.value_counts().nunique() == 1


def test_resampling_comparison_has_three_strategies(sample_hr_data):
    X = sample_hr_data.drop(columns=["Attrition"])
    y = sample_hr_data["Attrition"].map({"No": 0, "Yes": 1})
    result = compare_resampling_strategies(X, y)
    assert len(result) == 3


def test_logistic_regression_tuning_returns_parameters(sample_hr_data):
    X = sample_hr_data.drop(columns=["Attrition"])
    y = sample_hr_data["Attrition"].map({"No": 0, "Yes": 1})
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(X)),
            (
                "classifier",
                LogisticRegression(
                    solver="lbfgs",
                    class_weight="balanced",
                    l1_ratio=0.0,
                    max_iter=1000,
                ),
            ),
        ]
    )
    result = tune_single_estimator(
        "Логистическая регрессия",
        pipeline,
        X,
        y,
        n_iter=2,
        folds=2,
        scoring="f1",
    )
    assert "classifier__C" in result.best_params
    assert result.best_score >= 0


def test_logistic_search_uses_current_regularization_parameter():
    search_space = parameter_search_spaces()["Логистическая регрессия"]
    assert "classifier__l1_ratio" in search_space
    assert "classifier__penalty" not in search_space


def test_logistic_search_uses_current_regularization_parameter():
    search_space = parameter_search_spaces()["Логистическая регрессия"]
    assert "classifier__l1_ratio" in search_space
    assert "classifier__penalty" not in search_space
