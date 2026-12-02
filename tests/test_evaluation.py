import numpy as np

from src.evaluation import (
    bootstrap_metric_interval,
    calibration_curve_table,
    compare_thresholds,
    confusion_details,
    extended_classification_metrics,
    precision_recall_curve_table,
    roc_curve_table,
)


def test_extended_metrics_include_pr_auc():
    actual = [0, 0, 1, 1, 1, 0]
    probabilities = [0.1, 0.2, 0.8, 0.7, 0.4, 0.3]
    metrics = extended_classification_metrics(actual, probabilities, 0.5)
    assert 0 <= metrics["pr_auc"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1


def test_confusion_details_are_consistent():
    actual = [0, 0, 1, 1]
    probabilities = [0.1, 0.8, 0.7, 0.2]
    details = confusion_details(actual, probabilities, 0.5)
    assert details["true_negative"] == 1
    assert details["false_positive"] == 1
    assert details["false_negative"] == 1
    assert details["true_positive"] == 1


def test_curve_tables_have_rows():
    actual = [0, 0, 1, 1, 1, 0]
    probabilities = [0.1, 0.2, 0.8, 0.7, 0.4, 0.3]
    assert not roc_curve_table(actual, probabilities).empty
    assert not precision_recall_curve_table(actual, probabilities).empty
    assert not calibration_curve_table(actual, probabilities, bins=3).empty


def test_threshold_comparison_returns_f1():
    result = compare_thresholds(
        [0, 0, 1, 1],
        [0.1, 0.3, 0.7, 0.9],
        thresholds=[0.3, 0.5, 0.7],
    )
    assert "F1-score" in result.columns
    assert len(result) == 3


def test_bootstrap_interval_contains_estimate():
    result = bootstrap_metric_interval(
        [0, 0, 1, 1, 1, 0],
        [0.1, 0.2, 0.8, 0.7, 0.4, 0.3],
        metric_name="roc_auc",
        samples=100,
    )
    assert result["lower_bound"] <= result["estimate"] <= result["upper_bound"]
