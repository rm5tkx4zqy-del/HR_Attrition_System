from src.metrics import calculate_metrics, select_threshold


def test_metric_values_are_bounded():
    actual = [0, 0, 1, 1, 1, 0]
    probabilities = [0.1, 0.2, 0.8, 0.7, 0.4, 0.3]
    metrics = calculate_metrics(actual, probabilities, 0.5)
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["f1"] <= 1
    assert 0 <= metrics["balanced_accuracy"] <= 1
    assert 0 <= select_threshold(actual, probabilities) <= 1
