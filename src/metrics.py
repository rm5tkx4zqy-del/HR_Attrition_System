# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: расчёт метрик бинарной классификации и выбор порога.

"""Расчёт метрик и выбор порога бинарной классификации."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics import precision_recall_curve


def _validate_inputs(y_true, probabilities):
    """Проверяет согласованность целевых значений и вероятностей."""
    actual = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if actual.ndim != 1 or scores.ndim != 1:
        raise ValueError("Целевые значения и вероятности должны быть одномерными.")
    if len(actual) != len(scores):
        raise ValueError("Количество целевых значений и вероятностей не совпадает.")
    if len(actual) == 0:
        raise ValueError("Нельзя рассчитывать метрики по пустой выборке.")
    if not np.isin(actual, [0, 1]).all():
        raise ValueError("Целевые значения должны быть закодированы 0 и 1.")
    if not np.isfinite(scores).all():
        raise ValueError("Вероятности содержат неопределённые значения.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Вероятности должны находиться между 0 и 1.")
    return actual, scores


def calculate_metrics(y_true, probabilities, threshold=0.5):
    """Рассчитывает набор метрик, включая показатели для несбалансированных классов."""
    actual, scores = _validate_inputs(y_true, probabilities)
    if not 0 <= threshold <= 1:
        raise ValueError("Порог классификации должен находиться между 0 и 1.")
    predicted = (scores >= threshold).astype(int)
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    specificity = tn / (tn + fp) if tn + fp else 0.0
    if len(np.unique(actual)) == 2:
        roc_auc = float(roc_auc_score(actual, scores))
        pr_auc = float(average_precision_score(actual, scores))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": roc_auc,
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "specificity": float(specificity),
        "pr_auc": pr_auc,
        "matthews_corrcoef": float(matthews_corrcoef(actual, predicted)),
        "brier_score": float(brier_score_loss(actual, scores)),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": int(((actual == 1) & (predicted == 1)).sum()),
    }


def select_threshold(y_true, probabilities) -> float:
    """Выбирает порог с максимальным F1 на валидационной выборке."""
    actual, scores = _validate_inputs(y_true, probabilities)
    if len(np.unique(actual)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(actual, scores)
    if len(thresholds) == 0:
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1_scores = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    if not np.isfinite(f1_scores).any():
        return 0.5
    return float(thresholds[int(np.nanargmax(f1_scores))])


def threshold_table(y_true, probabilities, thresholds=None):
    """Формирует таблицу метрик при разных порогах."""
    actual, scores = _validate_inputs(y_true, probabilities)
    values = thresholds or np.round(np.arange(0.1, 0.91, 0.05), 2).tolist()
    rows = []
    for threshold in values:
        metrics = calculate_metrics(actual, scores, float(threshold))
        rows.append(
            {
                "Порог": float(threshold),
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1-score": metrics["f1"],
                "Balanced Accuracy": metrics["balanced_accuracy"],
                "ROC-AUC": metrics["roc_auc"],
                "Количество положительных прогнозов": metrics["true_positive"]
                + metrics["false_positive"],
            }
        )
    return rows
