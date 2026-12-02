# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: ROC/PR-анализ, кросс-валидация, bootstrap и кривые обучения.

"""Расширенная оценка качества моделей классификации."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    learning_curve,
)


def _to_binary_array(values: Any) -> np.ndarray:
    """Преобразует значения целевого класса в бинарный массив."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("Ожидался одномерный массив целевых значений.")
    if not np.isin(array, [0, 1]).all():
        raise ValueError("Целевая переменная должна содержать только 0 и 1.")
    return array.astype(int)


def _to_probability_array(values: Any) -> np.ndarray:
    """Проверяет массив вероятностей и ограничивает его допустимым диапазоном."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError("Ожидался одномерный массив вероятностей.")
    if not np.isfinite(array).all():
        raise ValueError("Вероятности содержат бесконечные или неопределённые значения.")
    if ((array < 0) | (array > 1)).any():
        raise ValueError("Вероятности должны находиться в диапазоне от 0 до 1.")
    return array


def confusion_details(
    y_true: Any,
    probabilities: Any,
    threshold: float = 0.5,
) -> dict[str, int | float]:
    """Рассчитывает элементы матрицы ошибок и основные долевые показатели."""
    actual = _to_binary_array(y_true)
    scores = _to_probability_array(probabilities)
    if len(actual) != len(scores):
        raise ValueError("Количество целевых значений и прогнозов не совпадает.")
    if not 0 <= threshold <= 1:
        raise ValueError("Порог классификации должен находиться между 0 и 1.")
    predicted = (scores >= threshold).astype(int)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    negative_predictive_value = tn / (tn + fn) if (tn + fn) else 0.0
    false_positive_rate = fp / (fp + tn) if (fp + tn) else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "specificity": float(specificity),
        "negative_predictive_value": float(negative_predictive_value),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
    }


def extended_classification_metrics(
    y_true: Any,
    probabilities: Any,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Рассчитывает расширенный набор метрик для бинарной классификации."""
    actual = _to_binary_array(y_true)
    scores = _to_probability_array(probabilities)
    if len(actual) != len(scores):
        raise ValueError("Количество целевых значений и прогнозов не совпадает.")
    if len(np.unique(actual)) < 2:
        raise ValueError("Для оценки ROC-AUC нужны оба класса.")
    predicted = (scores >= threshold).astype(int)
    details = confusion_details(actual, scores, threshold)
    return {
        "accuracy": float(np.mean(actual == predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "specificity": float(details["specificity"]),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, scores)),
        "pr_auc": float(average_precision_score(actual, scores)),
        "matthews_corrcoef": float(matthews_corrcoef(actual, predicted)),
        "brier_score": float(brier_score_loss(actual, scores)),
        "false_positive_rate": float(details["false_positive_rate"]),
        "false_negative_rate": float(details["false_negative_rate"]),
    }


def roc_curve_table(y_true: Any, probabilities: Any) -> pd.DataFrame:
    """Возвращает точки ROC-кривой для построения графика."""
    actual = _to_binary_array(y_true)
    scores = _to_probability_array(probabilities)
    false_positive, true_positive, thresholds = roc_curve(actual, scores)
    return pd.DataFrame(
        {
            "Доля ложноположительных результатов": false_positive,
            "Доля истинноположительных результатов": true_positive,
            "Порог": thresholds,
        }
    )


def precision_recall_curve_table(
    y_true: Any,
    probabilities: Any,
) -> pd.DataFrame:
    """Возвращает точки Precision-Recall-кривой."""
    actual = _to_binary_array(y_true)
    scores = _to_probability_array(probabilities)
    precision, recall, thresholds = precision_recall_curve(actual, scores)
    threshold_values = np.append(thresholds, np.nan)
    return pd.DataFrame(
        {
            "Precision": precision,
            "Recall": recall,
            "Порог": threshold_values,
        }
    )


def calibration_curve_table(
    y_true: Any,
    probabilities: Any,
    bins: int = 10,
    strategy: str = "quantile",
) -> pd.DataFrame:
    """Сопоставляет среднюю прогнозную вероятность с фактической частотой."""
    actual = _to_binary_array(y_true)
    scores = _to_probability_array(probabilities)
    if bins < 2:
        raise ValueError("Число интервалов калибровки должно быть не меньше двух.")
    observed, predicted = calibration_curve(
        actual,
        scores,
        n_bins=bins,
        strategy=strategy,
    )
    return pd.DataFrame(
        {
            "Средняя прогнозная вероятность": predicted,
            "Фактическая доля положительного класса": observed,
        }
    )


def repeated_cross_validation(
    estimator,
    X: pd.DataFrame,
    y: Any,
    folds: int = 5,
    repeats: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """Оценивает устойчивость модели на нескольких стратифицированных разбиениях."""
    from sklearn.model_selection import RepeatedStratifiedKFold

    target = _to_binary_array(y)
    if len(X) != len(target):
        raise ValueError("Размеры X и y должны совпадать.")
    if folds < 2 or repeats < 1:
        raise ValueError("Для кросс-валидации нужны folds >= 2 и repeats >= 1.")
    splitter = RepeatedStratifiedKFold(
        n_splits=folds,
        n_repeats=repeats,
        random_state=random_state,
    )
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    scores = cross_validate(
        estimator,
        X,
        target,
        cv=splitter,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
        error_score="raise",
    )
    rows = []
    for index in range(len(scores["test_f1"])):
        rows.append(
            {
                "Номер разбиения": index + 1,
                "Accuracy": scores["test_accuracy"][index],
                "Balanced Accuracy": scores["test_balanced_accuracy"][index],
                "Precision": scores["test_precision"][index],
                "Recall": scores["test_recall"][index],
                "F1-score": scores["test_f1"][index],
                "ROC-AUC": scores["test_roc_auc"][index],
                "F1-score на обучении": scores["train_f1"][index],
                "Время обучения, с": scores["fit_time"][index],
                "Время оценки, с": scores["score_time"][index],
            }
        )
    return pd.DataFrame(rows)


def summarize_cross_validation(results: pd.DataFrame) -> pd.DataFrame:
    """Формирует среднее значение и стандартное отклонение метрик."""
    metric_columns = [
        "Accuracy",
        "Balanced Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "F1-score на обучении",
        "Время обучения, с",
        "Время оценки, с",
    ]
    available = [column for column in metric_columns if column in results.columns]
    rows = []
    for column in available:
        values = pd.to_numeric(results[column], errors="coerce").dropna()
        rows.append(
            {
                "Показатель": column,
                "Среднее": float(values.mean()) if len(values) else np.nan,
                "Стандартное отклонение": (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                ),
                "Минимум": float(values.min()) if len(values) else np.nan,
                "Максимум": float(values.max()) if len(values) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def learning_curve_table(
    estimator,
    X: pd.DataFrame,
    y: Any,
    cv: int = 5,
    scoring: str = "f1",
    train_sizes: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0),
    random_state: int = 42,
) -> pd.DataFrame:
    """Рассчитывает изменение качества при увеличении обучающей выборки."""
    target = _to_binary_array(y)
    splitter = StratifiedKFold(
        n_splits=cv,
        shuffle=True,
        random_state=random_state,
    )
    sizes, train_scores, validation_scores = learning_curve(
        estimator,
        X,
        target,
        train_sizes=np.asarray(train_sizes),
        cv=splitter,
        scoring=scoring,
        n_jobs=-1,
        shuffle=True,
        random_state=random_state,
    )
    return pd.DataFrame(
        {
            "Количество обучающих записей": sizes,
            "Средняя метрика на обучении": train_scores.mean(axis=1),
            "Стандартное отклонение на обучении": train_scores.std(axis=1),
            "Средняя метрика на проверке": validation_scores.mean(axis=1),
            "Стандартное отклонение на проверке": validation_scores.std(axis=1),
        }
    )


def bootstrap_metric_interval(
    y_true: Any,
    probabilities: Any,
    metric_name: str = "roc_auc",
    threshold: float = 0.5,
    samples: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, float]:
    """Оценивает доверительный интервал метрики методом bootstrap."""
    actual = _to_binary_array(y_true)
    scores = _to_probability_array(probabilities)
    if len(actual) != len(scores):
        raise ValueError("Количество целевых значений и прогнозов не совпадает.")
    if samples < 100:
        raise ValueError("Для bootstrap требуется не менее 100 повторов.")
    if not 0 < confidence_level < 1:
        raise ValueError("Уровень доверия должен находиться между 0 и 1.")
    metric_functions = {
        "accuracy": lambda y, p: float(np.mean(y == (p >= threshold))),
        "precision": lambda y, p: float(
            precision_score(y, p >= threshold, zero_division=0)
        ),
        "recall": lambda y, p: float(
            recall_score(y, p >= threshold, zero_division=0)
        ),
        "f1": lambda y, p: float(f1_score(y, p >= threshold, zero_division=0)),
        "roc_auc": lambda y, p: float(roc_auc_score(y, p)),
        "pr_auc": lambda y, p: float(average_precision_score(y, p)),
    }
    if metric_name not in metric_functions:
        raise ValueError("Неизвестная метрика для bootstrap-оценки.")
    generator = np.random.default_rng(random_state)
    estimates = []
    attempts = 0
    maximum_attempts = samples * 3
    while len(estimates) < samples and attempts < maximum_attempts:
        attempts += 1
        indices = generator.integers(0, len(actual), size=len(actual))
        sample_y = actual[indices]
        if metric_name in {"roc_auc", "pr_auc"} and len(np.unique(sample_y)) < 2:
            continue
        estimates.append(metric_functions[metric_name](sample_y, scores[indices]))
    if len(estimates) < samples:
        raise ValueError("Не удалось сформировать достаточное число bootstrap-выборок.")
    alpha = 1 - confidence_level
    lower, upper = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return {
        "metric": metric_name,
        "estimate": float(metric_functions[metric_name](actual, scores)),
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "confidence_level": float(confidence_level),
        "bootstrap_samples": int(samples),
    }


def model_error_examples(
    data: pd.DataFrame,
    y_true: Any,
    probabilities: Any,
    threshold: float = 0.5,
    maximum_rows: int = 30,
) -> pd.DataFrame:
    """Выделяет записи с ошибочными прогнозами для контрольного анализа."""
    actual = _to_binary_array(y_true)
    scores = _to_probability_array(probabilities)
    if len(data) != len(actual) or len(actual) != len(scores):
        raise ValueError("Размеры таблицы, целевого класса и прогнозов не совпадают.")
    predicted = (scores >= threshold).astype(int)
    errors = actual != predicted
    result = data.loc[errors].copy()
    result["Фактический класс"] = actual[errors]
    result["Прогнозируемая вероятность"] = scores[errors]
    result["Предсказанный класс"] = predicted[errors]
    result["Тип ошибки"] = np.where(
        (actual[errors] == 0) & (predicted[errors] == 1),
        "Ложноположительный прогноз",
        "Ложноотрицательный прогноз",
    )
    return result.head(maximum_rows).reset_index(drop=True)


def compare_thresholds(
    y_true: Any,
    probabilities: Any,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Сравнивает Precision, Recall и F1-score при различных порогах."""
    actual = _to_binary_array(y_true)
    scores = _to_probability_array(probabilities)
    values = thresholds or [round(value, 2) for value in np.arange(0.1, 0.91, 0.05)]
    rows = []
    for threshold in values:
        predicted = (scores >= threshold).astype(int)
        rows.append(
            {
                "Порог": float(threshold),
                "Precision": float(
                    precision_score(actual, predicted, zero_division=0)
                ),
                "Recall": float(recall_score(actual, predicted, zero_division=0)),
                "F1-score": float(f1_score(actual, predicted, zero_division=0)),
                "Количество положительных прогнозов": int(predicted.sum()),
            }
        )
    return pd.DataFrame(rows)


def summarize_classification_results(
    metrics: dict[str, float],
    threshold: float,
) -> list[str]:
    """Создаёт краткие выводы по метрикам, не подменяя их оценкой причинности."""
    statements = []
    accuracy = metrics.get("accuracy")
    f1 = metrics.get("f1")
    recall = metrics.get("recall")
    precision = metrics.get("precision")
    roc_auc_value = metrics.get("roc_auc")
    if accuracy is not None:
        statements.append(f"Accuracy при выбранном пороге составила {accuracy:.3f}.")
    if f1 is not None:
        statements.append(f"F1-score составил {f1:.3f}.")
    if precision is not None and recall is not None:
        statements.append(
            f"Precision составил {precision:.3f}, Recall — {recall:.3f}."
        )
    if roc_auc_value is not None:
        statements.append(f"ROC-AUC составил {roc_auc_value:.3f}.")
    statements.append(
        f"Для перевода вероятностей в классы использовался порог {threshold:.3f}."
    )
    if f1 is not None and f1 < 0.5:
        statements.append(
            "Низкое значение F1-score указывает на необходимость дальнейшей "
            "настройки модели и анализа ошибок."
        )
    statements.append(
        "Результаты характеризуют качество классификации на выбранной выборке "
        "и не доказывают причинно-следственные связи."
    )
    return statements
