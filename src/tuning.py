# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: подбор гиперпараметров и балансировка обучающей выборки.

"""Подбор гиперпараметров и работа с дисбалансом целевых классов."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.utils import resample


@dataclass
class TuningResult:
    """Результат оптимизации параметров отдельного алгоритма."""

    model_name: str
    best_estimator: Any
    best_params: dict[str, Any]
    best_score: float
    cv_results: pd.DataFrame
    fit_seconds: float


def parameter_search_spaces() -> dict[str, dict[str, list[Any]]]:
    """Возвращает допустимые комбинации параметров для используемых алгоритмов."""
    return {
        "Логистическая регрессия": {
            "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
            "classifier__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
            "classifier__class_weight": [None, "balanced"],
        },
        "Случайный лес": {
            "classifier__n_estimators": [100, 150, 250, 350, 500],
            "classifier__max_depth": [None, 3, 5, 8, 12, 16],
            "classifier__min_samples_split": [2, 4, 6, 10],
            "classifier__min_samples_leaf": [1, 2, 3, 5],
            "classifier__max_features": ["sqrt", "log2", 0.7],
            "classifier__class_weight": [None, "balanced", "balanced_subsample"],
        },
        "Градиентный бустинг": {
            "classifier__n_estimators": [80, 100, 140, 180, 220, 260],
            "classifier__learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
            "classifier__max_depth": [1, 2, 3],
            "classifier__subsample": [0.7, 0.85, 1.0],
            "classifier__min_samples_leaf": [1, 2, 4, 6],
        },
        "Нейронная сеть MLP": {
            "classifier__hidden_layer_sizes": [
                (32,),
                (64,),
                (64, 32),
                (96, 48),
                (128, 64),
            ],
            "classifier__activation": ["relu", "tanh"],
            "classifier__alpha": [0.0001, 0.0005, 0.001, 0.005, 0.01],
            "classifier__learning_rate_init": [0.0003, 0.0005, 0.001, 0.003],
            "classifier__max_iter": [300, 500, 700],
        },
    }


def validate_tuning_options(
    n_iter: int,
    folds: int,
    scoring: str,
) -> None:
    """Проверяет параметры поиска до запуска ресурсоёмких вычислений."""
    if n_iter < 1:
        raise ValueError("Количество итераций подбора должно быть не меньше единицы.")
    if folds < 2:
        raise ValueError("Для кросс-валидации требуется не менее двух фолдов.")
    allowed = {"accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"}
    if scoring not in allowed:
        raise ValueError(f"Метрика {scoring} не поддерживается для подбора.")


def tune_single_estimator(
    model_name: str,
    estimator,
    X: pd.DataFrame,
    y: Any,
    n_iter: int = 8,
    folds: int = 3,
    scoring: str = "f1",
    random_state: int = 42,
    n_jobs: int = -1,
) -> TuningResult:
    """Выполняет RandomizedSearchCV для одного классификатора в Pipeline."""
    import time

    validate_tuning_options(n_iter, folds, scoring)
    spaces = parameter_search_spaces()
    if model_name not in spaces:
        raise ValueError(f"Для модели «{model_name}» не задано пространство поиска.")
    target = np.asarray(y, dtype=int)
    if len(np.unique(target)) != 2:
        raise ValueError("Подбор гиперпараметров требует двух классов.")
    if target.min() < 0 or target.max() > 1:
        raise ValueError("Целевая переменная должна быть закодирована значениями 0 и 1.")
    splitter = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=random_state,
    )
    search = RandomizedSearchCV(
        estimator=clone(estimator),
        param_distributions=spaces[model_name],
        n_iter=n_iter,
        scoring=scoring,
        cv=splitter,
        refit=True,
        random_state=random_state,
        n_jobs=n_jobs,
        return_train_score=True,
        error_score="raise",
        verbose=0,
    )
    started = time.perf_counter()
    search.fit(X, target)
    elapsed = time.perf_counter() - started
    results = pd.DataFrame(search.cv_results_).sort_values(
        "rank_test_score",
        ascending=True,
        ignore_index=True,
    )
    selected_columns = [
        column
        for column in [
            "rank_test_score",
            "mean_test_score",
            "std_test_score",
            "mean_train_score",
            "std_train_score",
            "mean_fit_time",
            "params",
        ]
        if column in results.columns
    ]
    return TuningResult(
        model_name=model_name,
        best_estimator=search.best_estimator_,
        best_params=dict(search.best_params_),
        best_score=float(search.best_score_),
        cv_results=results.loc[:, selected_columns],
        fit_seconds=float(elapsed),
    )


def tune_model_collection(
    estimators: dict[str, Any],
    X: pd.DataFrame,
    y: Any,
    n_iter: int = 8,
    folds: int = 3,
    scoring: str = "f1",
    random_state: int = 42,
) -> dict[str, TuningResult]:
    """Последовательно подбирает параметры для нескольких алгоритмов."""
    results = {}
    for name, estimator in estimators.items():
        results[name] = tune_single_estimator(
            model_name=name,
            estimator=estimator,
            X=X,
            y=y,
            n_iter=n_iter,
            folds=folds,
            scoring=scoring,
            random_state=random_state,
        )
    return results


def tuning_summary(results: dict[str, TuningResult]) -> pd.DataFrame:
    """Сводит лучшие параметры и оценки кросс-валидации в одну таблицу."""
    rows = []
    for name, result in results.items():
        rows.append(
            {
                "Модель": name,
                "Лучшая оценка CV": result.best_score,
                "Параметры": str(result.best_params),
                "Время подбора, с": result.fit_seconds,
                "Количество проверенных комбинаций": len(result.cv_results),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "Лучшая оценка CV",
        ascending=False,
        ignore_index=True,
    )


def resample_training_data(
    X: pd.DataFrame,
    y: Any,
    strategy: str = "none",
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Балансирует только обучающую выборку без изменения проверочных данных."""
    target = pd.Series(np.asarray(y, dtype=int), index=X.index, name="Attrition")
    if len(X) != len(target):
        raise ValueError("Размеры матрицы признаков и целевого столбца не совпадают.")
    if strategy not in {"none", "random_oversampling", "random_undersampling"}:
        raise ValueError("Неизвестный способ балансировки классов.")
    counts = target.value_counts()
    if len(counts) != 2:
        raise ValueError("Для балансировки требуется два класса.")
    if strategy == "none" or counts.nunique() == 1:
        return X.copy(), target.copy()
    majority_class = int(counts.idxmax())
    minority_class = int(counts.idxmin())
    majority_indices = target[target == majority_class].index
    minority_indices = target[target == minority_class].index
    if strategy == "random_oversampling":
        additional = resample(
            minority_indices,
            replace=True,
            n_samples=len(majority_indices) - len(minority_indices),
            random_state=random_state,
        )
        selected_indices = list(majority_indices) + list(minority_indices) + list(additional)
    else:
        selected_majority = resample(
            majority_indices,
            replace=False,
            n_samples=len(minority_indices),
            random_state=random_state,
        )
        selected_indices = list(selected_majority) + list(minority_indices)
    generator = np.random.default_rng(random_state)
    selected_indices = np.asarray(selected_indices, dtype=object)
    generator.shuffle(selected_indices)
    balanced_X = X.loc[selected_indices].copy()
    balanced_y = target.loc[selected_indices].copy()
    return balanced_X, balanced_y


def compare_resampling_strategies(
    X: pd.DataFrame,
    y: Any,
) -> pd.DataFrame:
    """Показывает изменение численности классов при разных способах балансировки."""
    rows = []
    for strategy in ["none", "random_oversampling", "random_undersampling"]:
        balanced_X, balanced_y = resample_training_data(
            X,
            y,
            strategy=strategy,
        )
        counts = balanced_y.value_counts()
        rows.append(
            {
                "Способ": strategy,
                "Записей после обработки": int(len(balanced_X)),
                "Класс 0": int(counts.get(0, 0)),
                "Класс 1": int(counts.get(1, 0)),
                "Соотношение классов": (
                    round(counts.max() / counts.min(), 3)
                    if counts.min() > 0
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def explain_search_result(result: TuningResult) -> list[str]:
    """Формирует краткое текстовое описание результата оптимизации."""
    return [
        f"Для модели «{result.model_name}» проверено {len(result.cv_results)} комбинаций.",
        f"Лучшая средняя оценка на кросс-валидации: {result.best_score:.4f}.",
        f"Время выполнения подбора составило {result.fit_seconds:.2f} с.",
        f"Выбранные параметры: {result.best_params}.",
        "Лучшие параметры определены только на обучающей части данных.",
    ]
