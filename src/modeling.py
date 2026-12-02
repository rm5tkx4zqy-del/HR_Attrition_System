# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# В модуле реализованы обучение, сравнение и сохранение моделей классификации HR-оттока.

from __future__ import annotations

from datetime import datetime, timezone
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.config import (
    DATASET_PATH,
    MODELS_DIR,
    PROJECT_VERSION,
    RANDOM_STATE,
    REPORTS_DIR,
    STUDENT_NAME,
    TARGET_COLUMN,
    THESIS_TITLE,
)
from src.database import DatabaseManager, dataframe_fingerprint
from src.metrics import calculate_metrics, select_threshold
from src.persistence import metadata_path_for_model, save_bundle
from src.preprocessing import build_preprocessor, prepare_training_data
from src.tuning import tune_model_collection, tuning_summary, resample_training_data


MODEL_FILE_NAMES = {
    "Логистическая регрессия": "model1.joblib",
    "Случайный лес": "model2.joblib",
    "Градиентный бустинг": "model3.joblib",
    "Нейронная сеть MLP": "model4.joblib",
}


def estimators():
    """Создаёт базовые конфигурации четырёх алгоритмов классификации."""
    return {
        "Логистическая регрессия": LogisticRegression(
            max_iter=2500,
            class_weight="balanced",
            solver="saga",
            l1_ratio=0.0,
            random_state=RANDOM_STATE,
        ),
        "Случайный лес": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Градиентный бустинг": GradientBoostingClassifier(
            n_estimators=140,
            learning_rate=0.05,
            max_depth=2,
            random_state=RANDOM_STATE,
        ),
        "Нейронная сеть MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=0.001,
            max_iter=600,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }


def make_pipeline(X: pd.DataFrame, estimator) -> Pipeline:
    """Объединяет предобработку признаков и классификатор в единый конвейер."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X)),
            ("classifier", clone(estimator)),
        ]
    )


def _model_filename(name: str) -> str:
    """Преобразует название алгоритма в безопасное имя файла."""
    return re.sub(r"[^a-zа-яё0-9_]+", "", name.lower().replace(" ", "_"))


def _validate_split_parameters(test_size: float, validation_size: float) -> None:
    """Проверяет параметры разбиения исходной таблицы."""
    if not 0 < test_size < 1:
        raise ValueError("test_size должен находиться между 0 и 1.")
    if not 0 < validation_size < 1:
        raise ValueError("validation_size должен находиться между 0 и 1.")


def _split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    validation_size: float,
) -> dict[str, Any]:
    """Разделяет данные на обучающую, валидационную и тестовую части."""
    X_train_validation, X_test, y_train_validation, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=validation_size,
        random_state=RANDOM_STATE,
        stratify=y_train_validation,
    )
    return {
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "X_train_validation": X_train_validation,
        "y_train": y_train,
        "y_validation": y_validation,
        "y_test": y_test,
        "y_train_validation": y_train_validation,
    }


def _write_split_manifest(split: dict[str, Any], destination: Path) -> None:
    """Сохраняет индексы выборок для повторения эксперимента."""
    manifest = {
        "random_state": RANDOM_STATE,
        "train_indices": [str(value) for value in split["X_train"].index],
        "validation_indices": [str(value) for value in split["X_validation"].index],
        "test_indices": [str(value) for value in split["X_test"].index],
    }
    destination.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _model_parameters(estimator) -> dict[str, Any]:
    """Сохраняет параметры классификатора в JSON-совместимом формате."""
    parameters = estimator.get_params(deep=False)
    return {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in parameters.items()
    }


def _training_metadata(
    model_name: str,
    model_number: int,
    data: pd.DataFrame,
    X: pd.DataFrame,
    excluded_columns: list[str],
    threshold: float,
    validation_metrics: dict[str, float],
    test_metrics: dict[str, float],
    split_sizes: dict[str, int],
    parameters: dict[str, Any],
    training_seconds: float,
    dataset_hash: str,
    dataset_source: str,
) -> dict[str, Any]:
    """Формирует паспорт модели и фиксирует сведения о воспроизводимости."""
    return {
        "author": STUDENT_NAME,
        "thesis_title": THESIS_TITLE,
        "project_version": PROJECT_VERSION,
        "model_name": model_name,
        "model_number": model_number,
        "target_column": TARGET_COLUMN,
        "positive_class": "Yes",
        "threshold": float(threshold),
        "feature_columns": X.columns.tolist(),
        "input_columns": [
            column
            for column in data.columns
            if column != TARGET_COLUMN and column not in excluded_columns
        ],
        "excluded_columns": excluded_columns,
        "parameters": parameters,
        "random_state": RANDOM_STATE,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "accuracy_requirement_met": bool(test_metrics.get("accuracy", 0) >= 0.70),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "records_count": int(len(data)),
        "positive_class_share": float(
            data[TARGET_COLUMN].astype(str).str.strip().str.lower().eq("yes").mean()
        ),
        "split_sizes": split_sizes,
        "training_seconds": float(training_seconds),
        "dataset_sha256": dataset_hash,
        "dataset_source": dataset_source,
        "feature_engineering": True,
        "threshold_selection": "F1-score on validation set",
    }


def run_experiments(
    data: pd.DataFrame,
    test_size: float = 0.2,
    validation_size: float = 0.25,
    tune: bool = False,
    tuning_iterations: int = 6,
    cv_folds: int = 3,
    scoring: str = "f1",
    balance_strategy: str = "none",
    database_manager: DatabaseManager | None = None,
    dataset_source: str | None = None,
) -> dict[str, Any]:
    """Обучает четыре модели, сравнивает результаты и сохраняет артефакты."""
    _validate_split_parameters(test_size, validation_size)
    X, y, excluded_columns = prepare_training_data(data)
    class_counts = y.value_counts()
    if len(class_counts) != 2 or class_counts.min() < 10:
        raise ValueError("Для обучения требуется не менее 10 записей каждого класса.")
    # Сначала выделяется независимая тестовая часть; она не участвует в настройке.
    split = _split_dataset(X, y, test_size, validation_size)
    # Балансировка выполняется только для обучающей части, чтобы не менять оценку.
    X_train_balanced, y_train_balanced = resample_training_data(
        split["X_train"],
        split["y_train"],
        strategy=balance_strategy,
        random_state=RANDOM_STATE,
    )
    candidates = estimators()
    tuning_results = {}
    tuning_table = pd.DataFrame()
    if tune:
        # Подбор параметров проводится на исходной обучающей части.
        # Балансировка не выполняется до CV, чтобы дубликаты не попадали
        # одновременно в обучающий и проверочный фолды.
        pipelines = {
            name: make_pipeline(split["X_train"], estimator)
            for name, estimator in candidates.items()
        }
        tuning_results = tune_model_collection(
            pipelines,
            split["X_train"],
            split["y_train"],
            n_iter=tuning_iterations,
            folds=cv_folds,
            scoring=scoring,
            random_state=RANDOM_STATE,
        )
        tuning_table = tuning_summary(tuning_results)
    validation_models = {}
    validation_metrics = {}
    validation_probabilities = {}
    thresholds = {}
    selected_parameters = {}
    for name, estimator in candidates.items():
        if tune:
            # После CV выбранный конвейер повторно обучается на сбалансированном train.
            validation_model = clone(tuning_results[name].best_estimator)
            validation_model.fit(X_train_balanced, y_train_balanced)
            selected_classifier = validation_model.named_steps["classifier"]
            selected_parameters[name] = _model_parameters(selected_classifier)
        else:
            validation_model = make_pipeline(X_train_balanced, estimator)
            validation_model.fit(X_train_balanced, y_train_balanced)
            selected_parameters[name] = _model_parameters(estimator)
        probabilities = validation_model.predict_proba(split["X_validation"])[:, 1]
        validation_probabilities[name] = probabilities
        threshold = select_threshold(split["y_validation"], probabilities)
        thresholds[name] = threshold
        validation_metrics[name] = calculate_metrics(
            split["y_validation"],
            probabilities,
            threshold,
        )
        validation_models[name] = validation_model
    best_model_name = max(
        candidates,
        key=lambda name: (
            validation_metrics[name]["f1"],
            validation_metrics[name]["recall"],
            validation_metrics[name]["precision"],
        ),
    )
    X_final, y_final = resample_training_data(
        split["X_train_validation"],
        split["y_train_validation"],
        strategy=balance_strategy,
        random_state=RANDOM_STATE,
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset_hash = dataframe_fingerprint(data)
    if dataset_source is not None and str(dataset_source).strip():
        dataset_source = str(dataset_source).strip()
    else:
        dataset_source = "Источник, переданный вызывающей стороной"
        if DATASET_PATH.exists():
            try:
                local_dataset = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
                if dataframe_fingerprint(local_dataset) == dataset_hash:
                    dataset_source = "IBM HR Analytics, открытый источник"
            except (OSError, ValueError, pd.errors.ParserError):
                pass
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_version = f"{PROJECT_VERSION}-{run_id}"
    version_dir = MODELS_DIR / "versions" / run_id
    version_dir.mkdir(parents=True, exist_ok=True)
    database = database_manager or DatabaseManager()
    dataset_id = database.save_dataset(data, dataset_source, TARGET_COLUMN)
    comparison_rows = []
    final_models = {}
    test_results = {}
    model_artifacts = []
    experiment_ids = {}
    training_times = {}
    for model_number, (name, estimator) in enumerate(candidates.items(), start=1):
        classifier = (
            validation_models[name].named_steps["classifier"]
            if tune
            else estimator
        )
        final_model = make_pipeline(X_final, classifier)
        started = time.perf_counter()
        final_model.fit(X_final, y_final)
        elapsed = time.perf_counter() - started
        training_times[name] = float(elapsed)
        test_probabilities = final_model.predict_proba(split["X_test"])[:, 1]
        test_metrics = calculate_metrics(
            split["y_test"],
            test_probabilities,
            thresholds[name],
        )
        test_predictions = (test_probabilities >= thresholds[name]).astype(int)
        final_models[name] = final_model
        test_results[name] = {
            "metrics": test_metrics,
            "probabilities": test_probabilities,
            "predictions": test_predictions,
        }
        comparison_rows.append(
            {
                "Модель": name,
                "Accuracy (валидация)": validation_metrics[name]["accuracy"],
                "Precision (валидация)": validation_metrics[name]["precision"],
                "Recall (валидация)": validation_metrics[name]["recall"],
                "F1 (валидация)": validation_metrics[name]["f1"],
                "ROC-AUC (валидация)": validation_metrics[name]["roc_auc"],
                "PR-AUC (валидация)": validation_metrics[name]["pr_auc"],
                "Порог": thresholds[name],
                "Accuracy (тест)": test_metrics["accuracy"],
                "Precision (тест)": test_metrics["precision"],
                "Recall (тест)": test_metrics["recall"],
                "F1 (тест)": test_metrics["f1"],
                "ROC-AUC (тест)": test_metrics["roc_auc"],
                "PR-AUC (тест)": test_metrics["pr_auc"],
                "Balanced Accuracy (тест)": test_metrics["balanced_accuracy"],
                "Время обучения, с": elapsed,
            }
        )
        metadata = _training_metadata(
            name,
            model_number,
            data,
            X,
            excluded_columns,
            thresholds[name],
            validation_metrics[name],
            test_metrics,
            {
                "train": int(len(split["X_train"])),
                "validation": int(len(split["X_validation"])),
                "test": int(len(split["X_test"])),
            },
            selected_parameters[name],
            elapsed,
            dataset_hash,
            dataset_source,
        )
        metadata["run_id"] = run_id
        metadata["model_version"] = run_version
        artifact_path = version_dir / MODEL_FILE_NAMES[name]
        save_bundle(final_model, metadata, artifact_path)

        # В корне models/ поддерживается комплект актуальных моделей для
        # интерфейса. Реестр SQLite ссылается на неизменяемый файл запуска.
        published_path = MODELS_DIR / MODEL_FILE_NAMES[name]
        shutil.copy2(artifact_path, published_path)
        shutil.copy2(
            metadata_path_for_model(artifact_path),
            metadata_path_for_model(published_path),
        )

        model_artifacts.append(
            {
                "model_name": name,
                "model_number": model_number,
                "version": run_version,
                "path": str(artifact_path),
                "metadata_path": str(metadata_path_for_model(artifact_path)),
            }
        )
        experiment_id = database.save_experiment(
            dataset_id=dataset_id,
            model_name=name,
            threshold=thresholds[name],
            parameters=selected_parameters[name],
            split_sizes=metadata["split_sizes"],
            validation_metrics=validation_metrics[name],
            test_metrics=test_metrics,
            training_seconds=elapsed,
            selected_as_best=(name == best_model_name),
        )
        experiment_ids[name] = experiment_id
        from src.validation import file_sha256
        database.register_model(
            experiment_id=experiment_id,
            model_name=name,
            version=run_version,
            artifact_path=artifact_path.relative_to(MODELS_DIR.parent).as_posix(),
            checksum=file_sha256(artifact_path),
            is_active=(name == best_model_name),
        )
    best_model = final_models[best_model_name]
    best_test = test_results[best_model_name]
    importance_result = permutation_importance(
        best_model,
        split["X_test"],
        split["y_test"],
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    feature_importance = pd.DataFrame(
        {
            "Признак": X.columns,
            "Среднее снижение ROC-AUC": importance_result.importances_mean,
            "Стандартное отклонение": importance_result.importances_std,
        }
    ).sort_values(
        "Среднее снижение ROC-AUC",
        ascending=False,
        ignore_index=True,
    )
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "F1 (валидация)",
        ascending=False,
        ignore_index=True,
    )
    comparison.to_csv(
        REPORTS_DIR / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    feature_importance.to_csv(
        REPORTS_DIR / "feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    database.save_feature_importance(
        experiment_ids[best_model_name],
        feature_importance,
    )
    _write_split_manifest(split, REPORTS_DIR / "split_indices.json")
    if tune and not tuning_table.empty:
        tuning_table.to_csv(
            REPORTS_DIR / "tuning_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
    best_metadata = {
        "author": STUDENT_NAME,
        "thesis_title": THESIS_TITLE,
        "project_version": PROJECT_VERSION,
        "model_name": best_model_name,
        "target_column": TARGET_COLUMN,
        "positive_class": "Yes",
        "threshold": thresholds[best_model_name],
        "feature_columns": X.columns.tolist(),
        "input_columns": [
            column
            for column in data.columns
            if column != TARGET_COLUMN and column not in excluded_columns
        ],
        "excluded_columns": excluded_columns,
        "random_state": RANDOM_STATE,
        "run_id": run_id,
        "model_version": run_version,
        "validation_metrics": validation_metrics[best_model_name],
        "test_metrics": best_test["metrics"],
        "records_count": int(len(data)),
        "positive_class_share": float(y.mean()),
        "split_sizes": {
            "train": int(len(split["X_train"])),
            "validation": int(len(split["X_validation"])),
            "test": int(len(split["X_test"])),
        },
        "feature_importance_method": "permutation_importance",
        "feature_importance_scoring": "roc_auc",
        "dataset_sha256": dataset_hash,
        "dataset_source": dataset_source,
        "balance_strategy": balance_strategy,
        "hyperparameter_tuning": bool(tune),
        "tuning_iterations": int(tuning_iterations if tune else 0),
        "cv_folds": int(cv_folds if tune else 0),
        "selected_parameters": selected_parameters[best_model_name],
    }
    save_bundle(best_model, best_metadata, MODELS_DIR / "model.joblib")
    # Таблица влияния порога строится на validation, а не на тестовой части.
    threshold_rows = []
    for value in np.round(np.arange(0.1, 0.91, 0.05), 2):
        metrics = calculate_metrics(
            split["y_validation"],
            validation_probabilities[best_model_name],
            float(value),
        )
        threshold_rows.append(
            {
                "Порог": float(value),
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1-score": metrics["f1"],
                "Balanced Accuracy": metrics["balanced_accuracy"],
            }
        )
    threshold_results = pd.DataFrame(threshold_rows)
    return {
        "results": comparison,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_threshold": thresholds[best_model_name],
        "best_metrics": best_test["metrics"],
        "test_y": split["y_test"].reset_index(drop=True),
        "test_X": split["X_test"].reset_index(drop=True),
        "test_predictions": best_test["predictions"],
        "test_probabilities": best_test["probabilities"],
        "feature_columns": X.columns.tolist(),
        "excluded_columns": excluded_columns,
        "feature_importance": feature_importance,
        "metadata": best_metadata,
        "validation_metrics": validation_metrics,
        "validation_probabilities": validation_probabilities[best_model_name],
        "thresholds": thresholds,
        "threshold_results": threshold_results,
        "tuning_results": tuning_results,
        "tuning_summary": tuning_table,
        "training_times": training_times,
        "model_artifacts": model_artifacts,
        "final_models": final_models,
        "test_results": test_results,
        "split_sizes": best_metadata["split_sizes"],
        "dataset_hash": dataset_hash,
        "dataset_source": dataset_source,
        "run_id": run_id,
        "model_version": run_version,
        "database_summary": database.dashboard_summary(),
    }
