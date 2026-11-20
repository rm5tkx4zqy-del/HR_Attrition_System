from datetime import datetime, timezone
import re

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.config import (
    EXPERIMENTS_DIR,
    MODELS_DIR,
    PROJECT_VERSION,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.metrics import calculate_metrics, select_threshold
from src.persistence import save_bundle
from src.preprocessing import build_preprocessor, prepare_training_data


def estimators():
    return {
        "Логистическая регрессия": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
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
            n_estimators=120,
            learning_rate=0.05,
            max_depth=2,
            random_state=RANDOM_STATE,
        ),
        "Нейронная сеть MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=0.001,
            max_iter=500,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }


def make_pipeline(X: pd.DataFrame, estimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X)),
            ("classifier", estimator),
        ]
    )


def _model_filename(name: str) -> str:
    return re.sub(r"[^a-zа-яё0-9_]+", "", name.lower().replace(" ", "_"))


def _validate_split_parameters(test_size: float, validation_size: float) -> None:
    if not 0 < test_size < 1:
        raise ValueError("test_size должен находиться между 0 и 1.")
    if not 0 < validation_size < 1:
        raise ValueError("validation_size должен находиться между 0 и 1.")


def run_experiments(data: pd.DataFrame, test_size=0.2, validation_size=0.25):
    _validate_split_parameters(test_size, validation_size)
    X, y, excluded_columns = prepare_training_data(data)
    class_counts = y.value_counts()
    if len(class_counts) != 2 or class_counts.min() < 10:
        raise ValueError("Для обучения требуется не менее 10 записей каждого класса.")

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

    model_candidates = estimators()
    validation_metrics = {}
    thresholds = {}

    for name, estimator in model_candidates.items():
        validation_model = make_pipeline(X_train, estimator)
        validation_model.fit(X_train, y_train)
        validation_probabilities = validation_model.predict_proba(X_validation)[:, 1]
        thresholds[name] = select_threshold(y_validation, validation_probabilities)
        validation_metrics[name] = calculate_metrics(
            y_validation,
            validation_probabilities,
            thresholds[name],
        )

    best_model_name = max(
        model_candidates,
        key=lambda name: (
            validation_metrics[name]["f1"],
            validation_metrics[name]["recall"],
        ),
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    comparison_rows = []
    final_models = {}
    test_results = {}

    for name, estimator in model_candidates.items():
        final_model = make_pipeline(X_train_validation, estimator)
        final_model.fit(X_train_validation, y_train_validation)
        test_probabilities = final_model.predict_proba(X_test)[:, 1]
        test_metrics = calculate_metrics(y_test, test_probabilities, thresholds[name])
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
                "Порог": thresholds[name],
                "Accuracy (тест)": test_metrics["accuracy"],
                "Precision (тест)": test_metrics["precision"],
                "Recall (тест)": test_metrics["recall"],
                "F1 (тест)": test_metrics["f1"],
                "ROC-AUC (тест)": test_metrics["roc_auc"],
                "Balanced Accuracy (тест)": test_metrics["balanced_accuracy"],
            }
        )
        joblib.dump(final_model, EXPERIMENTS_DIR / f"{_model_filename(name)}.joblib")

    best_model = final_models[best_model_name]
    best_test = test_results[best_model_name]
    importance_result = permutation_importance(
        best_model,
        X_test,
        y_test,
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
    ).sort_values("Среднее снижение ROC-AUC", ascending=False, ignore_index=True)

    comparison = pd.DataFrame(comparison_rows).sort_values(
        "F1 (валидация)", ascending=False, ignore_index=True
    )
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")
    feature_importance.to_csv(
        REPORTS_DIR / "feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metadata = {
        "project_version": PROJECT_VERSION,
        "model_name": best_model_name,
        "target_column": TARGET_COLUMN,
        "positive_class": "Yes",
        "threshold": thresholds[best_model_name],
        "feature_columns": X.columns.tolist(),
        "excluded_columns": excluded_columns,
        "random_state": RANDOM_STATE,
        "validation_metrics": validation_metrics[best_model_name],
        "test_metrics": best_test["metrics"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "records_count": int(len(data)),
        "positive_class_share": float(y.mean()),
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_validation)),
            "test": int(len(X_test)),
        },
        "feature_importance_method": "permutation_importance",
        "feature_importance_scoring": "roc_auc",
    }
    save_bundle(best_model, metadata)

    return {
        "results": comparison,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_threshold": thresholds[best_model_name],
        "best_metrics": best_test["metrics"],
        "test_y": y_test.reset_index(drop=True),
        "test_predictions": best_test["predictions"],
        "feature_columns": X.columns.tolist(),
        "excluded_columns": excluded_columns,
        "feature_importance": feature_importance,
        "metadata": metadata,
    }
