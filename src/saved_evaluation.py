# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: восстановление оценки сохранённой модели без повторного обучения.

"""Восстановление контрольной оценки по сохранённой модели и разбиению."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import MODELS_DIR, REPORTS_DIR
from src.database import dataframe_fingerprint
from src.metrics import calculate_metrics
from src.persistence import load_metadata, load_model, verify_model_artifact
from src.preprocessing import prepare_training_data


def restore_saved_evaluation(
    data: pd.DataFrame,
    model_path: str | Path | None = None,
    reports_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Восстанавливает результаты тестирования, если данные совпадают с обучением.

    Возвращает None, если набор данных, состав признаков, контрольное разбиение
    или контрольные метрики не соответствуют сохранённому паспорту модели.
    """
    if data is None or data.empty:
        return None

    selected_model_path = Path(model_path) if model_path else MODELS_DIR / "model.joblib"
    selected_reports_dir = Path(reports_dir) if reports_dir else Path(REPORTS_DIR)
    split_path = selected_reports_dir / "split_indices.json"
    if not selected_model_path.is_file() or not split_path.is_file():
        return None

    try:
        metadata = load_metadata(selected_model_path)
        verify_model_artifact(selected_model_path, verify_checksum=True)
        if int(metadata.get("records_count", -1)) != len(data):
            return None
        expected_fingerprint = metadata.get("dataset_sha256")
        if expected_fingerprint and expected_fingerprint != dataframe_fingerprint(data):
            return None

        features, target, _ = prepare_training_data(data)
        expected_columns = metadata.get("feature_columns", [])
        if list(features.columns) != list(expected_columns):
            return None

        split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
        test_indices = [int(value) for value in split_manifest.get("test_indices", [])]
        if not test_indices or not set(test_indices).issubset(set(features.index)):
            return None
        expected_test_size = int(metadata.get("split_sizes", {}).get("test", -1))
        if expected_test_size != len(test_indices):
            return None

        test_features = features.loc[test_indices]
        test_target = target.loc[test_indices].reset_index(drop=True)
        model = load_model(selected_model_path, verify_checksum=True)
        probabilities = np.asarray(model.predict_proba(test_features)[:, 1], dtype=float)
        threshold = float(metadata.get("threshold", 0.5))
        metrics = calculate_metrics(test_target, probabilities, threshold)

        saved_metrics = metadata.get("test_metrics", {})
        for key, expected in saved_metrics.items():
            if key not in metrics or expected is None:
                continue
            try:
                expected_value = float(expected)
                actual_value = float(metrics[key])
            except (TypeError, ValueError):
                return None
            if not math.isclose(actual_value, expected_value, rel_tol=1e-7, abs_tol=1e-7):
                return None

        feature_importance_path = selected_reports_dir / "feature_importance.csv"
        comparison_path = selected_reports_dir / "model_comparison.csv"
        tuning_path = selected_reports_dir / "tuning_summary.csv"
        threshold_path = selected_reports_dir / "threshold_results.csv"
        feature_importance = (
            pd.read_csv(feature_importance_path, encoding="utf-8-sig")
            if feature_importance_path.is_file()
            else pd.DataFrame()
        )
        comparison = (
            pd.read_csv(comparison_path, encoding="utf-8-sig")
            if comparison_path.is_file()
            else pd.DataFrame()
        )
        tuning_summary = (
            pd.read_csv(tuning_path, encoding="utf-8-sig")
            if tuning_path.is_file()
            else pd.DataFrame()
        )
        threshold_results = (
            pd.read_csv(threshold_path, encoding="utf-8-sig")
            if threshold_path.is_file()
            else pd.DataFrame()
        )
        predictions = (probabilities >= threshold).astype(int)

        return {
            "results": comparison,
            "best_model_name": metadata.get("model_name", "Сохранённая модель"),
            "best_model": model,
            "best_threshold": threshold,
            "best_metrics": metrics,
            "test_y": test_target,
            "test_X": test_features.reset_index(drop=True),
            "test_predictions": predictions,
            "test_probabilities": probabilities,
            "feature_columns": list(expected_columns),
            "excluded_columns": metadata.get("excluded_columns", []),
            "feature_importance": feature_importance,
            "metadata": metadata,
            "validation_metrics": metadata.get("validation_metrics", {}),
            "validation_probabilities": None,
            "thresholds": {metadata.get("model_name", "Модель"): threshold},
            "threshold_results": threshold_results,
            "tuning_results": {},
            "tuning_summary": tuning_summary,
            "training_times": {},
            "model_artifacts": [],
            "final_models": {},
            "test_results": {},
            "split_sizes": metadata.get("split_sizes", {}),
            "dataset_hash": expected_fingerprint,
            "dataset_source": metadata.get("dataset_source", "IBM HR Analytics"),
            "run_id": metadata.get("run_id"),
            "model_version": metadata.get("model_version"),
            "is_saved_evaluation": True,
        }
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
