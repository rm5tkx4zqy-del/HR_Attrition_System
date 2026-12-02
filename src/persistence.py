# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: сохранение моделей, метаданных и проверка контрольных сумм.

"""Сохранение, загрузка и проверка артефактов машинного обучения."""

from __future__ import annotations

import json
import os
import platform
import tempfile
import warnings
from pathlib import Path
from typing import Any

import joblib
import sklearn

from src.config import MODELS_DIR, PROJECT_VERSION
from src.validation import file_sha256


def metadata_path_for_model(model_path: str | Path) -> Path:
    """Строит имя файла метаданных для конкретного артефакта."""
    path = Path(model_path)
    return path.with_name(f"{path.stem}_metadata.json")


def collect_runtime_versions() -> dict[str, str]:
    """Записывает версии ключевых библиотек и интерпретатора."""
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def save_bundle(model, metadata: dict[str, Any], path=None) -> Path:
    """Сохраняет модель и метаданные через временные файлы."""
    model_path = Path(path) if path else MODELS_DIR / "model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    enriched = dict(metadata)
    enriched.setdefault("project_version", PROJECT_VERSION)
    enriched.setdefault("library_versions", collect_runtime_versions())
    enriched["artifact_file"] = model_path.name
    with tempfile.NamedTemporaryFile(
        prefix=model_path.stem,
        suffix=".tmp",
        dir=model_path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(model, temporary_path)
        temporary_path.replace(model_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    enriched["artifact_sha256"] = file_sha256(model_path)
    meta_path = metadata_path_for_model(model_path)
    temporary_metadata = meta_path.with_suffix(".json.tmp")
    temporary_metadata.write_text(
        json.dumps(enriched, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    temporary_metadata.replace(meta_path)
    return model_path


def load_metadata(path=None) -> dict[str, Any]:
    """Загружает JSON-описание выбранного файла модели."""
    model_path = Path(path) if path else MODELS_DIR / "model.joblib"
    meta_path = metadata_path_for_model(model_path)
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Не найден файл метаданных для модели {model_path.name}."
        )
    with meta_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def verify_model_artifact(path=None, verify_checksum: bool = True) -> dict[str, Any]:
    """Проверяет наличие модели, метаданных и контрольной суммы."""
    model_path = Path(path) if path else MODELS_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")
    metadata = load_metadata(model_path)
    actual_checksum = file_sha256(model_path)
    expected_checksum = metadata.get("artifact_sha256")
    if verify_checksum and expected_checksum and actual_checksum != expected_checksum:
        raise ValueError("Контрольная сумма модели не совпадает с метаданными.")
    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path_for_model(model_path)),
        "size_bytes": int(model_path.stat().st_size),
        "sha256": actual_checksum,
        "checksum_valid": (
            actual_checksum == expected_checksum if expected_checksum else None
        ),
        "metadata": metadata,
    }


def load_model(path=None, verify_checksum: bool = False):
    """Загружает зарегистрированный локальный артефакт модели."""
    model_path = Path(path) if path else MODELS_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            "Обученная модель не найдена. Сначала выполните обучение."
        )
    if verify_checksum:
        verify_model_artifact(model_path, verify_checksum=True)
    try:
        metadata = load_metadata(model_path)
    except FileNotFoundError:
        metadata = {}
    saved_version = metadata.get("library_versions", {}).get("scikit_learn")
    if saved_version and saved_version != sklearn.__version__:
        warnings.warn(
            "Модель сохранена с scikit-learn "
            f"{saved_version}, а сейчас используется {sklearn.__version__}. "
            "Для корректной загрузки и воспроизводимости установите совместимую версию scikit-learn из списка зависимостей проекта.",
            RuntimeWarning,
        )
    return joblib.load(model_path)


def list_saved_models(directory: str | Path = MODELS_DIR) -> list[dict[str, Any]]:
    """Возвращает список моделей с доступными метаданными."""
    folder = Path(directory)
    if not folder.exists():
        return []
    models = []
    for model_path in sorted(folder.glob("model*.joblib")):
        if model_path.name.endswith("_metadata.joblib"):
            continue
        try:
            metadata = load_metadata(model_path)
        except Exception:
            metadata = {}
        models.append(
            {
                "file_name": model_path.name,
                "path": str(model_path),
                "model_name": metadata.get("model_name", model_path.stem),
                "model_version": metadata.get("model_version"),
                "checksum": metadata.get("artifact_sha256"),
                "created_at": metadata.get("trained_at_utc"),
                "threshold": metadata.get("threshold"),
                "test_metrics": metadata.get("test_metrics", {}),
                "size_bytes": int(model_path.stat().st_size),
            }
        )
    return models
