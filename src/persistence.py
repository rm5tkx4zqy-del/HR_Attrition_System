import json
from pathlib import Path

import joblib

from src.config import MODELS_DIR


def save_bundle(model, metadata, path=None) -> Path:
    model_path = Path(path) if path else MODELS_DIR / "model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    metadata_path = model_path.with_name("model_metadata.json")
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    return model_path


def load_model(path=None):
    model_path = Path(path) if path else MODELS_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Обученная модель не найдена. Сначала выполните обучение.")
    return joblib.load(model_path)


def load_metadata(path=None):
    model_path = Path(path) if path else MODELS_DIR / "model.joblib"
    metadata_path = model_path.with_name("model_metadata.json")
    if not metadata_path.exists():
        raise FileNotFoundError("Не найден файл метаданных обученной модели.")
    with metadata_path.open("r", encoding="utf-8") as file:
        return json.load(file)
