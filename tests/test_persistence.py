from pathlib import Path

from src.persistence import list_saved_models, verify_model_artifact


def test_project_contains_five_saved_baseline_models():
    project_root = Path(__file__).resolve().parents[1]
    models_dir = project_root / "models"
    saved_models = list_saved_models(models_dir)

    expected = {
        "model.joblib",
        "model1.joblib",
        "model2.joblib",
        "model3.joblib",
        "model4.joblib",
    }
    assert expected.issubset({item["file_name"] for item in saved_models})


def test_saved_model_metadata_and_checksums_are_valid():
    project_root = Path(__file__).resolve().parents[1]
    models_dir = project_root / "models"

    for model_name in [
        "model.joblib",
        "model1.joblib",
        "model2.joblib",
        "model3.joblib",
        "model4.joblib",
    ]:
        result = verify_model_artifact(models_dir / model_name, verify_checksum=True)
        metadata = result["metadata"]
        assert result["checksum_valid"] is True
        assert metadata["target_column"] == "Attrition"
        assert metadata["feature_columns"]
        assert metadata["input_columns"]
        assert metadata["model_name"]


def test_saved_evaluation_is_restored_for_bundled_dataset():
    import warnings

    import pandas as pd

    from src.config import DATASET_PATH
    from src.saved_evaluation import restore_saved_evaluation

    data = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        restored = restore_saved_evaluation(data)

    assert restored is not None
    assert restored["is_saved_evaluation"] is True
    assert restored["best_model_name"] == "Случайный лес"
    assert len(restored["test_y"]) == 294
    assert abs(restored["best_metrics"]["accuracy"] - 0.8129251700680272) < 1e-9
    assert not restored["feature_importance"].empty
    assert not restored["threshold_results"].empty


def test_primary_model_alias_matches_registered_random_forest_artifact():
    from pathlib import Path
    from src.persistence import list_saved_models

    models_dir = Path(__file__).resolve().parents[1] / "models"
    saved = {item["file_name"]: item for item in list_saved_models(models_dir)}
    assert saved["model.joblib"]["checksum"] == saved["model2.joblib"]["checksum"]
    assert saved["model.joblib"]["model_version"] == "0.3.1-20261201T214603147978Z"
