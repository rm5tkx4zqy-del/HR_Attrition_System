from pathlib import Path

from src.database import DatabaseManager
from src.modeling import run_experiments


def test_full_training_pipeline_saves_four_models(
    tmp_path,
    sample_hr_data,
    monkeypatch,
):
    # Тестовая таблица синтетическая и используется только для проверки интеграции.
    import src.modeling as modeling

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    monkeypatch.setattr(modeling, "MODELS_DIR", models_dir)
    monkeypatch.setattr(modeling, "REPORTS_DIR", reports_dir)

    database = DatabaseManager(tmp_path / "data" / "history.sqlite3")
    result = run_experiments(
        sample_hr_data,
        tune=False,
        balance_strategy="none",
        database_manager=database,
        dataset_source="Тестовый источник HR-данных",
    )

    assert len(result["final_models"]) == 4
    assert result["test_X"].shape[0] == result["test_y"].shape[0]
    assert result["best_model_name"] in result["final_models"]
    assert (models_dir / "model.joblib").exists()
    assert all(
        (models_dir / file_name).exists()
        for file_name in ["model1.joblib", "model2.joblib", "model3.joblib", "model4.joblib"]
    )
    assert (reports_dir / "model_comparison.csv").exists()
    assert (reports_dir / "split_indices.json").exists()
    assert result["dataset_source"] == "Тестовый источник HR-данных"
    assert result["metadata"]["dataset_source"] == "Тестовый источник HR-данных"
    assert result["metadata"]["input_columns"]
    assert result["model_version"].startswith("0.3.2-")
    assert all(Path(item["path"]).exists() for item in result["model_artifacts"])
    assert all("versions" in Path(item["path"]).parts for item in result["model_artifacts"])
    assert database.dashboard_summary()["experiments"] == 4
    registered = database.list_models()
    assert len(registered) == 4
    assert registered["is_active"].sum() == 1
    experiments = database.list_experiments()
    assert experiments["selected_as_best"].sum() == 1
    best_experiment_id = int(
        experiments.loc[experiments["selected_as_best"] == 1, "id"].iloc[0]
    )
    assert not database.get_feature_importance(best_experiment_id).empty
