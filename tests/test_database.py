import pandas as pd

from src.database import DatabaseManager


def test_database_creates_required_tables(tmp_path):
    database = DatabaseManager(tmp_path / "history.sqlite3")
    tables = database.table_names()
    assert "datasets" in tables
    assert "dataset_features" in tables
    assert "experiments" in tables
    assert "model_registry" in tables
    assert "prediction_batches" in tables
    assert "audit_log" in tables
    assert "metric_results" in tables
    assert "feature_importance" in tables
    assert "app_settings" in tables
    assert len(tables) == 10
    assert "metric_results" in tables
    assert "feature_importance" in tables
    assert "app_settings" in tables
    assert len(tables) == 10


def test_dataset_experiment_and_model_are_saved(tmp_path, sample_hr_data):
    database = DatabaseManager(tmp_path / "history.sqlite3")
    dataset_id = database.save_dataset(sample_hr_data, "sample.csv")
    experiment_id = database.save_experiment(
        dataset_id=dataset_id,
        model_name="Логистическая регрессия",
        threshold=0.4,
        parameters={"C": 1.0},
        split_sizes={"train": 36, "validation": 12, "test": 12},
        validation_metrics={"f1": 0.6, "accuracy": 0.8},
        test_metrics={"f1": 0.5, "accuracy": 0.75},
    )
    model_id = database.register_model(
        experiment_id,
        "Логистическая регрессия",
        "0.1",
        "models/model1.joblib",
        checksum="abc",
        is_active=True,
    )
    assert dataset_id > 0
    assert experiment_id > 0
    assert model_id > 0
    assert len(database.list_experiments()) == 1
    assert len(database.list_models()) == 1
    assert not database.list_dataset_features(dataset_id).empty


def test_prediction_batch_is_aggregated(tmp_path):
    database = DatabaseManager(tmp_path / "history.sqlite3")
    batch_id = database.save_prediction_batch(
        "input.csv",
        record_count=10,
        positive_predictions=3,
        mean_probability=0.25,
    )
    assert batch_id > 0
    batch = database.list_prediction_batches()
    assert batch.iloc[0]["record_count"] == 10
    assert batch.iloc[0]["positive_predictions"] == 3


def test_database_integrity_check(tmp_path):
    database = DatabaseManager(tmp_path / "history.sqlite3")
    assert database.integrity_check() == "ok"


def test_registering_new_active_model_deactivates_previous_active_model(tmp_path):
    database = DatabaseManager(tmp_path / "history.sqlite3")
    dataset_id = database.save_dataset(
        pd.DataFrame({"Attrition": ["No", "Yes"]}), "sample.csv"
    )
    first_experiment = database.save_experiment(
        dataset_id=dataset_id,
        model_name="Случайный лес",
        threshold=0.5,
        parameters={},
        split_sizes={},
        validation_metrics={"f1": 0.5},
        test_metrics={"f1": 0.5},
    )
    second_experiment = database.save_experiment(
        dataset_id=dataset_id,
        model_name="Нейронная сеть MLP",
        threshold=0.5,
        parameters={},
        split_sizes={},
        validation_metrics={"f1": 0.6},
        test_metrics={"f1": 0.6},
    )
    database.register_model(
        first_experiment, "Случайный лес", "0.3.1-a", "models/rf.joblib", is_active=True
    )
    database.register_model(
        second_experiment, "Нейронная сеть MLP", "0.3.1-b", "models/mlp.joblib", is_active=True
    )
    models = database.list_models()
    assert models["is_active"].sum() == 1
    assert models.loc[models["model_name"] == "Нейронная сеть MLP", "is_active"].iloc[0] == 1


def test_legacy_final_importance_experiment_is_merged_into_model_experiment(tmp_path, sample_hr_data):
    database = DatabaseManager(tmp_path / "history.sqlite3")
    dataset_id = database.save_dataset(sample_hr_data, "sample.csv")
    base_id = database.save_experiment(
        dataset_id=dataset_id,
        model_name="Случайный лес",
        threshold=0.5,
        parameters={},
        split_sizes={},
        validation_metrics={"f1": 0.6},
        test_metrics={"f1": 0.55},
        selected_as_best=True,
    )
    legacy_id = database.save_experiment(
        dataset_id=dataset_id,
        model_name="Случайный лес (итоговая оценка важности)",
        threshold=0.5,
        parameters={},
        split_sizes={},
        validation_metrics={"f1": 0.6},
        test_metrics={"f1": 0.55},
        selected_as_best=True,
    )
    database.save_feature_importance(
        legacy_id,
        pd.DataFrame(
            [{
                "Признак": "MonthlyIncome",
                "Среднее снижение ROC-AUC": 0.12,
                "Стандартное отклонение": 0.01,
            }]
        ),
    )

    database.initialize()

    experiments = database.list_experiments()
    assert len(experiments) == 1
    assert experiments.iloc[0]["model_name"] == "Случайный лес"
    assert int(experiments.iloc[0]["selected_as_best"]) == 1
    assert len(database.get_feature_importance(base_id)) == 1


def test_find_registered_model_id_returns_matching_model(tmp_path, sample_hr_data):
    database = DatabaseManager(tmp_path / "history.sqlite3")
    dataset_id = database.save_dataset(sample_hr_data, "sample.csv")
    experiment_id = database.save_experiment(
        dataset_id=dataset_id,
        model_name="Случайный лес",
        threshold=0.5,
        parameters={},
        split_sizes={},
        validation_metrics={"f1": 0.6},
        test_metrics={"f1": 0.55},
    )
    model_id = database.register_model(
        experiment_id,
        "Случайный лес",
        "0.3.2-test",
        "models/model2.joblib",
        is_active=True,
    )
    assert database.find_registered_model_id("Случайный лес", "0.3.2-test") == model_id
    assert database.find_registered_model_id("Случайный лес") == model_id


def test_dataframe_fingerprint_is_stable_for_equal_dataframes(sample_hr_data):
    from src.database import dataframe_fingerprint

    assert dataframe_fingerprint(sample_hr_data) == dataframe_fingerprint(sample_hr_data.copy())
    changed = sample_hr_data.copy()
    changed.iloc[0, 0] = str(changed.iloc[0, 0]) + "_changed"
    assert dataframe_fingerprint(sample_hr_data) != dataframe_fingerprint(changed)


def test_find_registered_model_id_falls_back_to_latest_version(tmp_path, sample_hr_data):
    database = DatabaseManager(tmp_path / "history.sqlite3")
    dataset_id = database.save_dataset(sample_hr_data, "sample.csv")
    experiment_id = database.save_experiment(
        dataset_id=dataset_id,
        model_name="Случайный лес",
        threshold=0.5,
        parameters={},
        split_sizes={},
        validation_metrics={"f1": 0.6},
        test_metrics={"f1": 0.55},
    )
    model_id = database.register_model(
        experiment_id,
        "Случайный лес",
        "0.3.1-previous-run",
        "models/model2.joblib",
        is_active=True,
    )
    assert database.find_registered_model_id(
        "Случайный лес", "0.3.0-pretrained"
    ) == model_id
