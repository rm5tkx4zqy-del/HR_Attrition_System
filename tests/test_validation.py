import pandas as pd

from src.validation import (
    compare_feature_schema,
    validate_file_upload,
    validate_model_metadata,
    validate_prediction_input,
    validate_training_input,
)
from src.preprocessing import prepare_training_data


def test_training_validation_accepts_valid_data(sample_hr_data):
    result = validate_training_input(sample_hr_data)
    assert result["valid"] is True


def test_training_validation_detects_missing_target():
    result = validate_training_input(pd.DataFrame({"A": [1, 2, 3]}))
    assert result["valid"] is False


def test_feature_schema_reports_missing_and_extra():
    result = compare_feature_schema(["A", "B"], ["A", "C"])
    assert result["compatible"] is False
    assert result["missing"] == ["B"]
    assert result["additional"] == ["C"]


def test_file_validation_checks_extension_and_size():
    issues = validate_file_upload("data.exe", 100, {".csv"}, 5)
    assert any("расширение" in item.lower() for item in issues)


def test_model_metadata_validation_checks_required_fields():
    issues = validate_model_metadata({"threshold": 1.5})
    assert issues


def test_prediction_validation_accepts_raw_hr_columns(sample_hr_data):
    features, _, excluded = prepare_training_data(sample_hr_data)
    raw_input = sample_hr_data.drop(columns=excluded, errors="ignore").drop(
        columns=["Attrition"], errors="ignore"
    )
    result = validate_prediction_input(raw_input, features.columns)
    assert result["valid"] is True
    assert result["present_count"] == len(raw_input.columns)
    assert result["extra_columns"] == []


def test_prediction_validation_rejects_missing_raw_source_for_engineered_feature(
    sample_hr_data,
):
    features, _, excluded = prepare_training_data(sample_hr_data)
    raw_input = sample_hr_data.drop(columns=excluded, errors="ignore").drop(
        columns=["Attrition", "YearsAtCompany"], errors="ignore"
    )
    result = validate_prediction_input(raw_input, features.columns)
    assert result["valid"] is False
    assert any("YearsAtCompany" in issue for issue in result["issues"])
