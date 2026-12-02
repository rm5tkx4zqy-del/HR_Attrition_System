import pandas as pd

from src.eda import (
    build_eda_package,
    missing_values_report,
    numeric_descriptive_statistics,
    outlier_report_iqr,
    target_distribution,
)


def test_target_distribution_sums_to_one_hundred(sample_hr_data):
    report = target_distribution(sample_hr_data)
    assert round(report["Доля, %"].sum(), 2) == 100.0


def test_missing_values_report_detects_nulls():
    data = pd.DataFrame({"A": [1, None, 3], "B": ["x", "y", "z"]})
    report = missing_values_report(data)
    row = report.loc[report["Столбец"] == "A"].iloc[0]
    assert row["Количество пропусков"] == 1


def test_numeric_statistics_have_expected_fields(sample_hr_data):
    report = numeric_descriptive_statistics(sample_hr_data)
    assert "Среднее" in report.columns
    assert "Медиана" in report.columns


def test_iqr_report_returns_numeric_columns(sample_hr_data):
    report = outlier_report_iqr(sample_hr_data)
    assert "Признак" in report.columns


def test_eda_package_contains_all_sections(sample_hr_data):
    result = build_eda_package(sample_hr_data)
    assert "target_distribution" in result
    assert "correlations" in result
    assert "categorical_target_rates" in result
