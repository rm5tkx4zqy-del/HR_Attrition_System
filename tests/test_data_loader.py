from io import StringIO

from src.data_loader import load_dataset


def test_csv_text_loads():
    csv_text = (
        "Attrition,Department,MonthlyIncome\n"
        "Yes,Sales,2000\n"
        "No,Research,3000\n"
        "No,Sales,4000\n"
    )
    data = load_dataset(StringIO(csv_text))
    assert len(data) == 3
    assert "Attrition" in data.columns
