"""Тестовые фикстуры. Синтетические записи используются только для модульных тестов."""

import pandas as pd
import pytest


@pytest.fixture
def sample_hr_data():
    """Возвращает небольшой детерминированный набор для проверки функций."""
    rows = []
    for index in range(60):
        positive = index % 3 == 0
        rows.append(
            {
                "Attrition": "Yes" if positive else "No",
                "Department": ["Sales", "Research & Development", "Human Resources"][index % 3],
                "BusinessTravel": (
                    "Travel_Frequently" if index % 4 == 0 else "Travel_Rarely"
                ),
                "MonthlyIncome": 2100 + (index % 12) * 420,
                "JobLevel": 1 + (index % 5),
                "YearsAtCompany": 1 + (index % 15),
                "TotalWorkingYears": 2 + (index % 25),
                "YearsInCurrentRole": index % 7,
                "YearsWithCurrManager": index % 8,
                "YearsSinceLastPromotion": index % 6,
                "NumCompaniesWorked": index % 6,
                "OverTime": "Yes" if index % 2 else "No",
                "Age": 22 + index % 35,
                "Gender": "Female" if index % 2 else "Male",
                "MaritalStatus": ["Single", "Married", "Divorced"][index % 3],
                "EmployeeNumber": index + 1,
            }
        )
    return pd.DataFrame(rows)
