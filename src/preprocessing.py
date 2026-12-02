# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: единая подготовка признаков для обучения и прогнозирования.

"""Подготовка признаков для обучения и прогнозирования."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import EXCLUDED_COLUMNS, TARGET_COLUMN
from src.feature_engineering import engineer_hr_features


def prepare_training_data(data: pd.DataFrame):
    """Отделяет целевую переменную и формирует обучающие признаки."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Отсутствует целевой столбец {TARGET_COLUMN}.")
    target = data[TARGET_COLUMN].astype(str).str.strip().str.lower()
    y = target.map({"no": 0, "yes": 1})
    if y.isna().any():
        raise ValueError("Целевая переменная содержит неизвестные значения.")
    excluded = [
        column
        for column in [TARGET_COLUMN, *EXCLUDED_COLUMNS]
        if column in data.columns
    ]
    X = data.drop(columns=excluded, errors="ignore").copy()
    empty_columns = [column for column in X if X[column].isna().all()]
    constant_columns = [
        column
        for column in X
        if column not in empty_columns and X[column].nunique(dropna=False) <= 1
    ]
    additional_exclusions = sorted(set(empty_columns + constant_columns))
    X = X.drop(columns=additional_exclusions, errors="ignore")
    excluded.extend(additional_exclusions)
    if X.empty:
        raise ValueError("После исключения служебных полей не осталось признаков.")
    X = engineer_hr_features(X)
    return X, y.astype(int), sorted(set(excluded))


def prepare_prediction_features(data: pd.DataFrame, feature_columns):
    """Воспроизводит те же преобразования для нового набора записей."""
    X = data.drop(columns=[TARGET_COLUMN, *EXCLUDED_COLUMNS], errors="ignore").copy()
    X = engineer_hr_features(X)
    missing_columns = [column for column in feature_columns if column not in X.columns]
    if missing_columns:
        raise ValueError(
            "В файле отсутствуют обязательные признаки: " + ", ".join(missing_columns)
        )
    return X.loc[:, feature_columns]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Создаёт единый конвейер заполнения, масштабирования и кодирования."""
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [
        column for column in X.columns if column not in numeric_columns
    ]
    transformers = []
    if numeric_columns:
        # Числовые признаки заполняются медианой и приводятся к сопоставимому масштабу.
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        # Новые категории не вызывают ошибку благодаря handle_unknown="ignore".
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))
    if not transformers:
        raise ValueError("Не удалось определить числовые или категориальные признаки.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def describe_preprocessing_steps() -> list[dict[str, str]]:
    """Возвращает последовательность этапов подготовки данных для интерфейса."""
    return [
        {
            "Этап": "Проверка структуры",
            "Описание": "Проверяются названия столбцов, целевая переменная и пропущенные значения.",
        },
        {
            "Этап": "Исключение служебных полей",
            "Описание": "Из обучения исключаются идентификаторы, технические и выбранные чувствительные признаки.",
        },
        {
            "Этап": "Формирование признаков",
            "Описание": "Создаются относительные показатели стажа, карьерного развития и режима работы.",
        },
        {
            "Этап": "Обработка числовых данных",
            "Описание": "Пропуски заменяются медианой, затем значения масштабируются.",
        },
        {
            "Этап": "Обработка категориальных данных",
            "Описание": "Пропуски заменяются наиболее частым значением, категории кодируются One-Hot Encoding.",
        },
    ]
