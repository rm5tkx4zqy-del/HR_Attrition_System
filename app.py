# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Интерфейс системы анализа HR-данных, обучения моделей и проверки прогнозов.

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from src.config import (
    DATASET_PATH,
    DATASET_URL,
    MODELS_DIR,
    PROJECT_VERSION,
    REPORTS_DIR,
)
from src.data_loader import (
    load_default_dataset,
    load_uploaded_dataset,
    save_dataset_copy,
)
from src.database import DatabaseManager
from src.eda import (
    build_eda_package,
    create_dataset_profile,
    target_distribution,
)
from src.evaluation import (
    calibration_curve_table,
    confusion_details,
    learning_curve_table,
    model_error_examples,
    precision_recall_curve_table,
    repeated_cross_validation,
    roc_curve_table,
    summarize_cross_validation,
)
from src.feature_engineering import (
    feature_engineering_description,
    summarize_engineered_features,
)
from src.inference import predict_dataframe, prediction_summary
from src.modeling import run_experiments
from src.persistence import (
    list_saved_models,
    load_metadata,
    load_model,
    verify_model_artifact,
)
from src.reporting import (
    build_experiment_markdown,
    create_prediction_summary,
    export_data_quality_excel,
    export_experiment_excel,
    export_predictions_excel,
)
from src.saved_evaluation import restore_saved_evaluation
from src.preprocessing import prepare_training_data
from src.validation import (
    expected_ibm_ranges,
    validate_file_upload,
    validate_training_input,
    validate_prediction_input,
    validate_numeric_ranges,
    file_sha256,
)


st.set_page_config(
    page_title="HR Attrition System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def initialise_session_state() -> None:
    """Создаёт начальные переменные состояния интерфейса."""
    defaults = {
        "dataset": None,
        "dataset_signature": None,
        "dataset_source": None,
        "experiment": None,
        "prediction_result": None,
        "prediction_summary": None,
        "prediction_batch_signature": None,
        "cross_validation": None,
        "learning_curve": None,
        "quality_reports": None,
        "last_uploaded_digest": None,
        "last_upload_error": None,
        "initial_dataset_attempted": False,
        "initial_dataset_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def dataset_signature(data: pd.DataFrame) -> str:
    """Создаёт короткий идентификатор загруженной таблицы."""
    hashed = pd.util.hash_pandas_object(data, index=True).values.tobytes()
    import hashlib
    return hashlib.sha256(hashed).hexdigest()


def set_dataset(data: pd.DataFrame, source: str) -> None:
    """Обновляет данные в интерфейсе и сбрасывает устаревшие результаты."""
    signature = dataset_signature(data)
    if signature != st.session_state.dataset_signature:
        st.session_state.dataset = data.copy()
        st.session_state.dataset_signature = signature
        st.session_state.dataset_source = source
        st.session_state.experiment = None
        st.session_state.prediction_result = None
        st.session_state.prediction_summary = None
        st.session_state.prediction_batch_signature = None
        st.session_state.cross_validation = None
        st.session_state.learning_curve = None
        st.session_state.quality_reports = None
    else:
        # Одинаковый набор мог быть загружен из другого источника;
        # обновляем источник, не сбрасывая уже рассчитанные результаты.
        st.session_state.dataset_source = source


def show_dataframe(data: pd.DataFrame, height: int = 320) -> None:
    """Показывает таблицу с едиными настройками отображения."""
    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True,
        height=height,
    )


FEATURE_LABELS = {
    "Age": "Возраст",
    "Attrition": "Факт ухода",
    "BusinessTravel": "Командировки",
    "DailyRate": "Дневная ставка",
    "Department": "Подразделение",
    "DistanceFromHome": "Расстояние до работы",
    "Education": "Уровень образования",
    "EducationField": "Область образования",
    "EmployeeCount": "Количество сотрудников",
    "EmployeeNumber": "Идентификатор сотрудника",
    "EnvironmentSatisfaction": "Удовлетворённость рабочей средой",
    "Gender": "Пол",
    "HourlyRate": "Почасовая ставка",
    "JobInvolvement": "Вовлечённость в работу",
    "JobLevel": "Уровень должности",
    "JobRole": "Должность",
    "JobSatisfaction": "Удовлетворённость работой",
    "MaritalStatus": "Семейное положение",
    "MonthlyIncome": "Месячный доход",
    "MonthlyRate": "Месячная ставка",
    "NumCompaniesWorked": "Количество предыдущих работодателей",
    "Over18": "Возраст старше 18 лет",
    "OverTime": "Сверхурочная работа",
    "PercentSalaryHike": "Повышение зарплаты, %",
    "PerformanceRating": "Оценка результативности",
    "RelationshipSatisfaction": "Удовлетворённость отношениями",
    "StandardHours": "Стандартные часы",
    "StockOptionLevel": "Уровень опционов",
    "TotalWorkingYears": "Общий стаж, лет",
    "TrainingTimesLastYear": "Обучение за последний год",
    "WorkLifeBalance": "Баланс работы и личной жизни",
    "YearsAtCompany": "Стаж в компании, лет",
    "YearsInCurrentRole": "Стаж в текущей должности, лет",
    "YearsSinceLastPromotion": "Лет после повышения",
    "YearsWithCurrManager": "Стаж с текущим руководителем, лет",
}

CATEGORY_LABELS = {
    "Attrition": {"Yes": "Да", "No": "Нет"},
    "BusinessTravel": {
        "Travel_Rarely": "Редко",
        "Travel_Frequently": "Часто",
        "Non-Travel": "Без командировок",
    },
    "Department": {
        "Sales": "Продажи",
        "Research & Development": "Исследования и разработки",
        "Human Resources": "Управление персоналом",
    },
    "EducationField": {
        "Life Sciences": "Естественные науки",
        "Medical": "Медицина",
        "Marketing": "Маркетинг",
        "Technical Degree": "Техническое образование",
        "Human Resources": "Управление персоналом",
        "Other": "Другое",
    },
    "JobRole": {
        "Sales Executive": "Менеджер по продажам",
        "Research Scientist": "Научный сотрудник",
        "Laboratory Technician": "Лаборант",
        "Manufacturing Director": "Руководитель производства",
        "Healthcare Representative": "Представитель здравоохранения",
        "Manager": "Руководитель",
        "Sales Representative": "Торговый представитель",
        "Research Director": "Руководитель исследований",
        "Human Resources": "Специалист по персоналу",
    },
    "OverTime": {"Yes": "Да", "No": "Нет"},
}



def feature_label(value: object) -> str:
    """Возвращает русское название исходного HR-признака."""
    text = str(value)
    return FEATURE_LABELS.get(text, text)


def category_label(column: str, value: object) -> object:
    """Переводит известные категории исходного набора, не меняя данные модели."""
    if pd.isna(value):
        return "Не указано"
    text = str(value)
    return CATEGORY_LABELS.get(column, {}).get(text, value)


def localize_feature_frame(data: pd.DataFrame, translate_values: bool = False) -> pd.DataFrame:
    """Создаёт русскоязычную копию таблицы для показа в интерфейсе."""
    result = data.copy()
    original_columns = list(result.columns)
    if translate_values:
        for column in original_columns:
            if column in CATEGORY_LABELS:
                result[column] = result[column].map(
                    lambda value, source_column=column: category_label(source_column, value)
                )
    result.columns = [feature_label(column) for column in original_columns]
    return result


def localize_eda_table(data: pd.DataFrame) -> pd.DataFrame:
    """Переводит названия признаков и классов в аналитических таблицах."""
    result = data.copy()
    for column in ["Признак", "Столбец", "Признак 1", "Признак 2"]:
        if column in result.columns:
            result[column] = result[column].map(feature_label)
    rename = {
        "Среднее для Attrition=Yes": "Среднее для класса «Да»",
        "Среднее для Attrition=No": "Среднее для класса «Нет»",
        "Медиана для Attrition=Yes": "Медиана для класса «Да»",
        "Медиана для Attrition=No": "Медиана для класса «Нет»",
    }
    result = result.rename(columns=rename)
    if "Асимметрия" in result.columns:
        result["Асимметрия"] = result["Асимметрия"].where(
            result["Асимметрия"].notna(), "—"
        )
    return result


def format_history_dates(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Приводит даты в таблицах истории к единому формату."""
    result = data.copy()
    for column in columns:
        if column in result.columns:
            parsed = pd.to_datetime(result[column], errors="coerce", utc=True)
            result[column] = parsed.dt.tz_convert(None).dt.strftime("%d.%m.%Y %H:%M")
            result[column] = result[column].fillna("—")
    return result


def localize_model_comparison(data: pd.DataFrame) -> pd.DataFrame:
    """Подготавливает таблицу сравнения алгоритмов для русскоязычного интерфейса."""
    rename = {
        "Accuracy (валидация)": "Accuracy — валидация",
        "Precision (валидация)": "Precision — валидация",
        "Recall (валидация)": "Recall — валидация",
        "F1 (валидация)": "F1-score — валидация",
        "ROC-AUC (валидация)": "ROC-AUC — валидация",
        "PR-AUC (валидация)": "PR-AUC — валидация",
        "Accuracy (тест)": "Accuracy — тест",
        "Precision (тест)": "Precision — тест",
        "Recall (тест)": "Recall — тест",
        "F1 (тест)": "F1-score — тест",
        "ROC-AUC (тест)": "ROC-AUC — тест",
        "PR-AUC (тест)": "PR-AUC — тест",
        "Balanced Accuracy (тест)": "Сбалансированная точность — тест",
        "Время обучения, с": "Время обучения, с",
    }
    return data.rename(columns=rename)


def show_dataset_header(data: pd.DataFrame) -> None:
    """Выводит краткую сводку о загруженном наборе."""
    profile = create_dataset_profile(data)
    first, second, third, fourth = st.columns(4)
    first.metric("Записей", f"{profile.rows:,}".replace(",", " "))
    second.metric("Столбцов", profile.columns)
    third.metric("Пропущенных значений", profile.missing_cells)
    fourth.metric("Дубликатов", profile.duplicate_rows)


def show_ethical_notice() -> None:
    """Размещает предупреждение об ограничениях прогнозирования."""
    st.warning(
        "Система предназначена для исследовательского анализа открытых HR-данных. "
        "Прогноз отражает статистическую оценку модели и не подтверждает намерения "
        "конкретного сотрудника. Его нельзя использовать как самостоятельное основание "
        "для увольнения, отказа в продвижении или другого неблагоприятного кадрового решения."
    )


def build_sidebar(database: DatabaseManager) -> None:
    """Обрабатывает загрузку, сохранение и выбор источника данных."""
    with st.sidebar:
        st.header("Источник данных")
        uploaded = st.file_uploader(
            "Выбрать CSV-файл",
            type=["csv"],
            key="training_dataset_upload",
            help="Для обучения требуется столбец Attrition со значениями Yes и No. Максимальный размер — 50 МБ.",
        )
        if uploaded is None:
            st.session_state.last_uploaded_digest = None
            st.session_state.last_upload_error = None
        else:
            import hashlib
            upload_digest = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if upload_digest != st.session_state.get("last_uploaded_digest"):
                st.session_state.last_uploaded_digest = upload_digest
                st.session_state.last_upload_error = None
                file_issues = validate_file_upload(
                    uploaded.name,
                    uploaded.size,
                    allowed_extensions={".csv"},
                    maximum_size_mb=50,
                )
                if file_issues:
                    st.session_state.last_upload_error = "\n".join(file_issues)
                else:
                    try:
                        uploaded_data = load_uploaded_dataset(uploaded)
                        set_dataset(uploaded_data, f"Локальный файл: {uploaded.name}")
                        st.success("Файл проверен и загружен.")
                    except Exception as error:
                        st.session_state.last_upload_error = f"Не удалось загрузить CSV: {error}"
            if st.session_state.get("last_upload_error"):
                st.error(st.session_state.last_upload_error)
        if st.button(
            "Загрузить стандартный набор IBM HR Analytics",
            use_container_width=True,
            type="primary",
        ):
            try:
                with st.spinner("Загрузка открытого набора данных..."):
                    data = load_default_dataset(save_local_copy=True)
                    set_dataset(data, "IBM HR Analytics, открытый источник")
                st.success("Стандартный набор данных загружен.")
            except Exception as error:
                st.error(f"Не удалось загрузить стандартный набор: {error}")
        data = st.session_state.dataset
        if data is not None:
            st.divider()
            st.caption("Текущий источник")
            st.write(st.session_state.dataset_source or "Не указан")
            st.caption(
                f"{len(data):,} записей · {len(data.columns)} столбцов".replace(",", " ")
            )
            if st.button("Сохранить копию данных", use_container_width=True):
                try:
                    if "IBM HR Analytics" in str(st.session_state.dataset_source):
                        path = save_dataset_copy(data, DATASET_PATH)
                    else:
                        upload_dir = Path("data/processed/uploads")
                        upload_dir.mkdir(parents=True, exist_ok=True)
                        path = save_dataset_copy(
                            data,
                            upload_dir / f"training_{st.session_state.dataset_signature[:12]}.csv",
                        )
                    database.log_event(
                        "dataset_saved",
                        {"file_name": path.name, "source": st.session_state.dataset_source},
                    )
                    st.success(f"Копия сохранена: {path.name}")
                except Exception as error:
                    st.error(f"Не удалось сохранить данные: {error}")
        if st.session_state.get("bundled_model_registration_error"):
            st.warning(
                "Не удалось автоматически зарегистрировать сохранённые модели. "
                "Прогнозирование остаётся доступным."
            )
        st.divider()
        st.caption(f"Версия приложения: {PROJECT_VERSION}")


def load_initial_dataset() -> None:
    """Автоматически загружает включённый в проект открытый набор при первом запуске."""
    if st.session_state.dataset is not None:
        return
    if st.session_state.get("initial_dataset_attempted", False):
        return
    st.session_state.initial_dataset_attempted = True
    try:
        data = load_default_dataset(save_local_copy=True)
        set_dataset(data, "IBM HR Analytics, открытый источник")
    except Exception as error:
        st.session_state.initial_dataset_error = str(error)


def register_bundled_models(database: DatabaseManager, data: pd.DataFrame | None) -> None:
    """Добавляет включённые в поставку модели в реестр при первом запуске."""
    if data is None or database.get_setting("bundled_models_registered", False):
        return
    if not database.list_models().empty or not database.list_experiments().empty:
        database.set_setting("bundled_models_registered", True)
        return
    try:
        bundled_models = [
            item for item in list_saved_models()
            if item["file_name"] in {"model1.joblib", "model2.joblib", "model3.joblib", "model4.joblib"}
        ]
        if len(bundled_models) != 4:
            return
        best_metadata = load_metadata(MODELS_DIR / "model.joblib")
        best_model_name = best_metadata.get("model_name")
        dataset_id = database.save_dataset(
            data,
            "IBM HR Analytics, открытый источник",
        )
        importance_path = REPORTS_DIR / "feature_importance.csv"
        feature_importance = (
            pd.read_csv(importance_path, encoding="utf-8-sig")
            if importance_path.is_file()
            else pd.DataFrame()
        )
        for item in bundled_models:
            model_path = Path(item["path"])
            metadata = load_metadata(model_path)
            verify_model_artifact(model_path, verify_checksum=True)
            model_name = str(metadata.get("model_name", item["model_name"]))
            version = str(metadata.get("model_version") or "0.3.0-pretrained")
            is_best = model_name == best_model_name
            experiment_id = database.save_experiment(
                dataset_id=dataset_id,
                model_name=model_name,
                threshold=float(metadata.get("threshold", 0.5)),
                parameters=metadata.get("parameters", metadata.get("selected_parameters", {})),
                split_sizes=metadata.get("split_sizes", {}),
                validation_metrics=metadata.get("validation_metrics", {}),
                test_metrics=metadata.get("test_metrics", {}),
                training_seconds=metadata.get("training_seconds"),
                selected_as_best=is_best,
            )
            if is_best and not feature_importance.empty:
                database.save_feature_importance(experiment_id, feature_importance)
            database.register_model(
                experiment_id=experiment_id,
                model_name=model_name,
                version=version,
                artifact_path=f"models/{model_path.name}",
                checksum=file_sha256(model_path),
                is_active=is_best,
            )
        database.set_setting("bundled_models_registered", True)
    except Exception as error:
        # Регистрация не блокирует запуск анализа и прогнозирования.
        st.session_state.bundled_model_registration_error = str(error)
        return


def render_overview(data: pd.DataFrame | None) -> None:
    """Отображает основные характеристики загруженного набора данных."""
    st.header("Обзор данных")
    if data is None:
        st.info("Загрузите стандартный набор IBM HR Analytics или выберите локальный CSV-файл.")
        if st.session_state.get("initial_dataset_error"):
            st.warning(
                "Стандартный набор пока недоступен. Проверьте подключение к интернету "
                "или выберите CSV-файл с компьютера."
            )
        st.markdown(
            "Система анализирует характеристики занятости и целевой признак Attrition. "
            "Открытый набор используется для учебно-исследовательской проверки методов "
            "машинного обучения и не представляет кадровую статистику конкретной организации."
        )
        st.link_button("Открыть источник набора данных", DATASET_URL)
        return

    show_dataset_header(data)
    positive_share = (
        data["Attrition"].astype(str).str.strip().str.lower().eq("yes").mean() * 100
    )
    left, right = st.columns([1.2, 1])
    with left:
        distribution = target_distribution(data)
        distribution["Класс"] = distribution["Класс"].map(
            {"Yes": "Да", "No": "Нет"}
        ).fillna(distribution["Класс"])
        chart = px.bar(
            distribution,
            x="Класс",
            y="Количество",
            text="Количество",
            color="Класс",
            title="Распределение целевого класса",
            labels={"Класс": "Класс", "Количество": "Количество записей"},
        )
        chart.update_layout(showlegend=False)
        st.plotly_chart(chart, use_container_width=True)
    with right:
        st.metric("Доля класса «Да»", f"{positive_share:.2f}%")
        st.metric("Доля класса «Нет»", f"{100 - positive_share:.2f}%")
        st.caption(
            "Показатели отражают распределение классов в исходном наборе данных. "
            "При обучении дисбаланс учитывается отдельно."
        )

    st.subheader("Первые записи")
    show_dataframe(localize_feature_frame(data.head(15), translate_values=True))
    st.subheader("Распределение числовых показателей")
    numeric_columns = data.select_dtypes(include=["number"]).columns.tolist()
    preferred = [
        column for column in ["MonthlyIncome", "YearsAtCompany", "TotalWorkingYears"]
        if column in numeric_columns
    ]
    if not numeric_columns:
        st.info("В загруженном наборе нет числовых признаков для построения распределений.")
    else:
        selected_column = st.selectbox(
            "Числовой показатель",
            options=preferred or numeric_columns,
            format_func=feature_label,
        )
        chart_data = data.copy()
        chart_data["Класс"] = chart_data["Attrition"].map(
            lambda value: category_label("Attrition", value)
        )
        histogram = px.histogram(
            chart_data,
            x=selected_column,
            color="Класс",
            marginal="box",
            title=f"Распределение показателя «{feature_label(selected_column)}»",
            barmode="overlay",
            opacity=0.75,
            labels={selected_column: feature_label(selected_column), "Класс": "Класс"},
        )
        st.plotly_chart(histogram, use_container_width=True)


def render_data_quality(data: pd.DataFrame | None) -> None:
    """Показывает результаты проверки качества и подготовки данных."""
    st.header("Качество данных и разведочный анализ")
    if data is None:
        st.info("Сначала загрузите набор данных.")
        return

    reports = build_eda_package(data)
    st.session_state.quality_reports = reports

    st.subheader("Пропущенные значения")
    missing = reports["missing_values"]
    missing_rows = missing[missing["Количество пропусков"] > 0]
    if missing_rows.empty:
        st.success("Пропущенные значения не обнаружены.")
    else:
        show_dataframe(localize_eda_table(missing_rows))

    st.subheader("Полные дубликаты")
    duplicate_info = reports["duplicates"]
    if duplicate_info["duplicate_rows"] == 0:
        st.success("Полные дубликаты не обнаружены.")
    else:
        st.write(
            f"Найдено {duplicate_info['duplicate_rows']} полных дубликатов "
            f"({duplicate_info['duplicate_share_percent']:.2f}% набора)."
        )

    st.subheader("Описательная статистика")
    numeric_statistics = reports["numeric_statistics"]
    if numeric_statistics.empty:
        st.info("Числовые признаки не обнаружены.")
    else:
        show_dataframe(localize_eda_table(numeric_statistics))
    with st.expander("Статистика категориальных признаков"):
        categorical = reports["categorical_statistics"].copy()
        if categorical.empty:
            st.info("Категориальные признаки не обнаружены.")
        else:
            for index, row in categorical.iterrows():
                source_column = str(row["Признак"])
                if "Наиболее частое значение" in categorical.columns:
                    categorical.at[index, "Наиболее частое значение"] = category_label(
                        source_column, row["Наиболее частое значение"]
                    )
                if "Первые категории" in categorical.columns:
                    values = [
                        value.strip()
                        for value in str(row["Первые категории"]).split(",")
                    ]
                    categorical.at[index, "Первые категории"] = ", ".join(
                        str(category_label(source_column, value)) for value in values
                    )
            show_dataframe(localize_eda_table(categorical))

    st.subheader("Потенциальные выбросы")
    outliers = reports["outliers"]
    if outliers.empty:
        st.info("Числовые признаки для проверки выбросов не обнаружены.")
    else:
        show_dataframe(localize_eda_table(outliers))
        st.caption(
            "Метод межквартильного размаха отмечает потенциальные выбросы. "
            "Отклонение от диапазона само по себе не означает ошибку и не является "
            "основанием автоматически удалять запись."
        )

    st.subheader("Корреляции числовых признаков")
    correlations = reports["correlations"]
    numeric_data = data.select_dtypes(include=["number", "bool"])
    if numeric_data.shape[1] >= 2 and not correlations.empty:
        correlation_matrix = numeric_data.corr(method="spearman")
        correlation_matrix.columns = [feature_label(column) for column in correlation_matrix.columns]
        correlation_matrix.index = [feature_label(index) for index in correlation_matrix.index]
        heatmap = px.imshow(
            correlation_matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Матрица корреляций Спирмена",
        )
        st.plotly_chart(heatmap, use_container_width=True)
        show_dataframe(localize_eda_table(correlations))
    else:
        st.info("Для построения корреляционной матрицы недостаточно числовых признаков.")

    st.subheader("Сравнение числовых признаков по целевому классу")
    numeric_comparison = reports["numeric_target_comparison"]
    if numeric_comparison.empty:
        st.info("Для сравнения классов нет числовых признаков.")
    else:
        show_dataframe(localize_eda_table(numeric_comparison))

    st.subheader("Контроль диапазонов значений")
    range_report = validate_numeric_ranges(data, expected_ibm_ranges())
    range_issues = range_report[range_report["Количество вне диапазона"] > 0]
    if range_report.empty:
        st.info("Для этого набора не заданы контрольные диапазоны числовых признаков.")
    elif range_issues.empty:
        st.success("Нарушений проверяемых диапазонов значений не обнаружено.")
    else:
        show_dataframe(localize_eda_table(range_issues))

    st.subheader("Производные признаки")
    from src.feature_engineering import engineer_hr_features
    engineered = summarize_engineered_features(
        engineer_hr_features(data.drop(columns=["Attrition"], errors="ignore"))
    )
    if engineered.empty:
        st.info("Для текущего набора не удалось сформировать производные признаки.")
    else:
        show_dataframe(engineered)
    with st.expander("Описание расчёта производных признаков"):
        show_dataframe(feature_engineering_description())

    excel = export_data_quality_excel(
        {
            "Профиль": asdict(reports["profile"]),
            "Пропуски": reports["missing_values"],
            "Дубликаты": reports["duplicates"],
            "Целевая переменная": reports["target_distribution"],
            "Числовая статистика": reports["numeric_statistics"],
            "Категориальная статистика": reports["categorical_statistics"],
            "Потенциальные выбросы": reports["outliers"],
            "Корреляции": reports["correlations"],
            "Сравнение классов": reports["numeric_target_comparison"],
            "Производные признаки": engineered,
        }
    )
    st.download_button(
        "Скачать результаты анализа в Excel",
        data=excel,
        file_name="hr_data_quality_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def render_training(data: pd.DataFrame | None) -> None:
    """Запускает обучение, подбор параметров и сравнение моделей."""
    st.header("Обучение моделей")
    if data is None:
        st.info("Для обучения сначала загрузите набор данных.")
        return

    validation = validate_training_input(data)
    if validation["valid"]:
        st.success("Структура данных прошла первичную проверку.")
    else:
        st.error("\n".join(validation["issues"]))
        return

    st.write(
        "Данные разделяются на обучающую, валидационную и тестовую выборки. "
        "Подбор параметров и выбор порога выполняются без использования тестовой части."
    )
    with st.expander("Параметры эксперимента", expanded=True):
        tuning_enabled = st.checkbox(
            "Выполнить подбор гиперпараметров",
            value=True,
            help="Используется RandomizedSearchCV с кросс-валидацией на обучающей выборке.",
        )
        col_one, col_two, col_three = st.columns(3)
        tuning_iterations = col_one.slider(
            "Количество проверяемых комбинаций",
            min_value=2,
            max_value=15,
            value=6,
            disabled=not tuning_enabled,
        )
        cv_folds = col_two.selectbox(
            "Количество фолдов",
            options=[3, 4, 5],
            index=0,
            disabled=not tuning_enabled,
        )
        scoring_labels = {
            "f1": "F1-score",
            "roc_auc": "ROC-AUC",
            "balanced_accuracy": "Сбалансированная точность",
            "recall": "Полнота (Recall)",
        }
        scoring = col_three.selectbox(
            "Метрика подбора",
            options=list(scoring_labels),
            index=0,
            format_func=lambda value: scoring_labels[value],
            disabled=not tuning_enabled,
        )
        balance_strategy = st.selectbox(
            "Способ обработки дисбаланса классов",
            options=["none", "random_oversampling", "random_undersampling"],
            format_func=lambda value: {
                "none": "Без дополнительной балансировки",
                "random_oversampling": "Увеличение меньшего класса",
                "random_undersampling": "Уменьшение большего класса",
            }[value],
        )
        st.caption(
            "Балансировка применяется только к обучающей части. "
            "Валидационная и тестовая выборки сохраняют исходное распределение классов."
        )

    if st.button(
        "Запустить обучение и сравнение",
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner("Выполняется обучение и оценка четырёх моделей..."):
                experiment = run_experiments(
                    data,
                    tune=tuning_enabled,
                    tuning_iterations=tuning_iterations,
                    cv_folds=cv_folds,
                    scoring=scoring,
                    balance_strategy=balance_strategy,
                    dataset_source=st.session_state.dataset_source,
                )
            st.session_state.experiment = experiment
            st.session_state.cross_validation = None
            st.session_state.learning_curve = None
            st.success("Обучение завершено. Модели и результаты сохранены.")
        except Exception as error:
            st.error(f"Не удалось выполнить эксперимент: {error}")

    experiment = st.session_state.experiment
    if experiment is None:
        st.info(
            "Сохранённые модели доступны для прогнозирования. Чтобы получить новый "
            "эксперимент и обновить их параметры, запустите обучение выше."
        )
        return

    st.subheader("Результат обучения")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Выбранный алгоритм", experiment["best_model_name"])
    metric_columns[1].metric("Порог классификации", f"{experiment['best_threshold']:.3f}")
    metric_columns[2].metric(
        "Accuracy на тесте", f"{experiment['best_metrics']['accuracy']:.3f}"
    )
    metric_columns[3].metric(
        "F1-score на тесте", f"{experiment['best_metrics']['f1']:.3f}"
    )

    st.subheader("Сравнение алгоритмов")
    show_dataframe(localize_model_comparison(experiment["results"]).round(4))
    if not experiment["tuning_summary"].empty:
        st.subheader("Результаты подбора гиперпараметров")
        tuning = experiment["tuning_summary"].rename(
            columns={
                "Лучшая оценка CV": "Лучшая оценка кросс-валидации",
                "Параметры": "Выбранные параметры",
                "Время подбора, с": "Время подбора, с",
                "Количество проверенных комбинаций": "Проверено комбинаций",
            }
        )
        show_dataframe(tuning.round(4))

    st.subheader("Сохранённые модели")
    artifact_rows = [
        {
            "Алгоритм": item["model_name"],
            "Версия": item["version"],
            "Файл модели": Path(item["path"]).name,
            "Состояние": "Сохранена",
        }
        for item in experiment["model_artifacts"]
    ]
    show_dataframe(pd.DataFrame(artifact_rows))
    st.info(
        "Тестовая выборка использовалась только для итоговой оценки. "
        "Выбор лучшего алгоритма выполнялся по F1-score на валидационной выборке."
    )


def render_model_evaluation(data: pd.DataFrame | None) -> None:
    """Отображает метрики, кривые и анализ ошибок лучшей модели."""
    st.header("Оценка и интерпретация моделей")
    experiment = st.session_state.experiment
    restored = False
    if experiment is None and data is not None:
        experiment = restore_saved_evaluation(data)
        restored = experiment is not None

    if experiment is None:
        saved_models = list_saved_models()
        if not saved_models:
            st.info("Сначала обучите модели.")
            return
        st.info(
            "Для текущего набора не удалось восстановить контрольную оценку сохранённой "
            "модели. Загрузите исходный набор, на котором выполнялось обучение, либо "
            "запустите новый эксперимент."
        )
        saved_rows = []
        for item in saved_models:
            metrics = item.get("test_metrics", {})
            saved_rows.append(
                {
                    "Алгоритм": item["model_name"],
                    "Файл": item["file_name"],
                    "Accuracy": metrics.get("accuracy"),
                    "Precision": metrics.get("precision"),
                    "Recall": metrics.get("recall"),
                    "F1-score": metrics.get("f1"),
                    "ROC-AUC": metrics.get("roc_auc"),
                }
            )
        show_dataframe(pd.DataFrame(saved_rows).round(4))
        return

    if restored:
        st.info(
            "Показана контрольная оценка сохранённой модели на исходной тестовой "
            "выборке. Повторное обучение для просмотра результатов не требуется."
        )
        if isinstance(experiment.get("results"), pd.DataFrame) and not experiment["results"].empty:
            st.subheader("Сравнение алгоритмов")
            show_dataframe(localize_model_comparison(experiment["results"]).round(4))

    metrics = experiment["best_metrics"]
    metric_definitions = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1"),
        ("ROC-AUC", "roc_auc"),
        ("PR-AUC", "pr_auc"),
        ("Сбалансированная точность", "balanced_accuracy"),
        ("Коэффициент Мэтьюса", "matthews_corrcoef"),
    ]
    columns = st.columns(4)
    for index, (label, key) in enumerate(metric_definitions):
        value = metrics.get(key)
        columns[index % 4].metric(label, f"{value:.3f}" if value is not None else "—")

    positive_share = float(pd.Series(experiment["test_y"]).mean() * 100)
    st.caption(
        f"Доля класса «Да» в тестовой выборке: {positive_share:.1f}%. "
        "Из-за дисбаланса классов Accuracy рассматривается вместе с Precision, "
        "Recall, F1-score и сбалансированной точностью."
    )

    actual = experiment["test_y"]
    probabilities = experiment["test_probabilities"]
    threshold = experiment["best_threshold"]
    predictions = experiment["test_predictions"]

    st.subheader("Матрица ошибок")
    matrix = confusion_matrix(actual, predictions, labels=[0, 1])
    matrix_chart = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Прогноз: нет", "Прогноз: да"],
            y=["Факт: нет", "Факт: да"],
            text=matrix,
            texttemplate="%{text}",
            colorscale="Blues",
        )
    )
    matrix_chart.update_layout(
        xaxis_title="Предсказанный класс",
        yaxis_title="Фактический класс",
    )
    matrix_chart.update_yaxes(autorange="reversed")
    st.plotly_chart(matrix_chart, use_container_width=True)
    details = confusion_details(actual, probabilities, threshold)
    details_table = pd.DataFrame(
        [
            {"Показатель": "Истинно отрицательные прогнозы", "Значение": details["true_negative"]},
            {"Показатель": "Ложноположительные прогнозы", "Значение": details["false_positive"]},
            {"Показатель": "Ложноотрицательные прогнозы", "Значение": details["false_negative"]},
            {"Показатель": "Истинно положительные прогнозы", "Значение": details["true_positive"]},
            {"Показатель": "Специфичность", "Значение": round(details["specificity"], 3)},
        ]
    )
    show_dataframe(details_table)

    roc_data = roc_curve_table(actual, probabilities)
    roc_chart = px.line(
        roc_data,
        x="Доля ложноположительных результатов",
        y="Доля истинноположительных результатов",
        title="ROC-кривая",
    )
    roc_chart.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash"}
    )
    st.plotly_chart(roc_chart, use_container_width=True)

    pr_data = precision_recall_curve_table(actual, probabilities).rename(
        columns={"Recall": "Полнота (Recall)", "Precision": "Точность (Precision)"}
    )
    pr_chart = px.line(
        pr_data,
        x="Полнота (Recall)",
        y="Точность (Precision)",
        title="Кривая Precision–Recall",
    )
    st.plotly_chart(pr_chart, use_container_width=True)

    calibration = calibration_curve_table(actual, probabilities).rename(
        columns={
            "Средняя прогнозная вероятность": "Средняя прогнозная вероятность",
            "Фактическая доля положительного класса": "Фактическая доля класса «Да»",
        }
    )
    calibration_chart = px.line(
        calibration,
        x="Средняя прогнозная вероятность",
        y="Фактическая доля класса «Да»",
        markers=True,
        title="Калибровка прогнозных вероятностей",
    )
    calibration_chart.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash"}
    )
    st.plotly_chart(calibration_chart, use_container_width=True)

    threshold_results = experiment.get("threshold_results", pd.DataFrame())
    if isinstance(threshold_results, pd.DataFrame) and not threshold_results.empty:
        st.subheader("Влияние порога классификации")
        threshold_chart = px.line(
            threshold_results,
            x="Порог",
            y=["Precision", "Recall", "F1-score"],
            markers=True,
            title="Изменение метрик при разных порогах",
            labels={
                "Precision": "Точность (Precision)",
                "Recall": "Полнота (Recall)",
                "F1-score": "F1-score",
            },
        )
        st.plotly_chart(threshold_chart, use_container_width=True)

    feature_importance = experiment.get("feature_importance", pd.DataFrame())
    if isinstance(feature_importance, pd.DataFrame) and not feature_importance.empty:
        st.subheader("Важность признаков")
        importance = feature_importance.head(15).copy()
        importance = importance.sort_values("Среднее снижение ROC-AUC", ascending=True)
        importance_chart = px.bar(
            importance,
            x="Среднее снижение ROC-AUC",
            y="Признак",
            orientation="h",
            title="Перестановочная важность признаков",
            labels={"Признак": "Признак", "Среднее снижение ROC-AUC": "Снижение ROC-AUC"},
        )
        importance_chart.update_yaxes(
            ticktext=[feature_label(value) for value in importance["Признак"]],
            tickvals=importance["Признак"],
        )
        st.plotly_chart(importance_chart, use_container_width=True)
        show_dataframe(localize_eda_table(feature_importance).round(4))
        st.caption(
            "Перестановочная важность показывает изменение качества модели при случайной "
            "перестановке признака. Она не устанавливает причинно-следственную связь."
        )

    if st.button("Проверить устойчивость методом кросс-валидации"):
        if data is None:
            st.warning("Для проверки устойчивости нужен исходный набор данных.")
        else:
            try:
                X, y, _ = prepare_training_data(data)
                with st.spinner("Выполняется повторная стратифицированная кросс-валидация..."):
                    cv_results = repeated_cross_validation(
                        experiment["best_model"], X, y, folds=5, repeats=3
                    )
                st.session_state.cross_validation = cv_results
            except Exception as error:
                st.error(f"Не удалось выполнить кросс-валидацию: {error}")
    if st.session_state.cross_validation is not None:
        st.subheader("Результаты проверки устойчивости")
        cv_results = st.session_state.cross_validation.rename(
            columns={
                "Accuracy": "Accuracy",
                "Balanced Accuracy": "Сбалансированная точность",
                "Precision": "Precision",
                "Recall": "Recall",
            }
        )
        show_dataframe(cv_results.round(4))
        show_dataframe(summarize_cross_validation(st.session_state.cross_validation).round(4))

    if st.button("Построить кривую обучения"):
        if data is None:
            st.warning("Для построения кривой обучения нужен исходный набор данных.")
        else:
            try:
                X, y, _ = prepare_training_data(data)
                with st.spinner("Рассчитывается кривая обучения..."):
                    st.session_state.learning_curve = learning_curve_table(
                        experiment["best_model"],
                        X,
                        y,
                        cv=3,
                        scoring="f1",
                        train_sizes=(0.2, 0.4, 0.6, 0.8, 1.0),
                    )
            except Exception as error:
                st.error(f"Не удалось построить кривую обучения: {error}")
    if st.session_state.learning_curve is not None:
        st.subheader("Кривая обучения")
        learning_chart = px.line(
            st.session_state.learning_curve,
            x="Количество обучающих записей",
            y=["Средняя метрика на обучении", "Средняя метрика на проверке"],
            markers=True,
            title="Изменение F1-score при увеличении обучающей выборки",
        )
        st.plotly_chart(learning_chart, use_container_width=True)
        show_dataframe(st.session_state.learning_curve.round(4))

    with st.expander("Примеры ошибок классификации"):
        error_examples = model_error_examples(
            experiment["test_X"], actual, probabilities, threshold
        )
        for column in ["Фактический класс", "Предсказанный класс"]:
            if column in error_examples.columns:
                error_examples[column] = error_examples[column].map({0: "Нет", 1: "Да"})
        show_dataframe(localize_feature_frame(error_examples))

    excel = export_experiment_excel(
        experiment,
        cross_validation=st.session_state.cross_validation,
        tuning_results=experiment.get("tuning_summary", pd.DataFrame()),
        threshold_results=threshold_results,
    )
    st.download_button(
        "Скачать отчёт по эксперименту в Excel",
        data=excel,
        file_name="hr_model_experiment.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    markdown_report = build_experiment_markdown(experiment)
    st.download_button(
        "Скачать текстовый отчёт об эксперименте",
        data=markdown_report,
        file_name="model_experiment_report.md",
        mime="text/markdown",
    )


def render_prediction(data: pd.DataFrame | None, database: DatabaseManager) -> None:
    """Загружает сохранённую модель и формирует прогнозы по новому CSV."""
    st.header("Прогнозирование")
    saved_models = list_saved_models()
    if not saved_models:
        st.info("Сохранённые модели не найдены. Сначала выполните обучение.")
        return
    main_model = next(
        (item for item in saved_models if item["file_name"] == "model.joblib"),
        None,
    )
    if main_model and main_model.get("checksum"):
        saved_models = [
            item for item in saved_models
            if not (
                item["file_name"] == "model2.joblib"
                and item.get("checksum") == main_model.get("checksum")
            )
        ]

    def model_option_label(item: dict) -> str:
        version = str(item.get("model_version") or "")
        short_version = version.split("-")[0] if version else ""
        role = "основная модель" if item["file_name"] == "model.joblib" else "сравнительная модель"
        suffix = f" · v{short_version}" if short_version else ""
        return f"{item['model_name']} — {role}{suffix}"

    model_labels = {
        item["file_name"]: model_option_label(item)
        for item in saved_models
    }
    options = [item["file_name"] for item in saved_models]
    selected_file = st.selectbox(
        "Выберите сохранённую модель",
        options=options,
        format_func=lambda value: model_labels.get(value, value),
    )
    selected_model_info = next(
        item for item in saved_models if item["file_name"] == selected_file
    )
    model_path = Path(selected_model_info["path"])
    try:
        metadata = load_metadata(model_path)
        verification = verify_model_artifact(model_path, verify_checksum=True)
        model = load_model(model_path, verify_checksum=True)
    except Exception as error:
        st.error(f"Не удалось загрузить модель: {error}")
        return

    info_columns = st.columns(3)
    info_columns[0].metric("Алгоритм", metadata.get("model_name", "Не указан"))
    model_version = str(
        metadata.get("model_version") or metadata.get("project_version", "—")
    )
    info_columns[1].metric("Версия модели", model_version.split("-")[0])
    info_columns[2].metric(
        "Проверка целостности",
        "Пройдена" if verification["checksum_valid"] is True else "Не подтверждена",
    )
    with st.expander("Сведения о сохранённой модели"):
        st.write(f"Файл: {model_path.name}")
        st.write(f"Размер: {model_path.stat().st_size / 1024:.1f} КБ")
        st.write(f"Порог классификации: {float(metadata.get('threshold', 0.5)):.3f}")
        st.write(f"Контрольная сумма SHA-256: {verification['sha256']}")
        download_columns = st.columns(2)
        download_columns[0].download_button(
            "Скачать файл модели",
            data=model_path.read_bytes(),
            file_name=model_path.name,
            mime="application/octet-stream",
        )
        metadata_file = model_path.with_name(f"{model_path.stem}_metadata.json")
        if metadata_file.exists():
            download_columns[1].download_button(
                "Скачать паспорт модели",
                data=metadata_file.read_bytes(),
                file_name=metadata_file.name,
                mime="application/json",
            )

    if data is not None:
        sample = data.drop(columns=["Attrition"], errors="ignore").head(10).copy()
        required_input = metadata.get("input_columns")
        if not required_input:
            from src.feature_engineering import DERIVED_FEATURES
            required_input = [
                column
                for column in metadata.get("feature_columns", [])
                if column not in DERIVED_FEATURES
            ]
        missing_sample_fields = [
            column for column in required_input if column not in sample.columns
        ]
        if not missing_sample_fields:
            sample = sample.loc[:, required_input]
            st.download_button(
                "Скачать пример входного CSV",
                data=sample.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                file_name="prediction_sample.csv",
                mime="text/csv",
            )

    uploaded = st.file_uploader(
        "Выберите CSV-файл с исходными HR-признаками",
        type=["csv"],
        key="prediction_dataset_upload",
        help="Используйте исходные поля из примера CSV. Производные признаки рассчитываются автоматически.",
    )
    if uploaded is None:
        st.info("После выбора CSV-файла система проверит его структуру и рассчитает прогнозы.")
        return

    try:
        uploaded.seek(0)
        incoming = pd.read_csv(uploaded, encoding="utf-8-sig")
        input_check = validate_prediction_input(
            incoming,
            metadata["feature_columns"],
            metadata.get("input_columns"),
        )
        if not input_check["valid"]:
            st.error("\n".join(input_check["issues"]))
            return
        if input_check["extra_columns"]:
            extra_columns = [feature_label(value) for value in input_check["extra_columns"]]
            st.warning(
                "Дополнительные столбцы не будут использоваться: "
                + ", ".join(extra_columns)
            )

        threshold = st.slider(
            "Порог отнесения к классу «Да»",
            min_value=0.0,
            max_value=1.0,
            value=float(metadata.get("threshold", 0.5)),
            step=0.01,
        )
        result = predict_dataframe(
            model,
            incoming,
            metadata["feature_columns"],
            threshold,
        )
        summary = prediction_summary(result)
        st.session_state.prediction_result = result
        st.session_state.prediction_summary = summary

        st.subheader("Сводка прогнозов")
        metric_columns = st.columns(4)
        metric_columns[0].metric("Обработано записей", summary["record_count"])
        metric_columns[1].metric("Прогнозов «Да»", summary["positive_predictions"])
        metric_columns[2].metric(
            "Доля прогнозов «Да»", f"{summary['positive_share_percent']:.1f}%"
        )
        metric_columns[3].metric(
            "Средняя вероятность", f"{summary['mean_probability_percent']:.1f}%"
        )

        display_result = result.copy()
        display_result["Прогноз класса"] = display_result["Прогноз класса"].map(
            {"Attrition=Yes": "Да", "Attrition=No": "Нет"}
        )
        display_result = display_result.rename(
            columns={
                "Вероятность Attrition=Yes, %": "Вероятность класса «Да», %",
                "Прогноз класса": "Прогноз",
                "Демонстрационная категория": "Уровень вероятности",
                "Использованный порог, %": "Порог классификации, %",
            }
        )
        for column in list(display_result.columns):
            if column in CATEGORY_LABELS:
                display_result[column] = display_result[column].map(
                    lambda value, source_column=column: category_label(source_column, value)
                )
        display_result = localize_feature_frame(display_result)
        show_dataframe(display_result)

        import hashlib
        batch_signature = hashlib.sha256(
            (
                uploaded.name
                + selected_file
                + str(threshold)
                + dataset_signature(incoming)
            ).encode("utf-8")
        ).hexdigest()
        if st.session_state.prediction_batch_signature != batch_signature:
            model_id = database.find_registered_model_id(
                str(metadata.get("model_name", "")),
                metadata.get("model_version"),
            )
            database.save_prediction_batch(
                batch_name=uploaded.name,
                record_count=summary["record_count"],
                positive_predictions=summary["positive_predictions"],
                mean_probability=summary["mean_probability_percent"] / 100,
                result_file=None,
                model_id=model_id,
            )
            st.session_state.prediction_batch_signature = batch_signature

        excel = export_predictions_excel(
            display_result,
            create_prediction_summary(result),
        )
        st.download_button(
            "Скачать результаты прогнозирования в Excel",
            data=excel,
            file_name="Результаты_прогнозирования.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        csv_data = display_result.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "Скачать результаты прогнозирования в CSV",
            data=csv_data,
            file_name="Результаты_прогнозирования.csv",
            mime="text/csv",
        )
        st.caption(
            "В истории сохраняются только агрегированные показатели пакета прогнозов. "
            "Исходные строки загруженного CSV в базу данных не записываются."
        )
    except Exception as error:
        st.error(f"Не удалось выполнить прогнозирование: {error}")


def render_history(database: DatabaseManager) -> None:
    """Показывает историю загрузок, экспериментов, моделей и прогнозов."""
    st.header("История работы системы")
    summary = database.dashboard_summary()
    columns = st.columns(5)
    columns[0].metric("Наборы данных", summary["datasets"])
    columns[1].metric("Эксперименты", summary["experiments"])
    columns[2].metric("Модели", summary["model_registry"])
    columns[3].metric("Пакеты прогнозов", summary["prediction_batches"])
    columns[4].metric("События", summary["audit_log"])

    st.subheader("Источники данных")
    datasets = database.list_datasets()
    if datasets.empty:
        st.info("Источники данных пока не зарегистрированы.")
    else:
        datasets = datasets.rename(
            columns={
                "id": "№",
                "source_name": "Источник",
                "row_count": "Количество записей",
                "column_count": "Количество признаков",
                "target_column": "Целевой признак",
                "positive_share": "Доля класса «Да»",
                "created_at": "Дата регистрации",
            }
        )
        if "Доля класса «Да»" in datasets.columns:
            datasets["Доля класса «Да»"] = (
                pd.to_numeric(datasets["Доля класса «Да»"], errors="coerce") * 100
            ).round(2)
        datasets = format_history_dates(datasets, ["Дата регистрации"])
        datasets["Целевой признак"] = datasets["Целевой признак"].replace(
            {"Attrition": "Факт ухода", None: "—"}
        )
        show_dataframe(datasets)

    st.subheader("История экспериментов")
    experiments = database.list_experiments()
    if experiments.empty:
        st.info("Эксперименты ещё не выполнялись.")
    else:
        experiments = experiments.copy()
        experiments["selected_as_best"] = experiments["selected_as_best"].map(
            {1: "Лучшая модель", 0: "Сравнительная модель"}
        )
        experiments = experiments.rename(
            columns={
                "id": "№",
                "model_name": "Алгоритм",
                "threshold": "Порог классификации",
                "training_seconds": "Время обучения, с",
                "selected_as_best": "Результат",
                "created_at": "Дата эксперимента",
                "source_name": "Источник данных",
                "row_count": "Количество записей",
            }
        )
        experiments = format_history_dates(experiments, ["Дата эксперимента"])
        show_dataframe(experiments.round(4))

    st.subheader("Зарегистрированные модели")
    models = database.list_models()
    if models.empty:
        st.info("В реестре пока нет моделей.")
    else:
        models = models.copy()
        models["artifact_path"] = models["artifact_path"].astype(str).map(
            lambda value: value.replace("\\", "/").rsplit("/", 1)[-1]
        )
        models["checksum"] = models["checksum"].fillna("").astype(str).map(
            lambda value: f"{value[:12]}…" if len(value) > 12 else (value or "—")
        )
        models["is_active"] = models["is_active"].map(
            {1: "Активна", 0: "Сохранена"}
        )
        models = models.rename(
            columns={
                "id": "№",
                "experiment_id": "Эксперимент",
                "model_name": "Алгоритм",
                "version": "Версия",
                "artifact_path": "Файл модели",
                "checksum": "Контрольная сумма",
                "is_active": "Статус",
                "created_at": "Дата регистрации",
            }
        )
        models = format_history_dates(models, ["Дата регистрации"])
        show_dataframe(models)

    st.subheader("История прогнозирования")
    predictions = database.list_prediction_batches()
    if predictions.empty:
        st.info("Пакеты прогнозов ещё не формировались.")
    else:
        predictions = predictions.copy()
        predictions["mean_probability"] = (
            pd.to_numeric(predictions["mean_probability"], errors="coerce") * 100
        ).round(2)
        predictions = predictions.drop(columns=["model_id", "result_file"], errors="ignore")
        predictions = predictions.rename(
            columns={
                "id": "№",
                "batch_name": "Файл",
                "record_count": "Обработано записей",
                "positive_predictions": "Прогнозов «Да»",
                "mean_probability": "Средняя вероятность, %",
                "created_at": "Дата обработки",
            }
        )
        predictions = format_history_dates(predictions, ["Дата обработки"])
        show_dataframe(predictions)

    st.subheader("Динамика F1-score")
    metric_history = database.metric_history("f1")
    if not metric_history.empty:
        chart = px.line(
            metric_history,
            x="created_at",
            y="metric_value",
            color="model_name",
            markers=True,
            title="F1-score по завершённым экспериментам",
            labels={
                "created_at": "Дата эксперимента",
                "metric_value": "F1-score",
                "model_name": "Алгоритм",
            },
        )
        st.plotly_chart(chart, use_container_width=True)

    action_columns = st.columns(2)
    if action_columns[0].button("Проверить целостность базы данных", use_container_width=True):
        integrity = database.integrity_check()
        if integrity == "ok":
            st.success("База данных прошла проверку целостности.")
        else:
            st.error(f"Проверка целостности выявила проблему: {integrity}")
    if not experiments.empty:
        history_csv = experiments.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        action_columns[1].download_button(
            "Скачать историю экспериментов CSV",
            data=history_csv,
            file_name="История_экспериментов.csv",
            mime="text/csv",
            use_container_width=True,
        )



def main() -> None:
    """Запускает интерфейс и переключает разделы системы."""
    initialise_session_state()
    database = DatabaseManager()
    load_initial_dataset()
    register_bundled_models(database, st.session_state.dataset)
    st.title("HR Attrition System")
    st.caption(
        "Интеллектуальная система анализа HR-данных и оценки вероятности класса Attrition."
    )
    show_ethical_notice()
    build_sidebar(database)
    data = st.session_state.dataset
    tabs = st.tabs(
        [
            "Обзор данных",
            "Качество данных",
            "Обучение моделей",
            "Оценка моделей",
            "Прогнозирование",
            "История",
        ]
    )
    with tabs[0]:
        render_overview(data)
    with tabs[1]:
        render_data_quality(data)
    with tabs[2]:
        render_training(data)
    with tabs[3]:
        render_model_evaluation(data)
    with tabs[4]:
        render_prediction(data, database)
    with tabs[5]:
        render_history(database)


if __name__ == "__main__":
    main()
