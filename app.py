import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from src.config import DATASET_URL, MODELS_DIR
from src.data_loader import load_dataset
from src.inference import predict_dataframe
from src.modeling import run_experiments
from src.persistence import load_metadata, load_model


st.set_page_config(
    page_title="HR Attrition System",
    page_icon="📊",
    layout="wide",
)
st.title("HR Attrition System")
st.caption(
    "Система анализа открытых HR-данных, сравнения моделей машинного обучения "
    "и оценки вероятности Attrition."
)
st.warning(
    "Система предназначена для исследовательского анализа. Прогноз не подтверждает "
    "намерения конкретного сотрудника и не должен использоваться как самостоятельное "
    "основание для кадровых решений."
)


if "dataset" not in st.session_state:
    st.session_state.dataset = None
if "dataset_signature" not in st.session_state:
    st.session_state.dataset_signature = None
if "experiment" not in st.session_state:
    st.session_state.experiment = None


def set_dataset(dataset: pd.DataFrame) -> None:
    signature = str(pd.util.hash_pandas_object(dataset, index=True).sum())
    if signature != st.session_state.dataset_signature:
        st.session_state.dataset = dataset
        st.session_state.dataset_signature = signature
        st.session_state.experiment = None


with st.sidebar:
    st.header("Источник данных")
    uploaded_dataset = st.file_uploader(
        "Загрузить CSV с целевым столбцом Attrition",
        type=["csv"],
        key="dataset_upload",
    )
    if uploaded_dataset is not None:
        try:
            set_dataset(load_dataset(uploaded_dataset))
            st.success("Данные загружены.")
        except Exception as error:
            st.error(f"Не удалось загрузить файл: {error}")

    if st.button("Загрузить открытый датасет IBM", use_container_width=True):
        try:
            with st.spinner("Загрузка набора данных..."):
                set_dataset(load_dataset(DATASET_URL))
            st.success("Данные загружены.")
        except Exception as error:
            st.error(f"Не удалось получить набор данных: {error}")


data = st.session_state.dataset
overview_tab, training_tab, prediction_tab, = st.tabs(
    ["Обзор данных", "Обучение моделей", "Прогнозирование"]
)


with overview_tab:
    st.subheader("Первичный анализ данных")
    if data is None:
        st.info("Загрузите открытый набор IBM HR Analytics или локальный CSV-файл.")
    else:
        positive_share = (
            data["Attrition"].astype(str).str.strip().str.lower().eq("yes").mean() * 100
        )
        records_column, features_column, positive_column = st.columns(3)
        records_column.metric("Количество записей", f"{len(data):,}".replace(",", " "))
        features_column.metric("Столбцов с признаками", len(data.columns) - 1)
        positive_column.metric("Доля Attrition = Yes", f"{positive_share:.1f}%")

        class_names = data["Attrition"].astype(str).str.strip().str.lower().map(
            {"no": "Attrition = No", "yes": "Attrition = Yes"}
        )
        class_counts = (
            class_names.value_counts()
            .rename_axis("Класс")
            .reset_index(name="Количество записей")
        )
        distribution_chart = px.bar(
            class_counts,
            x="Класс",
            y="Количество записей",
            text="Количество записей",
            title="Распределение целевой переменной",
        )
        distribution_chart.update_layout(showlegend=False)
        st.plotly_chart(distribution_chart, use_container_width=True)

        missing_values = (
            data.isna()
            .sum()
            .rename("Количество пропусков")
            .rename_axis("Столбец")
            .reset_index()
        )
        missing_values = missing_values[missing_values["Количество пропусков"] > 0]
        st.markdown("**Проверка пропущенных значений**")
        if missing_values.empty:
            st.success("Пропущенные значения не обнаружены.")
        else:
            st.dataframe(missing_values, use_container_width=True, hide_index=True)

        duplicates_count = int(data.duplicated().sum())
        st.metric("Полные дубликаты строк", duplicates_count)
        st.markdown("**Первые записи набора данных**")
        st.dataframe(data.head(10), use_container_width=True, hide_index=True)


with training_tab:
    st.subheader("Обучение и сравнение моделей")
    st.write(
        "Модель выбирается по F1-score на валидационной выборке. "
        "Тестовая выборка используется для итоговой оценки качества."
    )

    if data is None:
        st.info("Для обучения сначала загрузите набор данных.")
    elif st.button(
        "Обучить и сравнить модели",
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner("Выполняется обучение и оценка моделей..."):
                st.session_state.experiment = run_experiments(data)
            st.success("Обучение и оценка моделей завершены.")
        except Exception as error:
            st.error(f"Не удалось выполнить обучение: {error}")

    experiment = st.session_state.experiment
    if experiment is not None:
        st.markdown(f"**Лучшая модель:** {experiment['best_model_name']}")
        st.caption(
            f"Порог классификации, подобранный на валидационной выборке: "
            f"{experiment['best_threshold']:.3f}"
        )
        st.markdown("**Сравнение моделей**")
        st.dataframe(
            experiment["results"].round(3),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**Метрики лучшей модели на тестовой выборке**")
        metric_names = [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1-score", "f1"),
            ("ROC-AUC", "roc_auc"),
            ("Balanced Accuracy", "balanced_accuracy"),
        ]
        metric_columns = st.columns(6)
        for column, (label, key) in zip(metric_columns, metric_names):
            column.metric(label, f"{experiment['best_metrics'][key]:.3f}")

        f1_chart = px.bar(
            experiment["results"],
            x="Модель",
            y="F1 (валидация)",
            title="F1-score на валидационной выборке",
            range_y=[0, 1],
        )
        st.plotly_chart(f1_chart, use_container_width=True)

        matrix = confusion_matrix(
            experiment["test_y"],
            experiment["test_predictions"],
            labels=[0, 1],
        )
        matrix_chart = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=["Прогноз: No", "Прогноз: Yes"],
                y=["Факт: No", "Факт: Yes"],
                text=matrix,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=True,
            )
        )
        matrix_chart.update_layout(
            title="Матрица ошибок на тестовой выборке",
            xaxis_title="Предсказанный класс",
            yaxis_title="Фактический класс",
        )
        matrix_chart.update_yaxes(autorange="reversed")
        st.plotly_chart(matrix_chart, use_container_width=True)

        st.markdown("**Важность признаков**")
        st.caption(
            "Показатель отражает среднее снижение ROC-AUC при случайной перестановке "
            "значений признака на тестовой выборке. Он характеризует вклад признака "
            "в работу модели, но не устанавливает причинно-следственную связь."
        )
        importance = experiment["feature_importance"].head(10).copy()
        importance_chart_data = importance.sort_values(
            "Среднее снижение ROC-AUC",
            ascending=True,
        )
        importance_chart = px.bar(
            importance_chart_data,
            x="Среднее снижение ROC-AUC",
            y="Признак",
            orientation="h",
            title="Десять наиболее значимых признаков",
        )
        st.plotly_chart(importance_chart, use_container_width=True)
        st.dataframe(importance.round(4), use_container_width=True, hide_index=True)
        st.download_button(
            "Скачать таблицу важности признаков",
            experiment["feature_importance"].to_csv(
                index=False,
                encoding="utf-8-sig",
            ).encode("utf-8-sig"),
            "feature_importance.csv",
            "text/csv",
            use_container_width=True,
        )


with prediction_tab:
    st.subheader("Применение обученной модели")
    model_path = MODELS_DIR / "model.joblib"
    experiment = st.session_state.experiment
    saved_metadata = None

    if experiment is None and model_path.exists():
        try:
            saved_metadata = load_metadata(model_path)
        except Exception as error:
            st.error(f"Не удалось прочитать метаданные модели: {error}")

    model_available = experiment is not None or (
        model_path.exists() and saved_metadata is not None
    )

    if not model_available:
        st.info("Сначала обучите модель во вкладке «Обучение моделей».")
    else:
        if experiment is not None:
            feature_columns = experiment["feature_columns"]
            default_threshold = float(experiment["best_threshold"])
        else:
            feature_columns = saved_metadata["feature_columns"]
            default_threshold = float(saved_metadata.get("threshold", 0.5))

        if data is not None:
            absent_features = [
                column for column in feature_columns if column not in data.columns
            ]
            if not absent_features:
                sample_data = data.loc[:, feature_columns].head(10)
                st.download_button(
                    "Скачать пример CSV для проверки",
                    sample_data.to_csv(
                        index=False,
                        encoding="utf-8-sig",
                    ).encode("utf-8-sig"),
                    "prediction_sample.csv",
                    "text/csv",
                    use_container_width=True,
                )
                st.caption(
                    "Файл содержит десять записей и включает признаки, используемые обученной моделью."
                )
            else:
                st.warning(
                    "Текущий набор данных не содержит всех признаков, необходимых "
                    "для формирования демонстрационного CSV."
                )

        prediction_file = st.file_uploader(
            "CSV с признаками для прогнозирования",
            type=["csv"],
            key="prediction_upload",
        )
        threshold = st.slider(
            "Порог Attrition = Yes",
            min_value=0.0,
            max_value=1.0,
            value=min(1.0, max(0.0, default_threshold)),
            step=0.01,
        )

        if prediction_file is not None:
            try:
                incoming_data = pd.read_csv(prediction_file, encoding="utf-8-sig")
                if experiment is not None:
                    prediction_model = experiment["best_model"]
                else:
                    prediction_model = load_model(model_path)

                prediction_result = predict_dataframe(
                    prediction_model,
                    incoming_data,
                    feature_columns,
                    threshold,
                )
                st.markdown("**Результаты прогнозирования**")
                st.dataframe(
                    prediction_result,
                    use_container_width=True,
                    hide_index=True,
                )
                st.download_button(
                    "Скачать прогнозы CSV",
                    prediction_result.to_csv(
                        index=False,
                        encoding="utf-8-sig",
                    ).encode("utf-8-sig"),
                    "attrition_predictions.csv",
                    "text/csv",
                    use_container_width=True,
                )
                st.caption(
                    "Категории вероятности являются демонстрационными и не представляют "
                    "собой утверждённую кадровую шкалу."
                )
            except Exception as error:
                st.error(f"Не удалось сформировать прогноз: {error}")

