# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: формирование отчётов и экспорт результатов в Excel/Markdown.

"""Формирование отчётных файлов по результатам обучения и прогнозирования."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def _normalise_sheet_name(name: str) -> str:
    """Приводит название листа к ограничениям формата Excel."""
    invalid = set(r"[]:*?/\\")
    cleaned = "".join("_" if char in invalid else char for char in name)
    return cleaned[:31] or "Лист"


def _prepare_frame(value: Any) -> pd.DataFrame:
    """Преобразует поддерживаемые значения в таблицу для экспорта."""
    if isinstance(value, pd.DataFrame):
        return value.copy()
    if isinstance(value, dict):
        return pd.DataFrame([value])
    if isinstance(value, list):
        return pd.DataFrame(value)
    if value is None:
        return pd.DataFrame()
    return pd.DataFrame({"Значение": [str(value)]})


def _style_workbook(writer: pd.ExcelWriter) -> None:
    """Оформляет заголовки и ширину столбцов созданных листов."""
    workbook = writer.book
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10)
    for worksheet in workbook.worksheets:
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions
        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True,
            )
        for row in worksheet.iter_rows(min_row=2):
            for cell in row:
                cell.font = body_font
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        for column_cells in worksheet.columns:
            values = [
                len(str(cell.value)) if cell.value is not None else 0
                for cell in column_cells
            ]
            width = min(max(max(values, default=10) + 2, 12), 42)
            worksheet.column_dimensions[
                get_column_letter(column_cells[0].column)
            ].width = width
        worksheet.row_dimensions[1].height = 34


def export_experiment_excel(
    results: dict[str, Any],
    dataset_profile: dict[str, Any] | None = None,
    cross_validation: pd.DataFrame | None = None,
    tuning_results: pd.DataFrame | None = None,
    threshold_results: pd.DataFrame | None = None,
) -> bytes:
    """Создаёт Excel-книгу со сравнением моделей и итоговой оценкой."""
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        comparison = _prepare_frame(results.get("results"))
        comparison.to_excel(writer, sheet_name="Сравнение моделей", index=False)
        metrics = _prepare_frame(results.get("best_metrics"))
        metrics.to_excel(writer, sheet_name="Метрики лучшей модели", index=False)
        importance = _prepare_frame(results.get("feature_importance"))
        importance.to_excel(writer, sheet_name="Важность признаков", index=False)
        metadata = results.get("metadata", {})
        metadata_frame = pd.DataFrame(
            [
                {"Параметр": key, "Значение": str(value)}
                for key, value in metadata.items()
            ]
        )
        metadata_frame.to_excel(writer, sheet_name="Метаданные", index=False)
        if dataset_profile is not None:
            _prepare_frame(dataset_profile).to_excel(
                writer,
                sheet_name="Профиль данных",
                index=False,
            )
        if cross_validation is not None:
            _prepare_frame(cross_validation).to_excel(
                writer,
                sheet_name="Кросс-валидация",
                index=False,
            )
        if tuning_results is not None:
            _prepare_frame(tuning_results).to_excel(
                writer,
                sheet_name="Подбор параметров",
                index=False,
            )
        if threshold_results is not None:
            _prepare_frame(threshold_results).to_excel(
                writer,
                sheet_name="Пороги классификации",
                index=False,
            )
        _style_workbook(writer)
    buffer.seek(0)
    return buffer.getvalue()


def export_predictions_excel(
    predictions: pd.DataFrame,
    batch_summary: dict[str, Any] | None = None,
) -> bytes:
    """Формирует Excel-файл с прогнозами и краткой сводкой пакета."""
    if predictions.empty:
        raise ValueError("Нельзя экспортировать пустую таблицу прогнозов.")
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        predictions.to_excel(writer, sheet_name="Прогнозы", index=False)
        if batch_summary is not None:
            summary_frame = pd.DataFrame(
                [
                    {"Показатель": key, "Значение": value}
                    for key, value in batch_summary.items()
                ]
            )
            summary_frame.to_excel(writer, sheet_name="Сводка", index=False)
        _style_workbook(writer)
    buffer.seek(0)
    return buffer.getvalue()


def export_data_quality_excel(
    reports: dict[str, Any],
) -> bytes:
    """Сохраняет набор таблиц EDA в единую книгу Excel."""
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, value in reports.items():
            if isinstance(value, dict):
                value = pd.DataFrame(
                    [{"Показатель": key, "Значение": item} for key, item in value.items()]
                )
            if isinstance(value, list):
                value = pd.DataFrame({"Замечания": value})
            frame = _prepare_frame(value)
            frame.to_excel(
                writer,
                sheet_name=_normalise_sheet_name(str(name)),
                index=False,
            )
        _style_workbook(writer)
    buffer.seek(0)
    return buffer.getvalue()


def build_experiment_markdown(
    results: dict[str, Any],
    author: str = "Корзинов Егор Юрьевич",
    thesis_title: str = (
        "Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению"
    ),
) -> str:
    """Создаёт текстовое описание конкретного эксперимента для документации."""
    metrics = results.get("best_metrics", {})
    lines = [
        "# Отчёт об эксперименте",
        "",
        f"**Автор:** {author}",
        f"**Тема ВКР:** {thesis_title}",
        f"**Дата формирования:** {datetime.now(timezone.utc).isoformat()}",
        "",
        f"**Выбранная модель:** {results.get('best_model_name', 'Не указана')}",
        f"**Порог классификации:** {results.get('best_threshold', 0.5):.4f}",
        "",
        "## Метрики на тестовой выборке",
        "",
    ]
    for key, value in metrics.items():
        try:
            lines.append(f"- {key}: {float(value):.4f}")
        except (TypeError, ValueError):
            lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Состав выборок",
            "",
            f"- Обучающая выборка: {results.get('metadata', {}).get('split_sizes', {}).get('train', '—')}",
            f"- Валидационная выборка: {results.get('metadata', {}).get('split_sizes', {}).get('validation', '—')}",
            f"- Тестовая выборка: {results.get('metadata', {}).get('split_sizes', {}).get('test', '—')}",
            "",
            "## Ограничения",
            "",
            "Результаты относятся к открытому учебно-аналитическому набору IBM HR Analytics. "
            "Они не подтверждают намерения конкретного сотрудника, не устанавливают причины "
            "ухода и не должны использоваться как самостоятельное основание для кадровых решений.",
            "",
        ]
    )
    return "\n".join(lines)


def save_report_file(
    content: bytes | str,
    destination: str | Path,
) -> Path:
    """Сохраняет готовый отчёт в указанную папку."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    else:
        path.write_bytes(content)
    return path


def create_prediction_summary(predictions: pd.DataFrame) -> dict[str, Any]:
    """Рассчитывает сводные показатели без раскрытия отдельных записей."""
    probability_column = "Вероятность Attrition=Yes, %"
    class_column = "Прогноз класса"
    if predictions.empty:
        raise ValueError("Нет записей для формирования сводки.")
    if probability_column not in predictions.columns:
        raise ValueError("В таблице отсутствует столбец вероятности.")
    if class_column not in predictions.columns:
        raise ValueError("В таблице отсутствует столбец класса.")
    probabilities = pd.to_numeric(
        predictions[probability_column],
        errors="coerce",
    ).dropna()
    if probabilities.empty:
        raise ValueError("Не удалось прочитать прогнозные вероятности.")
    positive_count = int(
        predictions[class_column].astype(str).eq("Attrition=Yes").sum()
    )
    return {
        "Количество обработанных записей": int(len(predictions)),
        "Количество прогнозов класса «Да»": positive_count,
        "Доля положительных прогнозов, %": round(
            positive_count / len(predictions) * 100,
            2,
        ),
        "Средняя прогнозная вероятность, %": round(float(probabilities.mean()), 2),
        "Минимальная вероятность, %": round(float(probabilities.min()), 2),
        "Максимальная вероятность, %": round(float(probabilities.max()), 2),
    }
