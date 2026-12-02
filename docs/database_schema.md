# Структура базы данных

Для регистрации работы приложения используется SQLite. База хранит метаданные наборов данных, историю экспериментов, сведения о версиях моделей, метрики, важность признаков, агрегированные сведения о прогнозах, настройки и журнал событий.

Содержимое исходных HR-строк и отдельные результаты прогнозирования в базу не копируются. Это уменьшает риск случайного сохранения персональных сведений.

## 1. Таблицы

| Таблица | Назначение | Основные поля |
|---|---|---|
| `schema_info` | Версия структуры БД | `schema_version`, `initialized_at` |
| `datasets` | Метаданные загруженных наборов | `dataset_hash`, `source_name`, `row_count`, `column_count` |
| `dataset_features` | Словарь полей каждого набора данных | `dataset_id`, `feature_name`, `data_type`, `missing_count`, `unique_count` |
| `experiments` | Запуски обучения | `dataset_id`, `model_name`, `threshold`, `parameters_json`, метрики |
| `model_registry` | Реестр файлов моделей | `experiment_id`, `model_name`, `version`, `artifact_path`, `checksum` |
| `metric_results` | Метрики по выборкам | `experiment_id`, `sample_type`, `metric_name`, `metric_value` |
| `feature_importance` | Важность признаков | `experiment_id`, `feature_name`, `importance_mean`, `importance_std` |
| `prediction_batches` | Агрегированная история прогнозов | `model_id`, `record_count`, `positive_predictions`, `mean_probability` |
| `audit_log` | Журнал событий приложения | `action`, `details_json`, `created_at` |
| `app_settings` | Настройки приложения | `setting_key`, `setting_value`, `updated_at` |

В структуре предусмотрено 10 таблиц, включая служебную `schema_info` и таблицу `dataset_features`.

## 2. Связи

- Один набор данных может содержать множество описаний признаков в `dataset_features`.
- Один набор данных может быть связан со многими экспериментами.
- Один эксперимент может иметь несколько записей метрик.
- Один эксперимент может быть связан с несколькими файлами моделей.
- Для каждого эксперимента может храниться несколько строк важности признаков.
- Пакет прогнозов может ссылаться на модель из реестра.

## 3. Целостность

В таблицах применяются первичные ключи, внешние ключи, уникальность хэша датасета и уникальность сочетания названия модели с версией. Внешние ключи включены на уровне соединения SQLite. Для истории экспериментов и прогнозов созданы индексы по дате.

## 4. Воспроизводимость

Для датасета сохраняется SHA-256-хэш. Для модели сохраняется контрольная сумма файла. В метаданных эксперимента фиксируются версия проекта, версии библиотек, параметры алгоритма, состав признаков, порог и метрики. Это позволяет проверить, какой набор данных и какие настройки использовались при обучении.


    ## 5. ER-диаграмма

    ```mermaid
    erDiagram
        datasets ||--o{ dataset_features : contains
        datasets ||--o{ experiments : used_for
        experiments ||--o{ model_registry : produces
        experiments ||--o{ metric_results : measures
        experiments ||--o{ feature_importance : explains
        model_registry ||--o{ prediction_batches : applies
    ```
