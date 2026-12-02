# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: хранение истории экспериментов, моделей и агрегированных прогнозов.

"""SQLite-хранилище для истории обучения, моделей и агрегированных прогнозов."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.config import DB_PATH


SCHEMA_VERSION = 1


def utc_now() -> str:
    """Возвращает время в UTC в машиночитаемом формате."""
    return datetime.now(timezone.utc).isoformat()


def stable_json(value: Any) -> str:
    """Сериализует структуру в JSON с устойчивым порядком ключей."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def dataframe_fingerprint(data: pd.DataFrame) -> str:
    """Вычисляет воспроизводимую контрольную сумму содержимого таблицы.

    В отличие от внутреннего хеширования pandas, результат не зависит от версии
    библиотеки и пригоден для проверки сохранённых моделей на другом компьютере.
    """
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            [str(column) for column in data.columns],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    for row in data.itertuples(index=False, name=None):
        normalized = []
        for value in row:
            if pd.isna(value):
                normalized.append(["null", None])
            elif isinstance(value, bool):
                normalized.append(["bool", value])
            elif isinstance(value, numbers.Integral):
                normalized.append(["int", int(value)])
            elif isinstance(value, numbers.Real):
                number = float(value)
                normalized.append(
                    ["float", format(number, ".17g") if math.isfinite(number) else str(number)]
                )
            else:
                normalized.append(["str", str(value)])
        digest.update(b"\n")
        digest.update(
            json.dumps(
                normalized,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
    return digest.hexdigest()


class DatabaseManager:
    """Управляет структурой SQLite и безопасными параметризованными запросами."""

    def __init__(self, database_path: str | Path | None = None):
        self.database_path = Path(database_path) if database_path else Path(DB_PATH)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Открывает соединение с включёнными внешними ключами."""
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        """Создаёт таблицы и индексы при первом запуске приложения."""
        statements = [
            """
            CREATE TABLE IF NOT EXISTS schema_info (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                schema_version INTEGER NOT NULL,
                initialized_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_hash TEXT NOT NULL UNIQUE,
                source_name TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                column_count INTEGER NOT NULL,
                target_column TEXT,
                positive_share REAL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS dataset_features (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
                feature_name TEXT NOT NULL,
                data_type TEXT NOT NULL,
                missing_count INTEGER NOT NULL,
                unique_count INTEGER NOT NULL,
                sample_values_json TEXT NOT NULL,
                UNIQUE(dataset_id, feature_name)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL REFERENCES datasets(id),
                model_name TEXT NOT NULL,
                threshold REAL NOT NULL,
                parameters_json TEXT NOT NULL,
                split_sizes_json TEXT NOT NULL,
                validation_metrics_json TEXT NOT NULL,
                test_metrics_json TEXT NOT NULL,
                training_seconds REAL,
                selected_as_best INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS model_registry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
                model_name TEXT NOT NULL,
                version TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                checksum TEXT,
                is_active INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(model_name, version)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS metric_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
                sample_type TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS feature_importance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
                feature_name TEXT NOT NULL,
                importance_mean REAL,
                importance_std REAL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS prediction_batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER REFERENCES model_registry(id),
                batch_name TEXT NOT NULL,
                record_count INTEGER NOT NULL,
                positive_predictions INTEGER NOT NULL,
                mean_probability REAL,
                result_file TEXT,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                setting_key TEXT PRIMARY KEY,
                setting_value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
        ]
        with self.connection() as connection:
            for statement in statements:
                connection.execute(statement)
            connection.execute(
                """
                INSERT OR IGNORE INTO schema_info
                (id, schema_version, initialized_at)
                VALUES (1, ?, ?)
                """,
                (SCHEMA_VERSION, utc_now()),
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_experiments_created "
                "ON experiments(created_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_metrics_experiment "
                "ON metric_results(experiment_id, sample_type)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_created "
                "ON prediction_batches(created_at DESC)"
            )
            self._merge_legacy_final_importance_experiments(connection)

    @staticmethod
    def _merge_legacy_final_importance_experiments(
        connection: sqlite3.Connection,
    ) -> None:
        """Убирает дублирующие записи старого формата истории экспериментов."""
        suffix = " (итоговая оценка важности)"
        legacy_rows = connection.execute(
            "SELECT id, dataset_id, model_name, selected_as_best "
            "FROM experiments WHERE model_name LIKE ?",
            (f"%{suffix}",),
        ).fetchall()
        for legacy in legacy_rows:
            legacy_name = str(legacy["model_name"])
            if not legacy_name.endswith(suffix):
                continue
            base_name = legacy_name[: -len(suffix)]
            base = connection.execute(
                """
                SELECT id FROM experiments
                WHERE dataset_id = ? AND model_name = ? AND id <> ?
                ORDER BY created_at DESC, id DESC LIMIT 1
                """,
                (int(legacy["dataset_id"]), base_name, int(legacy["id"])),
            ).fetchone()
            if base is None:
                continue
            target_id = int(base["id"])
            target_importance_count = connection.execute(
                "SELECT COUNT(*) FROM feature_importance WHERE experiment_id = ?",
                (target_id,),
            ).fetchone()[0]
            if int(target_importance_count) == 0:
                connection.execute(
                    "UPDATE feature_importance SET experiment_id = ? WHERE experiment_id = ?",
                    (target_id, int(legacy["id"])),
                )
            if int(legacy["selected_as_best"]):
                connection.execute(
                    "UPDATE experiments SET selected_as_best = 1 WHERE id = ?",
                    (target_id,),
                )
            connection.execute(
                "DELETE FROM experiments WHERE id = ?",
                (int(legacy["id"]),),
            )

    def table_names(self) -> list[str]:
        """Возвращает перечень таблиц пользовательской схемы."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                ORDER BY name
                """
            ).fetchall()
        return [row["name"] for row in rows]

    def save_dataset(
        self,
        data: pd.DataFrame,
        source_name: str,
        target_column: str = "Attrition",
    ) -> int:
        """Сохраняет метаданные датасета, не копируя строки сотрудников в БД."""
        if data.empty:
            raise ValueError("Нельзя зарегистрировать пустой датасет.")
        fingerprint = dataframe_fingerprint(data)
        positive_share = None
        if target_column in data.columns:
            target = data[target_column].astype(str).str.strip().str.lower()
            positive_share = float(target.eq("yes").mean())
        with self.connection() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO datasets
                (dataset_hash, source_name, row_count, column_count,
                 target_column, positive_share, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fingerprint,
                    Path(source_name).name,
                    int(len(data)),
                    int(data.shape[1]),
                    target_column if target_column in data.columns else None,
                    positive_share,
                    utc_now(),
                ),
            )
            row = connection.execute(
                "SELECT id FROM datasets WHERE dataset_hash = ?",
                (fingerprint,),
            ).fetchone()
            dataset_id = int(row["id"])
            # Для каждого столбца сохраняется описание схемы, а не сами HR-строки.
            for column in data.columns:
                series = data[column]
                sample_values = (
                    series.dropna().astype(str).drop_duplicates().head(5).tolist()
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO dataset_features (
                        dataset_id, feature_name, data_type, missing_count,
                        unique_count, sample_values_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dataset_id,
                        str(column),
                        str(series.dtype),
                        int(series.isna().sum()),
                        int(series.nunique(dropna=True)),
                        stable_json(sample_values),
                    ),
                )
        return dataset_id

    def save_experiment(
        self,
        dataset_id: int,
        model_name: str,
        threshold: float,
        parameters: dict[str, Any],
        split_sizes: dict[str, int],
        validation_metrics: dict[str, float],
        test_metrics: dict[str, float],
        feature_importance: pd.DataFrame | None = None,
        training_seconds: float | None = None,
        selected_as_best: bool = False,
    ) -> int:
        """Записывает эксперимент и связанные с ним метрики и признаки."""
        with self.connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO experiments (
                    dataset_id, model_name, threshold, parameters_json,
                    split_sizes_json, validation_metrics_json,
                    test_metrics_json, training_seconds,
                    selected_as_best, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(dataset_id),
                    model_name,
                    float(threshold),
                    stable_json(parameters),
                    stable_json(split_sizes),
                    stable_json(validation_metrics),
                    stable_json(test_metrics),
                    float(training_seconds) if training_seconds is not None else None,
                    int(selected_as_best),
                    utc_now(),
                ),
            )
            experiment_id = int(cursor.lastrowid)
            for sample_type, metrics in [
                ("validation", validation_metrics),
                ("test", test_metrics),
            ]:
                for metric_name, metric_value in metrics.items():
                    numeric_value = (
                        float(metric_value)
                        if metric_value is not None and pd.notna(metric_value)
                        else None
                    )
                    connection.execute(
                        """
                        INSERT INTO metric_results
                        (experiment_id, sample_type, metric_name, metric_value, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            experiment_id,
                            sample_type,
                            metric_name,
                            numeric_value,
                            utc_now(),
                        ),
                    )
            if feature_importance is not None and not feature_importance.empty:
                for row in feature_importance.to_dict("records"):
                    connection.execute(
                        """
                        INSERT INTO feature_importance
                        (experiment_id, feature_name, importance_mean,
                         importance_std, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            experiment_id,
                            str(row.get("Признак", "")),
                            float(row.get("Среднее снижение ROC-AUC", 0.0)),
                            float(row.get("Стандартное отклонение", 0.0)),
                            utc_now(),
                        ),
                    )
        self.log_event(
            "experiment_saved",
            {"experiment_id": experiment_id, "model_name": model_name},
        )
        return experiment_id

    def save_feature_importance(
        self,
        experiment_id: int,
        feature_importance: pd.DataFrame,
    ) -> None:
        """Привязывает рассчитанную важность признаков к существующему эксперименту."""
        if feature_importance is None or feature_importance.empty:
            return
        required = {"Признак", "Среднее снижение ROC-AUC", "Стандартное отклонение"}
        if not required.issubset(feature_importance.columns):
            raise ValueError("Таблица важности признаков имеет неверную структуру.")
        with self.connection() as connection:
            connection.execute(
                "DELETE FROM feature_importance WHERE experiment_id = ?",
                (int(experiment_id),),
            )
            for row in feature_importance.to_dict("records"):
                connection.execute(
                    """
                    INSERT INTO feature_importance
                    (experiment_id, feature_name, importance_mean,
                     importance_std, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        int(experiment_id),
                        str(row.get("Признак", "")),
                        float(row.get("Среднее снижение ROC-AUC", 0.0)),
                        float(row.get("Стандартное отклонение", 0.0)),
                        utc_now(),
                    ),
                )

    def find_registered_model_id(
        self,
        model_name: str,
        version: str | None = None,
    ) -> int | None:
        """Находит идентификатор сохранённой модели для журнала прогнозов."""
        with self.connection() as connection:
            row = None
            if version:
                row = connection.execute(
                    """
                    SELECT id FROM model_registry
                    WHERE model_name = ? AND version = ?
                    ORDER BY created_at DESC, id DESC LIMIT 1
                    """,
                    (model_name, version),
                ).fetchone()
            if row is None:
                row = connection.execute(
                    """
                    SELECT id FROM model_registry
                    WHERE model_name = ?
                    ORDER BY is_active DESC, created_at DESC, id DESC LIMIT 1
                    """,
                    (model_name,),
                ).fetchone()
        return int(row["id"]) if row else None

    def register_model(
        self,
        experiment_id: int,
        model_name: str,
        version: str,
        artifact_path: str,
        checksum: str | None = None,
        is_active: bool = False,
    ) -> int:
        """Регистрирует сохранённый файл модели и его версию."""
        with self.connection() as connection:
            if is_active:
                # В системе используется одна активная модель для прогнозирования.
                # При смене лучшего алгоритма предыдущая активная запись снимается.
                connection.execute(
                    "UPDATE model_registry SET is_active = 0"
                )
            existing = connection.execute(
                """
                SELECT id FROM model_registry
                WHERE model_name = ? AND version = ?
                """,
                (model_name, version),
            ).fetchone()
            if existing:
                model_id = int(existing["id"])
                connection.execute(
                    """
                    UPDATE model_registry
                    SET experiment_id = ?, artifact_path = ?, checksum = ?,
                        is_active = ?, created_at = ?
                    WHERE id = ?
                    """,
                    (
                        int(experiment_id),
                        artifact_path,
                        checksum,
                        int(is_active),
                        utc_now(),
                        model_id,
                    ),
                )
            else:
                cursor = connection.execute(
                    """
                    INSERT INTO model_registry (
                        experiment_id, model_name, version, artifact_path,
                        checksum, is_active, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(experiment_id),
                        model_name,
                        version,
                        artifact_path,
                        checksum,
                        int(is_active),
                        utc_now(),
                    ),
                )
                model_id = int(cursor.lastrowid)
        self.log_event(
            "model_registered",
            {"model_id": model_id, "model_name": model_name, "version": version},
        )
        return model_id

    def save_prediction_batch(
        self,
        batch_name: str,
        record_count: int,
        positive_predictions: int,
        mean_probability: float,
        result_file: str | None = None,
        model_id: int | None = None,
    ) -> int:
        """Сохраняет агрегированные сведения о пакете прогнозов."""
        if record_count < 0:
            raise ValueError("Количество записей не может быть отрицательным.")
        if not 0 <= positive_predictions <= record_count:
            raise ValueError("Количество положительных прогнозов некорректно.")
        if not 0 <= mean_probability <= 1:
            raise ValueError("Средняя вероятность должна быть от 0 до 1.")
        with self.connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO prediction_batches (
                    model_id, batch_name, record_count, positive_predictions,
                    mean_probability, result_file, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_id,
                    batch_name,
                    int(record_count),
                    int(positive_predictions),
                    float(mean_probability),
                    result_file,
                    utc_now(),
                ),
            )
            batch_id = int(cursor.lastrowid)
        self.log_event(
            "prediction_batch_saved",
            {"batch_id": batch_id, "record_count": record_count},
        )
        return batch_id

    def log_event(self, action: str, details: dict[str, Any] | None = None) -> None:
        """Добавляет запись аудита без сохранения содержимого HR-строк."""
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO audit_log (action, details_json, created_at) VALUES (?, ?, ?)",
                (action, stable_json(details or {}), utc_now()),
            )

    def set_setting(self, key: str, value: Any) -> None:
        """Сохраняет настройку приложения в виде JSON-значения."""
        with self.connection() as connection:
            connection.execute(
                """
                INSERT INTO app_settings (setting_key, setting_value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                setting_value = excluded.setting_value,
                updated_at = excluded.updated_at
                """,
                (key, stable_json(value), utc_now()),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Возвращает сохранённую настройку или значение по умолчанию."""
        with self.connection() as connection:
            row = connection.execute(
                "SELECT setting_value FROM app_settings WHERE setting_key = ?",
                (key,),
            ).fetchone()
        return json.loads(row["setting_value"]) if row else default

    def list_datasets(self, limit: int = 100) -> pd.DataFrame:
        """Возвращает историю зарегистрированных наборов данных."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT id, source_name, row_count, column_count,
                       target_column, positive_share, created_at
                FROM datasets ORDER BY created_at DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def list_dataset_features(self, dataset_id: int) -> pd.DataFrame:
        """Возвращает словарь признаков конкретного набора данных."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT feature_name, data_type, missing_count,
                       unique_count, sample_values_json
                FROM dataset_features
                WHERE dataset_id = ?
                ORDER BY feature_name
                """,
                (int(dataset_id),),
            ).fetchall()
        result = pd.DataFrame([dict(row) for row in rows])
        if not result.empty:
            result["sample_values"] = result["sample_values_json"].map(json.loads)
            result = result.drop(columns=["sample_values_json"])
        return result

    def list_experiments(self, limit: int = 100) -> pd.DataFrame:
        """Возвращает сводную историю экспериментов."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT e.id, e.model_name, e.threshold, e.training_seconds,
                       e.selected_as_best, e.created_at, d.source_name,
                       d.row_count
                FROM experiments e
                JOIN datasets d ON d.id = e.dataset_id
                ORDER BY e.created_at DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def list_models(self, limit: int = 100) -> pd.DataFrame:
        """Возвращает зарегистрированные артефакты моделей."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT id, experiment_id, model_name, version, artifact_path,
                       checksum, is_active, created_at
                FROM model_registry
                ORDER BY created_at DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def get_experiment_details(self, experiment_id: int) -> dict[str, Any] | None:
        """Загружает параметры и метрики одного эксперимента."""
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM experiments WHERE id = ?",
                (int(experiment_id),),
            ).fetchone()
            if row is None:
                return None
            details = dict(row)
            details["parameters"] = json.loads(details.pop("parameters_json"))
            details["split_sizes"] = json.loads(details.pop("split_sizes_json"))
            details["validation_metrics"] = json.loads(
                details.pop("validation_metrics_json")
            )
            details["test_metrics"] = json.loads(details.pop("test_metrics_json"))
            return details

    def get_feature_importance(self, experiment_id: int) -> pd.DataFrame:
        """Возвращает важность признаков выбранного эксперимента."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT feature_name AS Признак,
                       importance_mean AS Среднее_снижение_ROC_AUC,
                       importance_std AS Стандартное_отклонение
                FROM feature_importance
                WHERE experiment_id = ?
                ORDER BY importance_mean DESC
                """,
                (int(experiment_id),),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def list_prediction_batches(self, limit: int = 100) -> pd.DataFrame:
        """Возвращает журнал агрегированных прогнозных пакетов."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT id, model_id, batch_name, record_count,
                       positive_predictions, mean_probability,
                       result_file, created_at
                FROM prediction_batches
                ORDER BY created_at DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def dashboard_summary(self) -> dict[str, int]:
        """Подготавливает счётчики для панели истории и состояния проекта."""
        tables = [
            "datasets",
            "dataset_features",
            "experiments",
            "model_registry",
            "prediction_batches",
            "audit_log",
        ]
        summary = {}
        with self.connection() as connection:
            for table in tables:
                row = connection.execute(
                    f"SELECT COUNT(*) AS total FROM {table}"
                ).fetchone()
                summary[table] = int(row["total"])
        return summary

    def metric_history(self, metric_name: str = "f1") -> pd.DataFrame:
        """Возвращает динамику выбранной метрики по тестовым выборкам."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT e.id AS experiment_id, e.model_name, e.created_at,
                       m.metric_value
                FROM metric_results m
                JOIN experiments e ON e.id = m.experiment_id
                WHERE m.sample_type = 'test' AND m.metric_name = ?
                ORDER BY e.created_at
                """,
                (metric_name,),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def delete_experiment(self, experiment_id: int) -> bool:
        """Удаляет эксперимент вместе с зависимыми метриками и артефактами реестра."""
        with self.connection() as connection:
            cursor = connection.execute(
                "DELETE FROM experiments WHERE id = ?",
                (int(experiment_id),),
            )
            deleted = cursor.rowcount > 0
        if deleted:
            self.log_event("experiment_deleted", {"experiment_id": experiment_id})
        return deleted

    def export_table(self, table_name: str) -> pd.DataFrame:
        """Экспортирует разрешённую таблицу истории в DataFrame."""
        allowed = {
            "datasets",
            "dataset_features",
            "experiments",
            "model_registry",
            "metric_results",
            "feature_importance",
            "prediction_batches",
            "audit_log",
            "app_settings",
        }
        if table_name not in allowed:
            raise ValueError("Экспорт этой таблицы не разрешён.")
        with self.connection() as connection:
            return pd.read_sql_query(f"SELECT * FROM {table_name}", connection)

    def integrity_check(self) -> str:
        """Проверяет целостность SQLite-файла."""
        with self.connection() as connection:
            row = connection.execute("PRAGMA integrity_check").fetchone()
        return str(row[0])
