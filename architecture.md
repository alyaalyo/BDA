# Архитектура конвейера оттока

```mermaid
flowchart TD
    subgraph Sources["Источники данных"]
        DRIVE["Google Drive remote"]
        PARQUET["DVC · data/features.parquet"]
        SNAPSHOT["Снимок активных абонентов"]
        CDR["CDR raw и late_delivery"]
        LABELS["CSV с метками оттока"]
        DRIVE <-->|"dvc pull / dvc push после настройки"| PARQUET
    end

    subgraph Pipeline["Compose · pipeline"]
        BUILD["Агрегация событий CDR до среза"]
        CHECK["Хеш входов, настроек и кода"]
        JOIN["Объединение по subscriber_key и проверка данных"]
        SPLIT["Стратифицированное разбиение 60 / 20 / 20"]
        SCALE["StandardScaler обучается на train"]
        TRAIN["Random Forest обучается на train"]
        EVAL["ROC-AUC, F1, precision и recall на validation и test"]
        SAVE["Сохранение артефактов и манифеста"]
        EXPORT["Проверка файлов и запись метрик"]
        BUILD --> JOIN --> SPLIT --> SCALE --> TRAIN --> EVAL --> SAVE
    end

    PARQUET --> CHECK
    LABELS --> CHECK
    SNAPSHOT -.->|"Если нет Parquet"| CHECK
    CDR -.->|"Если нет Parquet"| CHECK
    CHECK -->|"Готовый Parquet"| JOIN
    CHECK -->|"Восстановление из CDR"| BUILD
    CHECK -->|"Хеш совпал, файлы целы"| EXPORT

    subgraph Storage["Файлы и аналитика"]
        MODEL["artifacts · best_model.pkl, scaler.pkl, features.json"]
        METRICS["artifacts · metrics.json и manifest.json"]
        DB["Compose · db · PostgreSQL model_runs"]
        BI["Compose · bi · Grafana"]
    end
    SAVE --> MODEL
    SAVE --> METRICS --> EXPORT --> DB --> BI
    MODEL --> EXPORT
    METRICS -.->|"Сверка при повторном запуске"| CHECK
```

Git хранит код, конфигурацию и DVC-указатель. DVC хранит содержимое Parquet в локальном кэше и поддерживает перенос в Google Drive. PostgreSQL хранит агрегированные метрики по хешу запуска. Grafana читает их из PostgreSQL. База должна пройти healthcheck до запуска пайплайна, а Grafana запускается после успешной записи метрик.
