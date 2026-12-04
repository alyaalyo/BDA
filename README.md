# Прогнозирование оттока абонентов

Random Forest оценивает вероятность оттока по числу событий CDR, длительности, объёму трафика и начислениям. Признаки на дату среза объединяются с метками по `subscriber_key`. Стратифицированное разбиение train / validation / test составляет 60 / 20 / 20. StandardScaler обучается только на train. [Схема архитектуры](architecture.md).

## Подготовка данных

| Путь | Содержимое |
| --- | --- |
| `data/features.parquet` | Версионируемые в DVC числовые признаки, одна строка на абонента |
| `data/out/reference/churn_truth.csv` | Метки, одна строка на абонента. Целевой столбец `churn` или `churned`, значения 0/1 или False/True |
| `data/out/raw/dictionaries/subscribers_snapshot_2025-11-15.csv` | Снимок абонентов для восстановления признаков |
| `data/out/{raw,late_delivery}/cdr/dt=*/cdr.csv` | Исходные и уточнённые разделы CDR |

Метки поставляются отдельно с учебным архивом. Для запуска с этим архивом распакуйте каталог `out` в `data`.

```bash
mkdir -p data
unzip -n /путь/к/out.zip 'out/*' -d data
```

Если Parquet отсутствует, конвейер рассчитывает признаки по активным абонентам и событиям до 15.11.2025. Разделы читаются по 16.11.2025 включительно, при совпадении дат приоритет у `late_delivery`. Если Parquet сохранился из предыдущей версии проекта, его можно скопировать из `data/processed/features.parquet` в `data/features.parquet`.

### Google Drive и DVC

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install dvc dvc-gdrive
export DVC_SITE_CACHE_DIR="$PWD/.dvc/tmp/site-cache"
dvc remote list
```

DVC инициализирован, `data/features.parquet.dvc` фиксирует хеш набора признаков. В `.dvc/config` задан remote `gdrive` с заполнителем идентификатора. Для своей копии укажите ID из URL папки Google Drive. Сохраните настройку локально и пройдите авторизацию при первом обращении к хранилищу.

```bash
dvc remote modify --local gdrive url 'gdrive://ИДЕНТИФИКАТОР_ПАПКИ'
dvc pull data/features.parquet.dvc
```

`dvc pull` скачивает версию, когда её разместили в указанной папке. Если файлы уже на компьютере, можно запустить конвейер сразу. Для обновления версии после изменения Parquet выполните `dvc add data/features.parquet` и сохраните указатель `.dvc` и правила игнорирования в Git. Отправка данных в Drive выполняется отдельной командой `dvc push data/features.parquet.dvc`. Для пользовательского OAuth можно задать `gdrive_client_id` и `gdrive_client_secret` через `dvc remote modify --local`. [Настройка Google Drive в документации DVC](https://doc.dvc.org/user-guide/data-management/remote-storage/google-drive).

## Запуск в Docker Compose

Требуются Docker Engine и Docker Compose v2 или новее. Выполните из корня репозитория.

```bash
docker compose up --build
```

`db` готовит PostgreSQL, `pipeline` обучает модель и записывает агрегированные метрики в `model_runs`, `bi` открывает [дашборд Grafana](http://127.0.0.1:3300/d/churn-metrics). Код завершения `0` для одноразового сервиса `pipeline` означает успешное выполнение. На дашборде доступны ROC-AUC, F1, precision и recall на validation и test, а также история запусков. Grafana слушает только локальный интерфейс и читает метрики через роль с правами SELECT. Демонстрационные пароли заданы в конфигурации Compose. Порт можно изменить командой `BI_PORT=3301 docker compose up --build`.

```bash
docker compose ps -a
docker compose logs pipeline
docker compose down
```

Результаты PostgreSQL сохраняются в томе `pg_data`. Файлы модели и журнал остаются в `artifacts/` на хосте.

## Запуск и тесты на Python

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python pipeline.py --config config.json
python -m pytest -q
```

Пути, даты, размеры выборок, порог (0,5 по умолчанию) и гиперпараметры задаются в `config.json`. При совпадении хеша запуска и контрольных сумм артефактов обучение пропускается. При изменении или повреждении файлов происходит переобучение. Перед обучением проверяются пустые и повторяющиеся ключи, наличие числовых признаков и представительство обоих классов в каждой выборке.

[GitHub Actions](.github/workflows/ci.yml) на каждый push запускает тесты на синтетических данных, проверяет Compose и собирает образ с тегом SHA коммита. Доступ к Drive для CI не требуется.

## Артефакты

| Файл | Содержимое |
| --- | --- |
| `artifacts/best_model.pkl` | Обученный Random Forest |
| `artifacts/scaler.pkl` | Обученный StandardScaler |
| `artifacts/features.json` | Порядок признаков для предсказаний |
| `artifacts/metrics.json` | Метрики, размеры выборок, число признаков, seed и порог |
| `artifacts/manifest.json` | Хеш запуска и контрольные суммы выходных файлов |
| `artifacts/pipeline.log` | Этапы, длительность обучения и ошибки |

Базовый прогон с четырьмя признаками даёт на тестовой выборке ROC-AUC 0,550 и F1 0,011. Качество ограничивает применение модели для отбора абонентов в кампанию удержания.

[Презентация защиты](defense.pptx) · [Репозиторий GitHub](https://github.com/alyaalyo/BDA)
