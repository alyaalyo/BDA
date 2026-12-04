"""Передать проверенные метрики завершившегося запуска в PostgreSQL."""

import argparse
import fcntl
import json
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from pipeline import ARTIFACT_KEYS, LOCK_NAME, MANIFEST_NAME, artifacts_current


def publish_metrics(config_path):
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))["artifacts"]
    directory = config_path.parent / config["model_dir"]
    names = tuple(config[key] for key in ARTIFACT_KEYS)

    with (directory / LOCK_NAME).open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
        run_id = manifest["fingerprint"]
        if not artifacts_current(directory, names, run_id):
            raise ValueError("Комплект файлов не соответствует манифесту.")
        metrics = json.loads((directory / config["metrics_name"]).read_text(encoding="utf-8"))

    with psycopg.connect(connect_timeout=5) as connection:
        connection.execute(
            """
            INSERT INTO model_runs (fingerprint, metrics)
            VALUES (%s, %s)
            ON CONFLICT (fingerprint) DO UPDATE
            SET metrics = EXCLUDED.metrics, recorded_at = now()
            """,
            (run_id, Jsonb(metrics)),
        )
    print(f"Метрики записаны в PostgreSQL, запуск {run_id}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    publish_metrics(parser.parse_args().config)
