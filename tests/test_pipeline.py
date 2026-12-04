import json
import sys
from pathlib import Path
from subprocess import run

import pandas as pd
import pytest

from pipeline import load_data


@pytest.fixture
def training_config(tmp_path):
    config = json.loads((Path(__file__).parents[1] / "config.json").read_text())
    config["data"].update(features_path="features.parquet", churn_path="truth.csv")
    config["model"]["n_estimators"] = 5
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    features = pd.DataFrame({
        "subscriber_key": [f"subscriber_{i}" for i in range(60)],
        "total_calls": list(range(60)),
        "total_charge": [float(i % 3) for i in range(60)],
        "churn_day_index": [i % 2 for i in range(60)],
    })
    features.to_parquet(tmp_path / "features.parquet", index=False)
    labels = features[["subscriber_key", "churn_day_index"]].rename(
        columns={"churn_day_index": "churn"}
    )
    labels.to_csv(tmp_path / "truth.csv", index=False)
    return path


def test_train_and_repair_artifacts(training_config):
    def train():
        run([sys.executable, str(Path(__file__).parents[1] / "pipeline.py"),
             "--config", str(training_config)], check=True)

    train()
    directory = training_config.parent / "artifacts"
    metrics_path = directory / "metrics.json"
    manifest_path = directory / "manifest.json"
    assert json.loads((directory / "features.json").read_text()) == ["total_calls", "total_charge"]
    metrics = json.loads(metrics_path.read_text())
    assert [metrics[f"n_{split}"] for split in ("train", "val", "test")] == [36, 12, 12]
    for split in ("val", "test"):
        for metric in ("auc", "f1", "precision", "recall"):
            assert 0 <= metrics[f"{split}_{metric}"] <= 1
    manifest = manifest_path.read_bytes()
    modification_time = manifest_path.stat().st_mtime_ns
    train()
    assert manifest_path.stat().st_mtime_ns == modification_time
    metrics_path.write_text("{}")
    train()
    assert manifest_path.read_bytes() == manifest
    assert json.loads(metrics_path.read_text()) == metrics


def test_reject_duplicate_subscriber(training_config):
    root = training_config.parent
    features = root / "features.parquet"
    labels = pd.read_csv(root / "truth.csv")
    pd.concat([labels, labels.iloc[:1]]).to_csv(root / "truth.csv", index=False)
    with pytest.raises(pd.errors.MergeError, match="one-to-one"):
        load_data(root / "truth.csv", (features,), "2025-11-15")


def test_label_column_is_not_a_feature(training_config):
    root = training_config.parent
    features = root / "features.parquet"
    table = pd.read_parquet(features).assign(churn=1, churned=1)
    table.to_parquet(features, index=False)
    joined = load_data(root / "truth.csv", (features,), "2025-11-15")
    assert list(joined.columns) == ["subscriber_key", "total_calls", "total_charge", "churn"]
    assert joined["churn"].value_counts().to_dict() == {0: 30, 1: 30}
