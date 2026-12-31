"""Low-cardinality counters for the operations dashboard."""

from __future__ import annotations

import os
from typing import Any, Dict

from chat_with_docs.workspace_features import read_json, write_json


def metrics_store_path() -> str:
    return os.getenv("METRICS_STORE_FILE", os.path.join(os.getenv("APP_DATA_DIR", "."), "metrics.json"))


def increment(name: str, value: float = 1.0, **labels: Any) -> Dict[str, Any]:
    path = metrics_store_path()
    records = read_json(path, {})
    if not isinstance(records, dict):
        records = {}
    label_text = ",".join(f"{key}={str(value)[:80]}" for key, value in sorted(labels.items()))
    key = f"{str(name)[:120]}|{label_text}"
    records[key] = float(records.get(key, 0.0)) + float(value)
    write_json(path, records)
    return {"metric": name, "labels": labels, "value": records[key]}


def snapshot() -> Dict[str, float]:
    value = read_json(metrics_store_path(), {})
    return {str(key): float(item) for key, item in value.items()} if isinstance(value, dict) else {}
