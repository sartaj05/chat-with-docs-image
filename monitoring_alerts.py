"""Evaluate production metric snapshots against safe alert thresholds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_ALERT_RULES = {
    "error_rate_percent": 5.0,
    "retrieval_p95_ms": 2000.0,
    "queue_oldest_age_seconds": 300.0,
    "health_failures": 0,
    "monthly_cost_ratio": 0.8,
}


def evaluate_alerts(snapshot: Dict[str, Any], rules: Dict[str, float] | None = None) -> List[Dict[str, Any]]:
    thresholds = {**DEFAULT_ALERT_RULES, **(rules or {})}
    alerts: List[Dict[str, Any]] = []

    checks = [
        ("error_rate", float(snapshot.get("error_rate_percent", 0)), float(thresholds["error_rate_percent"]), "above"),
        ("retrieval_latency", float(snapshot.get("retrieval_p95_ms", 0)), float(thresholds["retrieval_p95_ms"]), "above"),
        ("queue_age", float(snapshot.get("queue_oldest_age_seconds", 0)), float(thresholds["queue_oldest_age_seconds"]), "above"),
        ("health_failures", float(snapshot.get("health_failures", 0)), float(thresholds["health_failures"]), "above"),
        ("monthly_cost", float(snapshot.get("monthly_cost_ratio", 0)), float(thresholds["monthly_cost_ratio"]), "above"),
    ]
    for name, value, threshold, _ in checks:
        if value > threshold:
            alerts.append({"name": name, "value": value, "threshold": threshold, "severity": "critical" if name in {"health_failures", "queue_age"} else "warning"})
    return alerts


def load_alert_rules(path: str | Path) -> Dict[str, float]:
    with open(path, "r", encoding="utf-8") as file:
        value = json.load(file)
    return {str(key): float(item) for key, item in value.items()}
