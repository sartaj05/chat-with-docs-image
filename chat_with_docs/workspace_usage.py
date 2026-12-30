"""Usage counters for local/basic workspace dashboards."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def _read_json(path: Path, default: Any) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return default


def append_model_usage(path: str | Path, record: Dict[str, Any], limit: int = 10000) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    records = _read_json(target, [])
    if not isinstance(records, list):
        records = []
    records.append({
        "provider": str(record.get("provider", "")),
        "model": str(record.get("model", "")),
        "operation": str(record.get("operation", "")),
        "estimated_cost_usd": float(record.get("estimated_cost_usd", 0) or 0),
        "total_tokens": int(record.get("total_tokens", 0) or 0),
        "created_at": record.get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    temporary = target.with_suffix(target.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(records[-max(1, limit):], file, ensure_ascii=False, indent=2)
    os.replace(temporary, target)


def _current_month_cost(records: Iterable[Dict[str, Any]], now: Optional[datetime] = None) -> float:
    current = now or datetime.now(timezone.utc)
    total = 0.0
    for record in records:
        try:
            created_at = datetime.fromisoformat(str(record.get("created_at", "")).replace("Z", "+00:00"))
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
            if (created_at.year, created_at.month) == (current.year, current.month):
                total += float(record.get("estimated_cost_usd", 0) or 0)
        except (TypeError, ValueError):
            continue
    return round(total, 8)


def calculate_local_usage(workspace_root: str | Path, now: Optional[datetime] = None) -> Dict[str, Any]:
    root = Path(workspace_root)
    collections_dir = root / "collections"
    storage_bytes = 0
    if root.is_dir():
        for path in root.rglob("*"):
            if path.is_file():
                try:
                    storage_bytes += path.stat().st_size
                except OSError:
                    continue

    document_chunks = 0
    pages = set()
    files = set()
    collections = 0
    if collections_dir.is_dir():
        for collection_dir in collections_dir.iterdir():
            if not collection_dir.is_dir():
                continue
            collections += 1
            documents = _read_json(collection_dir / "documents.json", [])
            if not isinstance(documents, list):
                continue
            document_chunks += len(documents)
            for item in documents:
                metadata = item.get("metadata", {}) if isinstance(item, dict) else {}
                if not isinstance(metadata, dict):
                    continue
                file_name = metadata.get("file_name")
                if file_name:
                    files.add((collection_dir.name, str(file_name)))
                page = metadata.get("page")
                pages.add((collection_dir.name, str(file_name), str(page) if page is not None else "__document__"))

    usage_records = _read_json(root / "model_usage.json", [])
    if not isinstance(usage_records, list):
        usage_records = []
    return {
        "storage_bytes": storage_bytes,
        "document_chunks": document_chunks,
        "pages": len(pages),
        "active_jobs": 0,
        "gemini_cost_usd_month": _current_month_cost(usage_records, now=now),
        "collections": collections,
        "files": len(files),
        "model_requests_month": sum(
            1
            for record in usage_records
            if str(record.get("created_at", ""))[:7] == (now or datetime.now(timezone.utc)).strftime("%Y-%m")
        ),
    }
