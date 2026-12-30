"""Backward-compatible migrations for search and file metadata JSON."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple


DEFAULT_SEARCH_FILTERS: Dict[str, Any] = {
    "file_type": "All file types",
    "filename": "",
    "page": None,
    "category": "All categories",
    "tag": "",
    "min_score": 0.0,
    "date_from": "",
    "date_to": "",
    "min_size_mb": 0.0,
    "max_size_mb": 0.0,
    "min_ocr_confidence": 0.0,
    "connector_source": "All sources",
    "sort_order": "Relevance",
}


def normalize_search_filters(filters: Dict[str, Any] | None) -> Dict[str, Any]:
    normalized = {**DEFAULT_SEARCH_FILTERS, **(filters or {})}
    normalized["page"] = int(normalized["page"]) if normalized.get("page") else None
    for field in ("min_score", "min_size_mb", "max_size_mb", "min_ocr_confidence"):
        try:
            normalized[field] = float(normalized.get(field, 0.0) or 0.0)
        except (TypeError, ValueError):
            normalized[field] = 0.0
    return normalized


def normalize_saved_search_records(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
    changed = False
    normalized = []
    for record in records if isinstance(records, list) else []:
        if not isinstance(record, dict):
            changed = True
            continue
        filters = normalize_search_filters(record.get("filters", {}))
        if filters != record.get("filters", {}):
            changed = True
        normalized.append({**record, "filters": filters})
    return normalized, changed


def migrate_file_metadata(
    collection_path: str | Path,
    documents: List[Dict[str, Any]],
    registry: Dict[str, Any],
) -> Tuple[Dict[str, Any], int]:
    """Backfill date/source fields for metadata created before advanced filters."""
    migrated = dict(registry) if isinstance(registry, dict) else {}
    file_documents: Dict[str, Dict[str, Any]] = {}
    for document in documents or []:
        metadata = document.get("metadata", {}) if isinstance(document, dict) else {}
        file_name = metadata.get("file_name") if isinstance(metadata, dict) else None
        if file_name and file_name not in file_documents:
            file_documents[str(file_name)] = metadata
    try:
        modified_at = datetime.fromtimestamp(
            os.path.getmtime(Path(collection_path) / "documents.json"),
            tz=timezone.utc,
        ).isoformat(timespec="seconds")
    except OSError:
        modified_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    count = 0
    for file_name, document_metadata in file_documents.items():
        item = dict(migrated.get(file_name, {}) or {})
        changed = False
        if not item.get("updated_at"):
            item["updated_at"] = document_metadata.get("connector_updated_at") or modified_at
            changed = True
        if not item.get("connector_provider"):
            item["connector_provider"] = document_metadata.get("connector_provider", "local")
            changed = True
        if changed:
            migrated[file_name] = item
            count += 1
    return migrated, count
