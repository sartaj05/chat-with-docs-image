"""Small, dependency-free persistence helpers for workspace features.

The Streamlit app uses these helpers for local/basic mode. Keeping the file
format simple makes backups portable and lets the same behavior work before
PostgreSQL/R2 are provisioned.
"""

from __future__ import annotations

import hashlib
import json
import os
import difflib
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: str | Path, default: Any) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def document_file_manifest(raw_documents: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for item in raw_documents:
        metadata = item.get("metadata", {}) or {}
        file_name = str(metadata.get("file_name", "Unknown"))
        entry = grouped.setdefault(
            file_name,
            {
                "file_name": file_name,
                "file_type": metadata.get("file_type", "Unknown"),
                "chunks": 0,
                "pages": set(),
                "content": [],
            },
        )
        entry["chunks"] += 1
        if metadata.get("page") is not None:
            entry["pages"].add(str(metadata["page"]))
        entry["content"].append(str(item.get("page_content", "")))

    manifest = []
    for entry in grouped.values():
        manifest.append(
            {
                "file_name": entry["file_name"],
                "file_type": entry["file_type"],
                "chunks": entry["chunks"],
                "pages": sorted(entry["pages"]),
                "content_sha256": sha256_bytes("\n".join(entry["content"]).encode("utf-8")),
            }
        )
    return sorted(manifest, key=lambda item: item["file_name"])


def append_collection_version(
    path: str | Path,
    raw_documents: List[Dict[str, Any]],
    reason: str = "index",
    max_versions: int = 20,
) -> Dict[str, Any]:
    versions = read_json(path, [])
    if not isinstance(versions, list):
        versions = []
    version_number = (versions[-1].get("version_number", 0) if versions else 0) + 1
    version = {
        "version_id": f"v{version_number}-{hashlib.sha256(utc_now_iso().encode()).hexdigest()[:8]}",
        "version_number": version_number,
        "created_at": utc_now_iso(),
        "reason": reason,
        "document_count": len(raw_documents),
        "files": document_file_manifest(raw_documents),
        "documents": raw_documents,
    }
    versions.append(version)
    write_json(path, versions[-max(1, max_versions):])
    return version


def list_collection_versions(path: str | Path) -> List[Dict[str, Any]]:
    versions = read_json(path, [])
    return versions if isinstance(versions, list) else []


def compare_version_manifests(previous: List[Dict[str, Any]], current: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    previous_by_name = {item.get("file_name"): item for item in previous if item.get("file_name")}
    current_by_name = {item.get("file_name"): item for item in current if item.get("file_name")}
    return {
        "added": sorted(set(current_by_name) - set(previous_by_name)),
        "removed": sorted(set(previous_by_name) - set(current_by_name)),
        "changed": sorted(
            name for name in set(previous_by_name).intersection(current_by_name)
            if previous_by_name[name].get("content_sha256") != current_by_name[name].get("content_sha256")
        ),
        "unchanged": sorted(
            name for name in set(previous_by_name).intersection(current_by_name)
            if previous_by_name[name].get("content_sha256") == current_by_name[name].get("content_sha256")
        ),
    }


def build_version_restore_preview(
    previous: Dict[str, Any] | None,
    current: Dict[str, Any],
    max_diff_chars: int = 20000,
) -> Dict[str, Any]:
    """Build a bounded file and text diff before a version restore."""
    previous = previous or {"files": [], "documents": []}
    changes = compare_version_manifests(previous.get("files", []), current.get("files", []))

    def file_text(version: Dict[str, Any], file_name: str) -> str:
        return "\n\n".join(
            str(item.get("page_content", ""))
            for item in version.get("documents", []) or []
            if isinstance(item, dict)
            and isinstance(item.get("metadata"), dict)
            and item["metadata"].get("file_name") == file_name
        )

    diffs = {}
    for file_name in changes["changed"]:
        diff = "".join(
            difflib.unified_diff(
                file_text(previous, file_name).splitlines(True),
                file_text(current, file_name).splitlines(True),
                fromfile=f"current/{file_name}",
                tofile=f"restore/{file_name}",
            )
        )
        diffs[file_name] = diff[:max(1000, int(max_diff_chars))]
    return {"changes": changes, "diffs": diffs}


def restore_collection_version(path: str | Path, version_id: str) -> Optional[List[Dict[str, Any]]]:
    for version in list_collection_versions(path):
        if version.get("version_id") == version_id:
            documents = version.get("documents")
            return documents if isinstance(documents, list) else None
    return None


def duplicate_uploads(
    existing_metadata: Dict[str, Dict[str, Any]],
    incoming_hashes: Dict[str, str],
) -> Dict[str, str]:
    known = {
        str(item.get("sha256")): file_name
        for file_name, item in existing_metadata.items()
        if isinstance(item, dict) and item.get("sha256")
    }
    return {
        file_name: known[digest]
        for file_name, digest in incoming_hashes.items()
        if digest in known and known[digest] != file_name
    }


def upsert_named_search(
    path: str | Path,
    name: str,
    query: str,
    filters: Dict[str, Any],
    collection_name: str,
    search_mode: str,
) -> Dict[str, Any]:
    searches = read_json(path, [])
    if not isinstance(searches, list):
        searches = []
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Saved search name is required.")
    record = {
        "search_id": hashlib.sha256(f"{collection_name}|{clean_name}".encode()).hexdigest()[:24],
        "name": clean_name,
        "query": query.strip(),
        "filters": filters,
        "collection_name": collection_name,
        "search_mode": search_mode,
        "updated_at": utc_now_iso(),
    }
    replaced = False
    for index, existing in enumerate(searches):
        if existing.get("search_id") == record["search_id"]:
            searches[index] = record
            replaced = True
            break
    if not replaced:
        searches.append(record)
    write_json(path, searches)
    return record


def upsert_bookmark(path: str | Path, bookmark: Dict[str, Any]) -> Dict[str, Any]:
    bookmarks = read_json(path, [])
    if not isinstance(bookmarks, list):
        bookmarks = []
    identity = "|".join(
        str(bookmark.get(key, ""))
        for key in ("collection_name", "file_name", "page", "chunk")
    )
    record = {
        **bookmark,
        "bookmark_id": hashlib.sha256(identity.encode()).hexdigest()[:24],
        "created_at": bookmark.get("created_at") or utc_now_iso(),
    }
    bookmarks = [item for item in bookmarks if item.get("bookmark_id") != record["bookmark_id"]]
    bookmarks.append(record)
    write_json(path, bookmarks)
    return record


def remove_record(path: str | Path, record_id: str, key: str) -> bool:
    records = read_json(path, [])
    if not isinstance(records, list):
        return False
    filtered = [item for item in records if item.get(key) != record_id]
    changed = len(filtered) != len(records)
    if changed:
        write_json(path, filtered)
    return changed


def save_comparison(path: str | Path, record: Dict[str, Any]) -> Dict[str, Any]:
    comparisons = read_json(path, [])
    if not isinstance(comparisons, list):
        comparisons = []
    identity = "|".join(
        str(record.get(key, ""))
        for key in ("old_name", "new_name", "old_sha256", "new_sha256")
    )
    saved = {
        **record,
        "comparison_id": hashlib.sha256(identity.encode()).hexdigest()[:24],
        "created_at": record.get("created_at") or utc_now_iso(),
    }
    comparisons = [item for item in comparisons if item.get("comparison_id") != saved["comparison_id"]]
    comparisons.append(saved)
    write_json(path, comparisons[-50:])
    return saved


def verify_backup(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with zipfile.ZipFile(path, "r") as archive:
        bad_member = archive.testzip()
        names = archive.namelist()
        required = {"documents.json"}
        missing = sorted(required - set(names))
        return {
            "valid": bad_member is None and not missing,
            "file_count": len(names),
            "missing": missing,
            "bad_member": bad_member,
        }
