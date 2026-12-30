"""Permission-aware connector manifest validation for external document sync."""

from __future__ import annotations

from typing import Any, Dict, List


SUPPORTED_CONNECTOR_PROVIDERS = {"google_drive", "dropbox", "onedrive"}


def sync_connector_manifest(manifest: Dict[str, Any], workspace_id: str) -> Dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValueError("Connector manifest must be a JSON object.")
    provider = str(manifest.get("provider", "")).strip().lower()
    if provider not in SUPPORTED_CONNECTOR_PROVIDERS:
        raise ValueError(f"Unsupported connector provider: {provider or 'unknown'}")
    manifest_workspace = str(manifest.get("workspace_id", "")).strip()
    if manifest_workspace != str(workspace_id).strip():
        raise PermissionError("Connector manifest does not belong to the active workspace.")
    collection = str(manifest.get("collection", "connector-sync")).strip() or "connector-sync"
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for item in manifest.get("items", []) or []:
        if not isinstance(item, dict):
            rejected.append({"reason": "item is not an object"})
            continue
        permissions = {str(permission).lower() for permission in item.get("permissions", []) or []}
        if "read" not in permissions:
            rejected.append({"id": item.get("id"), "name": item.get("name"), "reason": "read permission missing"})
            continue
        text = str(item.get("text", ""))
        name = str(item.get("name", item.get("id", "connector-document"))).strip()
        if not name or not text.strip():
            rejected.append({"id": item.get("id"), "name": name, "reason": "name or text missing"})
            continue
        accepted.append({
            "id": str(item.get("id", name)),
            "name": name,
            "text": text,
            "permissions": sorted(permissions),
            "updated_at": item.get("updated_at", ""),
        })
    return {
        "provider": provider,
        "collection": collection,
        "accepted": accepted,
        "rejected": rejected,
    }
