"""Permission-aware external document connectors.

The manifest path remains useful for offline imports.  The OAuth adapters in
this module keep provider tokens out of the document index and normalize the
readable files from each provider into the same manifest shape.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List


SUPPORTED_CONNECTOR_PROVIDERS = {"google_drive", "dropbox", "onedrive"}


@dataclass(frozen=True)
class OAuthConnectorConfig:
    provider: str
    authorization_endpoint: str
    token_endpoint: str
    scope: str
    client_id_env: str
    client_secret_env: str
    redirect_uri_env: str


def _onedrive_tenant() -> str:
    return os.getenv("ONEDRIVE_TENANT_ID", "common").strip() or "common"


def get_oauth_config(provider: str) -> OAuthConnectorConfig:
    provider = str(provider or "").strip().lower()
    configs = {
        "google_drive": OAuthConnectorConfig(
            provider="google_drive",
            authorization_endpoint="https://accounts.google.com/o/oauth2/v2/auth",
            token_endpoint="https://oauth2.googleapis.com/token",
            scope="https://www.googleapis.com/auth/drive.readonly",
            client_id_env="GOOGLE_DRIVE_CLIENT_ID",
            client_secret_env="GOOGLE_DRIVE_CLIENT_SECRET",
            redirect_uri_env="CONNECTOR_OAUTH_REDIRECT_URI",
        ),
        "dropbox": OAuthConnectorConfig(
            provider="dropbox",
            authorization_endpoint="https://www.dropbox.com/oauth2/authorize",
            token_endpoint="https://api.dropboxapi.com/oauth2/token",
            scope="files.content.read files.metadata.read",
            client_id_env="DROPBOX_CLIENT_ID",
            client_secret_env="DROPBOX_CLIENT_SECRET",
            redirect_uri_env="CONNECTOR_OAUTH_REDIRECT_URI",
        ),
        "onedrive": OAuthConnectorConfig(
            provider="onedrive",
            authorization_endpoint=(
                f"https://login.microsoftonline.com/{_onedrive_tenant()}/oauth2/v2.0/authorize"
            ),
            token_endpoint=(
                f"https://login.microsoftonline.com/{_onedrive_tenant()}/oauth2/v2.0/token"
            ),
            scope="Files.Read User.Read offline_access",
            client_id_env="ONEDRIVE_CLIENT_ID",
            client_secret_env="ONEDRIVE_CLIENT_SECRET",
            redirect_uri_env="CONNECTOR_OAUTH_REDIRECT_URI",
        ),
    }
    if provider not in configs:
        raise ValueError(f"Unsupported connector provider: {provider or 'unknown'}")
    return configs[provider]


def oauth_configuration_gaps(provider: str) -> List[str]:
    config = get_oauth_config(provider)
    gaps = [name for name in (config.client_id_env, config.redirect_uri_env) if not os.getenv(name, "").strip()]
    if provider != "dropbox" and os.getenv(config.client_secret_env, "").strip() == "":
        # PKCE works without a secret for public clients, so this is guidance,
        # not a hard requirement.
        gaps.append(f"{config.client_secret_env} (optional for PKCE public clients)")
    return gaps


def create_pkce_state() -> Dict[str, str]:
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode("ascii")).digest()
    ).rstrip(b"=").decode("ascii")
    return {
        "state": secrets.token_urlsafe(32),
        "code_verifier": verifier,
        "code_challenge": challenge,
    }


def build_authorization_url(
    provider: str,
    redirect_uri: str,
    state: str,
    code_challenge: str,
) -> str:
    config = get_oauth_config(provider)
    client_id = os.getenv(config.client_id_env, "").strip()
    if not client_id:
        raise ValueError(f"{config.client_id_env} is not configured.")
    if not redirect_uri.strip():
        raise ValueError("CONNECTOR_OAUTH_REDIRECT_URI is not configured.")
    params = {
        "client_id": client_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": config.scope,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    if provider == "google_drive":
        params.update({"access_type": "offline", "prompt": "consent"})
    elif provider == "dropbox":
        params["token_access_type"] = "offline"
    return config.authorization_endpoint + "?" + urllib.parse.urlencode(params)


def _json_request(
    method: str,
    url: str,
    *,
    headers: Dict[str, str] | None = None,
    data: Dict[str, Any] | None = None,
    json_body: bool = False,
) -> Dict[str, Any]:
    payload = None
    request_headers = {"Accept": "application/json", **(headers or {})}
    if data is not None:
        if json_body:
            payload = json.dumps(data).encode("utf-8")
            request_headers.setdefault("Content-Type", "application/json")
        else:
            payload = urllib.parse.urlencode(data).encode("utf-8")
            request_headers.setdefault("Content-Type", "application/x-www-form-urlencoded")
    request = urllib.request.Request(url, data=payload, headers=request_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Connector request failed ({error.code}): {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Connector request failed: {error.reason}") from error
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("Connector returned an invalid JSON response.") from error


def exchange_oauth_code(
    provider: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
) -> Dict[str, Any]:
    config = get_oauth_config(provider)
    if not code.strip() or not code_verifier.strip():
        raise ValueError("An OAuth authorization code and PKCE verifier are required.")
    data = {
        "code": code,
        "client_id": os.getenv(config.client_id_env, "").strip(),
        "grant_type": "authorization_code",
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier,
    }
    client_secret = os.getenv(config.client_secret_env, "").strip()
    if client_secret:
        data["client_secret"] = client_secret
    token = _json_request("POST", config.token_endpoint, data=data)
    if not token.get("access_token"):
        raise RuntimeError("OAuth provider did not return an access token.")
    return token


def refresh_oauth_token(provider: str, refresh_token: str) -> Dict[str, Any]:
    config = get_oauth_config(provider)
    if not refresh_token.strip():
        raise ValueError("A refresh token is required.")
    data = {
        "refresh_token": refresh_token,
        "client_id": os.getenv(config.client_id_env, "").strip(),
        "grant_type": "refresh_token",
    }
    client_secret = os.getenv(config.client_secret_env, "").strip()
    if client_secret:
        data["client_secret"] = client_secret
    token = _json_request("POST", config.token_endpoint, data=data)
    if not token.get("access_token"):
        raise RuntimeError("OAuth provider did not return a refreshed access token.")
    return token


def _authorized_json(url: str, access_token: str) -> Dict[str, Any]:
    return _json_request("GET", url, headers={"Authorization": f"Bearer {access_token}"})


def _authorized_bytes(
    url: str,
    access_token: str,
    headers: Dict[str, str] | None = None,
) -> bytes:
    request_headers = {"Authorization": f"Bearer {access_token}", **(headers or {})}
    request = urllib.request.Request(url, headers=request_headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Connector download failed ({error.code}): {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Connector download failed: {error.reason}") from error


def _text_from_bytes(data: bytes) -> str:
    return data.decode("utf-8", errors="replace").replace("\x00", "").strip()


def _google_drive_manifest(access_token: str, workspace_id: str, collection: str) -> Dict[str, Any]:
    fields = "files(id,name,mimeType,modifiedTime,size,capabilities,trashed)"
    query = "trashed = false"
    url = "https://www.googleapis.com/drive/v3/files?" + urllib.parse.urlencode({
        "q": query,
        "pageSize": 1000,
        "fields": fields,
        "orderBy": "modifiedTime desc",
    })
    response = _authorized_json(url, access_token)
    items = []
    for item in response.get("files", []):
        if item.get("trashed") or not item.get("capabilities", {}).get("canDownload", False):
            continue
        file_id = item.get("id")
        mime = item.get("mimeType", "")
        if mime.startswith("application/vnd.google-apps"):
            export_url = (
                f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}/export?"
                + urllib.parse.urlencode({"mimeType": "text/plain"})
            )
            payload = _authorized_bytes(export_url, access_token)
        else:
            download_url = f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}?alt=media"
            payload = _authorized_bytes(download_url, access_token)
        text = _text_from_bytes(payload)
        if text:
            items.append({
                "id": file_id,
                "name": item.get("name", file_id),
                "text": text,
                "permissions": ["read"],
                "updated_at": item.get("modifiedTime", ""),
            })
    return {"provider": "google_drive", "workspace_id": workspace_id, "collection": collection, "items": items}


def _dropbox_manifest(access_token: str, workspace_id: str, collection: str) -> Dict[str, Any]:
    response = _json_request(
        "POST",
        "https://api.dropboxapi.com/2/files/list_folder",
        headers={"Authorization": f"Bearer {access_token}"},
        data={"path": "", "recursive": True},
        json_body=True,
    )
    items = []
    for item in response.get("entries", []):
        if item.get(".tag") != "file":
            continue
        path = item.get("path_lower") or item.get("path_display")
        if not path:
            continue
        payload = _authorized_bytes(
            "https://content.dropboxapi.com/2/files/download",
            access_token,
            {"Dropbox-API-Arg": json.dumps({"path": path})},
        )
        text = _text_from_bytes(payload)
        if text:
            items.append({
                "id": item.get("id", path),
                "name": item.get("name", path.rsplit("/", 1)[-1]),
                "text": text,
                "permissions": ["read"],
                "updated_at": item.get("server_modified", ""),
            })
    return {"provider": "dropbox", "workspace_id": workspace_id, "collection": collection, "items": items}


def _onedrive_manifest(access_token: str, workspace_id: str, collection: str) -> Dict[str, Any]:
    url = (
        "https://graph.microsoft.com/v1.0/me/drive/root/children?"
        + urllib.parse.urlencode({"$select": "id,name,file,lastModifiedDateTime,@microsoft.graph.downloadUrl,size", "$top": "999"})
    )
    response = _authorized_json(url, access_token)
    items = []
    for item in response.get("value", []):
        if not item.get("file"):
            continue
        download_url = item.get("@microsoft.graph.downloadUrl")
        if not download_url:
            continue
        payload = _authorized_bytes(download_url, access_token)
        text = _text_from_bytes(payload)
        if text:
            items.append({
                "id": item.get("id", item.get("name")),
                "name": item.get("name", "onedrive-document"),
                "text": text,
                "permissions": ["read"],
                "updated_at": item.get("lastModifiedDateTime", ""),
            })
    return {"provider": "onedrive", "workspace_id": workspace_id, "collection": collection, "items": items}


def fetch_oauth_manifest(
    provider: str,
    access_token: str,
    workspace_id: str,
    collection: str,
) -> Dict[str, Any]:
    if not access_token.strip():
        raise ValueError("An OAuth access token is required.")
    provider = str(provider or "").strip().lower()
    if provider == "google_drive":
        return _google_drive_manifest(access_token, workspace_id, collection)
    if provider == "dropbox":
        return _dropbox_manifest(access_token, workspace_id, collection)
    if provider == "onedrive":
        return _onedrive_manifest(access_token, workspace_id, collection)
    raise ValueError(f"Unsupported connector provider: {provider or 'unknown'}")


def sync_oauth_connector(
    provider: str,
    access_token: str,
    workspace_id: str,
    collection: str,
    since: str = "",
) -> Dict[str, Any]:
    manifest = fetch_oauth_manifest(provider, access_token, workspace_id, collection)
    if since:
        from chat_with_docs.connector_scheduler import filter_manifest_delta
        manifest = filter_manifest_delta(manifest, since)
    report = sync_connector_manifest(manifest, workspace_id)
    report["delta"] = bool(since)
    report["since"] = since
    return report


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
