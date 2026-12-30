"""Validated admin-controlled runtime settings for basic/local mode."""

from __future__ import annotations

from typing import Any, Dict

from chat_with_docs.workspace_features import read_json, utc_now_iso, write_json


DEFAULT_SYSTEM_SETTINGS: Dict[str, Any] = {
    "ocr_review_threshold": 70.0,
    "processing_timeout_seconds": 180,
    "share_default_minutes": 60,
    "max_upload_size_mb": 50,
    "default_ai_provider": "Gemini Cloud",
}


def load_system_settings(path: str) -> Dict[str, Any]:
    stored = read_json(path, {})
    if not isinstance(stored, dict):
        stored = {}
    return {**DEFAULT_SYSTEM_SETTINGS, **stored}


def validate_system_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    provider = str(settings.get("default_ai_provider", DEFAULT_SYSTEM_SETTINGS["default_ai_provider"]))
    if provider not in {"Gemini Cloud", "Ollama Offline"}:
        raise ValueError("Default AI provider must be Gemini Cloud or Ollama Offline.")
    validated = {
        "ocr_review_threshold": round(float(settings.get("ocr_review_threshold", 70)), 2),
        "processing_timeout_seconds": int(settings.get("processing_timeout_seconds", 180)),
        "share_default_minutes": int(settings.get("share_default_minutes", 60)),
        "max_upload_size_mb": int(settings.get("max_upload_size_mb", 50)),
        "default_ai_provider": provider,
    }
    if not 0 <= validated["ocr_review_threshold"] <= 100:
        raise ValueError("OCR review threshold must be between 0 and 100.")
    if not 30 <= validated["processing_timeout_seconds"] <= 3600:
        raise ValueError("Processing timeout must be between 30 and 3600 seconds.")
    if not 5 <= validated["share_default_minutes"] <= 10080:
        raise ValueError("Share link duration must be between 5 minutes and 7 days.")
    if not 1 <= validated["max_upload_size_mb"] <= 500:
        raise ValueError("Maximum upload size must be between 1 and 500 MB.")
    return validated


def save_system_settings(path: str, settings: Dict[str, Any]) -> Dict[str, Any]:
    validated = validate_system_settings(settings)
    write_json(path, {**validated, "updated_at": utc_now_iso()})
    return validated
