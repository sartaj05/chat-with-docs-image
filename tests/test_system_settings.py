import pytest

from chat_with_docs.system_settings import load_system_settings, save_system_settings


def test_system_settings_are_validated_and_persisted(tmp_path):
    path = tmp_path / "system_settings.json"
    saved = save_system_settings(
        str(path),
        {
            "ocr_review_threshold": 82,
            "processing_timeout_seconds": 300,
            "share_default_minutes": 120,
            "max_upload_size_mb": 100,
            "default_ai_provider": "Ollama Offline",
        },
    )

    assert saved["ocr_review_threshold"] == 82.0
    assert load_system_settings(str(path))["default_ai_provider"] == "Ollama Offline"


def test_system_settings_reject_unsafe_ranges(tmp_path):
    with pytest.raises(ValueError, match="OCR review threshold"):
        save_system_settings(str(tmp_path / "settings.json"), {"ocr_review_threshold": 101})
