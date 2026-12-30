from PIL import Image

import app


def test_ocr_language_status_reports_missing_packs(monkeypatch):
    monkeypatch.setattr(app.pytesseract, "get_languages", lambda config="": ["eng", "hin"])

    available, missing = app.get_ocr_language_status(["eng", "hin", "fra"])

    assert available == ["eng", "hin"]
    assert missing == ["fra"]
    assert "fra" in app.get_ocr_language_warning(["eng", "fra"])


def test_extract_ocr_text_uses_available_multilingual_language(monkeypatch):
    calls = {}
    monkeypatch.setattr(app.pytesseract, "get_languages", lambda config="": ["eng", "hin"])

    def fake_image_to_string(image, lang):
        calls["lang"] = lang
        return "नमस्ते"

    monkeypatch.setattr(app.pytesseract, "image_to_string", fake_image_to_string)

    text, used_layout, confidence, rows = app.extract_ocr_text(
        Image.new("RGB", (10, 10), "white"),
        layout_aware=False,
        languages=["eng", "hin"],
    )

    assert text == "नमस्ते"
    assert calls["lang"] == "eng+hin"
    assert used_layout is False
    assert confidence == 0.0
    assert rows == []
