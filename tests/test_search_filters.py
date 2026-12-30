from langchain_core.documents import Document

import app


def test_advanced_search_filters_cover_metadata_ranges(monkeypatch):
    document = Document(
        page_content="invoice text",
        metadata={
            "file_name": "invoice.png",
            "file_type": "Image OCR",
            "ocr_confidence": 88.0,
            "connector_provider": "google_drive",
        },
    )
    monkeypatch.setattr(
        app,
        "load_file_metadata",
        lambda _: {
            "invoice.png": {
                "size_bytes": 2 * 1024 * 1024,
                "updated_at": "2026-12-20T10:00:00Z",
                "connector_provider": "google_drive",
            }
        },
    )

    assert app.document_matches_filters(
        "research",
        document,
        {
            "date_from": "2026-12-01",
            "date_to": "2026-12-31",
            "min_size_mb": 1,
            "max_size_mb": 3,
            "min_ocr_confidence": 80,
            "connector_source": "google_drive",
        },
    )
    assert not app.document_matches_filters(
        "research",
        document,
        {"date_from": "2027-01-01", "connector_source": "google_drive"},
    )
    assert not app.document_matches_filters(
        "research",
        document,
        {"min_ocr_confidence": 95, "connector_source": "google_drive"},
    )


def test_search_result_sort_can_order_filenames(monkeypatch):
    documents = [
        Document(page_content="z", metadata={"file_name": "zeta.txt", "final_score": 0.9}),
        Document(page_content="a", metadata={"file_name": "alpha.txt", "final_score": 0.1}),
    ]
    monkeypatch.setattr(app, "load_file_metadata", lambda _: {})

    ordered = app.sort_search_results("research", documents, "Filename A-Z")

    assert [item.metadata["file_name"] for item in ordered] == ["alpha.txt", "zeta.txt"]
