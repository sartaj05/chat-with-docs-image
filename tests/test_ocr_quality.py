from langchain_core.documents import Document

from chat_with_docs.ocr_quality import build_ocr_quality_report


def test_ocr_quality_report_identifies_review_files_and_languages():
    documents = [
        Document(
            page_content="low",
            metadata={
                "file_name": "scan.pdf",
                "file_type": "Scanned PDF OCR",
                "ocr_confidence": 62,
                "ocr_languages": ["eng", "hin"],
                "ocr_language_warning": "fra missing",
            },
        ),
        Document(
            page_content="high",
            metadata={
                "file_name": "receipt.png",
                "file_type": "Image OCR",
                "ocr_confidence": 94,
                "ocr_languages": ["eng"],
                "ocr_corrected": True,
            },
        ),
    ]

    report = build_ocr_quality_report(documents, review_threshold=70)

    assert report["ocr_files"] == 2
    assert report["low_confidence_files"] == 1
    assert report["corrected_files"] == 1
    assert report["language_warnings"] == 1
    assert report["languages"] == {"eng": 2, "hin": 1}
    assert report["files"][0]["file_name"] == "scan.pdf"
