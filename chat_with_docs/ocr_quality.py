"""OCR quality metrics independent of the Streamlit UI."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable


def build_ocr_quality_report(documents: Iterable[Any], review_threshold: float = 70.0) -> Dict[str, Any]:
    files: Dict[str, Dict[str, Any]] = {}
    language_counts: Counter[str] = Counter()
    for document in documents or []:
        metadata = getattr(document, "metadata", {}) or {}
        confidence = metadata.get("ocr_confidence")
        if confidence is None and metadata.get("file_type") not in {"Image OCR", "Scanned PDF OCR"}:
            continue
        file_name = str(metadata.get("file_name", "Unknown"))
        item = files.setdefault(
            file_name,
            {
                "file_name": file_name,
                "confidences": [],
                "languages": set(),
                "warnings": set(),
                "corrected": False,
            },
        )
        try:
            value = float(confidence)
            item["confidences"].append(value)
        except (TypeError, ValueError):
            pass
        for language in metadata.get("ocr_languages", []) or []:
            clean_language = str(language).strip()
            if clean_language:
                item["languages"].add(clean_language)
                language_counts[clean_language] += 1
        warning = str(metadata.get("ocr_language_warning", "")).strip()
        if warning:
            item["warnings"].add(warning)
        item["corrected"] = item["corrected"] or bool(metadata.get("ocr_corrected"))

    report_files = []
    all_confidences = []
    for item in files.values():
        confidence = round(
            sum(item["confidences"]) / len(item["confidences"]),
            2,
        ) if item["confidences"] else 0.0
        all_confidences.extend(item["confidences"])
        report_files.append({
            "file_name": item["file_name"],
            "confidence": confidence,
            "needs_review": bool(item["confidences"]) and confidence < float(review_threshold),
            "corrected": item["corrected"],
            "languages": sorted(item["languages"]),
            "warnings": sorted(item["warnings"]),
        })
    report_files.sort(key=lambda item: (not item["needs_review"], item["file_name"].casefold()))
    return {
        "ocr_files": len(report_files),
        "average_confidence": round(sum(all_confidences) / len(all_confidences), 2) if all_confidences else 0.0,
        "low_confidence_files": sum(1 for item in report_files if item["needs_review"]),
        "corrected_files": sum(1 for item in report_files if item["corrected"]),
        "language_warnings": sum(1 for item in report_files if item["warnings"]),
        "languages": dict(language_counts),
        "files": report_files,
    }
