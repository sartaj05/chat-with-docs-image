"""Offline scoring command for the versioned RAG evaluation dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List

from chat_with_docs.rag_quality import validate_citations


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_dataset(path: str | Path) -> List[Dict[str, Any]]:
    dataset = load_json(path)
    if not isinstance(dataset, list):
        raise ValueError("Evaluation dataset must be a JSON array.")
    for case in dataset:
        if not isinstance(case, dict) or not case.get("id") or not case.get("question"):
            raise ValueError("Each evaluation case needs an id and question.")
    return dataset


def source_id(source: Any) -> str:
    if isinstance(source, dict):
        if source.get("id"):
            return str(source["id"])
        metadata = source.get("metadata", {}) or {}
        return "|".join([
            str(metadata.get("file_name", "")),
            str(metadata.get("page", "")),
            str(metadata.get("chunk", "")),
        ])
    metadata = getattr(source, "metadata", {}) or {}
    return "|".join([
        str(metadata.get("file_name", "")),
        str(metadata.get("page", "")),
        str(metadata.get("chunk", "")),
    ])


def _keyword_recall(answer: str, keywords: Iterable[str]) -> float:
    clean_answer = str(answer or "").lower()
    expected = [str(keyword).lower().strip() for keyword in keywords if str(keyword).strip()]
    if not expected:
        return 1.0
    return sum(keyword in clean_answer for keyword in expected) / len(expected)


def score_case(case: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    expected_sources = {str(item) for item in case.get("expected_sources", [])}
    case_documents = case.get("documents", [])
    result_documents = result.get("source_documents") or case_documents
    retrieved_sources = {
        str(item)
        for item in result.get("retrieved_sources", [])
    }
    if not retrieved_sources:
        retrieved_sources = {source_id(item) for item in result_documents}

    retrieval_recall = (
        len(expected_sources.intersection(retrieved_sources)) / len(expected_sources)
        if expected_sources
        else 1.0
    )
    answer = str(result.get("answer", ""))
    citation_validation = validate_citations(answer, result_documents)
    cited_sources = {
        source_id(result_documents[number - 1])
        for number in citation_validation["cited_numbers"]
        if 1 <= number <= len(result_documents)
    }
    citation_precision = (
        len(cited_sources.intersection(expected_sources)) / len(cited_sources)
        if cited_sources
        else 0.0
    )
    groundedness = (
        1.0 - (
            len(citation_validation["potentially_unsupported"])
            / max(1, len(citation_validation["cited_numbers"]))
        )
        if citation_validation["cited_numbers"]
        else 0.0
    )
    return {
        "case_id": case["id"],
        "retrieval_recall": round(retrieval_recall, 3),
        "citation_precision": round(citation_precision, 3),
        "groundedness": round(max(0.0, groundedness), 3),
        "answer_keyword_recall": round(
            _keyword_recall(answer, case.get("expected_answer_keywords", [])),
            3,
        ),
        "citation_status": citation_validation["status"],
        "latency_ms": float(result.get("latency_ms", 0.0) or 0.0),
    }


def evaluate_results(
    dataset: List[Dict[str, Any]],
    results: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    results_by_id = {str(item.get("case_id")): item for item in results}
    scores = [
        score_case(case, results_by_id.get(case["id"], {}))
        for case in dataset
    ]
    metric_names = [
        "retrieval_recall",
        "citation_precision",
        "groundedness",
        "answer_keyword_recall",
    ]
    summary = {
        metric: round(mean(score[metric] for score in scores), 3)
        if scores else 0.0
        for metric in metric_names
    }
    summary["average_latency_ms"] = round(
        mean(score["latency_ms"] for score in scores), 2
    ) if scores else 0.0
    return {"summary": summary, "cases": scores}


def metric_failures(summary: Dict[str, Any], minimums: Dict[str, float]) -> List[str]:
    return [
        f"{metric}={summary.get(metric, 0.0)} is below minimum {minimum}"
        for metric, minimum in minimums.items()
        if float(summary.get(metric, 0.0)) < float(minimum)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Score RAG retrieval and citation results.")
    parser.add_argument(
        "--dataset",
        default="evaluation/rag_cases.json",
        help="Path to the versioned evaluation dataset.",
    )
    parser.add_argument(
        "--results",
        help="Path to JSON results produced by an app or evaluation harness.",
    )
    parser.add_argument("--min-retrieval-recall", type=float, default=None)
    parser.add_argument("--min-citation-precision", type=float, default=None)
    parser.add_argument("--min-groundedness", type=float, default=None)
    parser.add_argument("--min-answer-keyword-recall", type=float, default=None)
    args = parser.parse_args()
    dataset = load_dataset(args.dataset)
    if not args.results:
        print(json.dumps({
            "dataset": args.dataset,
            "cases": len(dataset),
            "message": "Dataset loaded. Supply --results to calculate quality metrics.",
        }, indent=2))
        return 0
    results = load_json(args.results)
    if not isinstance(results, list):
        raise ValueError("Evaluation results must be a JSON array.")
    report = evaluate_results(dataset, results)
    print(json.dumps(report, indent=2))
    minimums = {
        metric: value
        for metric, value in {
            "retrieval_recall": args.min_retrieval_recall,
            "citation_precision": args.min_citation_precision,
            "groundedness": args.min_groundedness,
            "answer_keyword_recall": args.min_answer_keyword_recall,
        }.items()
        if value is not None
    }
    failures = metric_failures(report["summary"], minimums)
    if failures:
        print("RAG evaluation gate failed: " + "; ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
