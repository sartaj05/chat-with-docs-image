from types import SimpleNamespace

from chat_with_docs.observability import extract_usage_metadata, record_model_usage


def test_extract_usage_metadata_supports_gemini_fields():
    response = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=25,
            total_token_count=125,
        )
    )

    assert extract_usage_metadata(response) == {
        "input_tokens": 100,
        "output_tokens": 25,
        "total_tokens": 125,
    }


def test_model_usage_estimates_configured_cost(monkeypatch):
    monkeypatch.setenv("GEMINI_INPUT_USD_PER_1M", "1.0")
    monkeypatch.setenv("GEMINI_OUTPUT_USD_PER_1M", "2.0")

    usage = record_model_usage(
        provider="Gemini",
        model="gemini-test",
        operation="chat_generate",
        usage={"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
        latency_ms=125.5,
    )

    assert usage["total_tokens"] == 1500
    assert usage["estimated_cost_usd"] == 0.002
    assert usage["latency_ms"] == 125.5
