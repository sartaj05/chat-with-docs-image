import pytest

from chat_with_docs.ai_guardrails import AiGuardrailError, guard_ai_request, estimate_tokens


def test_guardrail_returns_estimated_usage(monkeypatch):
    monkeypatch.setenv("GEMINI_INPUT_USD_PER_1M", "10")
    monkeypatch.setenv("GEMINI_OUTPUT_USD_PER_1M", "20")
    decision = guard_ai_request(["four words"], output_tokens=10)
    assert decision.estimated_input_tokens >= 1
    assert decision.estimated_cost_usd > 0
    assert estimate_tokens("1234") == 1


def test_guardrail_rejects_large_context(monkeypatch):
    monkeypatch.setenv("AI_MAX_CONTEXT_CHARS", "1000")
    with pytest.raises(AiGuardrailError, match="character limit"):
        guard_ai_request(["x" * 1001])


def test_guardrail_rejects_estimated_cost(monkeypatch):
    monkeypatch.setenv("GEMINI_INPUT_USD_PER_1M", "1000000")
    monkeypatch.setenv("AI_MAX_ESTIMATED_COST_USD", "0.1")
    with pytest.raises(AiGuardrailError, match="cost"):
        guard_ai_request(["x" * 1000])
