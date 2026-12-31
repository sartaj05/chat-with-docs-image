import pytest

from chat_with_docs.ai_failover import ProviderCircuitBreaker


def test_circuit_breaker_tries_fallback_after_primary_failure():
    breaker = ProviderCircuitBreaker(failure_threshold=2, cooldown_seconds=60)
    seen = []

    def operation(provider):
        seen.append(provider)
        if provider == "Gemini Cloud":
            raise RuntimeError("provider unavailable")
        return "ok"

    assert breaker.run("Gemini Cloud", "Ollama Offline", operation) == "ok"
    assert seen == ["Gemini Cloud", "Ollama Offline"]


def test_open_circuit_recovers_after_cooldown():
    breaker = ProviderCircuitBreaker(failure_threshold=1, cooldown_seconds=10)
    breaker.failure("Gemini Cloud", now=100)
    assert breaker.allow("Gemini Cloud", now=105) is False
    assert breaker.allow("Gemini Cloud", now=110) is True


def test_all_provider_failures_are_reported():
    breaker = ProviderCircuitBreaker(failure_threshold=3)

    def fail(_provider):
        raise RuntimeError("down")

    with pytest.raises(RuntimeError, match="All configured AI providers failed"):
        breaker.run("Gemini Cloud", "Ollama Offline", fail)
