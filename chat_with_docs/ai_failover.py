"""Small circuit breaker for AI provider failover."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, TypeVar


T = TypeVar("T")


@dataclass
class Circuit:
    failures: int = 0
    opened_at: float = 0.0


class ProviderCircuitBreaker:
    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 60.0) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._circuits: Dict[str, Circuit] = {}

    def allow(self, provider: str, now: float | None = None) -> bool:
        circuit = self._circuits.setdefault(str(provider), Circuit())
        if not circuit.opened_at:
            return True
        current = time.time() if now is None else float(now)
        if current - circuit.opened_at >= self.cooldown_seconds:
            circuit.opened_at = 0.0
            circuit.failures = 0
            return True
        return False

    def success(self, provider: str) -> None:
        self._circuits[str(provider)] = Circuit()

    def failure(self, provider: str, now: float | None = None) -> None:
        circuit = self._circuits.setdefault(str(provider), Circuit())
        circuit.failures += 1
        if circuit.failures >= self.failure_threshold:
            circuit.opened_at = time.time() if now is None else float(now)

    def run(self, primary: str, fallback: str, operation: Callable[[str], T]) -> T:
        providers = [str(primary)]
        if fallback and fallback != primary and self.allow(fallback):
            providers.append(str(fallback))
        errors = []
        for provider in providers:
            if not self.allow(provider):
                continue
            try:
                result = operation(provider)
                self.success(provider)
                return result
            except Exception as error:
                self.failure(provider)
                errors.append(f"{provider}: {error}")
        raise RuntimeError("All configured AI providers failed: " + "; ".join(errors))


def configured_fallback(primary: str) -> str:
    fallback = os.getenv("AI_PROVIDER_FALLBACK", "").strip()
    return "" if fallback == primary else fallback
