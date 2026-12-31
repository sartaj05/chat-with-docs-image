"""Token and estimated-cost guardrails for document AI requests."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable


class AiGuardrailError(ValueError):
    """Raised before a request that exceeds configured AI limits."""


@dataclass(frozen=True)
class GuardrailDecision:
    estimated_input_tokens: int
    estimated_cost_usd: float


def estimate_tokens(text: str) -> int:
    return max(1, (len(str(text or "")) + 3) // 4)


def guard_ai_request(parts: Iterable[str], *, output_tokens: int = 512) -> GuardrailDecision:
    context = "\n".join(str(part or "") for part in parts)
    input_tokens = estimate_tokens(context)
    max_chars = max(1000, int(os.getenv("AI_MAX_CONTEXT_CHARS", "60000") or 60000))
    max_input_tokens = max(256, int(os.getenv("AI_MAX_INPUT_TOKENS", "12000") or 12000))
    if len(context) > max_chars:
        raise AiGuardrailError(f"AI context exceeds the {max_chars} character limit.")
    if input_tokens > max_input_tokens:
        raise AiGuardrailError(f"AI request exceeds the {max_input_tokens} input-token limit.")
    input_rate = max(0.0, float(os.getenv("GEMINI_INPUT_USD_PER_1M", "0") or 0))
    output_rate = max(0.0, float(os.getenv("GEMINI_OUTPUT_USD_PER_1M", "0") or 0))
    estimated_cost = (input_tokens * input_rate + max(0, int(output_tokens)) * output_rate) / 1_000_000
    max_cost = max(0.0, float(os.getenv("AI_MAX_ESTIMATED_COST_USD", "0") or 0))
    if max_cost and estimated_cost > max_cost:
        raise AiGuardrailError(f"Estimated AI request cost exceeds the ${max_cost:.4f} limit.")
    return GuardrailDecision(input_tokens, round(estimated_cost, 8))
