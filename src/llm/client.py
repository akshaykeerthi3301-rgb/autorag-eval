"""Thin wrapper around the Anthropic Messages API.

Design decision: mock mode is *enforced* here, not just configured. Calling
`complete()` while `settings.mock_mode` is True raises `LLMError` immediately
instead of silently returning a fake string. Every agent must branch on
`client.mock_mode` and supply its own deterministic fallback — "what a
plausible mock plan/eval looks like" is domain logic the agent owns, not
something this transport layer should guess generically. This also means a
forgotten mock-mode check fails loudly in tests instead of quietly degrading.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from langsmith.wrappers import wrap_anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings

logger = logging.getLogger("autorag.llm")


class LLMError(RuntimeError):
    """Raised when a live LLM call fails after retries, or is attempted in mock mode."""


class LLMClient:
    def __init__(self, model: str | None = None):
        self.model = model or settings.default_model
        self.mock_mode = settings.mock_mode
        self._client = None
        if not self.mock_mode:
            import anthropic  # imported lazily so mock-mode never requires the package at runtime

            # wrap_anthropic makes every messages.create() call on this client an
            # auto-traced LangSmith "llm" run (tokens/latency/cost included) —
            # wherever it's invoked from. Tracing itself stays off unless the
            # caller sets LANGSMITH_TRACING=true + LANGSMITH_API_KEY (see .env.example).
            self._client = wrap_anthropic(anthropic.Anthropic(api_key=settings.anthropic_api_key))

    @retry(reraise=True, stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, min=0.5, max=4))
    def _call(self, system: str, user: str, max_tokens: int) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        if self.mock_mode:
            raise LLMError(
                "complete() called while in mock mode — the caller must check "
                "`client.mock_mode` and use its own deterministic fallback "
                "instead of reaching the network."
            )
        try:
            return self._call(system, user, max_tokens)
        except Exception as exc:  # noqa: BLE001 - surfaced as a typed error for callers
            logger.error("llm_call_failed error=%s", exc)
            raise LLMError(str(exc)) from exc

    def complete_json(self, system: str, user: str, max_tokens: int = 1500) -> dict[str, Any]:
        """Same as `complete`, but requires and parses a strict JSON response."""
        raw = self.complete(
            system=system + "\n\nRespond with ONLY valid JSON. No prose, no markdown fences.",
            user=user,
            max_tokens=max_tokens,
        )
        text = raw.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError(f"LLM did not return valid JSON: {exc}\nRaw: {raw[:500]}") from exc
