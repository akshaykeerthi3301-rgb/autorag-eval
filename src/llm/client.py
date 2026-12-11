"""Thin wrapper around the Anthropic, Gemini, and Groq APIs.

Design decision: mock mode is *enforced* here, not just configured. Calling
`complete()` while `settings.mock_mode` is True raises `LLMError` immediately
instead of silently returning a fake string. Every agent must branch on
`client.mock_mode` and supply its own deterministic fallback — "what a
plausible mock plan/eval looks like" is domain logic the agent owns, not
something this transport layer should guess generically. This also means a
forgotten mock-mode check fails loudly in tests instead of quietly degrading.

Provider is selected via `AUTORAG_LLM_PROVIDER` ("anthropic" default, "gemini"
or "groq" for zero-cost backends — see .env.example). An optional
`AUTORAG_LLM_BACKUP_PROVIDER` gives automatic failover: if the primary call
fails for any reason (including a quota 429 — the exact failure mode that
motivated this), `complete()` retries the same request against the backup
provider before giving up. Only if *both* fail does it raise `LLMError`,
which is what triggers each agent's own deterministic rule-based/mock
fallback — three resilience layers total: tenacity retry, provider failover,
then deterministic fallback.

`complete`/`complete_json` stay provider-agnostic; only `_build_client` and
`_call_with` branch on provider.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from langsmith.wrappers import wrap_anthropic, wrap_gemini, wrap_openai
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings
from src.models import ProviderStatus

logger = logging.getLogger("autorag.llm")

_GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class LLMError(RuntimeError):
    """Raised when a live LLM call fails after retries (and backup, if any), or is attempted in mock mode."""


class LLMClient:
    def __init__(self, model: str | None = None):
        self.model = model or settings.default_model
        self.mock_mode = settings.mock_mode
        self.provider = settings.llm_provider
        self.backup_provider = settings.llm_backup_provider if settings.backup_available else None
        self.backup_model = settings.backup_model
        self._client = None
        self._backup_client = None
        self.last_status = ProviderStatus(stage="", detail="not yet called")
        if not self.mock_mode:
            self._client = self._build_client(self.provider)
            if self.backup_provider:
                try:
                    self._backup_client = self._build_client(self.backup_provider)
                except Exception as exc:  # noqa: BLE001 - a broken backup shouldn't break the primary path
                    logger.warning("backup_client_init_failed provider=%s error=%s", self.backup_provider, exc)
                    self.backup_provider = None

    def _build_client(self, provider: str):
        # wrap_anthropic/wrap_gemini/wrap_openai make every raw API call an
        # auto-traced LangSmith run (tokens/latency/cost included) — tracing
        # itself stays off unless LANGSMITH_TRACING=true is set (see .env.example).
        if provider == "gemini":
            from google import genai  # imported lazily so mock-mode never requires the package at runtime

            return wrap_gemini(genai.Client(api_key=settings.gemini_api_key))
        if provider == "groq":
            import openai  # Groq's API is OpenAI-compatible — reuse the openai client, just a different base_url

            return wrap_openai(openai.OpenAI(base_url=_GROQ_BASE_URL, api_key=settings.groq_api_key))
        import anthropic  # imported lazily so mock-mode never requires the package at runtime

        return wrap_anthropic(anthropic.Anthropic(api_key=settings.anthropic_api_key))

    def _call_with(self, client, provider: str, model: str, system: str, user: str, max_tokens: int) -> str:
        if provider == "gemini":
            from google.genai import types

            response = client.models.generate_content(
                model=model,
                contents=user,
                config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens),
            )
            return response.text or ""

        if provider == "groq":
            response = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            return response.choices[0].message.content or ""

        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

    @retry(reraise=True, stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, min=0.5, max=4))
    def _call_retryable(self, client, provider: str, model: str, system: str, user: str, max_tokens: int) -> str:
        return self._call_with(client, provider, model, system, user, max_tokens)

    @staticmethod
    def _require_nonempty(text: str, label: str) -> str:
        if not text or not text.strip():
            # An empty completion is never a usable answer (e.g. the model had
            # nothing to say given only upstream failures as "facts") — treat
            # it as a failure so callers fall back instead of silently
            # accepting blank output as a successful result.
            raise LLMError(f"{label} returned an empty completion")
        return text

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        if self.mock_mode:
            self.last_status = ProviderStatus(
                stage="", used_deterministic_fallback=True, detail="mock mode — no API key configured"
            )
            raise LLMError(
                "complete() called while in mock mode — the caller must check "
                "`client.mock_mode` and use its own deterministic fallback "
                "instead of reaching the network."
            )
        try:
            text = self._call_retryable(self._client, self.provider, self.model, system, user, max_tokens)
            text = self._require_nonempty(text, f"primary ({self.provider})")
            self.last_status = ProviderStatus(
                stage="", provider=self.provider, model=self.model, detail=f"served by {self.provider}"
            )
            return text
        except Exception as exc:  # noqa: BLE001 - may fall through to backup below
            primary_error = exc
            logger.error("llm_call_failed provider=%s error=%s", self.provider, exc)

        if not self.backup_provider:
            self.last_status = ProviderStatus(
                stage="",
                used_deterministic_fallback=True,
                detail=f"{self.provider} failed, no backup configured: {primary_error}",
            )
            raise LLMError(str(primary_error)) from primary_error

        logger.warning("falling back to backup provider=%s after primary failure", self.backup_provider)
        try:
            text = self._call_retryable(
                self._backup_client, self.backup_provider, self.backup_model, system, user, max_tokens
            )
            text = self._require_nonempty(text, f"backup ({self.backup_provider})")
            self.last_status = ProviderStatus(
                stage="",
                provider=self.backup_provider,
                model=self.backup_model,
                used_backup=True,
                detail=f"{self.provider} failed → served by backup {self.backup_provider}",
            )
            return text
        except Exception as exc:  # noqa: BLE001 - surfaced as a typed error for callers
            logger.error("backup_llm_call_failed provider=%s error=%s", self.backup_provider, exc)
            self.last_status = ProviderStatus(
                stage="",
                used_deterministic_fallback=True,
                detail=f"{self.provider} and {self.backup_provider} both failed",
            )
            raise LLMError(
                f"primary ({self.provider}) failed: {primary_error}; "
                f"backup ({self.backup_provider}) failed: {exc}"
            ) from exc

    def describe(self, stage: str) -> ProviderStatus:
        """Snapshot of which provider actually served the most recent call on
        this client, labeled for the given pipeline stage — what the UI's
        status badges render (see app.py)."""
        if self.mock_mode:
            return ProviderStatus(
                stage=stage, used_deterministic_fallback=True, detail="mock mode — no API key configured"
            )
        return self.last_status.model_copy(update={"stage": stage})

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
