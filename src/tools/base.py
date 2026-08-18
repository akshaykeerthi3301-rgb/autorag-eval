"""Tool ABC: uniform Pydantic-validated input, retry/backoff, uniform ToolResult output.

No tool implementation is ever allowed to raise past `__call__` — a failure
(bad input, exhausted retries) becomes `ToolResult(success=False, error=...)`.
That's the error-boundary the orchestrator relies on to keep a DAG node
FAILED instead of crashing the whole run.
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import settings
from src.models import ToolResult

logger = logging.getLogger("autorag.tools")


class ToolError(RuntimeError):
    """Raised by a tool's `_run` on a retryable failure (bad ticker, no data, etc.)."""


class Tool(ABC):
    name: str
    input_model: type[BaseModel]

    @abstractmethod
    def _run(self, validated_input: BaseModel) -> dict[str, Any]:
        """Do the work. Return a raw data dict, or raise ToolError."""

    def citations_for(self, validated_input: BaseModel, data: dict) -> list[str]:
        return []

    def __call__(self, raw_input: dict) -> ToolResult:
        start = time.monotonic()
        try:
            validated = self.input_model.model_validate(raw_input)
        except ValidationError as exc:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=f"input validation failed: {exc}",
                latency_ms=(time.monotonic() - start) * 1000,
            )

        try:
            data = self._run_with_retry(validated)
        except ToolError as exc:
            logger.error("tool_failed tool=%s error=%s", self.name, exc)
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=str(exc),
                latency_ms=(time.monotonic() - start) * 1000,
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            data=data,
            citations=self.citations_for(validated, data),
            latency_ms=(time.monotonic() - start) * 1000,
        )

    @retry(
        reraise=True,
        stop=stop_after_attempt(settings.max_tool_retries),
        wait=wait_exponential(multiplier=0.3, min=0.3, max=2),
        retry=retry_if_exception_type(ToolError),
    )
    def _run_with_retry(self, validated_input: BaseModel) -> dict[str, Any]:
        return self._run(validated_input)
