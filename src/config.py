"""Environment/config loading. Single source of truth for mock-mode decisions."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str | None
    default_model: str
    planner_model: str
    evaluator_model: str
    force_mock: bool
    max_tool_retries: int = 3
    max_dag_nodes: int = 25

    @property
    def mock_mode(self) -> bool:
        return self.force_mock or not self.anthropic_api_key


def load_settings() -> Settings:
    default_model = os.environ.get("AUTORAG_MODEL", "claude-sonnet-5")
    return Settings(
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY") or None,
        default_model=default_model,
        planner_model=os.environ.get("AUTORAG_PLANNER_MODEL") or default_model,
        evaluator_model=os.environ.get("AUTORAG_EVALUATOR_MODEL") or default_model,
        force_mock=os.environ.get("AUTORAG_FORCE_MOCK", "0") == "1",
    )


settings = load_settings()
