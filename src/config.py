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


_PROVIDER_DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5",
    "gemini": "gemini-3.6-flash",
    "groq": "openai/gpt-oss-20b",
}


@dataclass(frozen=True)
class Settings:
    llm_provider: str  # "anthropic", "gemini", or "groq" — the primary backend
    llm_backup_provider: str | None  # same choices — tried if the primary fails at call time
    anthropic_api_key: str | None
    gemini_api_key: str | None
    groq_api_key: str | None
    default_model: str
    backup_model: str | None
    force_mock: bool
    data_source: str = "mock"  # "mock" (deterministic, no network) or "sec_edgar" (real, free, keyless)
    international_data_source: str = "none"  # "none" or "yahoo_unofficial" — tried when a ticker has no SEC CIK
    web_search_source: str = "mock"  # "mock" (default) or "tavily" (real, free tier, needs TAVILY_API_KEY)
    tavily_api_key: str | None = None
    max_tool_retries: int = 3
    max_dag_nodes: int = 25

    def api_key_for(self, provider: str) -> str | None:
        return {
            "anthropic": self.anthropic_api_key,
            "gemini": self.gemini_api_key,
            "groq": self.groq_api_key,
        }.get(provider)

    @property
    def mock_mode(self) -> bool:
        if self.force_mock:
            return True
        return not self.api_key_for(self.llm_provider)

    @property
    def backup_available(self) -> bool:
        return bool(self.llm_backup_provider and self.api_key_for(self.llm_backup_provider))


def load_settings() -> Settings:
    llm_provider = os.environ.get("AUTORAG_LLM_PROVIDER", "anthropic").strip().lower()
    llm_backup_provider = (os.environ.get("AUTORAG_LLM_BACKUP_PROVIDER") or "").strip().lower() or None
    default_model = os.environ.get("AUTORAG_MODEL") or _PROVIDER_DEFAULT_MODELS.get(
        llm_provider, "claude-sonnet-5"
    )
    backup_model = os.environ.get("AUTORAG_BACKUP_MODEL") or (
        _PROVIDER_DEFAULT_MODELS.get(llm_backup_provider) if llm_backup_provider else None
    )
    return Settings(
        llm_provider=llm_provider,
        llm_backup_provider=llm_backup_provider,
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY") or None,
        gemini_api_key=os.environ.get("GEMINI_API_KEY") or None,
        groq_api_key=os.environ.get("GROQ_API_KEY") or None,
        default_model=default_model,
        backup_model=backup_model,
        force_mock=os.environ.get("AUTORAG_FORCE_MOCK", "0") == "1",
        data_source=os.environ.get("AUTORAG_DATA_SOURCE", "mock").strip().lower(),
        international_data_source=os.environ.get("AUTORAG_INTERNATIONAL_DATA_SOURCE", "none").strip().lower(),
        web_search_source=os.environ.get("AUTORAG_WEB_SEARCH_SOURCE", "mock").strip().lower(),
        tavily_api_key=os.environ.get("TAVILY_API_KEY") or None,
    )


settings = load_settings()
