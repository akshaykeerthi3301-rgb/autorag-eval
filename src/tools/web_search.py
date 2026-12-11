"""Search retrieval tool.

Offline by default: a small keyword-indexed mock corpus so the whole pipeline
(and the golden-dataset regression suite) runs deterministically with zero
network access. Real search via Tavily when AUTORAG_WEB_SEARCH_SOURCE=tavily
(free tier, no card, needs TAVILY_API_KEY — see .env.example) — the Pydantic
I/O contract doesn't change either way.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from pydantic import BaseModel, Field

from src.config import settings
from src.tools.base import Tool, ToolError

_MOCK_CORPUS: dict[tuple[str, ...], list[tuple[str, str, str]]] = {
    ("aapl", "apple"): [
        (
            "Apple FY2024 10-K — Risk Factors",
            "Apple cites intense competition, reliance on iPhone revenue "
            "concentration, and global supply chain exposure as principal risks.",
            "mock-search://sec-edgar/AAPL/10-K/2024/risk-factors",
        ),
        (
            "Apple Services segment commentary",
            "Services gross margin continued to outpace hardware, driven by "
            "App Store, AppleCare, and subscription growth.",
            "mock-search://ir.apple.com/services-commentary-2024",
        ),
    ],
    ("msft", "microsoft"): [
        (
            "Microsoft FY2024 10-K — Cloud & AI",
            "Microsoft attributes Azure growth acceleration to AI-related "
            "workloads and continued enterprise cloud migration.",
            "mock-search://sec-edgar/MSFT/10-K/2024/md-a",
        ),
    ],
    ("tsla", "tesla"): [
        (
            "Tesla FY2024 shareholder letter",
            "Tesla flags pricing pressure and margin compression amid EV "
            "price competition, offset partially by energy storage growth.",
            "mock-search://ir.tesla.com/shareholder-letter-2024",
        ),
    ],
    ("nvda", "nvidia"): [
        (
            "NVIDIA FY2024 10-K — Data Center",
            "NVIDIA reports data center revenue growth driven by demand for "
            "AI training and inference accelerators.",
            "mock-search://sec-edgar/NVDA/10-K/2024/segment-data",
        ),
    ],
    ("default",): [
        (
            "General market commentary",
            "No indexed source matched this query in the offline mock corpus.",
            "mock-search://none",
        ),
    ],
}

_TAVILY_URL = "https://api.tavily.com/search"


class WebSearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    max_results: int = Field(default=3, ge=1, le=10)


class WebSearchTool(Tool):
    name = "web_search"
    input_model = WebSearchInput

    def _run(self, validated_input: WebSearchInput) -> dict:
        if settings.web_search_source == "tavily":
            return self._run_tavily(validated_input)
        return self._run_mock(validated_input)

    def citations_for(self, validated_input: WebSearchInput, data: dict) -> list[str]:
        return [r["url"] for r in data.get("results", [])]

    # --- mock path (default, offline, deterministic) ---

    def _run_mock(self, validated_input: WebSearchInput) -> dict:
        query = validated_input.query.lower()
        hits: list[tuple[str, str, str]] = []
        for keywords, entries in _MOCK_CORPUS.items():
            if keywords == ("default",):
                continue
            if any(k in query for k in keywords):
                hits.extend(entries)
        if not hits:
            hits = _MOCK_CORPUS[("default",)]
        hits = hits[: validated_input.max_results]
        return {
            "results": [
                {"title": t, "snippet": s, "url": u} for t, s, u in hits
            ],
            "source": "mock",
        }

    # --- real path (Tavily, free tier, needs TAVILY_API_KEY) ---
    # Not yet live-verified against real queries — this project doesn't
    # create third-party accounts, so implemented defensively per Tavily's
    # documented request/response shape. Validate once a real key is set.

    def _run_tavily(self, validated_input: WebSearchInput) -> dict:
        if not settings.tavily_api_key:
            raise ToolError("AUTORAG_WEB_SEARCH_SOURCE=tavily but TAVILY_API_KEY is not set")

        payload = json.dumps(
            {
                "api_key": settings.tavily_api_key,
                "query": validated_input.query,
                "max_results": validated_input.max_results,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            _TAVILY_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ToolError(f"Tavily search failed ({exc.code}): {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ToolError(f"Tavily search failed: {exc}") from exc

        results = [
            {"title": r.get("title", ""), "snippet": r.get("content", ""), "url": r.get("url", "")}
            for r in data.get("results", [])[: validated_input.max_results]
        ]
        if not results:
            raise ToolError(f"Tavily returned no results for '{validated_input.query}'")
        return {"results": results, "source": "tavily"}
