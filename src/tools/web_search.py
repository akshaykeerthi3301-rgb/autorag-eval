"""Search retrieval tool.

Offline by default: a small keyword-indexed mock corpus so the whole pipeline
(and the golden-dataset regression suite) runs deterministically with zero
network access. Swap `_MOCK_CORPUS` lookup for a real search API call in
`_run` when you're ready to go live — the Pydantic I/O contract doesn't change.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.tools.base import Tool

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


class WebSearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    max_results: int = Field(default=3, ge=1, le=10)


class WebSearchTool(Tool):
    name = "web_search"
    input_model = WebSearchInput

    def _run(self, validated_input: WebSearchInput) -> dict:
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
            ]
        }

    def citations_for(self, validated_input: WebSearchInput, data: dict) -> list[str]:
        return [r["url"] for r in data.get("results", [])]
