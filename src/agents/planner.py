"""Planner Agent: prompt -> validated ResearchDAG.

Live mode asks the LLM to emit a DAG as JSON and validates it through
`ResearchDAG`; on LLM/JSON/schema failure it falls back to the same
deterministic rule-based decomposition mock mode uses. That's the
"fallback structure for tool-calling/API failure" resilience requirement —
and it's free to build since mock mode needed a rule-based planner anyway.
"""
from __future__ import annotations

import logging
import re

from langsmith import traceable

from src.config import settings
from src.llm.client import LLMClient
from src.models import NodeType, ResearchDAG, TaskNode
from src.tools.financial_data import SUPPORTED_METRICS, SUPPORTED_TICKERS

logger = logging.getLogger("autorag.planner")

_COMPANY_ALIASES: dict[str, list[str]] = {
    "AAPL": ["aapl", "apple"],
    "MSFT": ["msft", "microsoft"],
    "TSLA": ["tsla", "tesla"],
    "NVDA": ["nvda", "nvidia"],
}

_METRIC_KEYWORDS: dict[str, list[str]] = {
    "revenue_billion_usd": ["revenue", "sales", "top line", "top-line"],
    "net_margin_pct": ["margin", "profitability"],
    "eps_usd": ["eps", "earnings per share"],
    "debt_to_equity": ["debt-to-equity", "debt to equity", "leverage", "debt"],
    "ebitda_billion_usd": ["ebitda"],
}

_GROWTH_KEYWORDS = ["growth", "yoy", "year-over-year", "trend", "trajectory", "change"]
_QUALITATIVE_KEYWORDS = ["risk", "commentary", "strategy", "outlook", "narrative", "why"]

def _system_prompt() -> str:
    if settings.data_source == "sec_edgar":
        ticker_rule = (
            "ticker MUST be the company's real, standard US stock ticker symbol "
            "(e.g. AAPL, MSFT, GOOGL, AMZN) — any ticker SEC EDGAR tracks works, "
            "not just a fixed list"
        )
        if settings.international_data_source != "none":
            ticker_rule += (
                ". Non-US companies are ALSO supported — use the company name or an "
                "exchange-suffixed ticker (e.g. BHARTIARTL.NS for NSE, BHARTIARTL.BO for BSE). "
                "For non-US tickers only: fiscal_years is ignored (only a current trailing-twelve-month "
                "figure is available, never a specific fiscal year), and ebitda_billion_usd is NOT "
                "available at all"
            )
    else:
        ticker_rule = f"ticker MUST be one of: {list(SUPPORTED_TICKERS)}"
    return f"""You are the Planner agent in a financial research system.
Decompose the user's query into a DAG of subtasks. Return JSON with this shape:
{{"nodes": [{{"id": str, "description": str, "node_type": "search"|"financial_data"|"calculate"|"synthesize",
"tool_input": object, "depends_on": [str]}}]}}
Rules:
- financial_data tool_input needs {{"ticker": str, "metric": str, "fiscal_years": [int]}}.
  {ticker_rule}
  metric MUST be exactly one of: {list(SUPPORTED_METRICS)} (no other spelling — e.g. use
  "revenue_billion_usd" not "revenue", "eps_usd" not "eps")
- search tool_input needs {{"query": str, "max_results": int}}
- calculate tool_input needs {{"expression": str}}. The expression is evaluated by a
  SAFE ARITHMETIC-ONLY parser: it accepts numeric literals and +-*/** only — NEVER a
  reference to another node's id or a variable name (e.g. "revenue_2024 - revenue_2022"
  is INVALID and will fail, since you don't know those values yet at planning time).
  For a growth/change calculation between two financial_data dependencies, set
  expression to exactly the literal string "auto_growth" — the Worker resolves the
  actual numbers from those dependencies' results automatically at execution time.
- synthesize tool_input can be {{}}
- Exactly one terminal node with node_type "synthesize" that depends_on every other node id.
- Keep the DAG under 8 nodes.
"""


class Planner:
    def __init__(self, client: LLMClient | None = None):
        self.client = client or LLMClient()

    @traceable(name="planner.plan")
    def plan(self, query: str) -> ResearchDAG:
        if not self.client.mock_mode:
            try:
                return self._plan_live(query)
            except Exception as exc:  # noqa: BLE001 - any LLM/schema failure triggers the fallback
                logger.warning("planner_llm_failed, falling back to rule-based: %s", exc)
        return self._plan_rule_based(query)

    def _plan_live(self, query: str) -> ResearchDAG:
        raw = self.client.complete_json(system=_system_prompt(), user=query)
        nodes = [TaskNode(**n) for n in raw["nodes"]]
        return ResearchDAG(query=query, nodes=nodes)

    def _plan_rule_based(self, query: str) -> ResearchDAG:
        q = query.lower()
        tickers = [t for t, aliases in _COMPANY_ALIASES.items() if any(a in q for a in aliases)]
        metric = next((m for m, kws in _METRIC_KEYWORDS.items() if any(k in q for k in kws)), None)
        wants_growth = any(k in q for k in _GROWTH_KEYWORDS)
        wants_qualitative = any(k in q for k in _QUALITATIVE_KEYWORDS) or not metric
        years = sorted({int(y) for y in re.findall(r"\b(20[12]\d)\b", query)})

        nodes: list[TaskNode] = []
        fin_node_ids: list[str] = []

        if metric:
            for ticker in tickers:
                node = TaskNode(
                    id=f"fin_{ticker}",
                    description=f"Retrieve {metric} for {ticker}",
                    node_type=NodeType.FINANCIAL_DATA,
                    tool_input={"ticker": ticker, "metric": metric, "fiscal_years": years},
                )
                nodes.append(node)
                fin_node_ids.append(node.id)

        if wants_qualitative or not tickers:
            search_query = query if not tickers else f"{' '.join(tickers)} {query}"
            nodes.append(
                TaskNode(
                    id="search_1",
                    description=f"Search qualitative context for: {query}",
                    node_type=NodeType.SEARCH,
                    tool_input={"query": search_query, "max_results": 3},
                )
            )

        if wants_growth and fin_node_ids:
            nodes.append(
                TaskNode(
                    id="calc_growth",
                    description="Compute latest-vs-earliest percentage change for the retrieved metric",
                    node_type=NodeType.CALCULATE,
                    tool_input={"expression": "auto_growth"},
                    depends_on=list(fin_node_ids),
                )
            )

        synth_deps = [n.id for n in nodes]
        nodes.append(
            TaskNode(
                id="synthesize",
                description=f"Synthesize a grounded answer to: {query}",
                node_type=NodeType.SYNTHESIZE,
                tool_input={},
                depends_on=synth_deps,
            )
        )

        return ResearchDAG(query=query, nodes=nodes)
