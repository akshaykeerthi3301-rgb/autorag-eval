"""Worker Agent: executes one DAG node.

Tool nodes (search / financial_data / calculate) are dispatched straight to
their `Tool`. `synthesize` nodes are special: they assemble every completed
dependency's `ToolResult` into a grounded context and ask the LLM to write
the answer from it — with a deterministic templated fallback if the LLM call
fails, so a synthesis node still produces *something* auditable rather than
crashing the run.
"""
from __future__ import annotations

import logging

from src.llm.client import LLMClient
from src.models import NodeType, ResearchDAG, TaskNode, ToolResult
from src.tools.calculator import CalculatorTool
from src.tools.financial_data import FinancialDataTool
from src.tools.web_search import WebSearchTool

logger = logging.getLogger("autorag.worker")

def collect_grounding_facts(node: TaskNode, dag: ResearchDAG) -> tuple[list[str], list[str]]:
    """Walk a synthesize node's dependencies into [tag]-prefixed facts + citations.

    Shared with the Evaluator (see `agents/evaluator.py`) so it grades
    faithfulness/hallucination against the exact same grounding the synthesis
    was built from — not its own background knowledge of whichever
    real-world entities happen to be named in the query.
    """
    nm = dag.node_map()
    facts: list[str] = []
    citations: list[str] = []
    for dep_id in node.depends_on:
        dep = nm[dep_id]
        if not dep.result:
            continue
        citations.extend(dep.result.citations)
        if not dep.result.success:
            facts.append(f"[{dep.id}] FAILED: {dep.result.error}")
            continue
        if dep.node_type == NodeType.FINANCIAL_DATA:
            d = dep.result.data
            caveat = f" ({d['note']})" if d.get("note") else ""
            if d.get("approximated_years"):
                caveat += f" [approximated for years {d['approximated_years']}]"
            facts.append(f"[{dep.id}] {d['ticker']} {d['metric']} by fiscal year: {d['series']}{caveat}")
        elif dep.node_type == NodeType.SEARCH:
            for r in dep.result.data.get("results", []):
                facts.append(f"[{dep.id}] {r['title']}: {r['snippet']}")
        elif dep.node_type == NodeType.CALCULATE:
            facts.append(f"[{dep.id}] computed {dep.result.data['expression']} = {dep.result.data['result']:.2f}")
    return facts, citations


_TOOLS = {
    NodeType.SEARCH: WebSearchTool(),
    NodeType.FINANCIAL_DATA: FinancialDataTool(),
    NodeType.CALCULATE: CalculatorTool(),
}


class Worker:
    def __init__(self, client: LLMClient | None = None):
        self.client = client or LLMClient()

    def run_node(self, node: TaskNode, dag: ResearchDAG) -> ToolResult:
        if node.node_type == NodeType.SYNTHESIZE:
            return self._synthesize(node, dag)

        tool_input = dict(node.tool_input)
        if node.node_type == NodeType.CALCULATE:
            resolved = self._resolve_calc_input(tool_input, node, dag)
            if resolved is None:
                return ToolResult(
                    tool_name="calculate",
                    success=False,
                    error="insufficient data for growth/change calculation (fewer than two data points available)",
                )
            tool_input = resolved

        return _TOOLS[node.node_type](tool_input)

    def _resolve_calc_input(self, tool_input: dict, node: TaskNode, dag: ResearchDAG) -> dict | None:
        """The Planner can only declare *intent* ("auto_growth") — only the
        Worker, at execution time, has the upstream nodes' actual numbers
        needed to build a concrete arithmetic expression. Returns None when
        there isn't enough data to compute anything real — the caller turns
        that into an honest FAILED node rather than a fabricated "0% growth"
        (this used to silently return {"expression": "0/1"}, which reads as
        a real computed zero, not a missing-data signal — increasingly wrong
        now that some data sources, e.g. Yahoo's TTM-only path, routinely
        return just one data point)."""
        if tool_input.get("expression") != "auto_growth":
            return tool_input
        nm = dag.node_map()
        series: dict[int, float] = {}
        for dep_id in node.depends_on:
            dep = nm[dep_id]
            if dep.result and dep.result.success:
                series.update(dep.result.data.get("series", {}))
        if len(series) < 2:
            return None
        years = sorted(series.keys())
        earliest, latest = series[years[0]], series[years[-1]]
        if earliest == 0:
            return None
        return {"expression": f"(({latest} - {earliest}) / {earliest}) * 100"}

    def _synthesize(self, node: TaskNode, dag: ResearchDAG) -> ToolResult:
        facts, citations = collect_grounding_facts(node, dag)

        if self.client.mock_mode:
            text = self._synthesize_mock(node, facts)
        else:
            try:
                text = self._synthesize_live(node, facts)
            except Exception as exc:  # noqa: BLE001 - fall back rather than fail the whole run
                logger.warning("synthesis_llm_failed, falling back to templated summary: %s", exc)
                text = self._synthesize_mock(node, facts)

        return ToolResult(tool_name="synthesize", success=True, data={"text": text}, citations=citations)

    def _synthesize_mock(self, node: TaskNode, facts: list[str]) -> str:
        if not facts:
            return f"No grounded data was retrieved for: {node.description}. Unable to answer without speculation."
        bullets = "\n".join(f"- {f}" for f in facts)
        return f"Findings for '{node.description}':\n{bullets}"

    def _synthesize_live(self, node: TaskNode, facts: list[str]) -> str:
        system = (
            "You are the Worker agent's synthesis step in a financial research "
            "system. Write a concise, well-structured answer using ONLY the "
            "facts provided below. Every fact is prefixed with a bracketed "
            "source tag, e.g. [fin_AAPL] or [search_1] — cite the relevant "
            "tag immediately after each claim that depends on it, e.g. "
            "\"Apple's net margin was 26.4% in FY2024 [fin_AAPL].\" Never cite "
            "a tag for a claim it doesn't actually support, and never state a "
            "number or claim that isn't backed by a cited fact. Do not invent "
            "numbers or claims not present in the facts. If the facts are "
            "insufficient, say so explicitly."
        )
        user = f"Task: {node.description}\n\nFacts:\n" + "\n".join(f"- {f}" for f in facts)
        return self.client.complete(system=system, user=user, max_tokens=2048)
