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
            tool_input = self._resolve_calc_input(tool_input, node, dag)

        return _TOOLS[node.node_type](tool_input)

    def _resolve_calc_input(self, tool_input: dict, node: TaskNode, dag: ResearchDAG) -> dict:
        """The Planner can only declare *intent* ("auto_growth") — only the
        Worker, at execution time, has the upstream nodes' actual numbers
        needed to build a concrete arithmetic expression."""
        if tool_input.get("expression") != "auto_growth":
            return tool_input
        nm = dag.node_map()
        series: dict[int, float] = {}
        for dep_id in node.depends_on:
            dep = nm[dep_id]
            if dep.result and dep.result.success:
                series.update(dep.result.data.get("series", {}))
        if len(series) < 2:
            return {"expression": "0/1"}
        years = sorted(series.keys())
        earliest, latest = series[years[0]], series[years[-1]]
        if earliest == 0:
            return {"expression": "0/1"}
        return {"expression": f"(({latest} - {earliest}) / {earliest}) * 100"}

    def _synthesize(self, node: TaskNode, dag: ResearchDAG) -> ToolResult:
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
                facts.append(f"{d['ticker']} {d['metric']} by fiscal year: {d['series']}")
            elif dep.node_type == NodeType.SEARCH:
                for r in dep.result.data.get("results", []):
                    facts.append(f"{r['title']}: {r['snippet']}")
            elif dep.node_type == NodeType.CALCULATE:
                facts.append(f"computed {dep.result.data['expression']} = {dep.result.data['result']:.2f}")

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
            "facts provided below. Do not invent numbers or claims not present "
            "in the facts. If the facts are insufficient, say so explicitly."
        )
        user = f"Task: {node.description}\n\nFacts:\n" + "\n".join(f"- {f}" for f in facts)
        return self.client.complete(system=system, user=user, max_tokens=600)
