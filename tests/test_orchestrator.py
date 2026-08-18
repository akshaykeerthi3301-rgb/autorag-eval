import pytest

from src.agents.worker import Worker
from src.models import NodeStatus, NodeType, ResearchDAG, TaskNode
from src.orchestrator import Orchestrator
from src.tools.financial_data import FinancialDataTool


class _StaticPlanner:
    """Test double: returns a fixed DAG instead of decomposing a prompt."""

    def __init__(self, dag: ResearchDAG):
        self._dag = dag

    def plan(self, query: str) -> ResearchDAG:
        return self._dag


@pytest.mark.asyncio
async def test_happy_path_end_to_end():
    run = await Orchestrator().run("What was Apple's revenue in fiscal year 2024?")
    assert run.dag.is_terminal()
    assert not run.dag.has_failures()
    assert run.synthesis is not None
    assert "AAPL" in run.synthesis


@pytest.mark.asyncio
async def test_failed_dependency_skips_downstream_and_terminates():
    bad_fin = TaskNode(
        id="fin_bad",
        description="bad ticker lookup",
        node_type=NodeType.FINANCIAL_DATA,
        tool_input={"ticker": "ZZZZ", "metric": "revenue_billion_usd"},
    )
    synth = TaskNode(
        id="synthesize",
        description="synthesize",
        node_type=NodeType.SYNTHESIZE,
        depends_on=["fin_bad"],
    )
    dag = ResearchDAG(query="q", nodes=[bad_fin, synth])
    orchestrator = Orchestrator(planner=_StaticPlanner(dag))

    run = await orchestrator.run("q")

    assert run.dag.is_terminal()
    assert run.dag.has_failures()
    nodes = run.dag.node_map()
    assert nodes["fin_bad"].status == NodeStatus.FAILED
    assert nodes["synthesize"].status == NodeStatus.SKIPPED
    assert run.synthesis is None


@pytest.mark.asyncio
async def test_run_and_evaluate_produces_bounded_report():
    orchestrator = Orchestrator()
    run, report = await orchestrator.run_and_evaluate("What is Microsoft's EPS for fiscal year 2023?")
    assert 1 <= report.overall_score <= 5
    assert run.eval_report is report


def test_worker_resolves_auto_growth_into_correct_arithmetic():
    fin = TaskNode(
        id="fin_nvda",
        description="fin",
        node_type=NodeType.FINANCIAL_DATA,
        tool_input={"ticker": "NVDA", "metric": "net_margin_pct", "fiscal_years": [2022, 2024]},
    )
    fin.result = FinancialDataTool()(fin.tool_input)
    fin.status = NodeStatus.DONE

    calc = TaskNode(
        id="calc_growth",
        description="growth",
        node_type=NodeType.CALCULATE,
        tool_input={"expression": "auto_growth"},
        depends_on=["fin_nvda"],
    )
    dag = ResearchDAG(query="q", nodes=[fin, calc])

    result = Worker().run_node(calc, dag)

    assert result.success
    expected = ((55.7 - 16.2) / 16.2) * 100
    assert round(result.data["result"], 1) == round(expected, 1)
