"""Async state-machine orchestrator: Planner -> DAG -> Worker(s) -> synthesis -> Evaluator.

Every state transition is emitted as one structured log line (`RunState.log`)
so a run can be fully reconstructed from its trace alone (the project's
observability requirement). Node execution is wrapped in a try/except at this
layer, independent of each Tool's own internal tenacity retry (see
`src/tools/base.py`) — so a bug in dispatch degrades one node to FAILED
instead of crashing the run. Nodes whose dependencies are all FAILED are
marked SKIPPED so the scheduler loop is always guaranteed to terminate.
"""
from __future__ import annotations

import asyncio
import logging
import time

from langsmith import traceable

from src.agents.evaluator import Evaluator
from src.agents.planner import Planner
from src.agents.worker import Worker
from src.models import (
    EvalReport,
    GoldenQuery,
    NodeStatus,
    NodeType,
    ResearchDAG,
    RunState,
    TaskNode,
)

logger = logging.getLogger("autorag.orchestrator")


class Orchestrator:
    def __init__(
        self,
        planner: Planner | None = None,
        worker: Worker | None = None,
        evaluator: Evaluator | None = None,
    ):
        self.planner = planner or Planner()
        self.worker = worker or Worker()
        self.evaluator = evaluator or Evaluator()

    @traceable(name="orchestrator.run")
    async def run(self, query: str) -> RunState:
        dag = await asyncio.to_thread(self.planner.plan, query)
        run = RunState(dag=dag)
        run.provider_statuses.append(self.planner.client.describe("planner"))
        run.log(event="planned", dag_id=dag.id, node_count=len(dag.nodes))

        while not dag.is_terminal():
            ready = dag.ready_nodes()
            if not ready:
                self._skip_blocked(dag, run)
                break
            await asyncio.gather(*(self._execute_node(node, dag, run) for node in ready))

        synth_nodes = [
            n for n in dag.nodes if n.node_type == NodeType.SYNTHESIZE and n.status == NodeStatus.DONE
        ]
        if synth_nodes and synth_nodes[-1].result:
            run.synthesis = synth_nodes[-1].result.data.get("text")
        run.log(event="run_complete", has_synthesis=run.synthesis is not None, had_failures=dag.has_failures())
        return run

    @traceable(name="orchestrator.run_and_evaluate")
    async def run_and_evaluate(
        self, query: str, golden: GoldenQuery | None = None
    ) -> tuple[RunState, EvalReport]:
        run = await self.run(query)
        report = await asyncio.to_thread(self.evaluator.evaluate, run, golden)
        run.eval_report = report
        run.provider_statuses.append(self.evaluator.client.describe("evaluator"))
        run.log(event="evaluated", overall_score=report.overall_score, passed=report.passed)
        return run, report

    @traceable(name="orchestrator.execute_node")
    async def _execute_node(self, node: TaskNode, dag: ResearchDAG, run: RunState) -> None:
        node.status = NodeStatus.RUNNING
        node.attempts = 1
        node.started_at = time.monotonic()
        run.log(event="node_started", node_id=node.id, node_type=node.node_type.value)

        try:
            result = await asyncio.to_thread(self.worker.run_node, node, dag)
        except Exception as exc:  # noqa: BLE001 - defense-in-depth: Worker should never raise
            logger.error("node_execution_raised node=%s error=%s", node.id, exc)
            node.status = NodeStatus.FAILED
            node.error = str(exc)
            node.finished_at = time.monotonic()
            run.log(event="node_finished", node_id=node.id, status="failed", error=str(exc))
            return

        node.finished_at = time.monotonic()
        node.result = result
        if result.success:
            node.status = NodeStatus.DONE
        else:
            node.status = NodeStatus.FAILED
            node.error = result.error

        if node.node_type == NodeType.SYNTHESIZE:
            run.provider_statuses.append(self.worker.client.describe("synthesis"))

        run.log(
            event="node_finished",
            node_id=node.id,
            status=node.status.value,
            duration_ms=node.duration_ms,
            error=node.error,
        )

    def _skip_blocked(self, dag: ResearchDAG, run: RunState) -> None:
        for node in dag.nodes:
            if node.status == NodeStatus.PENDING:
                node.status = NodeStatus.SKIPPED
                run.log(event="node_skipped", node_id=node.id, reason="blocked on a failed dependency")
