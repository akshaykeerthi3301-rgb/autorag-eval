"""Pydantic v2 schemas shared across planner, workers, orchestrator, and evaluator.

Every inter-agent boundary in this system passes a validated model, never a
raw dict — that's the enforcement point for "strict Pydantic data validation
schemas" from the spec.
"""
from __future__ import annotations

import time
import uuid
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


class NodeType(str, Enum):
    SEARCH = "search"
    FINANCIAL_DATA = "financial_data"
    CALCULATE = "calculate"
    SYNTHESIZE = "synthesize"


class NodeStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class ToolResult(BaseModel):
    """Uniform envelope every tool must return, success or failure."""

    tool_name: str
    success: bool
    data: dict = Field(default_factory=dict)
    citations: list[str] = Field(default_factory=list)
    error: str | None = None
    latency_ms: float = 0.0


class TaskNode(BaseModel):
    """One node in the Planner's execution DAG."""

    id: str = Field(default_factory=lambda: _new_id("node"))
    description: str
    node_type: NodeType
    tool_input: dict = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)

    status: NodeStatus = NodeStatus.PENDING
    attempts: int = 0
    result: ToolResult | None = None
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None

    @property
    def duration_ms(self) -> float | None:
        if self.started_at is None or self.finished_at is None:
            return None
        return (self.finished_at - self.started_at) * 1000


class ResearchDAG(BaseModel):
    """The Planner's decomposition of a prompt into a validated DAG."""

    id: str = Field(default_factory=lambda: _new_id("dag"))
    query: str
    nodes: list[TaskNode]
    created_at: float = Field(default_factory=time.time)

    @field_validator("nodes")
    @classmethod
    def _non_empty(cls, v: list[TaskNode]) -> list[TaskNode]:
        if not v:
            raise ValueError("DAG must contain at least one node")
        return v

    @model_validator(mode="after")
    def _validate_dag_shape(self) -> "ResearchDAG":
        ids = {n.id for n in self.nodes}
        if len(ids) != len(self.nodes):
            raise ValueError("duplicate node ids in DAG")

        for node in self.nodes:
            unknown = set(node.depends_on) - ids
            if unknown:
                raise ValueError(
                    f"node {node.id} depends_on unknown node(s): {unknown}"
                )
            if node.id in node.depends_on:
                raise ValueError(f"node {node.id} cannot depend on itself")

        # Cycle detection via Kahn's algorithm — must fully drain.
        adj: dict[str, list[str]] = {n.id: [] for n in self.nodes}
        indegree = {n.id: len(n.depends_on) for n in self.nodes}
        for n in self.nodes:
            for dep in n.depends_on:
                adj[dep].append(n.id)

        queue = [nid for nid, deg in indegree.items() if deg == 0]
        visited = 0
        while queue:
            cur = queue.pop()
            visited += 1
            for nxt in adj[cur]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if visited != len(self.nodes):
            raise ValueError("DAG contains a cycle")
        return self

    def node_map(self) -> dict[str, TaskNode]:
        return {n.id: n for n in self.nodes}

    def ready_nodes(self) -> list[TaskNode]:
        """Nodes whose dependencies are all DONE and are themselves PENDING."""
        nm = self.node_map()
        ready = []
        for n in self.nodes:
            if n.status != NodeStatus.PENDING:
                continue
            if all(nm[d].status == NodeStatus.DONE for d in n.depends_on):
                ready.append(n)
        return ready

    def is_terminal(self) -> bool:
        return all(n.status in (NodeStatus.DONE, NodeStatus.FAILED, NodeStatus.SKIPPED) for n in self.nodes)

    def has_failures(self) -> bool:
        return any(n.status == NodeStatus.FAILED for n in self.nodes)


class EvalCriterion(str, Enum):
    FAITHFULNESS = "faithfulness"
    STRUCTURAL_COMPLIANCE = "structural_compliance"
    HALLUCINATION_BOUND = "hallucination_bound"


class EvalCriterionScore(BaseModel):
    criterion: EvalCriterion
    score: int = Field(ge=1, le=5)
    rationale: str


class EvalReport(BaseModel):
    query_id: str
    scores: list[EvalCriterionScore]
    overall_score: float
    passed: bool
    summary: str

    @model_validator(mode="after")
    def _check_overall(self) -> "EvalReport":
        if not self.scores:
            raise ValueError("EvalReport requires at least one criterion score")
        computed = sum(s.score for s in self.scores) / len(self.scores)
        # allow tiny float drift from callers pre-computing overall_score
        if abs(computed - self.overall_score) > 0.05:
            raise ValueError(
                f"overall_score {self.overall_score} inconsistent with scores avg {computed}"
            )
        return self


class ProviderStatus(BaseModel):
    """Which LLM actually served one stage of a run.

    Exists to fix a specific product gap: a user has no way to tell a
    confident live answer from one served by the backup provider, or from
    the deterministic rule-based/mock fallback — this is what the UI's
    status badges (see app.py) render.
    """

    stage: str  # "planner" | "synthesis" | "evaluator"
    provider: str | None = None
    model: str | None = None
    used_backup: bool = False
    used_deterministic_fallback: bool = False
    detail: str = ""


class GoldenQuery(BaseModel):
    """One entry in the golden evaluation dataset."""

    id: str
    query: str
    category: str
    expected_facts: list[str]
    min_pass_score: float = 3.5


class RunState(BaseModel):
    """Full record of one orchestrator run — what the Streamlit UI renders."""

    dag: ResearchDAG
    synthesis: str | None = None
    eval_report: EvalReport | None = None
    logs: list[dict] = Field(default_factory=list)
    provider_statuses: list[ProviderStatus] = Field(default_factory=list)

    def log(self, **fields) -> None:
        self.logs.append({"ts": time.time(), **fields})
