import pytest
from pydantic import ValidationError

from src.models import EvalCriterion, EvalCriterionScore, EvalReport, NodeType, ResearchDAG, TaskNode


def _node(id_, depends_on=None):
    return TaskNode(id=id_, description=id_, node_type=NodeType.SEARCH, depends_on=depends_on or [])


def test_valid_dag_builds():
    dag = ResearchDAG(query="q", nodes=[_node("a"), _node("b", ["a"])])
    assert dag.node_map()["b"].depends_on == ["a"]
    assert [n.id for n in dag.ready_nodes()] == ["a"]


def test_duplicate_ids_rejected():
    with pytest.raises(ValidationError, match="duplicate node ids"):
        ResearchDAG(query="q", nodes=[_node("a"), _node("a")])


def test_unknown_dependency_rejected():
    with pytest.raises(ValidationError, match="unknown node"):
        ResearchDAG(query="q", nodes=[_node("a", ["ghost"])])


def test_self_dependency_rejected():
    with pytest.raises(ValidationError, match="cannot depend on itself"):
        ResearchDAG(query="q", nodes=[_node("a", ["a"])])


def test_cycle_rejected():
    with pytest.raises(ValidationError, match="cycle"):
        ResearchDAG(
            query="q",
            nodes=[_node("a", ["b"]), _node("b", ["a"])],
        )


def test_empty_nodes_rejected():
    with pytest.raises(ValidationError):
        ResearchDAG(query="q", nodes=[])


def test_ready_nodes_respects_dependencies():
    dag = ResearchDAG(query="q", nodes=[_node("a"), _node("b", ["a"])])
    assert [n.id for n in dag.ready_nodes()] == ["a"]
    from src.models import NodeStatus

    a = dag.node_map()["a"]
    a.status = NodeStatus.DONE
    assert [n.id for n in dag.ready_nodes()] == ["b"]
    assert not dag.is_terminal()
    dag.node_map()["b"].status = NodeStatus.DONE
    assert dag.is_terminal()
    assert not dag.has_failures()


def test_eval_report_rejects_inconsistent_overall_score():
    scores = [
        EvalCriterionScore(criterion=EvalCriterion.FAITHFULNESS, score=5, rationale="r"),
        EvalCriterionScore(criterion=EvalCriterion.STRUCTURAL_COMPLIANCE, score=5, rationale="r"),
    ]
    with pytest.raises(ValidationError, match="inconsistent"):
        EvalReport(query_id="x", scores=scores, overall_score=1.0, passed=False, summary="s")


def test_eval_report_accepts_consistent_overall_score():
    scores = [
        EvalCriterionScore(criterion=EvalCriterion.FAITHFULNESS, score=4, rationale="r"),
        EvalCriterionScore(criterion=EvalCriterion.STRUCTURAL_COMPLIANCE, score=2, rationale="r"),
    ]
    report = EvalReport(query_id="x", scores=scores, overall_score=3.0, passed=True, summary="s")
    assert report.overall_score == 3.0
