import asyncio

from src.evaluation.eval_harness import run_golden_suite
from src.evaluation.golden_dataset import GOLDEN_DATASET
from src.evaluation.rubric import render_scorecard


def test_golden_suite_runs_every_query_with_bounded_scores():
    results = asyncio.run(run_golden_suite())
    assert len(results) == len(GOLDEN_DATASET)
    for _golden, run, report in results:
        assert run.dag.is_terminal()
        assert 1 <= report.overall_score <= 5

    scorecard = render_scorecard(results)
    assert "Aggregate" in scorecard


def test_golden_suite_is_deterministic_in_mock_mode():
    results_a = asyncio.run(run_golden_suite())
    results_b = asyncio.run(run_golden_suite())
    assert [r.overall_score for _, _, r in results_a] == [r.overall_score for _, _, r in results_b]


def test_golden_suite_mostly_passes_in_mock_mode():
    """Sanity floor on the mock heuristic + rule-based planner combo — not a
    quality bar (see README §1.7), just proof the wiring isn't miscalibrated."""
    results = asyncio.run(run_golden_suite())
    passed = sum(1 for _, _, r in results if r.passed)
    assert passed >= 8
