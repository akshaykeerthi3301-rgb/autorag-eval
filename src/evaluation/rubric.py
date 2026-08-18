"""Scoring rubric constants + scorecard rendering.

Kept separate from `agents/evaluator.py` so the grading *criteria* and the
CLI/UI *presentation* of results can change independently.
"""
from __future__ import annotations

from src.models import EvalReport, GoldenQuery, RunState

CRITERIA_DESCRIPTIONS: dict[str, str] = {
    "faithfulness": "Does the synthesis stick to facts actually grounded in retrieved data/citations?",
    "structural_compliance": "Is the answer well-organized, complete, and responsive to the query?",
    "hallucination_bound": "Does the answer avoid inventing numbers, sources, or unsupported claims?",
}

DEFAULT_PASS_THRESHOLD = 3.5


def render_scorecard(results: list[tuple[GoldenQuery, RunState, EvalReport]]) -> str:
    lines = ["AutoRAG-Eval — Golden Suite Scorecard", "=" * 64]
    total = 0.0
    for golden, _run, report in results:
        status = "PASS" if report.passed else "FAIL"
        lines.append(f"[{status}] {golden.id} ({golden.category}) — {report.overall_score:.2f}/5")
        lines.append(f"    query: {golden.query}")
        for s in report.scores:
            lines.append(f"    - {s.criterion.value}: {s.score}/5 — {s.rationale}")
        total += report.overall_score

    avg = total / len(results) if results else 0.0
    passed = sum(1 for _, _, report in results if report.passed)
    lines.append("=" * 64)
    lines.append(f"Aggregate: {passed}/{len(results)} passed, avg overall {avg:.2f}/5")
    return "\n".join(lines)
