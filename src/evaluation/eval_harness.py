"""Golden-dataset regression runner + CLI scorecard.

    python -m src.evaluation.eval_harness

Replays every golden query through a fresh Orchestrator, grades each run
against its golden truth via the Evaluator (LLM-as-a-Judge, or the mock
heuristic fallback), and prints a scorecard. Exits non-zero if any query
falls below its `min_pass_score` — wireable directly into CI as the
project's regression gate.
"""
from __future__ import annotations

import asyncio
import sys

from src.evaluation.golden_dataset import GOLDEN_DATASET
from src.evaluation.rubric import render_scorecard
from src.models import EvalReport, GoldenQuery, RunState
from src.orchestrator import Orchestrator


async def run_golden_suite(
    orchestrator: Orchestrator | None = None,
) -> list[tuple[GoldenQuery, RunState, EvalReport]]:
    orchestrator = orchestrator or Orchestrator()
    results: list[tuple[GoldenQuery, RunState, EvalReport]] = []
    for golden in GOLDEN_DATASET:
        run, report = await orchestrator.run_and_evaluate(golden.query, golden=golden)
        results.append((golden, run, report))
    return results


def main() -> int:
    results = asyncio.run(run_golden_suite())
    print(render_scorecard(results))
    return 0 if all(report.passed for _, _, report in results) else 1


if __name__ == "__main__":
    sys.exit(main())
