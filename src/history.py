"""Local research-history log — append-only JSONL, gitignored (see .gitignore).

Fixes the "every query is a stateless one-shot" gap: each research-tab run
gets appended here so the Streamlit "History" tab has something to show
across sessions, without needing a real database for what is still a
single-user local tool.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from src.models import EvalReport, RunState

HISTORY_PATH = Path(__file__).resolve().parent.parent / "outputs" / "history" / "runs.jsonl"


def append_run(run: RunState, report: EvalReport | None) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": time.time(),
        "query": run.dag.query,
        "synthesis": run.synthesis,
        "node_count": len(run.dag.nodes),
        "had_failures": run.dag.has_failures(),
        "provider_statuses": [s.model_dump() for s in run.provider_statuses],
        "overall_score": report.overall_score if report else None,
        "passed": report.passed if report else None,
    }
    with HISTORY_PATH.open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def load_history(limit: int = 50) -> list[dict]:
    """Most recent runs first."""
    if not HISTORY_PATH.exists():
        return []
    lines = [line for line in HISTORY_PATH.read_text().splitlines() if line.strip()]
    records = [json.loads(line) for line in lines[-limit:]]
    return list(reversed(records))
