"""Streamlit frontend: submit a query, watch the multi-agent DAG trace play
back, and review the LLM-as-a-Judge evaluation report — plus a one-click
golden-suite run for regression checking, the same check CI runs.
"""
from __future__ import annotations

import asyncio
import time

import streamlit as st

from src.config import settings
from src.evaluation.eval_harness import run_golden_suite
from src.evaluation.golden_dataset import GOLDEN_DATASET
from src.models import NodeStatus
from src.orchestrator import Orchestrator

st.set_page_config(page_title="AutoRAG-Eval", page_icon="📊", layout="wide")

if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = Orchestrator()

st.title("AutoRAG-Eval")
st.caption("Multi-Agent Financial Research Orchestrator + LLM-as-a-Judge evaluation harness")

if settings.mock_mode:
    st.info("🟡 MOCK MODE — no ANTHROPIC_API_KEY set (or AUTORAG_FORCE_MOCK=1). "
            "Planning/synthesis/grading use deterministic rule-based fallbacks.")
else:
    st.success("🟢 LIVE MODE — calling the Anthropic API for planning, synthesis, and grading.")

tab_research, tab_golden = st.tabs(["Research query", "Golden suite"])

_STATUS_ICON = {
    NodeStatus.PENDING: "⚪",
    NodeStatus.RUNNING: "🔵",
    NodeStatus.DONE: "🟢",
    NodeStatus.FAILED: "🔴",
    NodeStatus.SKIPPED: "⚫",
}

with tab_research:
    query = st.text_area(
        "Financial/research prompt",
        placeholder="e.g. Compare the net margin of Apple and Microsoft in fiscal year 2024.",
        height=80,
    )
    run_clicked = st.button("Run research", type="primary", disabled=not query.strip())

    if run_clicked:
        with st.spinner("Planning → executing → evaluating..."):
            run, report = asyncio.run(st.session_state.orchestrator.run_and_evaluate(query))
        st.session_state.last_run = run
        st.session_state.last_report = report

    if "last_run" in st.session_state:
        run = st.session_state.last_run
        report = st.session_state.last_report

        st.subheader("Execution DAG trace")
        trace_placeholder = st.empty()
        rows = []
        for node in run.dag.nodes:
            rows.append(node)
            with trace_placeholder.container():
                for n in rows:
                    icon = _STATUS_ICON[n.status]
                    duration = f"{n.duration_ms:.0f}ms" if n.duration_ms is not None else "—"
                    st.markdown(
                        f"{icon} **{n.id}** `{n.node_type.value}` — {n.status.value} ({duration})  \n"
                        f"&nbsp;&nbsp;&nbsp;&nbsp;{n.description}"
                    )
                    if n.error:
                        st.caption(f"⚠️ {n.error}")
            time.sleep(0.12)

        st.subheader("Synthesis")
        st.write(run.synthesis or "_No synthesis produced._")

        st.subheader("Evaluation report (LLM-as-a-Judge)")
        cols = st.columns(len(report.scores) + 1)
        for col, score in zip(cols, report.scores):
            with col:
                st.metric(score.criterion.value.replace("_", " ").title(), f"{score.score}/5")
                st.caption(score.rationale)
        with cols[-1]:
            st.metric("Overall", f"{report.overall_score:.2f}/5", delta="PASS" if report.passed else "FAIL")
        st.caption(report.summary)

        with st.expander("Raw structured log (observability trace)"):
            st.json(run.logs)

with tab_golden:
    st.write(
        f"Runs all {len(GOLDEN_DATASET)} golden-dataset queries through the same orchestrator "
        "and grades each against its expected-truth baseline — the regression gate that "
        "`python -m src.evaluation.eval_harness` also runs in CI."
    )
    if st.button("Run golden suite"):
        with st.spinner("Replaying golden dataset..."):
            results = asyncio.run(run_golden_suite(st.session_state.orchestrator))
        st.session_state.golden_results = results

    if "golden_results" in st.session_state:
        results = st.session_state.golden_results
        passed = sum(1 for _, _, r in results if r.passed)
        st.metric("Golden suite pass rate", f"{passed}/{len(results)}")
        for golden, run, report in results:
            status = "✅ PASS" if report.passed else "❌ FAIL"
            with st.expander(f"{status} — {golden.id} ({golden.category}) — {report.overall_score:.2f}/5"):
                st.write(f"**Query:** {golden.query}")
                st.write(f"**Synthesis:** {run.synthesis}")
                for s in report.scores:
                    st.write(f"- {s.criterion.value}: {s.score}/5 — {s.rationale}")
