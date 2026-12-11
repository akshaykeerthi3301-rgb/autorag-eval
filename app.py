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
from src.history import append_run, load_history
from src.models import NodeStatus, NodeType, ProviderStatus
from src.orchestrator import Orchestrator

st.set_page_config(page_title="AutoRAG-Eval", page_icon="📊", layout="wide")

if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = Orchestrator()

st.title("AutoRAG-Eval")
st.caption("Multi-Agent Financial Research Orchestrator + LLM-as-a-Judge evaluation harness")

mode_col, data_col = st.columns(2)
with mode_col:
    if settings.mock_mode:
        st.info("🟡 MOCK MODE — no API key configured (or AUTORAG_FORCE_MOCK=1). "
                "Planning/synthesis/grading use deterministic rule-based fallbacks.")
    else:
        st.success(f"🟢 LIVE MODE — primary: {settings.llm_provider}"
                   + (f", backup: {settings.llm_backup_provider}" if settings.backup_available else ""))
with data_col:
    if settings.data_source == "sec_edgar":
        st.success("🟢 REAL DATA — financial_data reads live from SEC EDGAR (any US-listed ticker).")
    else:
        st.info("🟡 MOCK DATA — financial_data uses a 4-ticker offline dataset. "
                "Set AUTORAG_DATA_SOURCE=sec_edgar for real filings.")

with st.expander("⚠️ Known limitations — read before you query", expanded=True):
    st.markdown(
        "- **EBITDA is US-filer only.** It's computed from SEC XBRL tags; there is no "
        "international EBITDA path — a non-US ticker asking for it fails by design, not by bug.\n"
        "- **International figures (Yahoo) are trailing-twelve-month, not a fiscal year**, and are "
        "reported in the company's own currency (e.g. ₹ for NSE/BSE tickers) — never assumed to be USD.\n"
        "- **`debt_to_equity` means two different things depending on source.** SEC path = total "
        "liabilities ÷ equity. Yahoo path = interest-bearing debt ÷ equity. The two ratios are "
        "**not comparable** even for the same company on the same day."
    )

def _dependency_rows() -> list[tuple[str, str, str]]:
    """One row per external dependency this product can call. Config-derived,
    no live network pings — the point is a single place to see what's wired
    up today, not a real-time health monitor."""
    rows = []

    primary_ok = bool(settings.api_key_for(settings.llm_provider))
    rows.append((
        "🟢" if primary_ok else "⚫",
        f"Primary LLM — {settings.llm_provider}",
        "configured" if primary_ok else "no API key — mock mode active",
    ))

    if settings.llm_backup_provider:
        backup_ok = settings.backup_available
        rows.append((
            "🟢" if backup_ok else "🟠",
            f"Backup LLM — {settings.llm_backup_provider}",
            "configured" if backup_ok else "set as backup but no API key",
        ))
    else:
        rows.append(("⚫", "Backup LLM", "not configured — no failover if primary fails"))

    rows.append((
        "🟢" if settings.data_source == "sec_edgar" else "⚫",
        "SEC EDGAR (financial_data, US tickers)",
        "in use — free, keyless" if settings.data_source == "sec_edgar" else "not in use — mock data active",
    ))

    rows.append((
        "🟢" if settings.international_data_source == "yahoo_unofficial" else "⚫",
        "Yahoo Finance unofficial (financial_data, non-US tickers)",
        "enabled — opt-in, unofficial API, may break without notice"
        if settings.international_data_source == "yahoo_unofficial"
        else "disabled — non-US tickers will fail",
    ))

    tavily_ok = settings.web_search_source == "tavily" and bool(settings.tavily_api_key)
    rows.append((
        "🟢" if tavily_ok else "⚫",
        "Tavily (web_search)",
        "configured"
        if tavily_ok
        else ("set as source but no API key" if settings.web_search_source == "tavily" else "not in use — mock corpus active"),
    ))
    return rows


with st.expander("Dependency health — 5 external services this product can call"):
    for icon, label, detail in _dependency_rows():
        st.markdown(f"{icon} **{label}** — {detail}")

tab_research, tab_golden, tab_history = st.tabs(["Research query", "Golden suite", "History"])

_STATUS_ICON = {
    NodeStatus.PENDING: "⚪",
    NodeStatus.RUNNING: "🔵",
    NodeStatus.DONE: "🟢",
    NodeStatus.FAILED: "🔴",
    NodeStatus.SKIPPED: "⚫",
}


def _status_badge(status: ProviderStatus) -> str:
    """One-line, honest answer to 'which model actually answered this?' —
    the #1 product gap flagged in review: a confident answer with no way to
    tell live from backup from mock."""
    label = status.stage.replace("_", " ").title()
    if status.used_deterministic_fallback:
        return f"⚫ **{label}**: deterministic fallback — {status.detail}"
    if status.used_backup:
        return f"🟠 **{label}**: backup — {status.provider} ({status.model})"
    if status.provider:
        return f"🟢 **{label}**: {status.provider} ({status.model})"
    return f"⚪ **{label}**: {status.detail or 'unknown'}"


_SOURCE_LABEL = {
    "mock": ("⚫", "mock data"),
    "sec_edgar": ("🟢", "SEC EDGAR (real)"),
    "yahoo_unofficial": ("🟠", "Yahoo Finance, unofficial (real)"),
    "tavily": ("🟢", "Tavily (real)"),
}


def _data_source_badge(node) -> str | None:
    """Which *data source*, not which LLM, answered this node — the gap
    flagged in review: model provenance was visible, data provenance wasn't."""
    if node.node_type not in (NodeType.FINANCIAL_DATA, NodeType.SEARCH):
        return None
    if not node.result or not node.result.success:
        return None
    source = node.result.data.get("source")
    icon, label = _SOURCE_LABEL.get(source, ("⚪", source or "unknown"))
    return f"{icon} data source: {label}"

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
        append_run(run, report)

    if "last_run" in st.session_state:
        run = st.session_state.last_run
        report = st.session_state.last_report

        if run.provider_statuses:
            st.markdown("  \n".join(_status_badge(s) for s in run.provider_statuses))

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
                    source_badge = _data_source_badge(n)
                    if source_badge:
                        st.caption(source_badge)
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

with tab_history:
    st.write(
        "Every research-query run gets appended here, locally, so a query "
        "you ran yesterday isn't gone the moment you close the tab."
    )
    history = load_history()
    if not history:
        st.caption("No runs yet — use the Research query tab, then check back here.")
    else:
        for record in history:
            ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(record["timestamp"]))
            score = record.get("overall_score")
            score_label = f"{score:.2f}/5" if score is not None else "—"
            status_icon = "✅" if record.get("passed") else ("❌" if record.get("passed") is False else "—")
            with st.expander(f"{status_icon} [{ts}] {record['query'][:80]} — {score_label}"):
                st.write(f"**Query:** {record['query']}")
                st.write(f"**Synthesis:** {record.get('synthesis') or '_none_'}")
                st.caption(
                    f"{record['node_count']} DAG nodes · "
                    f"{'had failures' if record['had_failures'] else 'no failures'}"
                )
                for ps in record.get("provider_statuses", []):
                    st.caption(_status_badge(ProviderStatus(**ps)))
