---
title: AutoRAG-Eval
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# AutoRAG-Eval

**Multi-Agent Financial Research Orchestrator with a built-in LLM-as-a-Judge evaluation harness.**

Turns an arbitrary financial/research prompt into a planned, tool-executed, and
independently graded research answer — and proves the grading is trustworthy
with a golden-dataset regression suite you can run in CI.

---

## 1. Product Requirements Document

### 1.1 Problem statement
Financial research synthesis (comparing metrics across filings, reconciling
market data with qualitative commentary, bounding speculation) is exactly the
task LLMs are best at *and* least trustworthy for — hallucinated figures are
expensive. A single-shot chat answer gives no way to verify what was retrieved,
what was computed, and what was invented. AutoRAG-Eval separates those three
concerns into auditable stages and grades every run against a fixed rubric so
quality is a measured number, not a vibe.

### 1.2 Target persona
A high-end professional operating at the intersection of business strategy and
technical execution (e.g. a fintech founder, PM, or quant) who needs verified
synthesis of financial metrics, market data, and qualitative research — and
who will not accept "trust me" as an answer. They read the trace, not just the
output.

### 1.3 User flows

**Flow A — Ad-hoc research query**
1. User types a financial/research prompt into the Streamlit app (e.g. "Compare
   the margin trajectory and key risk factors of Company X over the last two
   fiscal years").
2. Planner Agent decomposes it into a DAG of subtasks (retrieval, computation,
   synthesis nodes with declared dependencies).
3. Worker Agents execute each DAG node in topological order (parallel where
   the DAG allows), calling tools (search retrieval, financial data parsing,
   calculator) with Pydantic-validated inputs/outputs.
4. User watches state transitions live in the sidebar: `PENDING → RUNNING →
   DONE/FAILED` per node, with the tool call and result shown as it lands.
5. Final synthesis is assembled from completed node outputs.
6. Evaluator Agent grades the synthesis against faithfulness, structural
   compliance, and hallucination-bound criteria (1-5 scale each) and returns a
   structured verdict with rationale.
7. User reviews the answer plus its evaluation report side by side.

**Flow B — Regression check ("did my prompt/tool change break anything?")**
1. Developer runs `python -m src.evaluation.eval_harness` (or the "Run Golden
   Suite" button in the app).
2. Harness replays all golden-dataset queries through the same orchestrator.
3. Evaluator Agent scores each run against that query's expected-truth
   baseline.
4. Harness prints a scorecard (per-query + aggregate) and exits non-zero if
   any query drops below the configured pass threshold — wireable into CI.

**Flow C — Zero-key demo / offline dev**
1. No `ANTHROPIC_API_KEY` set (or `AUTORAG_FORCE_MOCK=1`).
2. Every LLM call routes to a deterministic mock responder instead of the
   network.
3. Full pipeline (plan → execute → evaluate) still runs end-to-end so the
   *wiring* is always testable without spending a token or needing
   credentials.

### 1.4 System components

| Component | Responsibility | Key file |
|---|---|---|
| Planner Agent | Prompt → DAG of typed subtasks | `src/agents/planner.py` |
| Worker Agent | Executes one DAG node: calls a tool or synthesizes text | `src/agents/worker.py` |
| Evaluator Agent | Grades a finished run vs. golden truth (LLM-as-a-Judge) | `src/agents/evaluator.py` |
| Orchestrator | Async state machine: schedules nodes, retries, logs transitions | `src/orchestrator.py` |
| Tools | Search retrieval, financial data parsing, calculator — all Pydantic-validated | `src/tools/` |
| LLM Client | Anthropic wrapper: retry/backoff, mock-mode fallback | `src/llm/client.py` |
| Eval Harness | Golden dataset + automated scoring runner | `src/evaluation/` |
| Frontend | Streamlit UI: query box, live trace, eval report | `app.py` |

### 1.5 Non-goals
- Not a live brokerage or execution system — read-only research synthesis.
- Not a general-purpose RAG framework — the tool set is deliberately narrow
  (financial/market research) rather than pluggable-for-anything.
- Not optimizing for lowest latency — optimizing for auditability first.

### 1.6 Success criteria
- **Functional:** a query goes from prompt → DAG → executed nodes → graded
  synthesis with zero unhandled exceptions, in both mock and live mode.
- **Evaluation quality:** golden dataset covers ≥12 distinct query shapes
  (comparison, single-metric lookup, multi-hop, adversarial/unanswerable,
  numerical-reasoning); harness produces a stable score for each on repeated
  mock-mode runs (determinism check).
- **Resilience:** any tool or LLM call failure is retried with backoff and
  surfaces as a typed `FAILED` node state, never a crash — the orchestrator
  always terminates and always returns a result (even if partial/degraded).
- **Test coverage:** `pytest` green with zero network access required.
- **Observability:** every state transition is a structured, timestamped log
  line; a user can reconstruct exactly what happened from the trace alone.

### 1.7 Architectural trade-offs (explicit)
- **Custom asyncio state loop over LangGraph** — full control and zero
  framework-version drift, at the cost of building checkpointing/visualization
  ourselves (covered by structured logging instead of a graph UI).
- **Mock-mode LLM fallback over "requires API key to run at all"** — keeps the
  test suite and CI deterministic and free, at the cost of mock responses
  being intentionally simple (rule-based, not generative) — they validate
  *wiring*, not *quality*. Quality validation is what live mode + the golden
  dataset are for.
- **Narrow fixed tool set over a plugin architecture** — matches the stated
  scope (financial research) and keeps Pydantic schemas exhaustive/reviewable
  instead of open-ended.

---

## 2. Architecture

```
                         ┌─────────────────┐
   user prompt  ───────▶ │  Planner Agent   │  prompt → DAG[TaskNode]
                         └────────┬─────────┘
                                  │ DAG
                                  ▼
                         ┌─────────────────┐
                         │   Orchestrator   │  topological scheduler
                         │  (asyncio loop)  │  retry / backoff / logging
                         └────────┬─────────┘
                     dispatches nodes in dependency order
                                  ▼
                 ┌────────────────────────────────┐
                 │           Worker Agent(s)        │
                 │  tool_call | synthesize          │
                 └───────┬──────────┬──────────┬────┘
                         ▼          ▼          ▼
                 web_search   financial_data  calculator
                 (Pydantic-validated Tool I/O, retried on failure)
                                  │
                                  ▼
                         assembled synthesis
                                  │
                                  ▼
                         ┌─────────────────┐
                         │ Evaluator Agent  │  LLM-as-a-Judge
                         │ (faithfulness /  │  1-5 scale, structured verdict
                         │  structure /     │
                         │  hallucination)  │
                         └────────┬─────────┘
                                  ▼
                          EvalReport → Streamlit UI / eval_harness scorecard
```

## 3. Repository layout

```
AutoRAG-Eval/
├── app.py                       # Streamlit frontend
├── src/
│   ├── config.py                # env loading, model selection, mock-mode flag
│   ├── models.py                # Pydantic v2 schemas (DAG, TaskNode, ToolResult, EvalScore...)
│   ├── orchestrator.py           # async state machine
│   ├── llm/client.py             # Anthropic wrapper + mock responder
│   ├── agents/
│   │   ├── planner.py
│   │   ├── worker.py
│   │   └── evaluator.py
│   ├── tools/
│   │   ├── base.py               # Tool ABC + retry decorator
│   │   ├── web_search.py
│   │   ├── financial_data.py
│   │   └── calculator.py
│   └── evaluation/
│       ├── golden_dataset.py     # 12 golden queries + expected truths
│       ├── rubric.py             # scoring rubric / prompt templates
│       └── eval_harness.py       # scoring runner + CLI + scorecard
├── tests/
└── docs/
```

## 4. Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # optional — leave ANTHROPIC_API_KEY blank for mock mode

pytest                          # full suite, mock-mode, no network required

python -m src.evaluation.eval_harness     # golden-suite scorecard (CLI)

streamlit run app.py            # interactive UI
```

Live mode: set `ANTHROPIC_API_KEY` in `.env`. Everything else is identical —
the orchestrator and tools don't know or care whether the LLM client is mocked.

### Zero-cost live mode (Gemini)

No Anthropic budget needed — Google's Gemini free tier (no card required)
works as a drop-in backend:

```
AUTORAG_LLM_PROVIDER=gemini
GEMINI_API_KEY=...   # https://aistudio.google.com/apikey
```

`src/llm/client.py` branches on `AUTORAG_LLM_PROVIDER` for client construction
and the raw API call only — `complete()`/`complete_json()`, and everything
built on top of them (planner, worker synthesis, evaluator), are fully
provider-agnostic. LangSmith tracing covers both backends
(`wrap_anthropic`/`wrap_gemini`).

## 5. Observability

Every orchestrator state transition is emitted as one structured JSON log line
via `src/orchestrator.py`'s logger (`node_id`, `status`, `attempt`,
`duration_ms`, `error`). In the Streamlit app these are rendered live in the
trace panel; from the CLI they go to stdout and can be piped to
`jq`/redirected to a file for post-hoc debugging.

### LangSmith tracing (optional)

For a hosted, queryable trace tree (not just local logs), set in `.env`:

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_...
LANGSMITH_PROJECT=autorag-eval
```

Off by default — with no key set, the `@traceable` decorators and the
`wrap_anthropic()`-wrapped LLM client are no-ops (verified: `langsmith`'s own
`tracing_is_enabled()` returns `False` with no env vars set), so there's zero
behavior change and zero network calls in mock mode or CI.

With it on, one full research query becomes a single nested trace in
[smith.langchain.com](https://smith.langchain.com/):

```
orchestrator.run_and_evaluate
├── orchestrator.run
│   ├── planner.plan
│   ├── orchestrator.execute_node (fin_AAPL)
│   ├── orchestrator.execute_node (fin_MSFT)
│   └── orchestrator.execute_node (synthesize)
│       └── ChatAnthropic (llm run — tokens, latency, cost)
└── evaluator.evaluate
    └── ChatAnthropic (llm run, when not using the mock heuristic)
```

Skills for querying/exporting that trace data, generating eval datasets from
it, and building custom evaluators are installed under `.claude/skills/`
(from [langchain-ai/langsmith-skills](https://github.com/langchain-ai/langsmith-skills)).

## 6. Safety

Read-only research synthesis. No tool in `src/tools/` can place an order,
move funds, or write to an external system — `financial_data.py` and
`web_search.py` are retrieval-only, and in this repo both default to a mock
data provider so the project runs with zero external credentials.
