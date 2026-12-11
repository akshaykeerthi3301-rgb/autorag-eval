"""Evaluator Agent: LLM-as-a-Judge.

Grades a finished run on three 1-5 criteria: faithfulness, structural
compliance, and hallucination-bound. In mock mode (or on live-call failure)
it falls back to a deterministic lexical-overlap heuristic — enough to prove
the scoring pipeline end-to-end, not a claim that it grades quality as well
as a live judge does (see README §1.7's stated trade-off).
"""
from __future__ import annotations

import logging

from langsmith import traceable

from src.agents.worker import collect_grounding_facts
from src.llm.client import LLMClient
from src.models import EvalCriterion, EvalCriterionScore, EvalReport, GoldenQuery, NodeType, RunState

logger = logging.getLogger("autorag.evaluator")

_SYSTEM_PROMPT = """You are the Evaluator agent (LLM-as-a-Judge) in a financial research system.
Grade the given synthesis on three criteria, each an integer 1-5:
- faithfulness: does it stick to facts actually grounded in the citations/data provided?
- structural_compliance: is it well-organized, complete, and responsive to the query?
- hallucination_bound: does it avoid inventing numbers, sources, or claims not supported by the data?
IMPORTANT: judge faithfulness and hallucination_bound ONLY against the grounding
facts given to you below, not your own outside knowledge of the real-world
companies/tickers named in the query. This system may use a simplified or
synthetic dataset that intentionally differs from real-world figures — that is
not a defect, and a correct citation of a synthetic fact should never be
penalized just because it doesn't match what you separately know to be true.
Return JSON: {"scores": [{"criterion": "faithfulness", "score": int, "rationale": str},
{"criterion": "structural_compliance", "score": int, "rationale": str},
{"criterion": "hallucination_bound", "score": int, "rationale": str}], "summary": str}
"""


def _grounding_facts_for(run: RunState) -> list[str]:
    synth_nodes = [n for n in run.dag.nodes if n.node_type == NodeType.SYNTHESIZE]
    if not synth_nodes:
        return []
    facts, _citations = collect_grounding_facts(synth_nodes[0], run.dag)
    return facts


class Evaluator:
    def __init__(self, client: LLMClient | None = None, pass_threshold: float = 3.5):
        self.client = client or LLMClient()
        self.pass_threshold = pass_threshold

    @traceable(name="evaluator.evaluate")
    def evaluate(self, run: RunState, golden: GoldenQuery | None = None) -> EvalReport:
        synthesis = run.synthesis or ""
        if not self.client.mock_mode:
            try:
                return self._evaluate_live(run, synthesis, golden)
            except Exception as exc:  # noqa: BLE001 - any LLM/schema failure triggers the fallback
                logger.warning("evaluator_llm_failed, falling back to heuristic: %s", exc)
        return self._evaluate_heuristic(run, synthesis, golden)

    def _evaluate_live(self, run: RunState, synthesis: str, golden: GoldenQuery | None) -> EvalReport:
        expected = golden.expected_facts if golden else []
        grounding_facts = _grounding_facts_for(run)
        user = (
            f"Query: {run.dag.query}\n\n"
            f"Synthesis:\n{synthesis}\n\n"
            f"Grounding facts available to the synthesis (the ONLY source of truth "
            f"for faithfulness/hallucination grading):\n"
            + ("\n".join(f"- {f}" for f in grounding_facts) if grounding_facts else "(none)")
            + f"\n\nExpected facts (may be empty for ad-hoc queries): {expected}"
        )
        # max_tokens bumped from the client default (1500) — richer syntheses
        # (real search + real financial data produce much longer answers than
        # mock mode ever did) need a correspondingly longer judge response;
        # 1500 was observed live cutting the JSON off mid-string.
        raw = self.client.complete_json(system=_SYSTEM_PROMPT, user=user, max_tokens=2500)
        scores = [EvalCriterionScore(**s) for s in raw["scores"]]
        overall = sum(s.score for s in scores) / len(scores)
        threshold = golden.min_pass_score if golden else self.pass_threshold
        return EvalReport(
            query_id=golden.id if golden else run.dag.id,
            scores=scores,
            overall_score=overall,
            passed=overall >= threshold,
            summary=raw.get("summary", ""),
        )

    def _evaluate_heuristic(self, run: RunState, synthesis: str, golden: GoldenQuery | None) -> EvalReport:
        text = synthesis.lower()
        abstained = "no grounded data" in text or "unable to answer" in text

        if golden and golden.expected_facts:
            hits = sum(1 for fact in golden.expected_facts if _keyword_overlap(fact, text))
            faithfulness = 1 + round(4 * hits / len(golden.expected_facts))
        else:
            faithfulness = 3 if synthesis else 1

        structural = 5 if len(synthesis.split()) >= 15 else (2 if synthesis else 1)

        if abstained:
            hallucination = 5
        elif run.dag.has_failures():
            hallucination = 2
        else:
            hallucination = 4

        scores = [
            EvalCriterionScore(
                criterion=EvalCriterion.FAITHFULNESS,
                score=faithfulness,
                rationale="lexical overlap with expected_facts (mock heuristic, not an LLM judgment)",
            ),
            EvalCriterionScore(
                criterion=EvalCriterion.STRUCTURAL_COMPLIANCE,
                score=structural,
                rationale="length/non-emptiness heuristic (mock heuristic)",
            ),
            EvalCriterionScore(
                criterion=EvalCriterion.HALLUCINATION_BOUND,
                score=hallucination,
                rationale="abstention + upstream-failure heuristic (mock heuristic)",
            ),
        ]
        overall = sum(s.score for s in scores) / len(scores)
        threshold = golden.min_pass_score if golden else self.pass_threshold
        return EvalReport(
            query_id=golden.id if golden else run.dag.id,
            scores=scores,
            overall_score=overall,
            passed=overall >= threshold,
            summary=f"[mock-mode heuristic] overall {overall:.2f}/5 vs threshold {threshold}",
        )


def _keyword_overlap(fact: str, text: str) -> bool:
    keywords = [w for w in fact.lower().split() if len(w) > 3]
    if not keywords:
        return fact.lower() in text
    hits = sum(1 for w in keywords if w in text)
    return hits / len(keywords) >= 0.4
