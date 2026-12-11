import asyncio
import json
from src.orchestrator import Orchestrator

QUERY = (
    "Compare Apple and NVIDIA's revenue growth from 2022 to 2024, and explain "
    "the primary business risk each company discloses in its recent filings."
)

async def main():
    run, report = await Orchestrator().run_and_evaluate(QUERY)
    result = {
        "query": QUERY,
        "dag_nodes": [
            {"id": n.id, "type": n.node_type.value, "status": n.status.value,
             "tool_input": n.tool_input, "depends_on": n.depends_on,
             "duration_ms": n.duration_ms}
            for n in run.dag.nodes
        ],
        "synthesis": run.synthesis,
        "eval": {
            "overall_score": report.overall_score,
            "passed": report.passed,
            "summary": report.summary,
            "scores": [
                {"criterion": s.criterion.value, "score": s.score, "rationale": s.rationale}
                for s in report.scores
            ],
        },
    }
    print(json.dumps(result, indent=2, default=str))

asyncio.run(main())
