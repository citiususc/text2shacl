"""A run's budget history reaches its trace in either layout:

    python tests/integration/workflows/test_trace_budget_events.py
"""

import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.workflow as s  # noqa: E402
from tests.support.workflow import Run  # noqa: E402

from text2shacl.runtime.execution_budget import BUDGET_EXHAUSTED, BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow as System  # noqa: E402
from text2shacl.runtime.tracing.schema import TraceConfig  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def traced(directory, layout, limits=None):
    run = Run(s.CORE, grounder=[s.CORE["ground"]("C1")])
    system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id, ontology_linker_runner_factory=run.linker_factory,
                    trace_config=TraceConfig(level="SUMMARY", output_dir=directory, run_directory=directory, layout=layout), budgets=limits)
    return system.generate_with_state(run.request)


def main():
    with tempfile.TemporaryDirectory() as directory:
        result, _ = traced(directory, "run")
        records = [json.loads(line) for line in open(os.path.join(directory, "events.jsonl"), encoding="utf-8")]
        events = [r for r in records if r["record"] == "budget"]
        check("the run layout carries the budget's consumption", result.shape and events and all(e["event"] == "consumed" for e in events))
        check("  ... each event tied to its step, and the end record stays last",
              all(e["step_id"] for e in events) and records[-1]["record"] == "end" and records[0]["record"] == "run")
    with tempfile.TemporaryDirectory() as directory:
        traced(directory, "run", BudgetLimits(run=ResourceLimits(model_calls=0)))
        records = [json.loads(line) for line in open(os.path.join(directory, "events.jsonl"), encoding="utf-8")]
        check("a refusal is there too", any(r["record"] == "budget" and r["event"] == BUDGET_EXHAUSTED for r in records))
    with tempfile.TemporaryDirectory() as directory:
        result, _ = traced(directory, "classic")
        document = json.load(open(result.details["trace"]["path"], encoding="utf-8"))
        check("the classic layout keeps it beside the steps, as before", document["budget_events"])
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
