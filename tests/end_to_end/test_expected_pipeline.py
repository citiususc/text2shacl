"""The expected-pipeline E2E campaign: the CURRENT pipeline, end to end, against its expected behaviour.

Every canonical scenario starts from raw requirement text + the synthetic ontology (``expected_pipeline_harness.ONTOLOGY``) and
runs the real orchestration (``FullWorkflow.generate_with_state``) with the PRODUCTION Ontology
Linker and Target Selector runners; every model-backed agent answers from a strict script (``expected_pipeline_harness``):
an unexpected call, an unused scripted reply or a call for another constraint fails the scenario. Fault-injection
scenarios use only the permitted seams (a controlled compiler failure or declared gap, a controlled artifact or
persisted-state mutation, a controlled malformed or failing reply), each labeled in its scenario.

Categories: EXPECTED_SUCCESS, EXPECTED_SEMANTIC_STOP, EXPECTED_OPERATIONAL_STOP, ADVERSARIAL_STATE, FAULT_INJECTION.
No real model, no network, no input. ``--report PATH`` writes the per-scenario records (JSON).

    python tests/end_to_end/test_expected_pipeline.py
"""

from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.expected_pipeline_corpus as corpus  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    report = argv[argv.index("--report") + 1] if "--report" in argv else None
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    started = time.perf_counter()
    records = corpus.run_corpus(check, only=only)
    elapsed = time.perf_counter() - started
    if report:
        with open(report, "w", encoding="utf-8") as handle:
            json.dump({"records": records, "seconds": round(elapsed, 2)}, handle, indent=1, sort_keys=True, default=str)
    passed = all(CHECKS)
    print(f"\n{len(records)} scenarios in {elapsed:.1f}s")
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
