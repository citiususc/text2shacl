"""Determinism of the expected-pipeline E2E campaign: the whole corpus run in fresh interpreters under
different PYTHONHASHSEED values yields the same routes, statuses, selected artifact digests, model-call sequences and
semantic final graphs (graph isomorphism digest; serialization bytes are not compared: no promise exists for them).

    python tests/end_to_end/test_expected_pipeline_determinism.py
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)
SEEDS = ("0", "1337", "4242")
COMPARED = ("final_status", "completion", "integration_status", "system_error", "call_sequence", "model_calls",
            "retries", "graph_digest", "nodes_ran")
PER_CONSTRAINT = ("links", "target", "target_method", "grounding", "direct_feature", "expression_kind", "route",
                  "generation_mode", "validator", "critic", "corrector", "selected", "artifact_digest", "integration",
                  "contribution", "failures")
CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def projection(record: dict) -> dict:
    return {**{k: record.get(k) for k in COMPARED},
            "constraints": {cid: {k: c.get(k) for k in PER_CONSTRAINT} for cid, c in (record.get("constraints") or {}).items()}}


def run(seed: str, directory: str) -> dict:
    path = os.path.join(directory, f"report-{seed}.json")
    env = {**os.environ, "PYTHONHASHSEED": seed, "DATABRICKS_BASE_URL": "", "DATABRICKS_TOKEN": "", "HF_TOKEN": "",
           "HUGGINGFACEHUB_API_TOKEN": "", "HF_HUB_OFFLINE": "1"}
    done = subprocess.run([sys.executable, "-B", str(TEST_ROOT / 'tests/end_to_end/test_expected_pipeline.py'), "--report", path],
                          cwd=REPO, env=env, capture_output=True, text=True)
    check(f"seed {seed}: the corpus passes in a fresh interpreter (exit {done.returncode})", done.returncode == 0)
    with open(path, encoding="utf-8") as handle:
        return {r["id"]: r for r in json.load(handle)["records"]}


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='text2shacl-pipeline-determinism-') as directory:
        runs = {seed: run(seed, directory) for seed in SEEDS}
    reference = runs[SEEDS[0]]
    check(f"the corpus has the same scenarios under every seed ({len(reference)})",
          all(set(r) == set(reference) for r in runs.values()))
    for sid in sorted(reference):
        expected = projection(reference[sid])
        differing = [seed for seed in SEEDS[1:] if projection(runs[seed].get(sid) or {}) != expected]
        check(f"{sid}: same routes, statuses, selected digests, call sequence and semantic final graph under seeds "
              f"{', '.join(SEEDS)}" + (f" (differs under {differing})" if differing else ""), not differing)
    passed = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
