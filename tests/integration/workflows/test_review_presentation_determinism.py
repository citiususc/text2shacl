"""Determinism of Review presentations: the corpus run in fresh interpreters under different
PYTHONHASHSEED values yields the same presentations (status, source identity, candidate and selected fragment ids, the
rendered fragments, the comment, the attempts) and the same ReviewAgent requests, in the same order, for every scenario
and for the nested / CLOSED service fixtures.

    python tests/integration/workflows/test_review_presentation_determinism.py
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
CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def dump(seed: str, directory: str) -> dict:
    path = os.path.join(directory, f"step26-{seed}.json")
    env = {**os.environ, "PYTHONHASHSEED": seed, "DATABRICKS_BASE_URL": "", "DATABRICKS_TOKEN": "", "HF_TOKEN": "",
           "HUGGINGFACEHUB_API_TOKEN": "", "HF_HUB_OFFLINE": "1"}
    done = subprocess.run([sys.executable, "-B", str(TEST_ROOT / 'tests/integration/workflows/test_review_presentation.py'), "--dump", path],
                          cwd=REPO, env=env, capture_output=True, text=True)
    check(f'seed{seed}: the projection is produced in a fresh interpreter (exit{done.returncode})',
          done.returncode == 0)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='text2shacl-presentation-determinism-') as directory:
        runs = {seed: dump(seed, directory) for seed in SEEDS}
    reference = runs[SEEDS[0]]
    check(f"the same scenarios under every seed ({len(reference)})", all(set(r) == set(reference) for r in runs.values()))
    presented = sum(1 for v in reference.values() for p in v.get("presentations") or [v.get("presentation") or {}]
                    if p.get("status") in ("PRESENTED", "NO_ARTIFACT"))
    check(f"the projection is not vacuous ({presented} presentations PRESENTED or NO_ARTIFACT)", presented >= 15)
    for sid in sorted(reference):
        differing = [seed for seed in SEEDS[1:] if runs[seed].get(sid) != reference[sid]]
        check(f"{sid}: presentations and requests identical under seeds {', '.join(SEEDS)}"
              + (f" (differs under {differing})" if differing else ""), not differing)
    passed = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
