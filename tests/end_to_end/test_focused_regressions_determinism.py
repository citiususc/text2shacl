"""Determinism of the focused regression scenarios: semantic outputs, selected artifact digests, final
graphs, Reviews, Assumptions, status, operation identities, presentation fragments and the functional
fingerprint of each projected scenario (``focused_regression_checks.PROJECTED``) are identical in fresh interpreters under
PYTHONHASHSEED 0, 1337 and 4242.

    python tests/end_to_end/test_focused_regressions_determinism.py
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
PARTS = ("status", "groundings", "routes", "digests", "graph", "reviews", "assumptions", "operations", "fragments",
         "functional", "corrector_inputs")
CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def dump(seed: str, directory: str) -> dict:
    path = os.path.join(directory, f"step30-{seed}.json")
    env = {**os.environ, "PYTHONHASHSEED": seed, "DATABRICKS_BASE_URL": "", "DATABRICKS_TOKEN": "", "HF_TOKEN": "",
           "HUGGINGFACEHUB_API_TOKEN": "", "HF_HUB_OFFLINE": "1"}
    done = subprocess.run([sys.executable, "-B", str(TEST_ROOT / 'tests/end_to_end/test_focused_regressions.py'), "--dump",
                           path], cwd=REPO, env=env, capture_output=True, text=True)
    check(f'seed{seed}: the projection is produced in a fresh interpreter (exit{done.returncode})',
          done.returncode == 0)
    if done.returncode != 0:
        print(done.stderr[-2000:])
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='text2shacl-regressions-determinism-') as directory:
        runs = {seed: dump(seed, directory) for seed in SEEDS}
    reference = runs[SEEDS[0]]
    reviews = sum(len(v.get("reviews") or []) for v in reference.values())
    operations = sum(len(v.get("operations") or []) for v in reference.values())
    check(f"the projection is not vacuous ({len(reference)} scenarios, {reviews} Reviews, {operations} operations)",
          len(reference) >= 9 and reviews >= 8 and operations >= 80)
    for sid in sorted(reference):
        for part in PARTS:
            differing = [seed for seed in SEEDS[1:] if (runs[seed].get(sid) or {}).get(part) != reference[sid].get(part)]
            check(f"{sid} {part}: identical under seeds {', '.join(SEEDS)}"
                  + (f" (differs under {differing})" if differing else ""), not differing)
    passed = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
