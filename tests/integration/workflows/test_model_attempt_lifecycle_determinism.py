"""Determinism of the model-attempt lifecycle: operation ids, attempt numbering, dispositions, operation
summaries, run counters and lifecycle findings of a fixed set of runs are identical in fresh interpreters under different
PYTHONHASHSEED values. Timing never enters any of them.

    python tests/integration/workflows/test_model_attempt_lifecycle_determinism.py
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
    path = os.path.join(directory, f"step28-{seed}.json")
    env = {**os.environ, "PYTHONHASHSEED": seed, "DATABRICKS_BASE_URL": "", "DATABRICKS_TOKEN": "", "HF_TOKEN": "",
           "HUGGINGFACEHUB_API_TOKEN": "", "HF_HUB_OFFLINE": "1"}
    done = subprocess.run([sys.executable, "-B", str(TEST_ROOT / 'tests/integration/workflows/test_model_attempt_lifecycle.py'), "--dump",
                           path], cwd=REPO, env=env, capture_output=True, text=True)
    check(f'seed{seed}: the projection is produced in a fresh interpreter (exit{done.returncode})',
          done.returncode == 0)
    if done.returncode != 0:
        print(done.stderr[-2000:])
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='text2shacl-lifecycle-determinism-') as directory:
        runs = {seed: dump(seed, directory) for seed in SEEDS}
    reference = runs[SEEDS[0]]
    operations = sum(len((reference.get(sid) or {}).get("operations") or []) for sid in reference)
    check(f"the projection is not vacuous ({len(reference)} runs, {operations} attempts, every run with summaries and "
          f"counters)", len(reference) == 8 and operations > 40
          and all(v.get("summaries") and v.get("counters") and v.get("findings") == [] for v in reference.values()))
    for sid in sorted(reference):
        for part in ("operations", "summaries", "counters", "findings"):
            differing = [seed for seed in SEEDS[1:] if (runs[seed].get(sid) or {}).get(part) != reference[sid].get(part)]
            check(f"{sid} {part}: identical under seeds {', '.join(SEEDS)}"
                  + (f" (differs under {differing})" if differing else ""), not differing)
    passed = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
