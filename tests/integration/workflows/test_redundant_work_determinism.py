"""Determinism of the redundant-work optimization: for a fixed set of runs, the reuse statistics of each run's
scope (hits, misses, uncached per kind), its functional fingerprint and its model work are identical in fresh
interpreters under different PYTHONHASHSEED values. No reuse decision depends
on hash(), id(), a UUID, the clock or an unordered serialization.

    python tests/integration/workflows/test_redundant_work_determinism.py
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
    path = os.path.join(directory, f"step29-{seed}.json")
    env = {**os.environ, "PYTHONHASHSEED": seed, "DATABRICKS_BASE_URL": "", "DATABRICKS_TOKEN": "", "HF_TOKEN": "",
           "HUGGINGFACEHUB_API_TOKEN": "", "HF_HUB_OFFLINE": "1"}
    done = subprocess.run([sys.executable, "-B", str(TEST_ROOT / 'tests/integration/workflows/test_redundant_work.py'), "--dump", path],
                          cwd=REPO, env=env, capture_output=True, text=True)
    check(f'seed{seed}: the projection is produced in a fresh interpreter (exit{done.returncode})',
          done.returncode == 0)
    if done.returncode != 0:
        print(done.stderr[-2000:])
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='text2shacl-reuse-determinism-') as directory:
        runs = {seed: dump(seed, directory) for seed in SEEDS}
    reference = runs[SEEDS[0]]
    hits = sum(sum(s["hits"].values()) for v in reference.values() for s in v.get("reuse") or [])
    check(f"the projection is not vacuous ({len(reference)} runs, {hits} reuse hits, one scope per run)",
          len(reference) == 4 and hits > 20 and all(len(v.get("reuse") or []) == 1 for v in reference.values()))
    for sid in sorted(reference):
        for part in ("reuse", "functional", "work"):
            differing = [seed for seed in SEEDS[1:] if (runs[seed].get(sid) or {}).get(part) != reference[sid].get(part)]
            check(f"{sid} {part}: identical under seeds {', '.join(SEEDS)}"
                  + (f" (differs under {differing})" if differing else ""), not differing)
    passed = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
