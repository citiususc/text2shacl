"""Determinism of every bound: the anchors a Review keeps (and their order), the fragments shown, the Context
caps, the best-effort candidate list and the case list of a wide AND are identical in fresh interpreters under
different PYTHONHASHSEED values.

    python tests/integration/workflows/test_truncation_bounds_determinism.py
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
    path = os.path.join(directory, f"step27-{seed}.json")
    env = {**os.environ, "PYTHONHASHSEED": seed, "DATABRICKS_BASE_URL": "", "DATABRICKS_TOKEN": "", "HF_TOKEN": "",
           "HUGGINGFACEHUB_API_TOKEN": "", "HF_HUB_OFFLINE": "1"}
    done = subprocess.run([sys.executable, "-B", str(TEST_ROOT / 'tests/integration/workflows/test_truncation_bounds.py'), "--dump", path],
                          cwd=REPO, env=env, capture_output=True, text=True)
    check(f'seed{seed}: the projection is produced in a fresh interpreter (exit{done.returncode})',
          done.returncode == 0)
    if done.returncode != 0:
        print(done.stderr[-2000:])
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='text2shacl-bounds-determinism-') as directory:
        runs = {seed: dump(seed, directory) for seed in SEEDS}
    reference = runs[SEEDS[0]]
    check(f"the projection is not vacuous ({len(reference.get('anchors') or [])} anchors, "
          f"{len(reference.get('candidates') or [])} candidates, {len(reference.get('cases') or [])} cases)",
          len(reference.get("anchors") or []) == 9 and len(reference.get("candidates") or []) == 32
          and len(reference.get("cases") or []) > 40 and any(reference.get("fragments") or []))
    for part in ("anchors", "fragments", "context", "candidates", "cases"):
        differing = [seed for seed in SEEDS[1:] if runs[seed].get(part) != reference.get(part)]
        check(f"{part}: identical under seeds {', '.join(SEEDS)}" + (f" (differs under {differing})" if differing else ""),
              not differing and part in reference)
    passed = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
