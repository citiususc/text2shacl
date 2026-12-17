"""No silent truncation of semantic information.

    python tests/integration/workflows/test_truncation_bounds.py [group-name-fragment...]
    python tests/integration/workflows/test_truncation_bounds.py --dump <out.json>    # the determinism projection, no checks
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.truncation_checks as truncation_checks_module  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main():
    if "--dump" in sys.argv:
        import contextlib
        import io
        import json
        path = sys.argv[sys.argv.index("--dump") + 1]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            found = truncation_checks_module.projection()
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(found, handle, sort_keys=True, default=str)
        return 0
    truncation_checks_module.run_groups(check, only=sys.argv[1:] or None)
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
