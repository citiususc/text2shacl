"""The ReviewAgent as a presentation service.

    python tests/integration/workflows/test_review_presentation.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.review_presentation_checks as review_presentation_checks_module  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main():
    if "--dump" in sys.argv:  # the determinism suite: the projection as JSON, no checks
        import contextlib
        import io
        import json
        path = sys.argv[sys.argv.index("--dump") + 1]
        with contextlib.redirect_stdout(io.StringIO()):
            found = review_presentation_checks_module.projection()
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(found, handle, sort_keys=True, default=str)
        return 0
    review_presentation_checks_module.run_groups(check, only=sys.argv[1:] or None)
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
