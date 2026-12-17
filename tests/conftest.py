"""Text2SHACL's suites are not pytest tests.

Each ``test_*.py`` under ``tests/`` (found recursively) is a self-contained script with its own ``main()``
that prints its checks and exits non-zero on a failure; some define helpers
whose names start with ``test_``. pytest would collect them wrongly, so this
file stops a pytest run at once and says what to run instead. It is never
imported by the official runner.
"""

import pytest


def pytest_configure(config):
    raise pytest.UsageError(
        "Text2SHACL's test suites are self-contained scripts, not pytest tests. Run them with:\n"
        "    python scripts/run_tests.py --all # every offline check\n"
        "    python scripts/run_tests.py --suite test_run_config # one suite")
