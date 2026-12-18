"""Offline suite support. Reuse real runtime fixtures when execution hooks become available."""
from tests.support.paths import ROOT as TEST_ROOT
from pathlib import Path
import importlib
import tempfile
import os
import signal
import threading
from contextlib import contextmanager

ROOT = TEST_ROOT
try:
    importlib.import_module('fastapi')
    importlib.import_module('uvicorn')
    importlib.import_module('python_multipart')
except ImportError:
    raise SystemExit('NOT RUN: missing requirement: api extra')

from text2shacl.service.errors import ServiceError
from text2shacl.service.settings import DeploymentSettings, Preinstalled, load_settings


class Clock:
    def __init__(self, value=1704067200.0):
        self.value = value

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class Checks:
    def __init__(self):
        self.count = 0

    def check(self, condition, message):
        self.count += 1
        assert condition, message
        print('ok  ' + message)

    def raises(self, exception, call, message, code=None):
        self.count += 1
        try:
            call()
        except exception as exc:
            if code is not None:
                assert isinstance(exc, ServiceError) and exc.code == code, (message, type(exc), getattr(exc, 'code', None))
        else:
            raise AssertionError(message)
        print('ok  ' + message)

    def finish(self):
        print(f'{self.count} checks, all passed')


@contextmanager
def scratch():
    # SIGTERM unwinds normally; a runner timeout uses SIGKILL. Under the runner,
    # the parent also owns this directory and cleans it after killing the child.
    main = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGTERM) if main else None
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    if main:
        signal.signal(signal.SIGTERM, terminate)
    try:
        with tempfile.TemporaryDirectory(prefix='scratch-', dir=scratch_root()) as directory:
            yield directory
    finally:
        if main:
            signal.signal(signal.SIGTERM, previous)


def scratch_root():
    configured = os.environ.get('TEXT2SHACL_ONTOLOGY_STORE', '')
    if configured:
        # The runner's own per-suite state directory (scripts/run_tests.py, a TemporaryDirectory wherever TMPDIR
        # is): the runner removes it after the suite, even after a SIGKILL, so nothing is ever left in the tree.
        state = Path(configured).resolve().parent
        if state.name.startswith('text2shacl-state-'):
            path = state / 'api-fixtures'
            path.mkdir(mode=0o700, exist_ok=True)
            return path
    return Path(tempfile.gettempdir())


def settings(directory, remote=False, **changes):
    changes.setdefault('preinstalled', Preinstalled(manifest=str(ROOT / 'tests/fixtures/configurations/api_preinstalled.json'),
        base_dir=str(ROOT),
        store_roots=(str(ROOT / 'tests/fixtures/ontologies/shared-read-only'),)))
    if not remote:
        return DeploymentSettings(data_root=str(directory), **changes)
    # The suites' own synthetic remote values (C19: the shipped template is illustrative and validated separately).
    source = load_settings(ROOT / 'tests/fixtures/configurations/api_remote_synthetic.yaml')
    raw = source.model_dump()
    raw.update(data_root=str(directory), **changes)
    return DeploymentSettings.model_validate(raw)


def test_loop():
    """Wake selector periodically where sandbox cross-thread self-pipe wakes fail.

    This is test-only scheduling, not application behaviour; it opens no socket
    listener and does not change assertions or middleware. See REPORT.md repro.
    """
    import asyncio
    loop = asyncio.new_event_loop()
    def tick():
        loop.call_later(0.01, tick)
    tick()
    return loop
