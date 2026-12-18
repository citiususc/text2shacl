"""Import every installed source module under the offline runner environment."""
from tests.support.paths import ROOT as TEST_ROOT
import importlib
import pkgutil
import subprocess
import sys
import tempfile

ROOT = TEST_ROOT
import scripts.run_tests as run_tests

if '--child' in sys.argv:
    import text2shacl
    modules = [text2shacl.__name__] + sorted(info.name for info in pkgutil.walk_packages(text2shacl.__path__, 'text2shacl.'))
    failed = []
    for module in modules:
        try:
            importlib.import_module(module)
        except BaseException as exc:
            failed.append((module, type(exc).__name__, getattr(exc, 'name', None)))
    for module, kind, dependency in failed:
        print('FAIL', module, kind, dependency)
    print(f'{len(modules)} modules, {len(modules) - len(failed)} imported, {len(failed)} failed')
    raise SystemExit(bool(failed))
with tempfile.TemporaryDirectory(prefix='import-state-') as state:
    result = subprocess.run([sys.executable, __file__, '--child'], cwd=ROOT, env=run_tests.offline_environment(state))
raise SystemExit(result.returncode)
