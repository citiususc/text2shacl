"""V2 is retired; retained workflow and interface contracts stay usable.

Model-free and network-free; execute through scripts/run_tests.py.
"""
from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import ast
import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = TEST_ROOT

from text2shacl import workflows
from text2shacl.config import RunConfigError, parse_run_config
from text2shacl.runtime.runs import execute_run

RETIRED = 'ontology_grounded_v2'
CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def missing(module):
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as exc:
        return exc.name == module
    return False


def refused(action):
    try:
        action()
    except workflows.UnknownSystemError as exc:
        return RETIRED in str(exc) and 'Unknown' in str(exc) and exc.name == RETIRED
    return False


def main():
    v1 = importlib.import_module('text2shacl.workflows.full')
    check('V1 imports and exports its system', v1.FullWorkflow is workflows.FullWorkflow)
    check('full and its registered variants (the ablations, few_shot) are registered; nothing else',
          workflows.available_systems() == ('few_shot', 'full', 'without_correction', 'without_decomposer',
                                            'without_semantic_ir', 'without_understanding'))
    check('the default and implicit resolution are full', workflows.default_system() == workflows.resolve_system_name() == 'full')
    check('resolving V2 raises a clear UnknownSystemError', refused(lambda: workflows.resolve_system_name(RETIRED)))
    check('creating V2 refuses before constructing a workflow', refused(lambda: workflows.create_system(RETIRED)))
    check('the retired workflow has no importable module', missing(f'text2shacl.workflows.{RETIRED}'))
    hits = []
    for path in (ROOT / 'src').rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or '', *[a.name for a in node.names]]
            else:
                continue
            if any(RETIRED in name.split('.') for name in names):
                hits.append((str(path.relative_to(ROOT)), node.lineno))
    check(f'no src module imports V2 (AST: {hits})', not hits)
    check('no V2 package-data entry', RETIRED not in (ROOT / 'pyproject.toml').read_text())
    with tempfile.TemporaryDirectory(prefix='v2-retired-') as tmp:
        document = {'system': {'name': RETIRED},
                    'input': {'constraint': 'Every Book has a title.',
                              'ontology': '@prefix ex: <http://example.org/> . ex:Book a <http://www.w3.org/2002/07/owl#Class> .'},
                    'inference': {'backend': 'databricks', 'model': 'fake'},
                    'output': {'output_dir': str(Path(tmp) / 'output'), 'run_id': 'retired'}}
        config = parse_run_config(document, base_dir=tmp)
        check('historical run config preserves V2 until validation; no fallback', config.system.name == RETIRED)
        error = None
        with patch('text2shacl.runtime.runs.preflight_models', side_effect=AssertionError('model preflight must not run')) as preflight:
            try:
                execute_run(config, models={}, cwd=tmp)
            except RunConfigError as exc:
                error = exc
        check('historical V2 run is refused at system.name', error is not None and error.path == 'system.name'
              and RETIRED in str(error) and 'Unknown' in str(error))
        check('refused run calls no model preflight and writes no output', not preflight.called and not (Path(tmp) / 'output').exists())
        # review finding M1: an INDEPENDENT batch naming V2 is refused at system.name
        # before any model preflight or output, like a single run (a combined batch already was).
        for mode in ('independent', 'combined'):
            batch_dir = Path(tmp) / f'batch-{mode}'
            batch_dir.mkdir()
            (batch_dir / 'onto.ttl').write_text(document['input']['ontology'], encoding='utf-8')
            (batch_dir / 'items.jsonl').write_text('{"id": "i1", "constraint": "Every Book has a title."}\n',
                                                   encoding='utf-8')
            batch_doc = {'system': {'name': RETIRED},
                         'input': {'batch': True, 'batch_mode': mode, 'constraints_file': 'items.jsonl',
                                   'ontology_file': 'onto.ttl'},
                         'inference': {'backend': 'databricks', 'model': 'fake'},
                         'output': {'output_dir': str(batch_dir / 'output'), 'run_id': 'retired-batch'}}
            batch_config = parse_run_config(batch_doc, base_dir=str(batch_dir))
            batch_error = None
            with patch('text2shacl.runtime.batch_runs.preflight_models', side_effect=AssertionError('no model preflight')) as bpre, \
                    patch('text2shacl.runtime.runs.preflight_models', side_effect=AssertionError('no model preflight')):
                try:
                    execute_run(batch_config, cwd=str(batch_dir))
                except RunConfigError as exc:
                    batch_error = exc
                except AssertionError:
                    batch_error = None
            check(f'{mode} batch naming V2 is refused at system.name, no model preflight, no output',
                  batch_error is not None and batch_error.path == 'system.name' and RETIRED in str(batch_error)
                  and 'Unknown' in str(batch_error) and not bpre.called and not (batch_dir / 'output').exists())
        from text2shacl.cli import generate_main
        historical = Path(tmp) / 'historical.yaml'
        historical.write_text(json.dumps(document), encoding='utf-8')
        stderr = io.StringIO()
        with patch('text2shacl.cli.load_run_environment', return_value=[]), \
                patch('text2shacl.runtime.runs.preflight_models', side_effect=AssertionError('no model preflight')), contextlib.redirect_stderr(stderr):
            code = generate_main(['--config', str(historical)])
        check('CLI refuses a historical V2 config with configuration exit code', code == 2 and RETIRED in stderr.getvalue()
              and 'Unknown' in stderr.getvalue() and not (Path(tmp) / 'output').exists())
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
