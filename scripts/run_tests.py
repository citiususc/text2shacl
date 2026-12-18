"""One offline runner. Default: static checks and every recursively discovered test_*.py suite.

--all explicitly selects the full default, including smoke preflight.
--smoke validates all smoke YAMLs
and their existing deterministic behaviour checks. No real inference is used.
--provider is a separate, explicitly charged connectivity diagnostic.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import fnmatch
import io
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
TESTS = REPO / 'tests'
SUMMARY = re.compile(r'^(\d+) checks, (all passed|FAILED)\s*$')
DEFAULT_TIMEOUT = 3600  # the slowest mutation suite takes ~1600 s under a 3-worker load
SAFE_ENVIRONMENT = {'DATABRICKS_BASE_URL': '', 'DATABRICKS_TOKEN': '', 'HF_TOKEN': '',
                    'HUGGINGFACEHUB_API_TOKEN': '', 'OPENAI_API_KEY': '', 'ANTHROPIC_API_KEY': '',
                    'TEXT2SHACL_DEPLOYMENT_PROFILE': '', 'HF_HUB_OFFLINE': '1',
                    'TRANSFORMERS_OFFLINE': '1', 'PYTHONHASHSEED': '0',
                    'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
                    'PYTHON_DOTENV_DISABLED': '1', 'TEXT2SHACL_ONTOLOGY_EMBEDDINGS': 'off'}
ISOLATED_STATE = ('TEXT2SHACL_ONTOLOGY_STORE', 'TEXT2SHACL_EMBEDDING_CACHE', 'TEXT2SHACL_PROVIDER_STATE_DIR')
EXTERNAL = {
    'test_nl2shacl_*': (REPO / 'external/nl2shacl/dataset', REPO / 'external/nl2shacl/framework'),
    'test_nl2shacl_evaluation': (REPO / 'external/shacl2fol', REPO / 'external/tools/nl2shacl-venv',
                                REPO / 'external/tools/jdk-21.0.9+10-jre'),
    # real_specs(): the dataset's ontology folders and the prepared DBpedia ontology.
    'test_ontology_loader': (REPO / 'external/nl2shacl/dataset', REPO / 'external/ontologies/dbpedia'),
    'test_ontology_store': (REPO / 'external/nl2shacl/dataset', REPO / 'external/ontologies/dbpedia'),
    # The pinned SNIK and Invoice files of evaluation/nl2shacl/ontologies/manifest.json.
    'test_lexical_retrieval_equivalence': (REPO / 'external/ontologies/snik', REPO / 'external/ontologies/invoice'),
    # Every prepared ontology file pinned by evaluation/nl2shacl/ontologies/manifest.json (with dataset and framework above).
    'test_nl2shacl_full_ontology': tuple(REPO / 'external/ontologies' / d
                                         for d in ('chemrof', 'dbpedia', 'dcat', 'epo', 'invoice', 'snik')),
    # Existing (not distributed) vector indexes of a prepared checkout and the ontologies they index.
    'test_distributed_vector_indexes': tuple(REPO / 'external/ontologies' / d / 'index'
                                             for d in ('dbpedia', 'invoice', 'snik')),
}
# The evidence runner serialized source-mutating suites. This runner goes further:
# every mutation suite gets a private source/tests copy and runs after the pool.
EXCLUSIVE = {'test_decision_provenance_mutations', 'test_assumptions_reviews_mutations',
             'test_review_presentation_mutations'}


def suite_parts(suite):
    """Responsibilities come from directories; temporary probes use the same layout."""
    try:
        return Path(suite).relative_to(TESTS).parts[:-1]
    except ValueError:
        return Path(suite).parts[:-1]


def is_api_suite(suite):
    parts = suite_parts(suite)
    return any(parts[i:i+2] == ('integration', 'api') for i in range(len(parts) - 1))


def category(suite):
    parts = suite_parts(suite)
    if 'mutation' in parts:
        return 'mutation'
    for name in ('unit', 'integration', 'end_to_end', 'evaluation', 'architecture'):
        if name in parts:
            return name
    return 'unit'  # standalone temporary runner probes


def selected_category(suite, categories):
    # API is a useful directory-derived subset of integration, retained as a CLI selector.
    return category(suite) in categories or ('api' in categories and is_api_suite(suite))


def discover(filters=()):
    suites = sorted(TESTS.rglob('test_*.py'))
    return [s for s in suites if not filters or any(f in s.stem for f in filters)]


def missing_requirements(suite):
    missing = {str(p.relative_to(REPO)) for pattern, paths in EXTERNAL.items()
               if fnmatch.fnmatch(suite.stem, pattern) for p in paths if not p.is_dir()}
    if is_api_suite(suite):
        try:
            for module in ('fastapi', 'uvicorn', 'python_multipart'):
                importlib.import_module(module)
        except ImportError:
            missing.add('api extra')
    return sorted(missing)


def offline_environment(state, repo=REPO):
    # Scrub by variable NAME only; credential values are never inspected/logged.
    env = {k: os.environ[k] for k in os.environ
           if not any(w in k.upper() for w in ('TOKEN', 'SECRET', 'PASSWORD', 'API_KEY', 'CREDENTIAL'))}
    env.update(SAFE_ENVIRONMENT)
    env.update({name: str(Path(state) / name.lower()) for name in ISOLATED_STATE})
    env['PYTHONPATH'] = os.pathsep.join(map(str, (repo / 'scripts/_offline_guard', repo / 'src', repo)))
    return env


def run_command(name, command, timeout, *, repo=REPO, require_summary=False):
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='text2shacl-state-') as state:
        try:
            done = subprocess.run(command, cwd=repo, env=offline_environment(state, repo), capture_output=True,
                                  text=True, encoding='utf-8', errors='replace', timeout=timeout)
            output, code = done.stdout + done.stderr, done.returncode
        except subprocess.TimeoutExpired as exc:
            output = ''.join(p.decode('utf-8', 'replace') if isinstance(p, bytes) else (p or '')
                             for p in (exc.stdout, exc.stderr)) + f'\nTimeout after {timeout}s'
            code = 124
    summaries = [m for m in (SUMMARY.match(line) for line in output.splitlines()) if m]
    checks = int(summaries[-1].group(1)) if summaries else None
    passed = code == 0 and (not require_summary or bool(summaries) and summaries[-1].group(2) == 'all passed')
    return dict(suite=name, code=code, checks=checks, passed=passed, output=output,
                seconds=time.monotonic() - started,
                note=None if passed or code else "exit 0 without an 'all passed' summary")


def run_suite(suite, timeout):
    if category(suite) == 'mutation' or suite.stem in EXCLUSIVE:
        with tempfile.TemporaryDirectory(prefix='text2shacl-mutation-') as scratch:
            repo = Path(scratch)
            # Explicit allowlist: never copy .env, private instruction files or credentials.
            for name in ('src', 'tests', 'scripts', 'evaluation'):
                shutil.copytree(REPO / name, repo / name, ignore=shutil.ignore_patterns(
                    '.env*', '__pycache__', '*.pyc', '*.log', 'verification', '*.egg-info'))
            target = repo / suite.relative_to(REPO)
            return run_command(suite.stem, [sys.executable, str(target)], timeout, repo=repo, require_summary=True)
    return run_command(suite.stem, [sys.executable, str(suite)], timeout, require_summary=True)


def failure_excerpt(output, tail=25):
    return '\n'.join('      ' + line for line in output.splitlines()[-tail:])


def provider_check(config_path):
    """Probe effective models via real adapters; observe telemetry without printing replies.

    Databricks adapters discard some response metadata. A temporary transport
    observer records only model/usage, leaving adapter requests and parsing intact.
    Local adapters have no remote usage/served identity; explicitly label that.
    """
    sys.path.insert(0, str(REPO / 'src'))
    from text2shacl.config import load_run_config, resolve_agent_model
    from text2shacl.inference.models import build_chat_model, build_embeddings
    from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy
    from text2shacl.inference.rate_limit import RateLimitPolicy
    from unittest.mock import patch
    result = {'mode': 'provider', 'checks': {}}
    telemetry = {}
    try:
        config = load_run_config(str(config_path))
        effective = resolve_agent_model(config.inference, 'decomposer')
        retry = RetryPolicy(**vars(effective.retries))
        timeouts = TimeoutPolicy(**vars(effective.timeouts))
        from text2shacl.ontology.embeddings.embeddings import QWEN3_SPEC
        from text2shacl.ontology.embeddings.vector_resources import embeddings_disabled
        # All diagnostics, including adapters' own logs, stay captured: upstream
        # errors may contain arbitrary response bodies. Only whitelisted fields leave.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), contextlib.ExitStack() as stack:
            if effective.backend == 'databricks':
                from text2shacl.inference.providers import databricks as db
                post = db.httpx.post

                def observe_chat(*args, **kwargs):
                    response = post(*args, **kwargs)
                    if response.status_code == 200:
                        body = response.json()
                        telemetry['chat'] = {'model': body.get('model'), 'usage': body.get('usage')}
                    return response

                stack.enter_context(patch.object(db.httpx, 'post', side_effect=observe_chat))
            chat = build_chat_model(backend=effective.backend, model=effective.model,
                                    temperature=effective.temperature, max_new_tokens=effective.max_new_tokens,
                                    retry=retry, timeouts=timeouts, role=effective.role,
                                    rate_limit=RateLimitPolicy(**vars(effective.rate_limit)))
            began = time.monotonic()
            reply = chat.invoke('Reply with OK.')
            remote = effective.backend == 'databricks'
            served = telemetry.get('chat', {}).get('model')
            result['checks']['chat'] = {'model': effective.model, 'served_model': served,
                'identity_source': 'provider' if remote else 'configured local model',
                'usage': telemetry.get('chat', {}).get('usage') or reply.usage_metadata,
                'seconds': time.monotonic() - began,
                'passed': bool(reply.content) and (bool(served) if remote else True)}
            if embeddings_disabled():
                result['checks']['embeddings'] = {'disabled': True, 'reason': 'TEXT2SHACL_ONTOLOGY_EMBEDDINGS=off'}
            else:
                # The ontology channel has one pinned embedding space, shared with
                # prepare_ontology and runtime. It is independent of chat backend.
                from text2shacl.inference.providers import databricks as db
                client = db._oai_client()
                create = client.embeddings.create

                def observe_embedding(*args, **kwargs):
                    response = create(*args, **kwargs)
                    usage = getattr(response, 'usage', None)
                    telemetry['embedding'] = {'model': getattr(response, 'model', None),
                        'tokens': getattr(usage, 'total_tokens', None)}
                    return response

                stack.enter_context(patch.object(client.embeddings, 'create', side_effect=observe_embedding))
                embedding = build_embeddings(backend=QWEN3_SPEC.provider, model=QWEN3_SPEC.endpoint,
                                             retry=retry, timeouts=timeouts)
                began = time.monotonic()
                vector = embedding.embed_documents(['Text2SHACL connectivity check'])[0]
                served = telemetry.get('embedding', {}).get('model')
                result['checks']['embeddings'] = {'model': QWEN3_SPEC.endpoint, 'served_model': served,
                    'expected_revision': QWEN3_SPEC.revision, 'usage': telemetry.get('embedding', {}).get('tokens'),
                    'dimensions': len(vector), 'expected_dimensions': QWEN3_SPEC.dimensions,
                    'seconds': time.monotonic() - began,
                    'passed': len(vector) == QWEN3_SPEC.dimensions and served == QWEN3_SPEC.revision}
        passed = all(r.get('passed', r.get('disabled', False)) for r in result['checks'].values())
    except Exception as exc:
        result['error'] = {'type': type(exc).__name__}  # never print upstream messages or secrets
        passed = False
    result['passed'] = passed
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--all', action='store_true')
    modes.add_argument('--smoke', action='store_true')
    modes.add_argument('--provider', action='store_true', help='opt-in real connectivity; may incur charges')
    parser.add_argument('--config', type=Path, help='effective run YAML, required for --provider')
    parser.add_argument('--suite', action='append', default=[], help='exact suite stem, repeatable')
    parser.add_argument('--category', action='append', choices=('unit', 'integration', 'api', 'end_to_end', 'evaluation', 'architecture', 'mutation'), default=[])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--serial', action='store_true')
    parser.add_argument('filters', nargs='*', help='legacy substring suite selection')
    parser.add_argument('--verbose', '-v', action='store_true')
    parser.add_argument('--fail-fast', action='store_true', help='serial execution; excluded remainder reported')
    parser.add_argument('--skip-external', action='store_true', help='explicit incomplete validation')
    parser.add_argument('--timeout', type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument('--logs-dir', type=Path, default=REPO / '.tmp/test-logs/latest')  # .tmp/ is ignored
    args = parser.parse_args(argv)
    if args.workers < 1 or args.timeout < 1:
        parser.error('workers and timeout must be positive')
    if args.provider:
        if not args.config or args.suite or args.category or args.filters:
            parser.error('--provider requires --config and cannot select offline suites')
        return provider_check(args.config)
    if args.config:
        parser.error('--config is only used with --provider')
    selected = bool(args.suite or args.category or args.filters)
    if selected and (args.all or args.smoke):
        parser.error('--all/--smoke cannot be combined with suite/category selections')
    all_suites = discover()
    if args.suite and set(args.suite) - {s.stem for s in all_suites}:
        parser.error('unknown suite: ' + ', '.join(sorted(set(args.suite) - {s.stem for s in all_suites})))
    suites = [s for s in all_suites if (not args.suite or s.stem in args.suite)
              and (not args.category or selected_category(s, args.category))
              and (not args.filters or any(f in s.stem for f in args.filters))
              and (not args.smoke or s.stem == 'test_smoke_configs')]
    if not suites:
        parser.error('no suite matches')
    logs = args.logs_dir.resolve()
    logs.mkdir(parents=True, exist_ok=True)
    excluded = [{'suite': s.stem, 'reason': 'not selected'} for s in all_suites if s not in suites]
    started = time.monotonic()
    results = []

    def record(r):
        results.append(r)
        log = logs / (r['suite'] + '.log')
        log.write_text(r['output'], encoding='utf-8')
        r['log'] = str(log)
        print(f"{'PASS' if r['passed'] else 'FAIL'} {r['suite']} exit={r['code']} "
              f"checks={r['checks']} {r['seconds']:.2f}s log={log}", flush=True)
        if args.verbose:
            print(r['output'])
        elif not r['passed']:
            print(failure_excerpt(r['output']), flush=True)

    # compileall is retained, but its generated bytecode belongs in /tmp only.
    if not selected and not args.smoke:
        paths = ['src', 'tests', 'evaluation', 'scripts']
        with tempfile.TemporaryDirectory(prefix='text2shacl-compile-') as scratch:
            record(run_command('compileall', [sys.executable, '-X', 'pycache_prefix=' + scratch,
                                             '-m', 'compileall', '-q', *paths], args.timeout))
        record(run_command('pyflakes', [sys.executable, '-m', 'pyflakes', *paths], args.timeout))
    pending = []
    for suite in suites:
        missing = missing_requirements(suite)
        if missing and args.skip_external:
            excluded.append({'suite': suite.stem, 'reason': 'missing external: ' + ', '.join(missing)})
        elif missing:
            record(dict(suite=suite.stem, code=2, checks=None, passed=False, seconds=0,
                        output='missing requirement: ' + ', '.join(missing), note='missing requirement'))
        else:
            pending.append(suite)
    workers = 1 if args.serial or args.fail_fast else args.workers
    regular = [s for s in pending if category(s) != 'mutation' and s.stem not in EXCLUSIVE]
    exclusive = [s for s in pending if s not in regular]
    if args.fail_fast:
        for i, suite in enumerate(regular + exclusive):
            r = run_suite(suite, args.timeout)
            record(r)
            if not r['passed']:
                excluded.extend({'suite': s.stem, 'reason': '--fail-fast'} for s in (regular + exclusive)[i+1:])
                break
    else:
        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(run_suite, s, args.timeout): s for s in regular}
            for future in as_completed(futures):
                try:
                    result = future.result()
                except Exception as exc:
                    result = dict(suite=futures[future].stem, code=2, checks=None, passed=False, seconds=0,
                                  output=f'runner failure: {type(exc).__name__}: {exc}', note='runner failure')
                record(result)
        for suite in exclusive:
            record(run_suite(suite, args.timeout))
    for item in excluded:
        print(f"EXCLUDED {item['suite']}: {item['reason']}")
    summary = {'python': sys.version, 'workers': workers, 'seconds': time.monotonic() - started,
               'results': [{k: v for k, v in r.items() if k != 'output'} for r in sorted(results, key=lambda r: r['suite'])],
               'excluded': excluded, 'checks': sum(r['checks'] or 0 for r in results)}
    ok = all(r['passed'] for r in results)
    summary['passed'] = ok
    (logs / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f"{len(results)} jobs, {summary['checks']} checks, {summary['seconds']:.2f}s, "
          f"{len(excluded)} excluded: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
