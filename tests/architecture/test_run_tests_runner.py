"""Runner discovery, failure propagation, state isolation and provider contract, entirely offline."""
from tests.support.paths import ROOT as TEST_ROOT
import contextlib
import fnmatch
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch

ROOT = TEST_ROOT
import scripts.run_tests as rt  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(('ok  ' if condition else 'FAIL') + name)


def exclusive_serial(base):
    regular = [base / 'unit' / ('test_regular_' + name + '.py') for name in ('a', 'b')]
    exclusive = [base / 'architecture' / (name + '.py') for name in sorted(rt.EXCLUSIVE)]
    mutation = base / 'integration/workflows/mutation/test_unrelated_probe.py'
    probes = regular + exclusive + [mutation]
    calls = []

    def fake_run(suite, timeout):
        calls.append((suite.stem, threading.current_thread() is threading.main_thread()))
        return {'suite': suite.stem, 'code': 0, 'checks': 1, 'passed': True,
                'output': '1 checks, all passed\n', 'seconds': 0, 'note': None}

    with patch.object(rt, 'discover', return_value=probes), \
         patch.object(rt, 'missing_requirements', return_value=[]), \
         patch.object(rt, 'run_suite', side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()):
        status = rt.main(['--category', 'unit', '--category', 'architecture', '--category', 'mutation',
                          '--workers', '2', '--logs-dir', str(base / 'serial-proof')])
    regular_names = {p.stem for p in regular}
    return (status == 0 and len(calls) == len(probes)
            and {name for name, _ in calls} == {p.stem for p in probes}
            and {name for name, _ in calls[:len(regular)]} == regular_names
            and all(on_main == (name not in regular_names) for name, on_main in calls))


def main():
    suites = rt.discover()
    check('every discovered suite exactly once', len(suites) == len(set(suites)) and suites == sorted(suites))
    with tempfile.TemporaryDirectory(prefix='runner-test-') as tmp:
        base = Path(tmp)
        env = rt.offline_environment(base)
        check('all persistent state isolated', all(Path(env[n]).is_relative_to(base) for n in rt.ISOLATED_STATE))
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'synthetic', 'OTHER_PROVIDER_TOKEN': 'synthetic'}):
            env = rt.offline_environment(base)
            check('credentials cannot leak into ordinary runs', env['OPENAI_API_KEY'] == '' and 'OTHER_PROVIDER_TOKEN' not in env)
        (base / '.env').write_text('CX7_SYNTHETIC_DOTENV=must-not-load\nOPENAI_API_KEY=synthetic\nDATABRICKS_BASE_URL=https://provider.invalid\nDATABRICKS_TOKEN=synthetic\n')
        code = '''import socket, subprocess, sys, os
from pathlib import Path
assert Path('.env').is_file()

for call in (lambda: socket.create_connection(('203.0.113.1', 443)),
             lambda: socket.getaddrinfo('provider.invalid',443)):
    try: call()
    except RuntimeError as e: assert 'offline guard' in str(e)
    else: raise AssertionError('outbound access allowed')
import httpx
try: httpx.get('https://provider.invalid', headers={'Authorization': 'Bearer synthetic'})
except RuntimeError as e: assert 'outbound HTTP denied' in str(e)
else: raise AssertionError('outbound HTTP allowed')
import dotenv
assert dotenv.load_dotenv('/must/not/open/.env') is False
assert dotenv.load_dotenv() is False
assert 'CX7_SYNTHETIC_DOTENV' not in os.environ
assert os.environ.get('OPENAI_API_KEY') == ''
from unittest.mock import patch
from text2shacl.inference.providers import databricks as db
with patch.object(db.httpx, 'post', side_effect=AssertionError('provider transport forbidden')) as transport:
    try:
        db.get_chat_llm('offline-probe', 'gen').invoke('synthetic')
    except Exception:
        pass
    assert not transport.called

r = subprocess.run([sys.executable, '-c', "import socket; socket.getaddrinfo('provider.invalid',443)"],capture_output=True,text=True)
assert r.returncode != 0 and 'offline guard' in r.stderr
print('guarded')
'''
        done = subprocess.run([sys.executable, '-c', code], cwd=base, env=env, capture_output=True, text=True)
        check('guard blocks DNS, outbound sockets and inherited subprocesses; dotenv never opened',
              done.returncode == 0 and 'guarded' in done.stdout)
        path = base / 'test_probe.py'
        path.write_text("import os\nfrom pathlib import Path\n" +
                        '\n'.join(f"p=Path(os.environ[{n!r}]); p.mkdir(parents=True); (p/'probe').write_text('isolated')" for n in rt.ISOLATED_STATE) +
                        "\nprint('1 checks, all passed')\n")
        result = rt.run_suite(path, 10)
        check('suite state can be written without user caches', result['passed'])
        path.write_text("print('1 checks, all passed')\nraise SystemExit(7)\n")
        check('nonzero exit cannot be hidden by summary', not rt.run_suite(path, 10)['passed'])
        path.write_text("print('no summary')\n")
        check('summary remains mandatory', not rt.run_suite(path, 10)['passed'])
        with patch.object(rt, 'TESTS', base):
            (base / 'nested').mkdir()
            (base / 'nested/test_nested.py').write_text("print('1 checks, all passed')")
            check('recursive discovery exactly once', len(rt.discover()) == 2
                  and all(rt.category(base / folder / 'test_unrelated_name.py') == expected
                          for folder, expected in (
                              ('unit/text', 'unit'), ('integration/api', 'integration'),
                              ('integration/workflows', 'integration'), ('integration/batches', 'integration'),
                              ('integration/persistence', 'integration'), ('end_to_end', 'end_to_end'),
                              ('evaluation', 'evaluation'), ('architecture', 'architecture'),
                              ('unit/review/mutation', 'mutation')))
                  and rt.selected_category(base / 'integration/api/test_unrelated_name.py', ['api'])
                  and rt.selected_category(base / 'integration/api/test_unrelated_name.py', ['integration'])
                  and not rt.is_api_suite(base / 'unit/test_api_unrelated_name.py')
                  and rt.category(base / 'unit/review/mutation/test_unrelated_name.py') == 'mutation'
                  and bool(rt.EXCLUSIVE) and rt.EXCLUSIVE <= {s.stem for s in suites}
                  and all(rt.category(s) == 'mutation' for s in suites if s.stem in rt.EXCLUSIVE)
                  and exclusive_serial(base))
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            try:
                rt.main(['--all', '--provider'])
            except SystemExit as exc:
                check('provider cannot be part of all', exc.code == 2)
        api_suite = base / 'integration/api/test_api_requirement_probe.py'
        api_suite.parent.mkdir(parents=True)
        api_suite.write_text("raise AssertionError('missing requirement suite executed')\n")
        def missing_api(name):
            if name in ('fastapi', 'uvicorn'):
                raise ModuleNotFoundError(name)
            raise AssertionError('unexpected module lookup')
        with patch.object(rt.importlib, 'import_module', side_effect=missing_api):
            check('API suites declare importable module requirement', rt.missing_requirements(api_suite) == ['api extra'])
            with patch.object(rt, 'TESTS', base), contextlib.redirect_stdout(io.StringIO()) as capture:
                status = rt.main(['--category', 'api', '--logs-dir', str(base / 'missing-api')])
            check('missing API requirement is FAIL, never PASS or execution', status == 1 and
                  'FAIL test_api_requirement_probe' in capture.getvalue() and
                  'missing requirement: api extra' in capture.getvalue() and 'PASS test_api_' not in capture.getvalue())
            with patch.object(rt, 'TESTS', base), contextlib.redirect_stdout(io.StringIO()) as capture:
                status = rt.main(['--category', 'api', '--skip-external', '--logs-dir', str(base / 'excluded-api')])
            check('explicit skip reports API suite EXCLUDED, never PASS',
                  'EXCLUDED test_api_requirement_probe' in capture.getvalue() and 'PASS test_api_' not in capture.getvalue())
        with patch.object(rt.importlib, 'import_module', return_value=SimpleNamespace()):
            check('installed API extra satisfies module requirement', rt.missing_requirements(api_suite) == [])
        # The suites that load the real NL2SHACL ontologies (``real_specs``: the dataset's ontology folders and the
        # prepared DBpedia ontology) declare those inputs, so that --skip-external excludes them instead of failing.
        real_inputs = {rt.REPO / 'external/nl2shacl/dataset', rt.REPO / 'external/ontologies/dbpedia'}
        for stem in ('test_ontology_loader', 'test_ontology_store'):
            declared = {p for pattern, paths in rt.EXTERNAL.items() if fnmatch.fnmatch(stem, pattern) for p in paths}
            check(f'{stem} declares the real ontology inputs it reads', real_inputs <= declared)
        # The lexical-equivalence suite reads the pinned SNIK and Invoice files of the benchmark ontology manifest.
        declared = {p for pattern, paths in rt.EXTERNAL.items()
                    if fnmatch.fnmatch('test_lexical_retrieval_equivalence', pattern) for p in paths}
        check('test_lexical_retrieval_equivalence declares the prepared ontologies it reads',
              {rt.REPO / 'external/ontologies/snik', rt.REPO / 'external/ontologies/invoice'} <= declared)
        # The full-ontology suite verifies all six prepared ontology files against the benchmark manifest.
        declared = {p for pattern, paths in rt.EXTERNAL.items()
                    if fnmatch.fnmatch('test_nl2shacl_full_ontology', pattern) for p in paths}
        check('test_nl2shacl_full_ontology declares the six prepared ontologies it verifies',
              {rt.REPO / 'external/ontologies' / d for d in ('chemrof', 'dbpedia', 'dcat', 'epo', 'invoice', 'snik')}
              <= declared)
        for absent in ('fastapi', 'uvicorn', 'python_multipart'):
            def missing_one(name, absent=absent):
                if name == absent:
                    raise ModuleNotFoundError(name)
                return SimpleNamespace()
            with patch.object(rt.importlib, 'import_module', side_effect=missing_one):
                check(f'API suites require {absent} independently', rt.missing_requirements(api_suite) == ['api extra'])
        config_path = base / 'run.yaml'
        config_path.write_text('''input:
  constraint: Every Book has an ISBN.
  ontology: '@prefix owl: <http://www.w3.org/2002/07/owl#> . <urn:Book> a owl:Class .'
inference:
  backend: databricks
  model: configured-model
  agents:
    decomposer:
      model: effective-model
  retries:
    max_retries: 0
''')
        import httpx
        from text2shacl.inference.providers import databricks as db
        from text2shacl.inference.context import inference_config
        calls = []

        def post(url, **kwargs):
            calls.append(kwargs['json']['model'])
            return httpx.Response(200, json={'model': 'served-chat-r1', 'choices': [{'message': {'content': 'OK'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 2, 'completion_tokens': 1, 'total_tokens': 3}}, request=httpx.Request('POST', url))

        def create(**kwargs):
            calls.append(kwargs['model'])
            return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0] + [0.0]*1023)], model='qwen3-embedding-0-6b-112025', usage=SimpleNamespace(total_tokens=5))

        fake_client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
        with inference_config({'databricks': {'base_url': 'https://fake.invalid', 'token': 'synthetic'}}), \
             patch.object(db.httpx, 'post', side_effect=post), patch.object(db, '_oai_client', return_value=fake_client), \
             patch.dict(os.environ, {'TEXT2SHACL_ONTOLOGY_EMBEDDINGS': 'on'}):
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                code = rt.main(['--provider', '--config', str(config_path)])
            record = json.loads(capture.getvalue())
            check('provider fake uses real adapters and effective agent model', code == 0 and calls[0] == 'system.ai.effective-model')
            check('provider dimensions, usage and latency reported',
                  record['checks']['embeddings']['dimensions'] == 1024 and record['checks']['chat']['usage']['total_tokens'] == 3 and record['checks']['chat']['served_model'] == 'served-chat-r1' and record['checks']['embeddings']['usage'] == 5
                  and record['checks']['chat']['seconds'] >= 0)
            def wrong_dimensions(**kwargs):
                return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1., 0.])],
                                       model='qwen3-embedding-0-6b-112025', usage=SimpleNamespace(total_tokens=5))

            with patch.object(fake_client.embeddings, 'create', side_effect=wrong_dimensions):
                capture = io.StringIO()
                with contextlib.redirect_stdout(capture):
                    code = rt.provider_check(config_path)
                check('provider dimension mismatch fails the command', code == 1 and
                      json.loads(capture.getvalue())['checks']['embeddings']['dimensions'] == 2)
            with patch.object(db.httpx, 'post', side_effect=ValueError('synthetic-secret-error')):
                capture = io.StringIO()
                with contextlib.redirect_stdout(capture):
                    code = rt.provider_check(config_path)
                check('provider error is nonzero and secret-free', code == 1 and 'synthetic-secret-error' not in capture.getvalue())
    ok = all(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
