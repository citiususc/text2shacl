"""Offline audit: real workflow, existing scripted doubles, actual records."""
import hashlib
import json
import tempfile
from pathlib import Path
import shutil
from unittest.mock import patch
import yaml

from tests.support.private_run import private_run
from text2shacl.runtime.persistence.readers import read_result
from tests.support.workflow import Run, CORE, SPARQL, DIRECT, direct, EXISTS_QUERY, cases, review
from text2shacl.config import load_run_config
from text2shacl.runtime.runs import execute_run
from text2shacl.runtime.log import register_credential
from text2shacl.runtime.persistence.records import load_case_details, read_jsonl, write_case_records
from text2shacl.runtime.tracing import TraceConfig
from text2shacl.workflows.full.workflow import FullWorkflow
from tests.support.focused_regression_checks import build_direct_corrected, build_gap_alone, build_truncated
from tests.support.assumptions_reviews_checks import active_immaterial, live_mapping
from evaluation.reporting.loader import load_campaign
from evaluation.report import main as report_main

# A fresh private directory per execution (never inside the repository: frozen trees are read-only).
ROOT = Path(tempfile.mkdtemp(prefix='text2shacl-p03-coverage-'))
CHECKS = []

def check(name, value):
    CHECKS.append(bool(value))
    print(('ok   ' if value else 'FAIL ') + name)

def read(path):
    return json.loads(path.read_text())

def inspect(directory, level, capture):
    record = read(directory / 'result.json')
    public = 'scope' in record
    index = read(directory / 'details/manifest.json')['files'] if public and level != 'minimal' else []
    refs = [entry['path'] for entry in index] if public else record['records'].values()
    check(f'{directory.name}: complete and indexed references resolve', all((directory / p).is_file() for p in refs)
          and read_result(directory)[0] == record)
    if record['shape']:
        data = (directory / record['shape']['path']).read_bytes()
        check(f'{directory.name}: delivered document hash/size', hashlib.sha256(data).hexdigest() == record['shape']['sha256'] and len(data) == record['shape']['bytes'])
    back = load_case_details(str(directory))
    check(f'{directory.name}: level and functional verdict preserved', (record.get('level') == level if not public else
          not (directory / 'details').exists() if level == 'minimal' else
          read(directory / 'details/config.json')['tracing']['mode'] == {'standard': 'SUMMARY', 'full': 'FULL'}[level]) and back['status'] == record['status'])
    check(f'{directory.name}: model IO opt in', (directory / 'trace/model_io.jsonl').exists() == capture)
    if level != 'minimal':
        trace_directory = Path(private_run(directory)) if public and level == 'standard' else directory
        rows, partial = read_jsonl(str(trace_directory / 'trace/events.jsonl'))
        check(f'{directory.name}: no partial events or capture errors', partial is None and not any(r.get('capture_error') for r in rows))
        for r in rows:
            if r.get('record') == 'artifact':
                path = directory / 'trace' / r['path']
                check(f'{directory.name}: artifact reference hash', path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == r['sha256'])
        if capture:
            io, partial = read_jsonl(str(directory / 'trace/model_io.jsonl'))
            seqs = {c['seq'] for c in back['model_call_log']}
            check(f'{directory.name}: IO linked to logical calls', partial is None and bool(io) and all(c['call_seq'] in seqs for c in io))
    campaign = load_campaign(directory)
    check(f'{directory.name}: reporting loader accepts actual files', len(campaign.cases) == 1 and not campaign.warnings)
    return record

def main():
    if ROOT.exists():
        shutil.rmtree(ROOT)
    ROOT.mkdir(parents=True)
    for name, kit, mode, capture in [('core-full', CORE, 'FULL', True), ('sparql-full', SPARQL, 'FULL', True),
            ('direct-full', DIRECT, 'FULL', True), ('full-no-io', CORE, 'FULL', False),
            ('standard', CORE, 'SUMMARY', False), ('standard-direct', DIRECT, 'SUMMARY', False), ('minimal', CORE, 'OFF', False),
            ('failure', CORE, 'FULL', True)]:
        run = Run(kit)
        if kit is DIRECT:
            run.script('direct_synthesizer', direct(EXISTS_QUERY, 'C1')).script('critic_cases', cases('C1')).script('critic_review', review('C1'))
        if name == 'failure':
            secret = 'p03-synthetic-credential-0123456789'
            register_credential(secret)
            run.models['decomposer'].replies = [RuntimeError('synthetic offline failure ' + secret)]
        cfg = ROOT / (name + '.yaml')
        cfg.write_text(yaml.safe_dump({'input': {'constraint': run.text, 'ontology': run.request.ontology},
            'inference': {'backend': 'databricks', 'model': 'gpt-oss-120b'},
            'tracing': {'mode': mode, 'capture_model_io': capture},
            'output': {'output_dir': str(ROOT / name), 'run_id': name}}))
        outcome = execute_run(load_run_config(str(cfg)), models=run.models)
        directory = Path(outcome.run_directory)
        level = {'FULL': 'full', 'SUMMARY': 'standard', 'OFF': 'minimal'}[mode]
        record = inspect(directory, level, capture)
        check(f'{name}: expected status', record['status'] == ('FAILED' if name == 'failure' else 'READY'))
        if name == 'failure':
            check('synthetic credential absent from every persisted failure file',
                  all(secret.encode() not in p.read_bytes() for p in directory.rglob('*') if p.is_file()))
        manifest_directory = directory if mode != 'OFF' else Path(private_run(directory))
        manifest = read(manifest_directory / ('details/manifest.json' if mode != 'OFF' else 'manifest.json'))
        check(f'{name}: manifest hashes resolve', all(hashlib.sha256((manifest_directory / v['path']).read_bytes()).hexdigest() == v['sha256'] for v in manifest.get('files', manifest.get('outputs', []))))
        if name == 'core-full':
            check('actual run report CLI', report_main(['--input', str(directory), '--output-dir', str(ROOT / 'report')]) == 0)
    # Existing complex scenarios drive their own workflow; inject tracing only, then use canonical writer.
    original = FullWorkflow.__init__
    for name, builder in [('corrected', build_direct_corrected), ('gap-review', build_gap_alone),
                          ('assumption', active_immaterial), ('review-required', live_mapping),
                          ('retry', lambda: build_truncated(False))]:
        directory = ROOT / name
        def traced(self, *args, **kwargs):
            kwargs['trace_config'] = TraceConfig(level='FULL', capture_model_io=True, layout='run', run_directory=str(directory / 'trace'))
            original(self, *args, **kwargs)
        with patch.object(FullWorkflow, '__init__', traced):
            run = builder()
        result = run.result
        write_case_records(str(directory), level='full', request={'constraint': run.request.constraint}, result={'status': result.status}, shape=result.shape or None, details=result.details)
        record = inspect(directory, 'full', True)
        check(f'{name}: fixture strictness', not run.strict_problems())
        if name == 'corrected':
            check('correction recorded', bool(read(directory / 'generation.json')['constraint_corrections']))
        elif name == 'gap-review':
            check('functional Reviews recorded', bool(read(directory / 'result.json')['details']['reviews']))
        elif name == 'assumption':
            check('Assumptions recorded', bool(read(directory / 'understanding.json')['semantic_assumptions']))
        elif name == 'review-required':
            check('Review required and usable document preserved', record['status'] == 'REVIEW_REQUIRED' and bool(result.shape))
        else:
            calls = load_case_details(str(directory))['model_call_log']
            check('retry has multiple grounder invocations', sum(c['role'] == 'grounder' for c in calls) > 1)
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1

if __name__ == '__main__':
    raise SystemExit(main())
