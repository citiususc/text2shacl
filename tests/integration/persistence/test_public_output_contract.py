"""Exercise the shared runtime publisher against its private semantic source."""
from pathlib import Path
import sys

from tests.integration.workflows import test_cli_generate as cli
from text2shacl.runtime.persistence.projection import read_case, export_case, write_export
from text2shacl.runtime.persistence.readers import read_result
from text2shacl.runtime.persistence.state_store import resolve_run
from text2shacl.runtime.persistence.records import load_case_details

CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


def main():
    for level in ('OFF', 'SUMMARY', 'FULL'):
        outcome = cli.run('contract-' + level, tracing={'mode': level})
        public = Path(outcome.run_directory)
        private = resolve_run(public).state_dir
        files = {p.relative_to(public).as_posix() for p in public.rglob('*') if p.is_file()}
        record, kind = read_result(public)
        check(level + ': public path and private state are separate', private != public and public not in private.parents)
        check(level + ': functional flags and exact Turtle survive projection', kind == 'public' and record['status'] == outcome.result.status
              and record['valid'] == outcome.valid and record['artifact_valid'] == outcome.result.artifact_valid
              and record['document_complete'] == outcome.result.document_complete
              and (public / 'shapes.ttl').read_text() == outcome.result.shape)
        check(level + ': concise result excludes operational and private fields', not {'format', 'level', 'records', 'details',
              'duration_seconds', 'tokens', 'generated_valid', 'final_valid'} & set(record))
        check(level + ': no continuity files in public output', not any(p.endswith(('run_config.json', 'resolved_config.json',
              'suspended_state.json', 'observations.jsonl')) or 'consumed-' in p for p in files))
        if level == 'OFF':
            check('OFF exact tree', files == {'result.json', 'shapes.ttl'})
        else:
            check(level + ': applicable details use the new directory', {'details/request.json', 'details/config.json',
                  'details/manifest.json', 'details/understanding.json', 'details/generation.json',
                  'details/composition.json'} <= files)
            if level == 'SUMMARY':
                check('SUMMARY excludes all public traces', not any(p.startswith('trace/') for p in files))
            else:
                check('FULL retains both independent event streams and graph', {'trace/events.jsonl', 'trace/execution_trace.jsonl',
                      'trace/model_calls.jsonl', 'trace/graph.json'} <= files)
                check('FULL without capture excludes exchanges', 'trace/model_io.jsonl' not in files)
        canonical = read_case(private)
        expected = export_case(canonical, level=level)
        check(level + ': controlled old/new comparison uses one projection', all((public / k).read_bytes() == v for k, v in expected.items()))
        if level != 'OFF':
            details = load_case_details(public)
            source = load_case_details(private)
            check(level + ': reviews, completion and contribution lineage preserved', all(details.get(k) == source.get(k)
                  for k in ('reviews', 'review_presentations', 'completion', 'contributions', 'recovery')))
        if level == 'FULL':
            (public / 'foreign.txt').write_text('caller-owned')
            write_export(public, export_case(canonical, level='OFF'), replace=True)
            check('downgrade removes owned traces and preserves caller files', {p.relative_to(public).as_posix()
                  for p in public.rglob('*') if p.is_file()} == {'result.json', 'shapes.ttl', 'foreign.txt'})
    failed = cli.run('contract-failed', models=cli.scripted(grounder=[]))
    # This script exhaustion is a functional failure or a draft fallback, according to the workflow.
    result, _ = read_result(failed.run_directory)
    check('no empty successful Turtle', result['shape'] is None or result['shape']['bytes'] > 0)
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
