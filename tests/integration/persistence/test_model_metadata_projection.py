"""Safe live provider observations do not depend on capturing messages."""
import json
from pathlib import Path
import sys

from tests.integration.workflows import test_cli_generate as cli
from text2shacl.runtime.persistence.projection import read_case
from text2shacl.runtime.persistence.state_store import resolve_run

CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


class Observed:
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def invoke(self, *args, **kwargs):
        reply = self.model.invoke(*args, **kwargs)
        reply.usage_metadata = {'input_tokens': 8, 'output_tokens': 2, 'total_tokens': 10,
                                'output_token_details': {'reasoning': 1}}
        reply.response_metadata = {'provider': {'attempts': 2, 'retries': 1, 'retry_statuses': [429],
            'retry_wait_seconds': 0.25, 'cooldown_wait_seconds': 0.1, 'total_seconds': 0.5,
            'limiter': {'wait_seconds': 0.05, 'private_message': 'DO NOT EXPORT'}},
            'unrelated_raw_payload': 'DO NOT EXPORT'}
        return reply


def main():
    for level in ('SUMMARY', 'FULL'):
        models = cli.scripted()
        outcome = cli.run('metadata-' + level, models={k: Observed(v) for k, v in models.items()},
                          tracing={'mode': level, 'capture_model_io': False})
        root = Path(outcome.run_directory)
        canonical = read_case(resolve_run(root).state_dir)
        calls = canonical.details['model_call_log']
        invoked = sum(len(m.calls) for m in models.values())
        metadata = canonical.call_metadata
        check(level + ': each logical invocation joins a safe observation', len(metadata) == len(calls) == invoked
              and {r['call_seq'] for r in metadata} == {c['seq'] for c in calls})
        manifest = json.loads((root / 'details/manifest.json').read_text())
        check(level + ': SUMMARY known aggregates include physical retries and usage',
              manifest['calls']['physical']['value'] == invoked * 2 and manifest['usage']['total_tokens']['value'] == invoked * 10)
        check(level + ': no exchanges captured even privately', not list(resolve_run(root).state_dir.rglob('model_io.jsonl')))
        check(level + ': provider values survive independently of capture', all(r['provider']['retry_statuses'] == [429]
              and r['provider']['retry_wait_seconds'] == 0.25 and r['usage']['output_token_details']['reasoning'] == 1 for r in metadata))
        if level == 'FULL':
            rows = [json.loads(line) for line in (root / 'trace/model_calls.jsonl').read_text().splitlines()]
            check('FULL per-call safe metadata is public', all(r.get('provider', {}).get('attempts') == 2 for r in rows
                  if r['record_type'] == 'call'))
        else:
            check('SUMMARY has no per-call public trace', not (root / 'trace').exists())
        check(level + ': raw provider fields never leave safe boundary', all('DO NOT EXPORT' not in p.read_text()
              for p in root.rglob('*') if p.is_file()))
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
