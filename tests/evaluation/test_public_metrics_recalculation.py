"""Recalculate every operational aggregate from FULL without private state or exchanges."""
from pathlib import Path
import sys

from tests.integration.workflows import test_cli_generate as cli
from evaluation.nl2shacl import telemetry
from evaluation.metrics.efficiency import call_rows
from evaluation.reporting.loader import load_campaign
from text2shacl.runtime.persistence.projection import read_case
from text2shacl.runtime.persistence.records import load_case_result, load_case_details
from text2shacl.runtime.persistence.state_store import resolve_run
from tests.integration.persistence.test_model_metadata_projection import Observed

CHECKS = []


def check(label, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + label)


def main():
    models = {k: Observed(v) for k, v in cli.scripted().items()}
    outcome = cli.run('public-metrics', models=models, tracing={'mode': 'FULL'})
    public = Path(outcome.run_directory)
    private = resolve_run(public).state_dir
    canonical = read_case(private)
    def per_case(root):
        result = {**load_case_result(root), 'id': 'case-1', 'subset': 'test'}
        return telemetry.text2shacl_record(result, load_case_details(root), telemetry.summarize(root / 'trace/events.jsonl'))
    before, after = per_case(private), per_case(public)
    check('every per-record field and null coverage survives', before == after)
    old, new = telemetry.aggregate([before]), telemetry.aggregate([after])
    check('aggregate inventory remains 31', len(old) == len(new) == 31)
    for key in old:
        check('aggregate ' + key, new[key] == old[key])
    projected = load_campaign(public).cases[0]
    source = {'id': public.name, 'population': 'primary', 'modality': 'single', 'details': canonical.details,
              'phases': canonical.phases, 'call_metadata': canonical.call_metadata}
    check('all efficiency inputs survive without model_io', call_rows(projected) == call_rows(source))
    check('public recomputation uses no exchanges', not (public / 'trace/model_io.jsonl').exists())
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
