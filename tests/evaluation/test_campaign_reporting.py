"""contract with authored campaigns, independent of docs and experiments.

retires exact reproduction of the removed 15 groups / 240 campaign rows.
Current guarantees: immutable inputs, denominators, missing-state separation,
paired comparisons, cohort differences, offline isolation and portable exports.
"""
from tests.support.paths import ROOT as TEST_ROOT
import ast
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

ROOT = TEST_ROOT
from tests.support.reporting_campaign import campaign


def main():
    import socket
    def no_network(*args, **kwargs):
        raise AssertionError('Network access attempted by offline report')
    socket.create_connection = no_network
    socket.socket.connect = no_network
    from evaluation.reporting.loader import load_campaign, snapshot
    from evaluation.reporting.aggregate import build_report
    from evaluation.reporting.compare import compare_reports
    from evaluation.report import main as cli
    checks = 0
    def check(value):
        nonlocal checks
        assert value
        checks += 1
    def refuses(args):
        try:
            with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
                result = cli(args)
            return result == 2
        except SystemExit as exc:
            return exc.code == 2
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        source = campaign(temp / 'input')
        before = snapshot(source)
        c = load_campaign(source)
        report = build_report(c)
        check(report['coverage'] == {'declared': 6, 'completed': 3, 'pending': 1, 'interrupted': 1, 'cancelled': 0, 'suspended': 1})
        check(report['populations']['primary']['selected'] == 5 and report['populations']['primary']['completed'] == 2)
        check(report['populations']['diagnostic']['selected'] == 1 and report['populations']['diagnostic']['completed'] == 1)
        check(report['official']['values'] == json.loads((source / 'evaluation/metrics/metrics.json').read_text())['global'])
        check(report['official']['population'] == 'mixed_selected')
        rows = {r['id']: r for r in report['per_requirement']}
        check(rows['a-3']['operational_status'] == 'pending' and rows['a-3']['status'] is None)
        check(rows['a-4']['operational_status'] == 'interrupted' and rows['a-4']['status'] is None)
        check(rows['a-5']['operational_status'] == 'suspended' and rows['a-5']['status'] is None)
        check(rows['a-1']['ler_state'] == 'undetermined')
        check(rows['a-2']['total_tokens'] == 0 and rows['a-1']['total_tokens'] is None)
        check(report['efficiency']['total_tokens']['value'] is None and report['efficiency']['total_tokens']['known_sum'] == 10)
        check(rows['a-1']['reviews'] == 1 and rows['a-1']['review_presentations'] == 3)
        check(rows['a-1']['assumptions'] == 1)
        check(rows['a-1']['document_diagnostics']['contradictions'][0]['kind'] == 'CARDINALITY_CONTRADICTION')
        check(len(report['per_constraint']) == 1 and report['per_constraint'][0]['constraint_id'] == 'C1')
        check(report['structural']['atoms']['all']['families']['value_constraints']['micro']['tp'] == 1)
        check(report['structural']['gold_available'] == 1)
        check(report['discrepancies'] == [])
        check(len(report['per_agent']) == 1)
        identity = compare_reports(report, report, reps=20)
        check(identity['paired_completed'] == 2 and all(r['mean_delta'] in (None,0) for r in identity['summary']))
        other = build_report(load_campaign(campaign(temp / 'other', extra=True)))
        compared = compare_reports(other, report, reps=20)
        check(compared['cohorts']['only_current'] == ['b-1'])
        for level in ('minimal','full'):
            r = build_report(load_campaign(campaign(temp / level, level=level)))
            check(r['coverage'] == report['coverage'])
            check(r['per_requirement'][0]['document_diagnostics'] == rows['a-1']['document_diagnostics'])
        out = temp / 'report'
        with redirect_stdout(StringIO()):
            check(cli(['--input', str(source), '--output-dir', str(out)]) == 0)
        expected = {'report.html','summary.json','per_requirement.csv','per_constraint.csv','per_agent.csv','discrepancies.csv','manifest.json'}
        check({p.name for p in out.iterdir()} == expected)
        check(snapshot(source) == before)
        html = (out / 'report.html').read_text()
        check('<script>fixture</script>' not in html and '&lt;script&gt;fixture&lt;/script&gt;' in html)
        check('PRIVATE-SENTINEL' not in ''.join(p.read_text() for p in out.iterdir()))
        check('PRIVATE-ENDPOINT' not in ''.join(p.read_text() for p in out.iterdir()))
        check(len(list(csv.DictReader((out / 'per_requirement.csv').open()))) == 6)
        manifest = json.loads((out / 'manifest.json').read_text())
        check(manifest['generated_at'].endswith('+00:00'))
        check(manifest['inputs'][str(source.resolve())] == before)
        check(refuses(['--input',str(source),'--output-dir',str(out)]))
        with redirect_stdout(StringIO()):
            check(cli(['--input',str(source),'--output-dir',str(out),'--overwrite']) == 0)
        check(refuses(['--input',str(source),'--output-dir',str(source / 'bad')]))
        check(refuses(['--input',str(source),'--output-dir',str(temp)]))
        check(refuses(['--input',str(source),'--name','../escape']))
        check(refuses(['--compare',str(source)]))
        check(refuses(['--input',str(source),'--compare',str(source),str(source)]))
        unrelated = temp / 'unrelated'; unrelated.mkdir(); (unrelated / 'keep').write_text('keep')
        check(refuses(['--input',str(source),'--output-dir',str(unrelated),'--overwrite']))
        check((unrelated / 'keep').read_text() == 'keep')
        comparison_out = temp / 'comparison'
        with redirect_stdout(StringIO()):
            check(cli(['--compare',str(source),str(temp / 'other'),'--output-dir',str(comparison_out)]) == 0)
        check('comparisons' in json.loads((comparison_out / 'summary.json').read_text()))
        saved_report = snapshot(out)
        with patch('evaluation.report.render', side_effect=OSError('injected write failure')):
            check(refuses(['--input',str(source),'--output-dir',str(out),'--overwrite']))
        check(snapshot(out) == saved_report)
        check(not list(temp.glob('.report.staging-*')))
        # A failed promotion restores the previous report exactly.
        original_rename = Path.rename
        def fail_promotion(path, target):
            if path.name.startswith('.report.staging-'):
                raise OSError('injected promotion failure')
            return original_rename(path, target)
        with patch.object(Path, 'rename', fail_promotion):
            check(refuses(['--input',str(source),'--output-dir',str(out),'--overwrite']))
        check(snapshot(out) == saved_report)
        check(not list(temp.glob('.report.backup-*')))
        # Mutation of an input while rendering must prevent promotion.
        from evaluation.reporting.render import render as original_render
        input_manifest = source / 'manifest.json'
        saved_input = input_manifest.read_text()
        def change_input(report):
            input_manifest.write_text(saved_input + ' ')
            return original_render(report)
        with patch('evaluation.report.render', change_input):
            check(refuses(['--input',str(source),'--output-dir',str(out),'--overwrite']))
        check(snapshot(out) == saved_report)
        input_manifest.write_text(saved_input)
        # Record refs cannot escape the canonical case layout.
        result_path = source / 'cases/a-1/result.json'
        saved_result = result_path.read_text()
        bad = json.loads(saved_result); bad['records']['understanding'] = '../outside.json'
        result_path.write_text(json.dumps(bad))
        check(refuses(['--input',str(source),'--output-dir',str(temp / 'unsafe')]))
        result_path.write_text(saved_result)
        unknown_result = json.loads(saved_result); unknown_result['status'] = None
        result_path.write_text(json.dumps(unknown_result))
        unknown = build_report(load_campaign(source))
        check(unknown['execution']['translation_statuses']['unknown'] == 1)
        check(next(r for r in unknown['per_requirement'] if r['id']=='a-1')['status'] is None)
        result_path.write_text(saved_result)
        # Default report time and collision suffixes are independent of run time.
        cwd = Path.cwd()
        try:
            os.chdir(temp)
            with patch('evaluation.report.datetime') as clock, redirect_stdout(StringIO()):
                clock.now.return_value = datetime(2026,1,2,3,4,5,tzinfo=timezone.utc)
                check(cli(['--input',str(source)]) == 0)
                check(cli(['--input',str(source)]) == 0)
                check(cli(['--input',str(source),'--name','named-report']) == 0)
            check((temp / 'reports/2026-01-02_03-04-05/report.html').is_file())
            check((temp / 'reports/2026-01-02_03-04-05-2/report.html').is_file())
            check((temp / 'reports/named-report/report.html').is_file())
        finally:
            os.chdir(cwd)
        marker = source / 'cases/a-4/interruption.json'
        marker.write_text(json.dumps({'status':'cancelled'}))
        cancelled = build_report(load_campaign(source))
        check(cancelled['coverage']['cancelled'] == 1 and cancelled['coverage']['interrupted'] == 0)
        check(next(r for r in cancelled['per_requirement'] if r['id']=='a-4')['status'] is None)
        for missing in ('evaluation/metrics/metrics.json','evaluation/processed-output/test_processed.jsonl'):
            (source / missing).unlink()
        missing_report = build_report(load_campaign(source))
        check(missing_report['official']['state'] == 'unknown')
        check(missing_report['structural']['gold_available'] == 0)
        (source / 'evaluation/evaluation_manifest.json').write_text(json.dumps({'status':'failed'}))
        check(build_report(load_campaign(source))['official']['state'] == 'evaluator_failure')
        # Current single runs can have a lifecycle manifest without benchmark ids.
        single = source / 'cases/a-1'
        (single / 'manifest.json').write_text(json.dumps({'run_id':'single','status':'completed'}))
        one = build_report(load_campaign(single))
        check(one['coverage']['declared'] == one['coverage']['completed'] == 1)
        check(one['per_requirement'][0]['status'] == 'READY')
        # A partial final JSONL line is disclosed; interior corruption refuses.
        pr = source / 'evaluation/metrics/per_record.jsonl'
        pr.write_text(pr.read_text() + '{"partial":')
        check(load_campaign(source).warnings)
        pr.write_text('{broken}\n{}\n')
        try: load_campaign(source)
        except ValueError: check(True)
        else: check(False)
        # Reporting must never import evaluators or workflow implementations.
        for path in (ROOT / 'evaluation/reporting').glob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                names = ([node.module or ''] if isinstance(node, ast.ImportFrom) else
                         [a.name for a in node.names] if isinstance(node, ast.Import) else [])
                if names:
                    check(not any(n.startswith(('text2shacl.workflows','evaluation.nl2shacl.evaluate','requests','urllib','socket')) for n in names))
    check(not any(n.startswith(('text2shacl.workflows', 'text2shacl.inference.providers', 'evaluation.nl2shacl.evaluate')) for n in sys.modules))
    print(f'{checks} checks, all passed')


if __name__ == '__main__':
    main()
