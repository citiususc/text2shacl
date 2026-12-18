"""CLI for a run or campaign. All outputs are written under --out only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from evaluation.nl2shacl.dataset import DEFAULT_DATASET_ROOT, _read_jsonl
from .metrics import aggregate, evaluate_case


def read_ids(path):
    text = Path(path).read_text()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return set(text.split())
    if isinstance(value, list):
        return set(value)
    if isinstance(value, dict) and 'chunks' in value:
        return {i for chunk in value['chunks'] if chunk.get('kind', 'nl2shacl') == 'nl2shacl' for i in chunk['ids']}
    raise ValueError('ids-file must be a JSON list, plan with chunks, or whitespace-separated IDs')


def discover(root):
    root = Path(root).resolve()
    if (root / 'cases').is_dir() or (root / 'evaluation' / 'processed-output').is_dir():
        return [root]
    runs = sorted(p.resolve() for p in (root / 'runs').glob('*') if p.is_dir())
    if not runs:
        raise ValueError(f'no input runs found in {root}')
    return runs


def fallback_gold(case_id, dataset_root):
    # Reuse the benchmark JSONL reader (duplicate JSON keys rejected), without git verification.
    subset = case_id.split('-')[0]
    relative = f'{subset}-dataset/{subset}-descriptions.jsonl'
    records, _ = _read_jsonl(dataset_root, relative)
    if sum(r.get('id') == case_id for r in records) != 1:
        raise ValueError(f'{case_id}: not uniquely present in dataset descriptions')
    location = dataset_root / f'{subset}-dataset/shacl/{case_id}.ttl'
    return location.read_text(), str(location)


def load_cases(root, ids=None, dataset_root=DEFAULT_DATASET_ROOT):
    runs = discover(root)
    by_id = {}
    for run in runs:
        records = {}
        for file in sorted(run.glob('evaluation/processed-output/*_processed.jsonl')):
            loaded, _ = _read_jsonl(file.parent, file.name)
            for record in loaded:
                case_id = record['id']
                if ids is not None and case_id not in ids:
                    continue
                if case_id in records:
                    raise ValueError(f'duplicate processed ID: {case_id} in {run}')
                records[case_id] = (record, str(file))
        case_dirs = {p.name: p for p in (run / 'cases').glob('*') if p.is_dir()
                     and (ids is None or p.name in ids)}
        for case_id in sorted(records.keys() | case_dirs.keys()):
            if case_id in by_id:
                raise ValueError(f'duplicate case across runs: {case_id}; select an unambiguous campaign')
            record, processed_source = records.get(case_id, ({}, None))
            directory = case_dirs.get(case_id, run / 'cases' / case_id)
            prediction, status, input_errors = record.get('output_shacl'), None, {}
            prediction_source = processed_source
            prediction_file = directory / 'prediction.json'
            if prediction_file.exists():
                prediction_source = str(prediction_file)
                try:
                    prediction = json.loads(prediction_file.read_text())['output_shacl']
                except (ValueError, KeyError, TypeError) as exc:
                    # Corrupt final-delivery metadata must not fall back to a stale artifact.
                    prediction = None
                    input_errors['prediction_json'] = str(exc)
            result_file = directory / 'result.json'
            if result_file.exists():
                try:
                    status = json.loads(result_file.read_text()).get('status')
                except (ValueError, AttributeError) as exc:
                    input_errors['result_json'] = str(exc)
            gold = record.get('reference_shacl')
            gold_source = processed_source
            if gold is None:
                try:
                    gold, gold_source = fallback_gold(case_id, Path(dataset_root))
                except (OSError, ValueError) as exc:
                    gold = None
                    input_errors['gold_input'] = str(exc)
            row = evaluate_case(case_id, gold, prediction, status)
            if 'prediction_json' in input_errors and row['status'] not in ('unevaluable_gold', 'failed_case'):
                row['status'] = 'unparseable_prediction'
            if 'result_json' in input_errors:
                row['successful'] = False
            row['errors'].update(input_errors)
            row['sources'] = dict(run=str(run), gold=gold_source, prediction=prediction_source,
                                  result=str(result_file) if result_file.exists() else None)
            row['prediction_differs_from_processed'] = (
                prediction_file.exists() and 'output_shacl' in record and prediction != record['output_shacl'])
            row['sha256'] = {key: hashlib.sha256(value.encode()).hexdigest() if isinstance(value, str) else None
                             for key, value in [('gold', gold), ('prediction', prediction)]}
            by_id[case_id] = row
    for case_id in sorted((ids or set()) - by_id.keys()):
        try:
            gold, source = fallback_gold(case_id, Path(dataset_root))
            row = evaluate_case(case_id, gold, None)
            row['sources'] = {'gold': source}
        except (OSError, ValueError) as exc:
            row = evaluate_case(case_id, None, None)
            row['errors']['gold_input'] = str(exc)
        by_id[case_id] = row
    return [by_id[key] for key in sorted(by_id)]


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(out, cases, summary):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'per_case.json').write_text(json.dumps(cases, indent=2, ensure_ascii=False) + '\n')
    (out / 'aggregate.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    rows = []
    for case in cases:
        for category in ('target_classes', 'property_paths', 'value_constraints'):
            values = case['metrics'].get(category, {})
            rows.append(dict(id=case['id'], subset=case['subset'], status=case['status'],
                             text2shacl_status=case['text2shacl_status'], successful=case['successful'], category=category,
                             **{key: values.get(key) for key in ('tp', 'fp', 'fn', 'gold_count', 'pred_count',
                                                                 'precision', 'recall', 'f1', 'vacuous')}))
    write_csv(out / 'per_case.csv', rows)
    rows = []
    for view, groups in summary['views'].items():
        for subset, categories in groups.items():
            for category, values in categories.items():
                coverage = {k: v for k, v in values.items() if k.startswith('n_')}
                variants = [('micro', values['micro'])] + [('macro_' + k, v) for k, v in values['macro'].items()
                                                                          if k != 'defined_non_vacuous']
                for variant, scores in variants:
                    row = dict(view=view, subset=subset, category=category, aggregation=variant, **coverage)
                    row['n_eligible'] = scores.get('n_eligible', values['n_eligible'])
                    row.update({key: scores.get(key) for key in ('precision', 'recall', 'f1', 'tp', 'fp', 'fn',
                                                                 'gold_count', 'pred_count')})
                    rows.append(row)
                # Available-case means have a separate denominator for each metric.
                for metric, score in values['macro']['defined_non_vacuous'].items():
                    row = dict(view=view, subset=subset, category=category,
                               aggregation='macro_defined_non_vacuous_' + metric, **coverage)
                    row['n_eligible'] = score['n_eligible']
                    row.update({key: score['value'] if key == metric else None for key in
                                ('precision', 'recall', 'f1', 'tp', 'fp', 'fn', 'gold_count', 'pred_count')})
                    rows.append(row)
    write_csv(out / 'aggregate.csv', rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', required=True, type=Path)
    parser.add_argument('--ids-file', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--dataset-root', type=Path, default=DEFAULT_DATASET_ROOT)
    args = parser.parse_args(argv)
    runs, out = discover(args.campaign), args.out.resolve()
    if any(out == run or run in out.parents for run in runs) or out == args.campaign.resolve():
        parser.error('--out must be outside input run directories and different from the campaign root')
    cases = load_cases(args.campaign, read_ids(args.ids_file) if args.ids_file else None, args.dataset_root)
    summary = aggregate(cases)
    summary['provenance'] = dict(campaign=str(args.campaign.resolve()),
                                 ids_file=str(args.ids_file) if args.ids_file else None,
                                 selected_ids=[r['id'] for r in cases], default_macro='non_vacuous',
                                 evaluator='tuple_metrics/1', dataset_commit_verified=False)
    write_outputs(out, cases, summary)
    print(json.dumps({'out': str(out), 'n_cases': len(cases),
                      'statuses': {s: sum(r['status'] == s for r in cases) for s in sorted({r['status'] for r in cases})}}))


if __name__ == '__main__':
    main()
