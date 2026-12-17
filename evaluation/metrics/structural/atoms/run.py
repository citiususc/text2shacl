"""Read frozen NL2SHACL case artifacts and write experimental GCM elsewhere."""
from text2shacl.runtime.persistence.records import load_case_details

import argparse
from pathlib import Path

from .aggregate import aggregate
from .atoms import Extraction, from_text
from .compare import compare


def output_allowed(out, runs):
    destination = Path(out).resolve()
    if any(destination == r or r in destination.parents for r in map(lambda p: Path(p).resolve(), runs)):
        raise ValueError('--out must be outside every input run directory (frozen artifacts)')


def _text(path):
    return path.read_text(encoding='utf-8') if path.exists() else None


def run(runs, out, ids=None, dataset_root=Path('external/nl2shacl/dataset')):
    output_allowed(out, runs)
    rows = []
    for run_dir in map(Path, runs):
        cases = run_dir / 'cases'
        selected = sorted(p.name for p in cases.iterdir() if p.is_dir())
        if ids is not None:
            missing = set(ids) - set(selected)
            if missing:
                raise ValueError(f'{run_dir}: missing case directories: {sorted(missing)}')
            selected = [i for i in selected if i in ids]
        for record_id in selected:
            case = cases / record_id
            subset = record_id.rsplit('-', 1)[0]
            gold_path = Path(dataset_root) / f'{subset}-dataset' / 'shacl' / f'{record_id}.ttl'
            if not gold_path.is_file():
                raise ValueError(f'missing gold document: {gold_path}')
            gold = from_text(_text(gold_path))
            details = load_case_details(case) if (case / 'result.json').is_file() else {}
            composition = details.get('document_composition')
            if composition is None:
                note = 'pre-composer system: the delivered document is the uncomposed internal document'
            else:
                state = composition.get('status') if isinstance(composition, dict) else composition
                note = ('delivered is composed' if state == 'COMPOSED' else
                        'delivered is uncomposed' if state in ('NOT_APPLIED', 'FALLBACK') else
                        'document composition state: ' + str(state))
            for stage, filename in (('delivered', 'shapes.ttl'), ('internal', 'shape.internal.ttl')):
                text = _text(case / filename)
                reason = None
                if stage == 'internal' and text is None:
                    reason = 'the run did not persist the pre-composition document'
                    prediction = Extraction(status='unavailable', error=reason)
                else:
                    prediction = from_text(text)
                rows.append({'run_dir': str(run_dir.resolve()), 'id': record_id, 'subset': subset, 'stage': stage,
                             'document_composition': composition, 'composition_note': note,
                             'stage_reason': reason, **compare(gold, prediction)})
    # Reuse the benchmark's established JSON writers, not a parallel framework.
    from evaluation.nl2shacl.evaluate import _write_json, _write_jsonl
    from evaluation.nl2shacl.provenance import METRICS
    summary = {'provenance': METRICS['gold_constraint_match'],
               'by_stage': {s: aggregate([r for r in rows if r['stage'] == s], 'subset')
                            for s in ('delivered', 'internal')}}
    _write_jsonl(Path(out) / 'per_record.jsonl', rows)
    _write_json(Path(out) / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--ids')
    parser.add_argument('--dataset-root', type=Path, default=Path('external/nl2shacl/dataset'))
    args = parser.parse_args(argv)
    try:
        run(args.run_dir, args.out, args.ids.split(',') if args.ids else None, args.dataset_root)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
