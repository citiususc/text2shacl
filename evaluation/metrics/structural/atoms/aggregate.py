"""Explicit micro and macro denominators, all records and complete records only."""
from collections import Counter
from .compare import FAMILIES, scores


def _pool(rows, section, name):
    # An absent type in a computed record is vacuous, not a missing evaluation.
    entries = [r[section].get(name, scores(0, 0, 0)) for r in rows if r.get(section) is not None]
    defined = [e['f1'] for e in entries if e['f1'] is not None]
    return {'micro': scores(*(sum(e[k] for e in entries) for k in ('tp', 'fp', 'fn'))),
            'macro': {'f1': sum(defined) / len(defined) if defined else None, 'defined_f1_count': len(defined)},
            'computed_records': len(entries), 'vacuous_records': sum(e['vacuous'] for e in entries)}


def aggregate(records, grouping_key=None):
    """Summarize comparisons; optional grouping (e.g. subset), preserving stages."""
    rows = list(records)
    types = sorted({c for r in rows for c in (r.get('per_constraint_type') or {})})
    def summarize(selected):
        return {'record_count': len(selected),
                'families': {f: _pool(selected, 'families', f) for f in FAMILIES},
                'per_constraint_type': {c: _pool(selected, 'per_constraint_type', c) for c in types}}
    counts = Counter(r['evaluation_status'] for r in rows)
    result = {'record_count': len(rows), 'status_counts': {s: counts[s] for s in
              ('complete', 'partial', 'no_prediction', 'unparseable', 'unavailable', 'error')},
              'vacuous_records': sum(bool(r.get('families')) and r['families']['value_constraints']['vacuous'] for r in rows),
              'all': summarize(rows), 'complete_only': summarize([r for r in rows if r['evaluation_status'] == 'complete'])}
    if grouping_key:
        result['by_' + grouping_key] = {str(k): aggregate([r for r in rows if r.get(grouping_key) == k])
                                       for k in sorted({r.get(grouping_key) for r in rows}, key=str)}
    return result
