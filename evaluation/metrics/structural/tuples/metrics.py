"""Case-local intersections and explicitly denominated cohort aggregates."""
from .extract import CATEGORIES, Extracted, extract


def counts(gold, pred):
    tp, fp, fn = len(gold & pred), len(pred - gold), len(gold - pred)
    vacuous = not gold and not pred
    precision = tp / (tp + fp) if tp + fp else (1.0 if vacuous else None)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    return dict(tp=tp, fp=fp, fn=fn, gold_count=len(gold), pred_count=len(pred),
                precision=precision, recall=recall, f1=f1, vacuous=vacuous,
                missing=sorted(gold - pred), extra=sorted(pred - gold))


def evaluate_case(case_id, gold, prediction, text2shacl_status=None):
    row = dict(id=case_id, subset=case_id.split('-')[0], text2shacl_status=text2shacl_status,
               status='ok', successful=False, errors={}, diagnostics={}, metrics={})
    delivered = Extracted()
    if str(text2shacl_status).upper() == 'FAILED':
        row['status'] = 'failed_case'
    elif prediction is None or not str(prediction).strip():
        row['status'] = 'missing_prediction'
    else:
        try:
            delivered = extract(prediction)
            row['diagnostics']['prediction'] = delivered.diagnostics
            row['successful'] = delivered.diagnostics['triple_count'] > 0
            if not row['successful']:
                row['status'] = 'empty_prediction'
        except Exception as exc:
            row['status'] = 'unparseable_prediction'
            row['errors']['prediction'] = str(exc)
    try:
        reference = extract(gold)
    except Exception as exc:
        row['prediction_status'] = row['status']
        row.update(status='unevaluable_gold')
        row['errors']['gold'] = str(exc)
        return row
    row['diagnostics']['gold'] = reference.diagnostics
    row['metrics'] = {key: counts(getattr(reference, key), getattr(delivered, key)) for key in CATEGORIES}
    return row


def aggregate(cases):
    result = {'views': {}}
    subsets = sorted({r['subset'] for r in cases})
    for view in ('full_cohort', 'successful_only'):
        selected = cases if view == 'full_cohort' else [r for r in cases if r['successful']]
        groups = {}
        for subset in ['all'] + subsets:
            source = cases if subset == 'all' else [r for r in cases if r['subset'] == subset]
            group = selected if subset == 'all' else [r for r in selected if r['subset'] == subset]
            eligible = [r for r in group if r['status'] != 'unevaluable_gold']
            categories = {}
            for category in CATEGORIES:
                values = [r['metrics'][category] for r in eligible]
                nonvacuous = [v for v in values if not v['vacuous']]
                sums = {key: sum(v[key] for v in values) for key in ('tp', 'fp', 'fn', 'gold_count', 'pred_count')}
                tp, fp, fn = (sums[k] for k in ('tp', 'fp', 'fn'))
                micro = dict(sums, precision=tp / (tp + fp) if tp + fp else (1.0 if not fn and values else None),
                             recall=tp / (tp + fn) if tp + fn else (1.0 if values else None),
                             f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else (1.0 if values else None))
                macros = {}
                for variant, pool in [('strict', values), ('non_vacuous', nonvacuous)]:
                    macros[variant] = dict(n_eligible=len(pool), **{
                        key: sum(v[key] or 0.0 for v in pool) / len(pool) if pool else None
                        for key in ('precision', 'recall', 'f1')})
                # Available-case P explicitly drops undefined precision; default macro is non_vacuous.
                macros['defined_non_vacuous'] = {key: {
                    'value': sum(v[key] for v in nonvacuous if v[key] is not None) / n if
                    (n := sum(v[key] is not None for v in nonvacuous)) else None,
                    'n_eligible': n} for key in ('precision', 'recall', 'f1')}
                categories[category] = dict(n_cases=len(group), n_eligible=len(values),
                    n_vacuous=len(values) - len(nonvacuous),
                    n_missing=sum(r['status'] in ('missing_prediction', 'unparseable_prediction', 'failed_case', 'empty_prediction') for r in eligible),
                    n_missing_prediction=sum(r['status'] == 'missing_prediction' for r in eligible),
                    n_unparseable_prediction=sum(r['status'] == 'unparseable_prediction' for r in eligible),
                    n_failed_case=sum(r['status'] == 'failed_case' for r in eligible),
                    n_empty_prediction=sum(r['status'] == 'empty_prediction' for r in eligible),
                    n_unevaluable=sum(r['status'] == 'unevaluable_gold' for r in group),
                    n_source_cases=len(source), n_excluded_by_view=len(source) - len(group),
                    micro=micro, macro=macros)
            groups[subset] = categories
        result['views'][view] = groups
    return result
