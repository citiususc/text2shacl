"""Set matching and conservative restrictiveness diagnostics (structural only)."""
from collections import Counter, defaultdict

from .atoms import BAD, FOCUS, render

FAMILIES = ('target_classes', 'targets', 'property_paths', 'value_constraints')


def scores(tp, fp, fn):
    gold, pred = tp + fn, tp + fp
    return {'gold_count': gold, 'pred_count': pred, 'tp': tp, 'fp': fp, 'fn': fn,
            'precision': tp / pred if pred else None, 'recall': tp / gold if gold else None,
            'f1': 2 * tp / (gold + pred) if gold + pred else None, 'vacuous': not (gold or pred)}


def families(extraction):
    return {'target_classes': {t for t in extraction.targets if t[0] == 'class'},
            'targets': extraction.targets, 'property_paths': extraction.paths,
            'value_constraints': extraction.atoms}


def describe(item, extraction, atom=False, unsupported=()):
    result = {'item': render(item)}
    if atom:
        target, path, component, value, severity = item
        result.update(target=render(target), path=render(path), component=component,
                      value=render(value), severity=render(severity))
        result['rdf_values'] = sorted(extraction.diagnostics.get(item, ()))
        result['possibly_covered_by_unsupported'] = any(
            u['target'] == render(target) and u['path'] in (render(FOCUS), render(path)) for u in unsupported)
    return result


def match(gold, pred, gold_extraction, pred_extraction, atom=False, unsupported=()):
    result = scores(len(gold & pred), len(pred - gold), len(gold - pred))
    result['missing'] = [describe(v, gold_extraction, atom, unsupported) for v in sorted(gold - pred, key=render)]
    result['additional'] = [describe(v, pred_extraction, atom) for v in sorted(pred - gold, key=render)]
    return result


KINDS = {'IRI': {'iri'}, 'BlankNode': {'blank'}, 'Literal': {'literal'},
         'BlankNodeOrIRI': {'blank', 'iri'}, 'BlankNodeOrLiteral': {'blank', 'literal'},
         'IRIOrLiteral': {'iri', 'literal'}}


def relation(component, gold, pred):
    if gold == pred:
        return 'exact'
    if component in {'in', 'languageIn'}:
        if pred < gold:
            return 'stronger'
        if pred > gold:
            return 'weaker'
    if component == 'nodeKind':
        g = KINDS.get(gold[1].split('#')[-1])
        p = KINDS.get(pred[1].split('#')[-1])
        if g is not None and p is not None:
            if p < g:
                return 'stronger'
            if p > g:
                return 'weaker'
    if component in {'minCount', 'minLength', 'minInclusive', 'minExclusive',
                     'maxCount', 'maxLength', 'maxInclusive', 'maxExclusive'}:
        if gold[0] == pred[0] == 'number':
            stronger = pred[1] > gold[1] if component.startswith('min') else pred[1] < gold[1]
            return 'stronger' if stronger else 'weaker'
    return 'incomparable'


def restrictiveness(gold, pred):
    def groups(extraction):
        grouped = defaultdict(set)
        for t, p, c, v, severity in extraction.atoms:
            grouped[t, p, c].add((v, severity))
        return grouped
    g, p = groups(gold), groups(pred)
    counts = Counter({k: 0 for k in ('exact', 'stronger', 'weaker', 'incomparable')})
    items = []
    for key in sorted(g.keys() & p.keys(), key=render):
        if len(g[key]) != 1 or len(p[key]) != 1:
            continue
        gv, gs = next(iter(g[key]))
        pv, ps = next(iter(p[key]))
        rel = relation(key[2], gv, pv) if gs == ps else 'incomparable'
        counts[rel] += 1
        if rel != 'exact':
            items.append({'key': render(key), 'gold': render(gv), 'pred': render(pv), 'relation': rel})
    return {'counts': dict(counts), 'compared_keys': sum(counts.values()), 'non_exact': items,
            'note': 'Approximate; single-valued same-component keys only; never part of F1.'}


def compare(gold, pred):
    """Compare extractions, retaining errors and unsupported-scope diagnostics."""
    # An untargeted gold shape validates nothing, so its intended constraints are unmeasured: the comparison is partial.
    # An untargeted predicted shape is the prediction's own matter (listed in its coverage).
    reasons = [{'side': side, **item} for side, e in (('gold', gold), ('pred', pred))
               for item in e.coverage if item['category'] in BAD or (side == 'gold' and item['category'] == 'INERT')]
    for side, extraction in (('gold', gold), ('pred', pred)):
        if extraction.status != 'ok':
            reasons.append({'side': side, 'category': extraction.status, 'reason': extraction.error})
    status = 'complete' if not reasons else 'partial'
    # Prediction failures are first-class statuses, never successful empty parses.
    if pred.status in ('no_prediction', 'unparseable', 'unavailable'):
        status = pred.status
    elif gold.status != 'ok' or pred.status == 'error':
        status = 'error'
    unsupported = [i for i in pred.coverage if i['category'] in ('UNSUPPORTED', 'UNSUPPORTED_IDENTITY')]
    gf, pf = families(gold), families(pred)
    metrics = {name: match(gf[name], pf[name], gold, pred, name == 'value_constraints', unsupported)
               for name in FAMILIES}
    types = sorted({a[2] for a in gold.atoms | pred.atoms})
    per_type = {c: match({a for a in gold.atoms if a[2] == c}, {a for a in pred.atoms if a[2] == c},
                         gold, pred, True, unsupported) for c in types}
    # A bad gold document cannot provide a metric denominator.
    if gold.status != 'ok' or pred.status in ('error', 'unavailable'):
        metrics = None
        per_type = None
    return {'evaluation_status': status, 'reasons': reasons,
            'gold_status': gold.status, 'prediction_status': pred.status,
            'coverage': {'gold': gold.coverage, 'pred': pred.coverage},
            'families': metrics, 'per_constraint_type': per_type,
            'restrictiveness': restrictiveness(gold, pred) if metrics is not None else None}
