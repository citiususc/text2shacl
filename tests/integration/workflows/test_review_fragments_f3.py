"""F3: a Review presented after composition shows the DELIVERED SHACL, never the internal artifact it was anchored on
.

Composition level, with the composer contract and the scripted conventional plan:
- a direct PropertyShape;
- consolidated PropertyShapes and merged NodeShapes;
- a normalized sh:and (the epo-10 pattern);
- a preserved sh:or / sh:not;
- blank nodes;
- an internal list cell;
- a missing mapping.

Run level, with scripted models:
- composed runs;
- Composer fallback;
- two Reviews on one delivered shape;
- the final checkpoint, then recomposition;
- a decision-point question with no artifact yet;
- the ReviewAgent's input;
- a NOT_LOCALIZED presentation.

    python -B tests/integration/workflows/test_review_fragments_f3.py

Deterministic, scripted models only: nothing here measures a real model.
"""
import json
import os
import sys
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_document_review_integration as t  # noqa: E402
import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.integration.workflows.test_review_sensitivity as r  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.composer_models import PlanComposer, default_plan  # noqa: E402
from tests.unit.composition.test_document_presentation import EX, NS, conjunction, contribution  # noqa: E402
from tests.support.workflow import Run  # noqa: E402

from rdflib import BNode, Graph, URIRef  # noqa: E402
from rdflib.namespace import RDF, SH  # noqa: E402

import text2shacl.review.presentation as rp  # noqa: E402
from text2shacl.review.anchors import fragment_view  # noqa: E402
from text2shacl.shacl.composition import compose_document, composition_inventory  # noqa: E402

CHECKS = []
PREFIXES = {'sh': str(SH), 'ex': str(EX), 's': NS, 'rdf': str(RDF), 'xsd': 'http://www.w3.org/2001/XMLSchema#'}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def compose(*contributions):
    return compose_document(list(contributions), default_plan(composition_inventory(list(contributions), NS)), NS)


def localize(composition, contribution, node):
    """(text, localization, delivered node, shown triples) of an anchor on ``node`` of ``contribution``."""
    node = URIRef(node) if isinstance(node, str) else node
    graph = contribution.graph
    triples = fragment_view(graph, node) | rp._context(graph, node)
    shown, localization, delivered = rp._delivered_fragment(
        {'kind': 'SHAPE'}, {'node': node, 'iri': str(node), 'role': None}, graph, triples,
        rp.delivered_view(composition, contribution.key))
    return rp._render(shown, PREFIXES), localization, delivered, shown


def within(triples, graph):
    return all(any(True for _ in graph.triples(tuple(None if isinstance(x, BNode) else x for x in triple)))
               for triple in triples)


def internal_names(text, key):
    return f'R-{key}' in text


def composition_level():
    a = contribution('A', """ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:property <R:p> .
        <R:p> a sh:PropertyShape ; sh:path ex:flag ; sh:maxCount 1 .""")
    single = compose(a)
    text, where, node, shown = localize(single, a, NS + 'R-A-p')
    check('F1. direct PropertyShape: EXACT, the delivered name (not the internal R-A-p), every triple shown is in the '
          'delivered document', where == 'EXACT' and not internal_names(text, 'A')
          and str(node) == single.iri_map[NS + 'R-A-p'] and within(shown, single.graph) and 'sh:maxCount 1' in text)

    b = contribution('B', """ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:property <R:p> .
        <R:p> a sh:PropertyShape ; sh:path ex:flag ; sh:datatype xsd:boolean .""")
    merged = compose(a, b)
    ta, wa, na, sa = localize(merged, a, NS + 'R-A-p')
    tb, wb, nb, sb = localize(merged, b, NS + 'R-B-p')
    check('F2. consolidated PropertyShapes: both Reviews point at the ONE delivered PropertyShape, each showing its own '
          'constraint\'s components only (no unrelated content), all in the delivered document',
          na == nb and wa in ('EXACT', 'SHAPE') and 'sh:maxCount 1' in ta and 'xsd:boolean' not in ta
          and 'xsd:boolean' in tb and 'sh:maxCount' not in tb and within(sa | sb, merged.graph)
          and not internal_names(ta + tb, 'A') and not internal_names(ta + tb, 'B'))
    ra, _, root_a, _ = localize(merged, a, NS + 'R-A')
    rb, _, root_b, _ = localize(merged, b, NS + 'R-B')
    check('F3. merged NodeShapes: two constraints\' roots localize to the same delivered NodeShape',
          root_a == root_b and isinstance(root_a, URIRef) and len(merged.groups) == 1 and 'ex:Term' in ra + rb)

    epo10 = conjunction('C', 'ex:deadline', 'sh:maxCount 1', 'sh:datatype xsd:date')
    lifted = compose(epo10)
    applied = [n for n in lifted.normalizations or () if n.get('rule') == 'conjunction_to_property'
               and n.get('status') == 'APPLIED']
    text, where, node, shown = localize(lifted, epo10, NS + 'R-C')
    check('F4. a normalized sh:and (the epo-10 pattern): the Review on the shape shows the DELIVERED structure, '
          'sh:property and no sh:and (the obsolete list is never shown), localization SHAPE',
          applied and where == 'SHAPE' and 'sh:and' not in text and 'sh:property' in text
          and not internal_names(text, 'C') and within(shown, lifted.graph))
    text, where, node, shown = localize(lifted, epo10, NS + 'R-C-o0')
    check('F5. a lifted operand is its delivered PropertyShape, with the constraint it carries, and no list cell',
          where in ('EXACT', 'SHAPE') and 'sh:maxCount 1' in text and 'rdf:first' not in text
          and not internal_names(text, 'C') and within(shown, lifted.graph))
    text, where, node, shown = localize(lifted, epo10, NS + 'R-C-and-0')
    check('F6. a Review that referenced an internal list cell (gone from the delivered document): its containing '
          'delivered shape, CONTAINING_SHAPE, no internal cell IRI', where == 'CONTAINING_SHAPE'
          and not internal_names(text, 'C') and within(shown, lifted.graph))

    either = contribution('D', """ROOT a sh:NodeShape ; sh:targetClass ex:Term ; sh:or <R:or-0> ; sh:not <R:n> .
        <R:or-0> rdf:first <R:o0> ; rdf:rest <R:or-1> . <R:or-1> rdf:first <R:o1> ; rdf:rest () .
        <R:o0> a sh:PropertyShape ; sh:path ex:flag ; sh:minCount 1 .
        <R:o1> a sh:PropertyShape ; sh:path ex:code ; sh:minCount 1 .
        <R:n> a sh:PropertyShape ; sh:path ex:legacy ; sh:minCount 1 .""")
    kept = compose(either)
    text, where, node, shown = localize(kept, either, NS + 'R-D')
    check('F7. a preserved sh:or and sh:not: shown as delivered (the logical structure intact, anonymous list cells)',
          'sh:or' in text and 'sh:not' in text and not internal_names(text, 'D') and within(shown, kept.graph)
          and where in ('EXACT', 'SHAPE'))
    text, where, node, shown = localize(kept, either, NS + 'R-D-o1')
    check('F8. an operand of the sh:or: its delivered name, the list context without internal cells',
          'ex:code' in text and not internal_names(text, 'D') and within(shown, kept.graph))

    blank = contribution('E', """ROOT a sh:NodeShape ; sh:targetClass ex:Term ;
        sh:property [ sh:path ex:flag ; sh:qualifiedValueShape [ sh:datatype xsd:boolean ] ; sh:qualifiedMinCount 1 ] .""")
    composed_blank = compose(blank)
    text, where, node, shown = localize(composed_blank, blank, NS + 'R-E')
    check('F9. blank-node structures (a qualified shape): rendered inline from the delivered document, nothing lost',
          'sh:qualifiedValueShape' in text and 'xsd:boolean' in text and within(shown, composed_blank.graph))

    view = rp.delivered_view(single, 'A')
    try:
        rp._delivered_fragment({'kind': 'SHAPE'}, {'node': URIRef(NS + 'R-A-p'), 'iri': NS + 'R-A-p', 'role': None},
                               a.graph, fragment_view(a.graph, URIRef(NS + 'R-A-p')), {**view, 'graph': Graph()})
        missing = False
    except rp.NotLocalized:
        missing = True
    check('F10. no delivered counterpart (an invalid or missing mapping): NotLocalized, never an internal fragment',
          missing and rp.delivered_view(None, 'A') is None and rp.delivered_view(single, 'Z') is None)
    check('F11. deterministic: the same composition and anchor give the same text and localization',
          localize(lifted, epo10, NS + 'R-C')[:2] == localize(compose(epo10), epo10, NS + 'R-C')[:2])


def shapes_of(run):
    graph = t.delivered(run)
    return graph, {str(s) for s in graph.subjects() if isinstance(s, URIRef)}


def fragments(run):
    return [f for x in run.result.details.get('review_presentations') or () for f in x['fragments']]


def parsed(fragment, graph):
    text = '\n'.join(f'@prefix {k}: <{v}> .' for k, v in graph.namespace_manager.namespaces()) + '\n' + fragment['text']
    return set(Graph().parse(data=text, format='turtle'))


def delivered_ok(run):
    graph, subjects = shapes_of(run)
    shown = fragments(run)
    return bool(shown) and all(f['artifact'] == 'DELIVERED' and f['shape_iri'] in subjects
                               and within(parsed(f, graph), graph) and 'R1-C1' not in f['text'] for f in shown)


def run_level():
    term = t.term_run()
    check('F12. a composed run: every fragment is DELIVERED, names a delivered shape, and every triple it shows is in '
          'the delivered Turtle (no internal R1-C1 name)', delivered_ok(term)
          and all(f['localization'] in ('EXACT', 'SHAPE') for f in fragments(term)))
    either = t.either_run()
    check('F13. a delivered sh:or in a run: the fragment shows the delivered list (no internal cell), SHAPE',
          delivered_ok(either) and any('sh:or' in f['text'] and f['localization'] == 'SHAPE' for f in fragments(either)))
    broken = p.execute(t.composed(Run(r.mention_kit(), ontology=p.EXTRA, grounder=[p.has_property]),
                                  PlanComposer(fallback=RuntimeError('composer backend down'))))
    graph, subjects = shapes_of(broken)
    check('F14. Composer fallback: the delivered document is the uncomposed one, so the fragment is EXACT and its '
          'shape names are those of the delivered (uncomposed) Turtle',
          t.composition(broken).get('status') == 'FALLBACK' and fragments(broken)
          and all(f['localization'] == 'EXACT' and f['shape_iri'] in subjects and within(parsed(f, graph), graph)
                  for f in fragments(broken)))
    kit = p.book("Every Book must have a verified emergency contact.", ("verified", "PROPERTY", None, ()),
                 ("emergency contact", "PROPERTY", None, ()))
    mixed = p.execute(t.composed(Run(kit, ontology=p.EXTRA, grounder=[p.contact_gap("C1.M3"), p.has_property,
                                                                       p.has_property])))
    shown = mixed.result.details.get('review_presentations') or []
    nodes = {f['shape_iri'] for x in shown for f in x['fragments']}
    check('F15. two Reviews on one composed constraint: both presented from the delivered document',
          len(shown) >= 2 and delivered_ok(mixed) and nodes <= shapes_of(mixed)[1])

    declined = t.mention_hitl()
    g.answer(declined, action='decline')
    check('F16. the final checkpoint, then recomposition: the Review still open after the answer is presented from '
          'the document composed AFTER it (COMPOSED, delivered names)',
          declined.result.status == 'REVIEW_REQUIRED' and t.composition(declined).get('status') == 'COMPOSED'
          and delivered_ok(declined))
    asking = g.hitl(t.composed(Run(g.term_kit(), ontology=p.EXTRA,
                                   grounder=[p.contact_gap("C1.M2"), p.has_property, p.has_property])))
    request = g.pending(asking) or {}
    flat = json.dumps(request)
    check('F17. a decision-point question (no artifact yet) shows no SHACL fragment and claims none',
          request.get('request_type') == 'clarify_term' and 'fragment' not in flat and 'sh:' not in flat
          and '@prefix' not in flat)

    from tests.support.review_presentation_checks import Presenter
    presenter = Presenter()
    model = Run(g.term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property, p.has_property])
    model.models['review_agent'] = presenter
    model = p.execute(t.composed(model), review_presentation='MODEL')
    seen = presenter.requests
    texts = [f['text'] for payload in seen for f in payload['fragments']]
    graph, subjects = shapes_of(model)
    check('F18. the ReviewAgent is given the same DELIVERED fragments as the template (no internal name), and its '
          'presentation records them', texts and not any('R1-C1' in x for x in texts)
          and any(name.rsplit('/', 1)[-1] in ' '.join(texts) for name in subjects if name.startswith(NS))
          and delivered_ok(model))

    good = t.mention_run()
    with mock.patch.object(rp, 'delivered_view', lambda composition, cid: {
            'graph': Graph(), 'iri_map': {}, 'named': {}} if composition is not None else None):
        lost = t.mention_run()
    shown = lost.result.details['review_presentations']
    check('F19. a fragment that cannot be localized: the presentation is UNAVAILABLE (NOT_LOCALIZED), no internal '
          'fragment is shown, and the Review, its code-written comment, the status and the document are unchanged',
          [x['status'] for x in shown] == ['UNAVAILABLE'] and shown[0]['failure_reason'] == 'NOT_LOCALIZED'
          and not shown[0]['fragments'] and lost.result.status == good.result.status
          and lost.result.shape == good.result.shape
          and [(x['review_id'], x['kind'], x['comment']) for x in lost.result.details['reviews']]
          == [(x['review_id'], x['kind'], x['comment']) for x in good.result.details['reviews']])


def rendering_fallback():
    import text2shacl.workflows.full.workflow as system

    def broken(*args, **kwargs):
        raise ValueError('the rendered document is not the accepted composition')
    with mock.patch.object(system, 'rendered', broken):
        run = t.mention_run()
    graph, subjects = shapes_of(run)
    check('F20. a composition whose rendering failed is not the delivered document: FALLBACK, and the fragments are '
          'those of the uncomposed Turtle actually delivered (EXACT, its shape names)',
          t.composition(run).get('status') == 'FALLBACK' and fragments(run)
          and all(f['localization'] == 'EXACT' and f['shape_iri'] in subjects and within(parsed(f, graph), graph)
                  for f in fragments(run)))


def main():
    composition_level()
    run_level()
    rendering_fallback()
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
