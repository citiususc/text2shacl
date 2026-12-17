"""F1 (stable public shape names) and F4 (accurate diagnostic reasons)
.

The Document Composer's names come from its plan. Here the plan is the scripted conventional plan
(``composer_models.default_plan``), which follows the default guidance's naming conventions. Production fixes the
convention in that guidance text; the real model's adherence is not measured here.

    python -B tests/integration/workflows/test_naming_diagnostics.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_document_review_integration as t  # noqa: E402
import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.support.workflow as s  # noqa: E402
import tests.integration.workflows.test_review_sensitivity as r  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.composer_models import PlanComposer  # noqa: E402
from tests.support.workflow import Run  # noqa: E402

from rdflib import URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from rdflib.namespace import RDF, SH  # noqa: E402

from text2shacl.shacl import generation_guidance as gg# noqa: E402
from text2shacl.review.semantic_reviews import classify_reason  # noqa: E402

CHECKS = []
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
STATUS_WORDS = ("Review", "Draft", "READY", "Ready")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def names(run, kind=None):
    graph = t.delivered(run)
    return {str(x) for x in graph.subjects(RDF.type, kind) if isinstance(x, URIRef)} if kind else \
        {str(x) for x in graph.subjects() if isinstance(x, URIRef) and str(x).startswith(t.SHAPES)}


def two_run(**options):
    """Two constraints on ex:Book: a fully grounded one (author) and a best-effort term (emergency contact)."""
    run = Run(s.CORE, g.term_kit(), ontology=p.EXTRA,
              grounder=[s.CORE["ground"]("C1"), p.contact_gap("C2.M2"), p.has_property, p.has_property])
    return p.execute(t.composed(run), **options)


def reasons(run):
    return {c["constraint_id"]: sorted(x["code"] for x in c.get("review_reasons") or ())
            for c in run.result.details["contributions"]}


def naming():
    runs = {name: {level: build(review_sensitivity=level) for level in LEVELS}
            for name, build in (('term', t.term_run), ('target', t.target_run), ('value', t.value_run),
                                ('mention', t.mention_run))}
    stable = {name: len({frozenset(names(by[level])) for level in LEVELS}) == 1 for name, by in runs.items()}
    check('N1. the same decisions at five sensitivities keep the same public shape names (one group per target, '
          'READY or Review): ' + str(stable), all(stable.values()))
    check('N2. no public shape name carries a review state (Review, Draft, READY), at any level',
          not any(word in name.rsplit('/', 1)[-1] for by in runs.values() for run in by.values()
                  for name in names(run) for word in STATUS_WORDS))
    two = {level: two_run(review_sensitivity=level) for level in (0.0, 1.0)}
    props = {level: names(run, SH.PropertyShape) for level, run in two.items()}
    nodes = {level: names(run, SH.NodeShape) for level, run in two.items()}
    groups = {level: [gr['contributions'] for gr in t.composition(run)['groups']] for level, run in two.items()}
    check('N3. two constraints on one target: at 0.0 both are READY in one NodeShape; at 1.0 the best-effort one is a '
          'Review and must stay apart (partitions never mix): the grouping legitimately changes',
          groups[0.0] == [['C1', 'C2']] and sorted(groups[1.0]) == [['C1'], ['C2']]
          and two[1.0].result.status == 'REVIEW_REQUIRED' and two[0.0].result.status == 'READY')
    check('N4. the PropertyShapes keep their names across that change; the unchanged constraint keeps its NodeShape '
          '(BookShape); only the separated Review group takes the deterministic suffix: ' + str(sorted(nodes[1.0])),
          props[0.0] == props[1.0] and len(props[0.0]) == 2 and t.SHAPES + 'BookShape' in nodes[0.0] & nodes[1.0]
          and nodes[1.0] - nodes[0.0] == {t.SHAPES + 'BookShape2'})
    check('N5. no duplicate public IRI, and the constraints are the same at both levels (the internal graphs every '
          'check reads are isomorphic; the delivered grouping differs, not what is validated)',
          isomorphic(t.internal(two[0.0])[1], t.internal(two[1.0])[1]) and len(names(two[1.0], SH.NodeShape)) == 2
          and t.composition(two[0.0]).get('status') == t.composition(two[1.0]).get('status') == 'COMPOSED')
    again = two_run(review_sensitivity=1.0)
    check('N6. deterministic serialization: the same run twice gives the same bytes',
          again.result.shape == two[1.0].result.shape)
    check('N7. the Review at 1.0 is anchored on, and presented from, the delivered shape it is in',
          set((t.composition(two[1.0]).get('review_anchor_shapes') or {}).get('RV:C2:1', {}).values())
          <= nodes[1.0] | props[1.0] and all(f['artifact'] == 'DELIVERED' for x in two[1.0].result.details.get(
              'review_presentations') or () for f in x['fragments']))
    broken = {level: p.execute(t.composed(Run(r.mention_kit(), ontology=p.EXTRA, grounder=[p.has_property]),
                                          PlanComposer(fallback=RuntimeError('down'))), review_sensitivity=level)
              for level in (0.0, 1.0)}
    check('N8. under Composer fallback the (internal) names are the same at every sensitivity',
          names(broken[0.0]) == names(broken[1.0]) and t.composition(broken[0.0]).get('status') == 'FALLBACK')
    check('N9. the default guidance states the rule the plan follows (names never carry the review state)',
          'never its review state' in gg.load_default_guidance().text)


def diagnostics():
    mention = {level: t.mention_run(review_sensitivity=level) for level in (0.0, 1.0)}
    check('D1. an omitted mention is missing semantics, never an assumption: reason COMPLETION/unrepresented_mention '
          'at 0.0 and 1.0, never semantic_assumption, and it stays REVIEW_REQUIRED at 0.0',
          all(reasons(run) == {'C1': ['unrepresented_mention']} and run.result.status == 'REVIEW_REQUIRED'
              for run in mention.values())
          and all('COMPLETION/unrepresented_mention' in run.result.shape for run in mention.values()))
    term = {level: t.term_run(review_sensitivity=level) for level in (0.0, 1.0)}
    check('D2. an uncertain decision keeps semantic_assumption while it is pending (1.0) and no reason once accepted '
          '(0.0, READY): an accepted Assumption implies no omitted semantics',
          reasons(term[1.0]) == {'C1': ['semantic_assumption']} and reasons(term[0.0]) == {'C1': []}
          and term[0.0].result.status == 'READY')
    kit = p.book("Every Book must have a verified emergency contact.", ("verified", "PROPERTY", None, ()),
                 ("emergency contact", "PROPERTY", None, ()))
    mixed = {level: p.execute(t.composed(Run(kit, ontology=p.EXTRA, grounder=[p.contact_gap("C1.M3"), p.has_property,
                                                                              p.has_property])),
                              review_sensitivity=level) for level in (0.0, 1.0)}
    check('D3. one constraint with both: 1.0 lists both reasons; 0.0 accepts the decision but the omitted mention keeps '
          'its own reason and the run from READY',
          reasons(mixed[1.0]) == {'C1': ['semantic_assumption', 'unrepresented_mention']}
          and reasons(mixed[0.0]) == {'C1': ['unrepresented_mention']} and mixed[0.0].result.status == 'REVIEW_REQUIRED')
    reviews = mixed[1.0].result.details['reviews']
    refs = {x['kind']: [y['ref'] for y in x['sources'] if y['type'] == 'review_reason'] for x in reviews}
    check('D4. deduplication: each Review absorbs exactly its own reason (the omitted mention its reason, the term '
          'its reason), and no reason becomes a Review of its own',
          refs.get('UNREPRESENTED_MENTION') == ['COMPLETION/unrepresented_mention']
          and refs.get('TERM_MAPPING') == ['COMPLETION/semantic_assumption']
          and sorted(x['kind'] for x in reviews) == ['TERM_MAPPING', 'UNREPRESENTED_MENTION'])
    check('D5. both codes classify as DUPLICATE (a structured Review carries them), never OTHER or WARNING',
          classify_reason('COMPLETION', 'unrepresented_mention') == 'DUPLICATE'
          and classify_reason('COMPLETION', 'semantic_assumption') == 'DUPLICATE')
    check('D6. no Assumption, risk or sensitivity leaks into the Turtle through the new reason',
          not any(t.leaks(run) for run in (*mention.values(), *mixed.values())))


def main():
    naming()
    diagnostics()
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
