"""Target selection reliability.

The suite covers:
- the best-effort ladder's focus order: subject, then inherited frame, then value;
- a self-referential subject ("The buyer must be... a link to the Buyer");
- such a subject leaves the Selector's input unchanged (the frame stays excluded: a documented limitation);
- the vacuity detector (``text2shacl.shacl.vacuity``) on positive and negative structures, with pySHACL behaviour;
- policy /3's VACUOUS_TARGET admissibility.

    python -B tests/unit/understanding/test_target_selection_reliability.py

Deterministic. pySHACL verdicts on sampled graphs are behavioural evidence, not a proof of equivalence.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from pyshacl import validate  # noqa: E402
from rdflib import Graph  # noqa: E402

import tests.support.target_selection as ts  # noqa: E402
from text2shacl.understanding.target_selection.selector import (assumed_target_selection, focus_order, focus_position,  # noqa: E402
                                            target_candidate_ledger)
from text2shacl.shacl.vacuity import vacuous_existence  # noqa: E402
from text2shacl.review.uncertainty_policy import NOT_ASSUMABLE, assess, decide, policy_issue  # noqa: E402

CHECKS = []
EX = ts.EX
PREFIX = f'@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <{EX}> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> . '
ONTOLOGY = PREFIX + """@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
ex:CreditTransfer a owl:Class . ex:Identifier a owl:Class . ex:Agreement a owl:Class . ex:Buyer a owl:Class .
ex:Invoice a owl:Class .
ex:accountId a owl:ObjectProperty ; rdfs:domain ex:CreditTransfer ; rdfs:range ex:Identifier .
ex:buyer a owl:ObjectProperty ; rdfs:domain ex:Agreement ; rdfs:range ex:Buyer .
ex:noteNumber a owl:DatatypeProperty ."""


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def scope(text, uri):
    """The requirement frame's scope link (R.M1), as the Linker decides it once per requirement."""
    return [{"requirement_ref": "R:0000000000000000",
             "mention": {"mention_id": "R.M1", "text": text, "expected_kind": "CLASS", "text_scope": "requirement",
                         "scope_ref": "R", "span": {"start": 16, "end": 16 + len(text)}},
             "link": {"link_id": "L:R.M1#1", "mention_id": "R.M1", "revision": 1, "outcome": "linked", "uri": uri,
                      "entity_types": ["class"], "decision_id": "D:link:R.M1#1", "status": "active",
                      "supersedes": None}}]


def ladder(text, terms, frame=None, frame_uri=None):
    result = ts.linking(text, *terms)
    inherited = {"text": frame} if frame else None
    links = scope(frame, frame_uri) if frame else ()
    selection, strategy, source, _ = assumed_target_selection(result, scope_text=text, graph=graph(),
                                                              inherited_scope=inherited, scope_links=links)
    return (selection.selection["target"]["uri"] if selection is not None else None), strategy, result, inherited, links


def graph():
    return Graph().parse(data=ONTOLOGY, format='turtle')


def focus():
    cls = ["class"]
    value_text = "The payment account identifier must be provided as a link to an Identifier record."
    uri, strategy, *_ = ladder(value_text, [ts.term("payment account identifier", "PROPERTY", EX + "accountId",
                                                    ["object_property"]),
                                            ts.term("Identifier record", "CLASS", EX + "Identifier", cls)],
                               frame="Credit Transfer", frame_uri=EX + "CreditTransfer")
    check('T1. a class named only in the value position ("... a link to an Identifier record") is not the focus: the '
          'requirement\'s frame is', uri == EX + "CreditTransfer" and strategy == "T1")
    subject_text = "Each Buyer must have a name."
    uri, *_ = ladder(subject_text, [ts.term("Buyer", "CLASS", EX + "Buyer", cls)], frame="Agreement",
                     frame_uri=EX + "Agreement")
    check('T2. a class in the subject position stays the focus over the frame ("Each Buyer must ...")',
          uri == EX + "Buyer")
    self_text = "The buyer must be represented by an identifier URL linking directly to the Buyer."
    uri, _, result, inherited, links = ladder(self_text, [ts.term("buyer", "CLASS", EX + "Buyer", cls),
                                                          ts.term("Buyer", "CLASS", EX + "Buyer", cls)],
                                              frame="Agreement", frame_uri=EX + "Agreement")
    views, ledger = target_candidate_ledger(result, scope_text=self_text, inherited_scope=inherited, scope_links=links)
    # Deliberate contract change (2026-11-27):
    # this check pinned the known limitation (the frame excluded by the override); after the real-model A/B the
    # self-referential subject no longer overrides the frame, which the Selector is now offered beside it.
    check('T3. a self-referential subject ("The buyer must be ... linking to the Buyer") does not override the frame: '
          'the frame is offered (no local_subject_override) and the ladder takes it before the value-position class',
          uri == EX + "Agreement" and [v.origin for v in views].count("inherited_scope") == 1
          and [e.get("reason") for e in ledger if e.get("origin") == "inherited_scope"] == [None]
          and all(focus_position(v, self_text, views) == "VALUE" for v in views if v.origin != "inherited_scope"))
    override_text = "Each Buyer must have a name."
    result = ts.linking(override_text, ts.term("Buyer", "CLASS", EX + "Buyer", cls))
    views, ledger = target_candidate_ledger(result, scope_text=override_text, inherited_scope={"text": "Agreement"},
                                            scope_links=scope("Agreement", EX + "Agreement"))
    check('T4. the documented override is kept: a new subject ("Each Buyer must ...") still excludes the frame',
          [e.get("reason") for e in ledger if e.get("origin") == "inherited_scope"] == ["local_subject_override"])
    # review (F1): the mixed case, previously asserted only by the retired target A/B frame suite. Only
    # a subject that is ALSO a value is no override; an independent subject beside it still excludes the frame.
    mixed_text = "Each Loan and buyer must link to the Buyer."
    result = ts.linking(mixed_text, ts.term("Loan", "CLASS", EX + "Loan", cls), ts.term("buyer", "CLASS", EX + "Buyer", cls),
                        ts.term("Buyer", "CLASS", EX + "Buyer", cls))
    views, ledger = target_candidate_ledger(result, scope_text=mixed_text, inherited_scope={"text": "Agreement"},
                                            scope_links=scope("Agreement", EX + "Agreement"))
    check('T4b. an independent subject beside a self-referential one ("Each Loan and buyer must link to the Buyer") '
          'still overrides: the frame is excluded and not offered',
          [e.get("reason") for e in ledger if e.get("origin") == "inherited_scope"] == ["local_subject_override"]
          and all(v.origin != "inherited_scope" for v in views))
    no_frame = "The identifier must be a link to an Identifier record."
    uri, strategy, *_ = ladder(no_frame, [ts.term("identifier", "PROPERTY", EX + "accountId", ["object_property"]),
                                          ts.term("Identifier record", "CLASS", EX + "Identifier", cls)])
    check('T5. a value-position class with no frame defers to the declared domain of the linked property (T2)',
          uri == EX + "CreditTransfer" and strategy == "T2")
    bare = "It must be a link to an Identifier record."
    uri, strategy, *_ = ladder(bare, [ts.term("Identifier record", "CLASS", EX + "Identifier", cls)])
    check('T6. a value-position class with no frame and no declared domain is still the best effort (T1): no target '
          'is invented', uri == EX + "Identifier" and strategy == "T1")
    result = ts.linking(value_text, ts.term("payment account identifier", "PROPERTY", EX + "accountId",
                                            ["object_property"]),
                        ts.term("Identifier record", "CLASS", EX + "Identifier", cls))
    views, _ = target_candidate_ledger(result, scope_text=value_text, inherited_scope={"text": "Credit Transfer"},
                                       scope_links=scope("Credit Transfer", EX + "CreditTransfer"))
    check('T7. focus positions and order are deterministic code: VALUE, INHERITED_SCOPE; ordered frame first',
          [focus_position(v, value_text, views) for v in views] == ["VALUE", "INHERITED_SCOPE"]
          and [v.uri for v in focus_order(views, value_text)] == [EX + "CreditTransfer", EX + "Identifier"]
          and focus_order(views, value_text) == focus_order(views, value_text))
    selection, strategy, source, _ = assumed_target_selection(
        result, scope_text=value_text, graph=graph(), inherited_scope={"text": "Credit Transfer"},
        scope_links=scope("Credit Transfer", EX + "CreditTransfer"))
    check('T8. the current deterministic focus order chooses the frame',
          selection.selection["target"]["uri"] == EX + "CreditTransfer")
    try:
        assumed_target_selection(result, best_ref=views[0].target_ref)
        retired_refused = False
    except TypeError:
        retired_refused = True
    check('T8b. the retired model preference best_ref is refused', retired_refused)



VACUOUS = PREFIX + """ex:S a sh:NodeShape ; sh:targetSubjectsOf ex:noteNumber ;
    sh:property [ sh:path ex:noteNumber ; sh:minCount 1 ; sh:maxCount 1 ; sh:datatype xsd:string ] ."""
FIXED = VACUOUS.replace("sh:targetSubjectsOf ex:noteNumber", "sh:targetClass ex:Invoice")


def shapes(text):
    return Graph().parse(data=text, format='turtle')


def vacuity():
    check('V1. targetSubjectsOf P with P required (minCount 1) is vacuous existence',
          [(f["property"], f["target"]) for f in vacuous_existence(shapes(VACUOUS))] == [(EX + "noteNumber",
                                                                                         "targetSubjectsOf")])
    negatives = {
        'a value-only constraint (pattern, maxCount)': VACUOUS.replace("sh:minCount 1 ;", ""),
        'another path': VACUOUS.replace("sh:path ex:noteNumber", "sh:path ex:other"),
        'an additional class target': VACUOUS.replace("sh:targetSubjectsOf ex:noteNumber",
                                                      "sh:targetSubjectsOf ex:noteNumber ; sh:targetClass ex:Invoice"),
        'two different subjectsOf properties': VACUOUS.replace("sh:targetSubjectsOf ex:noteNumber",
                                                               "sh:targetSubjectsOf ex:noteNumber, ex:other"),
        'a disjunction': PREFIX + """ex:S a sh:NodeShape ; sh:targetSubjectsOf ex:noteNumber ;
            sh:or ( [ sh:path ex:noteNumber ; sh:minCount 1 ] [ sh:path ex:other ; sh:minCount 1 ] ) .""",
        'a negation': PREFIX + """ex:S a sh:NodeShape ; sh:targetSubjectsOf ex:noteNumber ;
            sh:not [ sh:path ex:noteNumber ; sh:minCount 1 ] .""",
        'a qualified count': PREFIX + """ex:S a sh:NodeShape ; sh:targetSubjectsOf ex:noteNumber ;
            sh:property [ sh:path ex:noteNumber ; sh:qualifiedValueShape [ sh:datatype xsd:string ] ;
                          sh:qualifiedMinCount 1 ] .""",
        'a class target': FIXED,
    }
    check('V2. not vacuous: ' + ', '.join(negatives), all(not vacuous_existence(shapes(t)) for t in negatives.values()))
    nested = {
        'a top-level sh:and member': PREFIX + """ex:S a sh:NodeShape ; sh:targetSubjectsOf ex:noteNumber ;
            sh:and ( [ sh:path ex:noteNumber ; sh:minCount 1 ] ) .""",
        'a shape reached by sh:node': PREFIX + """ex:S a sh:NodeShape ; sh:targetSubjectsOf ex:noteNumber ; sh:node ex:N .
            ex:N sh:property [ sh:path ex:noteNumber ; sh:minCount 2 ] .""",
        'the inverse mirror (targetObjectsOf, inversePath)': PREFIX + """ex:S a sh:NodeShape ; sh:targetObjectsOf ex:noteNumber ;
            sh:property [ sh:path [ sh:inversePath ex:noteNumber ] ; sh:minCount 1 ] .""",
    }
    check('V3. vacuous through conjunctive same-focus structure: ' + ', '.join(nested),
          all(len(vacuous_existence(shapes(t))) == 1 for t in nested.values()))
    missing = Graph().parse(data=PREFIX + "ex:i a ex:Invoice .", format='turtle')
    present = Graph().parse(data=PREFIX + 'ex:i a ex:Invoice ; ex:noteNumber "N1" .', format='turtle')
    verdict = {name: (validate(data, shacl_graph=shapes(text))[0]) for name, text, data in (
        ('vacuous_missing', VACUOUS, missing), ('fixed_missing', FIXED, missing),
        ('vacuous_present', VACUOUS, present), ('fixed_present', FIXED, present))}
    check('V4. pySHACL: the vacuous shape accepts an Invoice missing the mandatory value (it never selects it); the '
          'class-targeted shape rejects it; both accept the conforming Invoice',
          verdict == {'vacuous_missing': True, 'fixed_missing': False, 'vacuous_present': True, 'fixed_present': True})
    value_class = PREFIX + "ex:S a sh:NodeShape ; sh:targetClass ex:Identifier ; sh:nodeKind sh:IRI ."
    focus_class = PREFIX + """ex:S a sh:NodeShape ; sh:targetClass ex:CreditTransfer ;
        sh:property [ sh:path ex:accountId ; sh:nodeKind sh:IRI ] ."""
    data = Graph().parse(data=PREFIX + 'ex:t a ex:CreditTransfer ; ex:accountId "not-an-iri" .', format='turtle')
    check('V5. pySHACL: constraining the value\'s class (every Identifier must be an IRI) misses a transfer whose '
          'identifier is a literal; constraining the focus (the transfer\'s accountId) rejects it',
          validate(data, shacl_graph=shapes(value_class))[0] is True
          and validate(data, shacl_graph=shapes(focus_class))[0] is False)


def policy():
    review = {'constraint_id': 'C1', 'kind': 'TARGET_SELECTION', 'source_kind': 'ASSUMPTION', 'assumption_ids': [],
              'materiality': {'contribution': 'APPROVED_ARTIFACT'}, 'anchors': [],
              'params': {'target': {'kind': 'SUBJECTS_OF', 'iri': EX + 'noteNumber'}, 'strategy': 'T3',
                         'source': 'AUTOMATIC_FALLBACK'}}
    vacuous = policy_issue(review, bases={}, linking=None, graphs={'C1': shapes(VACUOUS)})
    fine = policy_issue(review, bases={}, linking=None, graphs={'C1': shapes(VACUOUS.replace("sh:minCount 1 ;", ""))})
    check('P1. policy /3: a target whose own targets make the required value vacuous is never assumable '
          '(VACUOUS_TARGET), a Review even at sensitivity 0.0',
          vacuous['vacuous_existence'] == 1 and decide(vacuous, 0.0)['outcome'] == 'REVIEW'
          and decide(vacuous, 0.0)['not_assumable'] == 'VACUOUS_TARGET' and 'VACUOUS_TARGET' in NOT_ASSUMABLE)
    check('P2. targetSubjectsOf is not prohibited: a value-only T3 target stays assumable at its usual risk',
          fine['vacuous_existence'] == 0 and assess(fine)['assumable'] and decide(fine, 0.0)['outcome'] == 'ASSUMPTION')
    check('P3. only targets read it: a TERM issue carries no vacuous_existence',
          'vacuous_existence' not in policy_issue({**review, 'kind': 'TERM_MAPPING', 'params': {
              'selected_term': {'iri': EX + 'noteNumber'}, 'role': 'property', 'selection_basis': 'BEST_EFFORT',
              'source': 'MODEL_INFERENCE'}}, bases={}, linking=None, graphs={'C1': shapes(VACUOUS)}))


def main():
    focus()
    vacuity()
    policy()
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
