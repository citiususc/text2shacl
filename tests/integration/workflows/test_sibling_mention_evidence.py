"""Regression coverage for a relation named by another mention of the constraint.

Contract: ``text2shacl.understanding.linking.decision.BEST_EFFORT_EVIDENCE`` gains a third, weakest kind, ``named_by_constraint_mention``.
A best-effort term (R1 and R3, ``require_evidence``) is supported when ANOTHER extracted mention of the same constraint
names it: every content word of one of the term's names (two content words or more) is a word of that mention, and
that mention's head word is one of them ("identifier URL" + sibling mention "received quantity" -> hasReceivedQuantity).
Never: a one-word name, a term the constraint already links actively, the decided target, words that are only in the
constraint text (no mention), a partial name. Order: nomination, then the mention's own name, then this kind.
``ontology_linker.SIBLING_MENTION_EVIDENCE`` (True) is set to False only by ``tests/support/best_effort_neutral.py``.

    python tests/integration/workflows/test_sibling_mention_evidence.py

``TEXT2SHACL_SRC`` (optional) points the imports at another source tree (the mutation runner uses it).
"""
from tests.support.paths import ROOT as TEST_ROOT

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("TEXT2SHACL_SRC") or os.path.join(str(TEST_ROOT), "src"))

from rdflib import Graph  # noqa: E402

from text2shacl.understanding.linking import decision as L# noqa: E402
from text2shacl.ontology.catalog import build_ontology_catalog  # noqa: E402
from text2shacl.understanding.linking.decision import LinkSelectionError, best_effort_evidence, best_effort_link  # noqa: E402
from text2shacl.understanding.linking.result import validate_constraint_linking_result  # noqa: E402

CHECKS = []
EX = "http://example.org/epo#"
ONTOLOGY = f"""@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix ex: <{EX}> .
ex:ReceiptAdviceLine a owl:Class .
ex:Quantity a owl:Class .
ex:Constraint a owl:Class .
ex:hasReceivedQuantity a owl:ObjectProperty .
ex:hasRejectedQuantity a owl:ObjectProperty .
ex:hasQuantity a owl:ObjectProperty .
ex:hasConstraint a owl:ObjectProperty .
ex:hasSubcontractor a owl:ObjectProperty .
ex:foreseesSubcontractor a owl:ObjectProperty .
ex:receivedQuantityReport a owl:ObjectProperty .
"""


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def result_of(cid, text, gap_phrase, *others):
    """``gap_phrase`` no_link PROPERTY; ``others``: (phrase, uri or None, kind) mentions, linked when uri is set."""
    mentions, links, decisions = [], [], []
    for n, (words, uri, kind) in enumerate([(gap_phrase, None, "PROPERTY"), *others], 1):
        start = text.index(words)
        mid = f"{cid}.M{n}"
        outcome = "linked" if uri else "no_link"
        mentions.append({"mention_id": mid, "text": words, "expected_kind": kind, "text_scope": "constraint",
                         "scope_ref": cid, "span": {"start": start, "end": start + len(words)}})
        did = f"D:link:{mid}#1"
        decisions.append({"decision_type": "link", "decision_id": did,
                          "decided_by": {"component": "ontology_linker", "method": "model_selection",
                                         "model_call_ref": None},
                          "evidence_ids": [], "policy_checks": [{"rule_id": "selection_shape", "passed": True}],
                          "rationale": "r", "status": "accepted", "mention_id": mid, "outcome": outcome, "uri": uri,
                          "candidate_uris": [uri] if uri else [],
                          "no_link_reason": None if uri else "no_suitable_candidate"})
        links.append({"link_id": f"L:{mid}#1", "mention_id": mid, "revision": 1, "outcome": outcome, "uri": uri,
                      "entity_types": (["class"] if kind == "CLASS" else ["object_property"]) if uri else [],
                      "decision_id": did, "status": "active", "supersedes": None})
    pairs = sorted(zip(mentions, links, decisions), key=lambda p: p[0]["span"]["start"])
    mentions, links, decisions = map(list, zip(*pairs))
    return {"constraint_id": cid, "mentions": mentions, "links": links, "decisions": decisions, "evidence": []}


class Recorder:
    def __init__(self, uri=None, abstain=False):
        self.uri, self.abstain, self.offered = uri, abstain, []

    def invoke(self, messages):
        data = json.loads(messages[1]["content"])
        self.offered.append([c["uri"] for c in data["candidates"]])
        if self.abstain:
            return json.dumps({"candidate_ref": None, "rationale": "none fits"})
        ref = next((c["ref"] for c in data["candidates"] if c["uri"] == self.uri), data["candidates"][0]["ref"])
        return json.dumps({"candidate_ref": ref, "rationale": "scripted"})


G = Graph().parse(data=ONTOLOGY, format="turtle")
CAT = build_ontology_catalog(G)


def run(result, text, phrase, *, nominated=(), target=None, model=None):
    mid = next(m["mention_id"] for m in result["mentions"] if m["text"] == phrase)
    return best_effort_link(result, scope_text=text, graph=G, role="property", mention_id=mid, phrase=phrase,
                            nominated=list(nominated), target=target, model=model, require_evidence=True)


def refused(fn):
    try:
        fn()
    except LinkSelectionError:
        return True
    return False


TEXT = "The record may include up to one identifier URL for a received quantity, an instance of the Quantity class."


def positive():
    r = result_of("C2", TEXT, "identifier URL", ("received quantity", EX + "Quantity", "CLASS"),
                  ("Quantity class", EX + "Quantity", "CLASS"))
    revised, uri, _ = run(r, TEXT, "identifier URL")
    mid = r["mentions"][0]["mention_id"]
    decision = next(d for d in revised["decisions"] if d["mention_id"] == mid)
    check("epo-32 C2 mechanism: 'identifier URL' + sibling mention 'received quantity' -> hasReceivedQuantity",
          uri == EX + "hasReceivedQuantity")
    check("  ... the decision records the new evidence kind as a policy check (provenance)",
          {"rule_id": "best_effort_evidence:named_by_constraint_mention", "passed": True} in decision["policy_checks"])
    check("  ... the revised linking result is valid", validate_constraint_linking_result(revised, scope_text=TEXT) is not None)
    check("  ... the sibling mention keeps its own link (Quantity, the value class)",
          any(l["uri"] == EX + "Quantity" and l["status"] == "active" for l in revised["links"]))
    check("  ... the kind is the weakest: BEST_EFFORT_EVIDENCE order is nomination, mention name, sibling mention",
          L.BEST_EFFORT_EVIDENCE == ("grounder_nomination", "named_by_mention", "named_by_constraint_mention"))
    check("the word that differs selects the relation: 'received' never admits hasRejectedQuantity",
          best_effort_evidence(CAT, EX + "hasRejectedQuantity", phrase="identifier URL",
                               siblings=["received quantity"]) is None)
    check("best_effort_evidence names the kind for the sibling's full name",
          best_effort_evidence(CAT, EX + "hasReceivedQuantity", phrase="identifier URL",
                               siblings=["received quantity"]) == "named_by_constraint_mention")
    text = "Each line must have at most one actual subcontractor record, through an identifier URL."
    r = result_of("C2", text, "identifier URL", ("actual subcontractor", None, "CLASS"))
    check("a one-word name is never enough (hasSubcontractor from 'actual subcontractor': the sp24 single-word variant "
          "admitted 2 wrong terms)", refused(lambda: run(r, text, "identifier URL")))


def negatives():
    text = "The record may include up to one identifier URL for a quantity."
    r = result_of("C2", text, "identifier URL", ("quantity", EX + "Quantity", "CLASS"))
    check("a partial name is no evidence ('quantity' never admits hasReceivedQuantity or the one-word hasQuantity)",
          refused(lambda: run(r, text, "identifier URL")))
    text = "The record may include up to one identifier URL for a received quantity report."
    r = result_of("C2", text, "identifier URL", ("received quantity report", None, "CLASS"))
    revised, uri, _ = run(r, text, "identifier URL")
    check("the sibling's head must be in the name: 'received quantity report' names receivedQuantityReport, never "
          "hasReceivedQuantity", uri == EX + "receivedQuantityReport")
    r = result_of("C2", TEXT, "identifier URL", ("received quantity", EX + "hasReceivedQuantity", "PROPERTY"))
    check("a term the constraint already links is never re-bound to another mention through a sibling",
          refused(lambda: run(r, TEXT, "identifier URL")))
    r = result_of("C2", TEXT, "identifier URL", ("received quantity", None, "CLASS"))
    check("the decided target is never bound through a sibling mention",
          refused(lambda: run(r, TEXT, "identifier URL",
                              target={"kind": "CLASS", "uri": EX + "hasReceivedQuantity"})))
    r = result_of("C2", TEXT, "identifier URL")
    check("words written only in the constraint text, with no mention, stay no evidence (decision)",
          refused(lambda: run(r, TEXT, "identifier URL")))
    r = result_of("C2", TEXT, "identifier URL", ("received quantity", EX + "Quantity", "CLASS"))
    model = Recorder(EX + "hasReceivedQuantity")
    revised, uri, _ = run(r, TEXT, "identifier URL", nominated=[EX + "hasConstraint"], model=model)
    check("a nomination outranks the sibling kind: both offered, the nomination first",
          model.offered == [[EX + "hasConstraint", EX + "hasReceivedQuantity"]])
    model = Recorder(abstain=True)
    check("  ... and the choice may still abstain: the gap stays open",
          refused(lambda: run(r, TEXT, "identifier URL", nominated=[EX + "hasConstraint"], model=model)))
    saved = L.SIBLING_MENTION_EVIDENCE
    try:
        L.SIBLING_MENTION_EVIDENCE = False
        check("switch off (frozen comparisons): the earlier behaviour, refused",
              refused(lambda: run(r, TEXT, "identifier URL")))
    finally:
        L.SIBLING_MENTION_EVIDENCE = saved
    check("the default (display) path without require_evidence is unchanged by the kind",
          best_effort_evidence(CAT, EX + "hasReceivedQuantity", phrase="identifier URL") is None)


def main():
    positive()
    negatives()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
