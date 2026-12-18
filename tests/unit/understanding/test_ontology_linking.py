"""The entity-linking contracts (``text2shacl.understanding.linking.contracts``): mentions, configured terms, candidates,
decisions, links, target selection, revision requests — local invariants only (no store, no agent).

    python tests/unit/understanding/test_ontology_linking.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.understanding.ontology_contracts import ContractViolation  # noqa: E402
from text2shacl.understanding.linking.contracts import (  # noqa: E402
    TARGET_KINDS,
    link_id,
    parse_link_id,
    validate_candidate_set,
    validate_configured_term,
    validate_entity_link,
    validate_link_decision,
    validate_link_revision_request,
    validate_mention,
    validate_target_decision,
    validate_target_selection,
)

CHECKS = []
EX = "http://example.org/"
REQUIREMENT = "Every chemical mixture must have exactly one id."
CONSTRAINT = "A chemical mixture has exactly one id."


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def rejected(function, *fragments):
    try:
        function()
    except ContractViolation as exc:
        return str(exc) if all(f in str(exc) for f in fragments) else None
    return None


def mention(mention_id="C1.M2", text="id", start=35, end=37, scope="constraint", ref="C1", kind="PROPERTY"):
    return {"mention_id": mention_id, "text": text, "expected_kind": kind, "text_scope": scope, "scope_ref": ref,
            "span": {"start": start, "end": end}}


def decided(method="model_selection"):
    return {"component": "ontology_linker", "method": method, "model_call_ref": None}


def link(revision=1, outcome="linked", uri=EX + "id", status="active", supersedes=None, types=("datatype_property",)):
    return {"link_id": f"L:C1.M2#{revision}", "mention_id": "C1.M2", "revision": revision, "outcome": outcome,
            "uri": uri, "entity_types": list(types), "decision_id": f"D:link:C1.M2#{revision}", "status": status,
            "supersedes": supersedes}


def main():
    mention_checks()
    configured_checks()
    candidate_checks()
    decision_checks()
    link_checks()
    target_checks()
    revision_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def mention_checks():
    check("mention: a constraint mention C1.M2 over the constraint text", validate_mention(mention(), CONSTRAINT))
    check("mention: a requirement mention R.M1 over the whole requirement",
          validate_mention(mention("R.M1", "chemical mixture", 6, 22, "requirement", "R", "CLASS"), REQUIREMENT))
    check("mention: the span must be the exact text",
          rejected(lambda: validate_mention(mention(start=34, end=36), CONSTRAINT), "span"))
    check("mention: an id of the wrong scope is refused (R.M1 as a constraint mention, C1.M1 as a requirement one)",
          rejected(lambda: validate_mention(mention("R.M1"), CONSTRAINT), "mention_id")
          and rejected(lambda: validate_mention(mention(scope="requirement", ref="R"), REQUIREMENT), "mention_id"))
    check("mention: scope_ref must be the mention's constraint",
          rejected(lambda: validate_mention(mention(ref="C2"), CONSTRAINT), "scope_ref"))
    check("mention: .T/.P configured pseudo-mentions are not mentions",
          rejected(lambda: validate_mention(mention("C1.T"), CONSTRAINT), "mention_id"))
    check("mention: the span is mandatory (no null)",
          rejected(lambda: validate_mention({**mention(), "span": None}, CONSTRAINT), "span"))
    check("mention: INDIVIDUAL is a kind; an unknown kind is refused",
          validate_mention(mention(kind="INDIVIDUAL"), CONSTRAINT)
          and rejected(lambda: validate_mention(mention(kind="ENTITY"), CONSTRAINT), "expected_kind"))


def configured_checks():
    base = {"role": "target", "uri": EX + "Book", "scope": {"type": "constraint", "constraint_id": "C1"},
            "config_path": "target.iri", "evidence_id": "ev:run-1:4"}
    check("configured term: constraint scope", validate_configured_term(base))
    check("configured term: requirement scope (no constraint id)",
          validate_configured_term({**base, "scope": {"type": "requirement"}}))
    check("configured term: a constraint scope without its constraint id is refused",
          rejected(lambda: validate_configured_term({**base, "scope": {"type": "constraint"}}), "constraint_id"))
    check("configured term: a requirement scope with a constraint id is refused",
          rejected(lambda: validate_configured_term({**base, "scope": {"type": "requirement", "constraint_id": "C1"}}),
                   "unknown field"))
    check("configured term: an invalid role is refused",
          rejected(lambda: validate_configured_term({**base, "role": "focus"}), "role"))
    check("configured term: an empty URI is refused",
          rejected(lambda: validate_configured_term({**base, "uri": ""}), "uri"))


def candidate_checks():
    candidate = {"mention_id": "C1.M2", "uri": EX + "id", "entity_types": ["datatype_property"],
                 "display": {"qname": "ex:id", "label": None},
                 "retrieval_evidence": [{"method": "exact", "score": 1.0, "matched_text": "id",
                                         "matched_source": "derived_name", "evidence_id": "ev:run-1:7",
                                         "method_version": "exact:1"},
                                        {"method": "semantic", "score": 0.91, "matched_text": None,
                                         "matched_source": None, "evidence_id": None, "method_version": "sem:1"}]}
    ran = [{"method": "exact", "truncated": False}, {"method": "semantic", "truncated": True, "omitted": 3},
           {"method": "lexical", "truncated": False}]
    check("candidates: one candidate found by two methods; lexical ran and found nothing",
          validate_candidate_set({"mention_id": "C1.M2", "methods_run": ran, "candidates": [candidate]}))
    check("candidates: a method that did not run cannot have found a candidate",
          rejected(lambda: validate_candidate_set({"mention_id": "C1.M2", "methods_run": ran[:1],
                                                   "candidates": [candidate]}), "did not run"))
    check("candidates: a candidate of another mention is refused",
          rejected(lambda: validate_candidate_set({"mention_id": "C1.M1", "methods_run": ran,
                                                   "candidates": [candidate]}), "not C1.M1"))
    check("candidates: a candidate needs at least one retrieval signal",
          rejected(lambda: validate_candidate_set({"mention_id": "C1.M2", "methods_run": ran,
                                                   "candidates": [{**candidate, "retrieval_evidence": []}]}),
                   "at least one method"))


def decision_checks():
    base = {"decision_type": "link", "decision_id": "D:link:C1.M2#1", "decided_by": decided(),
            "evidence_ids": ["ev:run-1:5", "ev:run-1:7"], "policy_checks": [{"rule_id": "link.v1", "passed": True}],
            "rationale": None, "status": "accepted", "mention_id": "C1.M2", "outcome": "linked", "uri": EX + "id",
            "candidate_uris": [EX + "id", EX + "identifier"], "no_link_reason": None}
    check("link decision: linked to one of its candidates", validate_link_decision(base))
    check("link decision: a linked URI outside the candidates is refused",
          rejected(lambda: validate_link_decision({**base, "uri": EX + "other"}), "candidates"))
    check("link decision: no_link has a reason and no URI",
          validate_link_decision({**base, "outcome": "no_link", "uri": None, "no_link_reason": "not_an_ontology_term"})
          and rejected(lambda: validate_link_decision({**base, "outcome": "no_link", "uri": None}), "no_link_reason"))
    check("link decision: typed, not a generic outcome dict (an unknown field is refused)",
          rejected(lambda: validate_link_decision({**base, "outcome_data": {}}), "unknown field"))
    check("link decision: the deciding method is closed",
          rejected(lambda: validate_link_decision({**base, "decided_by": decided("llm")}), "method"))
    target = {"decision_type": "target", "decision_id": "D:target:C1#1", "decided_by": decided("model_selection"),
              "evidence_ids": [], "policy_checks": [], "rationale": "the mixture", "status": "accepted",
              "constraint_id": "C1", "target_uri": EX + "Mixture", "target_kind": "CLASS",
              "from_link_ids": ["L:R.M1#1"], "from_configured": False}
    check("target decision: from a link (here a requirement-scope one)", validate_target_decision(target))
    check("target decision: exactly one source (links or configuration)",
          rejected(lambda: validate_target_decision({**target, "from_configured": True}), "exactly one")
          and rejected(lambda: validate_target_decision({**target, "from_link_ids": []}), "exactly one"))


def link_checks():
    check("link: linked with a URI", validate_entity_link(link()))
    check("link: linked without a URI is refused", rejected(lambda: validate_entity_link(link(uri=None)), "uri"))
    check("link: no_link without a URI (and no types)",
          validate_entity_link(link(outcome="no_link", uri=None, types=())))
    check("link: no_link with a URI is refused",
          rejected(lambda: validate_entity_link(link(outcome="no_link", types=())), "no URI"))
    check("link: revision < 1 is refused", rejected(lambda: validate_entity_link(link(revision=0)), "revision"))
    check("link: link_id is L:<mention_id>#<revision>",
          link_id("C1.M2", 2) == "L:C1.M2#2" and parse_link_id("L:R.M1#3") == ("R.M1", 3)
          and rejected(lambda: validate_entity_link({**link(), "link_id": "L:C1.M2#2"}), "link_id"))
    check("link: a revision supersedes an earlier revision of the same mention",
          validate_entity_link(link(revision=2, supersedes="L:C1.M2#1"))
          and rejected(lambda: validate_entity_link(link(revision=2, supersedes="L:C1.M3#1")), "supersedes")
          and rejected(lambda: validate_entity_link(link(revision=2, supersedes="L:C1.M2#2")), "supersedes"))


def target_checks():
    links = {"L:C1.M1#1": {**link(), "link_id": "L:C1.M1#1", "mention_id": "C1.M1", "uri": EX + "Mixture",
                           "entity_types": ["class"]}}
    by_link = {"constraint_id": "C1", "target": {"kind": "CLASS", "uri": EX + "Mixture"}, "source": "link",
               "link_ids": ["L:C1.M1#1"], "configured_term": None, "decision_id": "D:target:C1#1",
               "none_reason": None}
    check("target selection: source link, coherent with an active link to the target",
          validate_target_selection(by_link, links=links))
    check("target selection: a link to another URI is refused",
          rejected(lambda: validate_target_selection({**by_link, "target": {"kind": "CLASS", "uri": EX + "Book"}},
                                                     links=links), "not an active link"))
    configured = {"ev:run-1:4": {"role": "target", "uri": EX + "Book", "scope": {"type": "requirement"},
                                 "config_path": "target.iri", "evidence_id": "ev:run-1:4"}}
    by_config = {**by_link, "target": {"kind": "CLASS", "uri": EX + "Book"}, "source": "configured", "link_ids": [],
                 "configured_term": "ev:run-1:4"}
    check("target selection: source configured, coherent with the configured target",
          validate_target_selection(by_config, configured=configured))
    check("target selection: no target (none_reason, no source)",
          validate_target_selection({**by_link, "target": None, "source": None, "link_ids": [],
                                     "none_reason": "no linked class"}))
    check("target selection: there is no ontology_evidence source",
          rejected(lambda: validate_target_selection({**by_link, "source": "ontology_evidence"}), "source"))
    check("target selection: source link without link ids is refused",
          rejected(lambda: validate_target_selection({**by_link, "link_ids": []}), "link ids"))
    check("target kinds equal the multi-agent state's (this module cannot import state.py)", TARGET_KINDS == (
        "CLASS", "NODE", "SUBJECTS_OF", "OBJECTS_OF") and _state_target_kinds() == TARGET_KINDS)


def revision_checks():
    base = {"revision_request_id": "RR:run-1:1", "requested_by": "semantic_grounder", "constraint_id": "C1",
            "kind": "missing_entity", "link_id": None, "mention_id": None, "needed_role": "property",
            "evidence_ids": ["ev:run-1:9"], "detail": "needs the property holding the age"}
    check("revision request: a missing entity without any mention (no fictitious mention)",
          validate_link_revision_request(base))
    check("revision request: incorrect_link names the questioned link",
          validate_link_revision_request({**base, "kind": "incorrect_link", "link_id": "L:C1.M2#1"})
          and rejected(lambda: validate_link_revision_request({**base, "kind": "incorrect_link"}), "link_id"))
    check("revision request: missing_entity questions no link",
          rejected(lambda: validate_link_revision_request({**base, "link_id": "L:C1.M2#1"}), "questions no link"))


def _state_target_kinds():
    """state.TARGET_KINDS, read from the source (importing state.py would import the multi-agent package)."""
    import ast

    source = open(os.path.join(str(TEST_ROOT), "src", "text2shacl", "workflows/state.py"), encoding="utf-8").read()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "TARGET_KINDS" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    return None


if __name__ == "__main__":
    sys.exit(main())
