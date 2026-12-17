"""The follow-up mutations (NO_CONSTRAINT product semantics, CLOSED link dependencies): each reintroduces one
regression at one production point; ``test_grounder_contract_followup`` must catch it.

    MUTATIONS = [(name, groups, [patch_factory,...]),...]

Test-side only: production never reads this module. Every patch is undone on exit.
"""

from unittest import mock

import text2shacl.understanding.grounding.grounder as grounder
from text2shacl.workflows.full import workflow as system_module
from text2shacl.composition import integrator as integrator_module
from text2shacl.composition import review_records as review_module
from text2shacl.workflows.full.workflow import FullWorkflow as System

ORIGINAL_CAN_EMIT = system_module.can_emit
ORIGINAL_UNDRAFTED = system_module._undrafted
ORIGINAL_OUTCOME = integrator_module._Constraint.outcome
ORIGINAL_AUDIT = system_module.completion_audit
ORIGINAL_EVIDENCE = system_module.requirement_property_evidence
ORIGINAL_DEPENDENTS = system_module._link_dependents
ORIGINAL_LINK_CHANGED = System._link_changed
ORIGINAL_MEANING = grounder._Reader.meaning
ORIGINAL_HEADER = review_module.header


def attr(target, name, value):
    return lambda: mock.patch.object(target, name, value)


def _inert(state):
    return {g["constraint_id"] for g in state.get("semantic_groundings") or [] if g["status"] == "NO_CONSTRAINT"}


def _can_emit_needs_expected(integration, *args, **kwargs):
    report = (integration or {}).get("report") or {}
    return bool(report.get("expected_constraint_ids")) and ORIGINAL_CAN_EMIT(integration, *args, **kwargs)


def _undrafted_with_inert(state):
    found = ORIGINAL_UNDRAFTED(state)
    known = {cid for cid, _ in found}
    return found + [(cid, {"stage": "GROUNDING", "reason_code": "no_artifact", "detail": None})
                    for cid in sorted(_inert(state) - known)]


def _inert_as_missing(self):
    status, reason = ORIGINAL_OUTCOME(self)
    return ("NO_ARTIFACT", "not_processed") if status == "NO_CONSTRAINT" else (status, reason)


def _review_for_inert(state):
    return bool(_inert(state))


def _failure_as_nothing(state):
    return [{**c, "status": "NO_CONSTRAINT"} if c["status"] not in ("CONTRIBUTED",) else c
            for c in ORIGINAL_AUDIT(state)]


def _evidence_with_no_links(constraint_id, **kwargs):
    found = ORIGINAL_EVIDENCE(constraint_id, **kwargs)
    held = {e["link_id"] for e in found}
    by_id = {c["constraint_id"]: c for c in kwargs["constraints"]}
    from text2shacl.understanding.linking.result import requirement_ref
    own = by_id[constraint_id]
    for result in kwargs["linking_results"]:
        for link in result.get("links") or []:
            if link["outcome"] == "no_link" and result["constraint_id"] != constraint_id \
                    and link["link_id"] not in held and link.get("supersedes"):
                found.append({"property_iri": "http://example.org/mass", "constraint_id": result["constraint_id"],
                              "link_id": link["link_id"], "mention_id": link["mention_id"],
                              "requirement_ref": requirement_ref(own["source_requirement"])})
    return found


def _all_dependents(before, after, cid):
    inputs = system_module._by_id(before, "constraint_grounding_inputs")
    return [other for other in system_module._order(before) if other != cid and other in inputs]


def _evidence_any_requirement(constraint_id, **kwargs):
    constraints = [{**c, "source_requirement": kwargs["constraints"][0]["source_requirement"]}
                   for c in kwargs["constraints"]]
    return ORIGINAL_EVIDENCE(constraint_id, **{**kwargs, "constraints": constraints})


def _evidence_any_target(constraint_id, **kwargs):
    selections = [{**s, "selection": {**s["selection"], "target": kwargs["target"]}}
                  for s in kwargs["target_selections"]]
    return ORIGINAL_EVIDENCE(constraint_id, **{**kwargs, "target_selections": selections})


def _first_dependent_only(before, after, cid):
    return ORIGINAL_DEPENDENTS(before, after, cid)[:1]


def _same_uri_not_followed(self, state, cid, revised, **kwargs):
    before = system_module._by_id(state, "ontology_linking_results")[cid]
    known = {link["link_id"] for link in before["links"]}
    new = next(link for link in revised["links"] if link["link_id"] not in known)
    previous = next((link for link in before["links"] if link["mention_id"] == new["mention_id"]), None)
    if previous is not None and previous["uri"] == new["uri"]:
        with mock.patch.object(system_module, "_link_dependents", lambda *a: []):
            return ORIGINAL_LINK_CHANGED(self, state, cid, revised, **kwargs)
    return ORIGINAL_LINK_CHANGED(self, state, cid, revised, **kwargs)


def _superseded_only(before, after, cid):
    held = {link["link_id"] for link in system_module._by_id(after, "ontology_linking_results")[cid]["links"]}
    gone = {link["link_id"] for link in system_module._by_id(before, "ontology_linking_results")[cid]["links"]} - held
    inputs = system_module._by_id(before, "constraint_grounding_inputs")
    return [d for d in ORIGINAL_DEPENDENTS(before, after, cid)
            if {e["link_id"] for e in inputs[d].get("requirement_properties") or ()} & gone]


ORIGINAL_ANNOTATED = system_module.annotated_turtle


def _no_empty_review(blocks, head, prefixes):
    if not blocks and any("REVIEW_REQUIRED" in line for line in head):
        raise RuntimeError("no empty review document")
    return ORIGINAL_ANNOTATED(blocks, head, prefixes)


def _meaning_without_link_provenance(self, expression):
    meaning = ORIGINAL_MEANING(self, expression)
    meaning["provenance"].pop("requirement_properties", None)
    return meaning


def _log_without_dependents(self, state, cid, revised, **kwargs):
    update = ORIGINAL_LINK_CHANGED(self, state, cid, revised, **kwargs)
    update["link_revision_log"][-1].pop("dependents", None)
    return update


def _header_without_listing(status, items, document_reasons=(), label="constraints"):
    return ORIGINAL_HEADER(status, [i for i in items if i["status"] != "NO_CONSTRAINT"], document_reasons, label)


MUTATIONS = [
    ("1 all NO_CONSTRAINT -> FAILED (an empty expectation never emits)", "A",
     [attr(system_module, "can_emit", _can_emit_needs_expected)]),
    ("2 NO_CONSTRAINT triggers the HITL draft fallback", "A",
     [attr(system_module, "_undrafted", _undrafted_with_inert)]),
    ("3 a mixed run loses its valid result (NO_CONSTRAINT expected to contribute)", "A",
     [attr(integrator_module._Constraint, "outcome", _inert_as_missing)]),
    ("4 NO_CONSTRAINT makes the run need review without any uncertainty", "A",
     [attr(system_module, "_completion_review_required", _review_for_inert)]),
    ("5 a genuine failure is covered as nothing to enforce", "A",
     [attr(system_module, "completion_audit", _failure_as_nothing)]),
    ("6 a superseded supporting link leaves the CLOSED grounding standing", "B",
     [attr(system_module, "_link_dependents", lambda before, after, cid: [])]),
    ("7 a link turned no_link leaves its property in the rebuilt inventory", "B",
     [attr(system_module, "requirement_property_evidence", _evidence_with_no_links)]),
    ("8 an unrelated link change invalidates the CLOSED grounding", "B",
     [attr(system_module, "_link_dependents", _all_dependents)]),
    ("9 another requirement's link is CLOSED evidence (and invalidates it)", "B",
     [attr(system_module, "requirement_property_evidence", _evidence_any_requirement)]),
    ("10 a sibling on another target is CLOSED evidence (and invalidates it)", "B",
     [attr(system_module, "requirement_property_evidence", _evidence_any_target)]),
    ("11 only one of several CLOSED dependents is invalidated", "B",
     [attr(system_module, "_link_dependents", _first_dependent_only)]),
    ("12 the supporting-link provenance is dropped from the CLOSED meaning", "B",
     [attr(grounder._Reader, "meaning", _meaning_without_link_provenance)]),
    ("13 a same-URI revision keeps the grounding on the old link id", "B",
     [attr(System, "_link_changed", _same_uri_not_followed)]),
    # architecture-specific
    ("14 the revision record hides the dependents it invalidated", "B",
     [attr(System, "_link_changed", _log_without_dependents)]),
    ("15 the document hides the NO_CONSTRAINT provenance (header listing dropped)", "A",
     [attr(system_module, "header", _header_without_listing)]),
    ("16 the post-grounding check accepts an inventory property without a supporting link", "B",
     [attr(grounder, "unauthorized_terms", lambda meaning, gi: [])]),
    ("17 a sibling property added after grounding leaves the CLOSED grounding standing (only superseded links count)",
     "B", [attr(system_module, "_link_dependents", _superseded_only)]),
    ("18 an all-NO_CONSTRAINT run with an independent uncertainty is FAILED (no empty review document)", "A",
     [attr(system_module, "annotated_turtle", _no_empty_review)]),
]
