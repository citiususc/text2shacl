"""LinkRevision eligibility: a revision runs only with concrete, link-specific new evidence, the same question is
never asked twice, and what a revision did or declined is on the record. Scripted models only; no network or inference.


    python tests/unit/understanding/test_link_revision_eligibility.py
"""

import copy
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.integration.batches.test_link_revision_batch as b  # noqa: E402
import tests.integration.workflows.test_link_revision_orchestration as o  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402

from rdflib import Graph  # noqa: E402

import text2shacl.workflows.full.workflow as system_module  # noqa: E402
import text2shacl.understanding.linking.runner as runners  # noqa: E402
from text2shacl.understanding.linking.decision import LinkSelectionError, _completion_revision  # noqa: E402
from text2shacl.understanding.linking.result import ConstraintLinkingInput  # noqa: E402
from text2shacl.understanding.ontology_contracts import ContractViolation  # noqa: E402

CHECKS = []
EX = "http://example.org/"
SCOPE = "Every book has an author and a codex."
REF = {"snapshot_id": "snapshot", "filename": "test.ttl", "format": "turtle"}
# "author" names a class and two properties; "review" names only a class; "creator" is a property no mention names.
TTL = '''@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
ex:Book a owl:Class ; rdfs:label "book" .
ex:Author a owl:Class ; rdfs:label "author" .
ex:Codex a owl:Class ; rdfs:label "codex" .
ex:author a owl:ObjectProperty ; rdfs:label "author" .
ex:writer a owl:ObjectProperty ; skos:altLabel "author" .
ex:creator a owl:ObjectProperty ; rdfs:label "creator" .
'''


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def payload(messages):
    return json.loads(messages[-1]["content"].split("INPUT\n", 1)[1])


class Mentions:
    def __init__(self, text, kind):
        self.text, self.kind = text, kind

    def invoke(self, messages):
        scope = payload(messages)["scope_text"]
        start = scope.index(self.text)
        return json.dumps({"mentions": [{"text": self.text, "start": start, "end": start + len(self.text),
                                        "expected_kind": self.kind}]})


class Model:
    """Answers each decision with ``uri`` (None: no_link) and records every call."""

    def __init__(self, uri=None):
        self.uri, self.calls = uri, []

    def invoke(self, messages):
        self.calls.append(copy.deepcopy(messages))
        data = payload(messages)
        ref = next((c["candidate_ref"] for c in data["candidates"] if c["uri"] == self.uri), None)
        return json.dumps({"outcome": "linked" if ref else "no_link", "candidate_ref": ref,
                           "no_link_reason": None if ref else "no_suitable_candidate", "rationale": "Scripted decision."})


def runner(model=None, *, text="author", kind="PROPERTY"):
    return runners.build_constraint_linking_runner(
        Graph().parse(data=TTL, format="turtle"), execution_id="run", ontology_ref=REF,
        mention_model=Mentions(text, kind), linker_model=model or Model(),
        retrieval=runners.RetrievalPolicy(None, 1.0, None, 1.0), ontology_context=False)


def first_pass(uri, *, text="author", kind="PROPERTY"):
    """A constraint's first-pass linking of one mention, the model choosing ``uri``."""
    return runner(Model(uri), text=text, kind=kind)(ConstraintLinkingInput("C1", SCOPE))


def request(result, **updates):
    link, mention = result["links"][0], result["mentions"][0]
    value = {"revision_request_id": f'RR:C1:{mention["span"]["start"]}-{mention["span"]["end"]}',
             "requested_by": "semantic_grounder", "constraint_id": "C1",
             "kind": "incorrect_link" if link["outcome"] == "linked" else "missing_entity",
             "link_id": link["link_id"] if link["outcome"] == "linked" else None, "mention_id": mention["mention_id"],
             "needed_role": "property", "evidence_ids": [], "detail": "The reading needs another term.", "phrase": None,
             "nominated": [], "base_revision": link["revision"]}
    value.update(updates)
    return value


def revise(result, model, *, text="author", kind="PROPERTY", **updates):
    req = request(result, **updates)
    before = copy.deepcopy((req, result))
    try:
        return runner(model, text=text, kind=kind).revise(req, result, scope_text=SCOPE, attempt=1)
    finally:
        assert (req, result) == before, "revision mutated its inputs"


def reasons(outcome):
    return (getattr(outcome, "eligibility", None) or {}).get("reasons")


# --- A. no revision without new evidence (the Linker's gate, before its model) -----------------------------------------

def a_checks():
    base = first_pass(None)  # no_link over {author, writer}, a PROPERTY mention
    model = Model(EX + "writer")
    out = revise(base, model)
    check("A1 no_link, same role, the same candidates: the Linker's model is not asked again",
          not model.calls and out.status == "NO_NEW_EVIDENCE" and out.result is None and out.new_link_id is None)
    check("  ... and the refusal says why: no eligibility reason, the candidates it compared, nothing new",
          reasons(out) == [] and (out.eligibility or {}).get("new_candidate_uris") == []
          and set((out.eligibility or {}).get("candidate_uris") or ()) == {EX + "author", EX + "writer"})
    check("  ... with the previous link and decision as independent copies",
          out.previous_link == base["links"][0] and out.previous_link is not base["links"][0]
          and out.previous_decision == base["decisions"][0])

    model = Model(EX + "writer")
    nominated = revise(base, model, nominated=[EX + "author"])
    check("A1b a nomination of a term the Linker already judged is no new evidence",
          not model.calls and nominated.status == "NO_NEW_EVIDENCE")

    linked = first_pass(EX + "author")
    model = Model(EX + "writer")
    out = revise(linked, model)
    check("A3 the active link already satisfies needed_role and nothing new is offered: no revision, no model call",
          not model.calls and out.status == "NO_NEW_EVIDENCE" and reasons(out) == [])

    model = Model(EX + "writer")
    out = revise(linked, model, nominated=[EX + "creator"])
    check("A3b the same link with a new candidate (a nomination the Linker never saw): the Linker decides again",
          len(model.calls) == 1 and out.status == "REVISED" and reasons(out) == ["new_candidates"]
          and out.eligibility["new_candidate_uris"] == [EX + "creator"])


# --- B. legitimate revision --------------------------------------------------------------------------------------------

def b_checks():
    wrong = first_pass(EX + "Author", kind="CLASS")  # the class of the value, for a role the reading says is a property
    model = Model(EX + "author")
    out = revise(wrong, model, kind="CLASS")
    check("B1 linked CLASS, needed_role property: the revision runs and a property supersedes the class",
          len(model.calls) == 1 and out.status == "REVISED" and "role_incompatible_link" in (reasons(out) or [])
          and out.result["links"][0]["uri"] == EX + "author" and out.result["links"][0]["supersedes"] == "L:C1.M1#1")
    offered = {c["uri"] for c in payload(model.calls[0])["candidates"]}
    check("B3 the revision's candidates all satisfy needed_role: no class, also not the previous one (stays first-pass)",
          offered == {EX + "author", EX + "writer"})

    model = Model(EX + "Author")
    out = revise(wrong, model, kind="CLASS")
    check("B3b the incompatible previous term is no candidate: a model naming it links nothing (linked -> no_link)",
          len(model.calls) == 1 and out.status == "REVISED" and out.result["links"][0]["outcome"] == "no_link")

    codex = first_pass(EX + "Codex", text="codex", kind="CLASS")
    model = Model(EX + "creator")
    out = revise(codex, model, text="codex", kind="CLASS")
    link = (out.result or {"links": [{}]})["links"][0]
    check("B2 role mismatch and no candidate of the needed role: linked -> no_link, the incompatible link is not kept",
          not model.calls and out.status == "REVISED" and link.get("outcome") == "no_link"
          and out.result["decisions"][0]["decided_by"]["method"] == "deterministic_no_candidates")

    unlinked = first_pass(None, kind="CLASS")  # The first pass already offered the properties named "author"
    model = Model(None)
    out = revise(unlinked, model, kind="CLASS")
    check("B4 two plausible replacements, the Linker answers no_link: no forced correction",
          len(model.calls) == 1 and out.status == "UNCHANGED" and reasons(out) == ["new_role"])
    check("... interaction: a new role is evidence even when the first pass already showed every candidate",
          set(unlinked["decisions"][0]["candidate_uris"]) >= {EX + "author", EX + "writer"}
          and out.eligibility["new_candidate_uris"] == [])

    best = _completion_revision(first_pass(None), scope_text=SCOPE, mention_id="C1.M1", phrase=None, uri=EX + "author",
                                role="property", graph=Graph().parse(data=TTL, format="turtle"),
                                method="automatic_best_effort")
    model = Model(EX + "author")
    out = revise(best, model)
    check("B5 the active link is a best effort, no judgement of the Linker's: the Linker may decide it",
          len(model.calls) == 1 and "not_a_linker_decision" in (reasons(out) or []) and out.status == "UNCHANGED")


# --- C. unchanged results ----------------------------------------------------------------------------------------------

def c_checks():
    linked = first_pass(EX + "author")
    model = Model(EX + "author")
    out = revise(linked, model, nominated=[EX + "creator"])
    check("C1 same URI: UNCHANGED, no snapshot, no new link id",
          len(model.calls) == 1 and out.status == "UNCHANGED" and out.result is None and out.new_link_id is None)
    check("C2 an unchanged decision after new evidence keeps the evidence it had: a confirmation, not a correction",
          reasons(out) == ["new_candidates"] and out.eligibility["new_candidate_uris"] == [EX + "creator"])


# --- E. ownership --------------------------------------------------------------------------------------------------------

def e_checks():
    base = first_pass(None)
    model = Model(EX + "author")
    refused = False
    try:
        revise(base, model, mention_id="R.M1")
    except (LinkSelectionError, ContractViolation):
        refused = True
    check("E2 a requirement-level mention is never revised through a constraint's revision", refused and not model.calls)


# --- the orchestrator: the question's identity, the record, the ladder ----------------------------------------------------

class GatedLinker(o.RevisingLinker):
    """The scripted Linker, with its gate: ``decide`` may answer "no_evidence"."""

    def revise(self, request, linking_result, *, scope_text, attempt, shape_namespace=None):
        if self.decide(request) != "no_evidence":
            return super().revise(request, linking_result, scope_text=scope_text, attempt=attempt,
                                  shape_namespace=shape_namespace)
        self.requests.append(dict(request, attempt=attempt))
        index = next(i for i, m in enumerate(linking_result["mentions"]) if m["mention_id"] == request["mention_id"])
        return SimpleNamespace(status="NO_NEW_EVIDENCE", result=None, mention_id=request["mention_id"],
                               previous_link=linking_result["links"][index],
                               previous_decision=linking_result["decisions"][index], new_link_id=None,
                               nomination_driven=False, rationale=None,
                               eligibility={"reasons": [], "candidate_uris": [], "new_candidate_uris": []})


class EligibleLinker(o.RevisingLinker):
    eligibility = None

    def revise(self, *args, **kwargs):
        out = super().revise(*args, **kwargs)
        return SimpleNamespace(**{**vars(out), "eligibility": self.eligibility}) if self.eligibility else out


def gated(run, decide):
    run.linker = GatedLinker(run.linker.links, decide)
    run.linker.graph = Graph().parse(data=o.ONTOLOGY, format="turtle")
    return run


CLASS_WORDED = (("emergency contact", "CLASS", None, ()),)


def orchestration_checks():
    # The first reading nominates the class it needs (Novel), so the normal path's best effort has evidence for
    # it; with no evidence (before: any class of the catalog) the gap now stays open and no second reading happens.
    run = o.with_revision(o.Run(p.book(o.TEXT, *CLASS_WORDED), ontology=o.ONTOLOGY,
                                grounder=[p.nominating("C1.M2", o.NOVEL, role="class"), p.term_gap("C1.M2", role="property"),
                                          p.has_property]),
                          lambda r: "same" if r["needed_role"] == "class" else o.PHONE)
    p.execute(run)
    asked = run.linker.requests
    check("B1 orchestration: a later reading needing another role on the same occurrence reaches the Linker",
          [r["needed_role"] for r in asked] == ["class", "property"] and o.links_of(run)[-1]["uri"] == o.PHONE)
    check("  ... as a question about the link now in force (the best effort's class), with its base revision",
          len(asked) == 2 and asked[1]["kind"] == "incorrect_link" and asked[1]["base_revision"] == 2
          and [r["status"] for r in o.log_of(run) if r["source"] == "link_revision"] == ["UNCHANGED", "REVISED"])

    run = o.with_revision(o.Run(p.book(o.TEXT, *o.UNLINKED), ontology=o.ONTOLOGY,
                                grounder=[p.term_gap("C1.M2"), p.term_gap("C1.M2"), p.has_property]), lambda r: "same")
    p.execute(run)
    check("A2/D1 the same question again (occurrence and role) after an UNCHANGED: never asked twice",
          len(run.linker.requests) == 1 and len([r for r in o.log_of(run) if r["source"] == "link_revision"]) == 1)

    answers = {"property": o.PHONE, "class": o.NOVEL}
    run = o.with_revision(o.Run(p.book(o.TEXT, *CLASS_WORDED), ontology=o.ONTOLOGY,
                                grounder=[p.term_gap("C1.M2", role="property"), p.term_gap("C1.M2", role="class"),
                                          p.term_gap("C1.M2", role="property"), p.has_property]),
                          lambda r: answers[r["needed_role"]])
    p.execute(run)
    check("D2 A -> B -> A: the third question repeats the first one and is not asked; the Linker is asked twice",
          [r["needed_role"] for r in run.linker.requests] == ["property", "class"])

    run = gated(o.Run(p.book(o.TEXT, *o.UNLINKED), ontology=o.ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property]),
                lambda r: "no_evidence")
    p.execute(run)
    record = (o.log_of(run) or [{}])[0]
    check("a gate refusal is on the record: REFUSED no_new_evidence, with its request, previous link and eligibility",
          record.get("status") == "REFUSED" and record.get("reason_code") == "no_new_evidence"
          and (record.get("request") or {}).get("needed_role") == "property"
          and (record.get("previous_link") or {}).get("link_id") == "L:C1.M2#1"
          and (record.get("eligibility") or {}).get("reasons") == [] and record.get("invalidated_from") is None)
    # R3 needs evidence (no evidence here: the last rung binds nothing)
    check("  ... the ladder goes on to the evidence-gated best effort, as after an UNCHANGED: unresolved, never READY",
          o.unresolved(run) and [r["source"] for r in o.log_of(run)] == ["link_revision"])

    run = o.Run(p.book(o.TEXT, *CLASS_WORDED), ontology=o.ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property])
    run.linker = EligibleLinker(run.linker.links, lambda r: o.PHONE)
    run.linker.graph = Graph().parse(data=o.ONTOLOGY, format="turtle")
    run.linker.eligibility = {"reasons": ["new_role"], "candidate_uris": [o.PHONE], "new_candidate_uris": [o.PHONE]}
    traced, original = [], system_module._revision_trace

    def capture(state, cid, record, config):
        traced.append(copy.deepcopy(record))
        return original(state, cid, record, config)
    with patch.object(system_module, "_revision_trace", capture):
        p.execute(run)
    record = o.log_of(run)[0]
    check("the trace event of a REVISED carries the same record as the log, eligibility included",
          record["status"] == "REVISED" and record["eligibility"] == run.linker.eligibility and traced[:1] == [record])

    linking = {"constraint_id": "C1", "mentions": [{"mention_id": "C1.M2", "text": "emergency contact",
                                                    "span": {"start": 24, "end": 41}}], "links": [], "decisions": []}
    state = {"ontology_linking_results": [linking], "execution_trace": [], "link_revision_log": [
        {"revision_request_id": "RR:C1:24-41", "constraint_id": "C1", "source": "link_revision", "status": "REFUSED",
         "reason_code": "no_new_evidence", "request": {"needed_role": "property"}}]}
    gap = {"mention_id": "C1.M2", "phrase": "emergency contact"}
    first = system_module._settled_record(state, "C1", {"text": o.TEXT}, gap, None)
    again = system_module._settled_record({**state, **first}, "C1", {"text": o.TEXT}, gap, None)
    check("a person's settled mention after a gate refusal still leaves its one human_settled record; a repeat adds none",
          [r["reason_code"] for r in first.get("link_revision_log", [])] == ["no_new_evidence", "human_settled"]
          and again == {})

    two = "Every Book must have a phone and an email."
    run = gated(o.Run(p.book(two, ("phone", "PROPERTY", None, ()), ("email", "PROPERTY", None, ())), ontology=o.ONTOLOGY,
                      grounder=[{"status": "SEMANTIC_GAP", "gaps": [
                          {"kind": "MISSING_TERM", "mention": m, "role": "property", "nominated": [], "detail": "d"}
                          for m in ("C1.M2", "C1.M3")]}, p.has_property]),
                lambda r: "no_evidence" if r["mention_id"] == "C1.M2" else "same")
    p.execute(run)
    check("a gate refusal spends no revision attempt: the next request of the constraint is still attempt 1",
          [r["attempt"] for r in run.linker.requests] == [1, 1])

    run = o.with_revision(o.Run(p.book(o.TEXT, *o.UNLINKED), ontology=o.ONTOLOGY,
                                grounder=[p.term_gap("C1.M2"), p.has_property]), lambda r: "same")
    g.hitl(run)
    before = copy.deepcopy(run.state)
    first = [r for r in before["ontology_linking_results"] if r["constraint_id"] == "C1"]
    check("C1 orchestration: UNCHANGED creates no link version and invalidates nothing (the question waits on the same work)",
          g.pending(run) is not None and o.log_of(run)[0]["status"] == "UNCHANGED"
          and [l["revision"] for l in first[0]["links"]] == [1, 1]
          and all(any(r["constraint_id"] == "C1" for r in before.get(key) or [])
                  for key in ("ontology_target_selections", "ontology_contexts", "constraint_grounding_inputs",
                              "semantic_groundings")))

    grounder = b.per_constraint(C1=[p.nominating("C1.M2", o.NOVEL, role="class"), p.term_gap("C1.M2", role="property"),
                                    p.has_property], C2=[p.has_property])  # A nominated class, as in B1
    revised = o.with_revision(o.Run(p.book(o.TEXT, *CLASS_WORDED), b.PAGES, ontology=o.ONTOLOGY, grounder=grounder),
                              lambda r: "same" if r["needed_role"] == "class" else o.PHONE)
    p.execute(revised)
    grounder = b.per_constraint(C1=[p.nominating("C1.M2", o.NOVEL, role="class"), p.term_gap("C1.M2", role="property"),
                                    p.has_property], C2=[p.has_property])  # A nominated class, as in B1
    kept = o.with_revision(o.Run(p.book(o.TEXT, *CLASS_WORDED), b.PAGES, ontology=o.ONTOLOGY, grounder=grounder),
                           lambda r: "same")
    p.execute(kept)
    check("E1 a second-role revision of C1.M2 leaves C2's records exactly as without it",
          len(revised.linker.requests) == 2 and o.log_of(revised)[-1]["status"] == "REVISED"
          and b.work_of(revised.state, "C2") == b.work_of(kept.state, "C2") and len(b.work_of(kept.state, "C2")) >= 6
          and not b.records(revised, "C2") and kept.result.status != "FAILED")


def main():
    for name, function in (("linker gate", a_checks), ("legitimate revision", b_checks), ("unchanged", c_checks),
                           ("ownership", e_checks), ("orchestration", orchestration_checks)):
        try:
            function()
        except Exception as exc:
            check(f"{name}: no exception", False)
            print(f"     {type(exc).__name__}: {exc}")
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
