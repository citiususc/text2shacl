"""LinkRevision, the orchestrator's side: the ladder, the gate, invalidation, assumptions and the record, end to end with
scripted models and a scripted Linker decision. The contract is The Linker's own
decision boundary has its own suite: test_link_revision_linker.py.

    python tests/integration/workflows/test_link_revision_orchestration.py
"""

import dataclasses
import json
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.support.workflow as s  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.workflow import EX, KitLinker, Linker, Run, grounder_input  # noqa: E402
from tests.support.target_selection import none, pick  # noqa: E402

from langchain_core.messages import AIMessage  # noqa: E402
from rdflib import Graph  # noqa: E402

from text2shacl.runtime.execution_budget import BudgetExhausted, BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.runtime.human_interaction import SUSPENDED, execution_phase  # noqa: E402
from text2shacl.workflows.base import SemanticClarificationInput  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow as System  # noqa: E402
from text2shacl.workflows.full.workflow import _completion_reasons, _selection_rests_on  # noqa: E402
from text2shacl.understanding.linking.decision import _completion_revision  # noqa: E402
from text2shacl.understanding.linking.runner import RetrievalPolicy, build_constraint_linking_runner  # noqa: E402

CHECKS = []
SELECTOR = "ontology_target_selector"
PHONE, EMAIL, CODE, NOVEL = EX + "contactPhone", EX + "contactEmail", EX + "code", EX + "Novel"
ONTOLOGY = p.EXTRA + 'ex:Novel a owl:Class ; rdfs:label "Novel Book" .\n'
TEXT = "Every Book must have an emergency contact."
UNLINKED = (("emergency contact", "PROPERTY", None, ()),)
# The real Linker decides again only with new evidence. A mention worded as a class that the reading needs as a
# property (the commonest revision) gives the real runner a new role and new candidates.
CLASS_WORDED = (("emergency contact", "CLASS", None, ()),)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class RevisingLinker(Linker):
    """The scripted Linker with ``revise``: ``decide`` answers each request with a URI, None (no link), "same" or an exception."""

    def __init__(self, links, decide):
        super().__init__(links)
        self.decide, self.requests = decide, []
        self.graph = None

    def revise(self, request, linking_result, *, scope_text, attempt, shape_namespace=None):
        self.requests.append(dict(request, attempt=attempt))
        before = linking_result
        answer = self.decide(request)
        if isinstance(answer, BaseException):
            raise answer
        mention = next((m for m in before["mentions"] if m["mention_id"] == request["mention_id"]), None)
        index = before["mentions"].index(mention) if mention else None
        link = before["links"][index] if mention else None
        nomination = False
        if isinstance(answer, tuple):
            answer, nomination = answer
        if answer == "same" or (link and answer == link["uri"]):
            return SimpleNamespace(status="UNCHANGED", result=None, mention_id=request["mention_id"], previous_link=link,
                                   previous_decision=before["decisions"][index] if mention else None, new_link_id=None,
                                   nomination_driven=False, rationale="kept")
        role = request["needed_role"]
        revised = _completion_revision(before, scope_text=scope_text, mention_id=request["mention_id"],
                                       phrase=request.get("phrase"), uri=answer, role=role, graph=self.graph,
                                       method="linker_revision")
        new = next(l for l in revised["links"] if l["link_id"] not in {x["link_id"] for x in before["links"]})
        return SimpleNamespace(status="REVISED", result=revised, mention_id=new["mention_id"], previous_link=link,
                               previous_decision=before["decisions"][index] if mention else None,
                               new_link_id=new["link_id"], nomination_driven=nomination, rationale="changed")


def with_revision(run, decide, ontology=ONTOLOGY):
    run.linker = RevisingLinker(run.linker.links, decide)
    run.linker.graph = Graph().parse(data=ontology, format="turtle")
    return run


def links_of(run, cid="C1"):
    return next(r for r in run.state["ontology_linking_results"] if r["constraint_id"] == cid)["links"]


def log_of(run):
    return run.state.get("link_revision_log") or []


def published(run):
    return (run.result.details.get("completion") or {}).get("link_revisions") or []


def unresolved(run, cid="C1"):
    """R3 needs evidence. With no evidence of meaning the ladder's last rung
    (best effort, then the HITL draft fallback) binds nothing: no TERM assumption for ``cid``, never READY, and the
    unresolved mention stays visible as its gap Review (UNAUTHORIZED_MENTION, suggestions none selected)."""
    gap = [r for r in run.result.details.get("reviews") or []
           if r["constraint_id"] == cid and r["reason_code"] == "UNAUTHORIZED_MENTION"]
    return (not [a for a in p.assumptions(run, "TERM") if a["constraint_id"] == cid]
            and run.result.status != "READY" and bool(gap))


def grounder_calls(run):
    return len(run.models["grounder"].calls)


# --- defects of the seam, found by the audit and the review -----------------------------------------------

def existing_defects():
    text, links = "Every Book must have an author.", (("Book", "CLASS", s.BOOK, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT))

    # The reader nominates Novel, so the normal path's best effort has evidence for it (previously any
    # class of the catalog was offered, with no evidence; that choice now leaves the gap open, see test_best_effort_evidence).
    run = Run(p.kit(text, *links), ontology=ONTOLOGY,
              grounder=[p.nominating("C1.M1", NOVEL, role="class"), p.has_property])
    run.models["ontology_linker"] = s.ScriptedModel(lambda m: {"candidate_ref": p._ref_of(m, NOVEL), "rationale": "x"})
    p.execute(run)
    check("D1 a best effort on the mention the target came from: a Shape, never FAILED, and the selection follows the link",
          run.result.status == "REVIEW_REQUIRED" and not run.state.get("system_error")
          and p.targets(run).get("targetClass") == NOVEL and p.assumptions(run, "TERM"))

    def mixed(messages):
        ref = p.property_ref(messages)
        expression = lambda key: {"kind": "CARDINALITY", key: 1, "path": [{"property": ref}]}
        return {"status": "SEMANTIC_GAP", "gaps": [
            {"kind": "MISSING_TERM", "mention": "C1.M3", "role": "property", "nominated": [], "detail": "d"},
            {"kind": "AMBIGUOUS_INTERPRETATION", "detail": "d", "alternatives": [
                {"summary": "one", "expression": expression("min_count")},
                {"summary": "two", "expression": expression("max_count")}]}]}
    mixed_text = "Every Book must have an author and a verified code."
    run = Run(p.kit(mixed_text, *links, ("verified code", "PROPERTY", None, ())), ontology=ONTOLOGY,
              grounder=[mixed, p.has_property])
    p.execute(run)
    check("D2 a term gap before an ambiguity in one reply: no crash; the ambiguity from the stale reading is not chosen from",
          p.review_with_shape(run) and p.assumptions(run, "INTERPRETATION")
          and "alternative_id" not in str([a["decision"] for a in p.assumptions(run, "INTERPRETATION")]))

    individual = "Every Book must have a publisher named Acme."
    run = Run(p.book(individual, ("publisher", "PROPERTY", s.AUTHOR, s.OBJECT)),
              ontology=p.UNRELATED + 'ex:author a owl:ObjectProperty ; rdfs:label "author" .\n',
              grounder=[lambda m: {"status": "SEMANTIC_GAP", "gaps": [
                  {"kind": "MISSING_TERM", "mention": None, "phrase": "named Acme", "role": "individual", "nominated": [], "detail": "d"},
                  {"kind": "MISSING_VALUE", "phrase": "named Acme", "parameter": {"datatype": "STRING"},
                   "proposed_value": {"text": "Acme", "datatype": "STRING", "fact_ids": [], "context_quote": None},
                   "detail": "d"}]}, p.has_property])
    p.execute(run)
    check("D6 a gap the ladder could not resolve, dropped by a later reading: never READY, recorded",
          run.result.status == "REVIEW_REQUIRED" and p.assumptions(run, "INTERPRETATION"))

    def more_context(messages):
        return {"status": "RETRIEVE_MORE_CONTEXT", "anchor_refs": [next(t["ref"] for t in grounder_input(messages)["authorized_terms"])],
                "max_hops": 1, "reason_code": "missing_path_context", "context_needs": ["PATH_CONTEXT"], "detail": "d"}
    run = Run(g.term_kit(), ontology=p.EXTRA, grounder=[p.term_gap("C1.M2"), more_context, p.has_property])
    g.hitl(run)
    g.answer(run, action="provide", supplied={"term": {"iri": PHONE, "role": "property"}})
    check("D7 a resumed reading asking for more context goes through the context loop to a Shape",
          run.result is not None and bool(run.result.shape.strip()) and p.paths(run) == {PHONE}
          and grounder_calls(run) == 3)

    clarified = "Every Book must have an emergency contact."
    run = Run(p.book(clarified, *UNLINKED), ontology=p.EXTRA,
              grounder=[lambda m: {"status": "SEMANTIC_GAP", "gaps": [
                  {"kind": "MISSING_TERM", "mention": "C1.M2", "phrase": "contact", "role": "property", "nominated": [],
                   "detail": "d"}]}, p.has_property])
    run.request = dataclasses.replace(run.request, semantic_clarifications=(SemanticClarificationInput(
        kind="TERM", selector={"mention_text": "emergency contact"}, answer={"iri": PHONE, "role": "property"}),))
    run.models["ontology_linker"] = s.ScriptedModel(lambda m: {"candidate_ref": p._ref_of(m, EMAIL), "rationale": "x"})
    p.execute(run)
    check("D8 a term supplied for a mention survives a later gap on it under another phrase: best effort never replaces it",
          EMAIL not in run.result.shape
          and next(l for l in links_of(run) if l["mention_id"] == "C1.M2")["uri"] == PHONE
          and run.result.status == "REVIEW_REQUIRED")


# --- the ladder -------------------------------------------------------------------------------------------------------

def ladder():
    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property]),
                        lambda r: PHONE)
    p.execute(run)
    link = links_of(run)[-1]
    check("a Linker revision answers the gap: same Shape path, READY, no assumption",
          run.result.status == "READY" and p.paths(run) == {PHONE} and not p.assumptions(run) and link["revision"] == 2
          and link["supersedes"] == "L:C1.M2#1" and run.state["completion_rounds"]["C1"] == 1)
    request = run.linker.requests[0]
    check("  ... a missing_entity request, with its identity, role and base revision, requested by the Grounder",
          request["kind"] == "missing_entity" and request["requested_by"] == "semantic_grounder"
          and request["revision_request_id"] == f"RR:C1:{TEXT.index('emergency contact')}-{TEXT.index('emergency contact') + len('emergency contact')}"
          and request["needed_role"] == "property" and request["base_revision"] == 1 and request["attempt"] == 1)
    record = log_of(run)[0]
    check("  ... recorded, with the superseded link kept and published",
          record["status"] == "REVISED" and record["source"] == "link_revision" and record["previous_link"]["link_id"] == "L:C1.M2#1"
          and record["previous_decision"]["outcome"] == "no_link" and record["new_link_id"] == "L:C1.M2#2"
          and record["invalidated_from"] == "CONTEXT" and published(run) == log_of(run))

    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property]),
                        lambda r: "same")
    p.execute(run)
    # R3 needs evidence (no evidence here: the last rung binds nothing)
    check("UNCHANGED: the ladder goes on to the evidence-gated best effort in the same visit: unresolved, never READY",
          unresolved(run) and log_of(run)[0]["status"] == "UNCHANGED"
          and log_of(run)[0]["invalidated_from"] is None and len(run.linker.requests) == 1)

    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property]),
                        lambda r: RuntimeError("backend down"))
    p.execute(run)
    # R3 needs evidence (no evidence here: the last rung binds nothing)
    check("a failed revision changes nothing and the ladder goes on: FAILED record, then unresolved (no invented term)",
          unresolved(run) and log_of(run)[0]["status"] == "FAILED" and log_of(run)[0]["reason_code"] == "runner_failure"
          and log_of(run)[0]["invalidated_from"] is None)

    run = Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property])
    p.execute(run)
    # R3 needs evidence (no evidence here: the last rung binds nothing)
    check("a runner with no revise: NOT_AVAILABLE, no request recorded, the unavailable path; no evidence, so no best-effort "
          "revision either", log_of(run) == [] and unresolved(run))

    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.term_gap("C1.M2"), p.has_property]),
                        lambda r: PHONE)
    p.execute(run)
    # Past the Linker, the best effort has no evidence for "emergency contact" (the reader nominated nothing), so
    # it abstains on the record and R3/R4 take the constraint: never READY (before, an unsupported TERM assumption).
    check("a repeated gap after a revision: the Linker is not asked again, and the ladder goes past it",
          len(run.linker.requests) == 1 and p.review_with_shape(run) and run.result.status != "READY"
          and any(e["outcome"] == "completion_gap_unresolved" for e in run.state["execution_trace"]))

    phrase_text = "Every Book must have an emergency contact."
    run = with_revision(Run(p.kit(phrase_text, ("Book", "CLASS", s.BOOK, s.CLASS)), ontology=ONTOLOGY,
                            grounder=[{"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": None,
                                       "phrase": "emergency contact", "role": "property", "nominated": [], "detail": "d"}]},
                                      p.has_property]), lambda r: PHONE)
    p.execute(run)
    request = run.linker.requests[0]
    check("a phrase with no mention: identity by span, no base revision, and a real mention results",
          request["mention_id"] is None and request["phrase"] == "emergency contact" and request["base_revision"] is None
          and any(m["text"] == "emergency contact" for m in run.state["ontology_linking_results"][0]["mentions"])
          and run.result.status == "READY")

    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2", nominated=()), p.has_property]),
                        lambda r: (EMAIL, True))
    p.execute(run)
    term = p.assumptions(run, "TERM")
    check("a nomination-only revision is a TERM assumption, CONTEXT_SUPPORTED: never READY",
          p.review_with_shape(run) and len(term) == 1 and term[0]["source"] == "CONTEXT_SUPPORTED"
          and term[0]["decision"]["term"]["iri"] == EMAIL and log_of(run)[0]["nomination_driven"] is True)

    many = "Every Book must have a contact and a code and a colour and a weight."
    run = with_revision(Run(p.book(many, ("a contact", "PROPERTY", None, ()), ("a code", "PROPERTY", None, ()),
                                   ("a colour", "PROPERTY", None, ()), ("a weight", "PROPERTY", None, ())), ontology=ONTOLOGY,
                            grounder=[{"status": "SEMANTIC_GAP", "gaps": [
                                {"kind": "MISSING_TERM", "mention": f"C1.M{n}", "role": "property", "nominated": [], "detail": "d"}
                                for n in (2, 3, 4, 5)]}, p.has_property]), lambda r: "same")
    p.execute(run)
    check("the lifetime bound: at most three calls to the Linker for one constraint, whatever the gaps",
          len(run.linker.requests) <= 3 and p.review_with_shape(run))


# --- invalidation ---------------------------------------------------------------------------------------------------

def invalidation():
    text, links = "Every Book must have an author.", (("Book", "CLASS", s.BOOK, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT))

    run = with_revision(Run(p.kit(text, *links), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M1", role="class"), p.has_property]),
                        lambda r: NOVEL)
    p.execute(run)
    request = run.linker.requests[0]
    check("a gap on a linked mention is incorrect_link, naming the link", request["kind"] == "incorrect_link"
          and request["link_id"] == "L:C1.M1#1")
    selection = run.state["ontology_target_selections"][0]["selection"]
    check("the link the target cites changes: the Selector decides again, by itself, on the new link",
          selection["target"]["uri"] == NOVEL and selection["link_ids"] == ["L:C1.M1#2"] and not run.state.get("system_error")
          and log_of(run)[0]["invalidated_from"] == "TARGET_SELECTION"
          and any(h["constraint_id"] == "C1" for h in run.state.get("target_selection_history") or []))
    check("  ... with a READY Shape over the new target", run.result.status == "READY" and p.targets(run)["targetClass"] == NOVEL)

    prop_text = "Every Book must have a phone and an email."
    prop_links = (("Book", "CLASS", s.BOOK, s.CLASS), ("phone", "PROPERTY", PHONE, s.DATATYPE), ("email", "PROPERTY", None, ()))
    run = with_revision(Run(p.kit(prop_text, *prop_links), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M3"), p.has_property]),
                        lambda r: EMAIL)
    selector_calls = lambda r: len(r.models[SELECTOR].calls)
    p.execute(run)
    check("a property not cited changes: the selection is kept, from the context on is rebuilt",
          selector_calls(run) <= 1 and log_of(run)[0]["invalidated_from"] == "CONTEXT"
          and run.state["ontology_target_selections"][0]["selection"]["link_ids"] == ["L:C1.M1#1"])

    grounds = []
    def counted(reply):
        def answer(messages):
            grounds.append(1)
            return reply(messages) if callable(reply) else reply
        return answer
    first = p.kit("Every Book must have a phone.", ("Book", "CLASS", s.BOOK, s.CLASS), ("phone", "PROPERTY", PHONE, s.DATATYPE))
    second = p.kit("Every Book must have an email.", ("Book", "CLASS", s.BOOK, s.CLASS), ("email", "PROPERTY", None, ()))
    run = with_revision(Run(first, second, ontology=ONTOLOGY,
                            grounder=[counted(p.has_property), counted(p.term_gap("C2.M2")), counted(p.has_property)]),
                        lambda r: EMAIL)
    p.execute(run)
    check("two constraints: the other's records are not reprocessed", len(grounds) == 3 and run.result.status == "READY"
          and {PHONE, EMAIL} == p.paths(run) and [r["constraint_id"] for r in log_of(run)] == ["C2"])

    run = with_revision(Run(p.kit(text, *links), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M1", role="class"), p.has_property]),
                        lambda r: "same")
    linker_uri = s.BOOK
    p.execute(run)
    check("UNCHANGED on a linked mention: nothing invalidated by the revision itself",
          log_of(run)[0]["status"] == "UNCHANGED" and log_of(run)[0]["invalidated_from"] is None and linker_uri)

    both = "Every Book of a Person must have an emergency contact."
    run = with_revision(Run(p.kit(both, ("Book", "CLASS", s.BOOK, s.CLASS), ("Person", "CLASS", s.PERSON, s.CLASS), *UNLINKED),
                            ontology=ONTOLOGY, grounder=[p.term_gap("C1.M3"), p.has_property]), lambda r: PHONE)
    run.script(SELECTOR, none("ambiguous_focus"), none("ambiguous_focus"))
    p.execute(run)
    check("a best-effort target is decided again after a revision, since strategies read the links, and stays recorded",
          log_of(run)[0]["invalidated_from"] == "TARGET_SELECTION" and not run.state.get("system_error")
          and p.review_with_shape(run) and len(run.models[SELECTOR].calls) == 2
          and [a["decision"]["target"]["strategy"] for a in p.assumptions(run, "TARGET")] == ["T1"])


# --- the gate and the people ------------------------------------------------------------------------------------------

def people():
    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property]),
                        lambda r: EMAIL)
    run.request = dataclasses.replace(run.request, semantic_clarifications=(SemanticClarificationInput(
        kind="TERM", selector={"mention_text": "emergency contact"}, answer={"iri": PHONE, "role": "property"}),))
    p.execute(run)
    check("a request clarification outranks revision: the Linker is not asked",
          not run.linker.requests and p.paths(run) == {PHONE})

    run = with_revision(Run(g.term_kit(), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property]), lambda r: PHONE)
    g.hitl(run)
    check("HITL: a revision that answers the gap asks nobody", execution_phase(run.state) != SUSPENDED and run.result.status == "READY"
          and not run.state.get("interaction_history"))

    run = with_revision(Run(g.term_kit(), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.term_gap("C1.M2"), p.has_property]),
                        lambda r: "same")
    g.hitl(run)
    suspended = g.pending(run) is not None and log_of(run)[0]["status"] == "UNCHANGED"
    state = run.state
    g.answer(run, action="provide", supplied={"term": {"iri": PHONE, "role": "property"}})
    check("HITL: an UNCHANGED revision still asks; the resume finds its record and the Linker is not asked again",
          suspended and len(run.linker.requests) == 1 and p.paths(run) == {PHONE} and len(log_of(run)) >= 2
          and log_of(run)[-1]["source"] == "human" and state["link_revision_log"][0]["status"] == "UNCHANGED")

    run = with_revision(Run(g.term_kit(), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.term_gap("C1.M2"), p.has_property]),
                        lambda r: PHONE)
    g.hitl(run)
    check("HITL: a revised link questioned again goes to the person, never past them", g.pending(run) is not None
          and len(run.linker.requests) == 1)

    text = "Every Book must have an emergency contact."
    def again(messages):
        return p.term_gap("C1.M2")
    run = with_revision(Run(p.book(text, *UNLINKED), ontology=ONTOLOGY, grounder=[again, again, p.has_property]), lambda r: EMAIL)
    run.request = dataclasses.replace(run.request, semantic_clarifications=(SemanticClarificationInput(
        kind="TERM", selector={"mention_text": "emergency contact"}, answer={"iri": PHONE, "role": "property"}),))
    p.execute(run)
    check("a mention a person settled is never revised, whatever the reading says",
          not run.linker.requests and next(l for l in links_of(run) if l["mention_id"] == "C1.M2")["uri"] == PHONE)


# --- hardening: selections, suspensions and repeated answers -----------------------------------------------------------

def hardening():
    both = "Every Book of a Person must have an emergency contact."
    classes = (("Book", "CLASS", s.BOOK, s.CLASS), ("Person", "CLASS", s.PERSON, s.CLASS))
    run = with_revision(Run(p.kit(both, *classes, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M3"), p.has_property]),
                        lambda r: PHONE)
    run.script(SELECTOR, none("ambiguous_focus"), pick("T1"))
    p.execute(run)
    record = log_of(run)[0]
    check("a real selection replacing a best-effort one retires its TARGET assumption, on the record: READY",
          run.result.status == "READY" and not p.assumptions(run, "TARGET") and record["retired_assumptions"] == ["SA:C1:1"]
          and run.state["ontology_target_selections"][0]["decision"]["decided_by"]["method"] != "automatic_best_effort")

    run = with_revision(Run(p.kit(both, *classes, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M3"), p.has_property]),
                        lambda r: PHONE)
    run.script(SELECTOR, none("ambiguous_focus"), none("ambiguous_focus"))
    g.hitl(run)
    first = g.pending(run)
    g.answer(run, option_id="H1")
    chosen_before = run.state["ontology_target_selections"][0]["selection"]["target"]
    check("a person's target stands when a property not cited is revised: no new question, no selector call",
          first["request_type"] == "choose_target" and run.result is not None and not g.pending(run)
          and log_of(run)[0]["invalidated_from"] == "CONTEXT" and chosen_before["uri"] == s.BOOK
          and run.result.status == "READY")

    run = with_revision(Run(p.kit(both, *classes, *UNLINKED), ontology=ONTOLOGY,
                            grounder=[p.term_gap("C1.M1", role="class"), p.has_property]), lambda r: NOVEL)
    run.script(SELECTOR, none("ambiguous_focus"))
    g.hitl(run)
    g.answer(run, option_id="H1")
    check("a mention a person chose as the target is settled: not revised, and a question or R3 follows, never a rebinding",
          not run.linker.requests and next(l for l in links_of(run) if l["mention_id"] == "C1.M1")["uri"] == s.BOOK)

    first_kit = p.book("Every Book must have a phone.", ("phone", "PROPERTY", None, ()))
    second_kit = p.book("Every Book must have an email.", ("email", "PROPERTY", None, ()))
    run = with_revision(Run(first_kit, second_kit, ontology=ONTOLOGY,
                            grounder=[p.term_gap("C1.M2"), p.term_gap("C2.M2"), p.has_property, p.has_property]),
                        lambda r: "same" if r["constraint_id"] == "C2" else PHONE)
    g.hitl(run)
    asked = g.pending(run)
    state = run.state
    g.answer(run, action="provide", supplied={"term": {"iri": EMAIL, "role": "property"}})
    check("two constraints under HITL: C1's revision survives C2's suspension, and the resume finishes both",
          asked["constraint_id"] == "C2" and run.result is not None and {PHONE, EMAIL} == p.paths(run)
          and [r["status"] for r in state["link_revision_log"]] == ["REVISED", "UNCHANGED"] and run.result.status == "READY")
    try:
        run.system.resume_with_interaction(state, {"interaction_id": asked["interaction_id"], "action": "decline", "option_id": None, "note": None})
        duplicate = None
    except g.InteractionRefused as exc:
        duplicate = exc.code
    check("  ... a duplicate answer is refused, and repeats no work", duplicate == "interaction_consumed")


# --- end to end, with the productive runner: retrieval, the real decision boundary, budgets, a rebuilt runner on resume ---

class ProductiveRun(Run):
    """The real Linker runner over the kits' models; ``revisions`` answers a revision call (data -> URI or None)."""

    def __init__(self, *kits, revisions=None, **kwargs):
        super().__init__(*kits, **kwargs)
        self.built, self.revision_calls, self.before_revision = 0, [], None
        inner = self.models["ontology_linker"]
        def linker(messages):
            content = messages[-1]["content"]
            data = json.loads(content[content.rindex("INPUT\n") + len("INPUT\n"):])
            if "revision" not in data:
                reply = KitLinker.invoke(inner, messages)
                return json.loads(reply.content)
            self.before_revision = sum(len(m.calls) for role, m in self.models.items() if role != "ontology_linker") \
                + len(self.models["ontology_linker"].calls) - 1
            self.revision_calls.append(data)
            uri, reason = revisions(data), "no_suitable_candidate"
            if isinstance(uri, tuple):
                uri, reason = None, uri[1]
            ref = next((c["candidate_ref"] for c in data["candidates"] if c["uri"] == uri), None)
            return {"outcome": "linked" if ref else "no_link", "candidate_ref": ref,
                    "no_link_reason": None if ref else reason, "rationale": "revised"}
        self.models["ontology_linker"] = _Forever(linker)

    @property
    def linker_factory(self):
        def factory(request, run_id, models):
            self.built += 1
            return build_constraint_linking_runner(Graph().parse(data=request.ontology, format="turtle"), execution_id=run_id,
                ontology_ref={"snapshot_id": f"run-local:{run_id}", "filename": None, "format": "turtle"},
                mention_model=models["ontology_mention_extractor"], linker_model=models["ontology_linker"],
                retrieval=RetrievalPolicy(5, 0.0, None, None))
        return factory


class _Forever(s.ScriptedModel):
    def __init__(self, reply):
        super().__init__()
        self.reply = reply

    def invoke(self, messages):
        self.calls.append(list(messages))
        return AIMessage(content=json.dumps(self.reply(messages)))


def end_to_end():
    run = ProductiveRun(p.book(TEXT, *CLASS_WORDED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property],
                        revisions=lambda data: PHONE)
    p.execute(run)
    linking = run.state["ontology_linking_results"][0]
    decision = next(d for d in linking["decisions"] if d["mention_id"] == "C1.M2")
    check("the real Linker revises through its boundary: READY, method linker_revision, the URI among its candidates",
          run.result.status == "READY" and p.paths(run) == {PHONE} and decision["decided_by"]["method"] == "linker_revision"
          and PHONE in decision["candidate_uris"] and len(run.revision_calls) == 1)
    check("  ... with the request's data as data, and ids of the revision's own namespace",
          run.revision_calls[0]["revision"]["needed_role"] == "property"
          and any(e["evidence_id"].startswith("ev:run-fixed.C1.r1:") for e in linking["evidence"]))

    run = ProductiveRun(p.book(TEXT, *CLASS_WORDED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property],
                        revisions=lambda data: None)
    p.execute(run)
    # R3 needs evidence (no evidence here: the last rung binds nothing)
    check("the real Linker says no again: UNCHANGED, one more model call and no more, then the evidence-gated best effort",
          log_of(run)[0]["status"] == "UNCHANGED" and len(run.revision_calls) == 1 and unresolved(run))

    run = ProductiveRun(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property],
                        revisions=lambda data: PHONE)
    p.execute(run)
    record = log_of(run)[0]
    check("the same role over the candidates the Linker already refused is no new evidence: no revision call, "
          "REFUSED no_new_evidence on the record, then best effort",
          not run.revision_calls and record["status"] == "REFUSED" and record["reason_code"] == "no_new_evidence"
          and record["eligibility"]["reasons"] == [] and record["eligibility"]["new_candidate_uris"] == []
          and unresolved(run))  # R3 needs evidence

    run = ProductiveRun(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY,
                        grounder=[lambda m: p.term_gap("C1.M2", nominated=[next(e["ref"] for e in grounder_input(m)["evidence"]["entities"]
                                                                               if e["iri"] == s.PAGES)]), p.has_property],
                        revisions=lambda data: s.PAGES)
    p.execute(run)
    term = p.assumptions(run, "TERM")
    check("a nomination reaches the Linker as a candidate, marked as such; choosing it is an assumption: never READY",
          any(c["uri"] == s.PAGES and [x["method"] for x in c["retrieval_signals"]] == ["context_operation"]
              for c in run.revision_calls[0]["candidates"])
          and log_of(run)[0]["nomination_driven"] is True and p.review_with_shape(run) and term and term[0]["source"] == "CONTEXT_SUPPORTED")

    run = ProductiveRun(p.book(TEXT, *CLASS_WORDED), ontology=ONTOLOGY,
                        grounder=[p.term_gap("C1.M2"), p.has_property], revisions=lambda data: "http://example.org/invented")
    p.execute(run)
    check("a URI that is no candidate has no ref: it cannot be chosen, and nothing is linked to it",
          "invented" not in (run.result.shape or "") and log_of(run)[0]["status"] == "UNCHANGED")

    three = "Every Book must have an emergency contact and a mailing code and a fax line."
    mentions = (("emergency contact", "CLASS", None, ()), ("mailing code", "CLASS", None, ()), ("fax line", "CLASS", None, ()))
    answers = {"emergency contact": PHONE, "mailing code": None, "fax line": EMAIL}
    run = ProductiveRun(p.book(three, *mentions), ontology=ONTOLOGY,
                        grounder=[p.term_gap("C1.M2"), p.term_gap("C1.M3"), p.term_gap("C1.M4"), p.has_property],
                        revisions=lambda data: answers[data["mention"]["text"]])
    g.hitl(run)
    asked = g.pending(run)
    usage = dict(run.state["budget_usage"]["run"])
    g.answer(run, action="provide", supplied={"term": {"iri": CODE, "role": "property"}})
    # (2026-11-26, deliberate contract change): the two linked terms the
    # final reading leaves unused are Reviews a person can confirm (UNREPRESENTED_MENTION), so the run now asks about them
    # at the final review checkpoint before finishing; each is confirmed once, and a confirmation regenerates nothing.
    reviewed, calls_before = [], {role: len(m.calls) for role, m in run.models.items() if hasattr(m, "calls")}
    while run.result is None and g.pending(run) and len(reviewed) < 5:
        reviewed.append(g.pending(run))
        g.answer(run, action="confirm")
    linking = run.state["ontology_linking_results"][0]
    ids = [e["evidence_id"] for e in linking["evidence"]]
    check("HITL with a runner rebuilt on resume: revisions before and after the question, no id collision, a valid snapshot",
          asked["request_type"] == "clarify_term" and run.built == 2 and len(ids) == len(set(ids)) and not run.state.get("system_error")
          and any(i.startswith("ev:run-fixed.C1.r1:") for i in ids) and any(i.startswith("ev:run-fixed.C1.r3:") for i in ids)
          and bool(run.result and run.result.shape.strip()))
    keys = [b["issue_key"] for b in (run.state.get("review_interaction_bindings") or {}).values()]
    check("  ... then the final review checkpoint asks once about each of the two linked terms the reading leaves unused "
          "(UNREPRESENTED_MENTION), a confirmation regenerates nothing, and the run finishes READY",
          len(reviewed) == 2 and all(r["request_type"] == "confirm_review" and r["reason_code"] == "UNREPRESENTED_MENTION"
                                     for r in reviewed)
          and len(keys) == len(set(keys)) == len(reviewed)
          and {role: len(m.calls) for role, m in run.models.items() if hasattr(m, "calls")} == calls_before
          and run.result.status == "READY")
    check("  ... and the resume adds to the budget: it never resets",
          run.state["budget_usage"]["run"]["model_calls"] > usage["model_calls"])

    probe = ProductiveRun(p.book(TEXT, *CLASS_WORDED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property],
                          revisions=lambda data: PHONE)
    p.execute(probe)
    limit = probe.before_revision
    run = ProductiveRun(p.book(TEXT, *CLASS_WORDED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property],
                        revisions=lambda data: PHONE)
    p.execute(run, budgets=BudgetLimits(run=ResourceLimits(model_calls=limit)))
    check("no model call left for the revision: FAILED budget_exhausted, no call, within the limit, and still a Shape by the ladder",
          log_of(run)[0]["status"] == "FAILED" and log_of(run)[0]["reason_code"] == "budget_exhausted" and not run.revision_calls
          and run.state["budget_usage"]["run"]["model_calls"] == limit and unresolved(run))  # R3 needs evidence


# --- what the mutation run asked for ------------------------------------------------------------------------------------

def rules():
    def record(source="link", method="model_selection", links=("L:C1.M1#1",)):
        return {"selection": {"source": source, "link_ids": list(links), "target": {"kind": "CLASS", "uri": s.BOOK}},
                "decision": {"decided_by": {"method": method}}}
    def link(types, link_id="L:C1.M2#1"):
        return {"link_id": link_id, "entity_types": list(types), "uri": EX + "x", "outcome": "linked"}
    prop, klass = link(["datatype_property"]), link(["class"])
    check("a selection citing the changed link rests on it, a person's too",
          _selection_rests_on(record(), link(["datatype_property"], "L:C1.M1#1"), prop)
          and _selection_rests_on(record(method="human_selection"), link(["datatype_property"], "L:C1.M1#1"), prop))
    check("a configured target never moves", not _selection_rests_on(record("configured", "configuration", ()), klass, klass))
    check("a person's choice stands against a class it does not cite",
          not _selection_rests_on(record(method="human_selection"), klass, klass)
          and not _selection_rests_on(record("explicit", "human_clarification", ()), klass, klass))
    check("a class or individual changes the Selector's candidates; a property does not",
          _selection_rests_on(record(), klass, prop) and _selection_rests_on(record(), prop, klass)
          and _selection_rests_on(record(), prop, link(["individual"])) and not _selection_rests_on(record(), prop, prop))
    check("a best-effort selection reads every link", _selection_rests_on(record(method="automatic_best_effort"), prop, prop))

    state = {"constraints": [], "ontology_target_selections": [], "semantic_assumptions": [],
             "ontology_linking_results": [{"constraint_id": "C1", "mentions": [], "decisions": [],
                                           "links": [{"link_id": "L:C1.M2#2", "uri": PHONE, "outcome": "linked"}]}],
             "link_revision_log": [{"constraint_id": "C1", "nomination_driven": True, "new_link_id": "L:C1.M2#2", "mention_id": "C1.M2"}]}
    check("the audit reports an active nomination with no assumption",
          any(r["code"] == "unrecorded_material_decisions" for r in _completion_reasons(state)))
    state["link_revision_log"][0]["new_link_id"] = "L:C1.M2#1"
    check("  ... but not one a later revision superseded", not _completion_reasons(state))


def mutation_gaps():
    two = "Every Book must have a phone and an email."
    run = with_revision(Run(p.book(two, ("phone", "PROPERTY", None, ()), ("email", "PROPERTY", None, ())), ontology=ONTOLOGY,
                            grounder=[{"status": "SEMANTIC_GAP", "gaps": [
                                {"kind": "MISSING_TERM", "mention": m, "role": "property", "nominated": [], "detail": "d"}
                                for m in ("C1.M2", "C1.M3")]}, p.has_property]), lambda r: PHONE)
    p.execute(run)
    check("after a revision, the rest of that reading waits: no second request, and a gap the next reading drops is recorded",
          len(run.linker.requests) == 1 and p.review_with_shape(run) and p.assumptions(run, "INTERPRETATION"))

    text, links = "Every Book must have an author.", (("Book", "CLASS", s.BOOK, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT))
    run = Run(p.kit(text, *links), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M1", role="class"), p.has_property])
    run.models["ontology_linker"] = s.ScriptedModel(lambda m: {"candidate_ref": p._ref_of(m, s.BOOK), "rationale": "x"})
    p.execute(run)
    selection = run.state["ontology_target_selections"][0]["selection"]
    check("a best effort landing on the same URI: the selection stands and follows the new revision",
          selection["link_ids"] == ["L:C1.M1#2"] and selection["target"]["uri"] == s.BOOK and not run.state.get("system_error")
          and not any(h["constraint_id"] == "C1" for h in run.state.get("target_selection_history") or []))

    run = with_revision(Run(p.kit(text, *links), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M1", role="class"), p.has_property]),
                        lambda r: "same")
    g.hitl(run)
    g.answer(run, action="provide", supplied={"term": {"iri": NOVEL, "role": "class"}})
    check("a person's term replaces the target's link: the resume sends it to the Selector, which targets the new term",
          g.pending(run) is None and p.targets(run).get("targetClass") == NOVEL and not run.state.get("system_error")
          and run.state["ontology_target_selections"][0]["selection"]["link_ids"] == ["L:C1.M1#2"])

    run = ProductiveRun(p.book("Every Book must have an author and pages.", ("author", "PROPERTY", s.AUTHOR, s.OBJECT),
                               ("pages", "PROPERTY", s.PAGES, s.DATATYPE)), ontology=ONTOLOGY,
                        grounder=[p.term_gap("C1.M2", role="class"), lambda m: p.has_property(m)],
                        revisions=lambda data: ("no_link", "not_an_ontology_term"))
    p.execute(run)
    # The reading needs another role than the link's, so the Linker decides again (a same-role objection over the
    # candidates it already judged is no new evidence).
    check("linked -> no_link keeps the gap: a reading that then drops it is recorded, never READY",
          log_of(run)[0]["status"] == "REVISED" and not _is_linked(run, "C1.M2") and run.result.status == "REVIEW_REQUIRED"
          and p.assumptions(run, "INTERPRETATION"))

    terms = (("a phone", "PROPERTY", None, ()), ("a code", "PROPERTY", None, ()), ("a colour", "PROPERTY", None, ()), ("a weight", "PROPERTY", None, ()))
    many = "Every Book must have a phone and a code and a colour and a weight."
    run = with_revision(Run(p.book(many, *terms), ontology=ONTOLOGY,
                            grounder=[p.term_gap("C1.M2"), p.term_gap("C1.M3"), p.term_gap("C1.M4"), p.term_gap("C1.M5"), p.has_property]),
                        lambda r: "same")
    g.hitl(run)
    for iri in (PHONE, CODE, EMAIL):
        g.answer(run, action="provide", supplied={"term": {"iri": iri, "role": "property"}})
    check("the lifetime limit holds where only it can stop: the fourth request is refused, on the record, with no call",
          len(run.linker.requests) == 3 and [r["reason_code"] for r in log_of(run) if r["status"] == "REFUSED"] == ["revision_limit"])

    settled = "Every Book must have an emergency contact."
    run = Run(p.book(settled, *UNLINKED), ontology=ONTOLOGY, grounder=[])
    run.request = dataclasses.replace(run.request, semantic_clarifications=(SemanticClarificationInput(
        kind="TERM", selector={"mention_text": "emergency contact"}, answer={"iri": "http://other.example/phone", "role": "property", "external": True}),))
    p.execute(run, budgets=BudgetLimits(run=ResourceLimits(model_calls=3)))
    check("R3/R4 leaves a mention the request settled with an external term alone",
          next(l for l in links_of(run) if l["mention_id"] == "C1.M2")["outcome"] == "no_link" and bool(run.result.shape.strip()))


def code_review():
    whole = "Every Book must have a classification."
    run = ProductiveRun(p.kit(whole, (whole, "CLASS", s.BOOK, s.CLASS)), ontology=ONTOLOGY,
                        grounder=[{"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_VALUE", "phrase": "classification",
                                   "parameter": {"datatype": "STRING"}, "proposed_value": None, "detail": "d"}]}],
                        revisions=lambda data: None)
    p.execute(run)
    # R3 needs evidence. A property ranked against the whole constraint is
    # none, so R3 no longer adds one (FALLBACK_PROPERTY); what this check guarded (the target's link) still holds.
    check("R3 over a whole-text class mention does not supersede the target's link, no crash",
          not run.state.get("system_error") and any(l["uri"] == s.BOOK for l in links_of(run)))
    check("  ... and it fabricates no property from the whole text: no best-effort addition, no FALLBACK_PROPERTY",
          not any(r["source"] == "best_effort" for r in log_of(run))
          and not [a for a in p.assumptions(run, "TERM") if a["basis"]["origin"] == "FALLBACK_PROPERTY"])

    run = with_revision(Run(g.term_kit(), ontology=ONTOLOGY,
                            grounder=[p.term_gap("C1.M2"), {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": None,
                                      "phrase": "emergency contact", "role": "property", "nominated": [], "detail": "d"}]}]), lambda r: "same")
    g.hitl(run)
    g.answer(run, action="provide", supplied={"term": {"iri": PHONE, "role": "property"}})
    if g.pending(run):
        g.answer(run, action="decline")
    check("a phrase repeating a mention a person settled is that mention: nothing rebinds it, asked or not",
          next(l for l in links_of(run) if l["mention_id"] == "C1.M2")["uri"] == PHONE and p.paths(run) == {PHONE}
          and len(run.state["interaction_history"]) == 1)

    run = ProductiveRun(p.book(TEXT, *CLASS_WORDED), ontology=ONTOLOGY + f'<{s.NS}emergencyContact> a owl:DatatypeProperty ; rdfs:label "emergency contact" .\n',
                        grounder=[p.term_gap("C1.M2"), p.has_property], revisions=lambda data: f"{s.NS}emergencyContact")
    p.execute(run)
    check("a term in the shape namespace is no candidate of a revision, whichever channel found it",
          not any(c["uri"].startswith(s.NS) for c in run.revision_calls[0]["candidates"]) and log_of(run)[0]["status"] == "UNCHANGED"
          and f"{s.NS}emergencyContact" not in p.paths(run))

    both = "Every Book of a Person must have a phone and a code."
    terms = (("Book", "CLASS", s.BOOK, s.CLASS), ("Person", "CLASS", s.PERSON, s.CLASS), ("phone", "PROPERTY", None, ()), ("code", "PROPERTY", None, ()))
    run = with_revision(Run(p.kit(both, *terms), ontology=ONTOLOGY,
                            grounder=[p.term_gap("C1.M3"), p.term_gap("C1.M4"), p.term_gap("C1.M1", role="class"), p.has_property]), lambda r: "same")
    run.script(SELECTOR, pick("T1"), none("ambiguous_focus"))
    g.hitl(run)
    g.answer(run, action="provide", supplied={"term": {"iri": PHONE, "role": "property"}})
    g.answer(run, action="provide", supplied={"term": {"iri": CODE, "role": "property"}})
    g.answer(run, action="provide", supplied={"term": {"iri": NOVEL, "role": "class"}})
    check("a reselection keeps the limit of three questions per constraint: the target is settled without a fourth",
          g.pending(run) is None and len(run.state["interaction_history"]) == 3 and bool(run.result.shape.strip()))

    # R3 needs evidence; the nomination gives this best effort its evidence.
    run = Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.nominating("C1.M2", PHONE), p.has_property])
    p.execute(run)
    check("a best-effort revision emits the same event as any other", any(e["outcome"] == "link_revision" for e in run.state["execution_trace"]))


def scope_and_retirement():
    run = ProductiveRun(p.book(TEXT, *CLASS_WORDED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property],
                        revisions=lambda data: PHONE)
    p.execute(run, budgets=BudgetLimits(constraint=ResourceLimits(model_calls=5)))
    check("a revision is charged to its constraint: that scope's limit stops it, with no call",
          log_of(run)[0]["reason_code"] == "budget_exhausted" and not run.revision_calls
          and run.state["budget_usage"]["constraints"]["C1"]["model_calls"] == 5)

    linking = linking_of(TEXT, "emergency contact")
    revised = _completion_revision(linking, scope_text=TEXT, mention_id="C1.M1", phrase=None, uri=PHONE, role="property",
                                   graph=Graph().parse(data=ONTOLOGY, format="turtle"), method="linker_revision")
    assumption = {"assumption_id": "SA:C1:1", "constraint_id": "C1", "gap_id": "G:C1:MISSING_TERM:C1.M1", "kind": "TERM", "source": "ONTOLOGY_SUPPORTED",
                  "decision": {"term": {"iri": EMAIL, "role": "property", "mention_id": "C1.M1"}}, "basis": {}}
    state = {"constraints": [{"constraint_id": "C1", "text": TEXT}], "ontology_linking_results": [linking], "semantic_assumptions": [assumption]}
    update = System._link_changed(None, state, "C1", revised, source="link_revision")
    check("a revision by the Linker retires the TERM assumption of that mention, and says so",
          update["semantic_assumptions"] == [] and update["link_revision_log"][-1]["retired_assumptions"] == ["SA:C1:1"])
    update = System._link_changed(None, state, "C1", revised, source="best_effort")
    check("... one by best effort to another term replaces it (retired REPLACED, kept on the history; the "
          "caller records the new decision)",
          update["semantic_assumptions"] == [] and [(e["event"], e["assumption_id"], e["reason"])
                                                    for e in update["assumption_history"]] == [("RETIRED", "SA:C1:1", "REPLACED")])
    same = {**state, "semantic_assumptions": [{**assumption, "decision": {"term": {**assumption["decision"]["term"], "iri": PHONE}}}]}
    update = System._link_changed(None, same, "C1", revised, source="best_effort")
    check("  ... one by best effort to the same term retires nothing (the same decision stays one record)",
          "semantic_assumptions" not in update and "assumption_history" not in update)


def successive_runs():
    def fresh():
        return ProductiveRun(p.book(TEXT, *CLASS_WORDED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property], revisions=lambda data: PHONE)
    run = fresh()
    system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id, ontology_linker_runner_factory=run.linker_factory)
    first, state = system.generate_with_state(run.request)
    run.models["grounder"].replies += [p.term_gap("C1.M2"), p.has_property]
    run.models["decomposer"].replies += [{"constraints": [{"text": TEXT, "logical_operator": None}]}]
    second, again = system.generate_with_state(run.request)
    check("two runs of one system, even under one run id: the second owes nothing to the first's log, and asks the Linker again",
          first.shape == second.shape and second.status == "READY" and len(run.revision_calls) == 2 and len(again["link_revision_log"]) == 1
          and len(state["link_revision_log"]) == 1 and run.built == 2)


def linking_of(text, term):
    return s.linking(text, s.term(term, "PROPERTY", None, ()), cid="C1")


def _is_linked(run, mention):
    return next(l for l in links_of(run) if l["mention_id"] == mention)["outcome"] == "linked"


# --- budgets and bounds -----------------------------------------------------------------------------------------------

def budgets():
    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property]),
                        lambda r: _budget_error())
    p.execute(run)
    check("an exhausted budget is a FAILED record, class budget_exhausted; nothing resets, the ladder goes on",
          log_of(run)[0]["status"] == "FAILED" and log_of(run)[0]["reason_code"] == "budget_exhausted"
          and unresolved(run))  # R3 needs evidence
    # Rounds are a lifetime bound: a revision spends one, and an unbounded reader cannot loop.
    calls = []
    def forever(messages):
        calls.append(1)
        return p.term_gap("C1.M2")
    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[forever] * 30), lambda r: PHONE)
    p.execute(run)
    check("a reader that never stops asking: the loop ends within the lifetime rounds, with a Shape",
          bool(run.result.shape.strip()) and run.state["completion_rounds"]["C1"] <= 3 and len(calls) <= 8
          and run.result.status == "REVIEW_REQUIRED")


def _budget_error():
    return BudgetExhausted({"code": "budget_exhausted", "execution_id": "run-fixed", "component": "ontology_linker",
                            "constraint_id": "C1", "scope": "run", "resource": "model_calls", "limit": 1, "used": 1, "requested": 1})


# --- the three READY rules the user approved (2026-11-03), each as worded ---------------------------------------------

def approved_rules():
    # Rule 2, through a revision: the linked term a revision brings is a property the next reading leaves out.
    def pages_only(messages):
        ref = next(t["ref"] for t in grounder_input(messages)["authorized_terms"] if t["uri"] == s.PAGES)
        return {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": ref}]}}
    kit = p.book("Every Book must have pages and an emergency contact.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE), *UNLINKED)
    run = with_revision(Run(kit, ontology=ONTOLOGY, grounder=[p.term_gap("C1.M3"), pages_only]), lambda r: PHONE)
    p.execute(run)
    check("rule 2: a property a revision linked and the next reading leaves out is recorded by name, never a silent READY",
          log_of(run)[0]["status"] == "REVISED" and run.result.status == "REVIEW_REQUIRED"
          and [a["decision"]["detail"] for a in p.assumptions(run, "INTERPRETATION")]
          == ['The reading does not use the linked mention "emergency contact".'])

    # Rule 3: a person's term is in force, and with nothing else uncertain it is READY, given up front or in the loop.
    clarified = dataclasses.replace(Run(p.book(TEXT, *UNLINKED)).request, semantic_clarifications=(SemanticClarificationInput(
        kind="TERM", selector={"mention_text": "emergency contact"}, answer={"iri": PHONE, "role": "property"}),))
    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[p.has_property]), lambda r: EMAIL)
    run.request = dataclasses.replace(clarified, ontology=ONTOLOGY)
    p.execute(run)
    check("rule 3: a person's term given up front, nothing else uncertain: READY, the Linker never asked",
          run.result.status == "READY" and p.paths(run) == {PHONE} and not run.linker.requests and not p.assumptions(run))
    run = with_revision(Run(g.term_kit(), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.has_property]), lambda r: "same")
    g.hitl(run)
    g.answer(run, action="provide", supplied={"term": {"iri": PHONE, "role": "property"}})
    check("  ... and answered in the loop: READY over the person's term, no assumption",
          run.result.status == "READY" and p.paths(run) == {PHONE} and not p.assumptions(run))
    def objects(messages):
        return p.term_gap("C1.M2")
    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[objects] * 4), lambda r: EMAIL)
    run.request = dataclasses.replace(clarified, ontology=ONTOLOGY)
    p.execute(run)
    check("  ... a reading that keeps objecting replaces nothing: the person's term stays, no Linker call, never READY",
          not run.linker.requests and next(l for l in links_of(run) if l["mention_id"] == "C1.M2")["uri"] == PHONE
          and {r["source"] for r in log_of(run)} == {"human"} and p.review_with_shape(run))


# --- the consolidation review (read-only, 2026-11-03), reproduced before each fix ---------------------------------

def consolidation_review():
    def nominated(messages):
        return p.term_gap("C1.M2", nominated=[s.ref(messages, s.PAGES)])
    phrase_gap = {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": None, "phrase": "emergency contact",
                                                      "role": "property", "nominated": [], "detail": "please correct"}]}
    run = ProductiveRun(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[nominated, phrase_gap, p.has_property],
                        revisions=lambda data: s.PAGES)
    g.hitl(run)
    assumed = [a["assumption_id"] for a in p.assumptions(run, "TERM")] if run.result else \
        [a["assumption_id"] for a in run.state.get("semantic_assumptions") or [] if a["kind"] == "TERM"]
    g.answer(run, action="provide", supplied={"term": {"iri": PHONE, "role": "property"}})
    human = [r for r in log_of(run) if r["source"] == "human"]
    check("a person's term over a phrase gap on a mention replaces the nominated term's assumption too: READY, and the "
          "person's record names what it retired",
          assumed and next(l for l in links_of(run) if l["mention_id"] == "C1.M2")["uri"] == PHONE
          and not p.assumptions(run, "TERM") and run.result.status == "READY"
          and human and human[-1]["retired_assumptions"] == assumed)

    # Found by the mutation run of that fix: phrase gaps record their best-effort term with no mention id, and a person's
    # answer to another phrase used to retire every such assumption of the constraint.
    # Each phrase names its term ("contact phone", "mailing code" -> code), so the normal path's best effort has
    # evidence for both (before, "emergency contact" took an unsupported best effort; it now leaves the gap open).
    text = "Every Book must have a contact phone and a mailing code."
    both = {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_TERM", "mention": None, "phrase": phrase, "role": "property",
                                               "nominated": [], "detail": "d"} for phrase in ("contact phone", "mailing code")]}
    run = with_revision(Run(p.book(text), ontology=ONTOLOGY, grounder=[both, both, both, p.has_property, p.has_property]),
                        lambda r: "same")
    g.hitl(run)
    g.answer(run, action="decline")
    declined = [a["assumption_id"] for a in run.state.get("semantic_assumptions") or [] if a["kind"] == "TERM"]
    if g.pending(run):
        g.answer(run, action="provide", supplied={"term": {"iri": CODE, "role": "property"}})
    kept = [a["assumption_id"] for a in run.state.get("semantic_assumptions") or [] if a["kind"] == "TERM"]
    check("a person's answer on one phrase leaves the best-effort assumption of another phrase in force",
          len(declined) == 1 and kept == declined and run.result is not None and run.result.status != "READY")
    run = with_revision(Run(p.book(text), ontology=ONTOLOGY, grounder=[both, both, both, p.has_property, p.has_property]),
                        lambda r: "same")
    g.hitl(run)
    g.answer(run, action="decline")
    declined = [a["assumption_id"] for a in run.state.get("semantic_assumptions") or [] if a["kind"] == "TERM"]
    if g.pending(run):
        g.answer(run, action="provide", supplied={"term": {"iri": "http://other.example/code", "role": "property", "external": True}})
    check("  ... an external term on a phrase that is no mention as well",
          len(declined) == 1 and declined == [a["assumption_id"] for a in run.state.get("semantic_assumptions") or []
                                              if a["kind"] == "TERM"])

    # An external term over a phrase that is an existing mention settles that mention: its stale TERM assumption goes.
    run = ProductiveRun(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[nominated, phrase_gap, p.has_property],
                        revisions=lambda data: s.PAGES)
    g.hitl(run)
    g.answer(run, action="provide", supplied={"term": {"iri": "http://other.example/phone", "role": "property", "external": True}})
    check("an external term over a phrase gap on a mention retires that mention's TERM assumption; REVIEW_REQUIRED for the "
          "external term", not [a for a in run.state.get("semantic_assumptions") or [] if a["kind"] == "TERM"]
          and run.result is not None and run.result.status == "REVIEW_REQUIRED")


def context_builds(run, cid="C1"):
    """How many times the constraint's Initial Context was built."""
    return sum(e["node"] == "initial_context" and cid in e["constraint_ids"] and e["outcome"] == "READY"
               for e in run.state["execution_trace"])


def human_records(run):
    return [r for r in log_of(run) if r["source"] == "human"]


def reapplication():
    """REVIEWS-B prerequisite: a person's term already in force is never applied again when a reading
    objects to it once more; the reading is retried over the same links and the kept context. Same statuses, same Shapes."""
    clarified = (SemanticClarificationInput(kind="TERM", selector={"mention_text": "emergency contact"},
                                            answer={"iri": PHONE, "role": "property"}),)

    def objects(messages):
        return p.term_gap("C1.M2")

    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[objects, p.has_property]), lambda r: EMAIL)
    run.request = dataclasses.replace(run.request, semantic_clarifications=clarified, ontology=ONTOLOGY)
    p.execute(run)
    check("reapplication: a request term, one objection, then a reading: one person's record, the context built once, READY",
          len(human_records(run)) == 1 and context_builds(run) == 1 and grounder_calls(run) == 2
          and run.result.status == "READY" and p.paths(run) == {PHONE} and not run.linker.requests)

    run = with_revision(Run(g.term_kit(), ontology=ONTOLOGY, grounder=[p.term_gap("C1.M2"), p.term_gap("C1.M2"), p.has_property]),
                        lambda r: "same")
    g.hitl(run)
    g.answer(run, action="provide", supplied={"term": {"iri": PHONE, "role": "property"}})
    check("reapplication: a HITL term, one objection, then a reading: one person's record, READY over their term",
          [r["source"] for r in log_of(run)] == ["link_revision", "human"] and grounder_calls(run) == 3
          and run.result.status == "READY" and p.paths(run) == {PHONE})

    run = with_revision(Run(p.book(TEXT, *UNLINKED), ontology=ONTOLOGY, grounder=[objects] * 4), lambda r: EMAIL)
    run.request = dataclasses.replace(run.request, semantic_clarifications=clarified, ontology=ONTOLOGY)
    p.execute(run)
    check("reapplication: a reading that keeps objecting: the term is not applied again, the fallback still ends in a Shape",
          len(human_records(run)) == 1 and context_builds(run) == 1 and not run.linker.requests
          and next(l for l in links_of(run) if l["mention_id"] == "C1.M2")["uri"] == PHONE
          and run.result.status == "REVIEW_REQUIRED" and p.review_with_shape(run))


def main():
    reapplication()
    existing_defects()
    ladder()
    invalidation()
    people()
    hardening()
    end_to_end()
    rules()
    mutation_gaps()
    code_review()
    scope_and_retirement()
    successive_runs()
    budgets()
    approved_rules()
    consolidation_review()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
