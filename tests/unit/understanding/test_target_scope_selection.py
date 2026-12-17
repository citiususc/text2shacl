"""The Target Selector reads its focus evidence: the constraint's own linked classes and, when the constraint
inherits its requirement's opening frame, that frame's requirement-level link ``R.M1`` (the Ontology Linker's).

A  scope-based focus
   A1  a linked inherited scope with no competing local focus is the target, decided without a model
       (``deterministic_inherited_scope``), the scope link cited.
   A2  a linked local class in the subject position, not a restatement of the frame, overrides the scope: the scope is
       excluded from the candidates (``local_subject_override``), never offered.
   A3  an unlinked scope (``no_link``) is no candidate and makes no URI.
   A4  a constraint that restates the frame has no scope; scope links without an inherited scope are refused; a scope
       link to a URI a local candidate already offers is not offered twice.
B  property vs focus
   B1  a linked property is never a target candidate, beside a linked scope.
   B2  ``SUBJECTS_OF`` stays representable (configuration; the best-effort ladder when no class evidence exists).
   B3  property-only evidence is no target in the selector.
C  several focus candidates
   C1  local and scope candidates together go to the model, each with its origin; ``ambiguous_focus`` stays no target.
       Words the rule cannot explain in the subject position, or no subject position, are not settled by code.
   C2  one TargetSelection holds one target (multiple targets are a characterized limitation).
D  configuration
   D1  a configured target outranks a linked scope (no model, the scope not cited).
   D2  a configured property is never a target, and does not stop the scope rule.
P  provenance: the candidate ledger (offered / excluded with a reason, origin, link), the held scope link, the method.
V  admission: a scope-cited record is valid against its held scope link; a stale or forged one is refused; the
   grounding input carries the focus without making the scope link a condition term.
I  invalidation: a scope revision drops the selections it can change; a local class revision drops a scope selection.
H  HITL: a person can choose an offered scope candidate (bound by its link id), never an excluded one.
F  fallback: best effort only after no target; the offered scope class is the ladder's first class, never an excluded one.
X  the prompt: version 2, the inherited scope and each candidate's origin in the input.

Real catalog, indexes, Linker boundary and runner; fake mention / linker / selector models. No real model.

    python tests/unit/understanding/test_target_scope_selection.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

import text2shacl.understanding.target_selection.selector as selector_module  # noqa: E402
from text2shacl.runtime.human_interaction import target_choice_interaction  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.linking.node import OntologyLinkerAgent  # noqa: E402
from text2shacl.understanding.target_selection.node import (  # noqa: E402
    OntologyTargetSelectorAgent,
)
from text2shacl.understanding.requirement_decomposer import (  # noqa: E402
    atomic_constraints,
    attach_inherited_scopes,
)
from text2shacl.understanding.context.retrieval import context_retrieval_anchors  # noqa: E402
from text2shacl.understanding.context.seed import build_constraint_context_seed  # noqa: E402
from text2shacl.understanding.grounding.grounding_input import authorized_uris, build_constraint_grounding_input  # noqa: E402
from text2shacl.understanding.linking.decision import _completion_revision  # noqa: E402
from text2shacl.understanding.linking.runner import RetrievalPolicy, build_constraint_linking_runner  # noqa: E402
from text2shacl.understanding.target_selection.result import (  # noqa: E402
    TargetSelectionRecordError,
    constraint_target_selection,
    constraint_target_selection_input,
    validate_constraint_target_selection,
)
from text2shacl.understanding.target_selection.selector import (  # noqa: E402
    TargetSelectorInputError,
    assumed_target_selection,
    human_target_selection,
    select_target,
)

CHECKS = []
EX = "http://example.org/film#"
ONTOLOGY = """@prefix ex: <http://example.org/film#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Film a owl:Class ; rdfs:label "film"@en .
ex:Person a owl:Class ; rdfs:label "person"@en .
ex:Invoice a owl:Class ; rdfs:label "invoice"@en .
ex:Payment a owl:Class ; rdfs:label "payment"@en .
ex:title a owl:DatatypeProperty ; rdfs:label "title"@en .
ex:rating a owl:DatatypeProperty ; rdfs:label "rating"@en .
ex:director a owl:ObjectProperty ; rdfs:label "director"@en .
ex:amount a owl:DatatypeProperty ; rdfs:label "amount"@en .
ex:total a owl:DatatypeProperty ; rdfs:label "total"@en .
"""
REF = {"snapshot_id": "snap-film-1", "filename": "film.ttl", "format": "turtle"}
POLICY = RetrievalPolicy(lexical_limit=5, lexical_min_score=0.0, semantic_limit=None, semantic_min_score=None)

FILM = ("When defining a film, it must have a title. It must have at most one rating. It must have a director who is "
        "a person. This formula must be valid. The film must have a title. Its title is required.")
FILM_CONSTRAINTS = [("It must have a title.", None), ("It must have at most one rating.", None),
                    ("It must have a director who is a person.", None), ("This formula must be valid.", None),
                    ("The film must have a title.", None), ("Its title is required.", None)]
INVOICE = "When defining an invoice, each payment must have an amount. It must have a total. Each zork must have a total."
INVOICE_CONSTRAINTS = [("Each payment must have an amount.", None), ("It must have a total.", None),
                       ("Each zork must have a total.", None)]
GADGET = "When defining a qwxz gadget, it must have a title."
GADGET_CONSTRAINTS = [("It must have a title.", None)]
MOVIE = "When defining a film, it must cite another film."  # the scope's URI is also a local class (after the modal)
MOVIE_CONSTRAINTS = [("It must cite another film.", None)]

TERMS = {"It must have a title.": [("title", "PROPERTY")],
         "It must have at most one rating.": [("rating", "PROPERTY")],
         "It must have a director who is a person.": [("director", "PROPERTY"), ("person", "CLASS")],
         "This formula must be valid.": [],
         "The film must have a title.": [("film", "CLASS"), ("title", "PROPERTY")],
         "Its title is required.": [("title", "PROPERTY")],
         "Each payment must have an amount.": [("payment", "CLASS"), ("amount", "PROPERTY")],
         "It must have a total.": [("total", "PROPERTY")],
         "Each zork must have a total.": [("zork", "CLASS"), ("total", "PROPERTY")],
         "It must cite another film.": [("film", "CLASS")],
         "It must have a rating.": [("rating", "PROPERTY")]}
CHOICE = {"film": EX + "Film", "person": EX + "Person", "invoice": EX + "Invoice", "payment": EX + "Payment",
          "title": EX + "title", "rating": EX + "rating", "director": EX + "director", "amount": EX + "amount",
          "total": EX + "total"}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def safe(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - the check inspects the exception
        return exc


def payload(messages):
    content = messages[-1]["content"]
    return json.loads(content[content.rindex("INPUT\n") + len("INPUT\n"):])


class MentionModel:
    def invoke(self, messages):
        text = payload(messages)["scope_text"]
        return json.dumps({"mentions": [{"text": t, "start": text.index(t), "end": text.index(t) + len(t),
                                         "expected_kind": k} for t, k in TERMS[text]]})


class LinkerModel:
    def invoke(self, messages):
        data = payload(messages)
        uri = CHOICE.get(data["mention"]["text"])
        ref = next((c["candidate_ref"] for c in data["candidates"] if c["uri"] == uri), None)
        if ref is None:
            return json.dumps({"outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
                               "rationale": "no candidate fits"})
        return json.dumps({"outcome": "linked", "candidate_ref": ref, "no_link_reason": None, "rationale": "it fits"})


class Selector:
    """A target-selector model: records each payload; ``answer(payload)`` gives the reply object."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def invoke(self, messages):
        data = payload(messages)
        self.calls.append(data)
        return json.dumps(self.answer(data))


def pick(origin=None, text=None):
    def answer(data):
        found = next(c for c in data["target_candidates"]
                     if (origin is None or c.get("origin") == origin) and (text is None or c["text"] == text))
        return {"target_ref": found["target_ref"], "no_target_reason": None, "rationale": "chosen"}
    return answer


def none(reason):
    return lambda data: {"target_ref": None, "no_target_reason": reason, "rationale": "none"}


def configured(role, uri, n=1):
    return {"role": role, "uri": uri, "scope": {"type": "requirement"},
            "config_path": f"input.target.{'iri' if role == 'target' else 'property_iri'}", "evidence_id": f"ev:run-t9:{n}"}


def graph():
    return Graph().parse(data=ONTOLOGY, format="turtle")


def constraints_of(requirement, pairs):
    found = atomic_constraints(requirement, pairs)
    attach_inherited_scopes(requirement, found)
    for n, constraint in enumerate(found, 1):
        constraint["constraint_id"] = f"C{n}"
    return found


def linked(requirement, pairs):
    """The real Linker node over the constraints: (constraints by id, state)."""
    constraints = constraints_of(requirement, pairs)
    agent = OntologyLinkerAgent(build_constraint_linking_runner(graph(), execution_id="run-t9", ontology_ref=REF,
                                                                mention_model=MentionModel(),
                                                                linker_model=LinkerModel(), retrieval=POLICY))
    state = {"constraints": constraints, "execution_trace": [], "constraint_execution_failures": [],
             "ontology_graph": graph(), "run_id": "run-t9"}
    system = system_module.FullWorkflow(models={"default": None})
    update = system._link_ontology(state, {"configurable": {"agents": {"ontology_linker": agent}, "recorder": None}})
    state = {**state, **update}
    return {c["constraint_id"]: c for c in constraints}, state


def selection_input(cs, state, cid):
    linking = {r["constraint_id"]: r for r in state["ontology_linking_results"]}[cid]
    return constraint_target_selection_input(cs[cid], linking, state.get("requirement_linking_results") or ())


def run_select(si, model=None, **extra):
    """select_target with the evidence (inherited scope, scope links), or the exception."""
    return safe(select_target, si.linking_result, scope_text=si.scope_text, model=model,
                inherited_scope=si.inherited_scope, scope_links=si.scope_links, **extra)


def ok(result):
    return not isinstance(result, Exception)


def ledger(result):
    return list(getattr(result, "candidates", None) or ())


def record_of(cid, result):
    return safe(constraint_target_selection, cid, result) if ok(result) else result


def main() -> int:
    a_checks()
    b_checks()
    c_checks()
    d_checks()
    p_checks()
    v_checks()
    i_checks()
    h_checks()
    f_checks()
    g_checks()
    r_checks()
    x_checks()
    passed = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


# -- A -----------------------------------------------------------------------------------------------------------------

def a_checks():
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    si = selection_input(cs, state, "C1")
    check("setup: C1 'It must have a title.' inherits 'a film'; R.M1 'film' is linked to ex:Film (L:R.M1#1)",
          si.inherited_scope is not None and [(s["link"]["link_id"], s["link"]["uri"]) for s in si.scope_links]
          == [("L:R.M1#1", EX + "Film")])
    result = run_select(si, model=None)
    selection = getattr(result, "selection", {}) or {}
    decision = getattr(result, "decision", {}) or {}
    check("A1 a linked inherited scope with no competing local focus is the target: targetClass ex:Film, no model",
          ok(result) and selection.get("target") == {"kind": "CLASS", "uri": EX + "Film"})
    check("A1 decided by code (deterministic_inherited_scope), citing the scope link L:R.M1#1, source link",
          ok(result) and decision["decided_by"]["method"] == "deterministic_inherited_scope"
          and decision["decided_by"]["model_call_ref"] is None and selection["link_ids"] == ["L:R.M1#1"]
          and decision["from_link_ids"] == ["L:R.M1#1"] and selection["source"] == "link")
    model = Selector(pick())
    again = run_select(si, model=model)
    check("A1 the model is not called to repeat an obvious decision (a model given, no call)",
          ok(again) and not model.calls and again.selection == result.selection)
    si6 = selection_input(cs, state, "C6")
    check("A1 'Its title is required.' (no modal: no subject position the rule can read) is not settled by code: the "
          "scope candidate goes to the model",
          ok(run_select(si6, model=(m6 := Selector(pick("inherited_scope"))))) and len(m6.calls) == 1
          and [c.get("origin") for c in m6.calls[0]["target_candidates"]] == ["inherited_scope"])

    ics, istate = linked(INVOICE, INVOICE_CONSTRAINTS)
    si1 = selection_input(ics, istate, "C1")
    model = Selector(pick())
    result = run_select(si1, model=model)
    offered = model.calls[0]["target_candidates"] if model.calls else []
    check("setup: 'Each payment must have an amount.' inherits 'an invoice' (R.M1 -> ex:Invoice) and links payment "
          "-> ex:Payment locally", [s["link"]["uri"] for s in si1.scope_links] == [EX + "Invoice"])
    check("A2 a linked local class in the subject position overrides the inherited scope: the model sees ex:Payment "
          "only, never ex:Invoice", [c["uri"] for c in offered] == [EX + "Payment"])
    check("A2 the selection is ex:Payment, citing the local link", ok(result)
          and result.selection["target"] == {"kind": "CLASS", "uri": EX + "Payment"}
          and result.selection["link_ids"] == ["L:C1.M1#1"])
    excluded = [e for e in ledger(result) if e.get("origin") == "inherited_scope"]
    check("A2 the scope candidate is recorded as excluded, reason local_subject_override",
          [(e.get("uri"), e.get("status"), e.get("reason")) for e in excluded]
          == [(EX + "Invoice", "excluded", "local_subject_override")])
    si3 = selection_input(ics, istate, "C3")
    model = Selector(none("not_mentioned"))
    result = run_select(si3, model=model)
    check("A2 an unlinked explicit subject ('Each zork must ...') blocks the code decision: the scope goes to the model "
          "with the text, and the model's no target stands", ok(result) and len(model.calls) == 1
          and result.selection["target"] is None and result.selection["none_reason"] == "not_mentioned")

    gcs, gstate = linked(GADGET, GADGET_CONSTRAINTS)
    sig = selection_input(gcs, gstate, "C1")
    result = run_select(sig, model=None)
    check("setup: R.M1 'qwxz gadget' is the Linker's no_link", [s["link"]["outcome"] for s in sig.scope_links]
          == ["no_link"])
    check("A3 an unlinked scope is no candidate: no target, deterministic_no_candidates, no URI anywhere",
          ok(result) and result.selection["target"] is None
          and result.decision["decided_by"]["method"] == "deterministic_no_candidates"
          and "qwxz" not in json.dumps([result.selection, result.decision]).lower())
    check("A3 the ledger records the unlinked scope as excluded (no_link), with no URI",
          [(e.get("origin"), e.get("uri"), e.get("status"), e.get("reason")) for e in ledger(result)]
          == [("inherited_scope", None, "excluded", "no_link")])

    si5 = selection_input(cs, state, "C5")
    model = Selector(pick())
    result = run_select(si5, model=model)
    check("A4 'The film must have a title.' restates the frame: no inherited scope, no scope candidate; the local film "
          "is the model's only candidate", si5.inherited_scope is None and si5.scope_links == ()
          and [c["uri"] for c in (model.calls[0]["target_candidates"] if model.calls else [])] == [EX + "Film"])
    refused = safe(select_target, si.linking_result, scope_text=si.scope_text, model=None, inherited_scope=None,
                   scope_links=si.scope_links)
    check("A4 scope links without an inherited scope are refused before anything is decided (applicability)",
          isinstance(refused, TargetSelectorInputError))
    mcs, mstate = linked(MOVIE, MOVIE_CONSTRAINTS)
    sim = selection_input(mcs, mstate, "C1")
    model = Selector(pick())
    result = run_select(sim, model=model)
    check("A4 a scope link to a URI a local candidate already offers is not offered twice (excluded same_uri_as_local)",
          sim.scope_links and [c["uri"] for c in (model.calls[0]["target_candidates"] if model.calls else [])]
          == [EX + "Film"] and [e.get("reason") for e in ledger(result) if e.get("origin") == "inherited_scope"]
          == ["same_uri_as_local"])


# -- B -----------------------------------------------------------------------------------------------------------------

def b_checks():
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    si = selection_input(cs, state, "C2")
    result = run_select(si, model=None)
    check("B1 scope film linked, local property rating linked: ex:Film is the target, never rating",
          ok(result) and result.selection["target"] == {"kind": "CLASS", "uri": EX + "Film"})
    check("B1 rating is no candidate at all (the ledger lists classes only; no SUBJECTS_OF)",
          ok(result) and all(e.get("uri") != EX + "rating" for e in ledger(result)))
    term = configured("target", EX + "rating")
    result = safe(select_target, si.linking_result, scope_text=si.scope_text, model=None, configured_terms=[term],
                  configured_target_kind="SUBJECTS_OF", inherited_scope=si.inherited_scope, scope_links=si.scope_links)
    check("B2 a configured SUBJECTS_OF target stays representable and wins (targetSubjectsOf ex:rating)",
          ok(result) and result.selection["target"] == {"kind": "SUBJECTS_OF", "uri": EX + "rating"}
          and result.selection["source"] == "configured")
    nocs, nostate = linked("Every film must have a title. It must have a rating.",
                           [("It must have a rating.", None)])
    sin = selection_input(nocs, nostate, "C1")
    result = run_select(sin, model=None)
    check("B3 property-only evidence (no scope, no class) is no target in the selector (no forced SUBJECTS_OF)",
          ok(result) and result.selection["target"] is None and sin.scope_links == ())
    fallback = safe(assumed_target_selection, sin.linking_result, scope_text=sin.scope_text, graph=graph(),
                    previous=result.selection if ok(result) else None)
    check("B2 the best-effort ladder still yields targetSubjectsOf when nothing better exists (T3, an assumption)",
          isinstance(fallback, tuple) and fallback[1] == "T3"
          and fallback[0].selection["target"] == {"kind": "SUBJECTS_OF", "uri": EX + "rating"})


# -- C -----------------------------------------------------------------------------------------------------------------

def c_checks():
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    si = selection_input(cs, state, "C3")
    model = Selector(none("ambiguous_focus"))
    result = run_select(si, model=model)
    offered = model.calls[0]["target_candidates"] if model.calls else []
    check("C1 a local class (person) and the linked scope (film) both go to the model, each with its origin",
          [(c["uri"], c.get("origin")) for c in offered]
          == [(EX + "Person", "constraint_text"), (EX + "Film", "inherited_scope")])
    check("C1 ambiguous_focus stays no target (never the first candidate)",
          ok(result) and result.selection["target"] is None and result.selection["none_reason"] == "ambiguous_focus")
    result = run_select(si, model=Selector(pick("inherited_scope")))
    check("C1 the model may choose the scope candidate: ex:Film, citing L:R.M1#1, model_selection",
          ok(result) and result.selection["target"] == {"kind": "CLASS", "uri": EX + "Film"}
          and result.selection["link_ids"] == ["L:R.M1#1"]
          and result.decision["decided_by"]["method"] == "model_selection")
    si4 = selection_input(cs, state, "C4")
    model = Selector(pick("inherited_scope"))
    result = run_select(si4, model=model)
    check("C1 words the rule cannot explain in the subject position ('This formula must ...') go to the model",
          ok(result) and len(model.calls) == 1)
    record = record_of("C3", run_select(si, model=Selector(pick("inherited_scope"))))
    forged = copy.deepcopy(record) if isinstance(record, dict) else {}
    if forged:
        forged["selection"]["target"] = [forged["selection"]["target"], {"kind": "CLASS", "uri": EX + "Person"}]
    check("C2 one TargetSelection holds one target: a list of targets is refused by the record validator",
          isinstance(safe(validate_constraint_target_selection, forged), TargetSelectionRecordError))


# -- D -----------------------------------------------------------------------------------------------------------------

def d_checks():
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    si = selection_input(cs, state, "C1")
    target = configured("target", EX + "Person")
    model = Selector(pick())
    result = safe(select_target, si.linking_result, scope_text=si.scope_text, model=model, configured_terms=[target],
                  configured_target_kind="CLASS", inherited_scope=si.inherited_scope, scope_links=si.scope_links)
    check("D1 a configured target outranks a linked scope: ex:Person, configuration, no model, no scope link cited",
          ok(result) and result.selection["target"] == {"kind": "CLASS", "uri": EX + "Person"}
          and result.decision["decided_by"]["method"] == "configuration" and not model.calls
          and result.selection["link_ids"] == [])
    prop = configured("property", EX + "title", n=2)
    result = safe(select_target, si.linking_result, scope_text=si.scope_text, model=None, configured_terms=[prop],
                  inherited_scope=si.inherited_scope, scope_links=si.scope_links)
    check("D2 a configured property is never a target and does not stop the scope rule: ex:Film",
          ok(result) and result.selection["target"] == {"kind": "CLASS", "uri": EX + "Film"}
          and result.selection["configured_term"] is None)


# -- P -----------------------------------------------------------------------------------------------------------------

def p_checks():
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    si = selection_input(cs, state, "C1")
    record = record_of("C1", run_select(si, model=None))
    good = isinstance(record, dict)
    entries = (record or {}).get("candidates") if good else None
    check("P the record keeps the candidate ledger: the scope candidate offered, origin inherited_scope, its mention "
          "R.M1, link L:R.M1#1, URI ex:Film",
          good and [(e.get("origin"), e.get("mention_id"), e.get("link_id"), e.get("uri"), e.get("status"))
                    for e in entries or []] == [("inherited_scope", "R.M1", "L:R.M1#1", EX + "Film", "offered")])
    held = (record or {}).get("scope_links") if good else None
    check("P the record holds exactly the scope link it cites (requirement_ref, R.M1, the active link)",
          good and [(s["requirement_ref"], s["mention"]["mention_id"], s["link"]["link_id"]) for s in held or []]
          == [(si.scope_links[0]["requirement_ref"], "R.M1", "L:R.M1#1")])
    check("P the decision says how: the inherited-scope rule passed (policy check), with a code rationale",
          good and {"rule_id": "inherited_scope_focus", "passed": True} in record["decision"]["policy_checks"]
          and "R.M1" in (record["decision"]["rationale"] or ""))
    si2 = selection_input(*linked(INVOICE, INVOICE_CONSTRAINTS), "C1")
    SCOPE_OF_EXCLUDED[:] = list(si2.scope_links)
    record = record_of("C1", run_select(si2, model=Selector(pick())))
    check("P a local selection keeps its ledger too: local offered, scope excluded with its reason; no scope link held",
          isinstance(record, dict) and [(e.get("origin"), e.get("status")) for e in record.get("candidates") or []]
          == [("constraint_text", "offered"), ("inherited_scope", "excluded")] and not record.get("scope_links"))
    check("P (mutation) a record with a ledger entry of unknown origin is refused",
          isinstance(record, dict) and isinstance(safe(validate_constraint_target_selection, _tamper(record, "origin", "guess")),
                                                  TargetSelectionRecordError))
    check("P (mutation) a record citing a link the ledger excluded is refused",
          isinstance(record, dict)
          and isinstance(safe(validate_constraint_target_selection, _cite_excluded(record)), TargetSelectionRecordError))


SCOPE_OF_EXCLUDED = []


def _tamper(record, key, value):
    forged = copy.deepcopy(record)
    if forged.get("candidates"):
        forged["candidates"][0][key] = value
    return forged


def _cite_excluded(record):
    forged = copy.deepcopy(record)
    scope = next((e for e in forged.get("candidates") or [] if e["status"] == "excluded"), None)
    if scope is None:
        return forged
    forged["selection"]["link_ids"] = [scope["link_id"]]
    forged["decision"]["from_link_ids"] = [scope["link_id"]]
    forged["selection"]["target"] = {"kind": "CLASS", "uri": scope["uri"]}
    forged["decision"]["target_uri"] = scope["uri"]
    # Held too, so that only the ledger (offered vs excluded) can refuse it.
    forged["scope_links"] = [copy.deepcopy(dict(s)) for s in SCOPE_OF_EXCLUDED]
    return forged


# -- V -----------------------------------------------------------------------------------------------------------------

def v_checks():
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    view = system_module._view(state, "C1")

    def runner(selection_input):
        return run_select(selection_input, model=None)

    update = OntologyTargetSelectorAgent(runner)(view)
    records = update.get("ontology_target_selections") or []
    check("V the Target Selector node admits a scope-cited record (valid against the constraint's scope links)",
          len(records) == 1 and not update.get("ontology_target_selection_errors")
          and records[0]["selection"]["link_ids"] == ["L:R.M1#1"])
    linking = {r["constraint_id"]: r for r in state["ontology_linking_results"]}["C1"]
    record = records[0] if records else None
    check("V a scope-cited record is valid against the local linking result and its held scope link",
          record is not None and ok(safe(validate_constraint_target_selection, record, linking_result=linking)))
    if record is not None:
        stale = copy.deepcopy(state["requirement_linking_results"][0]["links"][0])
        stale.update({"link_id": "L:R.M1#2", "revision": 2, "supersedes": "L:R.M1#1"})
        current = ({"requirement_ref": record["scope_links"][0]["requirement_ref"],
                    "mention": record["scope_links"][0]["mention"], "link": stale},)
        check("V (mutation 9) a record whose held scope link is not the requirement's active one is refused (stale)",
              isinstance(safe(validate_constraint_target_selection, record, linking_result=linking, scope_links=current),
                         TargetSelectionRecordError))
        forged = copy.deepcopy(record)
        forged["scope_links"] = []
        check("V a scope-cited record without its held scope link is refused (nothing resolves the citation)",
              isinstance(safe(validate_constraint_target_selection, forged, linking_result=linking),
                         TargetSelectionRecordError))
        grounding = safe(build_constraint_grounding_input, constraint=cs["C1"], linking_result=linking,
                         target_selection=record, configured_terms=[])
        check("V the grounding input carries the scope focus (target ex:Film) and admits it",
              isinstance(grounding, dict)
              and grounding["target_selection"]["selection"]["target"] == {"kind": "CLASS", "uri": EX + "Film"})
        check("V (mutation) the grounding input does not carry the Selector's candidate ledger",
              isinstance(grounding, dict) and "candidates" not in grounding["target_selection"])
        check("V the scope link is not a condition term: not among the grounding mentions/links, ex:Film not authorized",
              isinstance(grounding, dict) and "R.M" not in json.dumps([grounding["mentions"], grounding["links"]])
              and EX + "Film" not in authorized_uris(grounding))
        seed = build_constraint_context_seed(constraint=cs["C1"], linking_result=linking)
        anchors = safe(context_retrieval_anchors, context_seed=seed, target_selection=record)
        check("V Initial Context anchors on the scope focus (ex:Film), sourced to the selection, not as a local link",
              isinstance(anchors, list) and any(a["uri"] == EX + "Film" and all(s["source"] != "link" for s in a["sources"])
                                                for a in anchors))
    ics, istate = linked(INVOICE, INVOICE_CONSTRAINTS)
    model = Selector(pick())
    other = OntologyTargetSelectorAgent(lambda s: select_target(
        s.linking_result, scope_text=s.scope_text, model=model, inherited_scope=s.inherited_scope,
        scope_links=s.scope_links))(system_module._view(istate, "C1"))
    check("V the node still admits a local selection with its ledger",
          len(other.get("ontology_target_selections") or []) == 1)


# -- I -----------------------------------------------------------------------------------------------------------------

def _revised_scope(state, uri):
    from text2shacl.ontology.retrieval.combination import combine_candidate_retrievals
    from text2shacl.ontology.retrieval.candidates import EXACT_NORMALIZATION_VERSION, ExactRetrieval
    from text2shacl.understanding.linking.decision import finalize_link_selection
    from text2shacl.understanding.linking.result import supersede_requirement_link
    record = state["requirement_linking_results"][0]
    mention = record["mentions"][0]
    candidates = [{"mention_id": "R.M1", "uri": u, "entity_types": ["class"], "display": {"qname": None, "label": None},
                   "retrieval_evidence": [{"method": "exact", "score": 1.0, "matched_text": mention["text"],
                                           "matched_source": "annotation", "evidence_id": None,
                                           "method_version": EXACT_NORMALIZATION_VERSION}]}
                  for u in sorted({EX + "Film", EX + "Person"})]
    combined = combine_candidate_retrievals([ExactRetrieval(
        {"mention_id": "R.M1", "methods_run": [{"method": "exact", "truncated": False}], "candidates": candidates},
        (), ())])
    proposal = {"outcome": "linked", "uri": uri, "evidence_ids": [], "rationale": "revised", "no_link_reason": None}
    selection = finalize_link_selection(mention, combined, proposal, scope_text=FILM, decision_id="D:link:R.M1#2",
                                        revision=2, supersedes="L:R.M1#1", decision_method="linker_revision")
    return supersede_requirement_link(record, selection, scope_text=FILM)


def i_checks():
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    selections = {}
    for cid, model in (("C1", None), ("C3", Selector(none("ambiguous_focus"))), ("C5", Selector(pick()))):
        result = run_select(selection_input(cs, state, cid), model=model)
        selections[cid] = record_of(cid, result)
    good = all(isinstance(r, dict) for r in selections.values())
    current = {**state, "ontology_target_selections": list(selections.values()) if good else [],
               "ontology_contexts": [{"constraint_id": c} for c in ("C1", "C3", "C5")]}
    revised = safe(_revised_scope, state, EX + "Person")
    update = safe(system_module._scope_link_update, current, revised) if good and isinstance(revised, dict) else None
    after = {**current, **update} if isinstance(update, dict) else {}
    kept = [s["constraint_id"] for s in after.get("ontology_target_selections") or []]
    check("I a scope revision drops the selection citing the superseded scope link (C1, ex:Film)",
          isinstance(update, dict) and "C1" not in kept)
    check("I ... and a no-target selection of an inheriting constraint, which the new scope link can change (C3)",
          isinstance(update, dict) and "C3" not in kept)
    check("I ... but not a constraint that does not inherit the scope (C5 keeps its selection)",
          isinstance(update, dict) and "C5" in kept)
    log = (after.get("link_revision_log") or [{}])[-1]
    check("I the requirement-level revision log names both dependents",
          sorted(log.get("dependents") or []) == ["C1", "C3"])

    # A local revision under a scope selection: a class link appearing in the text can change the focus.
    gcs, gstate = linked(FILM, FILM_CONSTRAINTS)
    si = selection_input(gcs, gstate, "C1")
    record = record_of("C1", run_select(si, model=None))
    if isinstance(record, dict):
        linking = si.linking_result
        revised_local = _completion_revision(linking, scope_text=si.scope_text, mention_id="C1.M1", phrase=None,
                                             uri=EX + "Person", role="class", graph=graph(), method="linker_revision")
        local_state = {"constraints": [gcs["C1"]], "ontology_linking_results": [linking],
                       "ontology_target_selections": [record], "requirement_linking_results":
                           gstate["requirement_linking_results"], "ontology_contexts": [{"constraint_id": "C1"}]}
        update = safe(system_module.FullWorkflow._link_changed, None, local_state, "C1",
                      revised_local, source="link_revision")
        check("I (mutation 10) a local link revised to a class drops a scope-based selection (the Selector decides "
              "again)", isinstance(update, dict) and not [s for s in update.get("ontology_target_selections", [record])
                                                          if s["constraint_id"] == "C1"])
    else:
        check("I (mutation 10) a local link revised to a class drops a scope-based selection", False)


# -- H -----------------------------------------------------------------------------------------------------------------

def h_checks():
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    si = selection_input(cs, state, "C3")
    result = run_select(si, model=Selector(none("ambiguous_focus")))
    record = record_of("C3", result)
    pending = safe(target_choice_interaction, "run-t9", 1, cs["C3"], si.linking_result, record,
                   scope_links=si.scope_links) if isinstance(record, dict) else None
    bindings = pending.get("bindings") if isinstance(pending, dict) else None
    check("H the choose_target interaction offers the offered scope candidate beside the local one (bound to L:R.M1#1)",
          isinstance(bindings, dict) and sorted(bindings.values()) == ["L:C3.M2#1", "L:R.M1#1"])
    chosen = safe(human_target_selection, si.linking_result, scope_text=si.scope_text,
                  previous=record["selection"] if isinstance(record, dict) else {}, link_id="L:R.M1#1",
                  interaction_id="HI:run-t9:1", scope_links=si.scope_links, inherited_scope=si.inherited_scope)
    check("H a person can choose the scope candidate: ex:Film, human_selection, citing L:R.M1#1, scope link held",
          ok(chosen) and chosen.selection["target"] == {"kind": "CLASS", "uri": EX + "Film"}
          and chosen.decision["decided_by"]["method"] == "human_selection" and chosen.selection["link_ids"] == ["L:R.M1#1"]
          and isinstance(record_of("C3", chosen), dict) and record_of("C3", chosen).get("scope_links"))
    check("H without the scope links in force, the same choice is refused (no authority from the interaction)",
          isinstance(safe(human_target_selection, si.linking_result, scope_text=si.scope_text,
                          previous=record["selection"] if isinstance(record, dict) else {}, link_id="L:R.M1#1",
                          interaction_id="HI:run-t9:1"), TargetSelectorInputError))
    ics, istate = linked(INVOICE, INVOICE_CONSTRAINTS)
    si1 = selection_input(ics, istate, "C1")
    record = record_of("C1", run_select(si1, model=Selector(none("not_mentioned"))))
    check("H an excluded scope candidate (local subject override) is neither offered nor choosable",
          isinstance(record, dict)
          and "L:R.M1#1" not in json.dumps(_bindings(safe(target_choice_interaction, "run-t9", 1, ics["C1"],
                                                          si1.linking_result, record, scope_links=si1.scope_links)))
          and isinstance(safe(human_target_selection, si1.linking_result, scope_text=si1.scope_text,
                              previous=record["selection"], link_id="L:R.M1#1", interaction_id="HI:run-t9:1",
                              scope_links=si1.scope_links, inherited_scope=si1.inherited_scope),
                         TargetSelectorInputError))


def _bindings(pending):
    return pending.get("bindings") if isinstance(pending, dict) else ("refused" if isinstance(pending, Exception) else {})


# -- F -----------------------------------------------------------------------------------------------------------------

def f_checks():
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    si = selection_input(cs, state, "C4")
    result = run_select(si, model=Selector(none("not_mentioned")))
    fallback = safe(assumed_target_selection, si.linking_result, scope_text=si.scope_text, graph=graph(),
                    previous=result.selection if ok(result) else None, scope_links=si.scope_links,
                    inherited_scope=si.inherited_scope)
    check("F after a no target, the best-effort ladder's T1 takes the offered scope class (ex:Film), not T3/rdf:type",
          isinstance(fallback, tuple) and fallback[1] == "T1"
          and fallback[0].selection["target"] == {"kind": "CLASS", "uri": EX + "Film"})
    ics, istate = linked(INVOICE, INVOICE_CONSTRAINTS)
    si3 = selection_input(ics, istate, "C1")
    result = run_select(si3, model=Selector(none("not_mentioned")))
    fallback = safe(assumed_target_selection, si3.linking_result, scope_text=si3.scope_text, graph=graph(),
                    previous=result.selection if ok(result) else None, scope_links=si3.scope_links,
                    inherited_scope=si3.inherited_scope)
    check("F an excluded scope (local subject override) is never the ladder's choice",
          isinstance(fallback, tuple) and (fallback[0] is None or fallback[0].selection["target"]["uri"] != EX + "Invoice"))
    source = open(os.path.join(REPO, "src", "text2shacl", "workflows/full/workflow.py"),
                  encoding="utf-8").read()
    body = source[source.index("    def _select_ontology_target(self"):source.index("    def _suspension(self")]
    check("F (mutation 12) best effort runs only for a constraint left without a target: a selected target is kept",
          'if selected and selected["selection"]["target"] is not None:\n                continue' in body)


# -- G: the Grounder and the post-grounding authority consume the selected focus, never another -----------------

def g_checks():
    from text2shacl.generation.validation.authority import (
        InconsistentTarget, grounding_authority)
    from text2shacl.generation.critic.agent import _target_block
    from text2shacl.understanding.grounding.grounder import ground_constraint, grounding_evidence
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    si = selection_input(cs, state, "C1")
    record = record_of("C1", run_select(si, model=None))
    grounding = safe(build_constraint_grounding_input, constraint=cs["C1"], linking_result=si.linking_result,
                     target_selection=record, configured_terms=[]) if isinstance(record, dict) else None

    class Model:
        def __init__(self):
            self.calls = []

        def invoke(self, messages):
            self.calls.append(payload(messages))
            ref = next(t["ref"] for t in self.calls[-1]["authorized_terms"] if t["uri"] == EX + "title")
            return json.dumps({"status": "GROUNDED", "expression": {
                "kind": "CARDINALITY", "path": [{"property": ref, "inverse": False}], "min_count": 1}})

    model = Model()
    execution = safe(ground_constraint, grounding, model=model, evidence=grounding_evidence({"entities": [], "facts": []})) \
        if isinstance(grounding, dict) else None
    meaning = ((getattr(execution, "outcome", None) or {}).get("semantic_constraint") or {})
    check("G the Grounder grounds on the scope focus the Selector chose: ex:Film, CLASS, origin INHERITED_SCOPE, no "
          "mention of the constraint", meaning.get("focus") == {"entity_iri": EX + "Film", "mention_id": None,
                                                                "supporting_fact_ids": [], "target_kind": "CLASS",
                                                                "origin": "INHERITED_SCOPE"})
    check("G the Grounder's model is told the focus (ex:Film, no ref) and never asked for one: the scope class is no "
          "authorized term",
          bool(model.calls) and all(t["uri"] != EX + "Film" for t in model.calls[0]["authorized_terms"])
          and model.calls[0]["focus"] == {"ref": None, "uri": EX + "Film", "kind": "CLASS"})
    authority = safe(grounding_authority, grounding, None, getattr(execution, "outcome", None)) \
        if isinstance(grounding, dict) else None
    check("G the post-grounding authority accepts that focus (target ex:Film, INHERITED_SCOPE, no mention)",
          not isinstance(authority, Exception) and authority is not None
          and (authority.target["iri"], authority.target["origin"], authority.target["mention_id"])
          == (EX + "Film", "INHERITED_SCOPE", None))
    block = safe(_target_block, authority) if not isinstance(authority, Exception) and authority else None
    check("G the Critic is shown that target with its provenance (inherited scope, no mention)",
          isinstance(block, dict) and block.get("origin") == "INHERITED_SCOPE" and block.get("mention_id") is None)
    if isinstance(execution, object) and meaning:
        forged = copy.deepcopy(execution.outcome)
        forged["semantic_constraint"]["focus"]["entity_iri"] = EX + "Person"
        check("G (mutation 15) a meaning whose focus is not the selection's target is refused by the authority",
              isinstance(safe(grounding_authority, grounding, None, forged), InconsistentTarget))
    else:
        check("G (mutation 15) a meaning whose focus is not the selection's target is refused by the authority", False)

    # A local same-URI revision under a scope-informed selection: the ledger follows the revised link too.
    ics, istate = linked(INVOICE, INVOICE_CONSTRAINTS)
    si1 = selection_input(ics, istate, "C1")
    record = record_of("C1", run_select(si1, model=Selector(pick())))
    if isinstance(record, dict):
        revised = _completion_revision(si1.linking_result, scope_text=si1.scope_text, mention_id="C1.M1", phrase=None,
                                       uri=EX + "Payment", role="class", graph=graph(), method="linker_revision")
        local_state = {"constraints": [ics["C1"]], "ontology_linking_results": [si1.linking_result],
                       "ontology_target_selections": [record], "ontology_contexts": [{"constraint_id": "C1"}]}
        update = safe(system_module.FullWorkflow._link_changed, None, local_state, "C1", revised,
                      source="link_revision")
        kept = [s for s in (update or {}).get("ontology_target_selections", []) if s["constraint_id"] == "C1"] \
            if isinstance(update, dict) else []
        check("G a same-URI local revision keeps the selection, its ledger following the new link id (still valid)",
              len(kept) == 1 and kept[0]["selection"]["link_ids"] == ["L:C1.M1#2"]
              and [e["link_id"] for e in kept[0]["candidates"] if e["origin"] == "constraint_text"] == ["L:C1.M1#2"]
              and ok(safe(validate_constraint_target_selection, kept[0], linking_result=revised)))
    else:
        check("G a same-URI local revision keeps the selection, its ledger following the new link id", False)


# -- R: the review's findings (2026-11-10), each a regression ---------------------------------------------

def r_checks():
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    si = selection_input(cs, state, "C1")
    record = record_of("C1", run_select(si, model=None))
    good = isinstance(record, dict)
    # review 2: a same-URI scope revision: the selection follows #2 and what was built from #1 is rebuilt.
    current = {**state, "ontology_target_selections": [record] if good else [],
               "ontology_contexts": [{"constraint_id": "C1"}], "constraint_grounding_inputs": [{"constraint_id": "C1"}]}
    revised = safe(_revised_scope, state, EX + "Film")
    update = safe(system_module._scope_link_update, current, revised) if good and isinstance(revised, dict) else None
    after = {**current, **update} if isinstance(update, dict) else {}
    kept = [x for x in after.get("ontology_target_selections") or [] if x["constraint_id"] == "C1"]
    check("R (review 2) a same-URI scope revision: the selection follows L:R.M1#2 (ids and held copy)...",
          len(kept) == 1 and kept[0]["selection"]["link_ids"] == ["L:R.M1#2"]
          and kept[0]["scope_links"][0]["link"]["link_id"] == "L:R.M1#2"
          and ok(safe(validate_constraint_target_selection, kept[0], linking_result=si.linking_result,
                      scope_links=scope_links_now(cs["C1"], after))))
    check("R (review 2)... and the context and grounding input built from L:R.M1#1 are dropped (rebuilt from #2)",
          isinstance(update, dict) and not after.get("ontology_contexts") and not after.get("constraint_grounding_inputs"))
    # review 3: the held copy must BE the current ScopeLink (same requirement, same mention), not just the same id.
    if good:
        other = copy.deepcopy(list(si.scope_links))
        other[0]["requirement_ref"] = "R:" + "0" * 16
        changed = copy.deepcopy(list(si.scope_links))
        changed[0]["mention"]["text"] = "other film"
        check("R (review 3) a current scope link of another requirement with the same id and URI is not the held one",
              isinstance(safe(validate_constraint_target_selection, record, linking_result=si.linking_result,
                              scope_links=other), TargetSelectionRecordError))
        check("R (review 3) nor is one whose mention differs",
              isinstance(safe(validate_constraint_target_selection, record, linking_result=si.linking_result,
                              scope_links=changed), TargetSelectionRecordError))
    # review 4: a subject in another script is a word: the rule does not pass vacuously.
    import text2shacl.understanding.target_selection.selector as sel
    lr = {"constraint_id": "C1", "mentions": [{"mention_id": "C1.M1", "text": "付款", "expected_kind": "CLASS",
                                               "span": {"start": 0, "end": 2}}],
          "links": [{"link_id": "L:C1.M1#1", "mention_id": "C1.M1", "outcome": "no_link", "uri": None,
                     "entity_types": [], "status": "active"}]}
    view = sel.TargetCandidateView("T1", "L:R.M1#1", "R.M1", "film", 0, 4, "CLASS", EX + "Film", ("class",),
                                   origin="inherited_scope")
    check("R (review 4) '付款 must have a title.' under 'a film': an unknown subject in another script is not explained",
          sel.inherited_scope_rule(lr, (view,), scope_text="付款 must have a title.",
                                   inherited_scope={"text": "a film"}) is None)
    # review 5: the rule reads the subject position with quoted literals blanked, as the modal search does.
    quoted = "Its 'must' title shall exist."
    lq = {"constraint_id": "C1", "mentions": [{"mention_id": "C1.M1", "text": "title", "expected_kind": "PROPERTY",
                                               "span": {"start": quoted.index("title"), "end": quoted.index("title") + 5}}],
          "links": [{"link_id": "L:C1.M1#1", "mention_id": "C1.M1", "outcome": "linked", "uri": EX + "title",
                     "entity_types": ["datatype_property"], "status": "active"}]}
    check("R (review 5) a quoted literal in the subject position is blanked for the rule too: ex:Film decided by code",
          sel.inherited_scope_rule(lq, (view,), scope_text=quoted, inherited_scope={"text": "a film"}) is view)


def scope_links_now(constraint, state):
    from text2shacl.understanding.linking.scope_links import scope_links
    return scope_links(constraint, state.get("requirement_linking_results") or ())


# -- X -----------------------------------------------------------------------------------------------------------------

def x_checks():
    check("X the Target Selector prompt is version 2", selector_module.TARGET_SELECTOR_PROMPT_VERSION
          == "ontology-target-selector-prompt/3")
    cs, state = linked(FILM, FILM_CONSTRAINTS)
    model = Selector(pick("inherited_scope"))
    run_select(selection_input(cs, state, "C3"), model=model)
    data = model.calls[0] if model.calls else {}
    check("X the input holds the inherited scope's text and each candidate's origin",
          (data.get("inherited_scope") or {}).get("text") == "a film"
          and {c.get("origin") for c in data.get("target_candidates") or []} == {"constraint_text", "inherited_scope"})
    instructions = selector_module.TARGET_SELECTOR_INSTRUCTIONS
    check("X the instructions say what an inherited-scope candidate is and that a property is never a candidate",
          "inherited_scope" in instructions and "propert" in instructions.lower())
    pattern = selector_module.__dict__.get("_MODAL")
    from text2shacl.understanding import requirement_decomposer
    check("X the subject position is read with the Decomposer's own modal list (kept equal)",
          pattern is not None and pattern.pattern == requirement_decomposer._MODAL.pattern)


if __name__ == "__main__":
    sys.exit(main())
