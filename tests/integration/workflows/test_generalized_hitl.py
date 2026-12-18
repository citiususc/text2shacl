"""generalized HITL, on the infrastructure. A person settles material semantic uncertainty; every answer
is applied by its semantic owner; a decline falls back to automatic best effort; nothing is asked twice.

    python tests/integration/workflows/test_generalized_hitl.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import SH, Graph  # noqa: E402

import tests.support.workflow as s  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.workflow import EX, Run  # noqa: E402
from tests.support.target_selection import none  # noqa: E402

from text2shacl.runtime.execution_budget import BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.runtime.human_interaction import HITL, InteractionRefused, RunSuspended, SUSPENDED, execution_phase  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow as System  # noqa: E402

CHECKS = []
SELECTOR = "ontology_target_selector"
TERM_TEXT = "Every Book must have an emergency contact."
VALUE_TEXT = "Every Book must have an adequate number of pages."


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def term_kit():
    return p.book(TERM_TEXT, ("emergency contact", "PROPERTY", None, ()))


def value_kit():
    return p.book(VALUE_TEXT, ("pages", "PROPERTY", s.PAGES, s.DATATYPE))


def hitl(run, **options):
    run.system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                        ontology_linker_runner_factory=run.linker_factory, interaction_mode=HITL, **options)
    run.result, run.state = run.system.generate_with_state(run.request)
    return run


def pending(run):
    return (run.state.get("pending_interaction") or {}).get("request")


def answer(run, action="select", option_id=None, supplied=None, note=None):
    response = {"interaction_id": pending(run)["interaction_id"], "action": action, "option_id": option_id, "note": note}
    if supplied is not None:
        response["supplied"] = supplied
    run.result, run.state = run.system.resume_with_interaction(run.state, response)
    return run


def option_for(run, uri):
    return next(o["option_id"] for o in pending(run)["options"] if uri in o["label"])


def links_method(run, cid=0):
    return run.state["ontology_linking_results"][cid]["decisions"][-1]["decided_by"]["method"]


def asked(run):
    return [r["request_type"] for r in run.state.get("interaction_history") or []]


def opens():
    run = hitl(Run(term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2")]))
    check("a material missing term opens clarify_term, offering only real candidates",
          run.result is None and execution_phase(run.state) == SUSPENDED and pending(run)["request_type"] == "clarify_term"
          and all(EX in o["label"] for o in pending(run)["options"]) and "urn:text2shacl" not in str(pending(run)))

    run = hitl(Run(s.CORE))
    check("no suspension when nothing is uncertain: the normal run is READY",
          execution_phase(run.state) != SUSPENDED and run.result.status == "READY" and not run.state.get("semantic_assumptions"))

    pages = p.kit("Must have pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE))
    run = hitl(Run(pages, grounder=[]))
    check("a missing target with no class candidate opens choose_target, offering the real domain",
          pending(run)["request_type"] == "choose_target" and pending(run)["reason_code"] == "no_linked_class_term"
          and any(s.BOOK in o["label"] for o in pending(run)["options"]))

    run = hitl(Run(value_kit(), grounder=[p.value_gap("adequate")]))
    check("a missing value opens provide_value", pending(run)["request_type"] == "provide_value"
          and run.state.get("generation_result") is None)

    run = hitl(Run(p.book("Every Book must be linked by a code.", ("code", "PROPERTY", EX + "code", s.DATATYPE)), ontology=p.EXTRA,
                   grounder=[_ambiguous]))
    check("material ambiguity opens choose_interpretation", pending(run)["request_type"] == "choose_interpretation"
          and len(pending(run)["options"]) == 2)
    return run


def _ambiguous(messages):
    prop = p.property_ref(messages)
    return {"status": "SEMANTIC_GAP", "gaps": [{"kind": "AMBIGUOUS_INTERPRETATION", "detail": "direction", "alternatives": [
        {"summary": "forward", "expression": {"kind": "CARDINALITY", "min_count": 1,
                                              "path": [{"property": prop, "inverse": False}]}},
        {"summary": "inverse", "expression": {"kind": "CARDINALITY", "min_count": 1,
                                              "path": [{"property": prop, "inverse": True}]}}]}]}


def owners():
    run = hitl(Run(term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property]))
    answer(run, option_id=option_for(run, EX + "contactEmail"))
    check("clarify_term: the Linker creates the link (method human_clarification); READY, no assumption",
          links_method(run) == "human_clarification" and run.result.status == "READY" and p.paths(run) == {EX + "contactEmail"}
          and not p.assumptions(run))

    run = hitl(Run(term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property]))
    answer(run, action="provide", supplied={"term": {"iri": EX + "age", "role": "property"}})
    check("a person's catalog term outside the candidates: the Linker admits it, a normal revision, READY",
          links_method(run) == "human_clarification" and p.paths(run) == {s.AGE} and run.result.status == "READY")

    run = hitl(Run(term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property]))
    before = dict(run.state)
    try:
        answer(run, action="provide", supplied={"term": {"iri": s.BOOK, "role": "property"}})
        refused = False
    except InteractionRefused:
        refused = True
    check("a class given as a property is refused, atomically", refused and run.state == before)

    run = hitl(Run(term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property]))
    try:
        answer(run, action="provide", supplied={"term": {"iri": "http://elsewhere.example/x", "role": "property"}})
        refused = False
    except InteractionRefused:
        refused = True
    check("an IRI outside the ontology with no explicit external mark is refused", refused)

    run = hitl(Run(term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), _external]))
    answer(run, action="provide", supplied={"term": {"iri": "http://xmlns.com/foaf/0.1/mbox", "role": "property",
                                                     "external": True}})
    links = run.state["ontology_linking_results"][0]["links"]
    check("an explicit external IRI: usable, by explicit provenance, never an EntityLink, REVIEW_REQUIRED",
          "http://xmlns.com/foaf/0.1/mbox" in p.paths(run) and all(l["uri"] != "http://xmlns.com/foaf/0.1/mbox" for l in links)
          and run.result.status == "REVIEW_REQUIRED"
          and any(c["origin"] == "HITL" for c in run.result.details["completion"]["clarifications"]))

    two = p.kit("Every Book of a Person must have an author.", ("Book", "CLASS", s.BOOK, s.CLASS),
                ("Person", "CLASS", s.PERSON, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT))
    run = Run(two, grounder=[p.has_property])
    run.script(SELECTOR, none("ambiguous_focus"))
    hitl(run)
    answer(run, option_id=option_for(run, s.PERSON))
    check("choose_target: the Target Selector revises; the human target is READY",
          run.state["ontology_target_selections"][0]["decision"]["decided_by"]["method"] == "human_selection"
          and p.targets(run).get("targetClass") == s.PERSON and run.result.status == "READY")

    run = hitl(Run(value_kit(), grounder=[p.value_gap("adequate"), lambda m: p.compared(m, "250")]))
    answer(run, action="provide", supplied={"value": {"lexical_form": "250", "datatype": "INTEGER"}})
    check("provide_value: the Grounder consumes the value; READY, no assumption, the value is the person's",
          "250" in run.result.shape and run.result.status == "READY" and not p.assumptions(run)
          and run.result.details["completion"]["clarifications"][0]["kind"] == "VALUE")

    run = hitl(Run(p.book("Every Book must be linked by a code.", ("code", "PROPERTY", EX + "code", s.DATATYPE)), ontology=p.EXTRA,
                   grounder=[_ambiguous]))
    answer(run, option_id=pending(run)["options"][1]["option_id"])
    graph = Graph().parse(data=run.result.shape, format="turtle")
    check("choose_interpretation: the alternative becomes the grounding, with no further model call; READY",
          len(run.models["grounder"].calls) == 1 and run.result.status == "READY" and (None, SH.inversePath, None) in graph)


def _external(messages):
    from tests.support.workflow import grounder_input
    term = next(t for t in grounder_input(messages)["authorized_terms"] if t["uri"].endswith("mbox"))
    return {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": term["ref"]}]}}


def declines():
    for name, kit, grounder, ontology in (
            ("term", term_kit(), [p.contact_gap("C1.M2"), p.has_property], p.EXTRA),
            ("value", value_kit(), [p.value_gap("adequate"), lambda m: p.compared(m, "100")], s.ONTOLOGY)):
        run = hitl(Run(kit, ontology=ontology, grounder=grounder))
        identifier = pending(run)["interaction_id"]
        answer(run, action="decline")
        # (2026-11-26, deliberate contract change): a decline is "I don't
        # know", a delegation. Text2SHACL still takes its automatic, real decision, recorded as declined, and keeps it as an
        # internal Assumption (USER_DELEGATED) because it is admissible: READY with one provisional decision, no Review.
        # Never silently approved: the Assumption stays active (never retired as the person's), no confirmation is
        # recorded, and it is counted as provisional.
        check(f"decline on a {name}: automatic real decision, a Shape, recorded as declined, delegated (an active "
              f"USER_DELEGATED Assumption, never confirmed), READY with one provisional decision, not asked again",
              run.result is not None and _delegated(run) and p.real_only(run, ontology) and len(asked(run)) == 1
              and p.assumptions(run)[0]["basis"]["declined_interaction"] == identifier)

    pages = p.kit("Must have pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE))
    run = hitl(Run(pages, grounder=[p.has_property]))
    answer(run, action="decline")
    check("decline on a target: the Selector's ladder, a real target, delegated (USER_DELEGATED), READY with one "
          "provisional decision", p.targets(run).get("targetClass") == s.BOOK and _delegated(run))


def _delegated(run):
    """A delegated decision: no Review, READY with exactly one provisional decision, its policy record USER_DELEGATED,
    its Assumption still active and no person's confirmation recorded."""
    details = run.result.details or {}
    decisions = (details.get("uncertainty_policy") or {}).get("decisions") or []
    active = {a["assumption_id"] for a in run.state.get("semantic_assumptions") or []}
    return (run.result.status == "READY" and bool((run.result.shape or "").strip()) and not details.get("reviews")
            and details.get("provisional_decisions") == 1 and [d["reason"] for d in decisions] == ["USER_DELEGATED"]
            and all(i in active for d in decisions for i in d["assumption_ids"])
            and not any(r.get("response") == "CONFIRMED" for r in run.state.get("review_resolutions") or ()))


def integrity():
    run = hitl(Run(term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property]))
    state, request = run.state, pending(run)
    for name, bad in (("an unknown option", {"interaction_id": request["interaction_id"], "action": "select",
                                             "option_id": "H99", "note": None}),
                      ("a state patch", {"interaction_id": request["interaction_id"], "action": "select", "option_id": "H1",
                                         "note": None, "constraints": []}),
                      ("a value on a term question", {"interaction_id": request["interaction_id"], "action": "provide",
                                                      "option_id": None, "note": None,
                                                      "supplied": {"value": {"lexical_form": "1", "datatype": "INTEGER"}}})):
        try:
            run.system.resume_with_interaction(state, bad)
            refused = False
        except InteractionRefused:
            refused = True
        check(f"{name} is refused, and the state is intact", refused and run.state is state and pending(run) == request)

    response = {"interaction_id": request["interaction_id"], "action": "select", "option_id": "H1", "note": None}
    result, final = run.system.resume_with_interaction(state, response)
    try:
        run.system.resume_with_interaction(state, response)
        again = False
    except InteractionRefused as exc:
        again = exc.code == "interaction_consumed"
    check("a duplicate answer is refused: the work is not repeated", result is not None and again)

    run = hitl(Run(p.book("Every Book must be linked by a code.", ("code", "PROPERTY", EX + "code", s.DATATYPE)), ontology=p.EXTRA,
                   grounder=[_ambiguous]))
    stale = dict(run.state)
    stale["semantic_gaps"] = [dict(g, alternatives=list(reversed(g["alternatives"]))) if "alternatives" in g else g
                              for g in stale["semantic_gaps"]]
    try:
        run.system.resume_with_interaction(stale, {"interaction_id": pending(run)["interaction_id"], "action": "select",
                                                   "option_id": "H1", "note": None})
        refused = False
    except InteractionRefused as exc:
        refused = exc.code == "stale_interaction"
    check("an answer whose alternative no longer means the same is stale", refused)

    run = Run(term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2")])
    run.system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                        ontology_linker_runner_factory=run.linker_factory, interaction_mode=HITL)
    try:
        run.system.generate(run.request)
        raised = False
    except RunSuspended as suspended:
        raised = suspended.request["request_type"] == "clarify_term"
    check("generate raises RunSuspended for the new types too, with no result", raised)


def sequence():
    grounder = [s.CORE["ground"]("C1"), p.contact_gap("C2.M2"), p.value_gap("adequate"), p.has_property,
                lambda m: p.compared(m, "250")]
    run = hitl(Run(s.CORE, term_kit(), value_kit(), ontology=p.EXTRA, grounder=grounder))
    first = pending(run)
    check("constraint order: the first open gap asks first, one pending at a time",
          first["constraint_id"] == "C2" and first["request_type"] == "clarify_term")
    c1_grounding = next(g for g in run.state["semantic_groundings"] if g["constraint_id"] == "C1")
    c1_context = next(c for c in run.state["ontology_contexts"] if c["constraint_id"] == "C1")
    calls = len(run.models["grounder"].calls)
    answer(run, option_id=option_for(run, EX + "contactEmail"))
    second = pending(run)
    check("resume leads to the next question: a new id, C3, provide_value",
          second["request_type"] == "provide_value" and second["constraint_id"] == "C3"
          and second["interaction_id"] != first["interaction_id"])
    check("a resume leaves finished constraints alone: C1's grounding and context are the same objects' content",
          next(g for g in run.state["semantic_groundings"] if g["constraint_id"] == "C1") == c1_grounding
          and next(c for c in run.state["ontology_contexts"] if c["constraint_id"] == "C1") == c1_context
          and len(run.models["grounder"].calls) == calls + 1)
    answer(run, action="provide", supplied={"value": {"lexical_form": "250", "datatype": "INTEGER"}})
    check("after the last answer: a real document covering all three; READY; two interactions in the history",
          run.result.status == "READY" and p.real_only(run, p.EXTRA) and asked(run) == ["clarify_term", "provide_value"]
          and [c["included"] for c in run.result.details["contributions"]] == [True, True, True])

    # A target question and then one question per gap: the bound counts them all, and is reached before the round limit.
    words = ("adequate", "number", "pages", "must", "have")
    open_target = p.kit("Must have an adequate number of pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE))
    # R4 abstains on "an adequate number" (its bounded domain): the Shape at the end is R3's draft.
    run = Run(open_target, grounder=[p.value_gap(w) for w in words]).script("hitl_draft_fallback", p.PAGES_DRAFT)
    hitl(run)
    for _ in range(8):
        if pending(run) is None:
            break
        answer(run, action="decline")
    check("the per-constraint question bound holds: at most 3 interactions, then automatic, never no-shape",
          len(asked(run)) == 3 and run.result is not None and bool(run.result.shape))


def budget():
    limits = BudgetLimits(run=ResourceLimits(model_calls=50))
    run = hitl(Run(term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2"), p.has_property]), budgets=limits)
    used = run.state["budget_usage"]["run"]["model_calls"]
    answer(run, option_id=option_for(run, EX + "contactEmail"))
    check("the budget goes on through a resume: never reset, and the resume's calls are charged",
          run.state["budget_usage"]["run"]["model_calls"] == used + 1)


def main():
    opens()
    owners()
    declines()
    integrity()
    sequence()
    budget()
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else 'FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
