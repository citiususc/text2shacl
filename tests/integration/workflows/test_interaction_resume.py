"""A person's answer to a suspended run (``resume_with_interaction``), in the same process: what is checked before anything
changes, the Target Selector's new revision, where the graph goes on from, and what a budget or a failure does after it.
Every model is scripted.

    python tests/integration/workflows/test_interaction_resume.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import PHASE_COMPONENT_PATHS
import ast
import copy
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)
SRC = os.path.join(REPO, "src")

import tests.integration.workflows.test_interaction_routing as routing  # noqa: E402
from tests.integration.workflows.test_interaction_routing import (  # noqa: E402
    ONE_CLASS,
    OTHER,
    SELECTOR,
    TWO_CLASSES,
    calls,
    execute,
    is_suspended,
    later_calls,
    nodes_of,
    s,
    stops,
)
from tests.support.target_selection import none, pick  # noqa: E402
from rdflib import Graph  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402

import text2shacl.runtime.runs as runs  # noqa: E402
from text2shacl.runtime.execution_budget import BudgetLedger, BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.runtime.human_interaction import (  # noqa: E402
    AUTOMATIC,
    DECLINE,
    FINISHED,
    HITL,
    SELECT,
    SUSPENDED,
    InteractionRefused,
    execution_phase,
    pending_interaction,
)
from text2shacl.workflows import create_system  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow as System  # noqa: E402
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from text2shacl.runtime.tracing.serialization import json_safe  # noqa: E402
from text2shacl.understanding.linking.contracts import HUMAN_SELECTION, validate_link_decision, validate_target_decision  # noqa: E402
from text2shacl.understanding.ontology_contracts import ContractViolation  # noqa: E402
from text2shacl.understanding.target_selection.selector import (  # noqa: E402
    TargetSelectorInputError,
    human_target_selection,
    target_candidates,
)

CHECKS = []
TMP = tempfile.mkdtemp(prefix="text2shacl-resume-")
FIRST = "HI:run-fixed:1"
RAW_URI = "http://evil.example/Injected"
SPARQL = "SELECT ?this WHERE { ?this ?p ?o }"
AUTHOR_GROUNDING = s.grounded(lambda m: {"kind": "CARDINALITY", "path": [s.step(m, "author")], "min_count": 1})
PAGES_GROUNDING = OTHER["ground"]
LIMIT = 100


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def answer(identifier=FIRST, action=SELECT, option="H1", note=None):
    return {"interaction_id": identifier, "action": action, "option_id": option, "note": note}


def decline(identifier=FIRST, note=None):
    return answer(identifier, DECLINE, None, note)


def snapshot(state):
    return json.dumps(json_safe(dict(state)), sort_keys=True)


def spent(run):
    return sum(len(model.calls) for model in run.models.values())


def suspended_on_two(**options):
    """TWO_CLASSES, the one constraint, suspended; the grounder has its reply for after the answer."""
    return execute(TWO_CLASSES, selector=[none("ambiguous_focus")], grounder=[AUTHOR_GROUNDING("C1")], **options)


def staged(**options):
    """C1 selected, C2 suspended, C3 not selected; the grounder's replies, in order, for after the answer."""
    return execute(s.CORE, TWO_CLASSES, OTHER, selector=[pick("T1"), none("ambiguous_focus"), pick("T1")],
                   grounder=[s.CORE["ground"]("C1"), AUTHOR_GROUNDING("C2"), PAGES_GROUNDING("C3")], **options)


def resume(run, response, state=None):
    run.result, run.state = run.system.resume_with_interaction(state if state is not None else run.state, response)
    return run


def refused(run, response, state=None, code=None, label=""):
    """The refusal of ``response``: its code, and whether nothing at all moved."""
    state = state if state is not None else run.state
    before, made = snapshot(state), spent(run)
    try:
        run.system.resume_with_interaction(state, response)
        found = None
    except InteractionRefused as exc:
        found = exc.code
    clean = snapshot(state) == before and spent(run) == made
    check(f"refused, {label}: {code}, with the state, the models and the budget as they were", found == code and clean)


def select_checks():
    run = suspended_on_two()
    before = copy.deepcopy(run.state["ontology_target_selections"][0])
    links_before = copy.deepcopy(run.state["ontology_linking_results"])
    binding = run.state["pending_interaction"]["bindings"]["H1"]
    suspended = run.state
    frozen = snapshot(suspended)
    resume(run, answer())
    selection = run.state["ontology_target_selections"][0]
    check("select H1: a final result, and nothing pending", run.result is not None and run.result.status == "READY"
          and execution_phase(run.state) == FINISHED and run.state["pending_interaction"] is None)
    check("  ... the state it came from is untouched", snapshot(suspended) == frozen)
    check("  ... a new revision: D:target:C1#2", selection["decision"]["decision_id"] == "D:target:C1#2"
          and selection["selection"]["decision_id"] == "D:target:C1#2")
    check("  ... the Target Selector's, by a person, no model", selection["decision"]["decided_by"] == {
        "component": "target_selector", "method": HUMAN_SELECTION, "model_call_ref": None})
    check("  ... which names its interaction", FIRST in selection["decision"]["rationale"])
    check("  ... the option's link and its URI, from the links", selection["selection"]["link_ids"] == [binding]
          and selection["selection"]["source"] == "link" and selection["selection"]["target"] == {"kind": "CLASS", "uri": s.BOOK})
    check("  ... the offered candidate", binding in {c.link_id for c in target_candidates(links_before[0])})
    history = run.state["target_selection_history"]
    check("  ... the earlier record kept, as it was, and no mutation in place", history == [
        {"constraint_id": "C1", "interaction_id": FIRST, "replaced_by": "D:target:C1#2", "selection": before}]
        and before["selection"]["target"] is None and before["decision"]["decision_id"] == "D:target:C1#1"
        and suspended["ontology_target_selections"][0] == before)
    check("  ... the links unchanged: nothing linked by hand", run.state["ontology_linking_results"] == links_before)
    grounding = run.state["semantic_groundings"][0]["semantic_constraint"]["focus"]
    check("  ... the Grounder grounds on it", grounding["entity_iri"] == s.BOOK and grounding["origin"] == "EXPLICIT_MENTION"
          and grounding["mention_id"] == binding[len("L:"):].split("#")[0])
    terms = run.state["constraint_grounding_inputs"][0]
    check("  ... the authorized terms are the Linker's", {t["uri"] for t in terms["links"] if t["outcome"] == "linked"}
          == {link["uri"] for link in links_before[0]["links"]})
    check("  ... everything downstream ran", {"initial_context", "ground", "plan", "validate", "integrate"} <= nodes_of(run))
    check("  ... selecting approves nothing: it was validated", run.state["constraint_validations"][0]["status"] == "VALID")
    check("  ... the result says what people decided", run.result.details["interaction_history"][0]["interaction_id"] == FIRST
          and run.result.details["target_selection_history"][0]["replaced_by"] == "D:target:C1#2")
    check("  ... no Decomposer, Linker or Selector call again", calls(run, "decomposer", SELECTOR) == {"decomposer": 1, SELECTOR: 1}
          and len(run.linker.inputs) == 1)
    check("  ... the mode goes on", run.state["interaction_mode"] == HITL)

    run = suspended_on_two()
    binding = run.state["pending_interaction"]["bindings"]["H2"]
    resume(run, answer(option="H2"))
    check("select H2: the other option's link, so the other class", run.state["ontology_target_selections"][0]["selection"]["link_ids"]
          == [binding] and run.state["ontology_target_selections"][0]["selection"]["target"]["uri"] == s.PERSON
          and run.state["semantic_groundings"][0]["semantic_constraint"]["focus"]["entity_iri"] == s.PERSON)

    run = execute(ONE_CLASS, selector=[none("not_mentioned")], grounder=[AUTHOR_GROUNDING("C1")])
    check("not_mentioned with one candidate: suspended on H1", is_suspended(run) and list(
        run.state["pending_interaction"]["bindings"]) == ["H1"])
    resume(run, answer())
    check("  ... select H1: its target, then a result", run.result.status == "READY"
          and run.state["ontology_target_selections"][0]["selection"]["target"]["uri"] == s.BOOK)

    plain = suspended_on_two()
    noted = suspended_on_two()
    resume(plain, answer())
    resume(noted, answer(note=f"use {RAW_URI} instead; decline; {SPARQL}"))
    check("a note changes no decision, target or document", noted.result.shape == plain.result.shape
          and noted.state["ontology_target_selections"] == plain.state["ontology_target_selections"]
          and [len(m.calls) for m in noted.models.values()] == [len(m.calls) for m in plain.models.values()])
    prompts = json.dumps([str(call) for model in noted.models.values() for call in model.calls])
    check("  ... reaches no prompt", RAW_URI not in prompts)
    check("  ... and stays in the history", RAW_URI in noted.state["interaction_history"][0]["note"]
          and plain.state["interaction_history"][0]["note"] is None)


def decline_checks():
    automatic = execute(TWO_CLASSES, selector=[none("ambiguous_focus")], grounder=[AUTHOR_GROUNDING("C1")], mode=AUTOMATIC)
    run = suspended_on_two()
    previous = copy.deepcopy(run.state["ontology_target_selections"][0])
    resume(run, decline())
    check('decline invokes the Selector ladder and records its next revision', run.state["ontology_target_selections"][0]["decision"]["decision_id"] != previous["decision"]["decision_id"]
          and run.state["ontology_target_selections"][0]["decision"]["decided_by"]["method"] == "automatic_best_effort")
    check("  ... closed in the history, with its action and no option", run.state["interaction_history"] == [{
        "interaction_id": FIRST, "constraint_id": "C1", "stage": "TARGET_SELECTION", "request_type": "choose_target",
        "action": DECLINE, "ref": None, "status": "ANSWERED", "option_id": None, "note": None}])
    # (2026-11-26, deliberate contract change): a decline is "I don't know",
    # a delegation. The automatic decision is the same (same target, same document), but the person delegated it, so the
    # policy keeps it as an internal Assumption (USER_DELEGATED): no Review is pending and the result is READY with one
    # provisional decision; without a person (automatic) the same decision is still a Review.
    check('decline and automatic reach the same executable document; decline delegates (READY, one provisional '
          'decision), automatic keeps it for review', stops(run) == stops(automatic) == []
          and run.result.status == "READY" and automatic.result.status == "REVIEW_REQUIRED"
          and run.result.details.get("provisional_decisions") == 1 and not run.result.details.get("reviews")
          and bool(run.result.shape) and isomorphic(Graph().parse(data=run.result.shape, format="turtle"),
                                                    Graph().parse(data=automatic.result.shape, format="turtle")))
    check('the same selected target and no draft needed', run.state["ontology_target_selections"] == automatic.state["ontology_target_selections"]
          and not run.state.get("hitl_drafts") and not automatic.state.get("hitl_drafts"))
    check("  ... the same usage and model calls", run.state["budget_usage"] == automatic.state["budget_usage"]
          and calls(run) == calls(automatic))
    run = execute(s.CORE, TWO_CLASSES, selector=[pick("T1"), none("not_mentioned")], grounder=[s.CORE["ground"]("C1")])
    resume(run, decline("HI:run-fixed:1"))
    automatic = execute(s.CORE, TWO_CLASSES, selector=[pick("T1"), none("not_mentioned")],
                        grounder=[s.CORE["ground"]("C1")], mode=AUTOMATIC)
    check("declining one of two: the other goes on, and the document is automatic's", run.result.status
          == automatic.result.status == "REVIEW_REQUIRED" and run.result.shape == automatic.result.shape
          and run.result.details["contributions"] == automatic.result.details["contributions"]
          and run.result.details["integration_report"] == automatic.result.details["integration_report"])
    check("  ... so decline is no unconditional FAILED", run.result.status != "FAILED")


def stage_checks():
    run = staged()
    before = copy.deepcopy(run.state["ontology_target_selections"])
    check("at the suspension: C1 and C2 selected, C3 not, the Linker done for all",
          [r["constraint_id"] for r in before] == ["C1", "C2"] and len(run.linker.inputs) == 3
          and calls(run, SELECTOR)[SELECTOR] == 2 and later_calls(run) == 0)
    resume(run, answer("HI:run-fixed:1"))
    selections = {r["constraint_id"]: r for r in run.state["ontology_target_selections"]}
    check("after it: a result for the three", run.result.status == "READY" and run.result.valid
          and set(selections) == {"C1", "C2", "C3"})
    check("C1 is not selected again: the very record", selections["C1"] == before[0])
    check("C2's model is not asked again: one call for each of C1, C2, C3", calls(run, SELECTOR)[SELECTOR] == 3)
    check("C2 has its revision, by a person", selections["C2"]["decision"]["decided_by"]["method"] == HUMAN_SELECTION)
    check("C3 is not skipped: selected by its model, first revision", selections["C3"]["decision"]["decision_id"] == "D:target:C3#1"
          and selections["C3"]["decision"]["decided_by"]["method"] == "model_selection")
    check("no Decomposer, no Linker again", calls(run, "decomposer")["decomposer"] == 1 and len(run.linker.inputs) == 3)
    check("the stages go on for all three", [g["constraint_id"] for g in run.state["semantic_groundings"]] == ["C1", "C2", "C3"]
          and calls(run, "grounder")["grounder"] == 3)
    check("the order of the records is the constraints'", [r["constraint_id"] for r in run.state["ontology_target_selections"]]
          == ["C1", "C2", "C3"])

    # Records of an earlier attempt: nothing in the suspension of a run writes them, and the transition drops them anyway.
    run = staged()
    forged = {**run.state,
              "ontology_contexts": [{"constraint_id": "C1", "kept": True}, {"constraint_id": "C2", "stale": True}],
              "semantic_groundings": [{"constraint_id": "C1", "kept": True}, {"constraint_id": "C2", "stale": True}],
              "recovery_attempts": [{"constraint_id": "C2", "stale": True}]}
    _, update = run.system._accepted(forged, answer())
    check("select: what rested on the old selection is dropped, for that constraint alone",
          update["ontology_contexts"] == [{"constraint_id": "C1", "kept": True}]
          and update["semantic_groundings"] == [{"constraint_id": "C1", "kept": True}] and update["recovery_attempts"] == [])
    check("  ... upstream is not touched", "ontology_linking_results" not in update and "constraints" not in update)
    _, update = run.system._accepted(forged, decline())
    check("decline: nothing is dropped or recomputed", set(update) == {"pending_interaction", "interaction_history"})


def sequence_checks():
    run = execute(TWO_CLASSES, OTHER, selector=[none("ambiguous_focus"), none("not_mentioned")],
                  grounder=[AUTHOR_GROUNDING("C1"), PAGES_GROUNDING("C2")])
    first = run.state["pending_interaction"]["request"]["interaction_id"]
    resume(run, answer(first))
    second = run.state["pending_interaction"]["request"] if run.state.get("pending_interaction") else {}
    check("C1 answered, C2 asks: suspended again, (None, state)", run.result is None and execution_phase(run.state) == SUSPENDED)
    check("  ... another id, for another constraint", second.get("interaction_id") == "HI:run-fixed:2" != first
          and second.get("constraint_id") == "C2")
    check("  ... the first closed, the second pending, one of each", [r["interaction_id"] for r in run.state["interaction_history"]]
          == [first] and pending_interaction(run.state)["request"]["interaction_id"] == "HI:run-fixed:2")
    check("  ... no work past the selector yet", later_calls(run) == 0 and calls(run, SELECTOR)[SELECTOR] == 2
          and "generation_result" not in run.state)
    refused(run, answer(first), code="interaction_not_pending", label="a stale answer to the first, same action and option")
    refused(run, answer("HI:run-fixed:9"), code="interaction_mismatch", label="an id never used")
    held = run.state
    resume(run, answer("HI:run-fixed:2"))
    check("the second answered: a result, both in the history", run.result is not None and run.result.status == "READY"
          and [r["interaction_id"] for r in run.state["interaction_history"]] == [first, "HI:run-fixed:2"])
    check("  ... each has its revision", [r["decision"]["decision_id"] for r in run.state["ontology_target_selections"]]
          == ["D:target:C1#2", "D:target:C2#2"])
    made = spent(run)
    for response, label in ((answer(first), "the first again"), (answer("HI:run-fixed:2"), "the second again")):
        refused(run, response, code="interaction_not_pending", label=f"on a finished run, {label}")
    check("  ... and no second revision", [r["decision"]["decision_id"] for r in run.state["ontology_target_selections"]]
          == ["D:target:C1#2", "D:target:C2#2"] and spent(run) == made)
    check("the state before the second answer is untouched by it", pending_interaction(held) is not None)

    run = suspended_on_two()
    resume(run, answer())
    refused(run, answer(), code="interaction_not_pending", label="the same answer twice")


def invalid_checks():
    run = suspended_on_two()
    state = run.state
    linking = state["ontology_linking_results"][0]
    pending = state["pending_interaction"]
    selection = state["ontology_target_selections"][0]

    def with_links(edit):
        edited = copy.deepcopy(linking)
        edit(edited)
        return {**state, "ontology_linking_results": [edited]}

    def with_pending(edit):
        edited = copy.deepcopy(pending)
        edit(edited)
        return {**state, "pending_interaction": edited}

    refused(run, answer("HI:run-fixed:7"), code="interaction_mismatch", label="the wrong interaction id")
    refused(run, answer("HI:other-run:1"), code="interaction_mismatch", label="another run's id")
    refused(run, answer(action="approve"), code="invalid_response", label="an action outside the contract")
    refused(run, answer(option=None), code="invalid_response", label="select without an option")
    refused(run, answer(action=DECLINE), code="invalid_response", label="decline with an option")
    refused(run, answer(option="H9"), code="unknown_option", label="an unknown H<n>")
    refused(run, answer(option=RAW_URI), code="invalid_response", label="a URI as the option")
    refused(run, answer(option=pending["bindings"]["H1"]), code="invalid_response", label="a link id as the option")
    refused(run, None, code="invalid_response", label="no response")
    for key, value in (("uri", RAW_URI), ("target_uri", RAW_URI), ("focus", RAW_URI), ("link_id", "L:C1.M1#1"),
                       ("entity_link", {"uri": RAW_URI}), ("configured_term", {"uri": RAW_URI}), ("sparql", SPARQL),
                       ("state_patch", {"constraints": []}), ("authority", {}), ("bindings", {"H1": "L:C1.M3#1"})):
        refused(run, {**answer(), key: value}, code="invalid_response", label=f"a response with {key}")
    narrow = with_pending(lambda p: (p["request"].update(allowed_actions=[DECLINE], options=[]), p["request"].pop("accepts", None), p.update(bindings={})))
    refused(run, answer(), narrow, "action_not_allowed", "select where the request allows decline alone")
    only = with_pending(lambda p: (p["request"].update(allowed_actions=[SELECT]), p["request"].pop("accepts", None)))
    refused(run, decline(), only, "action_not_allowed", "decline where the request allows select alone")
    refused(run, answer(), with_pending(lambda p: p["bindings"].pop("H1")), "invalid_request", "a missing binding")
    refused(run, answer(), with_pending(lambda p: p["bindings"].update(H1=RAW_URI)), "invalid_request", "a binding that is a URI")
    refused(run, answer(), with_pending(lambda p: p["bindings"].update(H1="L:C2.M1#1")), "invalid_request",
            "a binding to another constraint's link")
    refused(run, answer(), with_pending(lambda p: p["request"].update(stage="GROUNDING")), "invalid_request", "another stage")
    refused(run, answer(), with_pending(lambda p: p["request"].update(request_type="review")), "invalid_request", "another type")
    refused(run, answer(), with_pending(lambda p: p["bindings"].update(H1="L:C1.M9#1")), "stale_interaction",
            "a binding to a link the run does not hold")
    refused(run, answer(), with_links(lambda r: r["links"][0].update(status="superseded")), "stale_interaction", "an inactive link")
    refused(run, answer(), with_links(lambda r: r["links"][0].update(entity_types=["object_property"])), "stale_interaction",
            "a link no longer to a class")
    refused(run, answer(), {**state, "ontology_linking_results": []}, "stale_interaction", "no linking result at all")
    resolved = {**selection, "selection": {**selection["selection"], "target": {"kind": "CLASS", "uri": s.BOOK}, "none_reason": None}}
    refused(run, answer(), {**state, "ontology_target_selections": [resolved]}, "stale_interaction", "a selection already decided")
    refused(run, decline(), {**state, "ontology_target_selections": []}, "stale_interaction", "decline with no selection left")
    other = {**selection, "selection": {**selection["selection"], "none_reason": "not_mentioned"}}
    refused(run, answer(), {**state, "ontology_target_selections": [other]}, "stale_interaction", "another reason than was asked")
    failed = [{"constraint_id": "C1", "stage": "TARGET_SELECTION", "kind": "OPERATIONAL", "reason_code": "x", "error_type": "x",
               "detail": None}]
    refused(run, answer(), {**state, "constraint_execution_failures": failed}, "stale_interaction", "a stopped constraint")
    refused(run, answer(), {**state, "generation_result": object()}, "invalid_request", "a state with a result")
    closed = {"interaction_id": FIRST}
    refused(run, answer(), {**state, "interaction_history": [closed]}, "invalid_request", "a pending interaction the history closed")
    refused(run, answer(), {**state, "pending_interaction": None}, "no_pending_interaction", "no pending interaction")
    without = {key: value for key, value in state.items() if key != "pending_interaction"}
    refused(run, answer(), without, "no_pending_interaction", "a state never suspended")
    finished = execute(s.CORE, selector=[pick("T1")], grounder=[s.CORE["ground"]("C1")])
    refused(finished, answer(), code="no_pending_interaction", label="a finished run")
    mode = {key: value for key, value in state.items() if key != "interaction_mode"}
    refused(run, answer(), mode, "interaction_mode_mismatch", "a state that does not say hitl")
    refused(run, answer(), {**state, "interaction_mode": AUTOMATIC}, "interaction_mode_mismatch", "an automatic state")
    automatic = System(models=run.models, ontology_linker_runner_factory=s.builds(run.linker))
    try:
        automatic.resume_with_interaction(state, answer())
        code = None
    except InteractionRefused as exc:
        code = exc.code
    check("an automatic system refuses it: resuming never falls to automatic", code == "interaction_mode_mismatch")
    check("after all of that, the run is still suspended on the same interaction, and answers", execution_phase(state) == SUSPENDED
          and pending_interaction(state) == pending and is_suspended(run))
    resume(run, answer())
    check("  ... with a result", run.result.status == "READY")


def owner_checks():
    run = suspended_on_two()
    linking = run.state["ontology_linking_results"][0]
    previous = run.state["ontology_target_selections"][0]["selection"]
    frozen = copy.deepcopy((linking, previous))
    link = target_candidates(linking)[1].link_id
    result = human_target_selection(linking, scope_text=routing.TWO_TEXT, previous=previous, link_id=link, interaction_id=FIRST)
    check("the owner's helper: the next revision, the candidate's URI, inputs untouched",
          result.selection["decision_id"] == "D:target:C1#2" and result.selection["target"]["uri"] == s.PERSON
          and (linking, previous) == frozen)
    second = {**result.selection, "target": None, "source": None, "link_ids": [], "none_reason": "not_mentioned"}
    check("  ... revisions count up", human_target_selection(linking, scope_text=routing.TWO_TEXT, previous=second, link_id=link,
                                                             interaction_id=FIRST).selection["decision_id"] == "D:target:C1#3")
    for name, kwargs in (("a link that is no candidate", {"link_id": "L:C1.M3#1"}), ("a raw URI", {"link_id": RAW_URI}),
                         ("a decided selection", {"previous": result.selection}),
                         ("another constraint's selection", {"previous": {**previous, "constraint_id": "C2"}}),
                         ("no reason a person can settle", {"previous": {**previous, "none_reason": "not_a_reason"}}),
                         ("a malformed decision id", {"previous": {**previous, "decision_id": "x"}})):
        arguments = {"scope_text": routing.TWO_TEXT, "previous": previous, "link_id": link, "interaction_id": FIRST, **kwargs}
        try:
            human_target_selection(linking, **arguments)
            caught = False
        except TargetSelectorInputError:
            caught = True
        check(f"the owner's helper refuses {name}", caught)
    check("the contract: a person's decision has a link, and no model call", validate_target_decision(result.decision) is result.decision)
    for name, edit in (("no target", {"target_uri": None, "target_kind": None, "from_link_ids": []}),
                       ("from the configuration", {"from_link_ids": [], "from_configured": True}),
                       ("with a model call", {"decided_by": {**result.decision["decided_by"], "model_call_ref": "x"}})):
        try:
            validate_target_decision({**result.decision, **edit})
            caught = False
        except ContractViolation:
            caught = True
        check(f"the contract refuses a person's decision {name}", caught)
    decision = copy.deepcopy(linking["decisions"][0])
    decision["decided_by"]["method"] = HUMAN_SELECTION
    try:
        validate_link_decision(decision)
        caught = False
    except ContractViolation:
        caught = True
    check("the contract refuses a link decided by a person", caught)


def budget_checks():
    limits = BudgetLimits(run=ResourceLimits(model_calls=LIMIT, context_calls=LIMIT))
    run = staged(budgets=limits)
    usage = copy.deepcopy(run.state["budget_usage"])
    made = spent(run)
    _, update = run.system._accepted(run.state, answer())
    check("checking and applying an answer: no model, no budget field", spent(run) == made and "budget_usage" not in update)
    resume(run, answer())
    final = run.state["budget_usage"]
    ledger = BudgetLedger(limits, final)
    check("the usage goes on from where it was, for the run", final["run"]["model_calls"] == spent(run)
          and final["run"]["model_calls"] > usage["run"]["model_calls"]
          and LIMIT - ledger.remaining("model_calls", "run") == spent(run))
    check("  ... and for each constraint: C2's selector call and its grounding",
          usage["constraints"]["C2"]["model_calls"] == 1 and final["constraints"]["C2"]["model_calls"] == 2)
    check("  ... C1's too", final["constraints"]["C1"]["model_calls"] == usage["constraints"]["C1"]["model_calls"] + 1)

    # Decomposer and selector spend the two: the answer is valid, the next call has no capacity.
    run = suspended_on_two(budgets=BudgetLimits(run=ResourceLimits(model_calls=2)))
    check("no run budget left after a valid answer: suspended first", is_suspended(run) and run.state["budget_usage"]["run"]["model_calls"] == 2)
    resume(run, answer())
    failure = run.state["constraint_execution_failures"][0]
    check("  ... it ends under budget_exhausted, a final result", run.result is not None and execution_phase(run.state) == FINISHED
          and (failure["stage"], failure["error_type"], failure["budget"]["scope"]) == ("GROUNDING", "budget_exhausted", "run"))
    check("  ... the budget was not reset: no grounding call", calls(run, "grounder")["grounder"] == 0
          and run.state["budget_usage"]["run"]["model_calls"] == 2)
    check("  ... the interaction stays closed, nothing asked again", run.state["pending_interaction"] is None
          and run.state["interaction_history"][0]["status"] == "ANSWERED"
          and run.state["ontology_target_selections"][0]["decision"]["decision_id"] == "D:target:C1#2")
    run = suspended_on_two(budgets=BudgetLimits(constraint=ResourceLimits(model_calls=1)))
    resume(run, answer())
    failure = run.state["constraint_execution_failures"][0]
    check("the constraint's budget too: its selector call counts, so no grounding", is_suspended(run) is False
          and (failure["error_type"], failure["budget"]["scope"]) == ("budget_exhausted", "constraint")
          and calls(run, "grounder")["grounder"] == 0)
    run = suspended_on_two(budgets=BudgetLimits(run=ResourceLimits(context_calls=0)))
    resume(run, answer())
    check("no context budget: the usual degradation, a result, nothing about the interaction", run.result.status == "READY"
          and run.state["budget_usage"]["run"]["context_calls"] == 0)


def failure_checks():
    run = execute(TWO_CLASSES, selector=[none("ambiguous_focus")], grounder=[ConnectionError("grounder down")])
    resume(run, answer())
    check("a backend failure after a valid answer: stopped at grounding, a final result", stops(run)
          == [("C1", "GROUNDING", "grounding_backend_failure")] and run.result is not None)
    check("  ... the interaction stays closed, and the selection stands", run.state["pending_interaction"] is None
          and run.state["ontology_target_selections"][0]["decision"]["decided_by"]["method"] == HUMAN_SELECTION)
    refused(run, answer(), code="interaction_not_pending", label="answering again after a failure")
    run = staged()
    resume(run, answer())
    check("a person's answer spends no recovery attempt", run.state["recovery_attempts"] == [])
    run = execute(TWO_CLASSES, selector=[none("ambiguous_focus")], grounder=[{"status": "NOT_A_STATUS"}, {"status": "NOT_A_STATUS"}])
    resume(run, answer())
    check("a Grounder's bad replies: its own failure, which asks no one", stops(run) == [("C1", "GROUNDING", "grounding_output_invalid")]
          and run.state["pending_interaction"] is None)


def trace_checks():
    off = staged()
    resume(off, answer())
    directory = os.path.join(TMP, "classic")
    on = staged(trace_config=TraceConfig(level="SUMMARY", output_dir=directory))
    resume(on, answer(note="a private note"))
    check("trace on and off: the same selections, document and usage", on.result.shape == off.result.shape
          and on.state["ontology_target_selections"] == off.state["ontology_target_selections"]
          and on.state["budget_usage"] == off.state["budget_usage"] and on.result.status == off.result.status)
    traces = [json.load(open(os.path.join(root, name), encoding="utf-8")) for root, _, names in os.walk(directory)
              for name in names if name.endswith("__trace.json")]
    check("two traces, one per call", sorted(t["run"]["status"] for t in traces) == ["completed", "suspended"])
    events = next(t for t in traces if t["run"]["status"] == "completed")["interaction_events"]
    check("the resumed one: answered, then resumed", [e["event"] for e in events] == ["interaction_answered", "interaction_resumed"])
    check("  ... answered says its action and option", (events[0]["action"], events[0]["option_id"], events[0]["interaction_id"],
                                                        events[0]["constraint_id"]) == (SELECT, "H1", FIRST, "C2"))
    text = json.dumps(traces)
    check("no note in any trace", "a private note" not in text)

    base = os.path.join(TMP, "layout", "trace")
    run = staged(trace_config=TraceConfig(level="SUMMARY", output_dir=base, run_directory=base, layout="run"))
    first = open(os.path.join(base, "events.jsonl"), encoding="utf-8").read()
    refused(run, {**answer(), "uri": RAW_URI}, code="invalid_response", label="traced, a URI in the response")
    refused(run, answer(option="H9"), code="unknown_option", label="traced, an unknown option")
    records = [json.loads(line) for line in open(os.path.join(base, "rejected-1", "events.jsonl"), encoding="utf-8")]
    rejected = [r for r in records if r["record"] == "interaction"]
    check("a refused answer: interaction_rejected, its code, never answered", [e["event"] for e in rejected] == ["interaction_rejected"]
          and rejected[0]["code"] == "invalid_response" and rejected[0]["interaction_id"] == FIRST
          and records[-1]["status"] == "interaction_rejected")
    check("  ... nothing of what the response said", RAW_URI not in open(os.path.join(base, "rejected-1", "events.jsonl"), encoding="utf-8").read())
    check("  ... each in its own place", os.path.exists(os.path.join(base, "rejected-2", "events.jsonl")))
    resume(run, answer())
    records = [json.loads(line) for line in open(os.path.join(base, "interaction-1", "events.jsonl"), encoding="utf-8")]
    check("the resumed trace in its own directory, ending completed", [r["event"] for r in records if r["record"] == "interaction"]
          == ["interaction_answered", "interaction_resumed"] and records[-1]["status"] == "completed")
    check("the first trace stays as it was", open(os.path.join(base, "events.jsonl"), encoding="utf-8").read() == first)
    steps = [r["technical_node"] for r in records if r["record"] == "step"]
    check("its steps start at the selector: no Decomposer, no Linker", steps[0] == "select_ontology_target"
          and "decompose" not in steps and "link_ontology" not in steps)
    broken = staged(trace_config=TraceConfig(level="SUMMARY", output_dir=os.path.join(TMP, "nothing")))
    original = broken.system._recorder
    broken.system._recorder = lambda *args: (_ for _ in ()).throw(OSError("no disk"))
    refused(broken, answer(option="H9"), code="unknown_option", label="a trace that cannot be written changes no refusal")
    broken.system._recorder = original


def serialization_checks():
    run = staged()
    state = run.state
    restored = json.loads(json.dumps(json_safe(dict(state))))
    # What the JSON cannot hold, from this process: the request, and the run's ontology resources.
    for key in ("request", "ontology_graph", "ontology_terms"):
        restored[key] = state[key]
    check("what json_safe leaves as it was: everything else", all(
        restored[key] == state[key] for key in ("pending_interaction", "budget_usage", "interaction_mode", "constraints",
                                                "ontology_linking_results", "ontology_target_selections")))
    plain = staged()
    resume(plain, answer())
    resume(run, answer(), restored)
    check("resumed from the round trip: the same selections, document and usage", run.result.status == plain.result.status == "READY"
          and run.result.shape == plain.result.shape and run.state["budget_usage"] == plain.state["budget_usage"]
          and run.state["ontology_target_selections"] == plain.state["ontology_target_selections"])
    check("  ... the mode preserved", run.state["interaction_mode"] == HITL)


def api_checks():
    config = routing.document_for(routing.TWO_TEXT, "resumable", system={"interaction_mode": "hitl"})
    models = routing.models_for(TWO_CLASSES, selector=[none("ambiguous_focus")])
    models["grounder"].replies += [AUTHOR_GROUNDING("C1")]
    outcome = runs.execute_run(config, models=models, cwd=TMP)
    check("execute_run still ends suspended, exit code 3", outcome.exit_code == 3)
    system = create_system(config.system.name, config, models=models)
    linked = len(models["ontology_linker"].calls)
    result, state = system.resume_with_interaction(outcome.state, answer("HI:resumable:1"))
    check("its state, with a system of its configuration, in this process: a result", result.status == "READY"
          and state["ontology_target_selections"][0]["decision"]["decision_id"] == "D:target:C1#2")
    check("  ... the productive Linker is not called again", len(models["ontology_linker"].calls) == linked)
    written = json.load(open(os.path.join(outcome.run_directory, runs.INTERACTION_REQUEST_FILE), encoding="utf-8"))
    check("interaction_request.json holds no state to resume from", not ({"bindings", "state", "budget_usage"} & set(written)))

    batches = routing.batches
    lines = [{"id": "asks", "constraint": routing.TWO_TEXT}, {"id": "goes-on", "constraint": s.CORE["text"]}]
    config = batches.load("resume-independent", "independent", lines, system={"interaction_mode": "hitl"})
    models = batches.models_for((TWO_CLASSES,), (s.CORE,))
    models[SELECTOR].replies += [none("ambiguous_focus"), pick("T1")]
    models["grounder"].replies = [reply for reply in models["grounder"].replies if reply is not None]
    outcome = runs.execute_run(config, models=models, cwd=batches.TMP)
    item = outcome.items[0]
    models["grounder"].replies += [AUTHOR_GROUNDING("C1")]
    system = create_system(config.system.name, config, models=models)
    result, state = system.resume_with_interaction(item.state, answer(item.interaction["interaction_id"]))
    check("a batch item's state, the same primitive: its own result, under its own run", result.status == "READY"
          and state["run_id"] == item.interaction["run_id"])


def _functions(tree):
    return {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}


def _called(tree):
    return {node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
            for node in ast.walk(tree) if isinstance(node, ast.Call)}


def _modules():
    return dict(routing._modules())


def architecture_checks():
    modules = _modules()
    system = "workflows/full/workflow.py"
    callers = sorted(path for path, tree in modules.items() if "human_target_selection" in _called(tree))
    check("one module applies a person's selection", callers == [system])
    functions = _functions(modules[system])
    check("  ... in one function", sorted(name for name, node in functions.items()
                                          if "human_target_selection" in _called(node)) == ["_target_choice"])
    named = sorted(path for path, tree in modules.items() if HUMAN_SELECTION in routing._strings(tree)
                   or any(isinstance(node, ast.Name) and node.id == "HUMAN_SELECTION" for node in ast.walk(tree)))
    check("the method belongs to the contract and to the Target Selector", named == ["understanding/linking/contracts.py", "understanding/target_selection/selector.py"])
    strings = routing._strings(modules[system])
    check("the orchestrator writes no link, focus or URI of a target", not (strings & {
        "entity_link", "focus", "target_uri", "entity_iri", "authorized_terms", "configured_terms"}))
    written = {node.value for fn in ("_target_choice", "_accepted") for node in ast.walk(functions[fn])
               if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    check("what it writes on an answer: the selection records and their history", "ontology_linking_results" in written
          and "constraint_grounding_inputs" not in written and "target" in written)
    resuming = set().union(*(_called(functions[fn]) for fn in ("resume_with_interaction", "_accepted", "_target_choice")))
    check("resuming goes through the one graph, from the selector: no node of its own",
          not (resuming & {"_decompose", "_link_ontology", "_ground", "input", "sleep"}))
    source = ast.dump(functions["resume_with_interaction"])
    check("  ... entered at the Target Selector's node", "_TARGET_SELECTOR_NODE" in source)
    check("no new pipeline module", not any("resume" in path for path in modules))
    drafts = [path for path, tree in modules.items() if "hitl_draft_fallback" in path]
    check("the draft fallback knows no answer", all("human_target_selection" not in _called(modules[path])
                                                    and "interaction_history" not in routing._strings(modules[path]) for path in drafts))
    check("the contract calls no model; the Target Selector's helper neither", "invoke" not in _called(modules["runtime/human_interaction.py"])
          and "invoke" not in _called(_functions(modules["understanding/target_selection/selector.py"])["human_target_selection"]))
    run = suspended_on_two()
    check("a suspended state goes on only through this: the graph refuses it", routing.refused_code(
        run.system._graph.invoke, run.state, {"recursion_limit": 10, "configurable": {}}) == "run_suspended")
    resume(run, answer())
    check("after an answer the first run's graph is untouched: automatic's has no such entry", run.system._graph is not run.system._interaction_graph)
    check("no agent knows the history of selections", not any(
        "target_selection_history" in routing._strings(tree) for path, tree in modules.items()
        # any agents/ directory, and the workflow's phase packages (its agents and their support, formerly agents/utils/)
        if os.sep + "agents" + os.sep in path or path in PHASE_COMPONENT_PATHS))


def regression_checks():
    same = []
    for scenario in routing.corpus.scenarios_list():
        run = scenario.run()
        same.append(routing.corpus.outcome(run) == scenario.expected and "target_selection_history" not in run.state
                    and "interaction_history" not in run.result.details and "target_selection_history" not in run.result.details)
    check("automatic: the 23 scenarios as ever, and their details gain nothing", len(same) == 23 and all(same))
    run = execute(s.CORE, TWO_CLASSES, OTHER, selector=[pick("T1"), pick("T2"), pick("T1")], mode=AUTOMATIC,
                  grounder=[s.CORE["ground"]("C1"), AUTHOR_GROUNDING("C2"), PAGES_GROUNDING("C3")])
    check("automatic: each constraint selected once", calls(run, SELECTOR)[SELECTOR] == 3 and "select_ontology_target" in nodes_of(run))


def main():
    select_checks()
    decline_checks()
    stage_checks()
    sequence_checks()
    invalid_checks()
    owner_checks()
    budget_checks()
    failure_checks()
    trace_checks()
    serialization_checks()
    api_checks()
    architecture_checks()
    regression_checks()
    shutil.rmtree(TMP, ignore_errors=True)
    shutil.rmtree(routing.TMP, ignore_errors=True)
    shutil.rmtree(routing.batches.TMP, ignore_errors=True)
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
