"""``interaction_mode`` at run time: which Target Selector outcomes suspend a run in ``hitl``, what then stops, what each
public API does with it, and that ``automatic`` stays as it was. Applying an answer and resuming are not here. Every model
is scripted.

    python tests/integration/workflows/test_interaction_routing.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import PHASE_COMPONENT_PATHS
import ast

import contextlib
import copy
import io
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)
SRC = os.path.join(REPO, "src")

import yaml  # noqa: E402

import tests.support.ontology_pipeline_regression_corpus as corpus  # noqa: E402
import tests.integration.batches.test_batch_runs as batches  # noqa: E402
import tests.support.workflow as s  # noqa: E402
from tests.support.target_selection import none, pick  # noqa: E402

import text2shacl.cli as cli  # noqa: E402
import text2shacl.runtime.runs as runs  # noqa: E402
from tests.support.private_run import private_run  # noqa: E402
from text2shacl.runtime.execution_budget import BudgetLedger, BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.runtime.human_interaction import (  # noqa: E402
    AUTOMATIC,
    DECLINE,
    FINISHED,
    HITL,
    SELECT,
    SUSPENDED,
    InteractionRefused,
    RunSuspended,
    check_interaction_response,
    execution_phase,
    next_interaction_sequence,
    open_interaction,
    pending_interaction,
    target_choice_interaction,
    validate_pending_interaction,
)
from text2shacl.workflows.base import RESULT_STATUSES, GenerationResult  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow as System  # noqa: E402
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from text2shacl.runtime.tracing.serialization import json_safe  # noqa: E402
from text2shacl.understanding.target_selection.selector import target_candidates  # noqa: E402
from text2shacl.config import RunConfigError, parse_run_config  # noqa: E402

CHECKS = []
TMP = tempfile.mkdtemp(prefix="text2shacl-interaction-")
SELECTOR = "ontology_target_selector"
TWO_TEXT = "Every Book of a Person must have an author."
ONE_TEXT = "Every Book must have an author."
OTHER_TEXT = "Every Book must have pages."
TWO_CLASSES = corpus.kit(TWO_TEXT, (("Book", "CLASS", s.BOOK, s.CLASS), ("Person", "CLASS", s.PERSON, s.CLASS),
                                    ("author", "PROPERTY", s.AUTHOR, s.OBJECT)))
ONE_CLASS = corpus.kit(ONE_TEXT, (("Book", "CLASS", s.BOOK, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT)))
OTHER = batches.PAGES
AFTER_SELECTION = {"decompose", "link_ontology", "select_ontology_target"}
LIMIT = 100


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def execute(*kits, selector=(), grounder=(), mode=HITL, target=None, **options):
    """A run of ``kits``: the selector's replies given, then T1. Result and state set."""
    run = s.Run(*kits, grounder=list(grounder))
    run.script(SELECTOR, *selector)
    if target is not None:
        run.request = corpus.dataclasses.replace(run.request, target=target)
    run.system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                        ontology_linker_runner_factory=s.builds(run.linker), interaction_mode=mode, **options)
    run.result, run.state = run.system.generate_with_state(run.request)
    return run


def ambiguous(**options):
    return execute(TWO_CLASSES, selector=[none("ambiguous_focus")], **options)


def calls(run, *roles):
    return {role: len(run.models[role].calls) for role in roles or run.models}


def later_calls(run):
    """Every model call of a role after the Target Selector."""
    return sum(len(model.calls) for role, model in run.models.items()
               if role not in ("decomposer", SELECTOR, "ontology_mention_extractor", "ontology_linker"))


def nodes_of(run):
    return {event["node"] for event in run.state["execution_trace"]}


def stops(run):
    return [(f["constraint_id"], f["stage"], f["reason_code"]) for f in run.state.get("constraint_execution_failures") or []]


def _finish_at_checkpoint(run, limit=10):
    """Answer "I don't know" (decline) to each final review checkpoint question until the run finishes; the requests,
    in order. Bounded: a run that kept asking would fail the checks, never loop."""
    requests = []
    while run.result is None and pending_interaction(run.state) is not None and len(requests) < limit:
        request = pending_interaction(run.state)["request"]
        requests.append(request)
        run.result, run.state = run.system.resume_with_interaction(run.state, {
            "interaction_id": request["interaction_id"], "action": "decline", "option_id": None, "note": None})
    return requests


def _same_graph(left, right):
    from rdflib import Graph
    from rdflib.compare import isomorphic
    return isomorphic(Graph().parse(data=left.result.shape, format="turtle"),
                      Graph().parse(data=right.result.shape, format="turtle"))


def is_suspended(run):
    return run.result is None and execution_phase(run.state) == SUSPENDED and pending_interaction(run.state) is not None


def not_suspended(run):
    return isinstance(run.result, GenerationResult) and execution_phase(run.state) == FINISHED \
        and "pending_interaction" not in run.state and "interaction_history" not in run.state


def refused_code(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except InteractionRefused as exc:
        return exc.code
    return None


def positive_checks():
    run = ambiguous()
    pending = run.state["pending_interaction"]
    request = pending["request"]
    check("ambiguous_focus with two candidates: generate_with_state answers (None, a suspended state)", is_suspended(run))
    check("  ... choose_target, at TARGET_SELECTION, for its reason, with an id of the run's",
          (request["interaction_id"], request["run_id"], request["constraint_id"], request["stage"], request["request_type"],
           request["reason_code"]) == ("HI:run-fixed:1", "run-fixed", "C1", "TARGET_SELECTION", "choose_target",
                                       "ambiguous_focus"))
    check("  ... H1 and H2, select or decline", [o["option_id"] for o in request["options"]] == ["H1", "H2"]
          and request["allowed_actions"] == [SELECT, DECLINE, "provide"])
    check("  ... what it asks is a valid pending interaction", validate_pending_interaction(pending) is pending)
    check("  ... no result: not even the key", "generation_result" not in run.state)
    check("  ... the selection is as the Target Selector left it: no target",
          run.state["ontology_target_selections"][0]["selection"]["target"] is None
          and run.state["ontology_target_selections"][0]["selection"]["none_reason"] == "ambiguous_focus")
    check("  ... only the stages up to it ran", nodes_of(run) == AFTER_SELECTION)
    check("  ... no model after the Target Selector", later_calls(run) == 0 and calls(run, SELECTOR)[SELECTOR] == 1)
    check("  ... no failure was invented", stops(run) == [] and not run.state.get("system_error"))
    check("  ... the state says its mode", run.state["interaction_mode"] == HITL)
    check("  ... no record after the selection", not any(run.state.get(key) for key in (
        "ontology_contexts", "semantic_groundings", "constraint_plans", "constraint_validations", "hitl_drafts")))

    run = execute(ONE_CLASS, selector=[none("not_mentioned")])
    request = run.state["pending_interaction"]["request"] if is_suspended(run) else {"options": [], "allowed_actions": []}
    check("not_mentioned with exactly one candidate: suspended", is_suspended(run))
    check("  ... options [H1], select or decline", [o["option_id"] for o in request["options"]] == ["H1"]
          and request["allowed_actions"] == [SELECT, DECLINE, "provide"] and request.get("reason_code") == "not_mentioned")
    run = execute(TWO_CLASSES, selector=[none("not_mentioned")])
    check("not_mentioned with two candidates: suspended, H1 and H2", is_suspended(run) and len(
        run.state["pending_interaction"]["request"]["options"]) == 2)
    fresh = ambiguous()
    check("the id is deterministic: the same run, the same id", fresh.state["pending_interaction"]
          == ambiguous().state["pending_interaction"])
    check("a later interaction of a run takes the next id", next_interaction_sequence(
        {"interaction_history": [{"interaction_id": "HI:run-fixed:1"}]}) == 2)


def negative_checks():
    run = ambiguous(mode=AUTOMATIC)
    check("automatic, ambiguous_focus: finished, never suspended", not_suspended(run))
    # automatic decides the target itself.
    check("  ... the Selector's table decides, recorded: a real document to review, no no_target stop",
          ("C1", "GROUNDING", "grounding_no_target") not in stops(run) and run.result.status == "REVIEW_REQUIRED"
          and run.result.details["completion"]["assumptions"][0]["kind"] == "TARGET")
    check("  ... which went on past the selection, as it did", "finalize" in {e["node"] for e in run.state["execution_trace"]}
          or "ground" in nodes_of(run))
    run = execute(TWO_CLASSES, selector=[none("not_mentioned")], mode=AUTOMATIC)
    check("automatic, not_mentioned: the same", not_suspended(run)
          and ("C1", "GROUNDING", "grounding_no_target") not in stops(run) and run.result.status == "REVIEW_REQUIRED")
    run = execute(s.CORE, selector=[pick("T1")], grounder=[s.CORE["ground"]("C1")])
    check("hitl, a target selected: goes on to READY", not_suspended(run) and run.result.status == "READY")
    run = execute(TWO_CLASSES, selector=[pick("T2")], grounder=[])
    check("hitl, a target among several selected: no interaction", not_suspended(run))
    run = execute(ONE_CLASS, selector=[none("ambiguous_focus")])
    check("hitl, ambiguous_focus with one candidate: refused by the selector's own contract, a failure, no interaction",
          not_suspended(run) and not [stop for stop in stops(run) if stop[1] == "TARGET_SELECTION"]
          and run.state["ontology_target_selection_errors"][0]["type"] == "runner_failure")
    age = corpus.kit(corpus.AGE_TEXT, (("Age", "PROPERTY", s.AGE, s.DATATYPE),))
    run = execute(age)
    # a person can settle this too.
    check("hitl, no_linked_class_term: no selector call, and a question, with the real domain as an option",
          is_suspended(run) and calls(run, SELECTOR)[SELECTOR] == 0
          and run.state["pending_interaction"]["request"]["reason_code"] == "no_linked_class_term"
          and any(s.PERSON in o["label"] for o in run.state["pending_interaction"]["request"]["options"]))
    unlinked = corpus.kit(ONE_TEXT, (("Book", "CLASS", None, None), ("author", "PROPERTY", s.AUTHOR, s.OBJECT)))
    run = execute(unlinked)
    check("hitl, a class mention the Linker left unlinked: zero candidates, a question", is_suspended(run))
    run = execute(s.CORE, selector=[ConnectionError("selector down")])
    check("hitl, the selector's backend fails: no question for a failure; the table decides", not_suspended(run)
          and not [stop for stop in stops(run) if stop[1] == "TARGET_SELECTION"]
          and run.state["ontology_target_selection_errors"][0]["type"] == "runner_failure")
    run = execute(TWO_CLASSES, selector=["not json"])
    check("hitl, the selector answers nonsense: no question for a failure; the table decides", not_suspended(run)
          and run.state["ontology_target_selection_errors"][0]["type"] == "runner_failure")
    run = execute(TWO_CLASSES, selector=[none("ambiguous_focus")],
                  budgets=BudgetLimits(run=ResourceLimits(model_calls=1)))
    failure = run.state["constraint_execution_failures"][0]
    # the budget still stops the Grounder under its own cause; the document comes from R4, with no model.
    check("hitl, no budget from the Linker on: budget_exhausted under its own cause, no interaction", not_suspended(run)
          and (failure["stage"], failure["error_type"], failure["budget"]["resource"])
          == ("GROUNDING", "budget_exhausted", "model_calls") and calls(run, SELECTOR)[SELECTOR] == 0)
    run = execute(TWO_CLASSES, selector=[none("ambiguous_focus")],
                  budgets=BudgetLimits(constraint=ResourceLimits(model_calls=0)))
    check("hitl, no constraint budget: the same", not_suspended(run)
          and run.state["constraint_execution_failures"][0]["error_type"] == "budget_exhausted")
    # The Decomposer and C1's selection spend the run's two calls; C2, which could ask, meets the Target Selector with none.
    run = execute(s.CORE, TWO_CLASSES, selector=[pick("T1"), none("ambiguous_focus")],
                  budgets=BudgetLimits(run=ResourceLimits(model_calls=2)))
    failures = {f["constraint_id"]: f for f in run.state["constraint_execution_failures"]}
    check("hitl, the budget ends at the Target Selector's own call: under budget_exhausted, and no interaction opens",
          not_suspended(run) and calls(run, SELECTOR)[SELECTOR] == 1
          and failures["C2"]["error_type"] == "budget_exhausted")
    run = ambiguous(budgets=BudgetLimits(run=ResourceLimits(context_calls=0)))
    check("hitl, no context budget is no reason, and no obstacle: the choice is the selector's", is_suspended(run))

    # The corpus, in hitl. (2026-11-26, deliberate contract change): none
    # of the 23 scenarios is a decision a person is asked at a decision point; a run whose result keeps actionable
    # Reviews now asks about them at the final review checkpoint (confirm_review) before finishing. Answered "I don't
    # know" (decline), each question is asked once, only about a Review automatic admits too, the run finishes, and the
    # document, the model calls and the usage are automatic's (a delegation regenerates nothing). A scenario that asks
    # nothing ends exactly as automatic; one that asked keeps at most automatic's Reviews (a delegated admissible one
    # becomes an internal Assumption).
    covered, finished, decision_points, same_work, same_result, subset, repeated = set(), [], [], [], [], [], []
    for scenario in corpus.scenarios_list():
        covered |= set(scenario.covers)
        if scenario.name == "no_target_no_inferred_focus":  # this one a person can now settle
            continue
        before, after = scenario.run(), scenario.run(interaction_mode=HITL)
        requests = _finish_at_checkpoint(after)
        finished.append(isinstance(after.result, GenerationResult) and execution_phase(after.state) == FINISHED)
        decision_points.append(all(r["request_type"] == "confirm_review" and r["stage"] == "REVIEW" for r in requests))
        keys = [b["issue_key"] for b in (after.state.get("review_interaction_bindings") or {}).values()]
        repeated.append(len(keys) == len(set(keys)) == len(requests))
        automatic_reviews = {(r["constraint_id"], r["kind"], r["issue_key"]) for r in before.result.details.get("reviews") or ()}
        hitl_reviews = {(r["constraint_id"], r["kind"], r["issue_key"]) for r in after.result.details.get("reviews") or ()}
        subset.append(hitl_reviews <= automatic_reviews and all(
            (b["constraint_id"], b["kind"], b["issue_key"]) in automatic_reviews
            for b in (after.state.get("review_interaction_bindings") or {}).values()))
        same_work.append(after.result.shape == before.result.shape if not requests else _same_graph(after, before))
        same_work[-1] = same_work[-1] and calls(after) == calls(before) \
            and after.state["budget_usage"] == before.state["budget_usage"]
        same_result.append(not requests and corpus.outcome(after) == scenario.expected or bool(requests))
    check("hitl: the other 22 scenarios all finish (after answering any final-checkpoint question)",
          len(finished) == 22 and all(finished))
    check("hitl: none of them asks at a decision point; only the final review checkpoint asks, each Review once",
          all(decision_points) and all(repeated))
    check("hitl: every question and every remaining Review is one automatic admits too", all(subset))
    check("hitl: each with automatic's document, model calls and usage (a delegation regenerates nothing)",
          all(same_work))
    check("hitl: a scenario that asks nothing ends exactly as automatic", all(same_result))
    check("hitl: they reach configured targets, Grounder, Linker and selector failures, the Corrector, a final review",
          {"configured_class", "configured_node", "grounder_failure", "linker_failure", "selector_failure", "corrector",
           "review", "route_failure", "no_target", "hitl"} <= covered)
    review = next(x for x in corpus.scenarios_list() if "review" in x.covers).run(interaction_mode=HITL)
    check("hitl: a final REVIEW_REQUIRED stays final", review.result.status == "REVIEW_REQUIRED"
          and execution_phase(review.state) == FINISHED)


def multiple_constraint_checks():
    kits = (s.CORE, TWO_CLASSES, OTHER)
    run = execute(*kits, selector=[pick("T1"), none("ambiguous_focus")], grounder=[])
    check("C2 of three leaves a choice: suspended on C2", is_suspended(run)
          and run.state["pending_interaction"]["request"]["constraint_id"] == "C2")
    check("the Linker stage had reached all three: that work stands", len(run.linker.inputs) == 3
          and [r["constraint_id"] for r in run.state["ontology_linking_results"]] == ["C1", "C2", "C3"])
    check("the selector stage stops there: C1 and C2 selected, C3 not",
          [r["constraint_id"] for r in run.state["ontology_target_selections"]] == ["C1", "C2"])
    check("the selector's model was called for C1 and C2 only", calls(run, SELECTOR)[SELECTOR] == 2)
    check("C1, with its target, did not go on either", run.state.get("ontology_contexts") == []
          and run.state.get("semantic_groundings") == [] and later_calls(run) == 0)
    check("no stage after the selector, for any constraint", nodes_of(run) == AFTER_SELECTION)
    check("no finalize", "generation_result" not in run.state and "finalize" not in nodes_of(run))
    run = execute(TWO_CLASSES, OTHER, selector=[none("ambiguous_focus"), none("not_mentioned")])
    check("two that could ask: only the first does, and there is no queue", is_suspended(run)
          and run.state["pending_interaction"]["request"]["constraint_id"] == "C1"
          and calls(run, SELECTOR)[SELECTOR] == 1 and "interaction_history" not in run.state)
    run = execute(s.CORE, TWO_CLASSES, selector=[pick("T1"), pick("T2")], grounder=[])
    check("nothing to ask of any: the run goes on", run.result is not None and execution_phase(run.state) == FINISHED)


def option_checks():
    run = ambiguous()
    pending = run.state["pending_interaction"]
    linking = run.state["ontology_linking_results"][0]
    candidates = target_candidates(linking)
    check("the options are the selector's candidates, in order: link ids behind H<n>",
          [pending["bindings"][o["option_id"]] for o in pending["request"]["options"]] == [c.link_id for c in candidates])
    check("a binding holds a link id, never a URI", all(ref.startswith("L:C1.M") and "http" not in ref
                                                        for ref in pending["bindings"].values()))
    check("the URI is only display, in a label", s.BOOK in pending["request"]["options"][0]["label"])
    check("the property of that constraint is no option", not any(s.AUTHOR in o["label"] for o in pending["request"]["options"]))
    selection = run.state["ontology_target_selections"][0]
    constraint = run.state["constraints"][0]
    stale = copy.deepcopy(linking)
    stale["links"][0]["status"] = "superseded"
    built = target_choice_interaction("run-fixed", 1, constraint, stale, selection)
    check("an inactive link: ambiguous_focus has one candidate left, so no interaction", built is None)
    declined = {**selection, "selection": {**selection["selection"], "none_reason": "not_mentioned"}}
    built = target_choice_interaction("run-fixed", 1, constraint, stale, declined)
    check("  ... not_mentioned offers the active one only", len(built["request"]["options"]) == 1
          and stale["links"][0]["link_id"] not in built["bindings"].values()
          and s.BOOK not in built["request"]["options"][0]["label"])
    unlinked = copy.deepcopy(linking)
    unlinked["links"][0].update(outcome="no_link", uri=None, entity_types=[])
    built = target_choice_interaction("run-fixed", 1, constraint, unlinked, declined)
    check("a no_link mention is no option", unlinked["links"][0]["link_id"] not in built["bindings"].values())
    typed = copy.deepcopy(linking)
    for link in typed["links"][:2]:
        link["entity_types"] = ["object_property"]
    check("no class left: no interaction, whatever the reason",
          target_choice_interaction("run-fixed", 1, constraint, typed, declined) is None)
    context_only = corpus.kit(TWO_TEXT, (("Book", "CLASS", s.BOOK, s.CLASS), ("Person", "CLASS", None, None),
                                         ("author", "PROPERTY", s.AUTHOR, s.OBJECT)))
    run = execute(context_only, selector=[none("not_mentioned")])
    check("a term the ontology has and the Linker did not link (Person, also in the context) is no option", is_suspended(run)
          and not any(s.PERSON in o["label"] for o in run.state["pending_interaction"]["request"]["options"]))
    selected = {**selection, "selection": {**selection["selection"], "target": {"kind": "CLASS", "uri": s.BOOK},
                                           "none_reason": None}}
    check("with a target: nothing to ask", target_choice_interaction("run-fixed", 1, constraint, linking, selected) is None)
    response = {"interaction_id": "HI:run-fixed:1", "action": SELECT, "option_id": s.BOOK, "note": None}
    check("an answer naming the URI is refused", refused_code(check_interaction_response, ambiguous().state, response)
          == "invalid_response")


def guard_checks():
    run = ambiguous()
    state = run.state
    frozen = copy.deepcopy(state["pending_interaction"])
    system = run.system
    methods = {"decompose": system._decompose, "link_ontology": system._link_ontology,
               "select_ontology_target": system._select_ontology_target, "initial_context": system._initial_context,
               "ground": system._ground, "correct": system._correct, "fallback_routes": system._fallback_routes,
               "hitl_draft_fallback": system._hitl_draft_fallback, "finalize": system._finalize}
    for name, node in methods.items():
        check(f"a node refuses a suspended state: {name}", refused_code(
            system_module._keeping_budget_usage(node), state, {"configurable": {}}) == "run_suspended")
    wrapped = system._graph.builder.nodes["ground"].runnable
    check("the graph's own ground node refuses it, and calls no model", refused_code(
        wrapped.invoke, state, {"configurable": {"agents": {}, "recorder": None, "budget": None}}) == "run_suspended"
        and later_calls(run) == 0)
    check("invoking the graph on a suspended state does no work", refused_code(
        system._graph.invoke, state, {"recursion_limit": 10, "configurable": {"agents": {}, "recorder": None,
                                                                              "budget": None}}) == "run_suspended")
    check("a document recovery of a suspended run is refused", refused_code(
        system.recover_document, state, {"C1": []}, None, "document") == "run_suspended")
    check("the pending interaction survived all of it", state["pending_interaction"] == frozen)
    router = system_module._stopping_when_suspended(lambda _: "next")
    check("a router sends a suspended run to the end, not to finalize", router(state) == system_module.END
          and router({"pending_interaction": None}) == "next")
    check("no second one opens", refused_code(open_interaction, state, target_choice_interaction(
        "run-fixed", 2, state["constraints"][0], state["ontology_linking_results"][0],
        state["ontology_target_selections"][0])) == "interaction_already_pending")
    update = system._suspension(state, {"configurable": {}}, "C1", state["ontology_target_selections"][0])
    check("the runtime path to a second one stops the run under that cause, and writes no pending interaction",
          update["system_error"]["type"] == "interaction_already_pending" and "pending_interaction" not in update)
    broken = dict(state, run_id="not a run id", pending_interaction=None)
    update = system._suspension(broken, {"configurable": {}}, "C1", state["ontology_target_selections"][0])
    check("a request that cannot be built stops the run: invalid state is no interaction",
          update["system_error"]["type"] == "invalid_request" and "pending_interaction" not in update)

    review = GenerationResult(shape="# doc", valid=False, status="REVIEW_REQUIRED")
    closed = {"interaction_id": state["pending_interaction"]["request"]["interaction_id"]}
    check("SUSPENDED with a result is refused", refused_code(execution_phase, {**state, "generation_result": review})
          == "invalid_request")
    check("a pending interaction the history closed is refused: no stale one", refused_code(
        execution_phase, {**state, "interaction_history": [closed]}) == "invalid_request")
    check("FINISHED has nothing pending: a result alone", execution_phase({"generation_result": review}) == FINISHED)
    check("no result status is a suspension, and a result cannot claim one", SUSPENDED not in RESULT_STATUSES)
    try:
        GenerationResult(shape="", valid=False, status=SUSPENDED)
        made = True
    except ValueError:
        made = False
    check("  ... GenerationResult refuses it", not made)
    check("an unknown mode builds no system", _raises(lambda: System(interaction_mode="manual"), ValueError))


def _raises(function, kind):
    try:
        function()
    except kind:
        return True
    return False


def budget_checks():
    limits = BudgetLimits(run=ResourceLimits(model_calls=LIMIT, context_calls=LIMIT))
    run = execute(s.CORE, TWO_CLASSES, OTHER, selector=[pick("T1"), none("ambiguous_focus")], budgets=limits)
    usage = run.state["budget_usage"]
    ledger = BudgetLedger(limits, usage)
    made = sum(len(model.calls) for model in run.models.values())
    check("what the run consumed is exactly the calls its models received", LIMIT - ledger.remaining("model_calls", "run")
          == made == 3)
    check("no context call", ledger.remaining("context_calls", "run") == LIMIT)
    selected_only = execute(s.CORE, TWO_CLASSES, OTHER, selector=[pick("T1"), pick("T1"), pick("T1")], budgets=limits,
                            mode=AUTOMATIC)
    check("the selector's calls are charged per constraint: C3 has none in the suspended run",
          usage["constraints"].get("C3", {}).get("model_calls", 0) == 0
          and selected_only.state["budget_usage"]["constraints"]["C3"]["model_calls"] >= 1)
    check("suspending changed nothing: the same usage on every run", usage == execute(
        s.CORE, TWO_CLASSES, OTHER, selector=[pick("T1"), none("ambiguous_focus")], budgets=limits).state["budget_usage"])
    frozen = copy.deepcopy(usage)
    state = {**run.state, "pending_interaction": None}
    update = run.system._suspension(state, {"configurable": {}}, "C2", run.state["ontology_target_selections"][1])
    # Beside the pending interaction, only the provenance record that no draft is decided while suspended.
    check("opening an interaction writes no budget field, and spends nothing",
          set(update) == {"pending_interaction", "draft_decisions"}
          and {(d["decision"], d["reason"]) for d in update["draft_decisions"]} == {("BLOCKED", "HITL_SUSPENDED")}
          and usage == frozen and sum(len(model.calls) for model in run.models.values()) == made)
    check("the ledger of a restored usage goes on from it", BudgetLedger(limits, json.loads(json.dumps(usage))).remaining(
        "model_calls", "run") == LIMIT - made)


def draft_checks():
    run = ambiguous()
    check("a suspended run runs no draft: neither its node nor its model",
          "hitl_draft_fallback" not in nodes_of(run) and "hitl_drafts" not in {k for k, v in run.state.items() if v}
          and calls(run, system_module.HITL_DRAFT_ROLE)[system_module.HITL_DRAFT_ROLE] == 0)
    run = execute(TWO_CLASSES, selector=[pick("T1")], grounder=[])
    check("a finished hitl run keeps its draft fallback", "hitl_draft_fallback" in nodes_of(run))
    automatic = ambiguous(mode=AUTOMATIC)
    # automatic decides a real target, so the fallback always has one.
    check("automatic keeps it too, with the Selector's real target", automatic.state["hitl_drafts"][0]["status"] == "DRAFTED"
          and automatic.state["hitl_drafts"][0]["reason_code"] != "no_authoritative_target")


def trace_checks():
    off = ambiguous()
    directory = os.path.join(TMP, "trace")
    on = ambiguous(trace_config=TraceConfig(level="SUMMARY", output_dir=directory))
    check("with a trace: the same suspension", is_suspended(on) and on.state["pending_interaction"] == off.state[
        "pending_interaction"])
    check("  ... the same usage", on.state["budget_usage"] == off.state["budget_usage"])
    path = [os.path.join(root, name) for root, _, names in os.walk(directory) for name in names if name == "trace.json"
            or (name.endswith(".json") and name != "graph.json")][0]
    trace = json.load(open(path, encoding="utf-8"))
    check("the trace ends suspended", trace["run"]["status"] == "suspended")
    events = trace.get("interaction_events") or [{}]
    check("one interaction_requested", len(events) == 1 and events[0].get("event") == "interaction_requested")
    event = events[0]
    check("  ... its fields", event.get("interaction_id") == "HI:run-fixed:1" and event.get("constraint_id") == "C1"
          and event.get("stage") == "TARGET_SELECTION" and event.get("request_type") == "choose_target"
          and event.get("reason_code") == "ambiguous_focus" and event.get("option_ids") == ["H1", "H2"]
          and event.get("allowed_actions") == [SELECT, DECLINE, "provide"])
    check("  ... at the selector's step", event.get("step_id") == next(
        step["step_id"] for step in trace["steps"] if step["technical_node"] == "select_ontology_target"))
    check("  ... no label, evidence, binding or state", not ({"options", "evidence", "bindings", "note", "state"} & set(event))
          and s.BOOK not in json.dumps(event))
    check("no step after the selector's", trace["steps"][-1]["technical_node"] == "select_ontology_target")
    automatic = execute(s.CORE, grounder=[s.CORE["ground"]("C1")], mode=AUTOMATIC,
                        trace_config=TraceConfig(level="SUMMARY", output_dir=os.path.join(TMP, "trace-automatic")))
    written = automatic.system.trace_config.output_dir
    path = [os.path.join(root, name) for root, _, names in os.walk(written) for name in names
            if name.endswith(".json") and name != "graph.json"][0]
    check("an automatic trace holds no interaction key", "interaction_events" not in json.load(open(path, encoding="utf-8")))


def serialization_checks():
    run = ambiguous(budgets=BudgetLimits(run=ResourceLimits(model_calls=LIMIT)))
    text = json.dumps(json_safe(dict(run.state)), sort_keys=True)
    restored = json.loads(text)
    pending = restored["pending_interaction"]
    check("a suspended state goes through json_safe and JSON", isinstance(text, str) and pending is not None)
    check("  ... execution_phase", execution_phase(restored) == SUSPENDED)
    check("  ... the pending interaction, whole", pending == run.state["pending_interaction"])
    check("  ... interaction_id, bindings, allowed actions", pending["request"]["interaction_id"] == "HI:run-fixed:1"
          and set(pending["bindings"]) == {"H1", "H2"} and pending["request"]["allowed_actions"] == [SELECT, DECLINE, "provide"])
    check("  ... budget_usage", restored["budget_usage"] == run.state["budget_usage"])
    check("  ... interaction_mode", restored["interaction_mode"] == HITL)
    again = json.loads(json.dumps(json_safe(dict(ambiguous(
        budgets=BudgetLimits(run=ResourceLimits(model_calls=LIMIT))).state))))
    check("  ... deterministically", (again["pending_interaction"], again["budget_usage"])
          == (pending, restored["budget_usage"]))
    check("  ... and it would still recognise its answer", check_interaction_response(restored, {
        "interaction_id": "HI:run-fixed:1", "action": SELECT, "option_id": "H2", "note": None})["ref"]
        == run.state["pending_interaction"]["bindings"]["H2"])


def document_for(text, name, **blocks):
    return parse_run_config({"input": {"constraint": text, "ontology": s.ONTOLOGY},
                             "inference": {"backend": "databricks", "model": "gpt-oss-120b"},
                             "output": {"run_id": name}, **blocks}, base_dir=TMP)


def models_for(*kits, selector=()):
    run = s.Run(*kits, grounder=[])
    run.script(SELECTOR, *selector)
    return run.models


def api_checks():
    run = s.Run(TWO_CLASSES, grounder=[])
    run.script(SELECTOR, none("ambiguous_focus"))
    system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                    ontology_linker_runner_factory=s.builds(run.linker), interaction_mode=HITL)
    try:
        answered, raised = system.generate(run.request), None
    except RunSuspended as exc:
        answered, raised = None, exc
    check("generate raises RunSuspended, never a result", answered is None and isinstance(raised, RunSuspended))
    check("  ... its own type, not a RuntimeError to parse", raised is not None and not isinstance(raised, RuntimeError)
          and not isinstance(raised, ValueError))
    check("  ... with the state", raised.state["pending_interaction"]["request"]["interaction_id"] == "HI:run-fixed:1"
          and execution_phase(raised.state) == SUSPENDED)
    check("  ... and the request, without what only the run reads", raised.request["interaction_id"] == "HI:run-fixed:1"
          and "bindings" not in raised.request)
    check("RunSuspended needs a suspended state", refused_code(RunSuspended, {"run_id": "x"}) == "invalid_request")
    done = s.Run(s.CORE)
    automatic = System(done.config, models=done.models, run_id_factory=lambda: done.run_id,
                       ontology_linker_runner_factory=s.builds(done.linker))
    check("automatic's generate returns its result", automatic.generate(done.request).status == "READY")
    check("the default is automatic", automatic.interaction_mode == AUTOMATIC)

    config = document_for(TWO_TEXT, "suspended", system={"interaction_mode": "hitl"})
    outcome = runs.execute_run(config, models=models_for(TWO_CLASSES, selector=[none("ambiguous_focus")]), cwd=TMP)
    directory = outcome.run_directory
    written = json.load(open(os.path.join(directory, runs.INTERACTION_REQUEST_FILE), encoding="utf-8"))
    check("execute_run (from a configuration, the productive Linker): suspended, exit code 3", outcome.suspended
          and outcome.exit_code == runs.EXIT_SUSPENDED == 3)
    check("  ... interaction_request.json is the request, without bindings", written == outcome.interaction
          and written["request_type"] == "choose_target" and "bindings" not in written
          and set(written) == {"interaction_id", "run_id", "constraint_id", "stage", "request_type", "reason_code",
                               "allowed_actions", "accepts", "options", "evidence"})
    check("  ... the id carries the run's own id", written["interaction_id"] == "HI:suspended:1")
    check("  ... no result, no document", not os.path.exists(os.path.join(directory, "result.json"))
          and not os.path.exists(os.path.join(directory, "shapes.ttl")))
    private = private_run(directory)  # the run's own records stay in its private store
    manifest = json.load(open(os.path.join(private, "manifest.json"), encoding="utf-8"))
    check("  ... the manifest says suspended, and neither valid nor invalid", manifest["status"] == "suspended"
          and manifest["execution_phase"] == SUSPENDED and "result_status" not in manifest)
    check("  ... it lists the request among its outputs", runs.INTERACTION_REQUEST_FILE in {
        item["path"] for item in manifest["outputs"]})
    resolved = json.load(open(os.path.join(private, "resolved_config.json"), encoding="utf-8"))
    check("  ... the configuration says hitl", resolved["system"]["interaction_mode"] == HITL)
    check("  ... the outcome has no status, no verdict: not valid, not an error", outcome.status is None
          and outcome.valid is False and outcome.system_error is None and outcome.constraints == [])
    check("  ... and keeps the state, in this process", execution_phase(outcome.state) == SUSPENDED)
    lines = cli.run_summary(outcome)
    check("  ... the CLI says so, with no status and no shapes", any("SUSPENDED" in line for line in lines)
          and not any(line.startswith(("Status", "Shapes", "Valid")) for line in lines))
    events = [json.loads(line) for line in open(os.path.join(private, "trace", "events.jsonl"), encoding="utf-8")]
    check("  ... its trace (run layout) holds the event, and ends suspended",
          [e["event"] for e in events if e["record"] == "interaction"] == ["interaction_requested"]
          and events[-1]["status"] == "suspended")

    path = os.path.join(TMP, "cli", "run.yaml")
    os.makedirs(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump({"input": {"constraint": TWO_TEXT, "ontology": s.ONTOLOGY}, "system": {"interaction_mode": "hitl"},
                        "inference": {"backend": "databricks", "model": "gpt-oss-120b"},
                        "output": {"output_dir": os.path.join(TMP, "cli", "out")}}, handle)
    real, models = runs.execute_run, models_for(TWO_CLASSES, selector=[none("ambiguous_focus")])
    runs.execute_run = lambda config: real(config, models=models, cwd=TMP)
    code, printed = None, io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            try:
                code = cli.main(["generate", "--config", path])
            except SystemExit as exc:
                code = exc.code
    finally:
        runs.execute_run = real
    check("text2shacl generate: exit status 3, and the run is said to be suspended", code == 3
          and "SUSPENDED" in printed.getvalue() and os.path.exists(os.path.join(TMP, "cli", "out",
                                                                                runs.INTERACTION_REQUEST_FILE)))

    plain = document_for(ONE_TEXT, "finished", system={"interaction_mode": "hitl"})
    outcome = runs.execute_run(plain, models=_core_models(), cwd=TMP)
    check("execute_run in hitl with nothing to ask: finished, exit code 0, its files", not outcome.suspended
          and outcome.exit_code == 0 and os.path.exists(os.path.join(outcome.run_directory, "result.json"))
          and not os.path.exists(os.path.join(outcome.run_directory, runs.INTERACTION_REQUEST_FILE)))


def _core_models():
    run = s.Run(s.CORE)
    return run.models


def batch_checks():
    lines = [{"id": "asks", "constraint": TWO_TEXT}, {"id": "goes-on", "constraint": s.CORE["text"]},
             {"id": "asks-too", "constraint": TWO_TEXT}]
    config = batches.load("independent-hitl", "independent", lines, system={"interaction_mode": "hitl"})
    models = batches.models_for((TWO_CLASSES,), (s.CORE,), (TWO_CLASSES,))
    models[SELECTOR].replies += [none("ambiguous_focus"), pick("T1"), none("not_mentioned")]
    # The kit's grounder replies were queued per item; only the one that goes on takes one.
    models["grounder"].replies = [reply for reply in models["grounder"].replies if reply is not None]
    outcome = runs.execute_run(config, models=models, cwd=batches.TMP)
    statuses = {item.id: item.status for item in outcome.items}
    check("an independent batch: each item on its own", statuses == {"asks": SUSPENDED, "goes-on": "READY",
                                                                     "asks-too": SUSPENDED})
    asks, goes, too = outcome.items
    check("  ... an item keeps its own pending interaction, under its own run", asks.interaction["run_id"]
          == f"{outcome.run_id}.{asks.safe_id}" and too.interaction["run_id"] == f"{outcome.run_id}.{too.safe_id}"
          and asks.state is not too.state and asks.state["pending_interaction"] != too.state["pending_interaction"])
    check("  ... each has its own budget usage", asks.state["budget_usage"] is not too.state["budget_usage"]
          and set(asks.state["budget_usage"]["constraints"]) == {"C1"})
    check("  ... no pending interaction of the batch", not hasattr(outcome, "pending_interaction"))
    check("  ... its request in its own directory, and no result", os.path.exists(os.path.join(
        asks.directory, runs.INTERACTION_REQUEST_FILE)) and not os.path.exists(os.path.join(asks.directory, "result.json"))
        and asks.result is None)
    check("  ... the other item's files are as ever", os.path.exists(os.path.join(goes.directory, "result.json")))
    check("  ... the batch has no verdict yet: exit code 3", outcome.status == SUSPENDED and outcome.valid is False
          and outcome.exit_code == 3)
    summary = json.load(open(os.path.join(private_run(outcome.run_directory), "summary.json"), encoding="utf-8"))
    check("  ... the summary counts them apart", (summary["suspended"], summary["ready"], summary["invalid"]) == (2, 1, 0))
    check("  ... each item says on what", summary["items"][0]["interaction_id"] == asks.interaction["interaction_id"]
          and "interaction_id" not in summary["items"][1])
    manifest = json.load(open(os.path.join(private_run(outcome.run_directory), "manifest.json"), encoding="utf-8"))
    check("  ... the manifest says suspended", manifest["status"] == "suspended")
    check("  ... the CLI lists them, with no shapes", not any(line.startswith("Shapes") for line in cli.run_summary(outcome))
          and any(SUSPENDED in line for line in cli.run_summary(outcome)))

    config = batches.load("combined-hitl", "combined", lines, system={"interaction_mode": "hitl"})
    models = batches.models_for((TWO_CLASSES,), (s.CORE,), (TWO_CLASSES,))
    try:
        runs.execute_run(config, models=models, cwd=batches.TMP)
        where = None
    except RunConfigError as exc:
        where = exc.path
    check("a combined batch in hitl: a configuration error, at the mode", where == "system.interaction_mode")
    check("  ... before anything: no model called, no directory", sum(len(m.calls) for m in models.values()) == 0
          and not os.path.exists(os.path.join(batches.TMP, "runs", "combined-hitl")))
    config = batches.load("combined-automatic", "combined", lines[1:2], system={"interaction_mode": "automatic"})
    check("a combined batch in automatic runs", runs.execute_run(config, models=batches.models_for((s.CORE,)),
                                                                 cwd=batches.TMP).items[0].status == "READY")
    config = batches.load("independent-automatic", "independent", lines[:1])
    models = batches.models_for((TWO_CLASSES,))
    models[SELECTOR].replies += [none("ambiguous_focus")]
    models["grounder"].replies = []
    outcome = runs.execute_run(config, models=models, cwd=batches.TMP)
    summary = json.load(open(os.path.join(private_run(outcome.run_directory), "summary.json"), encoding="utf-8"))
    check("an independent batch in automatic: the same ambiguity is a result, and its summary has no new key",
          outcome.items[0].status == "REVIEW_REQUIRED" and outcome.status == "REVIEW_REQUIRED" and outcome.exit_code == 1
          and "suspended" not in summary and "interaction_id" not in summary["items"][0])


def automatic_checks():
    same = []
    for scenario in corpus.scenarios_list():
        omitted, explicit = scenario.run(), scenario.run(interaction_mode=AUTOMATIC)
        same.append(corpus.outcome(omitted) == scenario.expected == corpus.outcome(explicit)
                    and omitted.result.shape == explicit.result.shape and calls(omitted) == calls(explicit)
                    and omitted.state["budget_usage"] == explicit.state["budget_usage"]
                    and omitted.system.describe_execution_graph() == explicit.system.describe_execution_graph()
                    and not_suspended(omitted) and not_suspended(explicit) and "interaction_mode" not in omitted.state)
    check("mode omitted and automatic: the 23 scenarios, the same result, document, calls, usage and graph",
          len(same) == 23 and all(same))
    for reason in ("ambiguous_focus", "not_mentioned"):
        omitted = s.Run(TWO_CLASSES, grounder=[]).script(SELECTOR, none(reason))
        omitted.go()
        explicit = execute(TWO_CLASSES, selector=[none(reason)], mode=AUTOMATIC)
        check(f"{reason}, mode omitted and automatic: the same result", not_suspended(omitted) and not_suspended(explicit)
              and omitted.result.status == explicit.result.status == "REVIEW_REQUIRED" and stops(omitted) == stops(explicit))
    default = System()
    check("automatic's graph has no way out but finalize", not any(
        edge[0] != "finalize" and edge[1] == system_module.END for edge in _edges(default)))
    hitl = System(interaction_mode=HITL)
    routed = {edge[0] for edge in _edges(hitl) if edge[1] == system_module.END}
    check("hitl's graph can stop after every node", routed == set(_edges_sources(default)))
    check("a hitl graph can still be described", hitl.describe_execution_graph() is not None)


def _edges(system):
    return [(edge.source, edge.target) for edge in system._graph.get_graph().edges]


def _edges_sources(system):
    return {source for source, _ in _edges(system) if source not in ("__start__",)}


def _modules():
    for root, _, names in os.walk(os.path.join(SRC, "text2shacl")):
        for name in names:
            if name.endswith(".py"):
                path = os.path.join(root, name)
                with open(path, encoding="utf-8") as handle:
                    yield os.path.relpath(path, os.path.join(SRC, "text2shacl")), ast.parse(handle.read())


def _called(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            names.add(node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None))
    return names


def _strings(tree):
    """The string constants of the code: docstrings left out."""
    docs = {id(node.body[0].value) for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body
            and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    return {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and id(node) not in docs}


def architecture_checks():
    modules = dict(_modules())
    openers = sorted(path for path, tree in modules.items() if path != "runtime/human_interaction.py"
                     and _called(tree) & {"open_interaction", "target_choice_interaction"})
    check("one module opens an interaction", openers == ["workflows/full/workflow.py"])
    tree = modules[openers[0]]
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    using = sorted(name for name, node in functions.items() if _called(node) & {"open_interaction", "target_choice_interaction"})
    # (2026-11-26, deliberate contract change): the final review checkpoint
    # is the third, and last, place a run asks.
    check("  ... in the three functions that ask: a target's, a semantic gap's and the final review checkpoint's",
          using == ["_resolve_semantic_gaps", "_review_checkpoint", "_suspension"])
    callers = sorted(name for name, node in functions.items() if "_suspension" in _called(node))
    check("  ... which only the Target Selector's node reaches", callers == ["_select_ontology_target"])
    interactive = {"input", "getpass", "sleep", "readline", "wait_for_edge"}
    stdin = sorted(path for path, tree in modules.items() if path in (
        "runtime/human_interaction.py", "runtime/runs.py", "runtime/batch_runs.py", openers[0]) and (
            _called(tree) & interactive or any(isinstance(node, ast.Attribute) and node.attr == "stdin"
                                               for node in ast.walk(tree))))
    check("no input, no stdin, no sleep where a run suspends", stdin == [])
    # The agents and their support modules: the phase packages of the workflow (formerly agents/ and agents/utils/).
    agents = {path: tree for path, tree in modules.items() if path in PHASE_COMPONENT_PATHS}
    readers = sorted(path for path, tree in agents.items() if _strings(tree) & {"pending_interaction", "interaction_history"})
    check("no agent reads a pending interaction: no ConstraintAuthority, grounding input or draft can depend on it", not readers)
    importers = sorted(path for path, tree in agents.items() if any(
        isinstance(node, ast.ImportFrom) and node.module == "text2shacl.runtime.human_interaction" for node in ast.walk(tree)))
    check("no agent imports the contract, the HITL draft fallback included", not importers)
    check("the draft fallback's node writes only its own field", "pending_interaction" not in _strings(functions["_hitl_draft_fallback"]))
    check("the contract calls no model", "invoke" not in _called(modules["runtime/human_interaction.py"]))
    grounding = sorted(path for path, tree in modules.items() if path in ("understanding/grounding/grounding_input.py", "understanding/linking/contracts.py")
                       and _strings(tree) & {"pending_interaction"})
    check("the authority's own modules name no interaction", not grounding)
    check("the selector's own module knows no interaction: a choice stays the orchestrator's to ask",
          "human_interaction" not in {getattr(node, "module", None) for node in ast.walk(modules["understanding/target_selection/selector.py"])})
    run = ambiguous()
    check("a suspended run cannot finalize", refused_code(system_module._keeping_budget_usage(run.system._finalize), run.state,
                                                          {"configurable": {}}) == "run_suspended")
    response = {"interaction_id": "HI:run-fixed:1", "action": SELECT, "option_id": "H1", "note": None}
    for key in ("uri", "sparql", "state_patch"):
        check(f"a response brings no {key}", refused_code(check_interaction_response, run.state, {**response, key: "x"})
              == "invalid_response")


def main():
    positive_checks()
    negative_checks()
    multiple_constraint_checks()
    option_checks()
    guard_checks()
    budget_checks()
    draft_checks()
    trace_checks()
    serialization_checks()
    api_checks()
    batch_checks()
    automatic_checks()
    architecture_checks()
    shutil.rmtree(TMP, ignore_errors=True)
    shutil.rmtree(batches.TMP, ignore_errors=True)
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
