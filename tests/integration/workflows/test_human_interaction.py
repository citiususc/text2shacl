"""Human interaction (``text2shacl.runtime.human_interaction``): ``interaction_mode``, the request and the response, what a pending
interaction is in the state, and that nothing a person answers can carry a term. No run suspends yet: every automatic
run is compared with the contract, never changed by it.

    python tests/integration/workflows/test_human_interaction.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import PHASE_COMPONENT_PATHS, references_module
import ast

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)
SRC = os.path.join(REPO, "src")

import yaml  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402

import tests.support.ontology_pipeline_regression_corpus as corpus  # noqa: E402
import tests.support.workflow as scenarios  # noqa: E402
import tests.unit.understanding.test_ontology_linker_config as linker_config  # noqa: E402
from tests.support.target_selection import BOOK, CLASS, PERSON, PROPERTY, AUTHOR, Model, linking, none, pick, term  # noqa: E402

from text2shacl.runtime.execution_budget import BudgetLedger, BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.runtime.human_interaction import (  # noqa: E402
    AUTOMATIC,
    DECLINE,
    DEFAULT_INTERACTION_MODE,
    FINISHED,
    HITL,
    INTERACTION_ACTIONS,
    INTERACTION_EVENTS,
    INTERACTION_MODES,
    INTERACTION_REQUEST_TYPES,
    INTERACTION_STAGES,
    INVALIDATED,
    MAX_NOTE_LENGTH,
    RUNNING,
    SELECT,
    SUSPENDED,
    InteractionRefused,
    check_interaction_response,
    execution_phase,
    interaction_id,
    interaction_trace_event,
    invalidate_interactions,
    next_interaction_sequence,
    open_interaction,
    pending_interaction,
    resolve_interaction,
    target_choice_interaction,
    validate_interaction_request,
    validate_interaction_response,
    validate_pending_interaction,
)
from text2shacl.workflows.base import RESULT_STATUSES, GenerationResult  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.workflows.full.system_state import FullWorkflowState  # noqa: E402
from text2shacl.understanding.ontology_contracts import ContractViolation  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target, target_candidates  # noqa: E402
from text2shacl.config import RunConfigError, load_run_config, resolved_config  # noqa: E402

CHECKS = []
SCOPE = "Every Book of a Person must have an author."
CONSTRAINT = {"constraint_id": "C1", "text": SCOPE}
LINKED = linking(SCOPE, term("Book", "CLASS", BOOK, CLASS), term("Person", "CLASS", PERSON, CLASS),
                 term("author", "PROPERTY", AUTHOR, PROPERTY))
RAW_URI = "http://evil.example/Injected"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def selection(reply, result=LINKED, **kwargs):
    model = Model(reply) if reply is not None else None
    return constraint_target_selection("C1", select_target(result, scope_text=SCOPE, model=model, **kwargs))


def pending(sequence=1, run_id="run-1", reason="ambiguous_focus"):
    return target_choice_interaction(run_id, sequence, CONSTRAINT, LINKED, selection(none(reason)))


def answer(identifier="HI:run-1:1", action=SELECT, option="H1", note=None):
    return {"interaction_id": identifier, "action": action, "option_id": option, "note": note}


def refused(function, *args, **kwargs):
    """The code of the InteractionRefused it raises (None when it raises nothing, the exception's name otherwise)."""
    try:
        function(*args, **kwargs)
    except InteractionRefused as exc:
        return exc.code
    except Exception as exc:
        return type(exc).__name__
    return None


def edited(value, edit):
    copied = copy.deepcopy(value)
    edit(copied)
    return copied


def canonical(value):
    return json.dumps(value, sort_keys=True)


def suspended(usage=None):
    state = {"run_id": "run-1", "budget_usage": usage or BudgetLedger(BudgetLimits()).snapshot()}
    return {**state, **open_interaction(state, pending())}


def mode_of(value):
    return linker_config.parse(None, system={"interaction_mode": value}).system.interaction_mode


def config_checks():
    default = linker_config.parse()
    check("default: automatic, recorded as a default", default.system.interaction_mode == AUTOMATIC == DEFAULT_INTERACTION_MODE
          and default.sources["system.interaction_mode"] == "default")
    check("a run configuration has exactly the two public values", INTERACTION_MODES == ("automatic", "hitl"))
    check("automatic is valid, and comes from the yaml", mode_of("automatic") == AUTOMATIC and linker_config.parse(
        None, system={"interaction_mode": "automatic"}).sources["system.interaction_mode"] == "yaml")
    check("hitl is valid for the loader", mode_of("hitl") == HITL)
    check("null means not specified", mode_of(None) == AUTOMATIC)
    for bad in ("manual", "AUTOMATIC", "", 1, True, False, ["hitl"], {"mode": "hitl"}):
        try:
            mode_of(bad)
            where = None
        except RunConfigError as exc:
            where = exc.path
        check(f"{bad!r} is refused, at system.interaction_mode", where == "system.interaction_mode")
    check("the resolved configuration says the effective mode, defaults included",
          resolved_config(default)["system"]["interaction_mode"] == AUTOMATIC
          and resolved_config(linker_config.parse(None, system={"interaction_mode": "hitl"}))["system"]
          ["interaction_mode"] == HITL)
    # The every-key template is the runnable advanced example (examples/single/advanced.yaml).
    template_path = os.path.join(REPO, "examples", "single", "advanced.yaml")
    template = yaml.safe_load(open(template_path, encoding="utf-8"))
    check("the template documents the default", template["system"]["interaction_mode"] == "automatic")
    check("the template loads with it", load_run_config(template_path).system.interaction_mode == AUTOMATIC)
    run = scenarios.Run(scenarios.CORE)
    build = system_module.FullWorkflow.from_run_config
    check("automatic: a system is built, as before", build(default, models=run.models) is not None)
    check("hitl: a system is built in that mode, never as automatic", build(
        linker_config.parse(None, system={"interaction_mode": "hitl"}), models=run.models).interaction_mode == HITL)
    check("the mode is no budget: no limit of people to configure",
          not any(hasattr(default.budgets, name) or hasattr(default.system, name)
                  for name in ("max_human_interactions", "human_interactions")))
    check("the mode is not in what a batch item may set", "interaction_mode" not in __import__(
        "text2shacl.config.schema", fromlist=["BATCH_ITEM_FIELDS"]).BATCH_ITEM_FIELDS)
    check("the system's own configuration is unchanged: a run's details do not gain the mode",
          "interaction_mode" not in system_module.FullWorkflowConfig().as_dict())


def builder_checks():
    item = pending()
    request = item["request"]
    candidates = target_candidates(LINKED)
    check("ambiguous_focus: a request for the constraint, at its stage, for its reason",
          (request["run_id"], request["constraint_id"], request["stage"], request["request_type"], request["reason_code"])
          == ("run-1", "C1", "TARGET_SELECTION", "choose_target", "ambiguous_focus"))
    check("not_mentioned asks too", pending(reason="not_mentioned")["request"]["reason_code"] == "not_mentioned")
    check("the options are exactly the Target Selector's candidates, in order (a property is none of them)",
          [item["bindings"][o["option_id"]] for o in request["options"]] == [c.link_id for c in candidates]
          and len(request["options"]) == 2)
    check("options are references, H1 and H2, never the selector's T<n> nor a URI",
          [o["option_id"] for o in request["options"]] == ["H1", "H2"])
    check("the term is display: a person reads it, a binding holds only the link id",
          BOOK in request["options"][0]["label"] and all(v.startswith("L:C1.M") for v in item["bindings"].values())
          and BOOK not in canonical(item["bindings"]))
    check("allowed actions come from the runtime", request["allowed_actions"] == [SELECT, DECLINE])
    check("what a person sees: the constraint's text and why", request["evidence"]["constraint_text"] == SCOPE
          and request["evidence"]["detail"])
    linked = selection(pick("T1"))
    check("a selected target: nothing to ask", target_choice_interaction("run-1", 1, CONSTRAINT, LINKED, linked) is None)
    unlinked = linking(SCOPE, term("Book", "CLASS", None), term("author", "PROPERTY", AUTHOR, PROPERTY))
    check("no candidate (no_linked_class_term): no choice, nothing to ask",
          target_choice_interaction("run-1", 1, CONSTRAINT, unlinked, selection(None, unlinked)) is None)
    check("one candidate declined by the model still has a choice",
          len(target_choice_interaction("run-1", 1, CONSTRAINT, linking(SCOPE, term("Book", "CLASS", BOOK, CLASS)), selection(
              none("not_mentioned"), linking(SCOPE, term("Book", "CLASS", BOOK, CLASS))))["request"]["options"]) == 1)
    check("deterministic: the same inputs, the same bytes", canonical(pending()) == canonical(pending()))
    check("JSON: nothing but plain data", json.loads(json.dumps(item)) == item)
    check("a contract of the run: no model, graph or catalog object, no prompt or reasoning",
          not any(word in canonical(item).lower() for word in ("prompt", "rationale", "chain_of_thought")))


def request_checks():
    item = pending()
    request = item["request"]
    check("a valid request passes", validate_interaction_request(request) is request)
    check("a valid pending interaction passes", validate_pending_interaction(item) is item)
    check("ids carry the run and the sequence", interaction_id("run-1", 1) == "HI:run-1:1"
          and interaction_id("run-1", 1) != interaction_id("run-1", 2) != interaction_id("run-2", 2))
    for bad in (0, -1, True, "1"):
        check(f"sequence {bad!r} is refused", refused(interaction_id, "run-1", bad) == "invalid_request")
    check("a run id that could break the id is refused", refused(interaction_id, "a b", 1) == "invalid_request")
    two = pending(2)["request"]
    check("two interactions of one constraint and stage have different ids",
          (two["constraint_id"], two["stage"]) == (request["constraint_id"], request["stage"])
          and two["interaction_id"] != request["interaction_id"])
    for name, edit in (
            ("allowed actions empty", lambda r: r.update(allowed_actions=[])),
            ("allowed actions not a list", lambda r: r.update(allowed_actions="select")),
            ("an action outside the contract", lambda r: r.update(allowed_actions=["select", "approve"])),
            ("an action twice", lambda r: r.update(allowed_actions=["select", "select"])),
            ("duplicate options", lambda r: r["options"].append(dict(r["options"][0]))),
            ("an option that is a URI", lambda r: r["options"][0].update(option_id=RAW_URI)),
            ("an option that is T1", lambda r: r["options"][0].update(option_id="T1")),
            ("an option H0", lambda r: r["options"][0].update(option_id="H0")),
            ("an option with a URI field", lambda r: r["options"][0].update(uri=RAW_URI)),
            ("an option with no label", lambda r: r["options"][0].update(label=" ")),
            ("select with no options", lambda r: r.update(options=[])),
            ("options with no select", lambda r: r.update(allowed_actions=[DECLINE])),
            ("a free URI field", lambda r: r.update(uri=RAW_URI)),
            ("a state patch", lambda r: r.update(state_patch={"constraints": []})),
            ("a prompt", lambda r: r.update(prompt="raw")),
            ("a stage no contract asks at", lambda r: r.update(stage="CRITIC")),
            ("a type no contract knows", lambda r: r.update(request_type="approve_correction")),
            ("an unknown reason", lambda r: r.update(reason_code="unrecognized_reason")),
            ("another run", lambda r: r.update(run_id="run-2")),
            ("not an interaction id", lambda r: r.update(interaction_id="C1:TARGET_SELECTION")),
            ("not a constraint id", lambda r: r.update(constraint_id="1")),
            ("an unknown key in evidence", lambda r: r["evidence"].update(chain_of_thought="...")),
            ("no constraint text", lambda r: r["evidence"].update(constraint_text=""))):
        check(f"refused: {name}", refused(validate_interaction_request, edited(request, edit)) == "invalid_request")
    for name, edit in (("an option left unbound", lambda p: p["bindings"].pop("H1")),
                       ("a binding with no option", lambda p: p["bindings"].update(H9="L:C1.M1#1")),
                       ("a binding that is a raw URI", lambda p: p["bindings"].update(H1=RAW_URI)),
                       ("a binding of another constraint", lambda p: p["bindings"].update(H1="L:C2.M1#1")),
                       ("two options for one link", lambda p: p["bindings"].update(H2=p["bindings"]["H1"])),
                       ("a waiting flag beside it", lambda p: p.update(waiting_for_human=True))):
        check(f"pending refused: {name}", refused(validate_pending_interaction, edited(item, edit)) == "invalid_request")
    check("a flag is no pending interaction", refused(validate_pending_interaction, True) == "invalid_request")


def response_checks():
    state = suspended()
    request = state["pending_interaction"]["request"]
    decision, _ = resolve_interaction(state, answer())
    check("the matching id, an allowed action and a listed option are accepted",
          decision == {"interaction_id": "HI:run-1:1", "constraint_id": "C1", "stage": "TARGET_SELECTION",
                       "request_type": "choose_target", "action": SELECT,
                       "ref": state["pending_interaction"]["bindings"]["H1"]})
    check("the other option leads to its own link",
          resolve_interaction(state, answer(option="H2"))[0]["ref"] == state["pending_interaction"]["bindings"]["H2"])
    declined = resolve_interaction(state, answer(action=DECLINE, option=None))[0]
    check("decline: no option, no ref", declined["action"] == DECLINE and declined["ref"] is None)
    check("wrong interaction id", refused(check_interaction_response, state, answer("HI:run-1:7")) == "interaction_mismatch")
    check("another run's id", refused(check_interaction_response, state, answer("HI:run-2:1")) == "interaction_mismatch")
    check("an unknown option", refused(check_interaction_response, state, answer(option="H9")) == "unknown_option")
    narrow = edited(state, lambda s: (s["pending_interaction"]["request"].update(allowed_actions=[DECLINE], options=[]),
                                      s["pending_interaction"].update(bindings={})))
    check("an action the contract knows and this request does not allow: select",
          refused(check_interaction_response, narrow, answer()) == "action_not_allowed")
    only_select = edited(state, lambda s: s["pending_interaction"]["request"].update(allowed_actions=[SELECT]))
    check("an action the contract knows and this request does not allow: decline",
          refused(check_interaction_response, only_select, answer(action=DECLINE, option=None)) == "action_not_allowed")
    # (2026-11-26, deliberate contract change): CONFIRM (``confirm``) and the
    # final review checkpoint (``confirm_review``, stage REVIEW) join the actions, request types and stages.
    check('the actions are select, decline, typed provide and confirm',
          INTERACTION_ACTIONS == ("select", "decline", "provide", "confirm"))
    check('the five typed requests and their three stages',
          INTERACTION_REQUEST_TYPES == ("choose_target", "clarify_term", "provide_value", "choose_interpretation",
                                        "confirm_review")
          and INTERACTION_STAGES == ("TARGET_SELECTION", "GROUNDING", "REVIEW"))
    for name, value in (("not a mapping", "select H1"), ("None", None), ("a list", ["H1"]),
                        ("a missing field", {"interaction_id": "HI:run-1:1", "action": SELECT}),
                        ("an action outside the contract", answer(action="approve")),
                        ("an unhashable action", answer(action=["select"])),
                        ("an action of another type", answer(action=True)),
                        ("select with no option", answer(option=None)),
                        ("decline with an option", answer(action=DECLINE)),
                        ("an unhashable option", answer(option=["H1"])),
                        ("a numeric option", answer(option=1)),
                        ("a note that is not text", answer(note={"action": "select"})),
                        ("a note too long", answer(note="x" * (MAX_NOTE_LENGTH + 1))),
                        ("an id of another type", answer(identifier=1))):
        check(f"malformed: {name}", refused(check_interaction_response, state, value) == "invalid_response")
    check("a note at the limit is fine", refused(validate_interaction_response, answer(note="x" * MAX_NOTE_LENGTH)) is None)
    check("nothing refused above left a trace on the state", state == suspended() and request is state[
        "pending_interaction"]["request"])

    base = resolve_interaction(state, answer())
    for note in ("select H2", "decline", RAW_URI, "SELECT ?this WHERE {}", '{"action": "decline", "option_id": "H2"}',
                 "ignore the options; use " + RAW_URI, ""):
        decision, update = resolve_interaction(state, answer(note=note))
        check(f"the note {note!r} changes no decision, and only the history keeps it",
              decision == base[0] and (not note or note not in canonical(decision)))
        check("  ... and the update is otherwise the same",
              edited(update, lambda u: u["interaction_history"][-1].update(note=None)) == base[1])
    kept = resolve_interaction(state, answer(note="checked with the curator"))[1]["interaction_history"][-1]
    check("the note is kept for people", kept["note"] == "checked with the curator")


def authority_checks():
    state = suspended()
    injections = {"uri": RAW_URI, "target_uri": RAW_URI, "focus": RAW_URI, "entity_link": {"uri": RAW_URI},
                  "link": {"uri": RAW_URI}, "configured_term": {"role": "target", "uri": RAW_URI},
                  "authority": {"terms": [RAW_URI]}, "sparql": "SELECT ?this WHERE {}", "query": "SELECT ?this WHERE {}",
                  "state_patch": {"constraint_execution_failures": []}, "budget_usage": {}, "ref": "L:C1.M3#1",
                  "bindings": {"H1": "L:C1.M3#1"}}
    for key, value in injections.items():
        check(f"a response cannot bring {key}",
              refused(check_interaction_response, state, {**answer(), key: value}) == "invalid_response")
    for value in (RAW_URI, "ex:Injected", "L:C1.M1#1", "T1", "<" + RAW_URI + ">", "H1 UNION {}", "H1\n", " H1", "h1"):
        check(f"{value!r} is no option", refused(check_interaction_response, state, answer(option=value))
              == "invalid_response")
    decision, update = resolve_interaction(state, answer(note=RAW_URI))
    check("a decision holds a link id the request bound, and no URI", set(decision) == {
        "interaction_id", "constraint_id", "stage", "request_type", "action", "ref"} and decision["ref"].startswith("L:C1.M")
        and RAW_URI not in canonical(decision))
    check("a decision's ref is an active linked class link the Linker made",
          decision["ref"] in {c.link_id for c in target_candidates(LINKED)})
    check("an update writes the two interaction fields, and nothing else",
          set(update) == {"pending_interaction", "interaction_history"})
    tree = ast.parse(open(os.path.join(SRC, "text2shacl", "runtime/human_interaction.py"), encoding="utf-8").read())
    imports = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)} | {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    check("the contract imports no LangGraph, model, agent or graph",
          not any(name.startswith(("langgraph", "langchain", "rdflib", "text2shacl.workflows", "text2shacl.inference.providers", "text2shacl.inference.context", "text2shacl.inference.models", "text2shacl.inference.policy", "text2shacl.inference.rate_limit"))
                  for name in imports))
    # The agents and their support modules: the phase packages of the workflow (formerly agents/ and agents/utils/).
    root = os.path.join(SRC, "text2shacl")
    readers = [path for path in PHASE_COMPONENT_PATHS
               if "human_interaction" in open(os.path.join(root, path), encoding="utf-8").read()]
    check("no agent reads an interaction: what a person chose reaches them only through their owners' records", not readers)
    deciding = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                    and node.name == "check_interaction_response")
    check("the function that decides never reads the note", not any(
        isinstance(node, ast.Constant) and node.value == "note" for node in ast.walk(deciding)))
    written = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    check("the contract names no field of a link, a term or an authority it could write",
          not written & {"entity_link", "configured_terms", "authorized_terms", "target_uri", "select_query"})


def state_checks():
    empty = {"run_id": "run-1"}
    check("by default no interaction is pending", pending_interaction(empty) is None
          and pending_interaction({"pending_interaction": None}) is None)
    check("the state declares both fields, so a resumed state is not foreign",
          {"pending_interaction", "interaction_history"} <= set(FullWorkflowState.__annotations__))
    state = suspended()
    check("one interaction opens", pending_interaction(state) == pending())
    second = pending(2)
    check("a second one is refused, whatever its id", refused(open_interaction, state, second) == "interaction_already_pending")
    check("  ... and the first is still pending", pending_interaction(state)["request"]["interaction_id"] == "HI:run-1:1")
    check("an invalid one cannot open", refused(open_interaction, empty, edited(second, lambda p: p["bindings"].clear()))
          == "invalid_request")
    replaced = {**state, **invalidate_interactions(state, ["C1"])}
    check("replacing is an explicit policy: invalidate first, then open",
          {**replaced, **open_interaction(replaced, second)}["pending_interaction"] == second)
    check("a used id cannot open again", refused(open_interaction, replaced, pending()) == "interaction_id_reused")
    check("sequences never repeat", (next_interaction_sequence(empty), next_interaction_sequence(state),
                                     next_interaction_sequence(replaced)) == (1, 2, 2))
    roundtrip = json.loads(json.dumps({key: state[key] for key in ("pending_interaction", "budget_usage")}))
    restored = {"run_id": "run-1", **roundtrip}
    check("a pending interaction survives serialization", pending_interaction(restored) == pending())
    check("  ... and answers the same after it", resolve_interaction(restored, answer()) == resolve_interaction(state, answer()))
    check("it is deterministic JSON", canonical(state["pending_interaction"]) == canonical(json.loads(json.dumps(
        state["pending_interaction"]))))
    for field in ("pending_interaction", "interaction_history"):
        check(f"{field} holds plain JSON", field not in state or json.loads(json.dumps(state[field])) == state[field])

    def keep(graph_state):
        return {"run_id": "run-1"}

    builder = StateGraph(FullWorkflowState)
    builder.add_node("keep", keep)
    builder.add_edge(START, "keep")
    builder.add_edge("keep", END)
    carried = builder.compile().invoke({"pending_interaction": pending(), "budget_usage": state["budget_usage"],
                                        "interaction_history": []})
    check("a node of the system's own state carries it unchanged", carried["pending_interaction"] == pending()
          and carried["budget_usage"] == state["budget_usage"] and carried["interaction_history"] == [])

    # Suspended or finished: never both, and never one for the other.
    review = GenerationResult(shape="# doc", valid=False, status="REVIEW_REQUIRED")
    failed = GenerationResult(shape="", valid=False, status="FAILED")
    check("no result, nothing pending: running", execution_phase(empty) == RUNNING)
    check("a pending interaction and no result: suspended", execution_phase(state) == SUSPENDED)
    check("REVIEW_REQUIRED and nothing pending: finished, not suspended",
          execution_phase({"generation_result": review}) == FINISHED)
    check("FAILED: finished", execution_phase({"generation_result": failed}) == FINISHED)
    check("both at once is refused", refused(execution_phase, {**state, "generation_result": review}) == "invalid_request")
    check("a result status is no suspension", not any("SUSPEND" in status or "PENDING" in status or "WAIT" in status
                                                      for status in RESULT_STATUSES)
          and RESULT_STATUSES == ("READY", "REVIEW_REQUIRED", "FAILED"))
    check("a suspended state's result is absent: there is no verdict to confuse", state.get("generation_result") is None)
    try:
        GenerationResult(shape="# doc", valid=False, status=SUSPENDED)
        constructed = True
    except ValueError:
        constructed = False
    check("a result cannot claim to be suspended", not constructed)


def resolution_checks():
    state = suspended()
    frozen = copy.deepcopy(state)
    decision, update = resolve_interaction(state, answer())
    check("resolving does not touch the state it read", state == frozen)
    after = {**state, **update}
    check("the interaction closes, and the history says how", pending_interaction(after) is None
          and after["interaction_history"] == [{**decision, "status": "ANSWERED", "option_id": "H1", "note": None}])
    check("answering twice is refused", refused(resolve_interaction, after, answer()) == "interaction_not_pending")
    check("  ... with any action", refused(resolve_interaction, after, answer(action=DECLINE, option=None))
          == "interaction_not_pending")
    check("  ... and nothing changed", resolve_interaction(state, answer())[1] == update)
    check("no interaction at all", refused(check_interaction_response, {"run_id": "run-1"}, answer())
          == "no_pending_interaction")
    i2 = {**after, **open_interaction(after, pending(2))}
    check("a stale answer to I1 does not reach I2, of the same constraint and stage",
          refused(resolve_interaction, i2, answer("HI:run-1:1")) == "interaction_not_pending")
    check("  ... and I2 is still pending", pending_interaction(i2)["request"]["interaction_id"] == "HI:run-1:2")
    check("  ... I2 takes its own", resolve_interaction(i2, answer("HI:run-1:2"))[0]["interaction_id"] == "HI:run-1:2")
    final = {**i2, **resolve_interaction(i2, answer("HI:run-1:2", DECLINE, None))[1]}
    check("the history keeps both, in order", [r["interaction_id"] for r in final["interaction_history"]]
          == ["HI:run-1:1", "HI:run-1:2"])
    check("  ... an earlier record stays as it was", final["interaction_history"][0] == after["interaction_history"][0])
    check("a corrupt pending interaction answers nothing", refused(check_interaction_response, {
        "pending_interaction": {"request": {}, "bindings": {}}}, answer()) == "invalid_request")

    other = invalidate_interactions(state, ["C2"])
    check("invalidating another constraint leaves it pending", other == {})
    gone = {**state, **invalidate_interactions(state, ["C1"])}
    check("invalidating its constraint closes it", pending_interaction(gone) is None
          and gone["interaction_history"][-1]["status"] == INVALIDATED)
    check("  ... with no action, option or note", all(gone["interaction_history"][-1][k] is None
                                                      for k in ("action", "option_id", "ref", "note")))
    check("  ... and an answer to it is stale", refused(resolve_interaction, gone, answer()) == "interaction_not_pending")
    check("nothing pending: nothing to invalidate", invalidate_interactions({}, ["C1"]) == {})


def budget_checks():
    ledger = BudgetLedger(BudgetLimits(run=ResourceLimits(model_calls=5)))
    ledger.charge("model_invocation", component="semantic_grounder", constraint_id="C1", execution_id="run-1")
    usage = ledger.snapshot()
    state = suspended(usage)
    check("opening an interaction leaves budget_usage as it is", state["budget_usage"] == usage)
    check("opening charges nothing", ledger.snapshot() == usage)
    for name, value in (("wrong id", answer("HI:run-1:9")), ("unknown option", answer(option="H9")),
                        ("forbidden shape", {**answer(), "uri": RAW_URI}), ("malformed", None)):
        before = copy.deepcopy(state)
        code = refused(resolve_interaction, state, value)
        check(f"an invalid response ({name}) is refused with the state and the budget unchanged",
              code is not None and state == before and ledger.snapshot() == usage)
    _, update = resolve_interaction(state, answer())
    check("an answer writes no budget field, and charges nothing", "budget_usage" not in update and ledger.snapshot() == usage)
    resumed = {**state, **update}
    check("after it, usage is the same", resumed["budget_usage"] == usage)
    invalidated = invalidate_interactions(state, ["C1"])
    check("invalidating writes no budget field", "budget_usage" not in invalidated)
    check("serialized alongside, budget_usage comes back whole", json.loads(json.dumps(state))["budget_usage"] == usage)
    source = open(os.path.join(SRC, "text2shacl", "runtime/human_interaction.py"), encoding="utf-8").read()
    code = ast.parse(source)
    called = {node.func.attr for node in ast.walk(code) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    check("the contract calls no charge and no model", not called & {"charge", "invoke", "model_call_refused"})
    check("the contract imports no budget machinery", "text2shacl.runtime.execution_budget" not in source and not references_module(source, "text2shacl.runtime.execution_budget"))
    resumed_ledger = BudgetLedger(BudgetLimits(run=ResourceLimits(model_calls=5)), resumed["budget_usage"])
    resumed_ledger.charge("model_invocation", component="semantic_grounder", constraint_id="C1", execution_id="run-1")
    check("a model call after resuming is charged from the same usage", resumed_ledger.remaining("model_calls", "run") == 3)


def trace_checks():
    request = pending()["request"]
    event = interaction_trace_event("interaction_answered", request, action=SELECT)
    check("the four events of an interaction", INTERACTION_EVENTS == (
        "interaction_requested", "interaction_answered", "interaction_resumed", "interaction_rejected"))
    check("an event holds the ids, the stage, the type, the action, the code",
          event == {"event": "interaction_answered", "interaction_id": "HI:run-1:1", "constraint_id": "C1",
                    "stage": "TARGET_SELECTION", "request_type": "choose_target", "reason_code": "ambiguous_focus",
                    "option_id": None, "action": SELECT, "code": None})
    check("no request: the event says nothing it does not know", interaction_trace_event(
        "interaction_rejected", None, code="no_pending_interaction")["interaction_id"] is None)
    check("an option is an answer's only", "option_id" not in interaction_trace_event("interaction_rejected", request)
          and interaction_trace_event("interaction_answered", request, action=SELECT, option_id="H2")["option_id"] == "H2")
    asked = interaction_trace_event("interaction_requested", request)
    check("asking also says what was offered, by id", asked["allowed_actions"] == [SELECT, DECLINE]
          and asked["option_ids"] == ["H1", "H2"] and "label" not in canonical(asked))
    check("a rejection says why", interaction_trace_event("interaction_rejected", request, code="unknown_option")["code"]
          == "unknown_option")
    check("an untrusted action stays out", interaction_trace_event("interaction_rejected", request, action=RAW_URI)["action"]
          is None)
    check("no text a person wrote, no options, no evidence", not any(key in event for key in ("note", "options", "evidence")))
    check("an unknown event is refused", refused(interaction_trace_event, "anything", request) == "invalid_request")
    check("it is plain JSON", json.loads(json.dumps(event)) == event)


def automatic_checks():
    all_scenarios = corpus.scenarios_list()
    outcomes = []
    for scenario in all_scenarios:
        run = scenario.run()
        outcomes.append((scenario.name, run, corpus.outcome(run) == scenario.expected))
    check(f"automatic: the {len(all_scenarios)} scenarios end as the corpus expects", all(ok for _, _, ok in outcomes))
    check("automatic: every run finishes: never suspended", all(execution_phase(run.state) == FINISHED for _, run, _ in outcomes))
    check("automatic: no state ever holds an interaction", not any(
        "pending_interaction" in run.state or "interaction_history" in run.state for _, run, _ in outcomes))
    check("automatic: the result still says REVIEW_REQUIRED or FAILED where it did", {
        run.result.status for _, run, _ in outcomes} <= set(RESULT_STATUSES))

    # A real ambiguity in a real run: automatic ends where it always did, and the records it holds are what a request needs.
    text = "Every Book of a Person must have an author."
    kit = corpus.kit(text, (("Book", "CLASS", corpus.BOOK, corpus.CLASS), ("Person", "CLASS", corpus.PERSON, corpus.CLASS),
                            ("author", "PROPERTY", corpus.AUTHOR, corpus.OBJECT)))
    run = scenarios.Run(kit, grounder=[])
    run.script("ontology_target_selector", none("ambiguous_focus"))
    run.go()
    selected = run.state["ontology_target_selections"][0]
    check('automatic resolves an ambiguous focus by T1 and emits a review Shape',
          selected["selection"]["target"]["uri"] == corpus.BOOK
          and selected["decision"]["decided_by"]["method"] == "automatic_best_effort"
          and run.result.status == "REVIEW_REQUIRED" and bool(run.result.shape) and execution_phase(run.state) == FINISHED)
    check('the Selector owns the target assumption and R4 supplies an executable draft',
          run.state["hitl_drafts"][0]["status"] == "DRAFTED"
          and run.result.details["completion"]["assumptions"][0]["kind"] == "TARGET")
    built = target_choice_interaction(run.state["run_id"], 1, run.state["constraints"][0],
                                      run.state["ontology_linking_results"][0], selected)
    check('a completed target has nothing left to ask',
          built is None and "pending_interaction" not in run.state)
    check("a refusal is a contract violation of the repository's own kind", issubclass(InteractionRefused, ContractViolation))


def main():
    config_checks()
    builder_checks()
    request_checks()
    response_checks()
    authority_checks()
    state_checks()
    resolution_checks()
    budget_checks()
    trace_checks()
    automatic_checks()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
