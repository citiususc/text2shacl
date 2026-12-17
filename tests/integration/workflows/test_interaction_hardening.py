"""The last interaction guarantees, end to end: what a fatal exception during a resume leaves, a real correction and a real
Ontology Context request after an answer, what an answer never authorizes, and the structural audit of the whole HITL path.
Every model is scripted.

    python tests/integration/workflows/test_interaction_hardening.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast

import copy
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.integration.workflows.test_execution_budget_runtime as R  # noqa: E402
import tests.integration.workflows.test_interaction_resume as base  # noqa: E402
import tests.integration.workflows.test_interaction_routing as routing  # noqa: E402
from tests.integration.workflows.test_interaction_resume import AUTHOR_GROUNDING, FIRST, answer, decline, resume, snapshot, spent, staged, suspended_on_two  # noqa: E402
from tests.integration.workflows.test_interaction_routing import ONE_CLASS, SELECTOR, TWO_CLASSES, calls, corpus, execute, is_suspended, s, stops  # noqa: E402
from tests.support.target_selection import none, pick  # noqa: E402

from text2shacl.runtime.execution_budget import BudgetLedger, BudgetLimits, ResourceLimits  # noqa: E402
from text2shacl.runtime.human_interaction import AUTOMATIC, FINISHED, HITL, SUSPENDED, InteractionRefused, execution_phase  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow as System  # noqa: E402
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from text2shacl.runtime.tracing.serialization import json_safe  # noqa: E402

CHECKS = []
TMP = tempfile.mkdtemp(prefix="text2shacl-hardening-")
LIMITS = BudgetLimits(run=ResourceLimits(model_calls=100, context_calls=100))
T = R.T
SYSTEM_PATH = "workflows/full/workflow.py"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def code_of(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except InteractionRefused as exc:
        return exc.code
    return None


def fatal(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except BaseException as exc:  # what a caller meets, whatever it is
        return exc
    return None


def failing_plan(state, config):
    raise RuntimeError("a bug after the Grounder")


def fatal_checks():
    run = suspended_on_two(budgets=LIMITS)
    state = run.state
    before, frozen = copy.deepcopy(state["budget_usage"]), snapshot(state)
    run.system._plan = failing_plan
    failure = fatal(run.system.resume_with_interaction, state, answer())
    grounded = calls(run, "grounder")["grounder"]
    check("a fatal exception after a real call reaches the caller, itself", isinstance(failure, RuntimeError) and grounded == 1)
    check("  ... with the latest usage, not the one before the resume", failure.budget_usage["run"]["model_calls"]
          == spent(run) == before["run"]["model_calls"] + 1)
    check("  ... by constraint too", failure.budget_usage["constraints"]["C1"]["model_calls"] == 2)
    check("  ... plain JSON, restorable", BudgetLedger(LIMITS, json.loads(json.dumps(failure.budget_usage))).used(
        "model_calls", "run") == spent(run))
    check("  ... and it says what it spent", failure.consumed_interaction == {
        "run_id": "run-fixed", "interaction_id": FIRST, "constraint_id": "C1", "action": "select"})
    check("  ... the state it came from is as it was, so it cannot know", snapshot(state) == frozen)
    made = spent(run)
    run.models["grounder"].replies.append(AUTHOR_GROUNDING("C1"))
    check("the same answer again on that state: refused, not repeated", code_of(
        run.system.resume_with_interaction, state, answer()) == "interaction_consumed")
    check("another answer on it too", code_of(run.system.resume_with_interaction, state, decline()) == "interaction_consumed"
          and code_of(run.system.resume_with_interaction, state, answer(option="H2")) == "interaction_consumed")
    check("  ... no model, no budget", spent(run) == made and snapshot(state) == frozen)
    check("a malformed answer is still only malformed", code_of(run.system.resume_with_interaction, state, {"uri": "x"})
          == "invalid_response")

    run = execute(TWO_CLASSES, selector=[none("ambiguous_focus")], budgets=LIMITS,
                  grounder=[lambda messages: (_ for _ in ()).throw(KeyboardInterrupt())])
    failure = fatal(run.system.resume_with_interaction, run.state, answer())
    check("an interrupt during a model call: the same, its call counted", isinstance(failure, KeyboardInterrupt)
          and failure.budget_usage["run"]["model_calls"] == 3 and failure.consumed_interaction["interaction_id"] == FIRST)

    class Broken:
        def invoke(self, *args, **kwargs):
            raise OSError("outside any node")

    run = suspended_on_two(budgets=LIMITS)
    run.system._interaction_graph = {"select_ontology_target": Broken()}
    failure = fatal(run.system.resume_with_interaction, run.state, answer())
    check("outside any node too: the meter's usage, and the answer spent", isinstance(failure, OSError)
          and failure.budget_usage == run.state["budget_usage"] and failure.consumed_interaction["action"] == "select")
    check("  ... and the state refused", code_of(run.system.resume_with_interaction, run.state, answer()) == "interaction_consumed")

    directory = os.path.join(TMP, "fatal")
    run = suspended_on_two(budgets=LIMITS, trace_config=TraceConfig(level="SUMMARY", output_dir=directory, run_directory=directory,
                                                                    layout="run"))
    run.system._plan = failing_plan
    failure = fatal(run.system.resume_with_interaction, run.state, answer())
    records = [json.loads(line) for line in open(os.path.join(directory, "interaction-1", "events.jsonl"), encoding="utf-8")]
    check("traced: answered, resumed, and the trace ends in the exception", [
        r["event"] for r in records if r["record"] == "interaction"] == ["interaction_answered", "interaction_resumed"]
        and records[-1]["status"] == "exception")
    check("  ... the trace does not lose the usage", failure.budget_usage["run"]["model_calls"] == spent(run))


def boundary_checks():
    run = suspended_on_two(budgets=LIMITS)
    state, frozen = run.state, snapshot(run.state)
    check("refused before anything: the state stays good", code_of(run.system.resume_with_interaction, state, answer(option="H9"))
          == "unknown_option" and snapshot(state) == frozen)
    linking = copy.deepcopy(state["ontology_linking_results"][0])
    linking["links"][0]["status"] = "superseded"
    check("the records refuse it: the same", code_of(run.system.resume_with_interaction, {
        **state, "ontology_linking_results": [linking]}, answer()) == "stale_interaction")
    original = system_module.human_target_selection

    def broken(*args, **kwargs):
        raise ValueError("the owner's transition failed")

    system_module.human_target_selection = broken
    try:
        failure = fatal(run.system.resume_with_interaction, state, answer())
    finally:
        system_module.human_target_selection = original
    check("the owner's transition fails: its error, nothing spent", isinstance(failure, ValueError)
          and not hasattr(failure, "consumed_interaction") and spent(run) == 2)
    agents = run.system._agents

    def unbuilt(*args, **kwargs):
        raise OSError("no model client")

    run.system._agents = unbuilt
    failure = fatal(run.system.resume_with_interaction, state, answer())
    run.system._agents = agents
    check("what the run needs cannot be built: no work began, nothing spent", isinstance(failure, OSError)
          and not hasattr(failure, "consumed_interaction") and spent(run) == 2)
    resume(run, answer(), state)
    check("after all of those the same state answers, and goes on", run.result.status == "READY"
          and run.state["budget_usage"]["run"]["model_calls"] == 3)
    made = spent(run)
    check("and now that it ran, the old state is spent as well", code_of(run.system.resume_with_interaction, state, answer())
          == "interaction_consumed" and spent(run) == made)

    directory = os.path.join(TMP, "unbuilt")
    run = suspended_on_two(trace_config=TraceConfig(level="SUMMARY", output_dir=directory, run_directory=directory, layout="run"))
    agents, run.system._agents = run.system._agents, unbuilt
    fatal(run.system.resume_with_interaction, run.state, answer())
    run.system._agents = agents
    records = [json.loads(line) for line in open(os.path.join(directory, "interaction-1", "events.jsonl"), encoding="utf-8")]
    check("no resumed event if the graph never went on", [r["event"] for r in records if r["record"] == "interaction"]
          == ["interaction_answered"])

    run = execute(TWO_CLASSES, s.CORE, selector=[none("ambiguous_focus"), none("not_mentioned")],
                  grounder=[AUTHOR_GROUNDING("C1"), s.CORE["ground"]("C2")])
    first = run.state
    resume(run, answer())
    second = run.state
    check("spending the first does not spend the second", is_suspended(run) and code_of(
        run.system.resume_with_interaction, first, answer()) == "interaction_consumed")
    resume(run, answer("HI:run-fixed:2"))
    check("  ... which answers", run.result is not None and execution_phase(run.state) == FINISHED and second is not run.state)

    # A fixed run id, a new run: it owes nothing to the last one.
    run = s.Run(TWO_CLASSES, grounder=[AUTHOR_GROUNDING("C1"), AUTHOR_GROUNDING("C1")])
    run.script(SELECTOR, none("ambiguous_focus"), none("ambiguous_focus"))
    run.models["decomposer"].replies.append(run.models["decomposer"].replies[0])
    system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                    ontology_linker_runner_factory=s.builds(run.linker), interaction_mode=HITL)
    state = system.generate_with_state(run.request)[1]
    system.resume_with_interaction(state, answer())
    state = system.generate_with_state(run.request)[1]
    check("a new run under a fixed id can be answered", system.resume_with_interaction(state, answer())[0].status == "READY")

    run = suspended_on_two()
    state = run.state
    other = System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                   ontology_linker_runner_factory=s.builds(run.linker), interaction_mode=HITL)
    resume(run, answer(), state)
    run.models["grounder"].replies.append(AUTHOR_GROUNDING("C1"))
    check("the boundary, as documented: another system cannot know (a durable store's question)",
          other.resume_with_interaction(state, answer())[0].status == "READY")


def corrector_run(*selector, budgets=None):
    scenario = next(x for x in corpus.scenarios_list() if x.name == "corrector_repairs_synthesis")
    run = s.Run(*scenario.kits, grounder=list(scenario.grounder), config=scenario.config)
    run.script(SELECTOR, *selector)
    for role, reply in scenario.script:
        run.script(role, reply)
    run.system = System(scenario.config, models=run.models, run_id_factory=lambda: run.run_id,
                        ontology_linker_runner_factory=s.builds(run.linker), interaction_mode=HITL,
                        **({"budgets": budgets} if budgets else {}))
    return scenario, run


def corrector_checks():
    scenario, run = corrector_run(pick("T1"), none("not_mentioned"))
    automatic = scenario.run()
    with scenario.seam():
        run.result, run.state = run.system.generate_with_state(run.request)
        check("a run that will need a correction: suspended first, no attempt yet", is_suspended(run)
              and run.state["recovery_attempts"] == [] and calls(run, "corrector")["corrector"] == 0)
        before = copy.deepcopy(run.state["budget_usage"])
        update = run.system._accepted(run.state, answer("HI:run-fixed:1"))[1]
        check("the answer itself spends no recovery attempt", "recovery_attempts" not in update or update["recovery_attempts"] == [])
        resume(run, answer("HI:run-fixed:1"))
    check("select, resume: the Corrector really runs, once", calls(run, "corrector")["corrector"] == 1
          and run.result.status == "READY")
    attempts = run.state["recovery_attempts"]
    check("one attempt for the correction, as without a person", len(attempts) == 1 and attempts[0]["outcome"] == "CORRECTED"
          and attempts == automatic.state["recovery_attempts"])
    usage = run.state["budget_usage"]
    check("one ledger: selection before, Grounder, synthesis and Corrector after, by run and by constraint",
          usage == automatic.state["budget_usage"] and usage["run"]["model_calls"] == spent(run) > before["run"]["model_calls"]
          and usage["constraints"]["C2"]["model_calls"] > before["constraints"]["C2"]["model_calls"]
          and usage["constraints"]["C2"]["model_calls"] >= 3)
    free = usage["constraints"]["C2"]["model_calls"]
    scenario, run = corrector_run(pick("T1"), none("not_mentioned"), budgets=BudgetLimits(
        constraint=ResourceLimits(model_calls=free - calls(automatic, "corrector")["corrector"])))
    with scenario.seam():
        run.result, run.state = run.system.generate_with_state(run.request)
        resume(run, answer("HI:run-fixed:1"))
    attempts = run.state["recovery_attempts"]
    check("no budget for the correction after an answer: asked for, an attempt that never ran, the budget's stop",
          [a["outcome"] for a in attempts] == ["OPERATIONAL_FAILURE"] and calls(run, "corrector")["corrector"] == 0
          and run.state["constraint_execution_failures"][0]["stage"] == "CORRECTION"
          and run.state["constraint_execution_failures"][0]["budget"]["scope"] == "constraint")
    check("  ... and the interaction stays closed", run.state["pending_interaction"] is None
          and execution_phase(run.state) == FINISHED)


def asks(messages):
    return {"status": "CONTEXT_REQUEST", "request_type": "get_property_structure", "purpose": "x",
            "parameters": {"property_uris": [s.ref(messages, s.AUTHOR)], "include": ["domain"]}}


def context_checks():
    grounding = corpus.cardinality(s.AUTHOR)
    run = execute(ONE_CLASS, selector=[none("not_mentioned")], grounder=[asks, grounding],
                  budgets=BudgetLimits(run=ResourceLimits(context_calls=5)))
    check("no context call before the answer", run.state["budget_usage"]["run"]["context_calls"] == 0)
    resume(run, answer())
    check("after it the Grounder asks: one execution, one context call, for the run and the constraint",
          run.state["budget_usage"]["run"]["context_calls"] == 1
          and run.state["budget_usage"]["constraints"]["C1"]["context_calls"] == 1 and run.result.status == "READY")
    check("  ... and two model calls of its own", calls(run, "grounder")["grounder"] == 2)

    run = execute(ONE_CLASS, selector=[none("not_mentioned")], grounder=[grounding],
                  budgets=BudgetLimits(run=ResourceLimits(context_calls=0)))
    resume(run, answer())
    check("no context budget after an answer: nothing is offered, and the run ends as it would", T.offer_of(
        run.models["grounder"].calls[0]) is None and run.result.status == "READY"
        and run.state["constraint_execution_failures"] == [])
    run = execute(ONE_CLASS, selector=[none("not_mentioned")], grounder=[asks, grounding],
                  budgets=BudgetLimits(run=ResourceLimits(context_calls=0)))
    resume(run, answer())
    check("the Grounder asks anyway: refused, decided without it, no context call, nothing reopened",
          run.state["budget_usage"]["run"]["context_calls"] == 0 and calls(run, "grounder")["grounder"] == 2
          and run.result.status == "READY" and run.state["pending_interaction"] is None
          and len(run.state["interaction_history"]) == 1 and run.state["constraint_execution_failures"] == [])
    limit = BudgetLimits(constraint=ResourceLimits(context_calls=1))
    run = execute(ONE_CLASS, selector=[none("not_mentioned")], grounder=[asks, grounding], budgets=limit)
    usage = run.state["budget_usage"]
    resume(run, answer())
    check("its last unit spent in that very call: the same ledger, no reset", usage["constraints"]["C1"]["context_calls"] == 0
          and run.state["budget_usage"]["constraints"]["C1"]["context_calls"] == 1 and run.result.status == "READY")

    def with_context_spent(run, count):
        usage = copy.deepcopy(run.state["budget_usage"])
        usage["run"]["context_calls"] = count
        usage["constraints"]["C1"]["context_calls"] = count
        return {**run.state, "budget_usage": usage}

    # The Linker may consult Context before the suspension: what it spent stays spent.
    run = execute(ONE_CLASS, selector=[none("not_mentioned")], grounder=[asks, grounding],
                  budgets=BudgetLimits(run=ResourceLimits(context_calls=5)))
    resume(run, answer(), with_context_spent(run, 3))
    check("context calls before the suspension count: 3 and this one", run.state["budget_usage"]["run"]["context_calls"] == 4
          and run.state["budget_usage"]["constraints"]["C1"]["context_calls"] == 4)
    run = execute(ONE_CLASS, selector=[none("not_mentioned")], grounder=[grounding],
                  budgets=BudgetLimits(run=ResourceLimits(context_calls=3)))
    resume(run, answer(), with_context_spent(run, 3))
    check("  ... and they can have spent it all: nothing offered, nothing reopened", T.offer_of(
        run.models["grounder"].calls[0]) is None and run.result.status == "READY"
        and run.state["budget_usage"]["run"]["context_calls"] == 3)


def authorization_checks():
    automatic = execute(s.CORE, selector=[pick("T1")], grounder=[s.CORE["ground"]("C1")], mode=AUTOMATIC)
    run = execute(s.CORE, selector=[none("not_mentioned")], grounder=[s.CORE["ground"]("C1")])
    before = copy.deepcopy((run.state["ontology_linking_results"], run.state["constraints"]))
    resume(run, answer())
    check("the same links and constraints before and after", (run.state["ontology_linking_results"], run.state["constraints"]) == before)
    selected, chosen = automatic.state["constraint_grounding_inputs"][0], run.state["constraint_grounding_inputs"][0]
    check("a person's choice authorizes what the model's would: the same input but for who decided", {
        key: value for key, value in selected.items() if key != "target_selection"} == {
        key: value for key, value in chosen.items() if key != "target_selection"})
    check("  ... the same target, by another method", selected["target_selection"]["selection"]["target"]
          == chosen["target_selection"]["selection"]["target"] and (
              selected["target_selection"]["decision"]["decided_by"]["method"],
              chosen["target_selection"]["decision"]["decided_by"]["method"]) == ("model_selection", "human_selection"))
    check("  ... the same document", run.result.shape == automatic.result.shape)
    check("  ... no configured term came of it", chosen["target_selection"]["configured_terms"] == [])

    # Person: in the context as author's range, the text's "human" unlinked. A person's answer does not change that.
    kit = corpus.kit(corpus.HUMAN_TEXT, (("Book", "CLASS", s.BOOK, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT),
                                         ("human", "CLASS", None, None)))
    run = execute(kit, selector=[none("not_mentioned")], grounder=[corpus.human, corpus.human])
    options = run.state["pending_interaction"]["request"]["options"]
    check("a context-only term is no option", len(options) == 1 and not any(s.PERSON in o["label"] for o in options))
    resume(run, answer())
    context = run.state["ontology_contexts"][0]
    check("the Grounder naming it after an answer: unauthorized_term, as ever, though the context holds it",
          s.PERSON in {e["iri"] for e in context["entities"]}
          and stops(run) == [("C1", "GROUNDING", "grounding_unauthorized_term")])


def provenance_checks():
    run = staged()
    previous = copy.deepcopy(run.state["ontology_target_selections"][1])
    resume(run, answer())
    active = run.state["ontology_target_selections"][1]
    history = run.state["target_selection_history"]
    check("#1 in the history, #2 active, tied by the interaction", previous["decision"]["decision_id"] == "D:target:C2#1"
          and active["decision"]["decision_id"] == "D:target:C2#2" and history == [
              {"constraint_id": "C2", "interaction_id": FIRST, "replaced_by": "D:target:C2#2", "selection": previous}])
    check("the record of the interaction names the same constraint and option", run.state["interaction_history"][0]["constraint_id"]
          == "C2" and run.state["interaction_history"][0]["option_id"] == "H1")
    run = staged()
    resume(run, decline())
    # a decline leads to the Selector's best-effort decision, a new revision of its own, never a person's.
    check("decline: no human revision and no history of one; the Selector decides, recorded",
          "target_selection_history" not in run.state
          and run.state["ontology_target_selections"][1]["decision"]["decided_by"]["method"] == "automatic_best_effort")


def trace_checks():
    directory = os.path.join(TMP, "classic")
    run = staged(trace_config=TraceConfig(level="SUMMARY", output_dir=directory))
    for option in ("H8", "H9"):
        code_of(run.system.resume_with_interaction, run.state, answer(option=option))
    resume(run, answer())
    traces = [json.load(open(os.path.join(root, name), encoding="utf-8")) for root, _, names in os.walk(directory)
              for name in names if name.endswith("__trace.json")]
    check("the first, two refused and the resumed: four traces, none overwritten", sorted(t["run"]["status"] for t in traces) == [
        "completed", "interaction_rejected", "interaction_rejected", "suspended"])
    check("the run id and the interaction id tie them", {t["run"]["run_id"] for t in traces} == {"run-fixed"} and {
        e["interaction_id"] for t in traces for e in t.get("interaction_events", [])} == {FIRST})
    order = [e["event"] for t in sorted(traces, key=lambda t: t["run"]["started_at"]) for e in t.get("interaction_events", [])]
    check("in order: requested, rejected, rejected, answered, resumed", order == [
        "interaction_requested", "interaction_rejected", "interaction_rejected", "interaction_answered", "interaction_resumed"])


def modules():
    return dict(routing._modules())


def invoke_calls(tree):
    return {ast.unparse(node.func) for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "invoke"}


def audit_checks():
    trees = modules()
    system = trees[SYSTEM_PATH]
    functions = base._functions(system)
    check("every call named invoke in the orchestrator is a graph's: no model is called there", invoke_calls(system) == {
        "self._graph.invoke", "self._resume_graph.invoke", "self._interaction_graph[entry].invoke"})
    sites = [node for node in ast.walk(system) if isinstance(node, ast.Call) and ast.unparse(node.func) == "self._interaction_graph[entry].invoke"]
    check("the interaction graph is invoked once per supported resume entry", len(sites) == 2
          and all("self._interaction_graph[entry].invoke" in invoke_calls(functions[name])
                  for name in ("resume_with_interaction", "resume_interrupted")))
    new = ("runtime/human_interaction.py", "workflows/full/system_state.py")
    check("the contract and the state call nothing named invoke", not any(invoke_calls(trees[path]) for path in new))
    check("the human helper calls no model", not invoke_calls(base._functions(trees["understanding/target_selection/selector.py"])["human_target_selection"]))
    agents_wrapped = ast.dump(functions["_agents"])
    check("a resumed run's models are the run's budgeted ones: one way to build them", "_agents" in base._called(
        functions["resume_with_interaction"]) and "BudgetedModel" in agents_wrapped)
    blocking = {"input", "getpass", "sleep", "readline", "wait"}
    check("no blocking call where a run suspends or resumes", not any(
        base._called(trees[path]) & blocking for path in ("runtime/human_interaction.py", SYSTEM_PATH, "runtime/runs.py", "runtime/batch_runs.py")))
    writers = sorted(path for path, tree in trees.items() if any(
        isinstance(node, ast.Dict) and any(isinstance(key, ast.Constant) and key.value == "pending_interaction" for key in node.keys)
        for node in ast.walk(tree)))
    check("only the contract writes a pending interaction", writers == ["runtime/human_interaction.py"])
    subscripts = [node for node in ast.walk(system) if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Subscript) for target in node.targets)]
    check("the orchestrator assigns no pending interaction or selection in place", not any(
        isinstance(target.slice, ast.Constant) and target.slice.value in ("pending_interaction", "selection", "target")
        for node in subscripts for target in node.targets if isinstance(target, ast.Subscript)))
    review = trees["composition/review_records.py"]
    check("the result's own code knows no interaction: REVIEW_REQUIRED cannot become one", not (routing._strings(review) & {
        "pending_interaction", "interaction_history"}) and not ({"open_interaction", "target_choice_interaction"} & (
            base._called(functions["_result"]) | base._called(functions["_review"]))))
    context = [path for path, tree in trees.items() if path.startswith("understanding/context/")]
    check("Ontology Context knows no interaction: it stays evidence", context and not any(
        routing._strings(trees[path]) & {"pending_interaction", "interaction_history", "human_selection"} for path in context))
    recorder_reads = [path for path, tree in trees.items() if path != "runtime/tracing/recorder.py"
                      and "interaction_events" in routing._strings(tree)]
    check("no module reads interaction events back: the trace is no authority", not recorder_reads)
    check("nothing in the answer's path reads the trace", "_recorder_of" not in (
        base._called(functions["_accepted"]) | base._called(functions["_target_choice"])))
    draft = trees["generation/hitl_draft_fallback.py"]
    check("the draft fallback imports nothing of it", not any(
        isinstance(node, ast.ImportFrom) and node.module in ("text2shacl.runtime.human_interaction",) for node in ast.walk(draft)))
    linker = [path for path in trees if path.endswith(("understanding/linking/decision.py", "understanding/linking/agent.py", "understanding/linking/runner.py"))]
    check("no Linker code can make a person's decision", linker and not any(
        "HUMAN_SELECTION" in ast.dump(trees[path]) or "human_selection" in routing._strings(trees[path]) for path in linker))
    # grounding asks too; nothing after generation does.
    check("only target selection and grounding ask a person", {"TARGET_SELECTION", "GROUNDING"} <= routing._strings(trees["runtime/human_interaction.py"])
          and not ({"CRITIC", "CORRECTION", "VALIDATION"} & routing._strings(trees["runtime/human_interaction.py"])))
    check("no state of SUSPENDED in the result's statuses, no phase in the result", "SUSPENDED" not in routing._strings(
        trees[os.path.join("workflows", "base.py")]))
    run = suspended_on_two()
    restored = json.loads(json.dumps(json_safe(dict(run.state))))
    check("a suspended state's interaction data survive JSON", execution_phase(restored) == SUSPENDED
          and restored["pending_interaction"] == run.state["pending_interaction"])
    check("  ... and a whole run does not: the graph is only a summary, the request no request", restored["ontology_graph"].get("$rdf") == "graph"
          and restored["request"].get("$dataclass") == "GenerationRequest")
    check("  ... so a state from JSON alone cannot go on", isinstance(fatal(
        run.system.resume_with_interaction, restored, answer()), (AttributeError, TypeError, KeyError, ValueError)))


def main():
    fatal_checks()
    boundary_checks()
    corrector_checks()
    context_checks()
    authorization_checks()
    provenance_checks()
    trace_checks()
    audit_checks()
    for folder in (TMP, base.TMP, routing.TMP, routing.batches.TMP):
        shutil.rmtree(folder, ignore_errors=True)
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
