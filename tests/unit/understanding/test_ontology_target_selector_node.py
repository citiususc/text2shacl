"""The Target Selector node: ``select_ontology_target`` (OntologyTargetSelectorAgent) between the Ontology Linker
and Initial Context — decompose -> link_ontology -> select_ontology_target -> initial_context — and its keyed record
(``text2shacl.understanding.target_selection.result``).

Selections and selection errors are kept per constraint (a selection XOR an error, neither when the Linker
failed), the selection is the one source of the focus, a failure stops the constraint (TARGET_SELECTION), and a
selection without a target is a selection whose grounding answers no_target. Fake linking runners and selection
runners over the real ``select_target``: no provider.

    python tests/unit/understanding/test_ontology_target_selector_node.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.support.workflow as scenarios  # noqa: E402
from tests.unit.understanding.test_ontology_linker_node import FakeRunner, linked_result  # noqa: E402
from tests.end_to_end.test_ontology_pipeline import cardinality, nodes_of  # noqa: E402
from tests.support.target_selection import Model, configured, none, pick  # noqa: E402

from rdflib import Graph  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.target_selection.node import OntologyTargetSelectorAgent  # noqa: E402
from text2shacl.understanding.requirement_decomposer import atomic_constraints  # noqa: E402
from text2shacl.workflows.state import WorkflowState  # noqa: E402
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from text2shacl.understanding.linking.result import ConstraintLinkingInput  # noqa: E402
from text2shacl.understanding.target_selection.result import (  # noqa: E402
    ConstraintTargetSelectionInput,
    TargetSelectionRecordError,
    constraint_target_selection,
    validate_constraint_target_selection,
)
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

CHECKS = []
EX = scenarios.EX
System = system_module.FullWorkflow
CORE, SPARQL, LITERAL = scenarios.CORE, scenarios.SPARQL, scenarios.LITERAL
SELECTIONS, SELECTION_ERRORS = "ontology_target_selections", "ontology_target_selection_errors"
NODE = "select_ontology_target"
TMP = tempfile.mkdtemp(prefix="text2shacl-target-selector-")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main():
    record_checks()
    graph_checks()
    state_checks()
    textual_checks()
    configured_checks()
    no_target_checks()
    failure_checks()
    linker_unavailable_checks()
    mixed_checks()
    node_checks()
    structural_checks()
    tracing_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# -- runners and runs --------------------------------------------------------------------------------------

class Selector:
    """A target selection runner: records its inputs; ``answer(input)`` (default: the real select_target with a
    model picking T1); an exception for a constraint in ``failing`` is raised."""

    def __init__(self, answer=None, failing=None):
        self.answer = answer or textual("T1")
        self.failing, self.inputs = failing or {}, []

    def __call__(self, selection_input):
        self.inputs.append(selection_input)
        if selection_input.constraint_id in self.failing:
            raise self.failing[selection_input.constraint_id]
        return self.answer(selection_input)


def textual(reply):
    """The real selector over the input, its model answering ``reply`` (a ref, or a reply dict)."""
    return lambda selection_input: select_target(
        selection_input.linking_result, scope_text=selection_input.scope_text,
        model=Model(pick(reply) if isinstance(reply, str) else reply))


def configured_target(uri, kind):
    return lambda selection_input: select_target(
        selection_input.linking_result, scope_text=selection_input.scope_text, model=None,
        configured_terms=[configured("target", uri)], configured_target_kind=kind)


def failing_for(**failing):
    """A linking runner: linked_result, except for the constraints in ``failing`` (raised)."""
    def runner(linking_input):
        if linking_input.constraint_id in failing:
            raise failing[linking_input.constraint_id]
        return linked_result(linking_input)
    return runner


def system(selector=None, linker=None, **kwargs):
    return System(models={"default": scenarios.ScriptedModel()}, **kwargs,
                  ontology_linker_runner_factory=scenarios.builds(linker or FakeRunner()),
                  ontology_target_selector_runner_factory=scenarios.builds(selector or Selector()))


def go(*kits, linker=None, selector=None, trace_config=None, grounder=()):
    """A scripted run: the Linker a fake runner (linked_result by default; ``"kits"``: the kits' own links), the
    Target Selector ``selector``, the grounder answering ``grounder`` (none scripted by default)."""
    run = scenarios.Run(*kits, grounder=list(grounder))
    linker = run.linker if linker == "kits" else linker or FakeRunner()
    run.system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id, trace_config=trace_config,
                        ontology_linker_runner_factory=scenarios.builds(linker),
                        ontology_target_selector_runner_factory=scenarios.builds(selector or Selector()))
    run.result, run.state = run.system.generate_with_state(run.request)
    return run


def by_id(run, key=SELECTIONS):
    return {item["constraint_id"]: item for item in run.state[key]}


def errors(run):
    return [(e["constraint_id"], e["type"]) for e in run.state[SELECTION_ERRORS]]


# -- checks ------------------------------------------------------------------------------------------------

def record_checks():
    scope = scenarios.CORE_TEXT
    linking = linked_result(ConstraintLinkingInput("C1", scope))
    result = select_target(linking, scope_text=scope, model=Model(pick("T1")))
    record = constraint_target_selection("C1", result)
    check("record: {constraint_id, decision, selection, configured_terms} — the selector's own records, copied, "
          "valid against the links they cite, no configured term for a textual target; plain JSON",
          # The record also keeps the Selector's candidate ledger (offered / excluded, origin, link).
          set(record) == {"constraint_id", "decision", "selection", "configured_terms", "candidates"}
          and record["candidates"] == [dict(e) for e in result.candidates]
          and record["configured_terms"] == [] and record["decision"] == result.decision
          and record["decision"] is not result.decision
          and validate_constraint_target_selection(record, linking_result=linking) is record
          and json.loads(json.dumps(record)) == record)

    def refused(edit, **kwargs):
        value = copy.deepcopy(record)
        edit(value)
        try:
            validate_constraint_target_selection(value, **kwargs)
        except TargetSelectionRecordError as exc:
            return exc.field
        return None

    check("record: another constraint's id, a selection citing another decision, a target URI or kind the "
          "decision does not hold, other links, an extra key: refused",
          refused(lambda v: v.update(constraint_id="C2")) == "decision.constraint_id"
          and refused(lambda v: v["selection"].update(decision_id="D:target:C1#2")) == "selection.decision_id"
          and refused(lambda v: v["decision"].update(target_uri=EX + "Loan")) == "decision.target_uri"
          and refused(lambda v: v["decision"].update(target_kind="NODE")) == "decision.target_kind"
          and refused(lambda v: v["decision"].update(from_link_ids=[])) is not None
          and refused(lambda v: v.update(rationale="x")) == "record")
    check("record: the decision's and selection's own invariants are their validators' (a bad kind refused by them)",
          refused(lambda v: v["selection"]["target"].update(kind="TARGET")) == "selection.target.kind")
    other = linked_result(ConstraintLinkingInput("C1", scenarios.LITERAL_TEXT))
    check("record: against a linking result, a cited link must be one of its active links to the target",
          refused(lambda v: None, linking_result={**other, "links": []}) == "selection.link_ids[0]"
          and refused(lambda v: None, linking_result={**linking, "constraint_id": "C2"}) == "linking_result")
    try:
        constraint_target_selection("C1", {"decision": {}, "selection": {}})
        not_result = False
    except TargetSelectionRecordError as exc:
        not_result = exc.field == "result"
    check("record: something without decision and selection attributes is not a TargetSelectionResult", not_result)
    code = ("import sys, text2shacl.understanding.target_selection.result\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('langgraph', 'langchain_core') "
            "or m.startswith(('text2shacl.workflows', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit', 'text2shacl.understanding.target_selection.selector'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("record module: imports no LangGraph, multi-agent system, inference or the selector itself",
          done.returncode == 0 and done.stdout.strip() == "[]")


def graph_checks():
    installed = system()

    def edges(system_):
        return {(e.source, e.target) for e in system_._graph.get_graph().edges}

    check("decompose -> link_ontology -> select_ontology_target -> initial_context — no other node in between",
          {("decompose", "link_ontology"), ("link_ontology", NODE), (NODE, "initial_context")} <= edges(installed)
          and {t for s, t in edges(installed) if s == "link_ontology"} == {NODE, "finalize"})
    check("the selector may stop the run on a broken invariant (on to initial_context, or to finalize); the bound is "
          "the node-execution bound + 2",
          {t for s, t in edges(installed) if s == NODE} == {"initial_context", "finalize"}
          and installed.recursion_limit == system_module.graph_step_bound(installed.config) + 2)
    agents = {a["agent_id"]: a for a in installed.describe_execution_graph()["agents"]}
    check("described as 'Ontology Target Selector', between the Linker and Initial Context",
          agents["ontology_target_selector"]["display_name"] == "Ontology Target Selector"
          and agents["ontology_target_selector"]["technical_nodes"] == [NODE]
          and {("ontology_linker", "ontology_target_selector"), ("ontology_target_selector", "ontology_context")}
          <= {(e["source"], e["target"]) for e in installed.describe_execution_graph()["edges"]})


def state_checks():
    annotations = WorkflowState.__annotations__
    check("state: ontology_target_selections / ontology_target_selection_errors declared, keyed, written by the "
          "ontology_target_selector alone; its runner failures and off-contract results stop its constraint",
          {SELECTIONS, SELECTION_ERRORS} <= set(annotations) and {SELECTIONS, SELECTION_ERRORS}
          <= set(system_module._KEYED)
          and system_module._SNAPSHOT_OUTPUTS["ontology_target_selector"] == (SELECTIONS, SELECTION_ERRORS, None)
          and system_module.CONSTRAINT_LOCAL_ERRORS["ontology_target_selector"]
          == {"runner_failure", "inconsistent_result", "budget_exhausted"}
          and "ontology_target_selector" not in system_module._OUTPUTS)


def textual_checks():
    selector = Selector()
    scenario = go(CORE, linker="kits", selector=selector, grounder=[cardinality("A2")])
    record = by_id(scenario)["C1"]
    check("textual success: the runner got C1 with its exact constraint text and its own linking result",
          [(i.constraint_id, i.scope_text) for i in selector.inputs] == [("C1", scenarios.CORE_TEXT)]
          and selector.inputs[0].linking_result == scenario.state["ontology_linking_results"][0]
          and isinstance(selector.inputs[0], ConstraintTargetSelectionInput))
    check("textual success: persisted (source link, its link id, CLASS), no selection error",
          record["selection"]["source"] == "link" and record["selection"]["link_ids"] == ["L:C1.M1#1"]
          and record["selection"]["target"]["kind"] == "CLASS" and scenario.state[SELECTION_ERRORS] == [])
    check("textual success: link_ontology -> select_ontology_target -> initial_context for C1; the selection is the "
          "grounding's focus — the run READY",
          nodes_of(scenario, "C1")[:3] == ["link_ontology", NODE, "initial_context"]
          # The grounding input keeps the selection without the Selector's candidate ledger.
          and scenario.state["constraint_grounding_inputs"][0]["target_selection"]
          == {k: v for k, v in record.items() if k != "candidates"}
          and scenario.state["semantic_groundings"][0]["semantic_constraint"]["focus"]["entity_iri"] == EX + "Book"
          and scenario.result.status == "READY")


def configured_checks():
    scenario = go(CORE, selector=Selector(configured_target(EX + "alice", "NODE")))
    selection = by_id(scenario)["C1"]["selection"]
    check("configured success: persisted as it is (NODE, source configured, its evidence id), no mention, no link",
          (selection["target"], selection["source"], selection["link_ids"], selection["configured_term"])
          == ({"kind": "NODE", "uri": EX + "alice"}, "configured", [], "ev:run-1:1")
          and scenario.state[SELECTION_ERRORS] == [])
    check("a configured selection the run's configuration does not hold (the request configures no target): no "
          "grounding input is built from it — inconsistent_state, the run stops; never grounded",
          (scenario.state.get("system_error") or {}).get("type") == "inconsistent_state"
          and scenario.state["semantic_groundings"] == [] and scenario.result.status == "FAILED")


def no_target_checks():
    scenario = go(SPARQL, selector=Selector())
    selection = by_id(scenario)["C1"]["selection"]
    # a selection without a target goes straight to the Selector's table: real, recorded, never READY.
    check("no linked class term: the Selector's table decides a real target, recorded, no error",
          selection["target"] is not None and scenario.state[SELECTION_ERRORS] == []
          and selection["source"] in ("link", "automatic_best_effort") and scenario.result.status != "READY")
    declined = go(CORE, selector=Selector(textual(none("not_mentioned"))))
    check("the model's no target (not_mentioned) is a success too: the first candidate, best effort",
          by_id(declined)["C1"]["decision"]["decided_by"]["method"] == "automatic_best_effort")


def failure_checks():
    raising = go(CORE, SPARQL, selector=Selector(failing={"C1": RuntimeError("selector backend down")}))
    # the errors remain diagnostics, and the Selector's table decides for C1 too.
    check("runner raises for C1: a runner_failure diagnostic, a best-effort C1 selection, C2 selected; no system_error",
          errors(raising) == [("C1", "runner_failure")] and list(by_id(raising)) == ["C1", "C2"]
          and by_id(raising)["C1"]["decision"]["decided_by"]["method"] == "automatic_best_effort"
          and raising.state.get("system_error") is None
          and raising.state[SELECTION_ERRORS][0]["message"] == "RuntimeError: selector backend down")
    check("runner raises: C1 goes on to its context and grounding, never READY",
          "initial_context" in nodes_of(raising, "C1") and not raising.result.valid)
    malformed = go(CORE, selector=Selector(lambda selection_input: {"target": EX + "Book"}))
    other_scope = scenarios.LITERAL_TEXT
    foreign = go(CORE, selector=Selector(lambda selection_input: select_target(
        linked_result(ConstraintLinkingInput("C2", other_scope)), scope_text=other_scope, model=Model(pick("T1")))))

    def forged(selection_input):
        result = select_target(selection_input.linking_result, scope_text=selection_input.scope_text,
                               model=Model(pick("T1")))
        result.selection.update(link_ids=["L:C1.M9#1"])
        result.decision.update(from_link_ids=["L:C1.M9#1"])
        return result

    citing = go(CORE, selector=Selector(forged))
    check("malformed output, a selection for another constraint, one citing a link this constraint does not have: "
          "inconsistent_result, none of it stored; the Selector's own table decides",
          all(errors(run) == [("C1", "inconsistent_result")] and
              by_id(run)["C1"]["decision"]["decided_by"]["method"] == "automatic_best_effort" for run in (malformed, foreign, citing)))


def linker_unavailable_checks():
    selector = Selector()
    scenario = go(CORE, SPARQL, linker=failing_for(C1=RuntimeError("linker down")), selector=selector)
    # the Linker's degraded record lets the Selector go on for C1 too.
    check("Linker error on C1: the Linker's degraded record, and the selector is called for it too; C2 selected",
          [i.constraint_id for i in selector.inputs] == ["C1", "C2"] and list(by_id(scenario)) == ["C1", "C2"]
          and any("the Linker failed" in str(a["basis"]) for a in scenario.state.get("semantic_assumptions") or []))


def mixed_checks():
    selector = Selector(failing={"C3": ValueError("C3 down")})
    scenario = go(CORE, SPARQL, LITERAL, linker=failing_for(C2=RuntimeError("C2 down")), selector=selector)
    check("each runner input carries its own constraint's text (the canonical scope), never the whole requirement",
          [(i.constraint_id, i.scope_text) for i in selector.inputs]
          == [("C1", scenarios.CORE_TEXT), ("C2", scenarios.SPARQL_TEXT), ("C3", scenarios.LITERAL_TEXT)]
          and all(i.scope_text != scenario.state["constraints"][0]["source_requirement"] for i in selector.inputs))
    # C2's Linker failure and C3's selector failure are recovered by their owners.
    check("C1 selector success, C2 Linker failure, C3 selector failure: linking results for all, selections for all, "
          "the selection error of C3 kept",
          [r["constraint_id"] for r in scenario.state["ontology_linking_results"]] == ["C1", "C2", "C3"]
          and list(by_id(scenario)) == ["C1", "C2", "C3"] and errors(scenario) == [("C3", "runner_failure")])
    check("nobody stops at LINKING or TARGET_SELECTION; C1 goes on",
          not {f["stage"] for f in scenario.state["constraint_execution_failures"]} & {"LINKING", "TARGET_SELECTION"}
          and nodes_of(scenario, "C1")[:4] == ["link_ontology", NODE, "initial_context", "ground"])


SCOPES = [scenarios.CORE_TEXT, scenarios.LITERAL_TEXT, "Every Book must have a title."]
CONSTRAINTS = atomic_constraints(" ".join(SCOPES), [(text, None) for text in SCOPES])


def linking(cid):
    return linked_result(ConstraintLinkingInput(cid, SCOPES[int(cid[1:]) - 1]))


def node_state(results=("C1", "C2", "C3"), linker_errors=(), selections=(), selection_errors=()):
    return {"constraints": CONSTRAINTS, "execution_trace": [], "constraint_execution_failures": [],
            "ontology_graph": Graph().parse(data=scenarios.ONTOLOGY, format="turtle"), "run_id": "run-fixed",
            "ontology_linking_results": [linking(cid) for cid in results],
            "ontology_linking_errors": [{"type": "runner_failure", "message": "x", "constraint_id": cid}
                                        for cid in linker_errors],
            SELECTIONS: list(selections), SELECTION_ERRORS: list(selection_errors)}


def select_node(state, runner=None):
    runner = runner or Selector()
    config = {"configurable": {"agents": {"ontology_target_selector": OntologyTargetSelectorAgent(runner)},
                               "recorder": None}}
    return {**state, **system(runner)._select_ontology_target(state, config)}


def snapshot(state):
    return [r["constraint_id"] for r in state[SELECTIONS]], [(e["constraint_id"], e["type"])
                                                             for e in state[SELECTION_ERRORS]]


def node_checks():
    first = select_node(node_state())
    check("node: three linking results -> three selections in constraint order, no error, nothing stopped",
          snapshot(first) == (["C1", "C2", "C3"], []) and first["constraint_execution_failures"] == []
          and first.get("system_error") is None)
    missing = select_node(node_state(results=("C1", "C3")))
    check("an active constraint with neither a linking result nor a Linker error: missing_input — a broken "
          "invariant, the run stops",
          (missing.get("system_error") or {}).get("type") == "missing_input")
    # a selection in force is kept; only a constraint without one is selected, and a failure gets the table.
    unselected = {**first, SELECTIONS: [r for r in first[SELECTIONS] if r["constraint_id"] != "C2"]}
    failed = select_node(unselected, Selector(failing={"C2": RuntimeError("down")}))
    check("a constraint without a selection, its selector failing: its error kept, a best-effort selection, not stopped",
          snapshot(failed) == (["C1", "C2", "C3"], [("C2", "runner_failure")])
          and failed["constraint_execution_failures"] == [])
    runner = Selector()
    again = select_node(first, runner)
    check("a selection in force is not selected again", runner.inputs == [] and again[SELECTIONS] == first[SELECTIONS])
    view = system_module._view(failed, "C2")
    check("_view(C2): only C2's selection error and its own selection",
          [r["constraint_id"] for r in view[SELECTIONS]] == ["C2"] and [e["constraint_id"] for e in view[SELECTION_ERRORS]] == ["C2"])
    configured_run = select_node(node_state(), Selector(configured_target(EX + "Volume", "CLASS")))
    textual_again = select_node({**configured_run, SELECTIONS: []})  # only a constraint without a selection is selected
    check("re-execution configured -> textual: the configured provenance gone with the old snapshot (C1's record "
          "keeps no configured term, cites its link)",
          [r["configured_terms"] for r in configured_run[SELECTIONS]] == [[configured("target", EX + "Volume")]] * 3
          and [(r["selection"]["source"], r["configured_terms"]) for r in textual_again[SELECTIONS]]
          == [("link", [])] * 3 and textual_again[SELECTION_ERRORS] == [])
    configured_again = select_node({**textual_again, SELECTIONS: []}, Selector(configured_target(EX + "Volume", "CLASS")))
    record = configured_again[SELECTIONS][0]
    check("re-execution textual -> configured: the new snapshot's provenance (the cited term) appears with it",
          (record["selection"]["source"], record["selection"]["configured_term"], record["configured_terms"])
          == ("configured", "ev:run-1:1", [configured("target", EX + "Volume")])
          and validate_constraint_target_selection(record, linking_result=linking("C1")) is record)


def structural_checks():
    agents = os.path.join(REPO, "src", "text2shacl", "understanding", "target_selection")
    with open(os.path.join(agents, "node.py"), encoding="utf-8") as handle:
        source = handle.read()
    check("the agent does no linking and no selection of its own: no retrieval, catalog, Ontology Context or "
          "select_target", not any(word in source for word in (
              "retrieve_", "catalog", "execute_context_request", "select_target(")))


def tracing_checks():
    scenario = go(CORE, selector=Selector(), trace_config=TraceConfig(level="FULL", output_dir=os.path.join(TMP, "ok")),
                linker="kits", grounder=[cardinality("A2")])
    trace = json.load(open(scenario.result.details["trace"]["path"], encoding="utf-8"))
    step = next(s for s in trace["steps"] if s["technical_node"] == NODE)
    dumped = json.dumps(step)
    check("tracing: the selection step records its structure only (selected, source, kind, method) — no URI, "
          "mention text or rationale",
          step["outcome"] == "selected" and step["output"]["selection"]
          == {"selected": True, "source": "link", "target_kind": "CLASS", "decided_by": "model_selection"}
          and step["input"] == {"constraint_id": "C1"} and "http" not in dumped and "Book" not in dumped
          and "the focus" not in dumped)
    failed = go(CORE, selector=Selector(failing={"C1": RuntimeError(f"down at {EX}Book")}),
                trace_config=TraceConfig(level="FULL", output_dir=os.path.join(TMP, "failed")))
    trace = json.load(open(failed.result.details["trace"]["path"], encoding="utf-8"))
    step = next(s for s in trace["steps"] if s["technical_node"] == NODE)
    check("tracing: a selector failure is the constraint's failure (operational_failure, scope CONSTRAINT), its "
          "type only (its message, which may hold a URI, untraced); the "
          "run completed",
          trace["run"]["status"] == "completed" and step["outcome"] == "operational_failure"
          and step["error"] == {"type": "runner_failure", "message": None, "scope": "CONSTRAINT"}
          and "http" not in json.dumps(step))


if __name__ == "__main__":
    sys.exit(main())
