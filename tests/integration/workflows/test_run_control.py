"""Cooperative run control: pause, cancel and budget stops at safe points, their
checkpoints, and resuming them — offline, every model scripted.

    python tests/integration/workflows/test_run_control.py

Contract under test:
* No control (Python, CLI): a run is exactly as before.
* A pause or cancel request is observed before a node (a safe point): ``RunInterrupted`` with the node to re-enter
  and the state at its boundary, the consumption until then included.
* A budget refusal raised inside a node (a provider limiter, before a physical attempt) unwinds to that node's
  boundary: no agent turns it into a constraint failure; the node runs again on resume.
* Resuming a checkpoint gives the run an uninterrupted run gives (same document, status and model calls: no call is
  lost and, for a stop before a node, none repeated).
* ``execute_run`` persists a pause/budget checkpoint (``suspended_state.json`` with ``interruption``), never a
  result.json or shapes.ttl; ``resume_run`` resumes it without an answer, once. A cancel is terminal.
* A batch takes the control (its behaviour: tests/integration/batches/test_batch_control.py).
"""
from tests.support.private_run import private_run
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_cli_generate as cli  # noqa: E402
import tests.support.workflow as s  # noqa: E402
from text2shacl.config import load_run_config  # noqa: E402
from text2shacl.runtime.batch_runs import BatchOutcome  # noqa: E402
from text2shacl.runtime.human_interaction import InteractionRefused  # noqa: E402
from text2shacl.runtime.run_control import RunControl, RunInterrupted  # noqa: E402
from text2shacl.runtime.runs import EXIT_INTERRUPTED, execute_run, resume_run  # noqa: E402
from text2shacl.workflows.full.workflow import IncompatibleRunState  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class StopAt(RunControl):
    """A control whose request arrives just before ``node`` (the n-th time it is reached)."""

    def __init__(self, node, reason="manual_pause"):
        super().__init__()
        self.node, self.reason, self.seen = node, reason, []

    def before_node(self, node):
        self.seen.append(node)
        if node == self.node and self.requested is None and self.observed_at is None:
            self.request_cancel() if self.reason == "cancel" else self.request_pause()
        super().before_node(node)


class BudgetRefusal:
    """A model that refuses its first call as a daily-budget limiter does (before any attempt), then delegates."""

    def __init__(self, model):
        self.model, self.refused = model, False

    def __getattr__(self, name):
        return getattr(self.model, name)

    def invoke(self, *args, **kwargs):
        if not self.refused:
            self.refused = True
            raise RunInterrupted("budget", "daily budget exhausted (test)")
        return self.model.invoke(*args, **kwargs)


def calls_of(state):
    return [(c.get("role") or c.get("agent"), c.get("node")) for c in state.get("model_call_log") or []]


def interrupted(run, control):
    run.system = s.FullWorkflow(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                                ontology_linker_runner_factory=run.linker_factory)
    try:
        run.system.generate_with_state(run.request, control=control)
    except RunInterrupted as exc:
        return exc
    return None


def workflow_checks():
    baseline = s.Run(s.CORE)
    baseline.go()
    reference = (baseline.result.shape, baseline.result.status, baseline.result.valid)
    base_calls = baseline.calls()

    plain = s.Run(s.CORE)
    plain.system = s.FullWorkflow(plain.config, models=plain.models, run_id_factory=lambda: plain.run_id,
                                  ontology_linker_runner_factory=plain.linker_factory)
    result, _ = plain.system.generate_with_state(plain.request, control=RunControl())
    check("a control with no request changes nothing: same document, status and model calls",
          (result.shape, result.status, result.valid) == reference and plain.calls() == base_calls)

    # -- pause before a node ------------------------------------------------------------------------------------------
    run = s.Run(s.CORE)
    control = StopAt("plan")
    exc = interrupted(run, control)
    checkpoint = (exc.checkpoint or {}) if exc else {}
    state = checkpoint.get("state") or {}
    check(f"a pause request is observed before the node: RunInterrupted manual_pause, entry node 'plan', the "
          f"checkpoint state at its boundary ({sorted(state)[:3]}...)",
          exc is not None and exc.reason == "manual_pause" and checkpoint.get("entry_node") == "plan"
          and control.observed_at == "plan"
          and getattr(state.get("request"), "constraint", None) == run.request.constraint
          and state.get("semantic_groundings") and not state.get("constraint_plans"))
    calls_before = run.calls()
    check(f"the checkpoint carries the consumption until then: the call log ({len(state.get('model_call_log') or [])}"
          f" calls) and the budget usage, as the meter had them",
          len(state.get("model_call_log") or []) == sum(calls_before.values()) and state.get("budget_usage"))
    exc_copy = copy.copy(checkpoint)
    result, final = run.system.resume_interrupted(exc_copy)
    check("resuming the checkpoint gives what an uninterrupted run gives (document, status, validity), and the "
          "model calls are exactly the uninterrupted run's: none lost, none repeated",
          result is not None and (result.shape, result.status, result.valid) == reference and run.calls() == base_calls
          and len(final.get("model_call_log") or []) == sum(base_calls.values()))

    # -- cancel -------------------------------------------------------------------------------------------------------
    run = s.Run(s.CORE)
    exc = interrupted(run, StopAt("ground", reason="cancel"))
    check("a cancel request is observed before the node: RunInterrupted cancel, no node after it ran",
          exc is not None and exc.reason == "cancel" and (exc.checkpoint or {}).get("entry_node") == "ground"
          and run.calls("grounder") == 0)
    control = RunControl()
    control.request_pause()
    control.request_cancel()
    control.request_pause()
    check("cancel wins over pause, whatever the order of the requests", control.requested == "cancel")

    # -- budget refusal inside a node ------------------------------------------------------------------------------
    run = s.Run(s.CORE)
    run.models["grounder"] = BudgetRefusal(run.models["grounder"])
    exc = interrupted(run, None)
    checkpoint = (exc.checkpoint or {}) if exc else {}
    check(f"a budget refusal inside a node (before the provider attempt) is not a constraint failure: it unwinds to "
          f"the node's boundary (entry node {checkpoint.get('entry_node')!r}), RunInterrupted budget",
          exc is not None and exc.reason == "budget" and checkpoint.get("entry_node") == "ground"
          and not (checkpoint.get("state") or {}).get("constraint_execution_failures"))
    result, final = run.system.resume_interrupted(checkpoint)
    check("resuming after the budget stop re-enters the node and ends as an uninterrupted run would",
          result is not None and (result.shape, result.status, result.valid) == reference
          and run.calls() == base_calls)

    # -- refusals -----------------------------------------------------------------------------------------------------
    run = s.Run(s.CORE)
    exc = interrupted(run, StopAt("plan"))
    good = exc.checkpoint

    def refusal(checkpoint):
        try:
            run.system.resume_interrupted(checkpoint)
        except (IncompatibleRunState, InteractionRefused) as error:
            return type(error).__name__
        return None

    check("a checkpoint naming no node of the workflow is refused before anything runs",
          refusal({**good, "entry_node": "no_such_node"}) == "IncompatibleRunState" and run.calls("planner") == 0
          if "planner" in run.models else refusal({**good, "entry_node": "no_such_node"}) == "IncompatibleRunState")
    check("a checkpoint whose state holds an unknown field is refused",
          refusal({**good, "state": {**good["state"], "not_a_field": 1}}) == "IncompatibleRunState")
    check("a checkpoint with no state is refused", refusal({"entry_node": "plan"}) == "IncompatibleRunState")
    return reference


def run_checks(reference):
    def config(name, **blocks):
        return load_run_config(cli.config_file(name, **blocks), overrides={"output.run_id": name})

    baseline = execute_run(config("rc-baseline"), models=cli.scripted(), cwd=cli.TMP)
    base_shape = open(os.path.join(private_run(baseline.run_directory), "shapes.ttl"), encoding="utf-8").read()

    models = cli.scripted()
    outcome = execute_run(config("rc-paused"), models=models, cwd=cli.TMP, control=StopAt("plan"))
    directory = private_run(outcome.run_directory)
    files = set(os.listdir(directory))
    record = cli.read_json(os.path.join(directory, "suspended_state.json")) if "suspended_state.json" in files else {}
    check(f"execute_run with a pause: exit {EXIT_INTERRUPTED}, interrupted (not suspended), the checkpoint with its "
          f"interruption persisted, no result.json and no shapes.ttl: {sorted(files)}",
          outcome.interrupted and not outcome.suspended and outcome.exit_code == EXIT_INTERRUPTED
          and record.get("body", {}).get("interruption") == {"reason": "manual_pause", "entry_node": "plan"}
          and {"interruption.json", "run_config.json", "request.json", "manifest.json"} <= files
          and not {"result.json", "shapes.ttl"} & files
          and cli.read_json(os.path.join(directory, "manifest.json"))["status"] == "interrupted")
    try:
        resume_run(directory, {"interaction_id": "x", "option_id": "y"}, models=models)
        answered = None
    except InteractionRefused as exc:
        answered = exc.code if hasattr(exc, "code") else str(exc)
    check(f"an interrupted run is never resumed with an answer ({answered})", answered is not None)
    resumed = resume_run(directory, models=models)
    files = set(os.listdir(directory))
    shape = open(os.path.join(directory, "shapes.ttl"), encoding="utf-8").read() if "shapes.ttl" in files else None
    check(f"resume_run resumes the checkpoint without an answer: the run's document is the uninterrupted run's, the "
          f"consumed checkpoint archived: {sorted(f for f in files if 'interrupted-' in f)}",
          resumed.result is not None and resumed.valid == baseline.valid and shape == base_shape
          and "suspended_state.json" not in files and "suspended_state.json.interrupted-1" in files)
    try:
        resume_run(directory, models=models)
        again = None
    except InteractionRefused as exc:
        again = str(exc)
    check(f"the consumed checkpoint is not resumed twice ({again})", again is not None)

    outcome = execute_run(config("rc-cancelled"), models=cli.scripted(), cwd=cli.TMP,
                          control=StopAt("ground", reason="cancel"))
    files = set(os.listdir(private_run(outcome.run_directory)))
    check(f"a cancel is terminal: no checkpoint, interruption.json says cancel, manifest cancelled: {sorted(files)}",
          outcome.interrupted and outcome.interruption == {"reason": "cancel", "entry_node": None}
          and "suspended_state.json" not in files and not {"result.json", "shapes.ttl"} & files
          and cli.read_json(os.path.join(private_run(outcome.run_directory), "interruption.json"))["reason"] == "cancel"
          and cli.read_json(os.path.join(private_run(outcome.run_directory), "manifest.json"))["status"] == "cancelled")
    try:
        resume_run(private_run(outcome.run_directory), models=cli.scripted())
        cancelled = None
    except InteractionRefused as exc:
        cancelled = str(exc)
    check(f"a cancelled run is refused by resume_run ({cancelled})", cancelled and "cancel" in cancelled)

    batch_path = os.path.join(cli.TMP, "configs", "rc-items.jsonl")
    with open(batch_path, "w", encoding="utf-8") as handle:
        handle.write('{"id": "a", "constraint": "x"}\n')
    # HTTP API contract (contract reopened 2026-12-09): a batch takes the run control — honoured at the
    # boundary before each item and inside each item's run (tests/integration/batches/test_batch_control.py) — instead of refusing it.
    batch_input = {"constraint": None, "batch": True, "batch_mode": "independent", "constraints_file": "rc-items.jsonl"}
    plain = execute_run(config("rc-batch-plain", input=batch_input), models=cli.scripted(), cwd=cli.TMP)
    try:
        batch = execute_run(config("rc-batch", input=batch_input), models=cli.scripted(), cwd=cli.TMP,
                            control=RunControl())
    except Exception as exc:  # noqa: BLE001 - reported in the check
        batch = exc
    check(f"a batch takes the run control: accepted, and a control with no request stops nothing — the batch ends as "
          f"without it ({getattr(batch, 'status', batch)!r} vs {plain.status!r})",
          isinstance(batch, BatchOutcome) and batch.interruption is None and batch.status == plain.status
          and [(i.id, i.status) for i in batch.items] == [(i.id, i.status) for i in plain.items])


def main():
    saved = {key: os.environ.get(key) for key in cli.CREDENTIALS}
    os.environ.update({key: "" for key in saved})
    try:
        reference = workflow_checks()
        run_checks(reference)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
