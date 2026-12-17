"""The execution's trace observer (``ExecutionResources.trace_observer``) — live canonical progress
for the HTTP service's events, offline, every model scripted.

    python tests/integration/workflows/test_trace_observer.py

Contract under test:
* Each canonical step (and each interaction event) is handed to the observer as it is made, in order: {run_id,
  segment, sequence, kind, record}, the record equal to what the trace persists; the sequence is 1, 2, ... within a
  segment (``initial``, then a resumption's own segment; a combined recovery round's is its ``recovery-<round>``).
* The observer only observes: a run with it writes exactly what a run without it writes; what it receives is a
  detached copy (changing it changes nothing); its failure detaches it (called once) and the run ends as without it.
* A checkpoint made with an observer is resumed without one (the observer is never part of a run's state).
* ``ExecutionResources`` refuses an observer that is not callable.
"""
from tests.support.private_run import private_run
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.batches.test_batch_control as bc  # noqa: E402
import tests.integration.batches.test_batch_runs as b  # noqa: E402
import tests.integration.batches.test_batch_suspension as hitl  # noqa: E402
from text2shacl.runtime.batch_runs import batch_items, execute_batch, resume_batch_item  # noqa: E402
from text2shacl.runtime.execution import ExecutionResources  # noqa: E402

CHECKS = []
ONE = [{"id": "a", "constraint": b.CORE["text"]}]


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class Recorder:
    """An observer keeping what it is handed, then changing its own copy (which must change nothing)."""

    def __init__(self, fail=False):
        self.payloads, self.calls, self.fail = [], 0, fail

    def __call__(self, payload):
        self.calls += 1
        if self.fail:
            raise RuntimeError("event store down (test)")
        self.payloads.append(json.loads(json.dumps(payload)))
        payload["record"]["outcome"] = "CHANGED BY THE OBSERVER"
        payload["record"].clear()


def persisted(directory, kind):
    """Every persisted record of ``kind`` (step | interaction) under ``directory``, per trace file, in order."""
    directory = private_run(directory)
    found = {}
    for root, _, names in sorted(os.walk(directory)):
        if "events.jsonl" in names:
            with open(os.path.join(root, "events.jsonl"), encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            found[os.path.relpath(root, directory)] = [{k: v for k, v in r.items() if k != "record"}
                                                       for r in rows if r.get("record") == kind]
    return found


def single_checks():
    plain = bc.start("obs-plain", b.models_for((b.CORE,)), lines=ONE)
    observer = Recorder()
    seen = bc.start("obs-seen", b.models_for((b.CORE,)), lines=ONE,
                    resources=ExecutionResources(trace_observer=observer))
    steps = [p for p in observer.payloads if p["kind"] == "step"]
    traces = persisted(seen.run_directory, "step")
    written = [step for records in traces.values() for step in records]
    check(f"every canonical step is handed over as it is made, equal to the persisted record, in order "
          f"({len(steps)} handed, {len(written)} persisted)",
          len(traces) == 1 and steps and [p["record"] for p in steps] == written)
    check("the payload names the run, the initial segment and a sequence 1..n",
          {p["segment"] for p in observer.payloads} == {"initial"}
          and [p["sequence"] for p in observer.payloads] == list(range(1, len(observer.payloads) + 1))
          and {p["run_id"] for p in steps} == {written[0]["run_id"]})
    check("a run with an observer writes exactly what a run without it writes (the observer changed its copies)",
          seen.status == plain.status and bc.records(seen.run_directory, seen.run_id)
          == bc.records(plain.run_directory, plain.run_id))

    failing = Recorder(fail=True)
    broken = bc.start("obs-failing", b.models_for((b.CORE,)), lines=ONE,
                      resources=ExecutionResources(trace_observer=failing))
    check(f"a failing observer is detached after its first failure ({failing.calls} call) and the run ends as "
          f"without it", failing.calls == 1 and broken.status == plain.status
          and bc.records(broken.run_directory, broken.run_id) == bc.records(plain.run_directory, plain.run_id))


def hitl_checks():
    with tempfile.TemporaryDirectory() as directory:
        observer = Recorder()
        # An observer needs a trace: the HITL fixture's default is tracing OFF.
        outcome = execute_batch(hitl.config(directory, "obh", tracing="SUMMARY"), models=hitl.models(2), cwd=directory,
                                resources=ExecutionResources(trace_observer=observer))
        root = outcome.run_directory
        asked = [p for p in observer.payloads if p["kind"] == "interaction"]
        written = [event for records in persisted(root, "interaction").values() for event in records]
        check(f"an interaction event is handed over like a step, equal to the persisted one ({len(asked)} handed)",
              asked and sorted(json.dumps(p["record"], sort_keys=True) for p in asked)
              == sorted(json.dumps(e, sort_keys=True) for e in written))
        items = {i["id"]: i for i in batch_items(root)}
        answering = Recorder()
        done = resume_batch_item(root, "i1", hitl.t.answer(items["i1"]["interaction_id"]), models=hitl.models(),
                                 resources=ExecutionResources(trace_observer=answering))
        segments = {p["segment"] for p in answering.payloads}
        check(f"the answered run is a segment of its own, its sequence from 1 ({sorted(segments)}, {done.status})",
              len(segments) == 1 and next(iter(segments)).startswith("interaction-")
              and [p["sequence"] for p in answering.payloads] == list(range(1, len(answering.payloads) + 1))
              and done.status == "READY")
        plain = resume_batch_item(root, "i2", hitl.t.answer(items["i2"]["interaction_id"]), models=hitl.models())
        check("a checkpoint made with an observer is resumed without one", plain.status == "READY")


def recovery_checks():
    """A combined batch's document recovery round is a segment of the item's run like a resumption: its label is the
    round's own trace directory (``recovery-<round>``), never one shared label whose sequence restarts at 1 each
    round, so (run_id, segment, sequence) identifies every handed payload (the deduplication identity)."""
    observer = Recorder()
    config = b.load("obs-recovery", "combined", b.RECOVERY_ITEMS, files={"rules.ttl": b.COMBINED_LAYOUT},
                    validation={"custom_shacl_for_shacl": ["rules.ttl"]})
    outcome = b.execute_run(config, models=b.recovery_models(), cwd=b.TMP,
                            resources=ExecutionResources(trace_observer=observer))
    a = b.item(outcome, "a")
    keys = [(p["run_id"], p["segment"], p["sequence"]) for p in observer.payloads]
    traces = persisted(a.directory, "step")
    written = traces.get(os.path.join("trace", "recovery-1"), [])
    owned = [p for p in observer.payloads if p["run_id"] == traces["trace"][0]["run_id"]]
    recovered = [p for p in owned if p["segment"] != "initial"]
    check(f"a recovery round is the segment of its own trace directory, recovery-1 "
          f"({sorted({p['segment'] for p in owned})}, combined {outcome.combined['status']})",
          outcome.combined["recoveries"] and {p["segment"] for p in recovered} == {"recovery-1"}
          and [p["record"] for p in recovered if p["kind"] == "step"] == written and written)
    check(f"every handed payload has its own (run_id, segment, sequence) ({len(keys)} payloads)",
          keys and len(set(keys)) == len(keys))

    # Two rounds of the same item run (the defect: one label for every round, its sequence restarting at 1). Only the
    # round -> segment hand-over is exercised: the system records the segment it is given and recovers nothing.
    from text2shacl.runtime.batch_runs import CombinedRun, _ItemRun

    class Labels:
        def __init__(self):
            self.segments = []

        def recover_document(self, state, findings, graph, scope, trace_config=None, *, segment):
            self.segments.append(segment)
            return None

    system, combined = Labels(), object.__new__(CombinedRun)
    combined.items = [type("Item", (), {"id": "a", "directory": a.directory})()]
    combined.runs = {"a": _ItemRun(system, {}, None)}
    combined._event = lambda *args, **kwargs: None
    for round_ in (1, 2):
        combined._recover({"owned": {"a": {"C1": []}}, "graph": None, "scope": "COMBINED"}, round_, [])
    check(f"each recovery round of an item run hands over its own segment ({system.segments})",
          system.segments == ["recovery-1", "recovery-2"])


def ends(directory):
    """(trace directory, end status) of every persisted trace under ``directory``."""
    directory = private_run(directory)
    found = []
    for root, _, names in sorted(os.walk(directory)):
        if "events.jsonl" in names:
            with open(os.path.join(root, "events.jsonl"), encoding="utf-8") as handle:
                found += [(os.path.relpath(root, directory), r["status"]) for r in map(json.loads, handle)
                          if r.get("record") == "end"]
    return found


def repeated_pause_checks():
    """A resumption paused again before its entry node, with no call in between, then resumed: two resumptions from
    the same node and call count. Each keeps its own trace directory and segment (a fixed run directory's
    subdirectory: its files stay), never the later one overwriting the earlier."""
    import tests.integration.workflows.test_cli_generate as cli
    from tests.integration.workflows.test_run_control import StopAt
    from text2shacl.config import load_run_config
    from text2shacl.runtime.human_interaction import InteractionRefused
    from text2shacl.runtime.run_control import RunControl
    from text2shacl.runtime.runs import execute_run, resume_run

    observer, models = Recorder(), cli.scripted()
    config = load_run_config(cli.config_file("obs-repause", tracing={"mode": "SUMMARY"}),
                             overrides={"output.run_id": "obs-repause"})
    first = execute_run(config, models=models, cwd=cli.TMP, control=StopAt("plan"),
                        resources=ExecutionResources(trace_observer=observer))
    again = RunControl()
    again.request_pause()
    second = resume_run(first.run_directory, models=models, control=again,
                        resources=ExecutionResources(trace_observer=observer))
    try:
        third = resume_run(first.run_directory, models=models, resources=ExecutionResources(trace_observer=observer))
    except InteractionRefused as exc:  # the defect: the new checkpoint taken for the consumed one (same digest)
        third = exc
    check(f"a resumption paused again before its entry node, with no call in between, is resumable once more "
          f"({getattr(third, 'code', None) or getattr(third, 'status', None)})",
          first.interrupted and second.interrupted and getattr(third, "result", None) is not None)
    if getattr(third, "result", None) is None:
        return
    traces = ends(first.run_directory)
    keys = [(p["run_id"], p["segment"], p["sequence"]) for p in observer.payloads]
    check(f"two resumptions from the same node and call count keep a trace each ({traces})",
          sorted(status for _, status in traces) == ["completed", "interrupted", "interrupted"]
          and len({directory for directory, _ in traces}) == 3)
    check(f"... and their payloads keep distinct (run_id, segment, sequence) ({len(keys)} payloads, segments "
          f"{sorted({p['segment'] for p in observer.payloads})})", keys and len(set(keys)) == len(keys))


def validation_checks():
    try:
        ExecutionResources(trace_observer="not callable")
        refused = False
    except TypeError:
        refused = True
    check("an observer that is not callable is refused", refused)


def main():
    saved = {key: os.environ.get(key) for key in b.CREDENTIALS}
    os.environ.update({key: "" for key in saved})
    try:
        validation_checks()
        single_checks()
        hitl_checks()
        recovery_checks()
        repeated_pause_checks()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    good = bool(CHECKS) and all(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if good else 'FAILED'}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
