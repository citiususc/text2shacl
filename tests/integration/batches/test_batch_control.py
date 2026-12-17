"""Run control and budget stops in a batch, and ``resume_batch`` — offline, every model scripted.

    python tests/integration/batches/test_batch_control.py

Contract under test:
* Neither control nor resources: a batch is exactly as before (same records, no new file).
* The control is honoured at the boundary before each item (``batch_item``) and inside each item's run. A pause or a
  budget stop leaves the item being run INTERRUPTED with its single-run checkpoint, the items not started PENDING,
  finished and suspended items untouched; the parent says INTERRUPTED with {reason, item_id} (item_id None at a
  boundary). Exit 4.
* A cancel is terminal: the item being run and the pending ones CANCELLED, no checkpoint; finished results kept; never
  resumed.
* ``resume_batch`` consumes the parent's interruption once, resumes the interrupted item from its checkpoint and runs
  the pending ones in order — never a finished or suspended item again — and may be interrupted again. The batch it
  completes is the batch an uninterrupted run gives (records, documents, and exactly the same model replies used).
* Combined: each finished item's end state is persisted while the batch may be interrupted, restored (never run
  again) on resume, then the combined document; a budget stop in the document phase is recorded and not resumable.
* HITL (independent): a pause inside an answered item interrupts the batch; ``resume_batch`` finishes that item and
  leaves the other suspended item waiting for its person.
"""
from tests.support.private_run import private_run
import json
import os
import sys
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.batches.test_batch_runs as b  # noqa: E402
import tests.integration.batches.test_batch_suspension as hitl  # noqa: E402
from text2shacl.runtime.batch_runs import resume_batch, resume_batch_item  # noqa: E402
from text2shacl.runtime.execution import ExecutionResources  # noqa: E402
from text2shacl.runtime.human_interaction import InteractionRefused  # noqa: E402
from text2shacl.runtime.run_control import RunControl, RunInterrupted  # noqa: E402
from text2shacl.runtime.runs import EXIT_INTERRUPTED, execute_run  # noqa: E402

CHECKS = []
ABC = [{"id": item, "constraint": b.CORE["text"]} for item in ("a", "b", "c")]


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def refused(code, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except InteractionRefused as exc:
        return exc.code == code or print(f"     refused with {exc.code}: {exc}")
    return print("     not refused") or False


class StopAt(RunControl):
    """A control whose request arrives just before the ``nth`` time ``node`` is reached."""

    def __init__(self, node, nth=1, reason="manual_pause"):
        super().__init__()
        self.node, self.nth, self.reason, self.count = node, nth, reason, 0

    def before_node(self, node):
        if node == self.node:
            self.count += 1
            if self.count == self.nth and self.requested is None:
                self.request_cancel() if self.reason == "cancel" else self.request_pause()
        super().before_node(node)


class RefuseAt:
    """A model whose ``nth`` call is refused as a daily-budget limiter refuses an attempt (before it is sent)."""

    def __init__(self, model, nth):
        self.model, self.nth, self.count = model, nth, 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def invoke(self, *args, **kwargs):
        self.count += 1
        if self.count == self.nth:
            raise RunInterrupted("budget", "daily budget exhausted (test)")
        return self.model.invoke(*args, **kwargs)


def three():
    return b.models_for((b.CORE,), (b.CORE,), (b.CORE,))


def start(name, models, mode="independent", lines=ABC, **kwargs):
    return execute_run(b.load(name, mode, lines), models=models, cwd=b.TMP, **kwargs)


def records(directory, run_id):
    directory = private_run(directory)
    """The parent's result and summary and every item's documents and results, with the run id made neutral."""
    found = {}
    for name in ("result.json", "summary.json", "shapes.ttl", "generated_shapes.ttl"):
        path = os.path.join(directory, name)
        if os.path.exists(path):
            text = open(path, encoding="utf-8").read().replace(run_id, "RUN")
            # A parent rewritten under the batch lock (as a HITL resume always did) is the same JSON, written
            # atomically: compared as data, never as layout.
            found[name] = json.loads(text) if name.endswith(".json") else text
    items = os.path.join(directory, "items")
    for item in sorted(os.listdir(items)) if os.path.isdir(items) else []:
        for name in ("shapes.ttl", "result.json"):
            path = os.path.join(items, item, name)
            if os.path.exists(path):
                text = open(path, encoding="utf-8").read().replace(run_id, "RUN")
                if name == "result.json":
                    text = json.dumps(_without_timing(json.loads(text)), sort_keys=True)
                found[f"items/{item}/{name}"] = text
    return found


def _without_timing(value):
    """An item record without its timings and its trace file's location (a resumed run traces into
    ``trace/resume-<node>-<n>/``, as a resumed single run does): what the run decided stays compared."""
    if isinstance(value, dict):
        return {k: _without_timing(v) for k, v in value.items()
                if not any(part in k for part in ("seconds", "_at", "timestamp", "elapsed", "duration"))
                and not (k == "path" and isinstance(v, str) and f"{os.sep}trace{os.sep}" in v)}
    if isinstance(value, list):
        return [_without_timing(v) for v in value]
    return value


def read(*path):
    with open(os.path.join(*path), encoding="utf-8") as handle:
        return json.load(handle)


def statuses(outcome):
    return {i.id: i.status for i in outcome.items}


def item_dir(root, item_id):
    """An item's directory, as the parent records it (``items/<safe_id>``)."""
    root = private_run(root)
    entry = next(i for i in read(root, "result.json")["items"] if i["id"] == item_id)
    return os.path.join(root, entry["directory"])


def files(directory):
    found = set()
    for root, _, names in os.walk(directory):
        found |= {os.path.relpath(os.path.join(root, n), directory) for n in names}
    return found


# -- independent ---------------------------------------------------------------------------------------------------

def independent_checks():
    baseline = start("bc-base", three())
    reference = records(private_run(baseline.run_directory), "bc-base")
    check("the reference batch: three READY items", statuses(baseline) == {"a": "READY", "b": "READY", "c": "READY"})

    quiet_models = three()
    quiet = start("bc-quiet", quiet_models, control=RunControl(), resources=ExecutionResources())
    check("a control with no request and empty resources: the same records, the same files, every reply used once",
          records(private_run(quiet.run_directory), "bc-quiet") == reference and not quiet.interrupted
          and {f for f in files(private_run(quiet.run_directory)) if "trace" not in f}
          == {f for f in files(private_run(baseline.run_directory)) if "trace" not in f} and b.unused(quiet_models) == {})

    # -- a pause at the boundary before item b ----------------------------------------------------------------------
    models = three()
    outcome = start("bc-boundary", models, control=StopAt("batch_item", 2))
    root = private_run(outcome.run_directory)
    parent = read(root, "result.json")
    check(f"a pause before item b: INTERRUPTED at the boundary (item_id None), exit {EXIT_INTERRUPTED}; a READY, b and "
          f"c PENDING ({statuses(outcome)})",
          outcome.interrupted and outcome.exit_code == EXIT_INTERRUPTED and outcome.status == "INTERRUPTED"
          and outcome.interruption == {"reason": "manual_pause", "item_id": None}
          and statuses(outcome) == {"a": "READY", "b": "PENDING", "c": "PENDING"})
    check("the parent records the interruption (result, summary, manifest, interruption.json); nothing of b or c",
          parent["status"] == "INTERRUPTED" and parent["execution_phase"] == "INTERRUPTED"
          and parent["interruption"] == {"reason": "manual_pause", "item_id": None}
          and read(root, "summary.json").get("pending") == 2
          and read(root, "manifest.json")["status"] == "interrupted"
          and read(root, "interruption.json")["reason"] == "manual_pause"
          and not os.path.exists(item_dir(root, "b")) and not os.path.exists(item_dir(root, "c"))
          and os.path.isfile(os.path.join(item_dir(root, "a"), "shapes.ttl")))
    check("a refused resume (an answer-less HITL call on a PENDING item) changes nothing",
          refused("no_pending_interaction", resume_batch_item, root, "b", {"interaction_id": "x", "option_id": "y"},
                  models=models))
    resumed = resume_batch(root, models=models)
    check("resume_batch runs b then c and the batch is the uninterrupted batch: same records and documents, every "
          "scripted reply used exactly once (a never ran again)",
          not resumed.interrupted and resumed.status == "READY" and records(root, "bc-boundary") == reference
          and b.unused(models) == {})
    check("the interruption is consumed once: archived, its marker written, the parent clean",
          not os.path.exists(os.path.join(root, "interruption.json"))
          and os.path.exists(os.path.join(root, "interruption.json.interrupted-1"))
          and any(f.startswith("consumed-batch-") for f in os.listdir(root))
          and "interruption" not in read(root, "result.json") and "execution_phase" not in read(root, "manifest.json"))
    check("a second resume_batch is refused (no pending interruption)",
          refused("no_pending_interruption", resume_batch, root, models=three()))
    check("an uninterrupted batch is refused too", refused("no_pending_interruption", resume_batch,
                                                           private_run(baseline.run_directory), models=three()))

    # -- a pause inside item b ----------------------------------------------------------------------------------------
    models = three()
    outcome = start("bc-inside", models, control=StopAt("plan", 2))
    root = private_run(outcome.run_directory)
    item_b = item_dir(root, "b")
    checkpoint = read(item_b, "suspended_state.json") if os.path.exists(os.path.join(item_b, "suspended_state.json")) \
        else {}
    check(f"a pause inside item b: b INTERRUPTED with its single-run checkpoint (entry node plan), c PENDING, a READY "
          f"({statuses(outcome)})",
          outcome.interruption == {"reason": "manual_pause", "item_id": "b"}
          and statuses(outcome) == {"a": "READY", "b": "INTERRUPTED", "c": "PENDING"}
          and checkpoint.get("body", {}).get("interruption") == {"reason": "manual_pause", "entry_node": "plan"}
          and read(item_b, "interruption.json")["reason"] == "manual_pause"
          and not os.path.exists(os.path.join(item_b, "result.json")))
    resumed = resume_batch(root, models=models)
    check("resume_batch resumes b from its checkpoint and runs c: the uninterrupted batch, every reply used once",
          resumed.status == "READY" and records(root, "bc-inside") == reference and b.unused(models) == {})
    check("b's checkpoint is consumed once (archived, its marker written)",
          not os.path.exists(os.path.join(item_b, "suspended_state.json"))
          and os.path.exists(os.path.join(item_b, "suspended_state.json.interrupted-1"))
          and any(f.startswith("consumed-") for f in os.listdir(item_b)))

    # -- a budget stop inside item b ------------------------------------------------------------------------------------
    per_item = len(b.Run(b.CORE).models["grounder"].replies)
    models = three()
    models["grounder"] = RefuseAt(models["grounder"], per_item + 1)
    outcome = start("bc-budget", models)
    check(f"a budget refusal inside item b (no control at all): b INTERRUPTED, reason budget ({outcome.interruption})",
          outcome.interruption == {"reason": "budget", "item_id": "b"}
          and statuses(outcome) == {"a": "READY", "b": "INTERRUPTED", "c": "PENDING"}
          and read(item_dir(private_run(outcome.run_directory), "b"), "suspended_state.json")["body"]["interruption"]["reason"]
          == "budget")
    resumed = resume_batch(private_run(outcome.run_directory), models=models)
    check("resume after the budget stop: the uninterrupted batch, no reply lost or repeated",
          resumed.status == "READY" and records(private_run(outcome.run_directory), "bc-budget") == reference
          and b.unused(models) == {})

    # -- interrupted again while resuming -------------------------------------------------------------------------------
    models = three()
    outcome = start("bc-twice", models, control=StopAt("plan", 2))
    root = private_run(outcome.run_directory)
    again = resume_batch(root, models=models, control=StopAt("batch_item", 2))
    check(f"a resumed batch may be interrupted again: b finished, the pause before c ({statuses(again)})",
          again.interruption == {"reason": "manual_pause", "item_id": None}
          and statuses(again)["b"] == "READY" and statuses(again)["c"] == "PENDING"
          and read(root, "result.json")["status"] == "INTERRUPTED"
          and read(root, "result.json")["interruption"] == {"reason": "manual_pause", "item_id": None})
    final = resume_batch(root, models=models)
    check("and resumed again: the uninterrupted batch; each interruption consumed by its own marker",
          final.status == "READY" and records(root, "bc-twice") == reference and b.unused(models) == {}
          and len([f for f in os.listdir(root) if f.startswith("consumed-batch-")]) == 2)

    # -- cancel -------------------------------------------------------------------------------------------------------
    models = three()
    outcome = start("bc-cancel", models, control=StopAt("plan", 2, reason="cancel"))
    root = private_run(outcome.run_directory)
    check(f"a cancel inside item b is terminal: b and c CANCELLED, no checkpoint, a kept READY with its documents "
          f"({statuses(outcome)})",
          outcome.status == "CANCELLED" and outcome.exit_code == EXIT_INTERRUPTED
          and statuses(outcome) == {"a": "READY", "b": "CANCELLED", "c": "CANCELLED"}
          and not os.path.exists(os.path.join(item_dir(root, "b"), "suspended_state.json"))
          and read(item_dir(root, "b"), "interruption.json")["reason"] == "cancel"
          and not os.path.exists(item_dir(root, "c"))
          and open(os.path.join(item_dir(root, "a"), "shapes.ttl"), encoding="utf-8").read().replace("bc-cancel", "RUN")
          == open(os.path.join(item_dir(private_run(baseline.run_directory), "a"), "shapes.ttl"),
                  encoding="utf-8").read().replace("bc-base", "RUN")
          and read(root, "manifest.json")["status"] == "cancelled" and read(root, "summary.json").get("cancelled") == 2)
    check("a cancelled batch is never resumed", refused("run_cancelled", resume_batch, root, models=three()))
    outcome = start("bc-cancel-boundary", three(), control=StopAt("batch_item", 3, reason="cancel"))
    check(f"a cancel at the boundary before c: c CANCELLED, item_id None ({outcome.interruption})",
          outcome.interruption == {"reason": "cancel", "item_id": None}
          and statuses(outcome) == {"a": "READY", "b": "READY", "c": "CANCELLED"})


# -- combined ----------------------------------------------------------------------------------------------------------

def combined_checks():
    def two():
        return b.models_for((b.CORE,), (b.PAGES,))

    baseline = start("bcc-base", two(), mode="combined", lines=b.AB)
    reference = records(private_run(baseline.run_directory), "bcc-base")
    check("the reference combined batch: COMPLETE, and no item end state persisted (nobody could interrupt it)",
          baseline.combined["status"] == "COMPLETE"
          and not any(f.endswith("finished_state.json") for f in files(private_run(baseline.run_directory))))
    models = two()
    outcome = start("bcc-pause", models, mode="combined", lines=b.AB, control=StopAt("plan", 2))
    root = private_run(outcome.run_directory)
    check(f"combined, a pause inside item b: a's end state persisted, b INTERRUPTED, no combined document yet "
          f"({statuses(outcome)})",
          outcome.interruption == {"reason": "manual_pause", "item_id": "b"}
          and statuses(outcome) == {"a": "READY", "b": "INTERRUPTED"}
          and os.path.exists(os.path.join(item_dir(root, "a"), "finished_state.json"))
          and not os.path.exists(os.path.join(item_dir(root, "b"), "finished_state.json"))
          and not os.path.exists(os.path.join(root, "shapes.ttl")) and outcome.combined is None)
    resumed = resume_batch(root, models=models)
    check("resume_batch restores a (never run again), resumes b, then the combined document: the uninterrupted "
          "combined batch (records and documents), every reply used exactly once",
          resumed.combined is not None and resumed.combined["status"] == "COMPLETE"
          and records(root, "bcc-pause") == reference and b.unused(models) == {})

    models = two()
    with patch("text2shacl.runtime.batch_runs.CombinedRun.run",
               side_effect=RunInterrupted("budget", "daily budget exhausted in a recovery round (test)")):
        stopped = start("bcc-document", models, mode="combined", lines=b.AB)
    check(f"a budget stop in the combined document phase is recorded, not a failure ({stopped.interruption})",
          stopped.interruption == {"reason": "budget", "item_id": None, "phase": "combined_document"}
          and read(private_run(stopped.run_directory), "result.json")["status"] == "INTERRUPTED")
    check("and it is not resumable (no checkpoint of the document phase): refused explicitly",
          refused("document_phase_not_resumable", resume_batch, private_run(stopped.run_directory), models=two()))


# -- HITL in an independent batch -------------------------------------------------------------------------------------

def hitl_checks():
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        from text2shacl.runtime.batch_runs import batch_items, execute_batch

        outcome = execute_batch(hitl.config(directory, "bch"), models=hitl.models(2), cwd=directory)
        root = private_run(outcome.run_directory)
        items = {i["id"]: i for i in batch_items(root)}
        fresh = hitl.models()
        answered = resume_batch_item(root, "i1", hitl.t.answer(items["i1"]["interaction_id"]), models=fresh,
                                     control=StopAt("plan", 1))
        parent = read(root, "result.json")
        check(f"a pause inside an answered item: that item INTERRUPTED with its checkpoint, the batch INTERRUPTED "
              f"(item i1), the other item still SUSPENDED ({answered.status}, {parent['status']})",
              answered.status == "INTERRUPTED" and parent["status"] == "INTERRUPTED"
              and parent["interruption"] == {"reason": "manual_pause", "item_id": "i1"}
              and [i["status"] for i in parent["items"]] == ["INTERRUPTED", "SUSPENDED"]
              and os.path.exists(os.path.join(root, "items", items["i1"]["safe_id"], "suspended_state.json")))
        resumed = resume_batch(root, models=fresh)
        parent = read(root, "result.json")
        check(f"resume_batch finishes i1 and leaves i2 waiting for its person: the batch SUSPENDED, no interruption "
              f"left ({resumed.status})",
              [i["status"] for i in parent["items"]] == ["READY", "SUSPENDED"] and parent["status"] == "SUSPENDED"
              and "interruption" not in parent and hitl.calls(fresh) > 0)
        done = resume_batch_item(root, "i2", hitl.t.answer(items["i2"]["interaction_id"]), models=hitl.models())
        check("i2 answered as before: the batch READY", done.status == "READY"
              and read(root, "result.json")["status"] == "READY")


def repause_item_checks():
    """An item resumed from its checkpoint and paused again before the same node, with no call in between: its new
    checkpoint holds the state the consumed one held. It is still its own checkpoint (resumable once), never taken
    for the consumed one (2026-12-09, found while testing observer segments)."""
    baseline = start("bc-repause-base", three())
    reference = records(private_run(baseline.run_directory), "bc-repause-base")
    models = three()
    outcome = start("bc-repause", models, control=StopAt("plan", 2))
    root, item_b = private_run(outcome.run_directory), item_dir(private_run(outcome.run_directory), "b")
    first = read(item_b, "suspended_state.json")
    again = resume_batch(root, models=models, control=StopAt("plan", 1))
    second = read(item_b, "suspended_state.json") if os.path.exists(os.path.join(item_b, "suspended_state.json")) \
        else {}
    check(f"b paused again before plan on resume: a new checkpoint with the same state, its own digest "
          f"({statuses(again)})",
          again.interruption == {"reason": "manual_pause", "item_id": "b"}
          and second.get("body", {}).get("state") == first["body"]["state"]
          and second.get("sha256") not in (None, first["sha256"]))
    try:
        final = resume_batch(root, models=models)
    except InteractionRefused as exc:
        final = exc
    check(f"... resumable once more: the uninterrupted batch, every reply used once "
          f"({getattr(final, 'code', None) or getattr(final, 'status', None)})",
          getattr(final, "status", None) == "READY" and records(root, "bc-repause") == reference
          and b.unused(models) == {})


def cancel_after_pause_checks():
    """review finding 1: a cancel is terminal even when the batch already had a pending pause — it supersedes
    it, every unfinished item becomes CANCELLED, and neither resume entry point continues anything."""
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        from text2shacl.runtime.batch_runs import batch_items, execute_batch

        outcome = execute_batch(hitl.config(directory, "bcc"), models=hitl.models(2), cwd=directory)
        root = private_run(outcome.run_directory)
        items = {i["id"]: i for i in batch_items(root)}
        resume_batch_item(root, "i1", hitl.t.answer(items["i1"]["interaction_id"]), models=hitl.models(),
                          control=StopAt("plan", 1))
        cancelled = resume_batch_item(root, "i2", hitl.t.answer(items["i2"]["interaction_id"]), models=hitl.models(),
                                      control=StopAt("plan", 1, reason="cancel"))
        parent = read(root, "result.json")
        pending = read(root, "interruption.json") if os.path.exists(os.path.join(root, "interruption.json")) else {}
        check(f"a cancel after a pending pause supersedes it: the batch CANCELLED, its interruption the cancel, every "
              f"unfinished item CANCELLED, no checkpoint left to resume ({cancelled.status}, {parent['status']}, "
              f"{parent.get('interruption')}, {[i['status'] for i in parent['items']]})",
              cancelled.status == "CANCELLED" and parent["status"] == "CANCELLED"
              and (parent.get("interruption") or {}).get("reason") == "cancel" and pending.get("reason") == "cancel"
              and [i["status"] for i in parent["items"]] == ["CANCELLED", "CANCELLED"]
              and not os.path.exists(os.path.join(item_dir(root, "i1"), "suspended_state.json")))
        fresh = hitl.models()
        check("the cancelled batch is not resumed: resume_batch refused (run_cancelled), no model called",
              refused("run_cancelled", resume_batch, root, models=fresh) and hitl.calls(fresh) == 0
              and [i["status"] for i in read(root, "result.json")["items"]] == ["CANCELLED", "CANCELLED"])

    with tempfile.TemporaryDirectory() as directory:
        from text2shacl.runtime.batch_runs import batch_items, execute_batch

        outcome = execute_batch(hitl.config(directory, "bcd"), models=hitl.models(2), cwd=directory)
        root = private_run(outcome.run_directory)
        items = {i["id"]: i for i in batch_items(root)}
        # A parent that says CANCELLED is terminal whatever its interruption file says (defence in depth).
        parent = read(root, "result.json")
        parent["status"] = "CANCELLED"
        with open(os.path.join(root, "result.json"), "w", encoding="utf-8") as handle:
            json.dump(parent, handle)
        check("a parent whose status is CANCELLED is terminal for both entry points (run_cancelled)",
              refused("run_cancelled", resume_batch_item, root, "i1", hitl.t.answer(items["i1"]["interaction_id"]),
                      models=hitl.models())
              and refused("run_cancelled", resume_batch, root, models=hitl.models()))


def concurrent_interruption_checks():
    """review finding 2: an interruption written by a concurrent ``resume_batch_item`` while ``resume_batch``
    runs is never cleared by ``resume_batch``'s final rewrite: the parent, its pending file and the returned outcome
    agree, and a later ``resume_batch`` continues it."""
    import tempfile

    import text2shacl.runtime.batch_runs as BR

    with tempfile.TemporaryDirectory() as directory:
        outcome = BR.execute_batch(hitl.config(directory, "bce"), models=hitl.models(2), cwd=directory)
        root = private_run(outcome.run_directory)
        items = {i["id"]: i for i in BR.batch_items(root)}
        BR.resume_batch_item(root, "i1", hitl.t.answer(items["i1"]["interaction_id"]), models=hitl.models(),
                             control=StopAt("plan", 1))
        original = BR._run_items

        def racing(*args, **kwargs):  # the scheduling boundary: i2's answer is paused right after i1 finishes
            stopped = original(*args, **kwargs)
            BR.resume_batch_item(root, "i2", hitl.t.answer(items["i2"]["interaction_id"]), models=hitl.models(),
                                 control=StopAt("plan", 1))
            return stopped
        with patch.object(BR, "_run_items", racing):
            resumed = BR.resume_batch(root, models=hitl.models())
        parent = read(root, "result.json")
        pending = os.path.exists(os.path.join(root, "interruption.json"))
        check(f"a concurrent pause survives resume_batch's rewrite: i1 READY, i2 INTERRUPTED, the parent INTERRUPTED "
              f"with i2's interruption, its file pending, the outcome interrupted ({parent.get('interruption')}, "
              f"{resumed.interrupted})",
              [i["status"] for i in parent["items"]] == ["READY", "INTERRUPTED"] and parent["status"] == "INTERRUPTED"
              and parent.get("interruption") == {"reason": "manual_pause", "item_id": "i2"} and pending
              and resumed.interrupted and resumed.status == "INTERRUPTED")
        again = BR.resume_batch(root, models=hitl.models())
        parent = read(root, "result.json")
        check(f"a later resume_batch continues it: both READY, no interruption left ({again.status})",
              [i["status"] for i in parent["items"]] == ["READY", "READY"] and parent["status"] == "READY"
              and "interruption" not in parent and not os.path.exists(os.path.join(root, "interruption.json")))


def main():
    saved = {key: os.environ.get(key) for key in b.CREDENTIALS}
    os.environ.update({key: "" for key in saved})
    try:
        independent_checks()
        combined_checks()
        hitl_checks()
        repause_item_checks()
        cancel_after_pause_checks()
        concurrent_interruption_checks()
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
