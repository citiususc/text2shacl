"""A suspended item of an INDEPENDENT batch is a durable checkpoint, resumed in any later process like a single
run — offline, models scripted.

    python tests/integration/batches/test_batch_suspension.py

Two items both stop for a person (ambiguous focus). The batch persists each item's state and request, the batch's
configuration and a parent that lists the items SUSPENDED. A "restarted process" (fresh models, nothing in memory)
then reads the parent, answers one item, then the other: each item's state is consumed once (a repeated, a stale or a
concurrent answer is refused, and a refused answer consumes nothing); the parent is updated item by item; the other
item is untouched. The minimal persistence level keeps the checkpoints; a combined batch is refused.
"""
from tests.support.private_run import private_run
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_interaction_resume as t  # noqa: E402
from tests.support.target_selection import none  # noqa: E402
from text2shacl.config import parse_run_config  # noqa: E402
from text2shacl.runtime.batch_runs import batch_items, execute_batch, resume_batch_item  # noqa: E402
from text2shacl.runtime.human_interaction import InteractionRefused  # noqa: E402

CHECKS = []
routing = t.routing


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def refused(code, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except InteractionRefused as exc:
        return exc.code == code or print(f"     refused with {exc.code}: {exc}")
    return print("     not refused") or False


def models(items=1):
    built = routing.models_for(t.TWO_CLASSES, selector=[none("ambiguous_focus")] * items)
    built["decomposer"].replies = built["decomposer"].replies * items
    built["grounder"].replies = [t.AUTHOR_GROUNDING("C1")] * items
    return built


def calls(built):
    return sum(len(m.calls) for m in built.values())


def config(directory, name, mode="independent", tracing="OFF"):
    with open(os.path.join(directory, f"{name}.jsonl"), "w", encoding="utf-8") as handle:
        for item in ("i1", "i2"):
            handle.write(json.dumps({"id": item, "constraint": routing.TWO_TEXT}) + "\n")
    return parse_run_config({"input": {"batch": True, "batch_mode": mode, "constraints_file": f"{name}.jsonl",
                                       "ontology": t.s.ONTOLOGY},
                             "inference": {"backend": "databricks", "model": "gpt-oss-120b"},
                             "system": {"interaction_mode": "hitl"}, "tracing": {"mode": tracing},
                             "output": {"run_id": name, "output_dir": os.path.join(directory, "runs", name)}}, base_dir=directory)


def read(*path):
    with open(os.path.join(*path), encoding="utf-8") as handle:
        return json.load(handle)


def main():
    with tempfile.TemporaryDirectory() as directory:
        outcome = execute_batch(config(directory, "b-hitl"), models=models(2), cwd=directory)
        root = private_run(outcome.run_directory)
        items = {i["id"]: i for i in batch_items(root)}
        dirs = {i: os.path.join(root, "items", items[i]["safe_id"]) for i in items}
        check("both items wait: the batch is SUSPENDED (exit 3), each with its interaction id",
              outcome.exit_code == 3 and [i["status"] for i in items.values()] == ["SUSPENDED", "SUSPENDED"]
              and all(i.get("interaction_id") for i in items.values()))
        check("durable per-item checkpoint at the minimal level (tracing OFF): state + request; the batch's config",
              all(os.path.isfile(os.path.join(d, f)) for d in dirs.values()
                  for f in ("suspended_state.json", "interaction_request.json"))
              and os.path.isfile(os.path.join(root, "run_config.json"))
              and read(root, "manifest.json").get("execution_phase") == "SUSPENDED")

        # -- a restarted process: nothing in memory, fresh models --------------------------------------------------
        first_id, second_id = items["i1"]["interaction_id"], items["i2"]["interaction_id"]
        fresh = models()
        check("a refused answer (unknown option) consumes nothing and calls no model",
              refused("unknown_option", resume_batch_item, root, "i1", {**t.answer(first_id), "option_id": "H99"},
                      models=fresh) and calls(fresh) == 0
              and not [f for f in os.listdir(dirs["i1"]) if f.startswith("consumed-")])
        check("a stale answer (the other item's question) is refused",
              refused("interaction_mismatch", resume_batch_item, root, "i1", t.answer(second_id), models=fresh))
        done = resume_batch_item(root, "i1", t.answer(first_id), models=fresh)
        parent = read(root, "result.json")
        check("i1 answered: READY with its own result files; its consumed checkpoint archived",
              done.status == "READY" and os.path.isfile(os.path.join(dirs["i1"], "shapes.ttl"))
              and os.path.isfile(os.path.join(dirs["i1"], "suspended_state.json.1"))
              and not os.path.exists(os.path.join(dirs["i1"], "suspended_state.json")))
        check("the parent: i1 READY, i2 still SUSPENDED (untouched), the batch still SUSPENDED (no verdict)",
              [i["status"] for i in parent["items"]] == ["READY", "SUSPENDED"] and parent["status"] == "SUSPENDED"
              and read(root, "summary.json").get("suspended") == 1
              and os.path.isfile(os.path.join(dirs["i2"], "suspended_state.json")))
        made = calls(fresh)
        check("the same answer again: refused, no model call (the item no longer waits)",
              refused("no_pending_interaction", resume_batch_item, root, "i1", t.answer(first_id), models=fresh)
              and calls(fresh) == made)
        state = read(dirs["i2"], "suspended_state.json")
        marker = os.path.join(dirs["i2"], f"consumed-{state['sha256']}.json")
        with open(marker, "x", encoding="utf-8") as handle:  # another process consumed it first
            handle.write("{}")
        check("a concurrent resume (the state's marker already taken): refused, nothing run",
              refused("interaction_consumed", resume_batch_item, root, "i2", t.answer(second_id), models=models())
              and read(root, "result.json")["items"][1]["status"] == "SUSPENDED")
        os.remove(marker)
        second = models()
        done = resume_batch_item(root, "i2", t.answer(second_id), models=second)
        parent = read(root, "result.json")
        check("i2 answered: the batch READY and valid, manifest without a suspended phase, no item left waiting",
              done.status == "READY" and parent["status"] == "READY" and parent["valid"]
              and read(root, "manifest.json").get("result_status") == "READY"
              and "execution_phase" not in read(root, "manifest.json")
              and "suspended" not in read(root, "summary.json") and parent["missing_items"] == [])
        check("the unknown item and a finished batch's item are refused",
              refused("unknown_item", resume_batch_item, root, "i9", t.answer(second_id))
              and refused("no_pending_interaction", resume_batch_item, root, "i2", t.answer(second_id)))

        combined = os.path.join(directory, "fake-combined")
        os.makedirs(combined)
        # A legacy continuity fixture carries the identity required by the resolver.
        from text2shacl.runtime.run_state import _encode
        for name, value in (("run_config.json", _encode(config(directory, "legacy-combined", mode="combined"))),
                            ("resolved_config.json", {"run_id": "legacy-combined"}),
                            ("manifest.json", {"run_id": "legacy-combined", "started_at": "2026-01-01T00:00:00Z"}),
                            ("batch_request.json", {})):
            with open(os.path.join(combined, name), "w") as handle:
                json.dump(value, handle)
        with open(os.path.join(combined, "result.json"), "w", encoding="utf-8") as handle:
            json.dump({"batch": True, "combined": True, "items": []}, handle)
        check("a combined batch is refused (HITL is not extended to it)",
              refused("not_an_independent_batch", resume_batch_item, combined, "i1", t.answer(first_id)))
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
