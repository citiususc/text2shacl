"""Durable HITL state and run directories, with scripted models only."""
from tests.support.private_run import private_run
import contextlib
import copy
import io
import json
import os
import sys
import tempfile
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.integration.workflows.test_interaction_resume as t  # noqa: E402
import tests.integration.workflows.test_review_sensitivity as review  # noqa: E402
from rdflib import Graph  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from text2shacl import cli
from text2shacl.runtime import runs# noqa: E402
from text2shacl.runtime.human_interaction import InteractionRefused  # noqa: E402
from text2shacl.runtime.run_state import (  # noqa: E402
    _decode, _digest, _encode, restore_suspended_state, suspended_state_record,
)

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def refusal(code, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except InteractionRefused as exc:
        return exc.code == code
    return False


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if k not in ("duration_ms", "trace_id", "elapsed_ms")}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def equal(left, right):
    if isinstance(left, Graph):
        return isinstance(right, Graph) and isomorphic(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(v, right[k]) for k, v in left.items())
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right


def roundtrips(directory):
    for label, build, action, option in (("decision", t.suspended_on_two, "select", "H1"),
                                           ("checkpoint", review.mention_hitl, "confirm", None)):
        original, fresh = build(), build()
        check(label + ": a fresh system object", original.system is not fresh.system)
        original.state["future_json_key"] = {"nested": [1, None, "text"]}
        record = suspended_state_record(original.state, system=original.system)
        path = os.path.join(directory, label + ".json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        with open(path, encoding="utf-8") as handle:
            restored = restore_suspended_state(json.load(handle), system=fresh.system)
        check(label + ": all fields survive disk including future JSON keys and isomorphic graphs",
              equal(original.state, restored))
        # The current orchestrator refuses unknown schema fields on resume. Persistence
        # carries future JSON fields without imposing the current schema itself.
        del original.state["future_json_key"]
        del restored["future_json_key"]
        response = t.answer(original.state["pending_interaction"]["request"]["interaction_id"], action, option)
        before = t.spent(fresh)
        for code, bad in (("incompatible_state", {**record, "format": "other"}),
                          ("state_integrity", {**record, "body": {**record["body"], "ontology_sha256": "bad"}})):
            check(label + ": refuses " + code, refusal(code, restore_suspended_state, bad, system=fresh.system))
        sensitivity = fresh.system.review_sensitivity
        fresh.system.review_sensitivity = 0.25
        check(label + ": refuses changed sensitivity", refusal("configuration_mismatch", restore_suspended_state,
                                                               record, system=fresh.system))
        fresh.system.review_sensitivity = sensitivity
        fresh.system.interaction_mode = "automatic"
        check(label + ": refuses changed mode", refusal("configuration_mismatch", restore_suspended_state,
                                                        record, system=fresh.system))
        fresh.system.interaction_mode = "hitl"
        check(label + ": refusals and restore call no models", t.spent(fresh) == before)
        a, _ = original.system.resume_with_interaction(original.state, response)
        b, final = fresh.system.resume_with_interaction(restored, response)
        check(label + ": restart has identical status, document bytes and details",
              a.status == b.status and a.shape.encode() == b.shape.encode() and clean(a.details) == clean(b.details))
        check(label + ": non-suspended state refused", refusal("incompatible_state", suspended_state_record,
                                                               final, system=fresh.system))
        try:
            suspended_state_record({**original.state, "unsupported": object()}, system=original.system)
            failed = False
        except TypeError:
            failed = True
        check(label + ": unsupported value fails loudly", failed)


def run_directory_checks(directory):
    routing = t.routing
    config = routing.document_for(routing.TWO_TEXT, "persist-cli", system={"interaction_mode": "hitl"})
    models = routing.models_for(t.TWO_CLASSES, selector=[t.none("ambiguous_focus")])
    models["grounder"].replies += [t.AUTHOR_GROUNDING("C1")]
    outcome = runs.execute_run(config, models=models, cwd=directory)
    check("execute_run persists suspended record, exit 3", outcome.exit_code == 3 and
          os.path.isfile(os.path.join(private_run(outcome.run_directory), "suspended_state.json")))
    answer = t.answer(outcome.interaction["interaction_id"])
    bad = {**answer, "option_id": "H99"}
    check("bad answer does not consume persisted state", refusal("unknown_option", runs.resume_run,
          private_run(outcome.run_directory), bad, models=models))
    answer_path = os.path.join(directory, "answer.json")
    with open(answer_path, "w", encoding="utf-8") as handle:
        json.dump(answer, handle)
    real_resume = runs.resume_run
    with patch.object(runs, "resume_run", side_effect=lambda d, r: real_resume(d, r, models=models)):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = cli.resume_main([private_run(outcome.run_directory), "--answer", answer_path])
    check("CLI resume prints same summary and returns READY exit 0", code == 0 and "Status:  READY" in output.getvalue())
    check("finished run writes result, shapes and manifest", all(os.path.isfile(os.path.join(private_run(outcome.run_directory), f))
          for f in ("result.json", "shapes.ttl", "manifest.json")))
    made = sum(len(m.calls) for m in models.values())
    check("duplicate answer refused with no model call", refusal("interaction_consumed", runs.resume_run,
          private_run(outcome.run_directory), answer, models=models) and made == sum(len(m.calls) for m in models.values()))


def repeated(directory):
    run = t.execute(t.TWO_CLASSES, t.OTHER, selector=[t.none("ambiguous_focus"), t.none("not_mentioned")],
                    grounder=[t.AUTHOR_GROUNDING("C1"), t.PAGES_GROUNDING("C2")])
    record = suspended_state_record(run.state, system=run.system)
    state = restore_suspended_state(json.loads(json.dumps(record)), system=run.system)
    result, state = run.system.resume_with_interaction(state, t.answer())
    check("resumed state suspends on a new question", result is None and
          state["pending_interaction"]["request"]["interaction_id"] == "HI:run-fixed:2")
    record = suspended_state_record(state, system=run.system)
    state = restore_suspended_state(json.loads(json.dumps(record)), system=run.system)
    result, _ = run.system.resume_with_interaction(state, t.answer("HI:run-fixed:2"))
    check("second persisted question can itself resume", result.status == "READY")

    # Exercise the run-directory history path with production execute_run models.
    routing = t.routing
    text = routing.TWO_TEXT + " " + routing.OTHER_TEXT
    config = routing.document_for(text, "persist-twice", system={"interaction_mode": "hitl"})
    models = routing.models_for(t.TWO_CLASSES, t.OTHER,
                                selector=[t.none("ambiguous_focus"), t.none("not_mentioned")])
    models["grounder"].replies = [t.AUTHOR_GROUNDING("C1"), t.PAGES_GROUNDING("C2")]
    outcome = runs.execute_run(config, models=models, cwd=directory)
    first = outcome.interaction["interaction_id"]
    outcome = runs.resume_run(private_run(outcome.run_directory), t.answer(first), models=models)
    check("run directory suspends again and preserves numbered request/state", outcome.exit_code == 3 and
          all(os.path.isfile(os.path.join(private_run(outcome.run_directory), f + ".1")) for f in
              ("interaction_request.json", "suspended_state.json")))
    check("old response cannot answer the new pending question", refusal("interaction_not_pending", runs.resume_run,
          private_run(outcome.run_directory), t.answer(first), models=models))
    outcome = runs.resume_run(private_run(outcome.run_directory), t.answer(outcome.interaction["interaction_id"]), models=models)
    check("run directory second question finishes", outcome.exit_code == 0)


def main():
    with tempfile.TemporaryDirectory(prefix="text2shacl-persistence-") as directory:
        roundtrips(directory)
        run_directory_checks(directory)
        repeated(directory)
    check("codec supports nested request types", _decode(_encode(t.suspended_on_two().state["request"])) ==
          t.suspended_on_two().state["request"])
    # A valid digest cannot make a finished state eligible for restoration.
    run = t.suspended_on_two()
    record = suspended_state_record(run.state, system=run.system)
    invalid = copy.deepcopy(record)
    state = _decode(invalid["body"]["state"])
    state["pending_interaction"] = None
    invalid["body"]["state"] = _encode(state)
    invalid["sha256"] = _digest(invalid["body"])
    check("finished body refused even with valid integrity", refusal("incompatible_state", restore_suspended_state,
          invalid, system=run.system))
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
