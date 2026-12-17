"""Run records: one persistence mechanism, three observability levels, one owner per datum.

Offline, no model: ``text2shacl.runtime.persistence`` writes a synthetic generation's records and reads them back.
"""
from tests.support.paths import ROOT as TEST_ROOT

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = TEST_ROOT

from text2shacl.runtime.persistence import records as R  # noqa: E402
from text2shacl.runtime.persistence import phases as P  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append((name, bool(condition)))
    print(("ok   " if condition else "FAIL ") + name)


def raises(exc, fn):
    try:
        fn()
    except exc as error:
        return str(error) or True
    return False


BODY = "@prefix sh: <http://www.w3.org/ns/shacl#> .\n<urn:s> a sh:NodeShape .\n"
QUERY = "SELECT $this WHERE {\n  $this <urn:p> ?v .\n}\n"
LONG_IRI = "urn:text2shacl:generated-shapes:" + "x" * 80
STATE = {
    "constraints": [{"constraint_id": "C1", "text": "Every x must have a p."}],
    "semantic_groundings": {"C1": {"status": "GROUNDED"}},
    "core_artifacts": {"C1": {"turtle": BODY, "shape": LONG_IRI}},
    "direct_sparql_synthesis_results": {"C2": {"query": QUERY}},
    "integration_result": {"status": "INTEGRATED"},
    "ontology_graph": object(),  # never persisted
    "ontology_terms": {"huge": True},
}
DETAILS = {
    "system": "full", "status": "REVIEW_REQUIRED", "review_required": True, "artifact_valid": True,
    "document_complete": True, "review_reasons": [{"code": "ASSUMPTION"}],
    "contributions": [{"constraint_id": "C1", "status": "APPROVED", "included": True}],
    "reviews": [{"issue_key": "k1", "kind": "ASSUMPTION"}], "uncertainty_policy": {"policy_version": "x"},
    "review_presentations": [{"issue_key": "k1", "text": "t"}],
    "trace": {"level": "SUMMARY", "run_id": "r1"},
    "completion": {"outcome": "COMPLETE"},
    "recovery": {"max_retries": 2, "attempts": []}, "generation_guidance": {"g": 1},
    "integration_report": {"entries": []}, "final_validation": {"conforms": True}, "review_audit": {"n": 1},
    "model_call_log": [{"seq": 1, "role": "decomposer", "disposition": "RESPONSE_ACCEPTED"}],
    "model_call_refusals": [{"seq": 2, "role": "grounder", "reason": "budget"}],
    "execution_trace": {"run_id": "r1", "events": [{"seq": 1, "node": "decompose", "outcome": "1 constraints",
                                                     "provenance": {"decision": "x"}}]},
    "phase_records": P.phase_records(STATE),
}


def write_recorder_trace(directory):
    """What the trace recorder writes when it runs (SUMMARY/FULL): its step events."""
    trace = Path(directory) / "trace"
    trace.mkdir(parents=True, exist_ok=True)
    rows = [{"record": "run", "run_id": "r1"},
            {"record": "step", "step_id": "S000001", "technical_node": "decompose",
             "decision_provenance": {"decision": "x"}},
            {"record": "end", "status": "completed"}]
    (trace / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def write(level, shape=BODY, details=DETAILS, recorder=True):
    directory = tempfile.mkdtemp(prefix=f"t2s-records-{level}-")
    if recorder and level != "minimal":
        write_recorder_trace(directory)
    record = R.write_case_records(directory, level=level, request={"id": "case-1", "request": {"constraint": "x"}},
                                  result={"id": "case-1", "status": details.get("status")}, shape=shape,
                                  details=details)
    return Path(directory), record


def full_workflow_details_keys():
    """The details keys of a real (fake-model) full-workflow run, and of one stopped by a configuration error."""
    from tests.support.workflow import CORE, Run
    keys = set(Run(CORE).go().details)
    run = Run(CORE, ontology="this is @@ not RDF", options={})
    run.go()
    return keys | set(run.details)


def every_key():
    return [*P.UNDERSTANDING_STATE_KEYS, *P.GENERATION_STATE_KEYS, *P.COMPOSITION_STATE_KEYS, *P.UNPHASED_STATE_KEYS]


def main():
    expected = {k: v for k, v in DETAILS.items() if k != "phase_records"}

    # -- levels ---------------------------------------------------------------------------------------------
    minimal, record = write("minimal")
    files = set(R.iter_case_files(str(minimal)))
    check(f"minimal: request, shape and result only ({sorted(files)})",
          files == {"request.json", "shapes.ttl", "result.json"} and record["records"] == {})
    back = R.load_case_details(str(minimal))
    check("minimal keeps status, verdicts, contributions, Reviews/Assumptions and the trace reference",
          all(back[k] == DETAILS[k] for k in ("status", "review_required", "contributions", "reviews",
                                               "uncertainty_policy", "review_presentations", "trace")))
    check("minimal: a key the level did not persist is absent, never an empty stand-in",
          not {"completion", "integration_report", "model_call_log", "execution_trace"} & set(back))

    standard, record = write("standard")
    files = set(R.iter_case_files(str(standard)))
    check("standard adds the three phase records, the call log, the execution trace and the recorder's events",
          {"understanding.json", "generation.json", "composition.json", "trace/model_calls.jsonl",
           "trace/execution_trace.jsonl", "trace/events.jsonl"} <= files and not any(f.startswith("trace/artifacts/") for f in files))
    check("standard: details are rebuilt exactly from the files (no loss, no double count)",
          R.load_case_details(str(standard)) == expected)
    generation = json.loads((standard / "generation.json").read_text())
    body_ref = generation["core_artifacts"]["C1"]["turtle"]
    check("standard: an intermediate SHACL body is kept by digest and size, never inline",
          set(body_ref) == {"sha256", "bytes"} and BODY not in (standard / "generation.json").read_text()
          and QUERY not in (standard / "generation.json").read_text())
    check("a long one-line IRI named 'shape' is not mistaken for a body",
          generation["core_artifacts"]["C1"]["shape"] == LONG_IRI)
    phases = R.load_phase_records(str(standard))
    check("phase records: each state key in its phase file; inputs and caches never persisted",
          set(phases["understanding"]) == {"constraints", "semantic_groundings"}
          and set(phases["generation"]) == {"core_artifacts", "direct_sparql_synthesis_results"}
          and set(phases["composition"]) == {"integration_result"}
          and "ontology_terms" not in json.dumps(phases))

    full, record = write("full")
    files = set(R.iter_case_files(str(full)))
    artifacts = sorted(f for f in files if f.startswith("trace/artifacts/"))
    check(f"full adds each intermediate body once, content-addressed ({len(artifacts)} files)",
          len(artifacts) == 2 and any(a.endswith(".ttl") for a in artifacts)
          and any(a.endswith(".rq") for a in artifacts))
    path = R.artifact_path(str(full / "trace"), body_ref["sha256"])
    check("full: the digest in the phase record resolves to the body's file, byte for byte",
          path is not None and Path(path).read_text() == BODY)
    check("full: details are rebuilt exactly", R.load_case_details(str(full)) == expected)
    existing = full / "trace" / "artifacts" / f"{body_ref['sha256']}.turtle-from-recorder"
    os.replace(path, existing)
    R.write_case_records(str(full), level="full", request={}, result={"id": "case-1"}, shape=BODY, details=DETAILS)
    check("full: a body the recorder already keeps under its digest is not written twice",
          sum(1 for f in R.iter_case_files(str(full)) if body_ref["sha256"] in f) == 1)

    # -- result.json ------------------------------------------------------------------------------------------
    result = json.loads((standard / "result.json").read_text())
    check("result.json records format, level, the shape by path/hash/size and which records exist",
          result["format"] == R.PERSISTENCE_FORMAT and result["level"] == "standard"
          and result["shape"]["path"] == "shapes.ttl" and result["shape"]["bytes"] == len(BODY.encode())
          and set(result["records"]) == {"understanding", "generation", "composition", "model_calls",
                                         "execution_trace", "events"})
    failed, record = write("standard", shape=None, details={"status": "FAILED", "system_error": {"type": "X"}},
                           recorder=False)
    check("no document: no shapes.ttl, shape null, the error kept",
          not (failed / "shapes.ttl").exists() and record["shape"] is None
          and R.load_case_details(str(failed)) == {"status": "FAILED", "system_error": {"type": "X"}})
    calls = [json.loads(line) for line in (standard / "trace" / "model_calls.jsonl").read_text().splitlines()]
    check("model_calls.jsonl: one record per logical call and per refusal, typed",
          [c["record_type"] for c in calls] == ["call", "refusal"] and [c["seq"] for c in calls] == [1, 2])

    # -- ownership ---------------------------------------------------------------------------------------------
    other, _ = write("standard", details={**DETAILS, "new_key": {"a": 1}})
    check("a details key without an explicit owner (another workflow's) stays in result.json, rebuilt exactly",
          json.loads((other / "result.json").read_text())["details"]["new_key"] == {"a": 1}
          and R.load_case_details(str(other))["new_key"] == {"a": 1})
    keys = full_workflow_details_keys()
    check(f"every details key of a real full-workflow run has an explicit owner ({len(keys)} keys; "
          f"unowned: {sorted(k for k in keys if k not in R.OWNERS)})", keys and all(k in R.OWNERS for k in keys))
    clash = {**DETAILS, "phase_records": {"generation": {"recovery": {}}}}
    check("a datum with two sources (details and the state projection) is refused",
          raises(R.PersistenceError, lambda: write("standard", details=clash)))
    check("an unknown level is refused", raises(R.PersistenceError, lambda: R.check_level("verbose")))
    listed = (set(P.UNDERSTANDING_STATE_KEYS) | set(P.GENERATION_STATE_KEYS) | set(P.COMPOSITION_STATE_KEYS))
    check("the phase projection never re-persists a details-owned record",
          not listed & {k for k, owner in R.OWNERS.items()})
    from text2shacl.workflows.full.system_state import FullWorkflowState
    state_keys = set(FullWorkflowState.__annotations__)
    check(f"the classification covers exactly the workflow state's keys "
          f"(missing {sorted(state_keys - set(every_key()))}, stale {sorted(set(every_key()) - state_keys)})",
          set(every_key()) == state_keys)
    check("the execution trace is rebuilt from its own file, not from the recorder's events (exact without them)",
          R.load_case_details(str(write("standard", recorder=False)[0]))["execution_trace"]
          == DETAILS["execution_trace"])
    sizes = [len(P.UNDERSTANDING_STATE_KEYS), len(P.GENERATION_STATE_KEYS), len(P.COMPOSITION_STATE_KEYS),
             len(P.UNPHASED_STATE_KEYS)]
    every = [*P.UNDERSTANDING_STATE_KEYS, *P.GENERATION_STATE_KEYS, *P.COMPOSITION_STATE_KEYS,
             *P.UNPHASED_STATE_KEYS]
    check(f"every state key is classified exactly once ({sizes})", len(every) == len(set(every)))

    # -- result.json last; JSONL robustness ---------------------------------------------------------------------
    order = []
    original = R.write_json_atomic

    def spy(path, value):
        order.append(os.path.basename(path))
        return original(path, value)

    R.write_json_atomic = spy
    try:
        write("standard")
    finally:
        R.write_json_atomic = original
    check(f"result.json is written last ({order})", order[-1] == "result.json" and order.count("result.json") == 1)
    log = Path(tempfile.mkdtemp()) / "events.jsonl"
    R.append_jsonl(str(log), {"n": 1})
    R.append_jsonl(str(log), {"n": 2})
    with open(log, "ab") as handle:
        handle.write(b'{"n": 3, "trunc')
    records, partial = R.read_jsonl(str(log))
    check("an interrupted append loses only its own record; the fragment is reported, earlier records kept",
          records == [{"n": 1}, {"n": 2}] and partial == '{"n": 3, "trunc')
    log.write_bytes(b'{"n": 1}\nnot json\n{"n": 3}\n')
    check("a malformed line before the end is corruption and raises",
          raises(R.PersistenceError, lambda: R.read_jsonl(str(log))))
    tmp = Path(tempfile.mkdtemp())
    R.write_case_records(str(tmp), level="minimal", request={"c": "café"}, result={}, shape=None,
                         details={"status": "READY"})
    check("request.json is indented UTF-8 with non-ASCII characters kept",
          "café" in (tmp / "request.json").read_text(encoding="utf-8")
          and (tmp / "request.json").read_text(encoding="utf-8").startswith("{\n"))

    failed_checks = [name for name, ok in CHECKS if not ok]
    if failed_checks:
        print(f"{len(failed_checks)} of {len(CHECKS)} checks FAILED")
        return 1
    print(f"{len(CHECKS)} checks, all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
