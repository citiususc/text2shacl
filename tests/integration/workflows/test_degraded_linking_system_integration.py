"""Simulated integration of the recorded dcat-13 failure path, forced through the WHOLE system.

The recorded run failed because the Linker asked Ontology Context for a field it was not offered (``entity_types``)
and the degraded recovery that followed raised (the recovery regression covered here). A later re-run of dcat-13 did not reproduce the
invalid reply, so the path was not exercised end to end. Here a scripted Linker replays that reply inside a full
``FullWorkflow`` run (productive linking runner from the run configuration, real catalog, real
context service; fake chat models only, no provider):

- S1 the LK-ROBUST repair is invalid again → the constraint's linking fails → the system recovers with the degraded
  (exact-label) linking result (DL-FIX path), records why, and the run is not aborted;
- S2 the repair is a valid decision → no degraded recovery at all;
- S3 control: a valid first reply → no repair call, no degraded recovery.

    python tests/integration/workflows/test_degraded_linking_system_integration.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.workflow as scenarios  # noqa: E402
import tests.unit.understanding.test_ontology_linker_config as config_suite  # noqa: E402
from tests.unit.understanding.test_ontology_linker_node import ExactPicker  # noqa: E402

CHECKS = []
INVALID = {"request_type": "describe_entities", "candidate_refs": ["K1"], "fields": ["labels", "entity_types"],
           "purpose": "Need to see the entity types of the candidate."}  # the shape of the recorded dcat-13 C4 reply
REPAIR_MARK = "is not a valid context request"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(("ok   " if condition else "FAIL ") + name)


class InvalidContextLinker(ExactPicker):
    """The 'author' mention's first context-offered reply is the invalid request; its repair is ``repair``
    ('invalid': the same request again; 'decide': the exact-picker decision); every other call is the ExactPicker's."""

    def __init__(self, repair):
        super().__init__()
        self.repair, self.target_calls = repair, []

    @staticmethod
    def _input(messages):
        content = next(m["content"] for m in messages if m["role"] == "user")
        return json.loads(content[content.rindex("INPUT\n") + len("INPUT\n"):])

    def invoke(self, messages):
        data = self._input(messages)
        is_target = data["mention"]["text"] == "author" and "context" not in data and not data.get("revision")
        if is_target and messages[-1]["role"] == "user" and REPAIR_MARK in messages[-1]["content"]:
            self.calls.append(messages)
            self.target_calls.append("repair")
            if self.repair == "invalid":
                return json.dumps(INVALID)
            return ExactPicker.invoke(self, [messages[0], messages[1]])
        if is_target and messages[1]["content"].startswith("CONTEXT OPERATIONS") and self.repair != "none" \
                and not self.target_calls:
            self.calls.append(messages)
            self.target_calls.append("initial")
            return json.dumps(INVALID)
        return super().invoke(messages)


def run_with(repair):
    linker = InvalidContextLinker(repair)
    run = config_suite.configured_run(config_suite.LEXICAL, scenarios.CORE,
                                      models=config_suite.linker_models(linker=linker))
    return run, linker


def degraded(run):
    return [a for a in run.state.get("semantic_assumptions") or []
            if (a.get("basis") or {}).get("origin") == "LINKER_DEGRADED_TERM" or "runner_failure" in json.dumps(a.get("basis"))]


def main():
    run, linker = run_with("invalid")
    assumptions = degraded(run)
    basis = json.dumps([a.get("basis") for a in assumptions])
    check("S1 the invalid request and its one repair were both sent (2 calls, never a third)",
          linker.target_calls == ["initial", "repair"])
    check("S1 the run is not aborted: no system error, a result was produced",
          run.state.get("system_error") is None and run.result is not None)
    check("S1 the constraint was recovered by the degraded linking (DL-FIX path), its cause recorded",
          bool(assumptions) and all((a.get("basis") or {}).get("origin") == "LINKER_DEGRADED_TERM" for a in assumptions)
          and "runner_failure" in basis)
    check("S1 no linking error is left for the constraint (the degraded result replaced it)",
          not (run.state.get("ontology_linking_errors") or []))
    results = run.state.get("ontology_linking_results") or []
    check("S1 the degraded result links the exact-label terms (Book, author)",
          any({link.get("uri") for link in r.get("links", [])} >= {scenarios.BOOK, scenarios.AUTHOR} for r in results))

    run, linker = run_with("decide")
    check("S2 a valid repair: 2 calls for the mention, no degraded recovery, no system error",
          linker.target_calls == ["initial", "repair"] and not degraded(run) and run.state.get("system_error") is None)
    results = run.state.get("ontology_linking_results") or []
    check("S2 the repaired decision is the model's (author linked by model_selection)",
          any(d.get("decided_by", {}).get("method") == "model_selection" and d.get("uri") == scenarios.AUTHOR
              for r in results for d in r.get("decisions", [])))

    run, linker = run_with("none")
    check("S3 control: a valid first reply → no repair call, no degraded recovery",
          linker.target_calls == [] and not degraded(run) and run.state.get("system_error") is None)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
