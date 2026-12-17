"""The HITL Draft Fallback receives the meaning the normal path already decided, and only then treats it as
authoritative — offline, the model scripted.

    python tests/integration/workflows/test_hitl_draft_meaning.py

* A constraint GROUNDED with a validated Semantic IR: the payload carries it as ``decided_meaning``; the prompt (/2)
  orders to implement exactly that meaning and never reinterpret the requirement.
* Without a decided meaning (any other grounding status, or none): ``decided_meaning`` is null; the prompt asks for a
  provisional reading with its uncertainty stated. The prompt never claims "there is no decided meaning" in general.
* Both remain drafts: the record's generation mode is HITL_DRAFT_FALLBACK, never approved.
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.workflow as s  # noqa: E402
from text2shacl.generation import hitl_draft_fallback as module  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def payload_of(model):
    for message in reversed(model.calls[-1] if model.calls else []):
        content = getattr(message, "content", None) or (message.get("content") if isinstance(message, dict) else None)
        if content and "decided_meaning" in content:
            return json.loads(content[content.index("{"):])
    return None


def draft_with(state, grounding_status):
    state = copy.deepcopy({k: v for k, v in state.items() if k not in ("ontology_graph", "ontology_terms")})
    for grounding in state.get("semantic_groundings") or []:
        if grounding_status is None:
            grounding["semantic_constraint"] = None
        else:
            grounding["status"] = grounding_status
    model = s.ScriptedModel({"status": "DRAFTED", "constraint_id": "C1", "select_query": "x", "used_iris": [],
                             "summary": "x", "uncertainties": []})
    agent = module.HitlDraftFallbackAgent(model)
    by_id = {key: {item["constraint_id"]: item for item in state.get(key) or []}
             for key in ("constraints", module.AUTHORITY_FIELD, "ontology_contexts", "semantic_groundings")}
    record = agent.draft("C1", by_id, state["request"], {"stage": "GENERATION", "reason_code": "backend", "detail": "x"})
    return record, payload_of(model)


def main():
    run = s.Run(s.CORE)
    run.go()
    state = run.state
    meaning = next(g for g in state["semantic_groundings"] if g["constraint_id"] == "C1")
    check("the fixture: C1 is GROUNDED with a Semantic IR", meaning["status"] == "GROUNDED"
          and meaning.get("semantic_constraint"))

    record, payload = draft_with(state, "GROUNDED")
    check("GROUNDED: the payload carries the decided meaning, exactly the validated IR",
          payload is not None and payload.get("decided_meaning") == json.loads(json.dumps(meaning["semantic_constraint"])))
    check("... and the record is still a draft for review (HITL_DRAFT_FALLBACK, never approved)",
          record["generation_mode"] == module.HITL_DRAFT_FALLBACK and not record.get("approved"))

    for status in ("NEEDS_CONTEXT", "UNSUPPORTED"):
        _, payload = draft_with(state, status)
        check(f"{status}: no decided meaning in the payload (null), even with an IR draft in the record",
              payload is not None and "decided_meaning" in payload and payload["decided_meaning"] is None)

    prompt = json.loads(module.HITL_DRAFT_PROMPT_FILE.read_text(encoding="utf-8"))["draft"][0]["content"]
    check("the prompt is version /2 and no longer claims in general that there is no decided meaning",
          module.HITL_DRAFT_PROMPT_VERSION == "hitl-draft-fallback-prompt/3" and "There is no decided meaning" not in prompt)
    check("the prompt makes a decided meaning authoritative (no reinterpretation) and a missing one provisional, with "
          "its uncertainty stated",
          "When decided_meaning is present, implement exactly that meaning" in prompt
          and "Never reinterpret the requirement differently" in prompt
          and "When decided_meaning is null, no meaning was decided: propose a provisional reading" in prompt)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
