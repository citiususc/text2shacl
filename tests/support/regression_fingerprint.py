"""evaluation (not production): a run's functional fingerprint and its model-work profile, kept apart.

``functional(run)`` digests everything a run produces as a product or a semantic decision — per component, so a diff
names what moved — and leaves out only what may legitimately change or what is not a product:

* the model-call log and refusals (the work profile, compared separately by ``work(run)``),
* the budget usage (it counts that work), the trace's wall-clock fields (``duration_ms``) and trace metadata,
* the optimization record may add (``optimization_events``).

Components: status, document bytes, links, LinkRevision log, targets (+ history), Context, groundings, plans / routes,
artifacts, validations, critiques, corrections, HITL drafts, integration, serialization, final validation, Assumptions
(+ history, materiality), Reviews, Review presentations, contributions, constraint outcomes, draft decisions, the
execution trace (semantic provenance included), and ``rest``: every other state and details field, so that nothing
escapes the comparison by not being named.

``work(run)``: the operations in order (``operation_id``, role, prompt version, attempts and their call kinds,
dispositions, result), the counters (``run_counters``) and the budget usage (model / Context calls and token
reporting; the scripted models report no tokens, so ``calls_reporting`` is 0 and no token figure exists).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

from rdflib import Graph
from rdflib.compare import to_canonical_graph

from text2shacl.inference.calls.lifecycle import operation_summaries, run_counters

WORK_DETAILS = ("model_call_log", "model_call_refusals", "trace", "optimization_events")
WORK_STATE = ("model_call_log", "model_call_refusals", "budget_usage", "optimization_events")
INPUT_STATE = ("ontology_graph", "request", "generation_result", "execution_trace")
COMPONENTS_STATE = {
    "links": ("ontology_linking_results", "ontology_linking_errors"),
    "link_revisions": ("link_revision_log",),
    "targets": ("ontology_target_selections", "ontology_target_selection_errors", "target_selection_history",
                "target_strategies_tried"),
    "context": ("ontology_contexts", "context_rounds", "context_final_attempts", "context_request_fingerprints"),
    "groundings": ("semantic_groundings", "constraint_grounding_inputs", "semantic_gaps", "semantic_clarifications"),
    "routes": ("constraint_plans", "route_history", "implementation_fallbacks"),
    "artifacts": ("core_artifacts", "sparql_artifacts", "direct_sparql_synthesis_results", "sparql_synthesis_results",
                  "artifact_versions"),
    "validations": ("constraint_validations",),
    "critiques": ("constraint_critiques",),
    "corrections": ("constraint_corrections", "recovery_attempts"),
    "hitl_drafts": ("hitl_drafts",),
    "integration": ("integration_result", "merge_result"),
    "serialization": ("serialization_result",),
    "final_validation": ("final_document_validation", "document_profile_validation", "merged_validation"),
    "assumptions": ("semantic_assumptions", "assumption_history", "assumption_counts", "assumption_materiality",
                    "material_assumption_ids"),
    "reviews_state": ("semantic_reviews",),
    "status_state": ("system_error", "constraint_execution_failures"),
}
COMPONENTS_DETAILS = {
    "reviews": ("reviews", "review_audit"),
    "review_presentations": ("review_presentations",),
    "contributions": ("contributions", "integration_report"),
    "constraint_outcomes": ("constraint_outcomes",),
    "draft_decisions": ("draft_decisions",),
}


def _canon(value: Any) -> Any:
    if isinstance(value, Graph):
        # blank-node labels are not identity: the canonical (isomorphism-invariant) relabelling
        return sorted(" ".join(t.n3() for t in triple) for triple in to_canonical_graph(value))
    if isinstance(value, dict):
        return {str(k): _canon(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canon(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return {"__class__": type(value).__name__, **{k: _canon(v) for k, v in vars(value).items()}}
    return value


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(_canon(value), sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _events(events):
    return [{k: v for k, v in e.items() if k != "duration_ms"} for e in events or ()]


def functional(run) -> Dict[str, Any]:
    result = getattr(run, "result", None)
    details = dict(getattr(result, "details", None) or {})
    state = dict(getattr(run, "state", None) or {})
    out = {"status": getattr(result, "status", None) if result is not None else None,
           "exception": type(run.exception).__name__ if getattr(run, "exception", None) else None,
           "document": hashlib.sha256(((getattr(result, "shape", None) or "") if result is not None else "")
                                      .encode("utf-8")).hexdigest()}
    named = set()
    for name, keys in COMPONENTS_STATE.items():
        out[name] = digest({k: state.get(k) for k in keys})
        named.update(keys)
    for name, keys in COMPONENTS_DETAILS.items():
        out[name] = digest({k: details.get(k) for k in keys})
    trace = details.get("execution_trace") or state.get("execution_trace") or {}
    out["execution_trace"] = digest(_events(trace.get("events") if isinstance(trace, dict) else trace))
    rest_state = {k: v for k, v in state.items() if k not in named and k not in WORK_STATE and k not in INPUT_STATE}
    rest_details = {k: v for k, v in details.items()
                    if k not in WORK_DETAILS and k != "execution_trace"
                    and not any(k in keys for keys in COMPONENTS_DETAILS.values())}
    out["rest"] = digest({"state": rest_state, "details": rest_details,
                          "result": {k: v for k, v in vars(result).items() if k not in ("details",)}
                          if result is not None else None})
    out["functional_fingerprint"] = digest(out)
    return out


def material(run) -> Dict[str, Any]:
    """The canonical material ``functional`` digests, per component, before hashing (documented: R02 compares it through
    tests/fixtures/authorized_deltas.normalize). The ``document`` component is the document text itself."""
    result = getattr(run, "result", None)
    details = dict(getattr(result, "details", None) or {})
    state = dict(getattr(run, "state", None) or {})
    out = {"status": getattr(result, "status", None) if result is not None else None,
           "exception": type(run.exception).__name__ if getattr(run, "exception", None) else None,
           "document": (getattr(result, "shape", None) or "") if result is not None else ""}
    named = set()
    for name, keys in COMPONENTS_STATE.items():
        out[name] = _canon({k: state.get(k) for k in keys})
        named.update(keys)
    for name, keys in COMPONENTS_DETAILS.items():
        out[name] = _canon({k: details.get(k) for k in keys})
    trace = details.get("execution_trace") or state.get("execution_trace") or {}
    out["execution_trace"] = _canon(_events(trace.get("events") if isinstance(trace, dict) else trace))
    rest_state = {k: v for k, v in state.items() if k not in named and k not in WORK_STATE and k not in INPUT_STATE}
    rest_details = {k: v for k, v in details.items()
                    if k not in WORK_DETAILS and k != "execution_trace"
                    and not any(k in keys for keys in COMPONENTS_DETAILS.values())}
    out["rest"] = _canon({"state": rest_state, "details": rest_details,
                          "result": {k: v for k, v in vars(result).items() if k not in ("details",)}
                          if result is not None else None})
    return out


def material_digest(value: Any) -> str:
    """sha256 of already-canonical material (tests/integration/workflows/redundancy_baseline_17_1.json uses it)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _records(run):
    details = (getattr(getattr(run, "result", None), "details", None) or {})
    state = getattr(run, "state", None) or {}
    return (list(details.get("model_call_log") or state.get("model_call_log") or []),
            list(details.get("model_call_refusals") or state.get("model_call_refusals") or []))


def work(run) -> Dict[str, Any]:
    log, refusals = _records(run)
    operations = [{"operation_id": s["operation_id"], "role": s["role"], "prompt_version": s["prompt_version"],
                   "attempts": s["attempts"], "call_kinds": s["call_kinds"], "dispositions": s["dispositions"],
                   "result": s["result"], "terminal": s["terminal"]} for s in operation_summaries(log, refusals)]
    state = getattr(run, "state", None) or {}
    return {"operations": operations, "counters": run_counters(log, refusals),
            "budget_usage": state.get("budget_usage")}


__all__ = ["COMPONENTS_DETAILS", "COMPONENTS_STATE", "digest", "functional", "material", "material_digest", "work"]
