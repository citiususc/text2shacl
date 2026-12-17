"""The behavioral projection of an E2E scenario run (test support): what provenance must NOT change — final status,
routes, grounding statuses, selected artifact digests, the model-call sequence, the final graph, Reviews, assumptions,
integration and contribution decisions, the event sequence — with every provenance field left out. Rescued
verbatim (``project`` only) from the retired the recorded baseline; its campaign driver and
size measurement are retired with that directory."""

from __future__ import annotations

import hashlib
import json
from tests.support.authorized_deltas import nominal_document

# Added provenance fields (left out of the behavioral projection; measured in ``size``).
STEP24_SELECTION_KEYS = ("artifact_digest", "corrected", "admitted_direct_feature")
STEP24_DETAIL_KEYS = ("constraint_outcomes", "draft_decisions", "model_call_log")


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def project(run, harness) -> dict:
    details = run.details or {}
    cids = [c["constraint_id"] for c in run.constraints()]
    contributions = []
    for c in details.get("contributions") or ():
        c = dict(c)
        c["selection"] = {k: v for k, v in (c.get("selection") or {}).items() if k not in STEP24_SELECTION_KEYS}
        contributions.append(c)
    entries = [{k: v for k, v in e.items() if k != "admitted_direct_feature"}
               for e in (details.get("integration_report") or {}).get("entries") or ()]
    drafts = [{k: v for k, v in d.items() if k != "trace"} for d in details.get("hitl_drafts") or ()]
    events = [{k: v for k, v in e.items() if k not in ("provenance", "duration_ms", "seq")}
              for e in (details.get("execution_trace") or {}).get("events") or ()
              if e["node"] != "resume_with_interaction"]
    state = run.state or {}
    document = nominal_document(run.result.shape or "") if run.result is not None else ""
    return {
        "status": run.status, "exception": type(run.exception).__name__ if run.exception else None,
        "snapshot": harness.snapshot(run) if run.result is not None else None,
        "calls": run.calls(), "retries": run.retries(), "call_labels": run.labels(),
        "routes": {cid: list(run.route(cid)) for cid in cids},
        "groundings": {cid: run.grounding_status(cid) for cid in cids},
        "reviews": _digest(details.get("reviews")), "review_count": len(details.get("reviews") or ()),
        "assumptions": _digest(state.get("semantic_assumptions")),
        "assumption_count": len(state.get("semantic_assumptions") or ()),
        "contributions": _digest(contributions), "entries": _digest(entries), "hitl_drafts": _digest(drafts),
        "events": _digest(events), "event_nodes": [e["node"] for e in events],
        "system_error": {k: (state.get("system_error") or {}).get(k) for k in ("node", "type", "constraint_id")},
        "document": hashlib.sha256(document.encode()).hexdigest(),
        "shape_bytes": len(document),
    }
