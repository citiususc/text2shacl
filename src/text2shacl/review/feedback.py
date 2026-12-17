"""Human feedback from the final review checkpoint, recorded for later calibration.

A person's answer to a checkpoint question is not ground truth:
- **CONFIRM** means the person ACCEPTED Text2SHACL's interpretation, not that it is correct.
- **CORRECT** gives a human-proposed alternative. It is not proof that the original was wrong, and it is not verified
  ground truth either.
- **I DON'T KNOW** (DELEGATED) carries no correctness information at all.

So a record keeps these facts apart:
- user acceptance;
- user correction;
- automated validation of what the correction produced;
- independent verification and agreement with a reference, which nothing in a run provides, so they are always null;
- ``correctness``, which is always UNKNOWN here. Only a later adjudication outside the run may set it.

Decision-time features come from the question's binding. They are the policy's assessment captured WHEN THE QUESTION
WAS ASKED (``decision_time``), so nothing learned from the answer can leak into them.

Data handling:
- The record holds references, not the user's text: a sha256 of the constraint text, IRIs, mention ids, and the
  ontology's digest.
- It lives in the run's internal ``details.review_feedback``, never in the Turtle.
- Nothing is sent anywhere: exporting is the explicit ``evaluation/feedback`` tooling.
- Deterministic: no wall-clock time. The run directory's manifest gives when, and the exporter adds it.
"""
from __future__ import annotations

import copy
import hashlib
from typing import Any, Dict, List, Mapping, Optional

FEEDBACK_SCHEMA = "text2shacl-review-feedback/1"
RESPONSES = ("CONFIRMED", "CORRECTED", "DELEGATED")
# What a record may be used for. It is never "correct" or "incorrect" by itself.
SIGNALS = {"CONFIRMED": "ACCEPTANCE_SIGNAL", "CORRECTED": "CORRECTION_SIGNAL", "DELEGATED": "NONE"}
# The decision-time policy fields a binding captures: all known before the answer.
DECISION_TIME_FIELDS = ("policy_version", "review_sensitivity", "threshold", "assumable", "not_assumable", "evidence",
                        "ambiguity", "impact", "points", "risk", "risk_value", "outcome", "reason", "reason_code",
                        "evidence_inputs")
_PROPOSAL_KEYS = ("selected_term", "role", "selection_basis", "source", "strategy", "target", "value", "value_basis",
                  "reason")


def sha256_text(text: Optional[str]) -> Optional[str]:
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if isinstance(text, str) else None


def _reference(value):
    """A proposal or correction as references only: IRIs, kinds, lexical values; a mention by its id, never its text."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in ("text", "label", "comment", "detail", "note", "context_quote", "rationale"):
                continue
            out[key] = _reference(item)
        return out
    if isinstance(value, list):
        return [_reference(item) for item in value]
    return copy.deepcopy(value)


def decision_time(decision: Mapping[str, Any]) -> Dict[str, Any]:
    """The policy assessment of one decision as a question about it is asked (``uncertainty_decisions`` entry)."""
    return {key: copy.deepcopy(decision.get(key)) for key in DECISION_TIME_FIELDS}


def proposal(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Text2SHACL's proposal in a decision's params, as references (``_reference``)."""
    out = {key: _reference(params[key]) for key in _PROPOSAL_KEYS if key in params}
    mention = params.get("mention") or {}
    if mention.get("mention_id"):
        out["mention_id"] = mention["mention_id"]
    return out


def feedback_records(state: Mapping[str, Any], details: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """One record per answer at the final review checkpoint (``review_resolutions``), in answer order; [] when none."""
    answers = list(state.get("review_resolutions") or ())
    if not answers:
        return []
    bindings = state.get("review_interaction_bindings") or {}
    constraints = {c["constraint_id"]: c for c in state.get("constraints") or ()}
    contributions = {c["constraint_id"]: c for c in details.get("contributions") or ()}
    validations = {v["constraint_id"]: v for v in state.get("constraint_validations") or ()}
    request = state.get("request")
    ontology_ref = sha256_text(getattr(request, "ontology", None)) if request is not None else None
    last = {}
    for n, resolution in enumerate(answers):
        last[resolution["issue_key"]] = n
    records = []
    for n, resolution in enumerate(answers):
        bound = bindings.get(resolution["interaction_id"]) or {}
        cid, response = resolution["constraint_id"], resolution["response"]
        contribution = contributions.get(cid) or {}
        validation = (validations.get(cid) or {}).get("status")
        corrected = response == "CORRECTED"
        records.append({
            "schema": FEEDBACK_SCHEMA,
            "feedback_id": f"FB:{state.get('run_id')}:{resolution['interaction_id']}",
            "decision_id": resolution["issue_key"], "run_id": state.get("run_id"), "constraint_id": cid,
            "requirement_ref": sha256_text((constraints.get(cid) or {}).get("text")),
            "ontology_ref": ontology_ref, "category": resolution["kind"],
            "proposed": proposal(bound.get("proposed") or {}),
            "alternatives": [a.get("iri") for a in (bound.get("proposed") or {}).get("alternatives") or ()
                             if isinstance(a, dict)],
            "decision_time": copy.deepcopy(bound.get("decision_time")),
            "interaction_mode": state.get("interaction_mode"), "response": response,
            "correction": _reference(resolution.get("correction")) if corrected else None,
            "outcome": {"constraint_status": contribution.get("status"), "constraint_validation": validation,
                        "document_status": details.get("status"), "document_sha256": details.get("document_sha256"),
                        "artifact_digest": ((contribution.get("selection") or {}).get("artifact_digest"))},
            "superseded": last[resolution["issue_key"]] != n,
            "label": {"user_acceptance": True if response == "CONFIRMED" else False if corrected else None,
                      "user_correction": corrected,
                      "automated_validation": (None if not corrected else
                                               "PASSED" if validation == "VALID" else
                                               "FAILED" if validation else None),
                      "independent_verification": None, "reference_agreement": None, "correctness": "UNKNOWN",
                      "signal": SIGNALS[response]},
        })
    return records


__all__ = ["FEEDBACK_SCHEMA", "RESPONSES", "SIGNALS", "DECISION_TIME_FIELDS", "decision_time", "proposal",
           "feedback_records", "sha256_text"]
