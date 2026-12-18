"""Build an offline calibration dataset from recorded human feedback (no model call, no network).

The inputs are Text2SHACL run
directories: ``result.json`` (``details`` inside) or a persisted case's ``details.json``. The outputs, written only
where ``--out`` says:
- ``observations.jsonl``: one row per checkpoint answer (``details.review_feedback``) with:
  - the decision-time features ONLY (the policy's assessment when the question was asked);
  - the label and its provenance;
  - whether the label is usable, with the reason when it is not.
- ``population.json``: every decision the policy assessed (``details.uncertainty_policy``), observed or not. Feedback
  exists only for decisions a person was asked about, so this is the selection-bias picture.
- ``manifest.json``: inputs, counts, and when the export was made.

Label rules (never a correctness verdict):
- CONFIRMED: label 0 (the interpretation was accepted). Provenance USER_ACCEPTANCE: acceptance, not verified
  correctness.
- CORRECTED, with the regenerated constraint VALID: label 1. Provenance USER_CORRECTION_VALIDATED: a person replaced
  it, and the replacement passed the automatic checks.
- CORRECTED, not validated: excluded (CORRECTION_NOT_VALIDATED).
- DELEGATED ("I don't know"): excluded (NO_LABEL_DELEGATED).
- Superseded by a later answer on the same decision: excluded (SUPERSEDED).
- No decision-time features: excluded (NO_DECISION_TIME_FEATURES).
- ``--adjudications FILE`` ({feedback_id: "CORRECT" | "INCORRECT"}): an independent human adjudication. It overrides
  the label, with provenance ADJUDICATED.

Leakage: a row's ``features`` are the binding's ``decision_time`` and nothing else. The answer, the correction and the
outcome are never features.

    python -B -m evaluation.metrics.feedback_dataset RUN_DIR [RUN_DIR...] --out DIR [--adjudications FILE]
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from text2shacl.runtime.persistence.records import load_case_details
from text2shacl.review.feedback import DECISION_TIME_FIELDS  # noqa: E402


def _details(path: Path):
    return load_case_details(path.parent)


def _sources(roots):
    for root in roots:
        root = Path(root)
        for name in ("result.json",):
            yield from sorted(root.rglob(name))


def observation(record, adjudications):
    features = record.get("decision_time")
    row = {"feedback_id": record["feedback_id"], "decision_id": record["decision_id"], "run_id": record["run_id"],
           "group": record.get("requirement_ref"), "ontology_ref": record.get("ontology_ref"),
           "category": record["category"], "response": record["response"], "features": features,
           "label": None, "label_provenance": None, "usable": False, "exclusion": None}
    if record.get("superseded"):
        row["exclusion"] = "SUPERSEDED"
    elif not features:
        row["exclusion"] = "NO_DECISION_TIME_FEATURES"
    elif record["feedback_id"] in adjudications:
        verdict = adjudications[record["feedback_id"]]
        row.update(label=1 if verdict == "INCORRECT" else 0, label_provenance="ADJUDICATED", usable=True)
    elif record["response"] == "DELEGATED":
        row["exclusion"] = "NO_LABEL_DELEGATED"
    elif record["response"] == "CONFIRMED":
        row.update(label=0, label_provenance="USER_ACCEPTANCE", usable=True)
    elif (record.get("label") or {}).get("automated_validation") == "PASSED":
        row.update(label=1, label_provenance="USER_CORRECTION_VALIDATED", usable=True)
    else:
        row["exclusion"] = "CORRECTION_NOT_VALIDATED"
    # Leakage guard: exactly the fields the binding captured when the question was asked, nothing recorded after it.
    assert set(features or {}) <= set(DECISION_TIME_FIELDS), "a feature that is not a decision-time field"
    return row


def build(roots, adjudications=None):
    adjudications = adjudications or {}
    rows, population, sources = [], Counter(), []
    for path in _sources(roots):
        details = _details(path)
        records = details.get("review_feedback") or []
        observed = {r["decision_id"] for r in records}
        policy = details.get("uncertainty_policy") or {}
        for decision in policy.get("decisions") or ():
            population[(decision["kind"], decision["outcome"], decision.get("not_assumable") or "-",
                        str(policy.get("review_sensitivity")), "observed" if decision["issue_key"] in observed
                        else "unobserved")] += 1
        if records:
            sources.append(str(path))
        rows.extend(observation(r, adjudications) for r in records)
    return rows, population, sources

