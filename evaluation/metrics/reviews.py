"""Atomic constraints and Reviews per original natural-language requirement, from persisted runs only.

No model call, no network, no write outside the output directory the caller names. The persisted campaign files are only
read.

Units
-----
- **Requirement**: one persisted case (``cases/<id>``): the text Text2SHACL received (``request.json`` ``constraint``), before
  decomposition. Every case directory of the campaign is eligible; none is dropped.
- **Atomic constraint**: one entry of the Decomposer's output (the ``requirement_decomposer`` step of
  ``trace/events.jsonl``), identified by ``(case, constraint_id)``: the identity Text2SHACL itself uses downstream. Both of the
  Decomposer's origins count (``DECOMPOSITION`` and ``UNCOVERED_SENTENCE``). Two constraints with the same text keep
  their two identities (Text2SHACL processes them separately); the text-deduplicated count is reported beside it.
- **Review**: one entry of ``details.reviews`` (the admitted Reviews), identified by ``(case, issue_key)`` (the stable
  decision identity; ``review_id`` when ``issue_key`` is missing). A repeated identity counts once. A Review with no
  identity at all is counted, never merged, and reported as unidentified. Presentations (``review_presentations``) and
  questions are displays of a Review, never more Reviews. Assumptions (accepted by the uncertainty policy, internal) are
  never Reviews: they are absent from ``details.reviews`` by contract and counted apart from the policy record.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from text2shacl.runtime.persistence.records import load_case_details

DECOMPOSER = "requirement_decomposer"

# Component whose decision a Review submits, by the Review's recorded reason code. Derived from the creation sites
# it names the stage the question is
# about, NOT the root cause of an error (that needs adjudication).
COMPONENT_BY_REASON = {
    ("TERM_MAPPING", "BEST_EFFORT"): "Ontology Linker",
    ("TERM_MAPPING", "NOMINATION_REVISION"): "Ontology Linker",
    ("TERM_MAPPING", "LINKER_DEGRADED_EXACT_LABEL"): "Ontology Linker",
    ("TARGET_SELECTION", "T1"): "Ontology Target Selector",
    ("TARGET_SELECTION", "T1b"): "Ontology Target Selector",
    ("TARGET_SELECTION", "T2"): "Ontology Target Selector",
    ("TARGET_SELECTION", "T3"): "Ontology Target Selector",
    ("TARGET_SELECTION", "T4"): "Ontology Target Selector",
    ("TARGET_SELECTION", "GLOBAL_TYPED_NODES_FALLBACK"): "Ontology Target Selector",
    ("TARGET_SELECTION", "UNRESOLVED_TARGET"): "Ontology Target Selector",
    ("UNREPRESENTED_MENTION", "UNRESOLVED_MENTION_DISMISSED"): "Linker no candidate + Grounder omission",
    ("UNREPRESENTED_MENTION", "LINKED_PROPERTY_UNUSED"): "Semantic Grounder",
    ("UNREPRESENTED_MENTION", "UNAUTHORIZED_MENTION"): "Semantic Grounder",
    ("INTERPRETATION", "UNSETTLED_GAP"): "Semantic Grounder",
    ("INTERPRETATION", "OPEN_GAP"): "Semantic Grounder",
    ("INTERPRETATION", "AUTOMATIC_ALTERNATIVE"): "Semantic Grounder",
    ("INTERPRETATION", "VACUOUS_CONFIGURED_TARGET"): "Semantic Grounder",
    ("VALUE_ASSUMPTION", "UNWRITTEN_BOOLEAN"): "Semantic Grounder",
    ("VALUE_ASSUMPTION", "RESOLVED_GAP_VALUE"): "Semantic Grounder",
    ("VALUE_ASSUMPTION", "DRAFT_VALUE"): "HITL draft fallback (R3/R4)",
    ("TERM_MAPPING", "DRAFT_FALLBACK"): "HITL draft fallback (R3/R4)",
    ("INTERPRETATION", "BEST_EFFORT_DRAFT"): "HITL draft fallback (R3/R4)",
    ("INTERPRETATION", "DETERMINISTIC_FALLBACK"): "HITL draft fallback (R3/R4)",
}
UNMAPPED = "UNMAPPED"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _decomposer_step(events: Path):
    """The last Decomposer step of the trace (the one in force), with how many there were."""
    last, count = None, 0
    for line in events.open(encoding="utf-8"):
        event = json.loads(line)
        if event.get("agent_id") == DECOMPOSER:
            last, count = event, count + 1
    return last, count


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def unique_reviews(items):
    """Admitted decision identities in order, duplicate and unidentified counts.

    A missing identity stays a separate observation; presentations are not inputs.
    """
    seen, admitted, duplicates, unidentified = set(), [], 0, 0
    for review in items:
        key = review.get('issue_key') or review.get('review_id')
        if key is None:
            unidentified += 1
        elif key in seen:
            duplicates += 1
            continue
        else:
            seen.add(key)
        admitted.append(review)
    return admitted, duplicates, unidentified


def case_record(case: Path) -> dict:
    """One requirement's decomposition and Reviews, with every completeness problem recorded (never dropped)."""
    record = {"case": case.name, "subset": case.name.rsplit("-", 1)[0], "path": str(case), "problems": []}
    request = case / "request.json"
    if request.exists():
        text = _json(request).get("constraint") or ""
        record["requirement_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        record["requirement_chars"] = len(text)
    else:
        record["problems"].append("request_missing")
    details_path = case / "result.json"
    details = load_case_details(case) if details_path.exists() else None
    if details is None:
        record["problems"].append("details_missing")
    record["status"] = (details or {}).get("status")

    # Decomposition --------------------------------------------------------------------------------------------
    events = case / "trace" / "events.jsonl"
    step, steps = (_decomposer_step(events) if events.exists() else (None, 0))
    if not events.exists():
        record["problems"].append("events_missing")
    elif steps != 1:
        record["problems"].append(f"decomposer_steps={steps}")
    output = (step or {}).get("output")
    constraints = output.get("constraints") if isinstance(output, dict) else None
    error = (step or {}).get("error") or (output.get("decomposition_error") if isinstance(output, dict) else None)
    system_error = (details or {}).get("system_error")
    if isinstance(system_error, dict) and system_error.get("agent") == DECOMPOSER:
        error = error or system_error
    if step is None:
        outcome = "UNKNOWN"  # no Decomposer record: the count is unknown, never assumed to be zero
    elif error:
        outcome = "DECOMPOSITION_FAILED"
    elif not constraints:
        outcome = "NO_CONSTRAINTS"  # a valid reply that kept no statement (every one excluded)
    else:
        outcome = "CONSTRAINTS"
    constraints = list(constraints or [])
    ids = [c.get("constraint_id") for c in constraints]
    if len(set(ids)) != len(ids):
        record["problems"].append("duplicate_constraint_id")
    record["decomposition"] = {
        "outcome": outcome,
        "error_type": (error or {}).get("type") if isinstance(error, dict) else (str(error) if error else None),
        "n_constraints": None if outcome == "UNKNOWN" else len(set(ids)),
        "n_constraints_text_dedup": None if outcome == "UNKNOWN" else len({_normalized(c.get("text")) for c in constraints}),
        "origins": dict(Counter(c.get("origin") or "UNRECORDED" for c in constraints)),
        "constraint_ids": ids,
        "excluded_statements": len(((details or {}).get("completion") or {}).get("excluded_statements") or []),
    }
    if details is not None:
        downstream = [c.get("constraint_id") for c in details.get("contributions") or []]
        if step is not None and downstream != ids:
            record["problems"].append("contributions_differ_from_decomposer")

    # Reviews ----------------------------------------------------------------------------------------------------
    admitted, duplicates, unidentified = unique_reviews((details or {}).get("reviews") or [])
    reviews = []
    for review in admitted:
        key = review.get("issue_key") or review.get("review_id")
        own = review.get("constraint_id")
        anchored = {a.get("constraint_id") for a in review.get("anchors") or [] if a.get("constraint_id")}
        reviews.append({
            "identity": key, "review_id": review.get("review_id"), "constraint_id": own,
            "assigned": own in ids,
            "spans_other_constraints": bool(anchored - {own}),
            "kind": review.get("kind"), "reason_code": review.get("reason_code"),
            "source_kind": review.get("source_kind"),
            "component": COMPONENT_BY_REASON.get((review.get("kind"), review.get("reason_code")), UNMAPPED),
        })
    audit = (details or {}).get("review_audit") or {}
    policy = (details or {}).get("uncertainty_policy") or {}
    record["reviews"] = reviews
    record["review_counts"] = {
        "unique": len(reviews),
        "duplicate_identities_collapsed": duplicates,
        "unidentified": unidentified,
        "unassigned": sum(1 for r in reviews if not r["assigned"]),
        "spanning": sum(1 for r in reviews if r["spans_other_constraints"]),
        "presentations": len((details or {}).get("review_presentations") or []),
        "candidates": audit.get("candidates"),
        "suppressed_immaterial": len(audit.get("discarded") or []),
        "suppressed_duplicate": len(audit.get("duplicates") or []),
        "assumptions_accepted_by_policy": sum(1 for d in policy.get("decisions") or [] if d.get("outcome") == "ASSUMPTION"),
    }
    record["review_sensitivity"] = policy.get("review_sensitivity")  # absent: the run predates the policy or had none
    return record


def campaign_records(runs: Path) -> list:
    """Every case directory under ``runs/*/cases/*``, in a stable order."""
    return [case_record(case) for case in sorted(p for p in runs.glob("*/cases/*") if p.is_dir())]


# -- descriptive statistics --------------------------------------------------------------------------------------

def quantile(sorted_values, q):
    """Linear interpolation between order statistics (the 'inclusive' / numpy 'linear' definition)."""
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return round(sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low), 4)


def describe(values) -> dict:
    values = list(values)
    n = len(values)
    if not n:
        return {"n": 0}
    ordered = sorted(values)
    mean = sum(values) / n
    var_pop = sum((v - mean) ** 2 for v in values) / n
    var_sample = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else None
    return {
        "n": n, "total": sum(values), "mean": round(mean, 4), "median": quantile(ordered, 0.5),
        "sd_sample": None if var_sample is None else round(math.sqrt(var_sample), 4),
        "sd_population": round(math.sqrt(var_pop), 4),
        "cv_sample": None if var_sample is None or not mean else round(math.sqrt(var_sample) / mean, 4),
        "min": ordered[0], "max": ordered[-1],
        "p25": quantile(ordered, 0.25), "p75": quantile(ordered, 0.75), "p90": quantile(ordered, 0.90),
        "zero": {"n": sum(1 for v in values if v == 0), "pct": round(100 * sum(1 for v in values if v == 0) / n, 2)},
        "one": {"n": sum(1 for v in values if v == 1), "pct": round(100 * sum(1 for v in values if v == 1) / n, 2)},
        "multiple": {"n": sum(1 for v in values if v > 1), "pct": round(100 * sum(1 for v in values if v > 1) / n, 2)},
        "distribution": {str(k): v for k, v in sorted(Counter(values).items())},
    }


def summarize(records: list) -> dict:
    """Denominators: every requirement whose Decomposer count is known; the unknown ones are listed, not imputed."""
    known = [r for r in records if r["decomposition"]["n_constraints"] is not None]
    reviewed = [r for r in records if "details_missing" not in r["problems"]]
    constraints = [(r["case"], cid) for r in known for cid in dict.fromkeys(r["decomposition"]["constraint_ids"])]
    per_constraint = Counter()
    for r in known:
        for review in r["reviews"]:
            if review["assigned"]:
                per_constraint[(r["case"], review["constraint_id"])] += 1
    all_reviews = [rv for r in reviewed for rv in r["reviews"]]
    total_reviews = len(all_reviews)
    by_component, by_reason, by_kind, by_source = Counter(), Counter(), Counter(), Counter()
    for rv in all_reviews:
        by_component[rv["component"]] += 1
        by_reason[f"{rv['kind']}/{rv['reason_code']}"] += 1
        by_kind[rv["kind"]] += 1
        by_source[rv["source_kind"]] += 1
    requirements_with = Counter()
    for r in reviewed:
        for component in {rv["component"] for rv in r["reviews"]}:
            requirements_with[component] += 1
    by_subset = {}
    for subset in sorted({r["subset"] for r in known}):
        rows = [r for r in known if r["subset"] == subset]
        by_subset[subset] = {"requirements": len(rows),
                             "constraints": describe(r["decomposition"]["n_constraints"] for r in rows),
                             "reviews": describe(r["review_counts"]["unique"] for r in rows)}
    n_constraints = len(constraints)
    counts = Counter()
    for r in records:
        for key, value in r["review_counts"].items():
            counts[key] += value or 0
    return {
        "requirements": {
            "eligible": len(records), "with_known_decomposition": len(known),
            "unknown_decomposition": [r["case"] for r in records if r["decomposition"]["n_constraints"] is None],
            "decomposition_outcomes": dict(Counter(r["decomposition"]["outcome"] for r in records)),
            "zero_constraint_cases": [{"case": r["case"], "outcome": r["decomposition"]["outcome"],
                                       "error_type": r["decomposition"]["error_type"], "status": r["status"],
                                       "excluded_statements": r["decomposition"]["excluded_statements"]}
                                      for r in known if r["decomposition"]["n_constraints"] == 0],
            "statuses": dict(Counter(r["status"] for r in records)),
            "with_problems": {r["case"]: r["problems"] for r in records if r["problems"]},
        },
        "constraints_per_requirement": describe(r["decomposition"]["n_constraints"] for r in known),
        "constraints_per_requirement_text_dedup": describe(r["decomposition"]["n_constraints_text_dedup"] for r in known),
        "constraints_per_requirement_nonzero": describe(r["decomposition"]["n_constraints"] for r in known
                                                        if r["decomposition"]["n_constraints"]),
        "constraint_origins": dict(sum((Counter(r["decomposition"]["origins"]) for r in known), Counter())),
        "reviews_per_requirement": describe(r["review_counts"]["unique"] for r in reviewed),
        "reviews_per_requirement_nonzero_constraints": describe(r["review_counts"]["unique"] for r in reviewed
                                                                if r["decomposition"]["n_constraints"]),
        "reviews_per_constraint": {
            "ratio_total_reviews_over_total_constraints": round(total_reviews / n_constraints, 4) if n_constraints else None,
            "assigned_reviews": sum(per_constraint.values()),
            "per_constraint": describe(per_constraint.get(key, 0) for key in constraints),
            "requirement_level_ratio": describe(round(r["review_counts"]["unique"] / r["decomposition"]["n_constraints"], 6)
                                                for r in known if r["decomposition"]["n_constraints"]),
        },
        "review_counts": dict(counts),
        "reviews_by_component": dict(by_component.most_common()),
        "requirements_with_component_review": dict(requirements_with.most_common()),
        "reviews_by_kind": dict(by_kind.most_common()),
        "reviews_by_reason": dict(by_reason.most_common()),
        "reviews_by_source_kind": dict(by_source.most_common()),
        "by_subset": by_subset,
        "review_sensitivity_recorded": dict(Counter(str(r["review_sensitivity"]) for r in records)),
    }


SENSITIVITIES = (0.0, 0.25, 0.5, 0.75, 1.0)


def counterfactual(issues: list, records: list, sensitivities=SENSITIVITIES) -> dict:
    from text2shacl.review.uncertainty_policy import POLICY_VERSION, REVIEW, outcome

    cases = len({row["case"] for row in issues})
    per_case_rows = Counter(row["case"] for row in issues)
    expected = {r["case"]: r["review_counts"]["unique"] for r in records}
    mismatch = {case: (per_case_rows.get(case, 0), n) for case, n in expected.items() if per_case_rows.get(case, 0) != n}
    result = {"policy_version": POLICY_VERSION, "cases_rebuilt": cases, "issues_rebuilt": len(issues),
              "row_count_mismatch": mismatch, "by_sensitivity": {}}
    for s in sensitivities:
        reviews = Counter()
        for row in issues:
            if outcome(row["assessment"], s, delegated=bool(row["issue"].get("delegated")))["outcome"] == REVIEW:
                reviews[row["case"]] += 1
        result["by_sensitivity"][str(s)] = {
            "reviews_per_requirement": describe(reviews.get(r["case"], 0) for r in records),
            "assumable_issues": sum(1 for row in issues if row["assessment"]["assumable"]),
        }
    return result
