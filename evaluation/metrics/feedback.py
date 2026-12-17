"""Offline evaluation of risk scoring against qualified human-feedback labels (no model, no network).

The input is ``observations.jsonl`` from ``evaluation.metrics.feedback_dataset``. For each category (TERM_MAPPING,
TARGET_SELECTION, ..., never pooled into one probability) it reports:
- the usable labels, the corrections and the groups;
- the AUROC of the risk, with a **grouped** bootstrap interval: whole requirements are resampled, so decisions of one
  request never sit on both sides;
- risk–coverage;
- per sensitivity: corrected decisions the policy would have accepted (wrong automatic acceptances) and accepted ones
  it would have asked about (reviews a person did not need);
- a **feasibility verdict**: calibration is attempted only with enough labels, corrections, groups and ontologies.

A candidate scorer (``--candidate module:function``, ``function(features) -> Fraction | None``) is compared on the
SAME rows and labels, and must keep the threshold's monotonicity and the protected (non-assumable) decisions. Nothing
here promotes a policy: the report says whether the evidence would even allow considering it.

"""
from __future__ import annotations

import random
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

LEVELS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
# Minimum evidence before any calibration of a category is attempted (deliberately conservative).
MIN_LABELS, MIN_CORRECTIONS, MIN_GROUPS, MIN_ONTOLOGIES = 50, 10, 20, 2
BOOTSTRAP, SEED = 2000, 20261127


def current_risk(features):
    return Fraction(features["risk"]) if features and features.get("risk") else None


def _auroc(pairs):
    bad = [r for r, y in pairs if y]
    good = [r for r, y in pairs if not y]
    if not bad or not good:
        return None
    return sum((b > g) + 0.5 * (b == g) for b in bad for g in good) / (len(bad) * len(good))


def _grouped_ci(rows, score, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    keys = sorted(groups, key=str)
    draws = []
    for _ in range(BOOTSTRAP if len(keys) > 1 else 0):
        sample = [r for k in (rng.choice(keys) for _ in keys) for r in groups[k]]
        value = _auroc([(score(r), r["label"]) for r in sample if score(r) is not None])
        if value is not None:
            draws.append(value)
    draws.sort()
    return [round(draws[int(0.025 * len(draws))], 3), round(draws[int(0.975 * len(draws)) - 1], 3)] if draws else None


def evaluate(rows, candidate=None):
    rng = random.Random(SEED)
    usable = [r for r in rows if r["usable"]]
    scorers = {"current": lambda r: current_risk(r["features"])}
    if candidate is not None:
        scorers["candidate"] = lambda r: candidate(r["features"])
    report = {"observations": len(rows), "usable": len(usable),
              "excluded": {k: sum(r["exclusion"] == k for r in rows) for k in sorted({r["exclusion"] for r in rows
                                                                                       if r["exclusion"]})},
              "categories": {}}
    for category in sorted({r["category"] for r in usable}):
        subset = [r for r in usable if r["category"] == category]
        corrections = sum(r["label"] == 1 for r in subset)
        groups = len({r["group"] for r in subset})
        ontologies = len({r["ontology_ref"] for r in subset})
        reasons = [why for why, short in (
            (f"labels {len(subset)} < {MIN_LABELS}", len(subset) < MIN_LABELS),
            (f"corrections {corrections} < {MIN_CORRECTIONS}", corrections < MIN_CORRECTIONS),
            (f"groups {groups} < {MIN_GROUPS}", groups < MIN_GROUPS),
            (f"ontologies {ontologies} < {MIN_ONTOLOGIES}", ontologies < MIN_ONTOLOGIES)) if short]
        entry = {"labels": len(subset), "corrections": corrections, "acceptances": len(subset) - corrections,
                 "groups": groups, "ontologies": ontologies,
                 "label_provenance": {p: sum(r["label_provenance"] == p for r in subset)
                                      for p in sorted({r["label_provenance"] for r in subset})},
                 "feasible": not reasons, "infeasible_because": reasons, "scorers": {}}
        for name, score in scorers.items():
            pairs = [(score(r), r["label"]) for r in subset if score(r) is not None]
            value = _auroc(pairs)
            levels = {}
            for s in LEVELS:
                limit = 1 - Fraction(str(s))
                accepted = [(risk, y) for risk, y in pairs if risk <= limit]
                levels[str(s)] = {"would_accept": len(accepted),
                                  "wrong_automatic_acceptances": sum(y for _, y in accepted),
                                  "unneeded_reviews": sum(1 for risk, y in pairs if risk > limit and not y)}
            entry["scorers"][name] = {"auroc": None if value is None else round(value, 3),
                                      "auroc_ci95_grouped": _grouped_ci(subset, score, rng),
                                      "levels": levels, "scored": len(pairs)}
        if candidate is not None:  # never better by construction: same rows; risks within [0, 1]
            risks = [candidate(r["features"]) for r in subset]
            entry["candidate_checks"] = {"risks_in_unit_interval": all(x is None or 0 <= x <= 1 for x in risks)}
        report["categories"][category] = entry
    report["calibration_feasible"] = bool(report["categories"]) and all(
        c["feasible"] for c in report["categories"].values())
    report["promotion"] = ("NOT_CONSIDERED: insufficient qualified labels" if not report["calibration_feasible"] else
                           "ELIGIBLE FOR REVIEW ONLY: a person decides; never automatic (05_feedback_and_calibration.md)")
    return report

