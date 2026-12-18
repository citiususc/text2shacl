"""Semantic fidelity: comparisons, the per-constraint result, the diagnostic classification, the metrics.

For an assessable witness w (both sides SATISFIES or VIOLATES on it):

    NL_TO_IR_MATCH(w)     iff R(w) == I(w)     upstream semantic fidelity (Decomposer, Linker, Target Selector, Grounder)
    IR_TO_SHACL_MATCH(w)  iff I(w) == A(w)     implementation fidelity (only for a mode that promises to implement I)
    END_TO_END_MATCH(w)   iff R(w) == A(w)     diagnostic only

A dimension PASSes when its condition matches on every assessed witness and its targets match; it FAILs on a
condition counterexample or a target mismatch; otherwise it is UNASSESSABLE or NOT_APPLICABLE with a reason, and
never enters a denominator. Unassessable witnesses (an engine that cannot run, a listed engine divergence) are excluded
and counted, never decided.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from typing import Dict, List, Optional

from evaluation.metrics.semantic_fidelity import graphs, witnesses as witness_module
from evaluation.metrics.semantic_fidelity.semantics import (
    NoConstraint,
    ORACLE,
    SATISFIES,
    UNASSESSABLE,
    VIOLATES,
    conjunction,
    union,
)
from text2shacl.semantic_ir.semantics import known_divergence

PASS, FAIL, NOT_APPLICABLE = "PASS", "FAIL", "NOT_APPLICABLE"
STATUSES = (PASS, FAIL, NOT_APPLICABLE, UNASSESSABLE)
MATCH, MISMATCH = "MATCH", "MISMATCH"
TARGET_MATCH, TARGET_MISMATCH, TARGET_UNASSESSABLE, TARGET_NOT_APPLICABLE = (
    "TARGET_MATCH", "TARGET_MISMATCH", "TARGET_UNASSESSABLE", "TARGET_NOT_APPLICABLE")
# The generation modes whose artifact promises to implement the structured IR.
IR_IMPLEMENTING_MODES = ("COMPILED_CORE", "COMPILED_SPARQL", "SYNTHESIZED_FROM_IR")
OUTCOMES = ("GROUNDED", "NO_CONSTRAINT", "SEMANTIC_GAP", "DIRECT", "OPERATIONAL")
REFERENCE_SOURCES = ("HAND_AUTHORED_REFERENCE", "EXECUTABLE_GOLD_REFERENCE", "GOLD_DERIVED_STRUCTURAL_REFERENCE")
DIAGNOSTIC_CLASSES = (
    "FULL_MATCH",                    # R == I == A
    "INTERPRETATION_ERROR",          # R != I, I == A
    "IMPLEMENTATION_ERROR",          # R == I, I != A
    "CASCADED_ERROR",                # R != I, I != A, R != A
    "ACCIDENTAL_END_TO_END_MATCH",   # R != I, I != A, R == A: an implementation failure, never a success
    "UPSTREAM_MATCH_ONLY",           # R == I, implementation not applicable/assessable
    "UPSTREAM_MISMATCH_ONLY",        # R != I, implementation not applicable/assessable
    "IMPLEMENTATION_MATCH_ONLY",     # I == A, reference not applicable/assessable
    "IMPLEMENTATION_ERROR_ONLY",     # I != A, reference not applicable/assessable
    "NOT_ASSESSABLE",
)
OWNER_HINTS = ("TARGET_SELECTION", "LINKING", "GROUNDING", "DECOMPOSITION", "UNKNOWN_UPSTREAM")
MAX_COUNTEREXAMPLE_TRIPLES = 40
SH_NS = "http://www.w3.org/ns/shacl#"


# -- comparisons ----------------------------------------------------------------------------------------------------

def _engine(semantics) -> Optional[str]:
    return None if semantics.implementation == ORACLE else semantics.implementation


def _counterexample(witness, outcomes: Dict[str, str]) -> dict:
    triples = graphs.ntriples(witness["graph"])
    return {"witness_id": witness["witness_id"], "source": witness["source"], "description": witness["description"],
            "focus": witness["focus"].n3(), "triples": triples[:MAX_COUNTEREXAMPLE_TRIPLES],
            "triple_count": len(triples), **outcomes}


# The SHACL operations each listed engine divergence is about: a mismatch is excused only when the SHACL side uses one
# (an artifact with no bound at all is not "pySHACL ordering a date against a numeric bound").
_BOUNDS = ("minInclusive", "minExclusive", "maxInclusive", "maxExclusive")
DIVERGENCE_OPERATIONS = {
    "pyshacl_core_date_vs_numeric_bound": _BOUNDS,
    "pyshacl_core_date_vs_datetime_bound": _BOUNDS,
    "pyshacl_core_date_vs_datetime_path": ("lessThan", "lessThanOrEquals"),
    "pyshacl_core_iri_path_ordering": ("lessThan", "lessThanOrEquals"),
    "rdflib_normalized_ill_typed_boolean": ("select",),
}


def _divergence_applies(shacl_side, witness) -> bool:
    divergence = known_divergence(shacl_side.implementation, witness["traits"])
    if not divergence:
        return False
    operations = {SH_NS + name for name in DIVERGENCE_OPERATIONS.get(divergence["id"], ())}
    return bool(operations & {str(p) for p in getattr(shacl_side, "predicates", ())})


def compare(left, right, witnesses: List[dict], mode: str = "EQUIVALENT") -> dict:
    """``left`` against ``right`` on the witnesses. EQUIVALENT: any differing outcome is a mismatch. IMPLIES: only a
    witness ``left`` satisfies and ``right`` violates is (``right`` imposes something ``left`` does not)."""
    assessed, mismatches, excluded = 0, 0, Counter()
    first = None
    engines = {_engine(left), _engine(right)} - {None}
    for witness in witnesses:
        lo, ro = left.outcome(witness), right.outcome(witness)
        if UNASSESSABLE in (lo, ro):
            excluded["ENGINE_UNASSESSABLE"] += 1
            continue
        differs = lo != ro if mode == "EQUIVALENT" else (lo == SATISFIES and ro == VIOLATES)
        if differs and len(engines) == 1 and ORACLE in (left.implementation, right.implementation) \
                and _divergence_applies(left if left.implementation != ORACLE else right, witness):
            excluded["REFERENCE_ENGINE_DIVERGENCE"] += 1  # a listed, demonstrated engine quirk: not decided
            continue
        assessed += 1
        if differs:
            mismatches += 1
            if first is None:
                first = (witness, {left.label: lo, right.label: ro})
    status = MISMATCH if mismatches else MATCH if assessed else UNASSESSABLE
    return {"status": status, "mode": mode, "assessed": assessed, "mismatches": mismatches,
            "excluded": dict(sorted(excluded.items())),
            "reason": "WITNESS_COVERAGE_INSUFFICIENT" if status == UNASSESSABLE else None,
            "counterexample": _counterexample(*first) if first else None,
            "_witness": first[0] if first else None}


def target_fidelity(left: Optional[List[dict]], right: Optional[List[dict]]) -> str:
    """Targets as sets of TargetSpec; a side without explicit targets cannot be compared."""
    if not left or not right:
        return TARGET_UNASSESSABLE
    key = lambda ts: sorted((t["kind"], t["iri"]) for t in ts)  # noqa: E731
    return TARGET_MATCH if key(left) == key(right) else TARGET_MISMATCH


def compare_joint(reference, members: List, mode: str = "EQUIVALENT") -> dict:
    """R against the AND of the IR of every Text2SHACL constraint sharing its gold unit(s)."""
    joint = conjunction(members, label="I")
    ws = witness_module.witness_set({"REFERENCE": reference, "IR": joint})
    result = compare(reference, joint, ws, mode)
    result["executions"] = {"oracle": joint.stats["executions"], "pyshacl": 0}
    result["target"] = target_fidelity(reference.targets, joint.targets)
    if result["status"] == MATCH and result["target"] == TARGET_MISMATCH:
        result["status"] = MISMATCH
    result.pop("_witness", None)
    return result


def compare_joint_artifacts(reference, artifacts: List, mode: str = "EQUIVALENT") -> dict:
    """R against the AND of the artifacts of every Text2SHACL constraint sharing its gold unit(s) (end-to-end, diagnostic)."""
    joint = union(artifacts, label="A")
    ws = witness_module.witness_set({"REFERENCE": reference, "ARTIFACT": joint})
    result = compare(reference, joint, ws, mode)
    result["executions"] = {"oracle": 0, "pyshacl": joint.stats["executions"]}
    result["target"] = target_fidelity(reference.targets, joint.targets)
    if result["status"] == MATCH and result["target"] == TARGET_MISMATCH:
        result["status"] = MISMATCH
    result.pop("_witness", None)
    return result


# -- the per-constraint result -----------------------------------------------------------------------------------------

def _dimension(status, reason=None, **extra) -> dict:
    return {"status": status, "reason": reason, "condition": extra.pop("condition", None),
            "target": extra.pop("target", None), "counterexample": extra.pop("counterexample", None), **extra}


def _judge(left, right, ws, *, shared=False, joint=None, target_applicable=True) -> dict:
    comparison = compare(left, right, ws, "IMPLIES" if shared else "EQUIVALENT")
    target = target_fidelity(left.targets, right.targets) if target_applicable else TARGET_NOT_APPLICABLE
    common = {"condition": comparison["status"], "target": target, "witness_assessed": comparison["assessed"],
              "witness_excluded": comparison["excluded"], "_witness": comparison["_witness"],
              "alignment": ("SHARED_JOINT" if joint == MATCH else "SHARED") if shared else "UNIT"}
    if comparison["status"] == MISMATCH or target == TARGET_MISMATCH:
        return _dimension(FAIL, "TARGET_MISMATCH" if comparison["status"] != MISMATCH else "SEMANTIC_MISMATCH",
                          **common)
    if comparison["status"] == UNASSESSABLE:
        return _dimension(UNASSESSABLE, comparison["reason"], **common)
    if target == TARGET_UNASSESSABLE:
        return _dimension(UNASSESSABLE, "TARGET_UNASSESSABLE", **common)
    if shared and joint != MATCH:  # sound, but only the joint interpretation can show completeness
        return _dimension(UNASSESSABLE, "REFERENCE_ALIGNMENT_SHARED", joint=joint, **common)
    return _dimension(PASS, None, **common)


def classify(nl: str, impl: str, e2e: str) -> str:
    assessed = (PASS, FAIL)
    if nl in assessed and impl in assessed:
        if nl == PASS:
            return "FULL_MATCH" if impl == PASS else "IMPLEMENTATION_ERROR"
        if impl == PASS:
            return "INTERPRETATION_ERROR"
        return "ACCIDENTAL_END_TO_END_MATCH" if e2e == PASS else "CASCADED_ERROR"
    if nl in assessed:
        return "UPSTREAM_MATCH_ONLY" if nl == PASS else "UPSTREAM_MISMATCH_ONLY"
    if impl in assessed:
        return "IMPLEMENTATION_MATCH_ONLY" if impl == PASS else "IMPLEMENTATION_ERROR_ONLY"
    return "NOT_ASSESSABLE"


def owner_hint(nl: dict, reference, ir, outcome: str) -> Optional[str]:
    """The first observable upstream disagreement, where deterministic evidence is strong; else UNKNOWN_UPSTREAM."""
    if nl["status"] != FAIL:
        return None
    if nl["target"] == TARGET_MISMATCH:
        return "TARGET_SELECTION"
    if outcome == "NO_CONSTRAINT":
        return "GROUNDING"
    if ir is None or reference is None:
        return "UNKNOWN_UPSTREAM"
    if ir.vocabulary - reference.vocabulary:
        return "LINKING"  # the IR names a property or class the reference never uses
    if ir.vocabulary == reference.vocabulary:
        return "GROUNDING"  # same vocabulary and target, different condition
    return "UNKNOWN_UPSTREAM"  # the IR names a subset: an omitted feature (grounding or decomposition)


def linking_evidence(ir, units: List[dict], exclude=()) -> Optional[dict]:
    """Deterministic evidence that an upstream disagreement is the Linker's: the IR walks one property p and, with p
    put in place of q, another gold unit anchored on the single property q is semantically equal to it (condition
    only), and no other unit does. None when the IR walks several properties, or no unit or several units match."""
    from evaluation.metrics.semantic_fidelity import references
    props = references.ir_anchors(ir.expression) - {references.CLOSED, references.FOCUS_TYPE}
    if len(props) != 1:
        return None
    p = next(iter(props))
    matches = []
    for unit in units:
        anchors = unit["anchors"] - {references.CLOSED, references.FOCUS_TYPE}
        if unit["unit_id"] in exclude or not unit["assessable"] or len(anchors) != 1 or anchors == {p} \
                or unit["anchors"] != anchors:
            continue
        q = next(iter(anchors))
        probe = references.substituted(unit, q, p)
        result = compare(probe, ir, witness_module.witness_set({"REFERENCE": probe, "IR": ir}))
        if result["status"] == MATCH:
            matches.append({"unit_id": unit["unit_id"], "gold_property": q, "ir_property": p})
    # only a unique match is evidence: several units equal up to their property cannot tell which one was meant
    return matches[0] if len(matches) == 1 else None


def _outcomes_on(witness, sides) -> Dict[str, Optional[str]]:
    return {name: (side.outcome(witness) if side is not None else None) for name, side in sides.items()}


def evaluate(*, case_id: str, constraint_id: str, outcome: str, reference=None, ir=None, artifact=None,
             artifact_mode: Optional[str] = None, reference_source: Optional[str] = None,
             reference_reason: Optional[str] = None, ir_reason: Optional[str] = None,
             artifact_reason: Optional[str] = None, shared: bool = False, joint: Optional[str] = None,
             joint_end_to_end: Optional[str] = None,
             notes: Optional[List[str]] = None, extra: Optional[dict] = None) -> dict:
    """The fidelity result of one atomic constraint. ``reference`` / ``ir`` / ``artifact`` are semantic objects or None
    (with an explicit reason). ``shared``: the reference is a gold unit other Text2SHACL constraints share (soundness per
    constraint, completeness only through ``joint``, the R-vs-AND(I) status)."""
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}")
    if outcome == "NO_CONSTRAINT" and ir is None:
        ir = NoConstraint("I")
    if outcome in ("SEMANTIC_GAP", "DIRECT", "OPERATIONAL"):
        ir = None  # no structured IR to judge, whatever was passed
    ws = witness_module.witness_set({"REFERENCE": reference, "IR": ir, "ARTIFACT": artifact})
    sides = {"R": reference, "I": ir, "A": artifact}

    # NL -> IR (upstream)
    if outcome == "SEMANTIC_GAP":
        nl = _dimension(NOT_APPLICABLE, "IR_UNAVAILABLE_DUE_TO_SEMANTIC_GAP")
    elif outcome == "DIRECT":
        nl = _dimension(NOT_APPLICABLE, "DIRECT_NO_STRUCTURED_IR")
    elif outcome == "OPERATIONAL":
        nl = _dimension(UNASSESSABLE, "OPERATIONAL_FAILURE")
    elif ir is None:
        nl = _dimension(UNASSESSABLE, ir_reason or "IR_UNAVAILABLE")
    elif reference is None:
        nl = _dimension(UNASSESSABLE, reference_reason or "REFERENCE_UNASSESSABLE")
    else:
        nl = _judge(reference, ir, ws, shared=shared, joint=joint,
                    target_applicable=not isinstance(ir, NoConstraint))

    # IR -> SHACL (implementation): only an artifact whose mode promises to implement this IR
    if outcome == "SEMANTIC_GAP":
        impl = _dimension(NOT_APPLICABLE, "SEMANTIC_GAP")
    elif outcome == "DIRECT" or artifact_mode == "SYNTHESIZED_FROM_REQUIREMENT":
        impl = _dimension(NOT_APPLICABLE, "DIRECT_NO_STRUCTURED_IR")
    elif outcome == "OPERATIONAL":
        impl = _dimension(NOT_APPLICABLE, "OPERATIONAL_FAILURE")
    elif outcome == "NO_CONSTRAINT":
        impl = _dimension(NOT_APPLICABLE, "NO_CONSTRAINT_NO_ARTIFACT")
    elif ir is None:
        impl = _dimension(NOT_APPLICABLE, ir_reason or "IR_UNAVAILABLE")
    elif artifact is None:
        impl = _dimension(NOT_APPLICABLE, artifact_reason or "ARTIFACT_UNAVAILABLE")
    elif artifact_mode not in IR_IMPLEMENTING_MODES:
        impl = _dimension(NOT_APPLICABLE, "ARTIFACT_NOT_IR_IMPLEMENTATION")
    else:
        impl = _judge(ir, artifact, ws)

    # end-to-end (diagnostic only)
    if reference is None:
        e2e = _dimension(UNASSESSABLE if outcome != "NO_CONSTRAINT" else NOT_APPLICABLE,
                         reference_reason or "REFERENCE_UNASSESSABLE")
    elif artifact is None:
        e2e = _dimension(NOT_APPLICABLE, artifact_reason or "ARTIFACT_UNAVAILABLE")
    else:
        e2e = _judge(reference, artifact, ws, shared=shared, joint=joint_end_to_end)

    for dimension in (nl, impl, e2e):
        witness = dimension.pop("_witness", None)
        if dimension["status"] == FAIL and witness is not None:
            dimension["counterexample"] = _counterexample(witness, _outcomes_on(witness, sides))
    diagnostic = classify(nl["status"], impl["status"], e2e["status"])
    reference_outcomes = [reference.outcome(w) for w in ws] if reference is not None else []
    basis = reference_outcomes or ([ir.outcome(w) for w in ws] if ir is not None else [])
    coverage = {"count": len(ws), "by_source": dict(sorted(Counter(w["source"] for w in ws).items())),
                "reference_conforming": reference_outcomes.count(SATISFIES),
                "reference_violating": reference_outcomes.count(VIOLATES),
                "reference_unassessable": reference_outcomes.count(UNASSESSABLE),
                "boundary": sum(1 for w in ws if w["boundary"]),
                "weak_coverage": bool(basis) and (SATISFIES not in basis or VIOLATES not in basis)}
    first = next((d["counterexample"] for d in (nl, impl, e2e) if d.get("counterexample")), None)
    limitations = [f"{side.label}: {text}" for side in (reference, ir, artifact) if side is not None
                   for text in side.witness_limitations]
    return {
        "case_id": case_id, "constraint_id": constraint_id, "grounding_outcome": outcome,
        "reference_source": reference_source if reference is not None else None,
        "reference_assessable": reference is not None, "reference_reason": None if reference is not None
        else (reference_reason or "REFERENCE_UNASSESSABLE"),
        "ir_available": ir is not None and not isinstance(ir, NoConstraint),
        "artifact_available": artifact is not None, "artifact_generation_mode": artifact_mode,
        "target_fidelity": {"upstream": nl["target"], "implementation": impl["target"], "end_to_end": e2e["target"]},
        "condition_fidelity": {"upstream": nl["condition"], "implementation": impl["condition"],
                               "end_to_end": e2e["condition"]},
        "nl_to_ir": nl, "ir_to_shacl": impl, "end_to_end": e2e, "diagnostic_class": diagnostic,
        "upstream_owner_hint": owner_hint(nl, reference, ir if not isinstance(ir, NoConstraint) else None, outcome),
        "witnesses": coverage, "first_counterexample": first,
        "notes": list(notes or []) + [f"witness limitation: {text}" for text in limitations],
        **(extra or {}),
    }


def serializable(result: dict) -> dict:
    return json.loads(json.dumps(result, sort_keys=True, default=str))


# -- metrics ---------------------------------------------------------------------------------------------------------

def summarize(results: List[dict]) -> dict:
    """Counts per dimension with explicit denominators (PASS + FAIL): unassessable and not-applicable results are
    shown, never counted as success or failure."""
    out = {}
    for dimension in ("nl_to_ir", "ir_to_shacl", "end_to_end"):
        counts = Counter(r[dimension]["status"] for r in results)
        reasons = Counter(f"{r[dimension]['status']}:{r[dimension]['reason']}" for r in results
                          if r[dimension]["status"] in (NOT_APPLICABLE, UNASSESSABLE, FAIL))
        denominator = counts[PASS] + counts[FAIL]
        out[dimension] = {**{s: counts[s] for s in STATUSES}, "denominator": denominator,
                          "pass_rate": round(counts[PASS] / denominator, 4) if denominator else None,
                          "reasons": dict(sorted(reasons.items()))}
    classes = Counter(r["diagnostic_class"] for r in results)
    out["diagnostic_classes"] = {c: classes[c] for c in DIAGNOSTIC_CLASSES}
    out["target_fidelity"] = {k: dict(sorted(Counter(r["target_fidelity"][k] or "NONE" for r in results).items()))
                              for k in ("upstream", "implementation", "end_to_end")}
    out["upstream_owner_hints"] = dict(sorted(Counter(r["upstream_owner_hint"] for r in results
                                                      if r["upstream_owner_hint"]).items()))
    out["total"] = len(results)
    return out


def copy_result(result: dict) -> dict:
    return copy.deepcopy(result)
