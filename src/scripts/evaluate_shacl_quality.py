#!/usr/bin/env python3
"""
evaluate_shacl_quality.py

Evaluate generated SHACL shapes against a gold standard.

Metrics produced:
- Target class precision / recall / F1
- Property-path precision / recall / F1
- Value-constraint precision / recall / F1
- Per-constraint-type precision / recall / F1
- Missing / extra classes, property paths, and constraints
- Approximate restrictiveness analysis for comparable constraints

Usage:
    python3 src/scripts/evaluate_shacl_quality.py --gold resources/knowledge/era-shapes.ttl --pred out/generated_shapes/file.ttl
    python3 src/scripts/evaluate_shacl_quality.py --gold resources/knowledge/era-shapes.ttl --pred out/generated_shapes/file.ttl --output out/metrics.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from rdflib.namespace import SH

from shacl_consistency_validator_extended import SHACLConsistencyValidator


# ---------------------------------------------------------------------------
# Paths — anchored to project root so the module works regardless of the
# working directory from which the process is launched.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _canonical_value(value: Any) -> str:
    """Convert a possibly nested/hashable value into a stable string."""
    if isinstance(value, (set, frozenset)):
        return json.dumps(sorted(_canonical_value(v) for v in value), ensure_ascii=False)
    if isinstance(value, tuple):
        return json.dumps([_canonical_value(v) for v in value], ensure_ascii=False)
    if isinstance(value, dict):
        items = sorted((str(k), _canonical_value(v)) for k, v in value.items())
        return json.dumps(items, ensure_ascii=False)
    return str(value)


def _safe_float(x: float) -> float:
    return round(float(x), 6)


def _prf1(gold: Set[Any], pred: Set[Any]) -> Dict[str, float]:
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)

    precision = tp / len(pred) if pred else 0.0
    recall    = tp / len(gold) if gold else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "gold_count": len(gold),
        "pred_count": len(pred),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _safe_float(precision),
        "recall":    _safe_float(recall),
        "f1":        _safe_float(f1),
    }


def _flatten_target_classes(
    source_target_classes: Dict[str, Set[Any]], source_name: str
) -> Set[str]:
    return {str(x) for x in source_target_classes.get(source_name, set())}


def _flatten_property_pairs(
    source_class_properties: Dict[str, Dict[Any, Set[Any]]], source_name: str
) -> Set[Tuple[str, str]]:
    pairs: Set[Tuple[str, str]] = set()
    for cls, props in source_class_properties.get(source_name, {}).items():
        for prop in props:
            pairs.add((str(cls), str(prop)))
    return pairs


def _flatten_constraints(
    source_constraints: Dict[str, Dict[Tuple[Any, Any], Dict[Any, Set[Any]]]],
    source_name: str,
) -> Set[Tuple[str, str, str, str]]:
    flat: Set[Tuple[str, str, str, str]] = set()

    for (cls, prop), constraint_map in source_constraints.get(source_name, {}).items():
        cls_s  = str(cls)
        prop_s = str(prop)
        for constraint_type, values in constraint_map.items():
            ctype_s = str(constraint_type)
            for value in values:
                flat.add((cls_s, prop_s, ctype_s, _canonical_value(value)))

    return flat


def _constraints_by_type(
    flat_constraints: Iterable[Tuple[str, str, str, str]]
) -> Dict[str, Set[Tuple[str, str, str]]]:
    by_type: Dict[str, Set[Tuple[str, str, str]]] = defaultdict(set)
    for cls, prop, ctype, value in flat_constraints:
        by_type[ctype].add((cls, prop, value))
    return by_type


def _shorten(items: Iterable[Any], limit: int = 20) -> List[Any]:
    items = list(items)
    return items[:limit]


# -----------------------------------------------------------------------------
# Restrictiveness analysis
# -----------------------------------------------------------------------------
NUMERIC_MORE_RESTRICTIVE_HIGHER_MIN = {
    str(SH.minCount),
    str(SH.minInclusive),
    str(SH.minExclusive),
    str(SH.minLength),
}

NUMERIC_MORE_RESTRICTIVE_LOWER_MAX = {
    str(SH.maxCount),
    str(SH.maxInclusive),
    str(SH.maxExclusive),
    str(SH.maxLength),
}

EXACT_ONLY = {
    str(SH.datatype),
    str(SH["class"]),
    str(SH.nodeKind),
    str(SH.pattern),
    str(SH.languageIn),
    str(SH.uniqueLang),
    str(SH["in"]),
    str(SH.hasValue),
    str(SH.equals),
    str(SH.disjoint),
    str(SH.lessThan),
    str(SH.lessThanOrEquals),
    str(SH.closed),
    str(SH.ignoredProperties),
    str(SH["or"]),
    str(SH["and"]),
    str(SH.xone),
    str(SH["not"]),
    str(SH.node),
}


def _parse_number(s: str) -> Optional[float]:
    try:
        return float(s)
    except Exception:
        return None


def _restrictiveness_relation(gold_value: str, pred_value: str, ctype: str) -> str:
    """
    Approximate restrictiveness relation between two constraint values.
    Returns one of: exact / stronger / weaker / incomparable.
    Only reliable for simple numeric / cardinality singleton values.
    """
    if gold_value == pred_value:
        return "exact"

    if ctype in NUMERIC_MORE_RESTRICTIVE_HIGHER_MIN:
        g = _parse_number(gold_value)
        p = _parse_number(pred_value)
        if g is None or p is None:
            return "incomparable"
        return "stronger" if p > g else "weaker"

    if ctype in NUMERIC_MORE_RESTRICTIVE_LOWER_MAX:
        g = _parse_number(gold_value)
        p = _parse_number(pred_value)
        if g is None or p is None:
            return "incomparable"
        return "stronger" if p < g else "weaker"

    if ctype in EXACT_ONLY:
        return "incomparable"

    return "incomparable"


def _restrictiveness_summary(
    gold_constraints: Set[Tuple[str, str, str, str]],
    pred_constraints: Set[Tuple[str, str, str, str]],
) -> Dict[str, Any]:
    """
    Compare shared (class, path, constraintType) keys with singleton atomic values
    and classify each as exact / stronger / weaker / incomparable.
    """
    gold_map: Dict[Tuple[str, str, str], Set[str]] = defaultdict(set)
    pred_map: Dict[Tuple[str, str, str], Set[str]] = defaultdict(set)

    for cls, prop, ctype, value in gold_constraints:
        gold_map[(cls, prop, ctype)].add(value)
    for cls, prop, ctype, value in pred_constraints:
        pred_map[(cls, prop, ctype)].add(value)

    shared_keys = set(gold_map) & set(pred_map)
    counts  = Counter()
    details = []

    for key in sorted(shared_keys):
        gold_vals = gold_map[key]
        pred_vals = pred_map[key]

        if len(gold_vals) == 1 and len(pred_vals) == 1:
            gold_value = next(iter(gold_vals))
            pred_value = next(iter(pred_vals))
            relation   = _restrictiveness_relation(gold_value, pred_value, key[2])
        else:
            relation = "incomparable"

        counts[relation] += 1

        if relation != "exact":
            cls, prop, ctype = key
            details.append({
                "targetClass":    cls,
                "propertyPath":   prop,
                "constraintType": ctype,
                "goldValue":      sorted(gold_vals),
                "predValue":      sorted(pred_vals),
                "relation":       relation,
            })

    total = sum(counts.values())
    return {
        "total_compared_keys": total,
        "exact":       counts["exact"],
        "stronger":    counts["stronger"],
        "weaker":      counts["weaker"],
        "incomparable": counts["incomparable"],
        "exact_rate":        _safe_float(counts["exact"]        / total) if total else 0.0,
        "stronger_rate":     _safe_float(counts["stronger"]     / total) if total else 0.0,
        "weaker_rate":       _safe_float(counts["weaker"]       / total) if total else 0.0,
        "incomparable_rate": _safe_float(counts["incomparable"] / total) if total else 0.0,
        "non_exact_examples": _shorten(details, 50),
    }


# -----------------------------------------------------------------------------
# Main evaluation
# -----------------------------------------------------------------------------
def evaluate_shapes(gold_file: str, pred_file: str) -> Dict[str, Any]:
    """
    Evaluate predicted SHACL shapes against a gold standard.
    Returns a dict with metrics, restrictiveness analysis, and error examples.
    """
    validator = SHACLConsistencyValidator()

    source_files = {
        "gold": gold_file,
        "pred": pred_file,
    }

    consistency_report = validator.validate(source_files)

    gold_tc = _flatten_target_classes(validator.source_target_classes, "gold")
    pred_tc = _flatten_target_classes(validator.source_target_classes, "pred")

    gold_pp = _flatten_property_pairs(validator.source_class_properties, "gold")
    pred_pp = _flatten_property_pairs(validator.source_class_properties, "pred")

    gold_vc = _flatten_constraints(validator.source_constraints, "gold")
    pred_vc = _flatten_constraints(validator.source_constraints, "pred")

    tc_metrics = _prf1(gold_tc, pred_tc)
    pp_metrics = _prf1(gold_pp, pred_pp)
    vc_metrics = _prf1(gold_vc, pred_vc)

    gold_by_type = _constraints_by_type(gold_vc)
    pred_by_type = _constraints_by_type(pred_vc)
    all_constraint_types = sorted(set(gold_by_type) | set(pred_by_type))

    per_constraint_type = {
        ctype: _prf1(gold_by_type.get(ctype, set()), pred_by_type.get(ctype, set()))
        for ctype in all_constraint_types
    }

    missing_classes     = sorted(gold_tc - pred_tc)
    extra_classes       = sorted(pred_tc - gold_tc)
    missing_pairs       = sorted(gold_pp - pred_pp)
    extra_pairs         = sorted(pred_pp - gold_pp)
    missing_constraints = sorted(gold_vc - pred_vc)
    extra_constraints   = sorted(pred_vc - gold_vc)

    mismatch_counter = Counter()
    for _, _, ctype, _ in missing_constraints:
        mismatch_counter[(ctype, "missing")] += 1
    for _, _, ctype, _ in extra_constraints:
        mismatch_counter[(ctype, "extra")] += 1

    restrictiveness = _restrictiveness_summary(gold_vc, pred_vc)

    structural_score = _safe_float(0.5 * tc_metrics["f1"] + 0.5 * pp_metrics["f1"])
    semantic_score   = _safe_float(
        0.2 * tc_metrics["f1"] +
        0.3 * pp_metrics["f1"] +
        0.5 * vc_metrics["f1"]
    )

    return {
        "files": {"gold": gold_file, "pred": pred_file},
        "consistency_report_from_validator": consistency_report,
        "metrics": {
            "target_classes":    tc_metrics,
            "property_paths":    pp_metrics,
            "value_constraints": vc_metrics,
            "structural_score":  structural_score,
            "semantic_score":    semantic_score,
        },
        "restrictiveness":      restrictiveness,
        "per_constraint_type":  per_constraint_type,
        "error_analysis": {
            "missing_classes_count":     len(missing_classes),
            "extra_classes_count":       len(extra_classes),
            "missing_pairs_count":       len(missing_pairs),
            "extra_pairs_count":         len(extra_pairs),
            "missing_constraints_count": len(missing_constraints),
            "extra_constraints_count":   len(extra_constraints),
            "top_constraint_mismatches": [
                {"constraintType": ctype, "side": side, "count": count}
                for (ctype, side), count in mismatch_counter.most_common(30)
            ],
            "missing_classes_examples":     _shorten(missing_classes, 50),
            "extra_classes_examples":       _shorten(extra_classes, 50),
            "missing_pairs_examples":       _shorten(
                [{"targetClass": c, "propertyPath": p} for c, p in missing_pairs], 50
            ),
            "extra_pairs_examples":         _shorten(
                [{"targetClass": c, "propertyPath": p} for c, p in extra_pairs], 50
            ),
            "missing_constraints_examples": _shorten(
                [{"targetClass": c, "propertyPath": p, "constraintType": t, "value": v}
                 for c, p, t, v in missing_constraints], 50
            ),
            "extra_constraints_examples":   _shorten(
                [{"targetClass": c, "propertyPath": p, "constraintType": t, "value": v}
                 for c, p, t, v in extra_constraints], 50
            ),
        },
    }


def print_human_summary(result: Dict[str, Any]) -> None:
    m = result["metrics"]
    r = result["restrictiveness"]

    print("\n=== SHACL QUALITY EVALUATION ===\n")

    print("Target classes")
    print(
        f"  Gold={m['target_classes']['gold_count']}  "
        f"Pred={m['target_classes']['pred_count']}  "
        f"TP={m['target_classes']['tp']}  "
        f"P={m['target_classes']['precision']:.4f}  "
        f"R={m['target_classes']['recall']:.4f}  "
        f"F1={m['target_classes']['f1']:.4f}"
    )
    print("Property paths")
    print(
        f"  Gold={m['property_paths']['gold_count']}  "
        f"Pred={m['property_paths']['pred_count']}  "
        f"TP={m['property_paths']['tp']}  "
        f"P={m['property_paths']['precision']:.4f}  "
        f"R={m['property_paths']['recall']:.4f}  "
        f"F1={m['property_paths']['f1']:.4f}"
    )
    print("Value constraints")
    print(
        f"  Gold={m['value_constraints']['gold_count']}  "
        f"Pred={m['value_constraints']['pred_count']}  "
        f"TP={m['value_constraints']['tp']}  "
        f"P={m['value_constraints']['precision']:.4f}  "
        f"R={m['value_constraints']['recall']:.4f}  "
        f"F1={m['value_constraints']['f1']:.4f}"
    )
    print("\nAggregate scores")
    print(f"  Structural score: {m['structural_score']:.4f}")
    print(f"  Semantic score:   {m['semantic_score']:.4f}")

    print("\nRestrictiveness summary")
    print(
        f"  Compared keys={r['total_compared_keys']}  "
        f"Exact={r['exact']} ({r['exact_rate']:.4f})  "
        f"Stronger={r['stronger']} ({r['stronger_rate']:.4f})  "
        f"Weaker={r['weaker']} ({r['weaker_rate']:.4f})  "
        f"Incomparable={r['incomparable']} ({r['incomparable_rate']:.4f})"
    )

    print("\nTop mismatching constraint types")
    for row in result["error_analysis"]["top_constraint_mismatches"][:10]:
        print(f"  {row['constraintType']} [{row['side']}] -> {row['count']}")

    print("")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate generated SHACL shapes against a gold standard."
    )
    parser.add_argument("--gold",   required=True, help="Path to gold-standard SHACL shapes (.ttl)")
    parser.add_argument("--pred",   required=True, help="Path to predicted/generated SHACL shapes (.ttl)")
    parser.add_argument(
        "--output",
        default=os.path.join(_PROJECT_ROOT, "out", "shacl_quality_metrics.json"),
        help="Path to write the JSON evaluation report (default: out/shacl_quality_metrics.json)",
    )
    args = parser.parse_args()

    result = evaluate_shapes(args.gold, args.pred)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print_human_summary(result)
    print(f"Detailed report written to {args.output}")


if __name__ == "__main__":
    main()