#!/usr/bin/env python3
"""
evaluate_sparql_constraints.py

Evaluates sh:SPARQLConstraint shapes by comparing:
  1. era:affectedClass  match  (P / R / F1)
  2. era:affectedProperty match (P / R / F1)
  3. Joint (affectedClass, affectedProperty) pair match (P / R / F1)

Usage:
    python3 src/scripts/evaluate_sparql_constraints.py --gold resources/knowledge/era-shapes.ttl --pred out/generated_shapes/file.ttl
    python3 src/scripts/evaluate_sparql_constraints.py --gold resources/knowledge/era-shapes.ttl --pred out/generated_shapes/file.ttl --output out/report.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Set

from rdflib import Graph, URIRef
from rdflib.namespace import RDF, SH

ERA = "http://data.europa.eu/949/"


# ---------------------------------------------------------------------------
# Paths — anchored to project root so the module works regardless of the
# working directory from which the process is launched.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(path: str) -> Graph:
    g = Graph()
    g.parse(path, format="turtle")
    return g


def _era(name: str) -> URIRef:
    return URIRef(ERA + name)


def _short(uri: str) -> str:
    return uri.split("/")[-1].split("#")[-1]


def _prf1(gold: Set, pred: Set) -> Dict[str, Any]:
    tp = gold & pred
    fp = pred - gold
    fn = gold - pred
    p  = len(tp) / len(pred) if pred else 0.0
    r  = len(tp) / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "gold": len(gold), "pred": len(pred),
        "tp": len(tp), "fp": len(fp), "fn": len(fn),
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
        "missing": sorted(_short(x) for x in fn),
        "extra":   sorted(_short(x) for x in fp),
    }


def _extract(g: Graph) -> List[Dict[str, str]]:
    """
    Extract (uri, affected_class, affected_property) for every SPARQLConstraint.
    If era:affectedProperty is absent, it is inferred from the shape URI:
      e.g. .../accelerationLevelCrossingApplicability → era:accelerationLevelCrossing
    """
    rows = []
    for s in g.subjects(RDF.type, SH.SPARQLConstraint):
        cls  = str(g.value(s, _era("affectedClass"))    or "")
        prop = str(g.value(s, _era("affectedProperty")) or "")

        if not prop:
            local = str(s).split("/")[-1]
            if local.endswith("Applicability"):
                prop = ERA + local[:-len("Applicability")]

        rows.append({
            "uri":               str(s),
            "affected_class":    cls,
            "affected_property": prop,
            "has_metadata":      bool(g.value(s, _era("affectedClass")) or
                                      g.value(s, _era("affectedProperty"))),
        })
    return rows


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(gold_file: str, pred_file: str) -> Dict[str, Any]:
    """
    Compare SPARQLConstraint shapes from pred against gold.
    Returns P/R/F1 for affectedClass, affectedProperty, and their joint pair.
    """
    gold_rows = _extract(_load(gold_file))
    pred_rows = _extract(_load(pred_file))

    gold_classes = {r["affected_class"]    for r in gold_rows if r["affected_class"]}
    pred_classes = {r["affected_class"]    for r in pred_rows if r["affected_class"]}
    gold_props   = {r["affected_property"] for r in gold_rows if r["affected_property"]}
    pred_props   = {r["affected_property"] for r in pred_rows if r["affected_property"]}

    gold_pairs = {f"{_short(r['affected_class'])} / {_short(r['affected_property'])}"
                  for r in gold_rows}
    pred_pairs = {f"{_short(r['affected_class'])} / {_short(r['affected_property'])}"
                  for r in pred_rows}

    return {
        "files": {"gold": gold_file, "pred": pred_file},
        "total": {
            "gold_constraints": len(gold_rows),
            "pred_constraints": len(pred_rows),
        },
        "affected_class":      _prf1(gold_classes, pred_classes),
        "affected_property":   _prf1(gold_props,   pred_props),
        "pair_class_property": _prf1(gold_pairs,   pred_pairs),
    }


# ---------------------------------------------------------------------------
# Human-readable summary
# ---------------------------------------------------------------------------

def print_summary(r: Dict[str, Any]) -> None:
    t  = r["total"]
    cl = r["affected_class"]
    pr = r["affected_property"]
    pa = r["pair_class_property"]

    print("\n=== SPARQL CONSTRAINT — affectedClass / affectedProperty MATCH ===\n")
    print(f"  Gold SPARQLConstraints : {t['gold_constraints']}")
    print(f"  Pred SPARQLConstraints : {t['pred_constraints']}")

    def _row(label: str, m: Dict) -> None:
        print(f"\n{label}")
        print(f"  Gold={m['gold']}  Pred={m['pred']}  "
              f"TP={m['tp']}  FP={m['fp']}  FN={m['fn']}")
        print(f"  P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}")
        if m["missing"]:
            shown = m["missing"][:8]
            rest  = len(m["missing"]) - len(shown)
            print(f"  Missing : {', '.join(shown)}"
                  + (f" ... +{rest} more" if rest else ""))
        if m["extra"]:
            shown = m["extra"][:8]
            rest  = len(m["extra"]) - len(shown)
            print(f"  Extra   : {', '.join(shown)}"
                  + (f" ... +{rest} more" if rest else ""))

    _row("era:affectedClass",                      cl)
    _row("era:affectedProperty",                   pr)
    _row("(affectedClass, affectedProperty) pair", pa)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate era:affectedClass and era:affectedProperty match "
            "in sh:SPARQLConstraint shapes."
        )
    )
    parser.add_argument("--gold", required=True, help="Gold standard TTL")
    parser.add_argument("--pred", required=True, help="Predicted TTL")
    parser.add_argument(
        "--output",
        default=os.path.join(_PROJECT_ROOT, "out", "sparql_metrics.json"),
        help="JSON output path (default: out/sparql_metrics.json)",
    )
    args = parser.parse_args()

    result = evaluate(args.gold, args.pred)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print_summary(result)
    print(f"Detailed report written to {args.output}")


if __name__ == "__main__":
    main()