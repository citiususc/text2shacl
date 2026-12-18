"""Simple, demonstrable contradictions between the active constraints of a document — a deterministic,
non-destructive diagnostic.

One check, by design: CARDINALITY. For the focus nodes of one target, the constraints on one property path that apply
to them UNCONDITIONALLY and TOGETHER are combined: the largest ``sh:minCount`` against the smallest ``sh:maxCount``.
When the lower bound exceeds the upper one, a focus node subject to both cannot satisfy them together — a
DEMONSTRATED contradiction, reported with the constraints, shapes, target, path, values and scope.

Only what is unambiguously conjunctive is compared (never a false positive):

* the property shapes reachable from a root NodeShape through ``sh:property``, and through the members of an
  ``sh:and`` list at the root (each member applies to the same focus node) — never through ``sh:or`` / ``sh:xone``
  (alternatives), ``sh:not``, ``sh:node`` of a property shape (it constrains the values, not the focus) or a
  qualified value shape (``sh:qualifiedMinCount`` counts conforming values only, not all values);
* roots with exactly the same target declarations (the same ``sh:target*`` predicate and object set) — no class
  hierarchy or overlap reasoning: different targets are never compared;
* paths that are IRIs (a predicate path) — the same full IRI, never the same local name; other paths are skipped;
* neither the root, an ``sh:and`` member nor the property shape is ``sh:deactivated true``.

The document is never changed and its validity is not touched: a document can be formally valid and a target can have
no instance — then every graph conforms. The contradiction is about focus nodes subject to both constraints only.
LIMITATION: this is no satisfiability check (no other component, logic or reasoner).
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional

from rdflib import RDF, SH, BNode, Graph, Literal, URIRef
from rdflib.collection import Collection

_TARGETS = (SH.targetClass, SH.targetNode, SH.targetSubjectsOf, SH.targetObjectsOf)
POLICY = ("diagnostic only: reported in the result (document_diagnostics.contradictions); the document, its "
          "validation, the approval of its constraints and the run status (READY / REVIEW_REQUIRED / FAILED) are "
          "unchanged; a person reviews it")
LIMITATION = "no formal satisfiability check: only demonstrable sh:minCount / sh:maxCount conflicts are detected"


def _deactivated(graph: Graph, node) -> bool:
    return any(isinstance(v, Literal) and v.toPython() is True for v in graph.objects(node, SH.deactivated))


def _integer(graph: Graph, node, predicate) -> Optional[int]:
    values = [v.toPython() for v in graph.objects(node, predicate) if isinstance(v, Literal)]
    numbers = [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
    return min(numbers) if predicate == SH.maxCount and numbers else max(numbers) if numbers else None


def _conjunctive_property_shapes(graph: Graph, root) -> List:
    """The property shapes applying to every focus node of ``root``: its own, and those of its ``sh:and`` members."""
    shapes, holders = [], [root]
    for lst in graph.objects(root, SH["and"]):
        try:
            holders += [m for m in Collection(graph, lst) if not _deactivated(graph, m)]
        except Exception:  # a malformed list: nothing is inferred from it
            continue
    for holder in holders:
        shapes += [p for p in graph.objects(holder, SH.property) if not _deactivated(graph, p)]
    return shapes


def cardinality_contradictions(graph: Graph, owners: Optional[Mapping[str, str]] = None) -> List[dict]:
    """The demonstrated cardinality contradictions of ``graph``. ``owners`` maps a root shape IRI to its constraint id
    (``integration_report.shape_iris`` inverted); roots without an owner are reported by IRI."""
    owners = owners or {}
    groups: Dict[tuple, Dict[str, dict]] = {}
    for root in sorted({s for s in graph.subjects(RDF.type, SH.NodeShape)}, key=str):
        targets = tuple(sorted((str(p), str(o)) for p in _TARGETS for o in graph.objects(root, p)))
        if not targets or _deactivated(graph, root):
            continue
        for prop in _conjunctive_property_shapes(graph, root):
            path = graph.value(prop, SH.path)
            if not isinstance(path, URIRef):
                continue  # only predicate paths are compared (same full IRI)
            low, high = _integer(graph, prop, SH.minCount), _integer(graph, prop, SH.maxCount)
            if low is None and high is None:
                continue
            bounds = groups.setdefault((targets, str(path)), {})
            source = {"constraint_id": owners.get(str(root)), "root_shape": str(root),
                      "property_shape": None if isinstance(prop, BNode) else str(prop)}
            if low is not None and ("lower" not in bounds or low > bounds["lower"]["value"]):
                bounds["lower"] = {"value": low, **source}
            if high is not None and ("upper" not in bounds or high < bounds["upper"]["value"]):
                bounds["upper"] = {"value": high, **source}
    findings = []
    for (targets, path), bounds in sorted(groups.items()):
        lower, upper = bounds.get("lower"), bounds.get("upper")
        if lower and upper and lower["value"] > upper["value"]:
            findings.append({
                "kind": "CARDINALITY_CONTRADICTION", "status": "DEMONSTRATED",
                "targets": [{"predicate": p, "object": o} for p, o in targets], "path": path,
                "lower_bound": {"component": "sh:minCount", **lower},
                "upper_bound": {"component": "sh:maxCount", **upper},
                "constraint_ids": sorted({c for c in (lower["constraint_id"], upper["constraint_id"]) if c}),
                "scope": (f"a focus node of this target subject to both constraints needs at least {lower['value']} "
                          f"and at most {upper['value']} values of the path: it cannot satisfy both. A graph without "
                          f"such focus nodes conforms; the document stays valid and unchanged."),
            })
    return findings
