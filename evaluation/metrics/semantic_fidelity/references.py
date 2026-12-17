"""Reference semantics R (evaluation-only): executable gold SHACL, isolated per unit, and its alignment with Text2SHACL's
atomic constraints.

The executable gold SHACL is the reference. The gold->IR adapter (``tests/support/gold_ir_adapter.py``) is used only to build
witnesses and to inspect features, never as the reference itself (a translation layer is not ground truth).

A gold *unit* is one top-level constraint of a target shape (one ``sh:property``, one node-level parameter; ``sh:closed``
with its ignored properties and its declared property paths counts once), the same split as the adapter's
``constraint_units``. Each unit is isolated as its own executable shapes graph: a fresh root carrying the unit, the
shape's targets and the closure of what the unit refers to, so an unrelated gold unit never makes R false.

Alignment (``align``) is the connected components of the bipartite graph between Text2SHACL constraints and gold units that
share an anchor (a property IRI of a path, CLOSED for closedness, FOCUS_TYPE for a type test of the focus itself). It
is a deterministic, gold-derived structural heuristic, recorded as such in every result.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from pyshacl import validate
from rdflib import RDF, SH, BNode, Graph, Literal, URIRef

from evaluation.metrics.semantic_fidelity import graphs
from evaluation.metrics.semantic_fidelity.semantics import ShaclSemantics, path_properties

# Repository-only adapter: neither evaluation/ nor tests/ is distributed.
from tests.support import gold_ir_adapter as adapter  # noqa: E402

isolate = graphs.isolate
REFERENCE_NS = "urn:text2shacl:step19:reference/"
# SHACL Core + SHACL-SPARQL vocabulary a shapes graph may use; any other sh: term (e.g. sh:shape) is not SHACL.
SHACL_TERMS = {SH[t] for t in (
    "NodeShape", "PropertyShape", "Shape", "path", "inversePath", "alternativePath", "zeroOrMorePath", "oneOrMorePath",
    "zeroOrOnePath", "targetClass", "targetNode", "targetSubjectsOf", "targetObjectsOf", "class", "datatype",
    "nodeKind", "minCount", "maxCount", "minExclusive", "minInclusive", "maxExclusive", "maxInclusive", "minLength",
    "maxLength", "pattern", "flags", "languageIn", "uniqueLang", "equals", "disjoint", "lessThan", "lessThanOrEquals",
    "not", "and", "or", "xone", "node", "property", "qualifiedValueShape", "qualifiedMinCount", "qualifiedMaxCount",
    "qualifiedValueShapesDisjoint", "closed", "ignoredProperties", "hasValue", "in", "name", "description", "order",
    "group", "defaultValue", "message", "severity", "deactivated", "sparql", "select", "ask", "prefixes", "declare",
    "prefix", "namespace", "SPARQLConstraint", "Violation", "Warning", "Info", "IRI", "BlankNode", "Literal",
    "BlankNodeOrIRI", "BlankNodeOrLiteral", "IRIOrLiteral", "PrefixDeclaration")}
_SHAPE_REFERENCES = (SH.node, SH["not"], SH.property, SH.qualifiedValueShape)
_SHAPE_LISTS = (SH["and"], SH["or"], SH.xone)
_LISTS = (*_SHAPE_LISTS, SH["in"], SH.ignoredProperties, SH.languageIn)
FOCUS_TYPE, CLOSED = "FOCUS_TYPE", "CLOSED"
MODIFIERS = frozenset({"flags", "deactivated"})


def structural_reading(graph: Graph, root) -> Tuple[Optional[dict], Optional[str]]:
    """The adapter's IR reading of a root shape (for witnesses only), or (None, why not)."""
    reader = adapter.Reader(graph, adapter.AFTER_STEP_10)
    try:
        nodes = reader.shape(root)
    except adapter.Gap as gap:
        return None, f"{gap.family}: {gap.detail}"
    except Exception as exc:  # noqa: BLE001 - an unreadable shape only costs witnesses
        return None, f"unreadable: {type(exc).__name__}"
    if not nodes:
        return None, None
    return (nodes[0] if len(nodes) == 1 else {"kind": "LOGICAL", "operator": "AND", "operands": nodes,
                                              "mention_ids": [], "supporting_fact_ids": []}), None


def malformation(gold: Graph, isolated: Graph) -> Optional[str]:
    """Why an isolated reference is not well-formed SHACL (every problem, sorted), or None. Checks what pySHACL would
    silently accept (a shape referred to but never defined, a non-SHACL sh: term, a non-list list value) and then
    SHACL-SHACL (pySHACL's meta-validation)."""
    problems = set()
    for s, p, o in isolated:
        if str(p).startswith(graphs.SHACL_NS) and p not in SHACL_TERMS:
            problems.add(f"sh:{str(p)[len(graphs.SHACL_NS):]} is not a SHACL term")
        if p in _SHAPE_REFERENCES and isinstance(o, URIRef) and not graphs.is_shape_node(gold, o):
            problems.add(f"the shape {o} is referred to but not defined")
        if p in _LISTS:
            items = graphs.list_items(isolated, o)
            if items is None:
                problems.add(f"the value of sh:{str(p)[len(graphs.SHACL_NS):]} is not a SHACL list")
            elif p in _SHAPE_LISTS:
                problems |= {f"the shape {m} is referred to but not defined" for m in items
                             if isinstance(m, URIRef) and not graphs.is_shape_node(gold, m)}
    for s in set(isolated.subjects(SH.ignoredProperties, None)):
        if len(list(isolated.objects(s, SH.ignoredProperties))) > 1:
            problems.add("several sh:ignoredProperties values on one shape")
    if not problems:
        try:
            with graphs.quiet_engine():
                validate(Graph(), shacl_graph=isolated, meta_shacl=True)
        except Exception as exc:  # noqa: BLE001
            problems.add(f"SHACL-SHACL: {type(exc).__name__}")
    return "; ".join(sorted(problems)) or None


def _isolated_unit(gold: Graph, shape, predicate, obj, k: int) -> Tuple[Graph, URIRef]:
    """A fresh root carrying one unit of ``shape`` (and the shape's targets), isolated by its shape closure: what the
    unit refers to as a shape, list or path, never what it names as a value."""
    root = URIRef(f"{REFERENCE_NS}{k:02d}")
    work = Graph()
    work += gold
    work.add((root, RDF.type, SH.NodeShape))
    for p in graphs.TARGETS:
        for target in gold.objects(shape, p):
            work.add((root, p, target))
    if graphs.implicit_class_target(gold, shape):  # the shape is also a class: its implicit target, made explicit
        work.add((root, SH.targetClass, shape))
    work.add((root, predicate, obj))
    for modifier in gold.objects(shape, SH.deactivated):  # a deactivated shape states nothing, in every unit
        work.add((root, SH.deactivated, modifier))
    if predicate == SH.pattern:  # sh:flags modifies the shape's sh:pattern
        for flags in gold.objects(shape, SH.flags):
            work.add((root, SH.flags, flags))
    if predicate == SH.property and (obj, SH.qualifiedValueShapesDisjoint, None) in gold:
        # a disjoint qualified unit reads its siblings' qualified value shapes: keep them, imposing nothing themselves
        for n, sibling in enumerate(sorted(gold.objects(shape, SH.property), key=str)):
            qualified = gold.value(sibling, SH.qualifiedValueShape)
            if sibling == obj or qualified is None:
                continue
            kept = BNode(f"step19sib{k}x{n}")
            work.add((root, SH.property, kept))
            work.add((kept, SH.path, gold.value(sibling, SH.path)))
            work.add((kept, SH.qualifiedValueShape, qualified))
            work.add((kept, SH.qualifiedMinCount, Literal(0)))
    if predicate == SH.closed:  # closedness reads the shape's ignored properties and its declared property paths
        for ignored in gold.objects(shape, SH.ignoredProperties):
            work.add((root, SH.ignoredProperties, ignored))
        for n, prop in enumerate(sorted(gold.objects(shape, SH.property), key=str)):
            path = gold.value(prop, SH.path)
            if path is None:
                continue
            declared = BNode(f"step19decl{k}x{n}")
            work.add((root, SH.property, declared))
            work.add((declared, SH.path, path))
    out = graphs.isolate(work, [root])
    for prefix, ns in gold.namespaces():
        out.bind(prefix, ns, override=False)
    return out, root


def unit_anchors(isolated: Graph, root, predicate) -> set:
    if predicate == SH.closed:
        return {CLOSED}
    if predicate in (SH["class"], SH.datatype, SH.nodeKind):
        return {FOCUS_TYPE}
    anchors = set()
    for path in isolated.objects(None, SH.path):
        anchors |= path_properties(isolated, path)
    for p in (SH.lessThan, SH.lessThanOrEquals, SH.equals, SH.disjoint):
        anchors |= {str(o) for o in isolated.objects(None, p) if isinstance(o, URIRef)}
    return anchors


def reference_units(gold: Graph) -> List[Dict]:
    """Every unit of every target shape of a gold graph, isolated and executable, with its assessability."""
    units, k = [], 0
    for shape in graphs.target_shapes(gold):
        for name, obj in adapter.constraint_units(gold, shape):
            if name in MODIFIERS:  # kept with the constraints they modify, never a unit of their own
                continue
            predicate = SH[name]
            isolated, root = _isolated_unit(gold, shape, predicate, obj, k)
            problem = malformation(gold, isolated)
            semantics = ShaclSemantics(isolated, roots=[root], label="R")
            units.append({"unit_id": f"U{k:02d}", "shape": str(shape), "predicate": f"sh:{name}",
                          "root": str(root), "graph": isolated, "semantics": semantics,
                          "targets": semantics.targets, "vocabulary": semantics.vocabulary,
                          "anchors": unit_anchors(isolated, root, predicate), "assessable": problem is None,
                          "reason": "MALFORMED_REFERENCE" if problem else None, "detail": problem,
                          "witness_limitations": semantics.witness_limitations})
            k += 1
    return units


def substituted(unit: Dict, old: str, new: str) -> ShaclSemantics:
    """A unit with one property IRI replaced by another (the linking-substitution probe; evaluation-only)."""
    graph = Graph()
    old_term, new_term = URIRef(old), URIRef(new)
    for triple in unit["graph"]:
        graph.add(tuple(new_term if term == old_term else term for term in triple))
    return ShaclSemantics(graph, roots=[unit["root"]], label="R")


def combined(units: List[Dict], label: str = "R") -> ShaclSemantics:
    """The conjunction of several isolated units: one shapes graph, every unit's root a root."""
    graph = Graph()
    for unit in units:
        graph += unit["graph"]
    return ShaclSemantics(graph, roots=[unit["root"] for unit in units], label=label)


# -- anchors of Text2SHACL constraints and alignment -------------------------------------------------------------------

def ir_anchors(expression: dict) -> set:
    """Property IRIs of every path an IR walks; CLOSED for closedness; FOCUS_TYPE for a type test of the focus."""
    out = set()

    def walk(node, top):
        if not isinstance(node, dict):
            return
        kind = node.get("kind")
        if kind == "CLOSED":
            out.add(CLOSED)
            return
        if kind == "VALUE_TYPE" and top and not node["path"]["steps"]:
            out.add(FOCUS_TYPE)
        for key in ("path", "right_path"):
            for step in (node.get(key) or {}).get("steps", []):
                out.add(step["property_iri"])
        for operand in node.get("operands") or []:
            walk(operand, top)
        for key in ("condition", "consequence"):
            if key in node:
                walk(node[key], top and kind != "EVERY_VALUE")
    walk(expression, True)
    return out


def shacl_anchors(graph: Graph, root) -> set:
    """The anchors of an artifact (for a constraint without an IR): its path properties, CLOSED, FOCUS_TYPE, and the
    IRIs written in its SPARQL queries."""
    from text2shacl.generation.sparql.inspection import inspect_sparql_query
    sub = graphs.isolate(graph, [URIRef(root)])
    anchors = set()
    for path in sub.objects(None, SH.path):
        anchors |= path_properties(sub, path)
    for p in (SH.lessThan, SH.lessThanOrEquals, SH.equals, SH.disjoint):
        anchors |= {str(o) for o in sub.objects(None, p) if isinstance(o, URIRef)}
    if (URIRef(root), SH.closed, None) in sub:
        anchors.add(CLOSED)
    if any((URIRef(root), p, None) in sub for p in (SH["class"], SH.datatype, SH.nodeKind)):
        anchors.add(FOCUS_TYPE)
    for query in sub.objects(None, SH.select):
        try:
            anchors |= set(inspect_sparql_query(str(query))["iris"])
        except Exception:  # noqa: BLE001
            pass
    return anchors


def align(units: List[Dict], owners: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """Groups of (constraints, units) sharing anchors, transitively; and the units no constraint claims."""
    parent: Dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for owner in owners:
        for unit in units:
            if owner["anchors"] & unit["anchors"]:
                parent[find("C:" + owner["constraint_id"])] = find("U:" + unit["unit_id"])
    groups: Dict[str, Dict] = {}
    for owner in owners:
        key = "C:" + owner["constraint_id"]
        if key in parent:
            groups.setdefault(find(key), {"constraints": [], "units": []})["constraints"].append(owner["constraint_id"])
    for unit in units:
        key = "U:" + unit["unit_id"]
        if key in parent and find(key) in groups:
            groups[find(key)]["units"].append(unit["unit_id"])
    ordered = sorted(groups.values(), key=lambda g: g["units"][0])
    claimed = {u for g in ordered for u in g["units"]}
    return ordered, [unit for unit in units if unit["unit_id"] not in claimed]
