"""The witness set of a fidelity comparison (evaluation-only).

A comparison is only as good as its witnesses, and witnesses built only from the produced IR never expose a feature the
IR omitted. The set is therefore built from every side that has a structured reading:

    W = cases derived from R (gold adapter reading, evaluation-only)
      U cases derived from I (the IR itself)
      U cases derived from A (adapter reading of a Core artifact)
      U generic boundary witnesses over every path any side walks

The derived cases are the discriminating cases (``semantic_validation.generate_semantic_cases``: empty,
satisfying, violating, mixed, boundary values, logical combinations, values of an EVERY_VALUE path). The generic ones
add what no single side asks for: values in the opposite direction of every path, mixed value kinds and counts, and a
literal at every forward->inverse junction of a sequence path (the inverse-from-literal case). Witnesses are
deduplicated by canonical content in a fixed order; nothing is random or hash-order dependent.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from rdflib import RDF, BNode, Graph, Literal, URIRef
from rdflib.namespace import XSD

from evaluation.metrics.semantic_fidelity import graphs
from text2shacl.semantic_ir.semantics import generate_semantic_cases

ROLES = ("REFERENCE", "IR", "ARTIFACT")
DEFAULT_TARGET = {"kind": "CLASS", "iri": "urn:text2shacl:step19:AnyTarget"}
GENERIC_NS = "urn:text2shacl:step19:generic/"
# What makes a derived case a boundary witness: its description names a bound, a count or a length around one.
_BOUNDARY = ("bound", "the same day", "the day before", "the day after", "a second ", "the same instant",
             "distinct values", "string of length", "the literal", "1 and 2", "2 and 2", "3 and 2")


def _paths(expression, prefix=None) -> List[dict]:
    """Every path the expression walks from the focus (an EVERY_VALUE condition's paths prefixed with its path)."""
    prefix = prefix or []
    found = []
    if not isinstance(expression, dict):
        return found
    for key in ("path", "right_path"):
        if key in expression and expression[key]["steps"]:
            found.append({"steps": prefix + expression[key]["steps"]})
    for operand in expression.get("operands") or []:
        found += _paths(operand, prefix)
    for key in ("condition", "consequence"):
        if key in expression:
            inner = prefix + expression["path"]["steps"] if expression["kind"] == "EVERY_VALUE" else prefix
            found += _paths(expression[key], inner)
    if expression.get("kind") == "VALUE_TYPE" and expression.get("value_kind") == "CLASS":
        steps = prefix + expression["path"]["steps"]
        if steps:
            found.append({"steps": steps, "class_iri": expression["class_iri"]})
    if expression.get("kind") == "CLOSED":
        for prop in expression["declared_properties"] + expression["ignored_properties"]:
            found.append({"steps": prefix + [{"property_iri": prop, "inverse": False}]})
    return found


def _place(steps, value, local, k):
    """The triples putting ``value`` at the end of ``steps`` from the focus; intermediates are fresh IRIs."""
    nodes = [local("focus"), *(local(f"m{k}-{n}") for n in range(1, len(steps))), value]
    return [(nodes[n + 1], URIRef(s["property_iri"]), nodes[n]) if s["inverse"]
            else (nodes[n], URIRef(s["property_iri"]), nodes[n + 1]) for n, s in enumerate(steps)]


def _generic(paths: List[dict], start: int) -> List[dict]:
    """Generic boundary witnesses over the union of paths, in a fixed order."""
    out = []

    def witness(description, build):
        n = start + len(out)
        local = lambda name: URIRef(f"{GENERIC_NS}{n}/{name}")  # noqa: E731
        graph = Graph()
        for triple in build(local):
            graph.add(triple)
        out.append({"witness_id": f"GENERIC:{n:03d}", "source": "GENERIC", "description": description,
                    "graph": graph, "focus": local("focus"), "traits": frozenset(), "boundary": False})

    witness("no value on any path", lambda local: [])
    seen = set()
    for path in paths:
        steps = [{"property_iri": s["property_iri"], "inverse": bool(s["inverse"])} for s in path["steps"]]
        if path.get("class_iri"):  # an instance of the class as an IRI and as a blank node (class x node kind)
            key = json.dumps([steps, path["class_iri"]], sort_keys=True)
            if key not in seen:
                seen.add(key)
                cls = URIRef(path["class_iri"])
                witness(f"an IRI instance of {cls} on the path", lambda local, steps=steps, cls=cls:
                        _place(steps, local("i1"), local, 0) + [(local("i1"), RDF.type, cls)])
                witness(f"a blank-node instance of {cls} on the path", lambda local, steps=steps, cls=cls, n=len(out):
                        _place(steps, BNode(f"gi{n}"), local, 0) + [(BNode(f"gi{n}"), RDF.type, cls)])
            continue
        key = json.dumps(steps, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        literal_ok = not steps[-1]["inverse"]
        name = "/".join(("^" if s["inverse"] else "") + s["property_iri"].rsplit("/", 1)[-1].rsplit("#", 1)[-1]
                        for s in steps)
        rows = [("an IRI", lambda local: [local("v1")]), ("two IRIs", lambda local: [local("v1"), local("v2")]),
                ("three IRIs", lambda local: [local("v1"), local("v2"), local("v3")]),
                ("a blank node", lambda local: [BNode(f"g{len(out)}")])]
        if literal_ok:
            rows += [("a plain literal", lambda local: [Literal("x")]),
                     ("an integer", lambda local: [Literal("1", datatype=XSD.integer)]),
                     ("an IRI and a literal", lambda local: [local("v1"), Literal("x")])]
        for label, values in rows:
            witness(f"{label} on {name}", lambda local, values=values, steps=steps:
                    [t for k, v in enumerate(values(local)) for t in _place(steps, v, local, k)])
        flipped = [{**s, "inverse": not s["inverse"]} for s in steps]
        witness(f"an IRI on {name} in the opposite direction",
                lambda local, flipped=flipped: _place(flipped, local("v1"), local, 0))
        for i in range(len(steps) - 1):
            if not steps[i]["inverse"] and steps[i + 1]["inverse"]:
                def junction(local, i=i, steps=steps):
                    joint = Literal(f"j{i}")
                    head = _place(steps[:i + 1], joint, local, 0)
                    tail_start = local(f"s{i}")
                    triples = head + [(tail_start, URIRef(steps[i + 1]["property_iri"]), joint)]
                    node = tail_start
                    for n, s in enumerate(steps[i + 2:]):
                        nxt = local(f"t{i}-{n}")
                        triples.append((nxt, URIRef(s["property_iri"]), node) if s["inverse"]
                                       else (node, URIRef(s["property_iri"]), nxt))
                        node = nxt
                    return triples
                witness(f"a literal at the forward->inverse junction {i} of {name}", junction)
    return out


def _derived(role: str, semantics) -> List[dict]:
    out = []
    for n, (expression, target) in enumerate(semantics.witness_sources):
        try:
            case_set = generate_semantic_cases({"constraint_id": "W", "expression": expression}, target or DEFAULT_TARGET)
        except Exception:  # noqa: BLE001 - a reading the case builder cannot use only costs its witnesses
            continue
        for case in case_set["cases"]:
            description = case["description"]
            prefix = f"{role[0].lower()}{n}{case['case_id'].replace('-', '')}"
            out.append({"witness_id": f"{role}:{n}:{case['case_id']}", "source": role, "description": description,
                        "graph": graphs.relabel_blank_nodes(case["data_graph"], prefix), "focus": case["focus_node"], "traits": case["traits"],
                        "boundary": any(b in description for b in _BOUNDARY)})
    return out


def witness_set(roles: Dict[str, Optional[object]], generic: bool = True) -> List[dict]:
    """The deduplicated witnesses of the given semantic objects (``{"REFERENCE": R, "IR": I, "ARTIFACT": A}``, any
    subset), each with a canonical ``key``."""
    candidates, paths = [], []
    for role in ROLES:
        semantics = roles.get(role)
        if semantics is None:
            continue
        candidates += _derived(role, semantics)
        for expression, _ in semantics.witness_sources:
            paths += _paths(expression)
    if generic:
        candidates += _generic(paths, 0)
    unique, seen = [], set()
    for witness in candidates:
        key = graphs.canonical(witness["graph"], witness["focus"])
        if not str(witness["focus"]).startswith(("urn:text2shacl:case:", GENERIC_NS)):  # a NODE target's focus is meaningful
            key += "\nFOCUS " + witness["focus"].n3()
        if key in seen:
            continue
        seen.add(key)
        witness["key"] = key
        unique.append(witness)
    return unique
