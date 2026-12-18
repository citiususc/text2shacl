"""A mechanical Turtle writer for Core plans, for tests only.

It writes a ``ConstraintPlan``'s Core plan as a minimal SHACL shapes graph so
tests can check a lowering's meaning with pyshacl. It is a stand-in, not the
future CoreGenerator: no shape IRIs, prefixes, messages or provenance.
"""

import json

from pyshacl import validate
from rdflib import Graph

XSD = "http://www.w3.org/2001/XMLSchema#"


def _iri(iri):
    return f"<{iri}>"


def _literal(literal):
    return f'"{literal["lexical_form"]}"' + (f"^^<{literal['datatype_iri']}>" if literal["datatype_iri"] else "")


def _value(value):
    """A CoreValue: an IRI or a literal."""
    return _iri(value["iri"]) if "iri" in value else _literal(value)


def _path(core_path):
    steps = [f"[ sh:inversePath {_iri(s['property_iri'])} ]" if s["inverse"] else _iri(s["property_iri"])
             for s in core_path["steps"]]
    return steps[0] if len(steps) == 1 else f"( {' '.join(steps)} )"


_PREDICATES = {"MIN_COUNT": "sh:minCount", "MAX_COUNT": "sh:maxCount", "CLASS": "sh:class", "DATATYPE": "sh:datatype",
               "MIN_LENGTH": "sh:minLength", "MAX_LENGTH": "sh:maxLength", "PATTERN": "sh:pattern",
               "MIN_EXCLUSIVE": "sh:minExclusive", "MIN_INCLUSIVE": "sh:minInclusive",
               "MAX_EXCLUSIVE": "sh:maxExclusive", "MAX_INCLUSIVE": "sh:maxInclusive",
               "LESS_THAN": "sh:lessThan", "LESS_THAN_OR_EQUALS": "sh:lessThanOrEquals", "DISJOINT": "sh:disjoint",
               "HAS_VALUE": "sh:hasValue"}


def _component(c):
    if c["component"] == "IN":
        return f"sh:in ( {' '.join(_value(v) for v in c['values'])} )"
    if c["component"] == "NOT":
        return f"sh:not [ {_body(c['shape'])} ]"
    value = (c["count"] if "count" in c else _iri(c["iri"]) if "iri" in c
             else json.dumps(c["pattern"]) if "pattern" in c else _value(c["value"]) if "value" in c
             else _literal(c["literal"]))
    return f"{_PREDICATES[c['component']]} {value}"


def _body(shape):
    if shape["shape"] == "LOGICAL":
        operands = [f"[ {_body(o)} ]" for o in shape["operands"]]
        if shape["operator"] == "NOT":
            return f"sh:not {operands[0]}"
        return f"sh:{shape['operator'].lower()} ( {' '.join(operands)} )"
    parts = ([f"sh:path {_path(shape['path'])}"] if shape["shape"] == "PROPERTY" else []) + \
            [_component(c) for c in shape["components"]]
    return " ; ".join(parts)


def shapes_turtle(result):
    root = result["core_plan"]
    body = f"sh:property [ {_body(root)} ]" if root["shape"] == "PROPERTY" else _body(root)
    return (f"@prefix sh: <http://www.w3.org/ns/shacl#> .\n"
            f"<urn:shape> a sh:NodeShape ; sh:targetClass {_iri(result['target']['iri'])} ; {body} .")


def conforms(result, data, namespace):
    """Does ``data`` (Turtle, with ``ex:`` bound to ``namespace``) conform to the plan?"""
    data_graph = Graph().parse(data=f"@prefix ex: <{namespace}> . @prefix xsd: <{XSD}> .\n{data}", format="turtle")
    return validate(data_graph, shacl_graph=Graph().parse(data=shapes_turtle(result), format="turtle"))[0]
