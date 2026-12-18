"""What the structured Semantic IR can represent, and that it rejects what it cannot.

    python tests/unit/semantic_ir/test_semantic_ir_representability.py

The question is representability, not grounding or compilation: once a requirement's meaning is known, can the
IR state it without falling back to Direct / SPARQL for want of a construct? Hand-built IR (the shape the Grounder
materialises) is checked against the IR contract (``generation/semantic_ir.validate_semantic_expression``), the registry
mapping (``registry_classification.classify``) and the planner's boundary; executed gold shapes
(``semantic_ir_cases.py``, verbatim) are read by the test-side adapter ``gold_ir_adapter.py``.
"""

import copy
import json
import os
import sys
import typing

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import Graph  # noqa: E402

import tests.support.gold_ir_adapter as gold_ir_adapter  # noqa: E402
from tests.fixtures.shacl.semantic_ir_cases import GOLD  # noqa: E402
from text2shacl.shacl.constraint_registry import load_constraint_registry  # noqa: E402
from text2shacl.workflows import state# noqa: E402
from text2shacl.generation.planning.planner import (  # noqa: E402
    PlanningFailure,
    plan_constraint,
)
from text2shacl.understanding.grounding import registry_classification# noqa: E402

try:  # the IR contract; before it, the checks that need it fail (never crash the suite)
    from text2shacl.semantic_ir import models as semantic_ir# noqa: E402
except ImportError:
    semantic_ir = None

CHECKS = []
EX = "http://example.org/lib#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
COMPARISON_OPERATORS = (">", ">=", "<", "<=", "=", "!=")
XSD = "http://www.w3.org/2001/XMLSchema#"
REGISTRY = load_constraint_registry()


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


# -- IR builders (the Grounder's materialised form) ------------------------------------------------------------

def step(name, inverse=False):
    return {"property_iri": EX + name, "inverse": inverse, "mention_id": None, "supporting_fact_ids": []}


def path(*names):
    return {"steps": [step(n) for n in names]}


FOCUS = {"steps": []}


def node(kind, **fields):
    return {"kind": kind, **fields, "mention_ids": [], "supporting_fact_ids": []}


def literal(form, datatype="INTEGER"):
    return {"lexical_form": form, "datatype": datatype}


def card(low=None, high=None, at="author"):
    return node("CARDINALITY", path=path(at), **{k: v for k, v in (("min_count", low), ("max_count", high))
                                                if v is not None})


def datatype(name, on=None):
    return node("VALUE_TYPE", path=on if on is not None else path("code"), value_kind="DATATYPE", datatype=name)


def klass(iri=EX + "Person", on=None):
    return node("VALUE_TYPE", path=on if on is not None else path("author"), value_kind="CLASS", class_iri=iri)


def node_kind(kind, on=None):
    return node("VALUE_TYPE", path=on if on is not None else path("author"), value_kind="NODE_KIND", node_kind=kind)


def compare(operator, right, at="age"):
    key = "right_path" if isinstance(right, dict) and "steps" in right else "right_literal"
    return node("COMPARISON", path=path(at), operator=operator, **{key: right})


def logical(operator, *operands):
    return node("LOGICAL", operator=operator, operands=list(operands))


def closed(declared=(), ignored=(RDF_TYPE,)):
    return node("CLOSED", declared_properties=list(declared), ignored_properties=list(ignored))


def every_value(on, condition):
    return node("EVERY_VALUE", path=on, condition=condition)


def meaning(expression, constraint_id="C1"):
    return {"constraint_id": constraint_id,
            "focus": {"entity_iri": EX + "Book", "mention_id": None, "supporting_fact_ids": [], "target_kind": "CLASS",
                      "origin": "EXPLICIT_MENTION"},
            "expression": expression,
            "provenance": {"entity_iris": [EX + "Book"], "mention_ids": [], "fact_ids": []}}


# -- probes -----------------------------------------------------------------------------------------------------

def problem(expression, **options):
    """None when the IR contract accepts ``expression``; else (code, expression_path). Without the contract
    (before) every probe answers "no_ir_contract", which no check accepts."""
    if semantic_ir is None:
        return ("no_ir_contract", None)
    try:
        semantic_ir.validate_semantic_expression(expression, **options)
    except semantic_ir.SemanticIRError as exc:
        return (exc.code, exc.expression_path)
    except Exception as exc:  # a crash is not a structural rejection
        return ("crash", f"{type(exc).__name__}: {exc}")
    return None


def valid(expression, **options):
    return problem(expression, **options) is None


def rejected(expression, code=None, at=None, **options):
    found = problem(expression, **options)
    return found is not None and found[0] not in ("no_ir_contract", "crash") and (code is None or found[0] == code) \
        and (at is None or found[1] == at)


def uses(expression):
    try:
        classified = registry_classification.classify(meaning(expression), REGISTRY)
    except Exception as exc:
        return [("unclassified", type(exc).__name__, str(exc))]
    return [(u["type_id"], u["expression_path"], u["role"]) for u in classified["type_uses"]]


def types(expression):
    return [u[0] for u in uses(expression)]


def planned(expression):
    """The planner's answer: ("PLANNED", implementation, plan) or ("FAILURE", type, message) or ("CRASH", ...).
    An IR the classification cannot read still goes to the planner, which must refuse it itself."""
    sc = meaning(expression)
    try:
        classification = registry_classification.classify(sc, REGISTRY)
    except Exception:
        classification = {"constraint_id": "C1", "type_uses": [], "context_profiles": []}
    try:
        plan = plan_constraint(sc, classification, REGISTRY, {"implementation_preference": "AUTO"})
    except PlanningFailure as failure:
        return ("FAILURE", failure.type, str(failure))
    except Exception as exc:
        return ("CRASH", type(exc).__name__, str(exc))
    return ("PLANNED", plan["implementation"], plan)


def components(plan):
    found = []

    def walk(shape):
        if shape["shape"] == "LOGICAL":
            found.append(shape["operator"])
            for operand in shape["operands"]:
                walk(operand)
            return
        for component in shape["components"]:
            found.append(component["component"])
            if component["component"] == "NOT":
                walk(component["shape"])
    walk(plan["core_plan"])
    return found


def gold_units(case, features=gold_ir_adapter.AFTER_STEP_10):
    graph = Graph().parse(data=GOLD[case], format="turtle")
    return [unit for shape in gold_ir_adapter.target_shapes(graph)
            for unit in gold_ir_adapter.read_shape(graph, shape, features)["units"]]


# -- A: primitives ----------------------------------------------------------------------------------------------

def primitive_checks():
    integer = datatype("INTEGER")
    check("A1 datatype xsd:integer is IR (VALUE_TYPE DATATYPE INTEGER), registry datatype, Core sh:datatype "
          "xsd:integer", valid(integer) and types(integer) == ["datatype"]
          and planned(integer)[1] == "CORE" and planned(integer)[2]["core_plan"]["components"]
          == [{"component": "DATATYPE", "iri": XSD + "integer"}])
    for name, iri in (("FLOAT", XSD + "float"), ("DOUBLE", XSD + "double"), ("ANY_URI", XSD + "anyURI"),
                      ("LANG_STRING", "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString")):
        check(f"A1 VALUE_TYPE may require datatype {name} ({iri}), a registry datatype use",
              valid(datatype(name)) and types(datatype(name)) == ["datatype"]
              and getattr(state, "VALUE_DATATYPE_IRIS", {}).get(name) == iri)
    check("A1 the literal datatypes stay the six Text2SHACL can type and write (a literal is never FLOAT or LANG_STRING: "
          "no lexical rule, no language tag)",
          tuple(state.DATATYPE_NAMES) == ("STRING", "INTEGER", "DECIMAL", "BOOLEAN", "DATE", "DATETIME")
          and rejected(compare(">=", literal("1.5", "FLOAT")), "invalid_literal")
          and rejected(node("REQUIRED_VALUE", path=path("t"), value=literal("x", "LANG_STRING")), "invalid_literal"))
    check("A1 a datatype must be a datatype name of the IR: an IRI, a lower-case name or a number is refused",
          rejected(datatype(XSD + "integer"), "invalid_field") and rejected(datatype("integer"), "invalid_field")
          and rejected(datatype(3), "invalid_field"))

    person = klass()
    check("A2 class ex:Person is IR (VALUE_TYPE CLASS), registry class-membership, Core sh:class",
          valid(person) and types(person) == ["class-membership"]
          and planned(person)[2]["core_plan"]["components"] == [{"component": "CLASS", "iri": EX + "Person"}])
    check("A2 a class must be an IRI", rejected(klass("Person"), "invalid_iri") and rejected(klass(None), "invalid_iri"))

    literal_kind = node_kind("LITERAL")
    check("A3 nodeKind Literal is IR (VALUE_TYPE NODE_KIND LITERAL) and the registry's node-kind",
          valid(literal_kind) and types(literal_kind) == ["node-kind"])
    check("A3 the six SHACL node kinds, each with its sh: IRI",
          getattr(state, "NODE_KIND_IRIS", None) == {
              "IRI": "http://www.w3.org/ns/shacl#IRI", "BLANK_NODE": "http://www.w3.org/ns/shacl#BlankNode",
              "LITERAL": "http://www.w3.org/ns/shacl#Literal",
              "BLANK_NODE_OR_IRI": "http://www.w3.org/ns/shacl#BlankNodeOrIRI",
              "BLANK_NODE_OR_LITERAL": "http://www.w3.org/ns/shacl#BlankNodeOrLiteral",
              "IRI_OR_LITERAL": "http://www.w3.org/ns/shacl#IRIOrLiteral"}
          and all(valid(node_kind(k)) for k in getattr(state, "NODE_KIND_IRIS", {})))
    check("A3 an unknown node kind is refused", rejected(node_kind("RESOURCE"), "invalid_field"))
    both = logical("AND", node_kind("LITERAL", path("name")), datatype("STRING", path("name")))
    check("A3 datatype, class and nodeKind stay three constructs: Literal + xsd:string is two VALUE_TYPE nodes, "
          "classified node-kind and datatype",
          valid(both) and types(both) == ["conjunction", "node-kind", "datatype"])
    conflated = [
        node("VALUE_TYPE", path=path("a"), value_kind="NODE_KIND", node_kind="LITERAL", datatype="STRING"),
        node("VALUE_TYPE", path=path("a"), value_kind="DATATYPE", datatype="STRING", class_iri=EX + "P"),
        node("VALUE_TYPE", path=path("a"), value_kind="CLASS", node_kind="IRI"),
        node("VALUE_TYPE", path=path("a"), value_kind="DATATYPE", datatype="LITERAL"),
        node("VALUE_TYPE", path=path("a"), value_kind="NODE_KIND", node_kind="STRING"),
    ]
    check("A3 a VALUE_TYPE carries exactly the field of its value_kind: no node kind as a datatype, no datatype "
          "beside a class", all(rejected(c) for c in conflated))

    pattern = node("STRING_FORM", path=path("isbn"), pattern="^[0-9\\-]+$")
    check("A4 pattern is IR (STRING_FORM), kept literally (backslashes and all), registry pattern",
          valid(pattern) and types(pattern) == ["pattern"]
          and planned(pattern)[2]["core_plan"]["components"] == [{"component": "PATTERN", "pattern": "^[0-9\\-]+$"}])
    check("A4 a pattern is a non-empty string and a regular expression, never a number or a term",
          rejected(node("STRING_FORM", path=path("a"), pattern=5), "invalid_field")
          and rejected(node("STRING_FORM", path=path("a"), pattern=""), "invalid_field")
          and rejected(node("STRING_FORM", path=path("a"), pattern={"iri": EX + "x"}), "invalid_field")
          and rejected(node("STRING_FORM", path=path("a"), pattern="(unclosed"), "invalid_field"))

    lengths = node("STRING_FORM", path=path("code"), min_length=2, max_length=8)
    check("A5 minLength and maxLength are IR, two registry uses",
          valid(lengths) and types(lengths) == ["minimum-length", "maximum-length"])
    check("A5 lengths are non-negative integers with min <= max; a STRING_FORM says something",
          rejected(node("STRING_FORM", path=path("a"), min_length=-1), "invalid_field")
          and rejected(node("STRING_FORM", path=path("a"), max_length=True), "invalid_field")
          and rejected(node("STRING_FORM", path=path("a")), "missing_field")
          and rejected(node("STRING_FORM", path=path("a"), min_length=None), "invalid_field"))
    check("A5 min_length above max_length is unsatisfiable, not malformed: representable, as the Grounder reads it",
          valid(node("STRING_FORM", path=path("a"), min_length=5, max_length=2)))

    bounds = {op: compare(op, literal("3")) for op in (">=", "<=", ">", "<")}
    check("A6 numeric bounds keep their strictness: >=, <=, >, < are four registry types, four Core components",
          all(valid(b) for b in bounds.values())
          and [types(bounds[o])[0] for o in (">=", "<=", ">", "<")]
          == ["minimum-inclusive", "maximum-inclusive", "minimum-exclusive", "maximum-exclusive"]
          and [planned(bounds[o])[2]["core_plan"]["components"][0]["component"] for o in (">=", "<=", ">", "<")]
          == ["MIN_INCLUSIVE", "MAX_INCLUSIVE", "MIN_EXCLUSIVE", "MAX_EXCLUSIVE"])
    check("A6 an INTEGER bound and a DECIMAL bound stay distinct literals",
          valid(compare(">", literal("3", "DECIMAL")))
          and planned(compare(">", literal("3", "DECIMAL")))[2]["core_plan"]["components"][0]["literal"]
          == {"lexical_form": "3", "datatype_iri": XSD + "decimal"}
          and planned(compare(">", literal("3")))[2]["core_plan"]["components"][0]["literal"]
          == {"lexical_form": "3", "datatype_iri": XSD + "integer"})
    check("A6 a literal's lexical form must fit its datatype, and an operator must be one of the six",
          rejected(compare(">", literal("three")), "invalid_literal")
          and rejected(compare("=>", literal("3")), "invalid_field")
          and rejected(compare(">", {"lexical_form": "3"}), "invalid_literal"))
    check("A6 COMPARISON has a literal or a right path, never both or neither",
          rejected(node("COMPARISON", path=path("a"), operator=">", right_literal=literal("1"), right_path=path("b")))
          and rejected(node("COMPARISON", path=path("a"), operator=">")))

    iri_value = node("REQUIRED_VALUE", path=path("status"), value={"iri": EX + "Active"})
    text_value = node("REQUIRED_VALUE", path=path("status"), value=literal("active", "STRING"))
    check("A7 hasValue ex:ActiveStatus and hasValue \"active\" are both IR and stay distinct RDF terms in Core",
          valid(iri_value) and valid(text_value) and types(iri_value) == types(text_value) == ["required-value"]
          and planned(iri_value)[2]["core_plan"]["components"][0]["value"] == {"iri": EX + "Active"}
          and planned(text_value)[2]["core_plan"]["components"][0]["value"]
          == {"lexical_form": "active", "datatype_iri": None})
    value_in = node("VALUE_IN", path=path("grade"), values=[literal("A", "STRING"), literal("B", "STRING"),
                                                            literal("C", "STRING")])
    check("A7 in (\"A\" \"B\" \"C\") is IR (VALUE_IN), registry explicit-enumeration",
          valid(value_in) and types(value_in) == ["explicit-enumeration"])
    check("A7 a value is a literal {lexical_form, datatype} or an IRI {iri}: never both, never a bare string; "
          "VALUE_IN needs at least one",
          rejected(node("REQUIRED_VALUE", path=path("a"), value={"iri": EX + "x", "lexical_form": "x",
                                                                   "datatype": "STRING"}), "invalid_value")
          and rejected(node("VALUE_IN", path=path("a"), values=["A", "B"]), "invalid_value")
          and rejected(node("VALUE_IN", path=path("a"), values=[]), "invalid_field")
          and rejected(node("VALUE_IN", path=path("a"), values=literal("A", "STRING")), "invalid_field")
          and rejected(node("REQUIRED_VALUE", path=path("a"), value={"iri": "not an iri"}), "invalid_iri"))

    check("A8 minCount / maxCount are IR (CARDINALITY): minimum, maximum and exact registry uses",
          valid(card(1)) and valid(card(high=1)) and valid(card(2, 2))
          and types(card(1)) == ["minimum-cardinality"] and types(card(2, 2)) == ["exact-cardinality"])
    check("A8 counts are non-negative integers (not booleans, not floats) with min <= max; a CARDINALITY states a "
          "bound and walks a path",
          rejected(card(-1), "invalid_field") and rejected(card(True), "invalid_field")
          and rejected(node("CARDINALITY", path=path("a"), min_count=1.0), "invalid_field")
          and rejected(card(3, 1), "invalid_field") and rejected(node("CARDINALITY", path=path("a")), "missing_field")
          and rejected(node("CARDINALITY", path=path("a"), min_count=1, max_count=None), "invalid_field")
          and rejected(node("CARDINALITY", path=FOCUS, min_count=1), "invalid_path"))
    check("A8 minCount 0 is a valid count (SHACL allows it) but states nothing: valid IR, not a presence",
          valid(card(0)) and valid(card(0, 1)))


# -- B: logical composition -------------------------------------------------------------------------------------

def logical_checks():
    a, b = datatype("STRING", path("title")), datatype("DATE", path("issued"))
    either = logical("OR", a, b)
    check("B1 A OR B is one LOGICAL node with both operands: disjunction, then each operand at its own path",
          valid(either) and uses(either) == [("disjunction", "$", "expression"), ("datatype", "$.operands[0]", "expression"),
                                             ("datatype", "$.operands[1]", "expression")])
    plan = planned(either)
    check("B1 OR is never flattened into two independent requirements: the Core plan is one sh:or over both",
          plan[0] == "PLANNED" and plan[2]["core_plan"]["shape"] == "LOGICAL"
          and plan[2]["core_plan"]["operator"] == "OR" and len(plan[2]["core_plan"]["operands"]) == 2)
    check("B1 OR / AND / XOR need two operands or more",
          all(rejected(logical(op, a), "invalid_logical_structure") for op in ("OR", "AND", "XOR"))
          and rejected(logical("OR"), "invalid_logical_structure"))
    negated = logical("NOT", node("REQUIRED_VALUE", path=path("role"), value={"iri": EX + "Role"}))
    check("B2 NOT(A) is IR with its one operand kept: negation, then required-value at $.operands[0]",
          valid(negated) and uses(negated) == [("negation", "$", "expression"),
                                               ("required-value", "$.operands[0]", "expression")])
    check("B2 NOT has exactly one operand: none or two are refused, an operand is never dropped",
          rejected(logical("NOT"), "invalid_logical_structure")
          and rejected(logical("NOT", a, b), "invalid_logical_structure")
          and rejected(node("LOGICAL", operator="NOT"), "missing_field"))
    check("B2 the planner refuses a NOT of two operands instead of planning it",
          planned(logical("NOT", a, b))[:2] == ("FAILURE", "invalid_semantic_ir"))
    check("B3 AND and XOR are IR: conjunction and exclusive-disjunction",
          types(logical("AND", a, b))[0] == "conjunction" and types(logical("XOR", a, b))[0] == "exclusive-disjunction"
          and valid(logical("AND", a, b)) and valid(logical("XOR", a, b)))
    check("B3 an unknown operator (XONE is the SHACL word, not the IR's) is refused",
          rejected(logical("XONE", a, b), "invalid_field") and rejected(logical("IMPLIES", a, b), "invalid_field"))
    nested = logical("OR", logical("AND", card(1, at="isbn"), a), logical("NOT", b))
    check("B3 logical nodes nest without losing their grouping", valid(nested)
          and [u[1] for u in uses(nested)] == ["$", "$.operands[0]", "$.operands[0].operands[0].min_count",
                                                "$.operands[0].operands[1]", "$.operands[1]", "$.operands[1].operands[0]"])
    conditional = node("IF_THEN", condition=card(1, at="isbn"), consequence=a)
    check("B3 IF_THEN is IR with both sides; one side missing is refused",
          valid(conditional) and rejected(node("IF_THEN", condition=a), "missing_field"))


# -- C: structural Core -----------------------------------------------------------------------------------------

def structural_checks():
    closed_model = closed()
    check("C1 closed = true with ignoredProperties (rdf:type) is IR (CLOSED) and the registry's closed-shape",
          valid(closed_model) and uses(closed_model) == [("closed-shape", "$", "expression")])
    check("C1 closedness is never a cardinality: no minimum/maximum-cardinality use, and a property's maxCount 0 "
          "is another construct", not any(t.endswith("cardinality") for t in types(closed_model))
          and types(card(high=0, at="value")) == ["maximum-cardinality"])
    declared = closed([EX + "title", EX + "isbn"], [RDF_TYPE, EX + "note"])
    round_trip = json.loads(json.dumps(declared))
    check("C1 the declared and the ignored properties survive a JSON round trip, in order, and stay valid",
          round_trip == declared and valid(round_trip)
          and round_trip["ignored_properties"] == [RDF_TYPE, EX + "note"])
    check("C1 the ignored properties are not hardcoded: any IRIs, or none",
          valid(closed([EX + "a"], [])) and valid(closed([], [EX + "b"])))
    check("C1 both lists are required, IRIs, each listed once, a property declared or ignored, not both",
          rejected(node("CLOSED", declared_properties=[]), "missing_field")
          and rejected(node("CLOSED", ignored_properties=[RDF_TYPE]), "missing_field")
          and rejected(closed([], ["type"]), "invalid_iri")
          and rejected(closed([], [{"iri": RDF_TYPE}]), "invalid_iri")
          and all(rejected(closed([bad]), "invalid_iri") for bad in ("urn:a\x00b", "urn:a\x7fb", "urn:%GG",
                                                                    "http:no-host"))
          and rejected(closed([], [RDF_TYPE, RDF_TYPE]), "invalid_field")
          and rejected(closed([RDF_TYPE], [RDF_TYPE]), "invalid_field")
          and rejected(node("CLOSED", declared_properties=EX + "a", ignored_properties=[]), "invalid_field"))
    check("C1 CLOSED walks no path (it is about the node itself)",
          rejected({**closed(), "path": path("a")}, "unexpected_field"))

    sequence = node("REQUIRED_VALUE", path=path("subClassOf", "type"), value={"iri": EX + "Role"})
    check("C2 a sequence path (two steps) is IR, kept step by step",
          valid(sequence) and [s["property_iri"] for s in sequence["path"]["steps"]] == [EX + "subClassOf", EX + "type"])
    inverse = node("CARDINALITY", path={"steps": [step("author", inverse=True)]}, min_count=1)
    check("C2 an inverse step is IR", valid(inverse))
    check("C2 a step is {property_iri, inverse, mention_id, supporting_fact_ids}: no IRI, a non-boolean inverse or a "
          "foreign key is refused",
          rejected(node("CARDINALITY", path={"steps": [{"inverse": False}]}, min_count=1), "invalid_path")
          and rejected(node("CARDINALITY", path={"steps": [{**step("a"), "inverse": "yes"}]}, min_count=1), "invalid_path")
          and rejected(node("CARDINALITY", path={"steps": [{**step("a"), "zeroOrMore": True}]}, min_count=1),
                       "invalid_path")
          and rejected(node("CARDINALITY", path={"steps": [{**step("a"), "property_iri": "a"}]}, min_count=1),
                       "invalid_path")
          and rejected(node("CARDINALITY", path=[step("a")], min_count=1), "invalid_path"))
    check("C2 every step of a sequence is checked, not only the first (a sequence is never read as its head)",
          rejected(node("CARDINALITY", path={"steps": [step("a"), {"property_iri": "b", "inverse": False}]},
                        min_count=1), "invalid_path")
          and rejected(node("CARDINALITY", path={"steps": [step("a"), step("b"), {**step("c"), "inverse": None}]},
                            min_count=1), "invalid_path"))

    per_value = every_value(path("description"), logical("OR", datatype("STRING", FOCUS), datatype("LANG_STRING", FOCUS)))
    check("C3 each value is a string OR a language-tagged string: EVERY_VALUE over the path, its condition on the "
          "value itself (empty paths) — the registry's shape-conformance, then the disjunction inside",
          valid(per_value) and uses(per_value) == [
              ("shape-conformance", "$", "expression"), ("disjunction", "$.condition", "expression"),
              ("datatype", "$.condition.operands[0]", "expression"), ("datatype", "$.condition.operands[1]", "expression")])
    check("C3 that is not the focus-level OR of two universals (all strings OR all language strings): two IR "
          "structures, two classifications",
          uses(logical("OR", datatype("STRING", path("description")), datatype("LANG_STRING", path("description"))))
          != uses(per_value))
    nested_property = every_value(path("periodicity"), logical(
        "AND", card(1, at="inScheme"), node("REQUIRED_VALUE", path=path("inScheme"), value={"iri": EX + "Frequency"})))
    check("C3 a nested property shape on each value (each periodicity has a scheme, and it is ex:Frequency) is IR: "
          "the cardinality is per value, which a sequence path cannot say",
          valid(nested_property) and types(nested_property)
          == ["shape-conformance", "conjunction", "minimum-cardinality", "required-value"])
    check("C3 EVERY_VALUE walks a non-empty path and has exactly one condition",
          rejected(every_value(FOCUS, datatype("STRING", FOCUS)), "invalid_path")
          and rejected(node("EVERY_VALUE", path=path("a")), "missing_field")
          and rejected(every_value(path("a"), [datatype("STRING", FOCUS)]), "invalid_field"))
    check("C3 only VALUE_TYPE may test the node itself (an empty path); every other kind walks a path",
          valid(datatype("STRING", FOCUS)) and valid(node_kind("IRI", FOCUS)) and valid(klass(on=FOCUS))
          and rejected(node("VALUE_IN", path=FOCUS, values=[literal("A", "STRING")]), "invalid_path")
          and rejected(node("STRING_FORM", path=FOCUS, pattern="^a"), "invalid_path")
          and rejected(node("COMPARISON", path=FOCUS, operator=">", right_literal=literal("1")), "invalid_path"))
    check("C3 CLOSED may be a logical operand (exactly one of several closed models)",
          valid(logical("XOR", closed([EX + "a"]), closed([EX + "b"]))))


# -- D: representative executed cases ------------------------------------------------------------------

def bundle_checks():
    rating, = gold_units("dbpedia-6")
    check("D1 dbpedia-6 rating (datatype integer, minInclusive 1, maxInclusive 5) is structured IR, valid, and it "
          "needed nothing added",
          rating[2] is None and valid(rating[1])
          and sorted(types(rating[1])) == ["conjunction", "datatype", "maximum-inclusive", "minimum-inclusive"]
          and gold_units("dbpedia-6", gold_ir_adapter.BEFORE_STEP_10)[0][2] is None
          and planned(rating[1])[1] == "CORE")
    units = dict((name, (ir, gap)) for name, ir, gap in gold_units("chemrof-13"))
    charge = units["property"][0]
    check("D2 chemrof-13 elemental charge (maxCount 1, datatype integer) is structured IR, valid, without SPARQL; its "
          "sh:closed false states nothing",
          units["closed"] == (None, None) and valid(charge)
          and types(charge) == ["conjunction", "maximum-cardinality", "datatype"]
          and planned(charge)[1] == "CORE")
    (name, model, gap), = gold_units("chemrof-24")
    check("D3 chemrof-24 (closed true, ignored rdf:type, no declared property) is one CLOSED node — not maxCount 0 "
          "on rdf:value — and the IR before could not represent it",
          gap is None and model == closed([], [RDF_TYPE]) and valid(model) and types(model) == ["closed-shape"]
          and gold_units("chemrof-24", gold_ir_adapter.BEFORE_STEP_10)[0][2].family == "closed")
    (name, negation, gap), = gold_units("snik-4")
    check("D4 snik-4 subset (NOT hasValue meta:Role over the sequence path rdfs:subClassOf / rdf:type) is structured "
          "IR with the NOT, the IRI value and both steps (its two targets are the earlier ones)",
          gap is None and valid(negation) and negation["operator"] == "NOT"
          and negation["operands"][0]["kind"] == "REQUIRED_VALUE"
          and negation["operands"][0]["value"] == {"iri": "http://www.snik.eu/ontology/meta/Role"}
          and len(negation["operands"][0]["path"]["steps"]) == 2
          and types(negation) == ["negation", "required-value"])
    selected = {}
    for name, ir, gap in gold_units("chemrof-15"):
        for n in ([ir] + (ir or {}).get("operands", [])) if ir else []:
            selected.setdefault(n["kind"] + ("/" + n.get("value_kind", "") if n["kind"] == "VALUE_TYPE" else ""), n)
    check("D5 chemrof-15 selected constraints (datatype, cardinality, pattern, nodeKind BlankNode, class) are IR",
          {"VALUE_TYPE/DATATYPE", "CARDINALITY", "STRING_FORM", "VALUE_TYPE/NODE_KIND", "VALUE_TYPE/CLASS"}
          <= set(selected) and all(valid(n) for n in selected.values())
          and selected["STRING_FORM"]["pattern"] in ("^[A-Z0-9\\.]+$", "^c.*"))
    epo = gold_units("epo-2")
    check("D6 epo-2 (each description is xsd:string or rdf:langString) is EVERY_VALUE over an OR; before a gap",
          all(gap is None and valid(ir) for _, ir, gap in epo)
          and any(ir["kind"] == "LOGICAL" and ir["operands"][1]["kind"] == "EVERY_VALUE" for _, ir, _ in epo)
          and any(gap is not None and gap.family == "value_shape"
                  for _, _, gap in gold_units("epo-2", gold_ir_adapter.BEFORE_STEP_10)))
    dcat = gold_units("dcat-13")
    read = [ir for _, ir, gap in dcat if gap is None]
    check("D7 dcat-13 (each value conforms to a named restriction: a scheme with an exact IRI) is EVERY_VALUE with a "
          "nested cardinality and hasValue, valid; its fifth property refers to four shapes the gold never defines "
          "(a defect of the gold, not a gap of the IR)",
          len(read) == 4 and all(valid(ir) for ir in read)
          and all(any(n["kind"] == "EVERY_VALUE" and "minimum-cardinality" in types(n) and "required-value" in types(n)
                      for n in ir["operands"]) for ir in read)
          and [gap.family for _, _, gap in dcat if gap is not None] == ["undefined_shape"])


# -- E: the planner's boundary ----------------------------------------------------------------------------------

def planner_checks():
    representable = [node_kind("IRI"), closed(), every_value(path("a"), datatype("STRING", FOCUS)),
                     datatype("FLOAT"), logical("AND", card(1), node_kind("LITERAL", path("name")))]
    answers = [planned(e) for e in representable]
    # stopped these explicitly (core_lowering_unavailable: SHACL Core semantics whose lowering was missing);
    # implemented that lowering (tests/unit/generation/test_core_lowering.py owns it, tests/unit/generation/test_core_first_routing.py
    # the route contract), so the constructs are now planned for Core.
    check(f'E1 the constructs (NODE_KIND, CLOSED, EVERY_VALUE, the extended datatypes) are planned CORE since, never a crash or a mislabelled invalid IR:{[a[:2] for a in answers]}',
          all(a[:2] == ("PLANNED", "CORE") for a in answers))
    invalid = [logical("OR", datatype("STRING")), card(-1), node("SOMETHING", path=path("a")),
               {**card(1), "extra": 1}]
    answers = [planned(e) for e in invalid]
    check(f"E2 structurally invalid IR is refused at the planner (invalid_semantic_ir) before any lowering: "
          f"{[a[:2] for a in answers]}", all(a[:2] == ("FAILURE", "invalid_semantic_ir") for a in answers))
    from text2shacl.workflows.full.workflow import CONSTRAINT_LOCAL_ERRORS
    check("E3 the planner's failure types include core_lowering_unavailable, a constraint-local planner error",
          "core_lowering_unavailable" in typing.get_args(_hints(state.ConstraintPlanningError)["type"])
          and "core_lowering_unavailable" in CONSTRAINT_LOCAL_ERRORS["constraint_planner"])


# -- F: unsupported semantics stay explicit ---------------------------------------------------------------------

def unsupported_checks():
    check("F1 an unknown kind is refused: no CUSTOM, OTHER or QUALIFIED_CARDINALITY slips in",
          all(rejected(node(kind, path=path("a")), "unknown_kind") for kind in
              ("CUSTOM", "OTHER", "FREEFORM", "UNKNOWN_CONSTRAINT", "QUALIFIED_CARDINALITY", "LANGUAGE_IN")))
    complex_root = node("COMPLEX_CONDITION", condition_text="Some open condition.", mentioned_entities=[],
                        mentioned_properties=[EX + "p"])
    check("F2 COMPLEX_CONDITION is only the root of a direct-synthesis meaning: refused as GROUNDED IR and nested",
          valid(complex_root, complex_root=True) and rejected(complex_root, "misplaced_complex_condition")
          and rejected(logical("NOT", complex_root), "misplaced_complex_condition", complex_root=True))
    check("F3 a node is a mapping with a kind; a missing or non-string kind is refused",
          rejected("CARDINALITY", "invalid_field") and rejected({"path": path("a")}, "unknown_kind"))
    check("F4 a field outside the kind's contract is refused (no silent extra semantics)",
          rejected({**card(1), "flags": "i"}, "unexpected_field")
          and rejected({**node("STRING_FORM", path=path("a"), pattern="^a"), "flags": "i"}, "unexpected_field")
          and rejected({**datatype("STRING"), "qualified": True}, "unexpected_field"))


# -- G: one contract: the IR, the registry and the Grounder's model-facing schema --------------------------------

def contract_checks():
    samples = {
        "CARDINALITY": card(1), "VALUE_TYPE": datatype("STRING"), "VALUE_IN": node("VALUE_IN", path=path("a"),
                                                                                  values=[literal("x", "STRING")]),
        "REQUIRED_VALUE": node("REQUIRED_VALUE", path=path("a"), value={"iri": EX + "x"}),
        "COMPARISON": compare(">", literal("1")), "STRING_FORM": node("STRING_FORM", path=path("a"), pattern="^a"),
        "LOGICAL": logical("AND", card(1), datatype("STRING")),
        "IF_THEN": node("IF_THEN", condition=card(1), consequence=datatype("STRING")),
        "EVERY_VALUE": every_value(path("a"), datatype("STRING", FOCUS)), "CLOSED": closed(),
        "COMPLEX_CONDITION": node("COMPLEX_CONDITION", condition_text="x", mentioned_entities=[],
                                  mentioned_properties=[EX + "p"]),
    }
    kinds = tuple(getattr(semantic_ir, "IR_KINDS", ()))
    check(f"G1 every IR kind has a sample here, and the state's kind annotation lists exactly the IR's kinds: {kinds}",
          set(kinds) == set(samples)
          and set(typing.get_args(_hints(state.SemanticExpression)["kind"])) == set(kinds))
    mapped = {}
    for kind, sample in samples.items():
        for variant in ([sample] if kind != "VALUE_TYPE" else [klass(), datatype("STRING"), node_kind("IRI")]):
            mapped[kind + ("/" + variant.get("value_kind") if kind == "VALUE_TYPE" else "")] = types(variant)
    produced = {t for ts in mapped.values() for t in ts}
    check(f"G2 every IR construct maps to registry types that exist (no construct unclassified): {mapped}",
          all(ts and "unclassified" not in ts for ts in mapped.values()) and produced <= set(REGISTRY.constraint_types)
          and produced <= registry_classification.REGISTRY_TYPE_IDS)
    exhaustive = [card(1), card(high=1), card(2, 2), card(2, 5), klass(), datatype("STRING"), node_kind("IRI"),
                  samples["VALUE_IN"], samples["REQUIRED_VALUE"],
                  node("STRING_FORM", path=path("a"), pattern="^a", min_length=1, max_length=2),
                  *(logical(o, card(1), card(1)) for o in ("AND", "OR", "XOR")), logical("NOT", card(1)),
                  samples["IF_THEN"], samples["EVERY_VALUE"], samples["CLOSED"], samples["COMPLEX_CONDITION"],
                  *(compare(o, r) for o in COMPARISON_OPERATORS for r in (literal("1"), path("b")))]
    every_id = {t for e in exhaustive for t in types(e)}
    check("G2 the mapping produces exactly the ids it declares (REGISTRY_TYPE_IDS is neither stale nor short)",
          every_id == registry_classification.REGISTRY_TYPE_IDS)
    expected_shacl = {"node-kind": "sh:nodeKind", "closed-shape": "sh:closed", "shape-conformance": "sh:node",
                      "datatype": "sh:datatype", "class-membership": "sh:class"}
    check("G3 the registry entries the new constructs map to describe the Core they stand for (no route hint)",
          all(term in REGISTRY.constraint_type(t)["possible_shacl"] and "planner_hint" not in REGISTRY.constraint_type(t)
              for t, term in expected_shacl.items())
          and "sh:ignoredProperties" in REGISTRY.constraint_type("closed-shape")["possible_shacl"])
    from text2shacl.understanding.grounding import grounder
    check("G4 the Grounder's model-facing schema offers a subset of the IR (it may lag the IR, never exceed it): its "
          "kinds, datatypes and logical operators",
          set(grounder._KIND_KEYS) <= set(kinds) and set(grounder.DATATYPE_NAMES) <= set(getattr(
              semantic_ir, "VALUE_DATATYPE_NAMES", ())) and set(grounder.DATATYPE_NAMES) == set(state.DATATYPE_NAMES)
          and set(grounder.LOGICAL_OPERATORS) == set(getattr(semantic_ir, "LOGICAL_OPERATORS", ())))
    from text2shacl.understanding.grounding.supplementary_values import is_absolute_iri
    probes = ["urn:a\x00b", "urn:a\x7fb", "urn:%GG", "urn:%41", "http:no-host", "http://", "https://u@:80/",
              "http://ex.org/a#b", "urn:x", "mailto:x@y", "a b:c", "Person", " http://x", "", None, 3]
    check("G6 the IR contract's IRI check and the request values' IRI check are one notion (they agree on every probe)",
          semantic_ir is not None and all(semantic_ir.is_iri(p) == is_absolute_iri(p) for p in probes))
    check("G5 the adapter's independent IRI tables agree with production's (datatypes and node kinds)",
          {gold_ir_adapter.VALUE_DATATYPES_AFTER[k]: str(k) for k in gold_ir_adapter.VALUE_DATATYPES_AFTER}
          == getattr(state, "VALUE_DATATYPE_IRIS", None)
          and {v: str(k) for k, v in gold_ir_adapter.NODE_KINDS.items()} == getattr(state, "NODE_KIND_IRIS", None))


# -- H: serialization and constraint-level validation -----------------------------------------------------------

def serialization_checks():
    structures = [closed([EX + "a"], [RDF_TYPE]), every_value(path("a"), logical("OR", datatype("STRING", FOCUS),
                                                                                   datatype("LANG_STRING", FOCUS))),
                  node_kind("BLANK_NODE_OR_IRI"), logical("NOT", node("REQUIRED_VALUE", path=path("a", "b"),
                                                                       value=literal("01", "INTEGER"))),
                  node("VALUE_IN", path=path("a"), values=[{"iri": EX + "x"}, literal("x", "STRING")])]
    trips = [json.loads(json.dumps(s, sort_keys=True)) for s in structures]
    check("H1 every new structure survives a JSON round trip unchanged (types, operands, nesting, paths, literal "
          "datatypes, IRI vs literal) and stays valid", trips == structures and all(valid(t) for t in trips))
    sc = meaning(logical("AND", card(1, 1, at="elementalCharge"), datatype("INTEGER", path("elementalCharge"))))
    before = copy.deepcopy(sc)
    accepted = semantic_ir is not None and _constraint_ok(sc)
    check("H2 a whole SemanticConstraint validates, and validation never changes it", accepted and sc == before)
    broken = [{**sc, "expression": card(-1)}, {k: v for k, v in sc.items() if k != "focus"},
              {**sc, "constraint_id": 7}, {**sc, "focus": {**sc["focus"], "entity_iri": "Book"}}]
    check("H3 a SemanticConstraint with a broken expression, no focus, a non-string id or a non-IRI focus is refused",
          semantic_ir is not None and not any(_constraint_ok(b) for b in broken))


def _hints(typed_dict):
    return typing.get_type_hints(typed_dict, vars(state))


def _constraint_ok(constraint):
    try:
        semantic_ir.validate_semantic_constraint(constraint)
        return True
    except semantic_ir.SemanticIRError:
        return False


def main():
    check("the IR contract module exists (semantic_ir)", semantic_ir is not None)
    primitive_checks()
    logical_checks()
    structural_checks()
    bundle_checks()
    planner_checks()
    unsupported_checks()
    contract_checks()
    serialization_checks()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
