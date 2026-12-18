"""The Core lowering of CLOSED, NODE_KIND, EVERY_VALUE and the datatypes.

classified these as SHACL Core semantics and stopped them explicitly (core_lowering_unavailable).
implements their deterministic lowering, so the Core compiler's capability (``constraint_planner.core_lowering_gap``)
grows while their semantic route family (``semantic_route_family``) does not move.

Each construct is checked three ways, kept apart so that one cannot hide the other's mistake:

* structure: the SHACL the compiler writes (predicates, exact IRIs, RDF lists, shape levels, provenance);
* meaning on hand-written data: the expected verdict is written here, by hand, from the SemanticExpression
  contract — never computed by the compiler or by the oracle — and both the oracle (``semantic_validation.holds``)
  and pySHACL on the compiled artifact must give it;
* the generated semantic cases: the validator's own oracle against the compiled artifact, over every case.

Groups: A NODE_KIND, B datatypes, C EVERY_VALUE, D CLOSED, E composition (CLOSED with sibling constraints),
F capability (gap, nested lowerability, structured non-Core unchanged, SPARQL datatype parity), G old Core lowering
(no regression), H artifact validation, I oracle independence, J pipeline (scripted models: COMPILED_CORE end to end;
a compiler failure stays a Core-route failure), M mutations (each must be caught).
No model is called.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))

from pyshacl import validate  # noqa: E402
from rdflib import RDF, SH, XSD, BNode, Graph, Literal, URIRef  # noqa: E402
from rdflib.collection import Collection  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402

import tests.unit.generation.test_core_first_routing as cf  # noqa: E402
import tests.support.workflow as s  # noqa: E402
import tests.unit.semantic_ir.test_semantic_ir_representability as ir  # noqa: E402
from text2shacl.workflows import state as state_module# noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.planning import planner# noqa: E402
from text2shacl.generation import core_generator# noqa: E402
from text2shacl.generation.validation.validator import validate_artifact  # noqa: E402
from text2shacl.composition.integrator import standardize_apart  # noqa: E402
from text2shacl.semantic_ir import semantics as semantic_validation# noqa: E402
from text2shacl.generation.sparql import compiler as sparql_compilation# noqa: E402
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402

CHECKS = []
REGISTRY = ir.REGISTRY
AUTO = {"implementation_preference": "AUTO"}
EX = ir.EX
NS = s.NS
FOCUS = URIRef("urn:step15:focus")
BOOK = URIRef(EX + "Book")
PERSON = URIRef(EX + "Person")
RDF_TYPE = str(RDF.type)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def guarded(name, probe):
    """A check whose probe may crash: a crash fails it (before the lowering raises)."""
    try:
        condition = probe()
    except Exception as exc:  # noqa: BLE001 - a crash is a failed check, reported
        condition = False
        name = f"{name} [crash: {type(exc).__name__}: {str(exc)[:160]}]"
    check(name, condition)


# -- IR, compilation, data --------------------------------------------------------------------------------------

def p(name):
    return ir.path(name)


def inverse(name):
    return {"steps": [ir.step(name, True)]}


def sequence(*names):
    return {"steps": [ir.step(n) for n in names]}


def meaning(expression, cid="C1", focus=EX + "Book", target_kind="CLASS"):
    m = ir.meaning(expression, cid)
    m["focus"] = {**m["focus"], "entity_iri": focus, "target_kind": target_kind}
    return m


def compiled(expression, cid="C1", focus=EX + "Book", target_kind="CLASS"):
    """(meaning, plan, artifact): the real planner, then the real Core generator."""
    m = meaning(expression, cid, focus, target_kind)
    plan = planner.plan_constraint(m, classify(m, REGISTRY), REGISTRY, AUTO)
    return m, plan, core_generator.generate_core_artifact(plan, NS, "R1")


def data(*triples, typed=True, focus_class=BOOK):
    graph = Graph()
    if typed:
        graph.add((FOCUS, RDF.type, focus_class))
    for triple in triples:
        graph.add(tuple(URIRef(t) if type(t) is str else t for t in triple))  # never a Literal / URIRef (str too)
    return graph


def values(prop, *objects, subject=FOCUS):
    return [(subject, URIRef(EX + prop), o) for o in objects]


def engine(shapes: Graph, graph: Graph, focus=FOCUS) -> bool:
    """Whether pySHACL finds ``focus`` conforming to ``shapes`` (copies: pySHACL adds triples)."""
    shapes_copy, data_copy = Graph(), Graph()
    shapes_copy += shapes
    data_copy += graph
    _, report, _ = validate(data_copy, shacl_graph=shapes_copy)
    return focus not in set(report.objects(None, SH.focusNode))


def verdicts(expression, graph):
    """(the oracle's verdict, pySHACL's verdict on the compiled artifact)."""
    _, _, artifact = compiled(expression)
    return semantic_validation.holds(expression, graph, FOCUS), engine(artifact["graph"], graph)


def agrees(name, expression, graph, expected):
    """The hand-written expectation, given by both the oracle and the compiled artifact."""
    guarded(f"{name}: expected {expected}", lambda: verdicts(expression, graph) == (expected, expected))


def cases_agree(expression, target_kind="CLASS"):
    """The validator's own generated cases: every case's IR verdict is the compiled artifact's (known engine
    divergences aside), at least one case conforms and one violates when the IR can tell them apart."""
    m, plan, artifact = compiled(expression, target_kind=target_kind)
    case_set = semantic_validation.generate_semantic_cases(m, plan["target"])
    cases = case_set["cases"]
    conforms, _ = semantic_validation.execute_semantic_cases(cases, artifact["graph"])
    wrong = [c["case_id"] for c in cases if conforms[c["case_id"]] != c["expected_conforms"]
             and not semantic_validation.known_divergence("CORE", c["traits"])]
    return bool(cases) and not wrong


def verified(expression, target_kind="CLASS"):
    """The validator's five layers on the compiled artifact: VALID and COMPILED_removed repair."""
    m, plan, artifact = compiled(expression, target_kind=target_kind)
    result = validate_artifact(artifact, plan, m, shape_namespace=NS, requirement="R1")
    warnings = [c["code"] for c in result["checks"] if c["status"] == "WARNING"]
    # A listed engine divergence (pySHACL's own, on an old construct) is the one warning a verified artifact may carry.
    return result["status"] in ("VALID", "VALID_WITH_WARNINGS") and set(warnings) <= {"known_engine_divergence"} \
        and result["assurance"] == "COMPILED_FROM_IR"


def root_of(artifact):
    return URIRef(artifact["root_shape_iri"])


def property_shapes(graph, node):
    return list(graph.objects(node, SH.property))


def only_property(graph, node):
    shapes = property_shapes(graph, node)
    assert len(shapes) == 1, f"{len(shapes)} property shapes"
    return shapes[0]


def has_min_count(graph):
    return any(True for _ in graph.triples((None, SH.minCount, None)))


def path_of(graph, shape):
    return graph.value(shape, SH.path)


IRI_X, IRI_Y = URIRef(EX + "x"), URIRef(EX + "y")
BLANK = BNode("step15b")
PLAIN, TAGGED, TYPED = Literal("x"), Literal("x", lang="en"), Literal("1", datatype=XSD.integer)
# Independent of the compiler and of NODE_KIND_IRIS: what each node kind admits, written from SHACL 1.0 4.1.3 by hand.
# Columns: an IRI, a blank node, a plain literal, a language-tagged literal, a typed literal.
NODE_KIND_TABLE = {"IRI": (True, False, False, False, False), "BLANK_NODE": (False, True, False, False, False),
                   "LITERAL": (False, False, True, True, True), "BLANK_NODE_OR_IRI": (True, True, False, False, False),
                   "BLANK_NODE_OR_LITERAL": (False, True, True, True, True),
                   "IRI_OR_LITERAL": (True, False, True, True, True)}
NODE_KIND_SHACL = {"IRI": SH.IRI, "BLANK_NODE": SH.BlankNode, "LITERAL": SH.Literal,
                   "BLANK_NODE_OR_IRI": SH.BlankNodeOrIRI, "BLANK_NODE_OR_LITERAL": SH.BlankNodeOrLiteral,
                   "IRI_OR_LITERAL": SH.IRIOrLiteral}
COLUMNS = (("an IRI", IRI_X), ("a blank node", BLANK), ("a plain literal", PLAIN),
           ("a language-tagged literal", TAGGED), ("a typed literal", TYPED))
# The exact W3C IRIs, written here (not read from the shared table the compiler and the oracle use).
DATATYPE_EXPECTED = {"FLOAT": "http://www.w3.org/2001/XMLSchema#float",
                     "DOUBLE": "http://www.w3.org/2001/XMLSchema#double",
                     "ANY_URI": "http://www.w3.org/2001/XMLSchema#anyURI",
                     "LANG_STRING": "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString",
                     "STRING": "http://www.w3.org/2001/XMLSchema#string",
                     "INTEGER": "http://www.w3.org/2001/XMLSchema#integer",
                     "DECIMAL": "http://www.w3.org/2001/XMLSchema#decimal",
                     "BOOLEAN": "http://www.w3.org/2001/XMLSchema#boolean",
                     "DATE": "http://www.w3.org/2001/XMLSchema#date",
                     "DATETIME": "http://www.w3.org/2001/XMLSchema#dateTime"}
URL = "https://example.org/doc"


def typed(lexical, datatype):
    return Literal(lexical, datatype=datatype, normalize=False)


# -- A: NODE_KIND ------------------------------------------------------------------------------------------------

def node_kind_checks():
    for kind in state_module.NODE_KINDS:
        expression = ir.node_kind(kind)  # on ex:author
        guarded(f"A1 {kind} on a path: one property shape on ex:author with exactly sh:nodeKind "
                f"{NODE_KIND_SHACL[kind].n3()} (and nothing on the root itself)",
                lambda e=expression, k=kind: (lambda a: (lambda prop: path_of(a["graph"], prop) == URIRef(EX + "author")
                                                         and set(a["graph"].objects(prop, SH.nodeKind))
                                                         == {NODE_KIND_SHACL[k]}
                                                         and (root_of(a), SH.nodeKind, None) not in a["graph"])(
                    only_property(a["graph"], root_of(a))))(compiled(e)[2]))
        for (label, term), expected in zip(COLUMNS, NODE_KIND_TABLE[kind]):
            agrees(f"A2 {kind}: {label} as the value", expression, data(*values("author", term)), expected)
        agrees(f"A3 {kind}: no value conforms (no existence)", expression, data(), True)
        agrees(f"A3 {kind}: an IRI and a literal together", expression, data(*values("author", IRI_X, PLAIN)),
               NODE_KIND_TABLE[kind][0] and NODE_KIND_TABLE[kind][2])
        guarded(f"A4 {kind}: the generated semantic cases agree with the compiled artifact",
                lambda e=expression: cases_agree(e))
    focus_iri = ir.node_kind("IRI", ir.FOCUS)
    guarded("A5 NODE_KIND on the focus itself (empty path): sh:nodeKind on the root node shape, no property shape",
            lambda: (lambda a: (root_of(a), SH.nodeKind, SH.IRI) in a["graph"]
                     and not property_shapes(a["graph"], root_of(a)))(compiled(focus_iri)[2]))
    agrees("A5 NODE_KIND IRI on the focus: an IRI focus conforms", focus_iri, data(), True)
    agrees("A5 NODE_KIND BLANK_NODE on the focus: an IRI focus violates", ir.node_kind("BLANK_NODE", ir.FOCUS),
           data(), False)
    for bad in ("URI", "iri", "NODE", "BlankNode", "IRI_OR_BLANK_NODE", None):
        guarded(f"A6 an unknown node kind {bad!r} is refused by the IR contract (invalid_semantic_ir): no default, "
                f"no alias, no route",
                lambda b=bad: cf.plan_of(ir.node_kind(b))[:2] == ("FAILURE", "invalid_semantic_ir")
                and cf.plan_of(ir.node_kind(b))[2].route is None)


# -- B: datatypes ------------------------------------------------------------------------------------------------

DATATYPE_ROWS = {
    "FLOAT": [("a float", [typed("1.5", XSD.float)], True), ("a double", [typed("1.5", XSD.double)], False),
              ("a decimal", [typed("1.5", XSD.decimal)], False), ("an ill-typed float", [typed("abc", XSD.float)], False),
              ("a plain string", [Literal("1.5")], False), ("two floats", [typed("1.5", XSD.float),
                                                                           typed("2", XSD.float)], True)],
    "DOUBLE": [("a double", [typed("1.5E0", XSD.double)], True), ("a float", [typed("1.5", XSD.float)], False),
               ("an ill-typed double", [typed("abc", XSD.double)], False), ("an integer", [TYPED], False)],
    "ANY_URI": [("an xsd:anyURI literal", [typed(URL, XSD.anyURI)], True),
                ("the same URI as an IRI node", [URIRef(URL)], False),
                ("the same URI as a plain string", [Literal(URL)], False),
                ("the same URI as an xsd:string", [typed(URL, XSD.string)], False)],
    "LANG_STRING": [("a language-tagged string", [Literal("hola", lang="es")], True),
                    ("two language-tagged strings", [Literal("a", lang="en"), Literal("b", lang="fr")], True),
                    ("a plain string", [Literal("hola")], False), ("an xsd:string", [typed("hola", XSD.string)], False),
                    ("a tagged and a plain string", [Literal("a", lang="en"), Literal("b")], False)],
    "STRING": [("a plain string", [Literal("hola")], True), ("an xsd:string", [typed("hola", XSD.string)], True),
               ("a language-tagged string", [Literal("hola", lang="es")], False)],
}


def datatype_checks():
    for name in ("FLOAT", "DOUBLE", "ANY_URI", "LANG_STRING"):
        expression = ir.datatype(name)  # on ex:code
        guarded(f"B1 {name}: compiles (CORE) to one property shape with exactly sh:datatype <{DATATYPE_EXPECTED[name]}>",
                lambda e=expression, n=name: (lambda a: set(a["graph"].objects(only_property(a["graph"], root_of(a)),
                                                                                SH.datatype))
                                              == {URIRef(DATATYPE_EXPECTED[n])})(compiled(e)[2]))
        guarded(f"B2 {name}: the generated semantic cases agree with the compiled artifact",
                lambda e=expression: cases_agree(e))
        guarded(f"B2 {name} on a sequence path and an inverse-free path: cases agree",
                lambda n=name: cases_agree(ir.datatype(n, sequence("author", "code"))))
    for name, rows in DATATYPE_ROWS.items():
        for label, terms, expected in rows:
            agrees(f"B3 {name}: {label}", ir.datatype(name), data(*values("code", *terms)), expected)
        agrees(f"B3 {name}: no value conforms (no existence)", ir.datatype(name), data(), True)
    guarded("B4 ANY_URI is a datatype, never a node kind: no sh:nodeKind in its artifact, and NODE_KIND IRI is not "
            "satisfied by an xsd:anyURI literal while DATATYPE ANY_URI is not satisfied by an IRI node",
            lambda: not any(compiled(ir.datatype("ANY_URI"))[2]["graph"].triples((None, SH.nodeKind, None)))
            and verdicts(ir.node_kind("IRI", p("code")), data(*values("code", typed(URL, XSD.anyURI)))) == (False, False)
            and verdicts(ir.datatype("ANY_URI"), data(*values("code", URIRef(URL)))) == (False, False))
    guarded("B5 LANG_STRING is never xsd:string: the two artifacts differ and each refuses the other's value",
            lambda: compiled(ir.datatype("LANG_STRING"))[2]["graph"] != compiled(ir.datatype("STRING"))[2]["graph"]
            and verdicts(ir.datatype("STRING"), data(*values("code", Literal("a", lang="en")))) == (False, False)
            and verdicts(ir.datatype("LANG_STRING"), data(*values("code", Literal("a")))) == (False, False))
    guarded("B6 every IR value datatype lowers to exactly its W3C IRI (the ten, written by hand here)",
            lambda: all(set(compiled(ir.datatype(n))[2]["graph"].objects(None, SH.datatype))
                        == {URIRef(DATATYPE_EXPECTED[n])} for n in state_module.VALUE_DATATYPE_NAMES)
            and set(state_module.VALUE_DATATYPE_NAMES) == set(DATATYPE_EXPECTED))
    focus_lang = ir.datatype("LANG_STRING", ir.FOCUS)
    guarded("B7 a datatype on the focus itself: sh:datatype on the root; an IRI focus violates it",
            lambda: (root_of(compiled(focus_lang)[2]), SH.datatype, RDF.langString) in compiled(focus_lang)[2]["graph"]
            and verdicts(focus_lang, data()) == (False, False))


# -- C: EVERY_VALUE --------------------------------------------------------------------------------------------

STRING_HERE = ir.datatype("STRING", ir.FOCUS)
LANG_HERE = ir.datatype("LANG_STRING", ir.FOCUS)
PERSON_HERE = ir.klass(EX + "Person", ir.FOCUS)
EV_STRING = ir.every_value(p("title"), STRING_HERE)
EV_IRI = ir.every_value(p("author"), ir.node_kind("IRI", ir.FOCUS))
EV_INVERSE = ir.every_value(inverse("author"), PERSON_HERE)
EV_SEQUENCE = ir.every_value(sequence("author", "name"), STRING_HERE)
EV_OR = ir.every_value(p("title"), ir.logical("OR", STRING_HERE, LANG_HERE))
EV_NOT = ir.every_value(p("title"), ir.logical("NOT", STRING_HERE))
EV_CARD = ir.every_value(p("author"), ir.card(1, None, "name"))
EV_NESTED = ir.every_value(p("author"), ir.every_value(p("name"), STRING_HERE))
EV_CLOSED = ir.every_value(p("author"), ir.closed([EX + "name"], ()))
EV_FLOAT_OR_DOUBLE = ir.every_value(p("score"), ir.logical("OR", ir.datatype("FLOAT", ir.FOCUS),
                                                           ir.datatype("DOUBLE", ir.FOCUS)))
EV_IF = ir.every_value(p("author"), ir.node("IF_THEN", condition=ir.card(1, None, "name"),
                                             consequence=ir.node_kind("LITERAL", p("name"))))


def every_value_checks():
    guarded("C1 EVERY_VALUE(title, DATATYPE STRING): a property shape on ex:title whose sh:node is a node shape "
            "holding sh:datatype xsd:string — the condition on each value, no sh:minCount anywhere",
            lambda: (lambda a: (lambda prop: path_of(a["graph"], prop) == URIRef(EX + "title")
                                and (lambda nested: (nested, RDF.type, SH.NodeShape) in a["graph"]
                                     and (nested, SH.datatype, XSD.string) in a["graph"])(
                                    a["graph"].value(prop, SH.node))
                                and (root_of(a), SH.datatype, None) not in a["graph"]
                                and not has_min_count(a["graph"]))(only_property(a["graph"], root_of(a))))(
                compiled(EV_STRING)[2]))
    guarded('C2 the inverse path keeps its direction: sh:path [ sh:inversePath ex:author ] (SUBJECTS_OF fix untouched)',
            lambda: (lambda a: a["graph"].value(path_of(a["graph"], only_property(a["graph"], root_of(a))),
                                                SH.inversePath) == URIRef(EX + "author"))(compiled(EV_INVERSE)[2]))
    guarded("C3 the sequence path is an RDF list (ex:author ex:name), in that order, the condition at its end",
            lambda: (lambda a: list(Collection(a["graph"], path_of(a["graph"], only_property(a["graph"], root_of(a)))))
                     == [URIRef(EX + "author"), URIRef(EX + "name")])(compiled(EV_SEQUENCE)[2]))
    agrees("C4 every title a string: zero values conform (EVERY_VALUE implies no existence)", EV_STRING, data(), True)
    agrees("C4 every title a string: all strings", EV_STRING, data(*values("title", Literal("a"), Literal("b"))), True)
    agrees("C4 every title a string: one integer among strings violates", EV_STRING,
           data(*values("title", Literal("a"), TYPED)), False)
    agrees("C5 every author an IRI: two IRIs", EV_IRI, data(*values("author", IRI_X, IRI_Y)), True)
    agrees("C5 every author an IRI: an IRI and a literal violate", EV_IRI, data(*values("author", IRI_X, PLAIN)), False)
    agrees("C5 every author an IRI: a blank node violates", EV_IRI, data(*values("author", BLANK)), False)
    person = [(IRI_X, RDF.type, PERSON)]
    agrees("C6 inverse: every subject pointing here by ex:author is a Person", EV_INVERSE,
           data((IRI_X, URIRef(EX + "author"), FOCUS), *person), True)
    agrees("C6 inverse: an untyped subject pointing here violates", EV_INVERSE,
           data((IRI_X, URIRef(EX + "author"), FOCUS)), False)
    agrees("C6 inverse: the forward direction is not the path (a Person the focus points to is irrelevant)",
           EV_INVERSE, data(*values("author", IRI_Y), (IRI_Y, RDF.type, URIRef(EX + "Other"))), True)
    agrees("C7 sequence: every name of every author a string", EV_SEQUENCE,
           data(*values("author", IRI_X), *values("name", Literal("n"), subject=IRI_X)), True)
    agrees("C7 sequence: an integer name of an author violates", EV_SEQUENCE,
           data(*values("author", IRI_X), *values("name", TYPED, subject=IRI_X)), False)
    agrees("C7 sequence: the focus's own name is not on the path", EV_SEQUENCE, data(*values("name", TYPED)), True)
    agrees("C8 OR per value: a plain string and a language-tagged string together conform (each value is one or the "
           "other)", EV_OR, data(*values("title", Literal("a"), Literal("b", lang="en"))), True)
    agrees("C8 OR per value: an integer violates", EV_OR, data(*values("title", Literal("a"), TYPED)), False)
    agrees("C9 NOT per value: a language-tagged title conforms", EV_NOT, data(*values("title", TAGGED)), True)
    agrees("C9 NOT per value: a plain title violates", EV_NOT, data(*values("title", TAGGED, PLAIN)), False)
    agrees("C9 NOT per value: no title conforms", EV_NOT, data(), True)
    agrees("C10 a cardinality inside counts per value: each author has a name — one author without one violates",
           EV_CARD, data(*values("author", IRI_X, IRI_Y), *values("name", PLAIN, subject=IRI_X)), False)
    agrees("C10 ... every author with a name conforms (the focus itself has none)", EV_CARD,
           data(*values("author", IRI_X), *values("name", PLAIN, subject=IRI_X)), True)
    agrees("C11 nested EVERY_VALUE: every name of every author a string", EV_NESTED,
           data(*values("author", IRI_X), *values("name", PLAIN, subject=IRI_X)), True)
    agrees("C11 nested EVERY_VALUE: one integer name violates", EV_NESTED,
           data(*values("author", IRI_X), *values("name", TYPED, subject=IRI_X)), False)
    agrees("C12 CLOSED per value: each author has ex:name only — another property of an author violates", EV_CLOSED,
           data(*values("author", IRI_X), *values("name", PLAIN, subject=IRI_X),
                *values("age", TYPED, subject=IRI_X)), False)
    agrees("C12 CLOSED per value: the focus's own properties are not the values' (focus has ex:author)", EV_CLOSED,
           data(*values("author", IRI_X), *values("name", PLAIN, subject=IRI_X)), True)
    agrees("C13 OR(FLOAT, DOUBLE) per value: a float and a double together conform", EV_FLOAT_OR_DOUBLE,
           data(*values("score", typed("1", XSD.float), typed("2", XSD.double))), True)
    agrees("C13 OR(FLOAT, DOUBLE) per value: a decimal violates", EV_FLOAT_OR_DOUBLE,
           data(*values("score", typed("1", XSD.decimal))), False)
    agrees("C14 IF_THEN per value: an author with a name must have a literal name", EV_IF,
           data(*values("author", IRI_X), *values("name", IRI_Y, subject=IRI_X)), False)
    agrees("C14 IF_THEN per value: an author without a name conforms", EV_IF, data(*values("author", IRI_X)), True)
    for name, expression in (("EV_STRING", EV_STRING), ("EV_IRI", EV_IRI), ("EV_INVERSE", EV_INVERSE),
                             ("EV_SEQUENCE", EV_SEQUENCE), ("EV_OR", EV_OR), ("EV_NOT", EV_NOT), ("EV_CARD", EV_CARD),
                             ("EV_NESTED", EV_NESTED), ("EV_CLOSED", EV_CLOSED),
                             ("EV_FLOAT_OR_DOUBLE", EV_FLOAT_OR_DOUBLE), ("EV_IF", EV_IF)):
        guarded(f"C15 {name}: the generated semantic cases agree with the compiled artifact",
                lambda e=expression: cases_agree(e))


# -- D: CLOSED -------------------------------------------------------------------------------------------------

CLOSED_ONE = ir.closed([EX + "title"])  # ignores rdf:type (the builder's default)
CLOSED_TWO = ir.closed([EX + "title", EX + "author"])
CLOSED_STRICT = ir.closed([EX + "title"], ())  # rdf:type not ignored


def declarations(artifact, node=None):
    """The path-only property shapes of a closed node shape: {path: shape}."""
    graph = artifact["graph"]
    node = node if node is not None else root_of(artifact)
    return {path_of(graph, shape): shape for shape in property_shapes(graph, node)}


def closed_checks():
    def structure(artifact, declared, ignored):
        graph, root = artifact["graph"], root_of(artifact)
        found = declarations(artifact)
        heads = list(graph.objects(root, SH.ignoredProperties))
        return ((root, SH.closed, Literal(True)) in graph
                and set(found) == {URIRef(d) for d in declared}
                # path-only: rdf:type sh:PropertyShape and sh:path, nothing that would constrain the property
                and all(set(graph.predicates(shape)) == {RDF.type, SH.path} for shape in found.values())
                and (list(Collection(graph, heads[0])) == [URIRef(i) for i in ignored] if ignored else not heads)
                and len(heads) <= 1 and not has_min_count(graph))
    guarded("D1 CLOSED {title} ignoring rdf:type: the root node shape is sh:closed true, declares ex:title with a "
            "path-only property shape (no sh:minCount, no other component) and sh:ignoredProperties ( rdf:type )",
            lambda: structure(compiled(CLOSED_ONE)[2], [EX + "title"], [RDF_TYPE]))
    guarded("D2 CLOSED {title, author}: both declared, path-only, in the IR's order",
            lambda: structure(compiled(CLOSED_TWO)[2], [EX + "title", EX + "author"], [RDF_TYPE]))
    guarded("D3 CLOSED without ignored properties writes no sh:ignoredProperties (no rdf:type added implicitly)",
            lambda: structure(compiled(CLOSED_STRICT)[2], [EX + "title"], []))
    guarded("D4 the declarations are provenance DECLARED_PROPERTY (support for sh:closed, not a requirement of their "
            "own), mapped to the CLOSED node",
            lambda: (lambda a: sorted((n["role"], n["expression_path"]) for n in a["shape_nodes"]
                                      if n["shape_iri"] in {str(v) for v in declarations(a).values()})
                     == [("DECLARED_PROPERTY", "$"), ("DECLARED_PROPERTY", "$")])(compiled(CLOSED_TWO)[2]))
    guarded("D5 the ignored list keeps the exact IRIs, as a well-formed RDF list ending in rdf:nil",
            lambda: (lambda a: list(Collection(a["graph"], a["graph"].value(root_of(a), SH.ignoredProperties)))
                     == [URIRef(EX + "note"), RDF.type])(compiled(ir.closed([EX + "title"], [EX + "note", RDF_TYPE]))[2]))
    title, author, other = URIRef(EX + "title"), URIRef(EX + "author"), URIRef(EX + "unexpected")
    agrees("D6 only declared properties conform", CLOSED_TWO, data((FOCUS, title, PLAIN), (FOCUS, author, IRI_X)), True)
    agrees("D6 a declared property absent conforms (allowed is not required)", CLOSED_TWO, data((FOCUS, title, PLAIN)),
           True)
    agrees("D6 no property at all (rdf:type ignored) conforms", CLOSED_TWO, data(), True)
    agrees("D7 an unexpected property violates", CLOSED_TWO, data((FOCUS, title, PLAIN), (FOCUS, other, PLAIN)), False)
    agrees("D7 an unexpected property alone violates", CLOSED_ONE, data((FOCUS, other, IRI_X)), False)
    agrees("D8 an ignored property conforms", ir.closed([EX + "title"], [EX + "note", RDF_TYPE]),
           data((FOCUS, URIRef(EX + "note"), PLAIN)), True)
    agrees("D8 unexpected + ignored still violates (the unexpected one)", ir.closed([EX + "title"], [EX + "note",
                                                                                                      RDF_TYPE]),
           data((FOCUS, URIRef(EX + "note"), PLAIN), (FOCUS, other, PLAIN)), False)
    agrees("D9 several values of a declared property conform (no cardinality)", CLOSED_ONE,
           data((FOCUS, title, PLAIN), (FOCUS, title, Literal("y")), (FOCUS, title, IRI_X)), True)
    agrees("D10 an incoming unexpected property conforms (closedness is about outgoing properties)", CLOSED_ONE,
           data((IRI_X, other, FOCUS)), True)
    agrees("D11 rdf:type is not ignored unless the IR says so: a typed focus violates CLOSED without it",
           CLOSED_STRICT, data((FOCUS, title, PLAIN)), False)
    agrees("D11 ... and conforms untyped", CLOSED_STRICT, data((FOCUS, title, PLAIN), typed=False), True)
    agrees("D12 rdf:type declared (not ignored) is allowed too", ir.closed([EX + "title", RDF_TYPE], ()),
           data((FOCUS, title, PLAIN)), True)
    for name, expression in (("CLOSED_ONE", CLOSED_ONE), ("CLOSED_TWO", CLOSED_TWO), ("CLOSED_STRICT", CLOSED_STRICT),
                             ("CLOSED with an ignored property", ir.closed([EX + "title"], [EX + "note", RDF_TYPE])),
                             ("CLOSED with nothing declared", ir.closed())):
        guarded(f"D13 {name}: the generated semantic cases agree with the compiled artifact",
                lambda e=expression: cases_agree(e))
    guarded("D14 the generated cases discriminate CLOSED: some conform, some violate (rdf:type ignored)",
            lambda: (lambda cs: {c["expected_conforms"] for c in cs} == {True, False})(
                semantic_validation.generate_semantic_cases(meaning(CLOSED_TWO), {"kind": "CLASS", "iri": EX + "Book"})
                ["cases"]))
    guarded("D15 the generated cases for CLOSED include an unexpected property, an ignored one and a declared one",
            lambda: (lambda labels: any("unexpected" in x for x in labels) and any("ignored" in x for x in labels)
                     and any("declared" in x for x in labels))(
                [c["description"] for c in semantic_validation.generate_semantic_cases(
                    meaning(ir.closed([EX + "title"], [EX + "note", RDF_TYPE])),
                    {"kind": "CLASS", "iri": EX + "Book"})["cases"]]))
    for name, expression in (("AND(CLOSED, maxCount title 1)", ir.logical("AND", CLOSED_ONE, ir.card(None, 1, "title"))),
                             ("NOT(CLOSED)", ir.logical("NOT", CLOSED_ONE)),
                             ("OR(CLOSED, a class)", ir.logical("OR", CLOSED_ONE, PERSON_HERE)),
                             ("IF_THEN(an author, CLOSED)", ir.node("IF_THEN", condition=ir.card(1),
                                                                    consequence=CLOSED_TWO))):
        guarded(f"D16 {name}: compiles, the closed operand declares its own properties, the cases agree",
                lambda e=expression: cases_agree(e))
    agrees("D17 AND(CLOSED{title}, maxCount title 1): two titles violate, one conforms (the sibling is kept)",
           ir.logical("AND", CLOSED_ONE, ir.card(None, 1, "title")),
           data((FOCUS, title, PLAIN), (FOCUS, title, Literal("y"))), False)
    agrees("D17 ... one title conforms", ir.logical("AND", CLOSED_ONE, ir.card(None, 1, "title")),
           data((FOCUS, title, PLAIN)), True)
    agrees("D18 NOT(CLOSED{title}): an unexpected property makes it conform", ir.logical("NOT", CLOSED_ONE),
           data((FOCUS, other, PLAIN)), True)
    agrees("D18 NOT(CLOSED{title}): only the title violates it", ir.logical("NOT", CLOSED_ONE),
           data((FOCUS, title, PLAIN)), False)


# -- E: composition — CLOSED with sibling constraints of the same focus ------------------------------------------

INVOICE = EX + "Invoice"
NUMBER, DATE = EX + "number", EX + "date"
C1_CLOSED = ir.closed([NUMBER, DATE])
C2_NUMBER_STRING = ir.every_value(p("number"), STRING_HERE)
C3_DATE_MAX = ir.card(None, 1, "date")
INVOICE_IR = (("C1", C1_CLOSED), ("C2", C2_NUMBER_STRING), ("C3", C3_DATE_MAX))


def invoice_document(order):
    """The three constraints compiled separately and merged as the Integrator merges them (blank nodes standardized
    apart per artifact), in ``order``."""
    graph = Graph()
    for cid, expression in order:
        _, _, artifact = compiled(expression, cid, focus=INVOICE)
        graph += standardize_apart(artifact, cid)
    return graph


def invoice_data(*triples):
    return data(*triples, focus_class=URIRef(INVOICE))


def composition_checks():
    document = invoice_document(INVOICE_IR)
    reversed_document = invoice_document(tuple(reversed(INVOICE_IR)))
    conjunction = ir.logical("AND", *(e for _, e in INVOICE_IR))
    number, date = URIRef(NUMBER), URIRef(DATE)
    rows = [("number and one date", [(FOCUS, number, Literal("A-1")), (FOCUS, date, Literal("2026-01-01"))], True),
            ("nothing (neither property is required)", [], True),
            ("a number only", [(FOCUS, number, Literal("A-1"))], True),
            ("a date only", [(FOCUS, date, Literal("2026-01-01"))], True),
            ("an integer number (C2)", [(FOCUS, number, TYPED)], False),
            ("two dates (C3)", [(FOCUS, date, Literal("2026-01-01")), (FOCUS, date, Literal("2026-01-02"))], False),
            ("an unexpected property (C1)", [(FOCUS, number, Literal("A-1")), (FOCUS, URIRef(EX + "total"), TYPED)],
             False)]
    for label, triples, expected in rows:
        graph = invoice_data(*triples)
        guarded(f"E1 Invoice {{C1 CLOSED number/date, C2 every number a string, C3 at most one date}}: {label} -> "
                f"{expected} (the IR conjunction, the merged document in both orders)",
                lambda g=graph, e=expected: semantic_validation.holds(conjunction, g, FOCUS) == e
                and engine(document, g) == e and engine(reversed_document, g) == e)
    guarded("E2 the merged document does not depend on the order the constraints were compiled or merged",
            lambda: isomorphic(document, reversed_document))
    guarded("E3 C1's declarations carry no sibling semantics (path-only), and C2/C3 keep theirs in their own shapes: "
            "sh:datatype and sh:maxCount occur once each, never on a declaration",
            lambda: (lambda c1: all(set(c1["graph"].predicates(sh)) == {RDF.type, SH.path}
                                    for sh in declarations(c1).values()))(compiled(C1_CLOSED, "C1", INVOICE)[2])
            and len(list(document.triples((None, SH.datatype, None)))) == 1
            and len(list(document.triples((None, SH.maxCount, None)))) == 1
            and not has_min_count(document))
    guarded("E4 CLOSED alone is self-sufficient: compiled without its siblings, it already allows number and date",
            lambda: engine(compiled(C1_CLOSED, "C1", INVOICE)[2]["graph"],
                           invoice_data((FOCUS, number, TYPED), (FOCUS, date, PLAIN), (FOCUS, date, TAGGED))))


# -- F: capability ---------------------------------------------------------------------------------------------

NEW_CORE = {"CLOSED": cf.CLOSED, "NODE_KIND": cf.NODE_KIND, "EVERY_VALUE": cf.EVERY_VALUE, "FLOAT": cf.FLOAT,
            "DOUBLE": ir.datatype("DOUBLE"), "ANY_URI": ir.datatype("ANY_URI"),
            "LANG_STRING": ir.datatype("LANG_STRING"), "Core AND holding NODE_KIND": cf.MIXED_CORE,
            "NOT(CLOSED)": cf.NESTED_CLOSED, "EVERY_VALUE(OR(...))": EV_OR, "nested EVERY_VALUE": EV_NESTED}
FAMILIES_BEFORE = {name: "SHACL_CORE" for name in NEW_CORE}


def capability_checks():
    for name, expression in NEW_CORE.items():
        guarded(f"F1 {name}: SHACL_CORE (unchanged), core_lowering_gap None, planned CORE (COMPILED_CORE, lowering "
                f"AVAILABLE)",
                lambda e=expression, n=name: cf.family(e) == FAMILIES_BEFORE[n] and cf.gap(e) is None
                and cf.plan_of(e)[:2] == ("PLANNED", "CORE")
                and planner.plan_route(cf.plan_of(e)[2])["route_family"] == "COMPILED_CORE")
    guarded("F2 every IR value datatype and node kind plans CORE",
            lambda: all(cf.plan_of(ir.datatype(d))[1] == "CORE" for d in state_module.VALUE_DATATYPE_NAMES)
            and all(cf.plan_of(ir.node_kind(k))[1] == "CORE" for k in state_module.NODE_KINDS))
    # the SPARQL compiler now
    # compiles NODE_KIND, CLOSED and EVERY_VALUE, so the planner's PREFER_SPARQL test seam compiles these Core meanings
    # as SPARQL too, while AUTO keeps them Core (production cannot ask for PREFER_SPARQL any more).
    guarded("F3 a Core meaning holding a construct: AUTO plans CORE; only the planner's PREFER_SPARQL test seam compiles it as SPARQL (SPARQL_BY_PREFERENCE), never synthesis",
            lambda: all(cf.plan_of(e)[:2] == ("PLANNED", "CORE")
                        and cf.plan_of(e, "PREFER_SPARQL")[:2] == ("PLANNED", "SPARQL_BY_PREFERENCE")
                        for e in (cf.CLOSED, cf.NODE_KIND, cf.EVERY_VALUE, cf.MIXED_CORE)))
    guarded('F3b the SPARQL compiler declares NODE_KIND, CLOSED and EVERY_VALUE compiled (never a crash)',
            lambda: all(sparql_compilation.sparql_compilation_gap(meaning(e)) is None for e in
                        (cf.NODE_KIND, cf.CLOSED, cf.EVERY_VALUE, ir.node_kind("IRI", ir.FOCUS))))
    for name, expression in (("OR(path = path, CLOSED)", cf.NON_CORE_WITH_CLOSED),
                             ("EVERY_VALUE over path = path", cf.EVERY_NON_CORE),
                             ("OR(path = path, NODE_KIND)", ir.logical("OR", cf.PATH_EQUALITY, cf.NODE_KIND))):
        guarded(f'F4 {name}: still STRUCTURED_NON_CORE, never Core-lowerable; compiles the whole IR as SPARQL (REQUIRES_SPARQL), never SPARQL synthesis or Direct',
                lambda e=expression: cf.family(e) == "STRUCTURED_NON_CORE"
                and cf.plan_of(e)[:2] == ("PLANNED", "REQUIRES_SPARQL")
                and planner.plan_route(cf.plan_of(e)[2])["route_family"] == "COMPILED_SPARQL")
    guarded("F5 path = path and a multi-step compared side stay STRUCTURED_NON_CORE, compiled SPARQL",
            lambda: all(cf.family(e) == "STRUCTURED_NON_CORE" and cf.plan_of(e)[:2] == ("PLANNED", "REQUIRES_SPARQL")
                        for e in (cf.PATH_EQUALITY, cf.COMPLEX_RHS)))
    float_or_equality = ir.logical("OR", cf.PATH_EQUALITY, ir.datatype("FLOAT"))
    guarded('F6 SPARQL datatype parity: a structured non-Core meaning holding a datatype compiles to SPARQL (REQUIRES_SPARQL), its query is well formed for xsd:float',
            lambda: cf.plan_of(float_or_equality)[:2] == ("PLANNED", "REQUIRES_SPARQL")
            and sparql_compilation.sparql_compilation_gap(meaning(float_or_equality)) is None)
    for name in ("FLOAT", "DOUBLE", "ANY_URI", "LANG_STRING", "STRING", "INTEGER"):
        expression = ir.logical("OR", cf.PATH_EQUALITY, ir.datatype(name))
        guarded(f"F7 SPARQL parity, OR(path = path, DATATYPE {name}): the compiled query agrees with the oracle on "
                f"every generated case",
                lambda e=expression: sparql_cases_agree(e))
        # Under OR the vacuous path = path hides the datatype branch; AND exposes it.
        expression = ir.logical("AND", cf.PATH_EQUALITY, ir.datatype(name))
        guarded(f"F7b SPARQL parity, AND(path = path, DATATYPE {name}): the compiled query agrees with the oracle on "
                f"every generated case",
                lambda e=expression: sparql_cases_agree(e))
    guarded('F8 the structured stop set is declared once and read by the planner: a seam that lowers nothing still stops a structured meaning (F2)',
            lambda: "structured_lowering_gap(" in inspect.getsource(planner.plan_constraint))
    guarded("F9 the structured stop names exactly the constructs the SPARQL compiler does not compile",
            lambda: all((planner.structured_lowering_gap(meaning(e)) is not None)
                        == (sparql_compilation.sparql_compilation_gap(meaning(e)) is not None)
                        for e in (cf.CLOSED, cf.NODE_KIND, cf.EVERY_VALUE, ir.datatype("FLOAT"),
                                  ir.datatype("LANG_STRING"), ir.card(1), cf.PATH_EQUALITY, EV_OR,
                                  ir.closed([EX + "a"], []))))
    guarded("F10 the gap checker still reads the lowering's declared capability (_unlowered), and a seam that "
            "declares CLOSED unlowered stops it again as core_lowering_unavailable",
            lambda: seam_stop(cf.CLOSED) == ("FAILURE", "core_lowering_unavailable"))


@contextlib.contextmanager
def unlowered(kind):
    original = planner._unlowered
    planner._unlowered = lambda node, at: f"{at}: {node['kind']} (seam)" if node["kind"] == kind else original(node, at)
    try:
        yield
    finally:
        planner._unlowered = original


def seam_stop(expression):
    with unlowered(expression["kind"]):
        return cf.plan_of(expression)[:2]


def sparql_cases_agree(expression):
    from text2shacl.generation.sparql.generator import generate_sparql_artifact
    m = meaning(expression)
    plan = planner.plan_constraint(m, classify(m, REGISTRY), REGISTRY, AUTO)
    artifact = generate_sparql_artifact(plan, NS, "R1")
    cases = semantic_validation.generate_semantic_cases(m, plan["target"])["cases"]
    conforms, _ = semantic_validation.execute_semantic_cases(cases, artifact["graph"])
    wrong = [c["case_id"] for c in cases if conforms[c["case_id"]] != c["expected_conforms"]
             and not semantic_validation.known_divergence("SPARQL", c["traits"])]
    return bool(cases) and not wrong


# -- G: no regression of the Core lowering that existed --------------------------------------------------------

OLD_CORE = {
    "minCount/maxCount": ir.card(1, 3),
    "datatype INTEGER": ir.datatype("INTEGER"), "datatype STRING": ir.datatype("STRING"),
    "datatype DATE": ir.datatype("DATE"), "datatype BOOLEAN": ir.datatype("BOOLEAN"),
    "class": ir.klass(), "class on the focus": ir.klass(EX + "Book", ir.FOCUS),
    "hasValue": ir.node("REQUIRED_VALUE", path=p("status"), value={"iri": EX + "Active"}),
    "in": ir.node("VALUE_IN", path=p("status"), values=[{"iri": EX + "A"}, ir.literal("2")]),
    "pattern + lengths": ir.node("STRING_FORM", path=p("code"), pattern="^[A-Z]+$", min_length=2, max_length=8),
    "numeric bound": ir.compare(">=", ir.literal("18")),
    "literal = / !=": ir.logical("AND", ir.compare("=", ir.literal("3")), ir.compare("!=", ir.literal("4"))),
    "path < / disjoint": ir.logical("AND", ir.compare("<", p("limit")), ir.compare("!=", p("other"))),
    "logical XOR/NOT": ir.logical("XOR", ir.card(1), ir.logical("NOT", ir.klass())),
    "IF_THEN": ir.node("IF_THEN", condition=ir.card(1), consequence=ir.klass()),
    "inverse / sequence paths": ir.node("CARDINALITY", path={"steps": [ir.step("author", True), ir.step("name")]},
                                        min_count=1),
}


def regression_checks():
    for name, expression in OLD_CORE.items():
        guarded(f"G1 {name}: still CORE, the generated cases agree, the validator verifies it",
                lambda e=expression: cf.plan_of(e)[:2] == ("PLANNED", "CORE") and cases_agree(e) and verified(e))
    guarded("G2 the historical datatype lowering is unchanged: INTEGER -> xsd:integer, STRING -> xsd:string",
            lambda: set(compiled(ir.datatype("INTEGER"))[2]["graph"].objects(None, SH.datatype)) == {XSD.integer}
            and set(compiled(ir.datatype("STRING"))[2]["graph"].objects(None, SH.datatype)) == {XSD.string})


# -- H: artifact validation --------------------------------------------------------------------------------------

def validation_checks():
    for name, expression in (("NODE_KIND", cf.NODE_KIND), ("NODE_KIND on the focus", ir.node_kind("IRI", ir.FOCUS)),
                             ("FLOAT", cf.FLOAT), ("ANY_URI", ir.datatype("ANY_URI")),
                             ("LANG_STRING", ir.datatype("LANG_STRING")), ("DOUBLE", ir.datatype("DOUBLE")),
                             ("EVERY_VALUE class", cf.EVERY_VALUE), ("EVERY_VALUE inverse", EV_INVERSE),
                             ("EVERY_VALUE sequence", EV_SEQUENCE), ("EVERY_VALUE OR", EV_OR),
                             ("EVERY_VALUE CLOSED", EV_CLOSED), ("EVERY_VALUE cardinality", EV_CARD),
                             ("CLOSED", CLOSED_TWO), ("CLOSED strict", CLOSED_STRICT),
                             ("CLOSED ignoring a property", ir.closed([EX + "title"], [EX + "note", RDF_TYPE])),
                             ("NOT(CLOSED)", cf.NESTED_CLOSED), ("Core AND holding NODE_KIND", cf.MIXED_CORE)):
        guarded(f"H1 {name}: the five validator layers pass (RDF structure, SHACL-SHACL, exact regeneration, IRI "
                f"safety, provenance): VALID, COMPILED_FROM_IR",
                lambda e=expression: verified(e))
    guarded("H2 NODE target: CLOSED and NODE_KIND on a NODE focus verify too",
            lambda: verified(CLOSED_STRICT, "NODE") and verified(cf.NODE_KIND, "NODE"))
    guarded("H3 the artifact names only the constraint's IRIs: a CLOSED declared/ignored property outside the IR is an "
            "unauthorized IRI (IRI_SAFETY reads the CLOSED lists)",
            lambda: tampered_closed_iri_refused())
    guarded("H4 the generation mode stays COMPILED_CORE (no new mode for the new constructs)",
            lambda: {compiled(e)[2]["generation_mode"] for e in (cf.CLOSED, cf.NODE_KIND, cf.EVERY_VALUE, cf.FLOAT)}
            == {"COMPILED_CORE"} and "COMPILED_CLOSED" not in state_module.GENERATION_MODES)


def tampered_closed_iri_refused():
    m, plan, artifact = compiled(CLOSED_TWO)
    tampered = copy.deepcopy(artifact)
    tampered["graph"] = Graph() + artifact["graph"]
    root = root_of(artifact)
    head = tampered["graph"].value(root, SH.ignoredProperties)
    tampered["graph"].set((head, RDF.first, URIRef("http://evil.example/p")))
    result = validate_artifact(tampered, plan, m, shape_namespace=NS, requirement="R1")
    return result["status"] == "INVALID" and any(c["code"] == "unauthorized_iri" and c["status"] == "FAIL"
                                                 for c in result["checks"])


# -- I: oracle independence --------------------------------------------------------------------------------------

def oracle_checks():
    source = inspect.getsource(semantic_validation)
    guarded("I1 the oracle imports no compiler and no generator (it evaluates the IR, never the compiled SHACL)",
            lambda: "constraint_planner" not in source and "core_generator" not in source
            and "sparql_generator" not in source and "NODE_KIND_IRIS" not in source)
    guarded("I2 holds evaluates NODE_KIND from RDF term kinds (the hand-written table, every node kind)",
            lambda: all(semantic_validation.holds(ir.node_kind(k), data(*values("author", term)), FOCUS) == expected
                        for k in state_module.NODE_KINDS for (_, term), expected in zip(COLUMNS, NODE_KIND_TABLE[k])))
    guarded("I3 holds keeps RDF datatype identity: 1.5^^xsd:float is not DOUBLE, \"x\"@en is not STRING, an IRI is not "
            "ANY_URI",
            lambda: not semantic_validation.holds(ir.datatype("DOUBLE"), data(*values("code", typed("1.5", XSD.float))),
                                                  FOCUS)
            and not semantic_validation.holds(ir.datatype("STRING"), data(*values("code", TAGGED)), FOCUS)
            and not semantic_validation.holds(ir.datatype("ANY_URI"), data(*values("code", URIRef(URL))), FOCUS))
    guarded("I4 holds evaluates EVERY_VALUE on each value, CLOSED on the node's outgoing properties",
            lambda: semantic_validation.holds(EV_CARD, data(*values("author", IRI_X),
                                                            *values("name", PLAIN, subject=IRI_X)), FOCUS)
            and not semantic_validation.holds(CLOSED_ONE, data((FOCUS, URIRef(EX + "z"), PLAIN)), FOCUS))
    huge = ir.closed([f"urn:p:{n}" for n in range(semantic_validation.MAX_CASE_TRIPLES + 4)], ())
    guarded("I5 the witness bounds hold for CLOSED and EVERY_VALUE: a CLOSED declaring more properties than a case "
            "may hold builds no oversized case and records a witness_limit (Codex review finding)",
            lambda: all(max(len(c["data_graph"]) for c in cs["cases"]) <= semantic_validation.MAX_CASE_TRIPLES + 2
                        and any(x["code"] == "witness_limit" for x in cs["limitations"])
                        for cs in (semantic_validation.generate_semantic_cases(meaning(e), {"kind": "NODE",
                                                                                           "iri": EX + "b1"})
                                   for e in (huge, ir.every_value(p("author"), huge)))))


# -- J: pipeline -------------------------------------------------------------------------------------------------

LANG_KIT = {"text": "The pages of a Book must be a language-tagged string.",
            "links": (("Book", "CLASS", s.BOOK, s.CLASS), ("pages", "PROPERTY", s.PAGES, s.DATATYPE)),
            "ground": s.grounded(lambda m: {"kind": "VALUE_TYPE", "path": [s.step(m, "pages")],
                                            "datatype": "LANG_STRING"})}
CLOSED_TYPE_KIT = {"text": "Every Book is closed, apart from its rdf:type.", "links": (("Book", "CLASS", s.BOOK, s.CLASS),),
                   "ground": s.grounded(lambda m: {"kind": "CLOSED", "declared_properties": ["R1"],
                                                   "ignored_properties": ["S1"]})}
# (name, kits, the constraint under test, a construct its artifact must carry)
PIPELINE_RUNS = [("J1 NODE_KIND", (cf.NODE_KIND_KIT,), "C1", SH.nodeKind),
                 ("J2 EVERY_VALUE", (cf.EVERY_KIT,), "C1", SH.node),
                 ("J3 datatype FLOAT", (cf.FLOAT_KIT,), "C1", SH.datatype),
                 ("J4 datatype LANG_STRING", (LANG_KIT,), "C1", SH.datatype),
                 ("J5 CLOSED (with the author constraint beside it)", (s.CORE, cf.CLOSED_KIT), "C2", SH.closed),
                 ("J6 CLOSED ignoring rdf:type (with the author constraint)", (s.CORE, CLOSED_TYPE_KIT), "C2",
                  SH.closed)]


def _of(run, key, cid):
    return next((item for item in run.state.get(key) or [] if item["constraint_id"] == cid), None)


def pipeline_checks():
    for name, kits, cid, predicate in PIPELINE_RUNS:
        run = s.Run(*kits)
        try:
            result = run.go()
        except Exception as exc:  # noqa: BLE001
            check(f"{name}: the run [crash: {type(exc).__name__}: {exc}]", False)
            continue
        plan = _of(run, "constraint_plans", cid) or {}
        artifact = _of(run, "core_artifacts", cid) or {}
        entry = run.entry(cid)
        check(f"{name}: GROUNDED -> planned CORE -> COMPILED_CORE artifact carrying {predicate.n3()} -> VALID / "
              f"COMPILED_FROM_IR -> INCLUDED (entry {entry.get('status')} {entry.get('reason_code')})",
              plan.get("status") == "PLANNED" and (plan.get("plan") or {}).get("selection") == "CORE"
              and artifact.get("generation_mode") == "COMPILED_CORE"
              and any(artifact["graph"].triples((None, predicate, None)))
              and (entry["generation_mode"], entry["assurance"], entry["status"])
              == ("COMPILED_CORE", "COMPILED_FROM_IR", "INCLUDED"))
        check(f"{name}: no core_lowering_unavailable, no Direct, no R3/R4, no fallback, no correction; models called: "
              f"decomposer, Target Selector, grounder only ({run.calls()})",
              not _of(run, "constraint_execution_failures", cid) and cf._no_recovery(run, cid)
              and run.calls("corrector") == 0 and set(run.calls()) <= {"decomposer", s.SELECTOR_ROLE, "grounder"})
        check(f"{name}: the document is COMPLETE, SERIALIZED and final VALID ({result.status})",
              result.valid and run.details["integration_status"] == "COMPLETE"
              and run.details["final_validation"]["status"] == "VALID")
    closed_document_checks()
    compiler_failure_checks()


def closed_document_checks():
    run = s.Run(s.CORE, CLOSED_TYPE_KIT)
    result = run.go()
    shapes = Graph().parse(data=result.shape, format="turtle")
    author, pages = URIRef(s.AUTHOR), URIRef(s.PAGES)
    rows = [("a Book with an author only", [(FOCUS, author, IRI_X)], True),
            ("a Book without an author (C1's minCount, not CLOSED)", [], False),
            ("a Book with an author and pages (not declared)", [(FOCUS, author, IRI_X), (FOCUS, pages, TYPED)], False)]
    for label, triples, expected in rows:
        check(f"J7 the final document of 'must have an author' + 'closed apart from rdf:type': {label} -> {expected}",
              engine(shapes, data(*triples)) == expected)


def compiler_failure_checks():
    """A genuine compiler failure on a newly lowered construct stays that Core route's failure."""
    original = core_generator._Writer.components

    def broken(self, subject, components, name, *rest, **kw):
        if any(isinstance(c, dict) and c.get("component") == "NODE_KIND" for c in components or []):
            raise core_generator.GenerationFailure("invalid_core_plan", "seam: the generator breaks on sh:nodeKind")
        return original(self, subject, components, name, *rest, **kw)

    core_generator._Writer.components = broken
    try:
        run = s.Run(cf.NODE_KIND_KIT)
        result = run.go()
    finally:
        core_generator._Writer.components = original
    error = run.details.get("system_error") or {}
    check(f"J8 a generator failure on NODE_KIND (seam): the generator's error stays the diagnosis (generate_core "
          f"{error.get('type')}), the run FAILED — no Direct, no R3/R4, no fallback, no correction; models called: "
          f"decomposer, Target Selector, grounder only ({run.calls()})",
          error.get("node") == "generate_core" and error.get("type") == "invalid_core_plan"
          and error.get("constraint_id") == "C1" and cf._no_recovery(run, "C1") and run.calls("corrector") == 0
          and set(run.calls()) <= {"decomposer", s.SELECTOR_ROLE, "grounder"}
          and result.status == "FAILED" and not result.valid)

    original_lower = planner.lower_to_core

    def wrong_kind(constraint):
        plan = original_lower(constraint)
        for shape in _shapes(plan):
            for component in shape.get("components") or []:
                if component.get("component") == "NODE_KIND":
                    component["iri"] = str(SH.Literal)
        return plan

    planner.lower_to_core = wrong_kind
    try:
        run = s.Run(cf.NODE_KIND_KIT)
        result = run.go()
    finally:
        planner.lower_to_core = original_lower
    validation = _of(run, "constraint_validations", "C1") or {}
    check("J9 a faulty deterministic compiler passes regeneration; independent offline semantics detects it",
          validation.get("status") == "VALID" and validation.get("assurance") == "COMPILED_FROM_IR"
          and validation.get("generation_mode") == "COMPILED_CORE"
          and cf._no_recovery(run, "C1") and run.calls("corrector") == 0 and result.valid
          and not engine(Graph().parse(data=result.shape, format="turtle"), data(*values("author", IRI_X))))



def _shapes(plan):
    """Every CoreShapePlan nested in a plan (logical operands, NOT and sh:node shapes)."""
    found = [plan]
    for operand in plan.get("operands") or []:
        found += _shapes(operand)
    for component in plan.get("components") or []:
        if isinstance(component.get("shape"), dict):
            found += _shapes(component["shape"])
    return found


# -- K: the DATATYPE oracle — datatype identity and the XSD lexical space -------------------

def parsed(lexical, datatype):
    """A typed literal as rdflib parses it from N-Triples (normalized when rdflib can read it)."""
    graph = Graph().parse(data=f'<urn:s> <urn:p> "{lexical}"^^<{datatype}> .', format="nt")
    return next(graph.objects())


def oracle_and_engine(name, term):
    return verdicts(ir.datatype(name), data(*values("code", term)))


# (datatype, lexical form) the XSD 1.1 lexical space holds, rdflib reads, pySHACL accepts: written by hand.
LEXICAL_VALID = [("FLOAT", "3.14"), ("FLOAT", "1e5"), ("FLOAT", "1E-3"), ("FLOAT", "INF"), ("FLOAT", "-INF"),
                 ("FLOAT", "+INF"), ("FLOAT", "NaN"), ("FLOAT", ".5e1"), ("FLOAT", "1."), ("DOUBLE", "1.5E0"),
                 ("DOUBLE", "-INF"), ("DOUBLE", "NaN"), ("DOUBLE", "3.14"), ("INTEGER", "12"), ("INTEGER", "-0"),
                 ("INTEGER", "+7"), ("INTEGER", "007"), ("DECIMAL", "1.5"), ("DECIMAL", "-.5"), ("DECIMAL", "5."),
                 ("DECIMAL", "+1"), ("BOOLEAN", "true"), ("BOOLEAN", "0"), ("BOOLEAN", "1"), ("DATE", "2026-01-01"),
                 ("DATE", "2026-01-01Z"), ("DATE", "2026-01-01+02:00"), ("DATE", "2024-02-29"),
                 ("DATETIME", "2026-01-01T10:00:00"), ("DATETIME", "2026-01-01T10:00:00Z"),
                 ("DATETIME", "2026-01-01T10:00:00.5+01:00"), ("ANY_URI", "https://example.org/a"), ("ANY_URI", "a b")]
# The correct datatype IRI, a malformed lexical form: rdflib flags it ill-typed, pySHACL rejects it, so must the oracle.
LEXICAL_MALFORMED = [("FLOAT", "not-a-float"), ("FLOAT", "0x1p3"), ("DOUBLE", "not-a-double"), ("INTEGER", "1.5"),
                     ("INTEGER", "1x"), ("INTEGER", ""), ("DECIMAL", "abc"), ("DECIMAL", "."), ("BOOLEAN", "TRUE"),
                     ("BOOLEAN", "yes"), ("DATE", "not-a-date"), ("DATE", "2026-13-01"), ("DATE", "2026-02-30"),
                     ("DATE", "2026-1-1"), ("DATE", "2023-02-29"), ("DATETIME", "x"), ("DATETIME", "2026-01-01T25:00:00")]
# Outside the XSD lexical space, yet read by rdflib's Python conversion (so accepted by pySHACL): the oracle follows
# XSD and the disagreement is the listed engine divergence, never the oracle's verdict.
LEXICAL_ENGINE_LENIENT = [("INTEGER", "1_000"), ("INTEGER", "١٢"), ("INTEGER", " 12 "), ("DECIMAL", "1e3"),
                          ("DECIMAL", "INF"), ("DECIMAL", "NaN"), ("DECIMAL", "1_0.5"), ("FLOAT", "Infinity"),
                          ("FLOAT", "inf"), ("FLOAT", "nan"), ("FLOAT", "1_0"), ("DOUBLE", "Infinity"),
                          ("DOUBLE", "1_0"), ("DATE", "2026-W01-1"), ("DATETIME", "2026-01-01"),
                          ("DATETIME", "2026-01-01 10:00:00"), ("DATETIME", "20260101T100000")]


def datatype_oracle_checks():
    iri = lambda n: URIRef(DATATYPE_EXPECTED[n])  # noqa: E731
    for name, lexical in LEXICAL_VALID:
        agrees(f"K1 {name} {lexical!r}: the right datatype IRI, a well-formed lexical form",
               ir.datatype(name), data(*values("code", typed(lexical, iri(name)))), True)
    for name, lexical in LEXICAL_MALFORMED:
        agrees(f"K2 {name} {lexical!r}: the right datatype IRI, a malformed lexical form",
               ir.datatype(name), data(*values("code", typed(lexical, iri(name)))), False)
        guarded(f"K2 {name} {lexical!r} as rdflib parses it: rejected by both",
                lambda n=name, x=lexical: oracle_and_engine(n, parsed(x, DATATYPE_EXPECTED[n])) == (False, False))
    for name, lexical in LEXICAL_ENGINE_LENIENT:
        term = typed(lexical, iri(name))
        guarded(f"K3 {name} {lexical!r}: outside the XSD lexical space — the oracle rejects it although rdflib reads "
                f"it (pySHACL, taking rdflib's reading, accepts it: characterized engine leniency, never followed)",
                lambda n=name, x=term: oracle_and_engine(n, x) == (False, True))
    for name, wrong in (("FLOAT", typed("1.5", XSD.double)), ("DOUBLE", typed("1.5", XSD.float)),
                        ("INTEGER", typed("12", XSD.decimal)), ("DATE", typed("2026-01-01T00:00:00", XSD.dateTime)),
                        ("DECIMAL", typed("1.5", XSD.float)), ("BOOLEAN", typed("true", XSD.string))):
        agrees(f"K4 {name}: a well-formed literal of another datatype IRI is rejected", ir.datatype(name),
               data(*values("code", wrong)), False)
    for name in state_module.VALUE_DATATYPE_NAMES:
        agrees(f"K5 {name}: an IRI node is never a literal of the datatype", ir.datatype(name),
               data(*values("code", URIRef(URL))), False)
        agrees(f"K5 {name}: a blank node is never a literal of the datatype", ir.datatype(name),
               data(*values("code", BLANK)), False)
    agrees("K6 LANG_STRING: a language-tagged literal conforms", ir.datatype("LANG_STRING"),
           data(*values("code", Literal("hola", lang="es"))), True)
    agrees("K6 LANG_STRING: an xsd:string does not", ir.datatype("LANG_STRING"),
           data(*values("code", typed("hola", XSD.string))), False)
    agrees("K6 STRING: an xsd:string and a plain literal conform, a language-tagged one does not", ir.datatype("STRING"),
           data(*values("code", typed("hola", XSD.string), Literal("x"), Literal(""))), True)
    agrees("K6 STRING: a language-tagged literal violates", ir.datatype("STRING"),
           data(*values("code", Literal("hola", lang="es"))), False)
    agrees("K7 ANY_URI: any lexical form of an xsd:anyURI literal (XSD 1.1, as pySHACL)", ir.datatype("ANY_URI"),
           data(*values("code", typed("a b", XSD.anyURI), typed("", XSD.anyURI))), True)
    agrees("K7 ANY_URI: the same URI as an IRI node violates", ir.datatype("ANY_URI"),
           data(*values("code", URIRef(URL))), False)
    guarded("K8 the lexical rule is not Python coercion: every engine-lenient form is one float()/int()/Decimal()/"
            "fromisoformat() reads, yet the oracle rejects it",
            lambda: all(not semantic_validation.holds(ir.datatype(n), data(*values("code", typed(x, iri(n)))), FOCUS)
                        for n, x in LEXICAL_ENGINE_LENIENT))
    guarded("K9 rdflib's leniency is no runtime divergence: no generated case holds such a form (K13/K14), so the "
            "audited KNOWN_ENGINE_DIVERGENCES list is unchanged and a case that did would be an unexcused mismatch",
            lambda: not any("lexical_form" in d["trait"] and "non_xsd" in d["trait"]
                            for d in semantic_validation.KNOWN_ENGINE_DIVERGENCES))
    from text2shacl.text.literal_forms import xsd_lexically_valid
    guarded("K9b the lexical helper answers a boolean for any year length (XSD bounds no year): 5000-digit years, "
            "leap rule by the last four digits (Codex review finding)",
            lambda: xsd_lexically_valid("1" * 5000 + "-01-01", "DATE") is True
            and xsd_lexically_valid("1" * 4995 + "10000-02-29", "DATE") is True
            and xsd_lexically_valid("1" * 4995 + "10100-02-29", "DATE") is False
            and xsd_lexically_valid("-" + "1" * 5000 + "-01-01T00:00:00", "DATETIME") is True
            and xsd_lexically_valid("-0004-02-29", "DATE") and not xsd_lexically_valid("1900-02-29", "DATE")
            and xsd_lexically_valid("0000-02-29", "DATE"))
    guarded("K10 the neutral lexical helper owns the rule: text2shacl.text.literal_forms.xsd_lexically_valid, read by the oracle",
            lambda: "xsd_lexically_valid" in inspect.getsource(semantic_validation._has_datatype))
    guarded("K11 the oracle never compiles: holds and the case builder work with the Core compiler and generator "
            "disabled", lambda: oracle_without_compiler())
    guarded("K12 the Core lowering of a datatype is unchanged: exactly the root, its target, one property shape with "
            "sh:path ex:code and sh:datatype — for the ten datatypes",
            lambda: all(compiled_datatype_is_canonical(n) for n in state_module.VALUE_DATATYPE_NAMES))
    for name in ("FLOAT", "DOUBLE"):
        guarded(f"K13 {name}: the generated cases hold INF (a special value of the lexical space) and an ill-typed "
                f"form, and no form outside the XSD lexical space (no divergence warning on a right artifact)",
                lambda n=name: generated_datatype_terms(n))
    for name in state_module.VALUE_DATATYPE_NAMES:
        guarded(f"K14 {name}: the generated cases agree with the compiled artifact without any divergence",
                lambda n=name: cases_agree_strictly(ir.datatype(n)))


def oracle_without_compiler():
    def refuse(*args, **kwargs):
        raise AssertionError("the oracle called the compiler")
    saved = planner.lower_to_core, planner.plan_constraint, core_generator.generate_core_artifact
    planner.lower_to_core = planner.plan_constraint = core_generator.generate_core_artifact = refuse
    try:
        cases = semantic_validation.generate_semantic_cases(meaning(ir.datatype("FLOAT")),
                                                            {"kind": "CLASS", "iri": EX + "Book"})["cases"]
        return bool(cases) and not semantic_validation.holds(ir.datatype("FLOAT"), data(*values(
            "code", typed("x", XSD.float))), FOCUS)
    finally:
        planner.lower_to_core, planner.plan_constraint, core_generator.generate_core_artifact = saved


def compiled_datatype_is_canonical(name):
    _, _, artifact = compiled(ir.datatype(name))
    root, prop = URIRef(NS + "R1-C1"), URIRef(NS + "R1-C1-prop")
    expected = Graph()
    for triple in ((root, RDF.type, SH.NodeShape), (root, SH.targetClass, BOOK), (root, SH.property, prop),
                   (prop, RDF.type, SH.PropertyShape), (prop, SH.path, URIRef(EX + "code")),
                   (prop, SH.datatype, URIRef(DATATYPE_EXPECTED[name]))):
        expected.add(triple)
    return isomorphic(artifact["graph"], expected)


def generated_datatype_terms(name):
    cases = semantic_validation.generate_semantic_cases(meaning(ir.datatype(name)),
                                                        {"kind": "CLASS", "iri": EX + "Book"})["cases"]
    dt = URIRef(DATATYPE_EXPECTED[name])
    lexicals = {str(o) for c in cases for o in c["data_graph"].objects() if isinstance(o, Literal) and o.datatype == dt}
    lenient = {x for n, x in LEXICAL_ENGINE_LENIENT if n == name}
    return "INF" in lexicals and "abc" in lexicals and not (lexicals & lenient)


def cases_agree_strictly(expression):
    m, plan, artifact = compiled(expression)
    cases = semantic_validation.generate_semantic_cases(m, plan["target"])["cases"]
    conforms, _ = semantic_validation.execute_semantic_cases(cases, artifact["graph"])
    return bool(cases) and all(conforms[c["case_id"]] == c["expected_conforms"] for c in cases)


GROUPS = [node_kind_checks, datatype_checks, every_value_checks, closed_checks, composition_checks, capability_checks,
          regression_checks, validation_checks, oracle_checks, datatype_oracle_checks, pipeline_checks]
UNIT_GROUPS = [g for g in GROUPS if g is not pipeline_checks]
DATATYPE_GROUPS = [datatype_checks, datatype_oracle_checks]


# -- M: mutations ------------------------------------------------------------------------------------------------

def _transform(mutate_shape):
    """A mutation of the lowering: the real lower_to_core, then ``mutate_shape`` on every shape of its plan."""
    def patch(original):
        def lower(constraint):
            plan = original(constraint)
            for shape in _shapes(plan):
                mutate_shape(shape)
            return plan
        return lower
    return patch


def _components(shape, kind):
    return [c for c in shape.get("components") or [] if c.get("component") == kind]


def _swap_node_kind(mapping):
    def mutate(shape):
        for c in _components(shape, "NODE_KIND"):
            c["iri"] = mapping.get(c["iri"], c["iri"])
    return mutate


def _datatype_to(old, new):
    def mutate(shape):
        for c in _components(shape, "DATATYPE"):
            if c["iri"] == old:
                c["iri"] = new
    return mutate


def _any_uri_as_iri(shape):
    for c in _components(shape, "DATATYPE"):
        if c["iri"] == str(XSD.anyURI):
            c.clear()
            c.update({"component": "NODE_KIND", "iri": str(SH.IRI)})


def _every_value_on_focus(shape):
    """The nested condition applied to the focus: the property shape replaced by its sh:node shape."""
    nodes = _components(shape, "NODE")
    if shape.get("shape") == "PROPERTY" and nodes:
        nested = nodes[0]["shape"]
        shape.clear()
        shape.update(copy.deepcopy(nested))


def _every_value_reversed(shape):
    if shape.get("shape") == "PROPERTY" and _components(shape, "NODE"):
        for step_ in shape["path"]["steps"]:
            step_["inverse"] = not step_["inverse"]


def _every_value_existence(shape):
    if shape.get("shape") == "PROPERTY" and _components(shape, "NODE"):
        shape["components"].append({"component": "MIN_COUNT", "count": 1})


def _every_value_logic_hoisted(shape):
    """EVERY_VALUE(path, OR(a, b)) written as OR(EVERY_VALUE(path, a), EVERY_VALUE(path, b))."""
    nodes = _components(shape, "NODE")
    if shape.get("shape") == "PROPERTY" and nodes and nodes[0]["shape"].get("shape") == "LOGICAL" \
            and nodes[0]["shape"]["operator"] in ("OR", "AND", "XONE"):
        logical = nodes[0]["shape"]
        operands = [{"shape": "PROPERTY", "path": copy.deepcopy(shape["path"]), "expression_path": shape["expression_path"],
                     "components": [{"component": "NODE", "shape": o}]} for o in logical["operands"]]
        expression_path = shape["expression_path"]
        shape.clear()
        shape.update({"shape": "LOGICAL", "operator": logical["operator"], "operands": operands,
                      "expression_path": expression_path})


def _closed_forgets_declared(shape):
    for c in _components(shape, "CLOSED"):
        c["declared_properties"] = []


def _closed_omits_ignored(shape):
    for c in _components(shape, "CLOSED"):
        c["ignored_properties"] = []


def _closed_ignores_type(shape):
    for c in _components(shape, "CLOSED"):
        if RDF_TYPE not in c["ignored_properties"] and RDF_TYPE not in c["declared_properties"]:
            c["ignored_properties"] = [*c["ignored_properties"], RDF_TYPE]


def _closed_swallows_sibling(shape):
    """AND(CLOSED{p...}, X on p): the planner drops X as 'already declared by CLOSED'."""
    if shape.get("shape") == "LOGICAL" and shape["operator"] == "AND":
        declared = {d for o in shape["operands"] for c in _components(o, "CLOSED") for d in c["declared_properties"]}
        shape["operands"] = [o for o in shape["operands"] if not (
            o.get("shape") == "PROPERTY" and len(o["path"]["steps"]) == 1
            and o["path"]["steps"][0]["property_iri"] in declared)] or shape["operands"]
        if len(shape["operands"]) == 1:
            only = shape["operands"][0]
            shape.clear()
            shape.update(only)


def _writer(method, wrap):
    def patch(original):
        return wrap(original)
    return core_generator._Writer, method, patch


def _declared_min_count(original):
    def closed(self, subject, component, name, at):
        before = set(self.graph.objects(subject, SH.property))
        original(self, subject, component, name, at)
        for shape in set(self.graph.objects(subject, SH.property)) - before:
            self.graph.add((shape, SH.minCount, Literal(1)))
    return closed


def _ignored_not_a_list(original):
    def closed(self, subject, component, name, at):
        original(self, subject, component, name, at)
        for head in list(self.graph.objects(subject, SH.ignoredProperties)):
            self.graph.remove((subject, SH.ignoredProperties, head))
            for member in Collection(self.graph, head):
                self.graph.add((subject, SH.ignoredProperties, member))
    return closed


def _closed_false(original):
    def closed(self, subject, component, name, at):
        original(self, subject, component, name, at)
        self.graph.set((subject, SH.closed, Literal(False)))
    return closed


def _gap_still_blocks(original):
    def unlowered(node, at):
        kind = node["kind"]
        if kind in ("EVERY_VALUE", "CLOSED"):
            return f"{at}: {kind}"
        if kind == "VALUE_TYPE" and node["value_kind"] == "NODE_KIND":
            return f"{at}: VALUE_TYPE NODE_KIND"
        if kind == "VALUE_TYPE" and node["value_kind"] == "DATATYPE" and node["datatype"] not in state_module.DATATYPE_IRIS:
            return f"{at}: VALUE_TYPE DATATYPE {node['datatype']}"
        return original(node, at)
    return unlowered


def _lowering_missing(original):
    """_unlowered emptied, but lower_to_core without the new branches (it fails on them)."""
    def lower(constraint):
        text = repr(constraint["expression"])
        if any(token in text for token in ("'EVERY_VALUE'", "'CLOSED'", "'NODE_KIND'", "'FLOAT'", "'DOUBLE'",
                                           "'ANY_URI'", "'LANG_STRING'")):
            raise planner.PlanningFailure("invalid_semantic_ir", "unknown expression kind")
        return original(constraint)
    return lower


@contextlib.contextmanager
def _mirrored_lang_string():
    """The compiler writes LANG_STRING as xsd:string AND the oracle reads LANG_STRING as STRING: they agree, the
    hand-written expectations do not."""
    original_lower, original_has = planner.lower_to_core, semantic_validation._has_datatype
    planner.lower_to_core = _transform(_datatype_to(str(RDF.langString), str(XSD.string)))(original_lower)
    semantic_validation._has_datatype = lambda value, datatype: original_has(
        value, "STRING" if datatype == "LANG_STRING" else datatype)
    try:
        yield
    finally:
        planner.lower_to_core, semantic_validation._has_datatype = original_lower, original_has


def _old_datatype_regressed(shape):
    _datatype_to(str(XSD.integer), str(XSD.decimal))(shape)


def _old_max_count_lost(shape):
    shape["components"] = [c for c in shape.get("components") or [] if c.get("component") != "MAX_COUNT"] \
        if shape.get("shape") != "LOGICAL" else shape.get("components")
    if shape.get("shape") == "PROPERTY" and not shape["components"]:
        shape["components"] = [{"component": "MIN_COUNT", "count": 0}]


def _structured_gap_forced(original):
    # This replaced the earlier M22 (the structured stop dropped): the structured capability is now the SPARQL
    # compiler's declaration, so the scope leak to catch is the opposite one — a gap reported where the compiler
    # declares none (a structured meaning holding a construct sent away from compiled SPARQL).
    return lambda constraint: "$: forced (mutation)"


def _sparql_parity_lost(original):
    # The SPARQL lexical rules live in ``_LEXICAL`` (formerly ``_WELL_FORMED``); without FLOAT / DOUBLE any
    # lexical form of those datatypes is accepted.
    return {k: v for k, v in original.items() if k not in ("FLOAT", "DOUBLE")}


def _direct_after_generation_failure(original):
    """A Core route failure admitted to Direct (the policy broken for the new constructs)."""
    return lambda grounding, plan, *rest: original(grounding, plan, *rest) or (grounding or {}).get("status") == "GROUNDED"


def _oracle_datatype(accept):
    """A mutated DATATYPE oracle: ``accept(value, datatype, original)`` decides."""
    def patch(original):
        return lambda value, datatype: accept(value, datatype, original)
    return patch


def _identity_only(value, datatype, original):
    if not isinstance(value, Literal):
        return False
    if datatype in ("STRING", "LANG_STRING"):
        return original(value, datatype)
    return value.language is None and value.datatype == URIRef(state_module.VALUE_DATATYPE_IRIS[datatype])


def _malformed_accepted(names):
    def accept(value, datatype, original):
        return _identity_only(value, datatype, original) if datatype in names else original(value, datatype)
    return accept


def _python_coercion(value, datatype, original):
    """The rule as Python coercion: datatype identity, then float()/int()/Decimal()/fromisoformat()."""
    import datetime as _dt
    from decimal import Decimal as _Decimal
    if not _identity_only(value, datatype, original) or datatype in ("STRING", "LANG_STRING", "ANY_URI"):
        return original(value, datatype)
    read = {"FLOAT": float, "DOUBLE": float, "INTEGER": int, "DECIMAL": _Decimal,
            "DATE": _dt.date.fromisoformat, "DATETIME": _dt.datetime.fromisoformat,
            "BOOLEAN": lambda s: {"true": 1, "false": 0, "1": 1, "0": 0}[s]}[datatype]
    try:
        read(str(value))
        return True
    except Exception:  # noqa: BLE001
        return False


def _too_strict(value, datatype, original):
    return original(value, datatype) and str(value) not in ("INF", "-INF", "+INF", "NaN")


@contextlib.contextmanager
def _oracle_calls_compiler():
    original = semantic_validation.holds

    def holds(expression, graph, focus):
        planner.lower_to_core(meaning(expression))
        return original(expression, graph, focus)
    semantic_validation.holds = holds
    try:
        yield
    finally:
        semantic_validation.holds = original


def _datatype_extra_component(shape):
    if _components(shape, "DATATYPE") and shape.get("shape") == "PROPERTY":
        shape["components"].append({"component": "MIN_COUNT", "count": 0})


@contextlib.contextmanager
def _patched(target, name, replacement):
    original = getattr(target, name)
    setattr(target, name, replacement(original))
    try:
        yield
    finally:
        setattr(target, name, original)


def _lowering(mutate):
    return lambda: _patched(planner, "lower_to_core", _transform(mutate))


def _gen(method, wrap):
    return lambda: _patched(core_generator._Writer, method, wrap)


def _attr(target, name, replacement):
    return lambda: _patched(target, name, replacement)


def _swap(mapping):
    return {str(a): str(b) for a, b in mapping.items()}


MUTATIONS = [
    ("M1 NODE_KIND mapped to the wrong SHACL node kind (IRI <-> Literal)",
     _lowering(_swap_node_kind(_swap({SH.IRI: SH.Literal, SH.Literal: SH.IRI}))), UNIT_GROUPS),
    ("M2 a compound node kind mapped to a single kind (BlankNodeOrIRI -> IRI)",
     _lowering(_swap_node_kind(_swap({SH.BlankNodeOrIRI: SH.IRI}))), UNIT_GROUPS),
    ("M3 ANY_URI mapped to sh:nodeKind sh:IRI", _lowering(_any_uri_as_iri), UNIT_GROUPS),
    ("M4 LANG_STRING mapped to xsd:string", _lowering(_datatype_to(str(RDF.langString), str(XSD.string))), UNIT_GROUPS),
    ("M5 FLOAT mapped to xsd:double", _lowering(_datatype_to(str(XSD.float), str(XSD.double))), UNIT_GROUPS),
    ("M6 EVERY_VALUE applies its condition to the focus instead of the values", _lowering(_every_value_on_focus),
     UNIT_GROUPS),
    ("M7 EVERY_VALUE reverses its path", _lowering(_every_value_reversed), UNIT_GROUPS),
    ("M8 EVERY_VALUE adds existence (sh:minCount 1)", _lowering(_every_value_existence), UNIT_GROUPS),
    ("M9 CLOSED emits sh:closed true but forgets its declared properties", _lowering(_closed_forgets_declared),
     UNIT_GROUPS),
    ("M10 a CLOSED declaration gets sh:minCount 1", _gen("closed", _declared_min_count), UNIT_GROUPS),
    ("M11 ignoredProperties omitted", _lowering(_closed_omits_ignored), UNIT_GROUPS),
    ("M12 ignoredProperties serialized as repeated values, not an RDF list", _gen("closed", _ignored_not_a_list),
     UNIT_GROUPS),
    ("M13 an unexpected property conforms (sh:closed false)", _gen("closed", _closed_false), UNIT_GROUPS),
    ("M14 a sibling constraint on a declared property lost beside CLOSED", _lowering(_closed_swallows_sibling),
     UNIT_GROUPS),
    ("M15 rdf:type implicitly ignored", _lowering(_closed_ignores_type), UNIT_GROUPS),
    ("M16 the lowering exists but core_lowering_gap still blocks it (Step 14 _unlowered)",
     _attr(planner, "_unlowered", _gap_still_blocks), UNIT_GROUPS),
    ("M17 _unlowered emptied but the compiler lacks the new branches", _attr(planner, "lower_to_core",
                                                                              _lowering_missing), UNIT_GROUPS),
    ("M18 the oracle mirrors a compiler bug (LANG_STRING read as STRING by both)", _mirrored_lang_string, UNIT_GROUPS),
    ("M19 an old Core construct regresses (INTEGER -> xsd:decimal)", _lowering(_old_datatype_regressed), UNIT_GROUPS),
    ("M19b an old Core construct regresses (sh:maxCount dropped)", _lowering(_old_max_count_lost), UNIT_GROUPS),
    ("M20 a Core-route failure reaches Direct", _attr(system_module, "direct_route_admitted",
                                                      _direct_after_generation_failure), [pipeline_checks]),
    ("M21 EVERY_VALUE's logic hoisted to the focus (OR of EVERY_VALUEs)", _lowering(_every_value_logic_hoisted),
     UNIT_GROUPS),
    ("M22 structured non-Core holding CLOSED/NODE_KIND/EVERY_VALUE no longer compiled SPARQL (a gap forced on the "
     "structured route; Step 16)", _attr(planner, "structured_lowering_gap", _structured_gap_forced), UNIT_GROUPS),
    ("M23 SPARQL datatype parity lost (FLOAT / DOUBLE dropped from the SPARQL lexical rules, _LEXICAL)",
     _attr(sparql_compilation, "_LEXICAL", _sparql_parity_lost), UNIT_GROUPS),
    # The DATATYPE oracle.
    ("D1 the oracle checks the datatype IRI only again", _attr(semantic_validation, "_has_datatype",
                                                               _oracle_datatype(_identity_only)), DATATYPE_GROUPS),
    ("D2 a malformed FLOAT accepted", _attr(semantic_validation, "_has_datatype",
                                            _oracle_datatype(_malformed_accepted({"FLOAT"}))), DATATYPE_GROUPS),
    ("D3 a malformed DOUBLE accepted", _attr(semantic_validation, "_has_datatype",
                                             _oracle_datatype(_malformed_accepted({"DOUBLE"}))), DATATYPE_GROUPS),
    ("D4 a malformed INTEGER / DECIMAL accepted", _attr(semantic_validation, "_has_datatype", _oracle_datatype(
        _malformed_accepted({"INTEGER", "DECIMAL"}))), DATATYPE_GROUPS),
    ("D5 a malformed DATE / DATETIME accepted", _attr(semantic_validation, "_has_datatype", _oracle_datatype(
        _malformed_accepted({"DATE", "DATETIME"}))), DATATYPE_GROUPS),
    ("D6 a wrong datatype IRI accepted", _attr(semantic_validation, "_has_datatype", _oracle_datatype(
        lambda v, d, o: isinstance(v, Literal) and (v.language is None or d == "LANG_STRING"))), DATATYPE_GROUPS),
    ("D7 a non-literal accepted", _attr(semantic_validation, "_has_datatype", _oracle_datatype(
        lambda v, d, o: not isinstance(v, Literal) or o(v, d))), DATATYPE_GROUPS),
    ("D8 LANG_STRING read as STRING by the oracle", _attr(semantic_validation, "_has_datatype", _oracle_datatype(
        lambda v, d, o: o(v, "STRING" if d == "LANG_STRING" else d))), DATATYPE_GROUPS),
    ("D9 ANY_URI satisfied by an IRI node", _attr(semantic_validation, "_has_datatype", _oracle_datatype(
        lambda v, d, o: (d == "ANY_URI" and isinstance(v, URIRef)) or o(v, d))), DATATYPE_GROUPS),
    ("D10 the oracle calls the compiler", _oracle_calls_compiler, DATATYPE_GROUPS),
    ("D11 the Core lowering of a datatype changed (an extra component)", _lowering(_datatype_extra_component),
     DATATYPE_GROUPS),
    ("D12 the lexical rule becomes Python coercion only", _attr(semantic_validation, "_has_datatype",
                                                                _oracle_datatype(_python_coercion)), DATATYPE_GROUPS),
    ("D13 the lexical rule too strict (INF / NaN refused)", _attr(semantic_validation, "_has_datatype",
                                                                  _oracle_datatype(_too_strict)), DATATYPE_GROUPS),
]


def run_groups(groups, quiet=False):
    global CHECKS
    saved, CHECKS = CHECKS, []
    stdout = sys.stdout
    if quiet:
        sys.stdout = open(os.devnull, "w")
    try:
        for group in groups:
            try:
                group()
            except Exception:  # noqa: BLE001 - a crashing group fails, it does not abort the suite
                CHECKS.append(False)
                if not quiet:
                    traceback.print_exc()
                    print(f"FAIL {group.__name__} crashed")
        return list(CHECKS)
    finally:
        if quiet:
            sys.stdout.close()
            sys.stdout = stdout
        CHECKS = saved if quiet else saved + CHECKS


def mutation_checks():
    caught = []
    for name, patch, groups in MUTATIONS:
        try:
            with patch():
                results = run_groups(groups, quiet=True)
        except Exception as exc:  # noqa: BLE001 - a mutation that cannot even be applied is not caught
            results = [True]
            name = f"{name} [unappliable: {type(exc).__name__}: {exc}]"
        caught.append(not all(results))
        check(f"{name}: caught", not all(results))
    print(f"mutations caught: {sum(caught)}/{len(caught)}")


def main() -> int:
    results = run_groups(GROUPS)
    if all(results) and os.environ.get("TEXT2SHACL_SKIP_MUTATIONS") != "1":
        mutation_checks()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
