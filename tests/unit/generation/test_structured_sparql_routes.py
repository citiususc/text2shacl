"""Deterministic structured SPARQL compilation, route safety and runtime failure provenance."""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import contextlib
import copy
import inspect
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))

from pyshacl import validate  # noqa: E402
from rdflib import RDF, SH, XSD, BNode, Graph, Literal, URIRef  # noqa: E402

import tests.support.workflow as s  # noqa: E402
import tests.unit.semantic_ir.test_semantic_ir_representability as ir  # noqa: E402
from text2shacl.text.literal_forms import xsd_lexically_valid  # noqa: E402
from text2shacl.workflows import state as state_module# noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.planning import planner# noqa: E402
from text2shacl.generation import corrector as corrector_module# noqa: E402
from text2shacl.generation.sparql import generator as sparql_generator# noqa: E402
from text2shacl.generation.validation.validator import validate_artifact  # noqa: E402
from text2shacl.semantic_ir import semantics as semantic_validation# noqa: E402
from text2shacl.generation.sparql import compiler as sparql_compilation# noqa: E402
from text2shacl.generation.direct_sparql import synthesis# noqa: E402
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402
from text2shacl.generation.sparql.inspection import inspect_sparql_query  # noqa: E402

CHECKS = []
REGISTRY = ir.REGISTRY
AUTO = {"implementation_preference": "AUTO"}
EX = ir.EX
NS = s.NS
FOCUS = URIRef("urn:step16:focus")
BOOK = URIRef(EX + "Book")
PERSON = URIRef(EX + "Person")
RDF_TYPE = str(RDF.type)
DRAFT_ROLE = system_module.HITL_DRAFT_ROLE


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def guarded(name, probe):
    """A check whose probe may crash: a crash fails it (before some seams or interfaces do not exist)."""
    try:
        condition = probe()
    except Exception as exc:  # noqa: BLE001 - a crash is a failed check, reported
        condition = False
        name = f"{name} [crash: {type(exc).__name__}: {str(exc)[:160]}]"
    check(name, condition)


# -- IR fixtures -----------------------------------------------------------------------------------------------

def p(*names):
    return ir.path(*names)


def inverse(name):
    return {"steps": [ir.step(name, True)]}


def steps(*pairs):
    """A path from (name, inverse) pairs."""
    return {"steps": [ir.step(n, inv) for n, inv in pairs]}


def compare_paths(left, operator, right):
    return ir.node("COMPARISON", path=left, operator=operator, right_path=right)


# path = path: every value pair equal (sameTerm), vacuous on either side without values.
PATH_EQ = compare_paths(p("age"), "=", p("other"))
# A comparison whose compared side is a sequence (copy/limit): not one forward property, so not sh:lessThan.
SEQ_LT = compare_paths(p("age"), "<", p("copy", "limit"))
# The compared side (the right one for <=) is an inverse-then-forward path.
INV_LE = compare_paths(p("age"), "<=", steps(("author", True), ("age", False)))
SEQ_LEFT_GT = compare_paths(p("copy", "limit"), ">", p("age"))
CLOSED_DECLARED = [EX + "name", EX + "age", EX + "other"]


def meaning(expression, cid="C1", focus=EX + "Book", target_kind="CLASS"):
    m = ir.meaning(expression, cid)
    m["focus"] = {**m["focus"], "entity_iri": focus, "target_kind": target_kind}
    return m


def plan_for(expression, preference="AUTO", cid="C1"):
    m = meaning(expression, cid)
    return m, planner.plan_constraint(m, classify(m, REGISTRY), REGISTRY, {"implementation_preference": preference})


def sparql_compiled(expression, cid="C1"):
    """(meaning, plan, artifact): the real planner (AUTO), then the real SPARQL generator."""
    m, plan = plan_for(expression, cid=cid)
    return m, plan, sparql_generator.generate_sparql_artifact(plan, NS, "R1")


def data(*triples, typed=True):
    graph = Graph()
    if typed:
        graph.add((FOCUS, RDF.type, BOOK))
    for triple in triples:
        graph.add(tuple(URIRef(t) if type(t) is str else t for t in triple))
    return graph


def values(prop, *objects, subject=FOCUS):
    return [(subject, URIRef(EX + prop), o) for o in objects]


def i(n):
    return Literal(str(n), datatype=XSD.integer)


def typed(lexical, datatype):
    """A literal exactly as written (no normalization): a lexical form outside the XSD space stays as it is."""
    return Literal(lexical, datatype=datatype, normalize=False)


def engine(shapes: Graph, graph: Graph, focus=FOCUS) -> bool:
    shapes_copy, data_copy = Graph(), Graph()
    shapes_copy += shapes
    data_copy += graph
    _, report, _ = validate(data_copy, shacl_graph=shapes_copy)
    return focus not in set(report.objects(None, SH.focusNode))


def verdicts(expression, graph):
    """(the oracle's verdict, pySHACL's verdict on the COMPILED_SPARQL artifact)."""
    _, plan, artifact = sparql_compiled(expression)
    assert artifact["generation_mode"] == "COMPILED_SPARQL" and plan["selection"] == "REQUIRES_SPARQL", plan["selection"]
    return semantic_validation.holds(expression, graph, FOCUS), engine(artifact["graph"], graph)


def agrees(name, expression, graph, expected):
    guarded(f"{name}: expected {'conforms' if expected else 'violates'} (oracle and compiled SPARQL)",
            lambda: verdicts(expression, graph) == (expected, expected))


def sparql_cases_agree(expression):
    """The validator's generated cases: each IR verdict is the compiled artifact's (listed divergences aside)."""
    m, plan, artifact = sparql_compiled(expression)
    cases = semantic_validation.generate_semantic_cases(m, plan["target"])["cases"]
    conforms, _ = semantic_validation.execute_semantic_cases(cases, artifact["graph"])
    wrong = [c["case_id"] for c in cases if conforms[c["case_id"]] != c["expected_conforms"]
             and not semantic_validation.known_divergence("SPARQL", c["traits"])]
    return bool(cases) and not wrong


def sparql_verified(expression):
    m, plan, artifact = sparql_compiled(expression)
    result = validate_artifact(artifact, plan, m, shape_namespace=NS, requirement="R1")
    return result["status"] in ("VALID", "VALID_WITH_WARNINGS") and result["assurance"] == "COMPILED_FROM_IR"


def planned(expression, preference="AUTO"):
    """(selection, route_family) or ("FAILURE", error type)."""
    try:
        _, plan = plan_for(expression, preference)
    except planner.PlanningFailure as failure:
        return ("FAILURE", failure.type)
    return (plan["selection"], planner.plan_route(plan)["route_family"])


COMPILED = ("REQUIRES_SPARQL", "COMPILED_SPARQL")
CORE = ("CORE", "COMPILED_CORE")


# -- seams --------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def declared_sparql_gap(kind):
    """A real capability seam: the SPARQL compiler's own declaration (``sparql_compilation._uncompiled``) also declares
    ``kind`` uncompiled — what a compiler without that construct would declare. The compiler then refuses it too."""
    original = sparql_compilation._uncompiled
    sparql_compilation._uncompiled = (
        lambda node, at: f"{at}: {node['kind']} (seam)" if node["kind"] == kind else original(node, at))
    try:
        yield
    finally:
        sparql_compilation._uncompiled = original


@contextlib.contextmanager
def patched(module, name, replacement):
    original = getattr(module, name)
    setattr(module, name, replacement(original))
    try:
        yield
    finally:
        setattr(module, name, original)


@contextlib.contextmanager
def buggy_compiler(error):
    """A compiler bug on a declared-supported construct: compiling a path comparison raises ``error()``."""
    original = sparql_compilation.compile_violation

    def broken(node, *args, **kwargs):
        if node.get("kind") == "COMPARISON" and "right_path" in node:
            raise error()
        return original(node, *args, **kwargs)

    sparql_compilation.compile_violation = broken
    generator_original = sparql_generator.compile_violation
    sparql_generator.compile_violation = broken
    try:
        yield
    finally:
        sparql_compilation.compile_violation = original
        sparql_generator.compile_violation = generator_original


@contextlib.contextmanager
def reversed_polarity():
    """A wrong compiler: path ordering compiled with the reversed comparator (still declared supported)."""
    original = sparql_compilation.compile_violation

    def wrong(node, *args, **kwargs):
        return [line.replace("?l_root < ?r_root", "?l_root >= ?r_root") for line in original(node, *args, **kwargs)]

    sparql_compilation.compile_violation = wrong
    generator_original = sparql_generator.compile_violation
    sparql_generator.compile_violation = wrong
    try:
        yield
    finally:
        sparql_compilation.compile_violation = original
        sparql_generator.compile_violation = generator_original


# -- A: deterministic SPARQL --------------------------------------------------------------------------------------

def path_equality_checks():
    guarded("A1 path = path: STRUCTURED_NON_CORE -> REQUIRES_SPARQL -> COMPILED_SPARQL (no model route)",
            lambda: planner.semantic_route_family(meaning(PATH_EQ)) == "STRUCTURED_NON_CORE"
            and planned(PATH_EQ) == COMPILED
            and sparql_compiled(PATH_EQ)[2]["generation_mode"] == "COMPILED_SPARQL")
    rows = [("no value on either side", [], True),
            ("only the left side", values("age", i(1)), True),
            ("only the right side", values("other", i(1)), True),
            ("one equal pair", values("age", i(1)) + values("other", i(1)), True),
            ("two equal values each side: {1,2} = {1,2} is not pairwise equality",
             values("age", i(1), i(2)) + values("other", i(1), i(2)), False),
            ("one different pair", values("age", i(1)) + values("other", i(2)), False),
            ("\"1\" and \"01\" are different terms", values("age", i(1)) + values("other", typed("01", XSD.integer)),
             False),
            ("an IRI pair, equal", values("age", URIRef(EX + "x")) + values("other", URIRef(EX + "x")), True)]
    for name, triples, expected in rows:
        agrees(f"A1 path = path, {name}", PATH_EQ, data(*triples), expected)
    guarded("A1 path = path: the validator's generated cases agree and the artifact is VALID, COMPILED_FROM_IR",
            lambda: sparql_cases_agree(PATH_EQ) and sparql_verified(PATH_EQ))


def comparison_checks():
    for name, expression in (("age < copy/limit", SEQ_LT), ("age <= (^author)/age", INV_LE),
                             ("copy/limit > age", SEQ_LEFT_GT)):
        guarded(f"A2 {name}: STRUCTURED_NON_CORE -> COMPILED_SPARQL", lambda e=expression: planned(e) == COMPILED)
        guarded(f"A2 {name}: generated cases agree, VALID and COMPILED_FROM_IR",
                lambda e=expression: sparql_cases_agree(e) and sparql_verified(e))
    copy_ = URIRef(EX + "c1")
    loan = values("copy", copy_)
    rows = [("no age, no copy", [], True),
            ("an age, no copy", values("age", i(5)), True),
            ("a copy without a limit", values("age", i(5)) + loan, True),
            ("5 < 10", values("age", i(5)) + loan + values("limit", i(10), subject=copy_), True),
            ("10 < 10 violates", values("age", i(10)) + loan + values("limit", i(10), subject=copy_), False),
            ("two limits, one violating pair", values("age", i(5)) + loan + values("limit", i(10), i(3), subject=copy_),
             False),
            ("two ages, one violating pair", values("age", i(5), i(20)) + loan + values("limit", i(10), subject=copy_),
             False),
            ("an incomparable pair (a string limit) violates",
             values("age", i(5)) + loan + values("limit", Literal("x"), subject=copy_), False),
            ("the limit is reached through the copy, never on the focus itself",
             values("age", i(5), i(50)) + values("limit", i(10)) + loan + values("limit", i(60), subject=copy_), True)]
    for name, triples, expected in rows:
        agrees(f"A2 age < copy/limit, {name}", SEQ_LT, data(*triples), expected)
    other = URIRef(EX + "x1")
    inverse_rows = [("nothing has the focus as author", values("age", i(5)), True),
                    ("5 <= 9 (x1 authored by the focus)", values("age", i(5)) + [(other, URIRef(EX + "author"), FOCUS)]
                     + values("age", i(9), subject=other), True),
                    ("5 <= 3 violates", values("age", i(5)) + [(other, URIRef(EX + "author"), FOCUS)]
                     + values("age", i(3), subject=other), False),
                    ("the direction is inverse: the focus's own author is not reached",
                     values("age", i(5)) + values("author", other) + values("age", i(3), subject=other), True)]
    for name, triples, expected in inverse_rows:
        agrees(f"A2 age <= (^author)/age, {name}", INV_LE, data(*triples), expected)
    left_rows = [("10 > 5", values("age", i(5)) + loan + values("limit", i(10), subject=copy_), True),
                 ("3 > 5 violates (the sides are not swapped back)",
                  values("age", i(5)) + loan + values("limit", i(3), subject=copy_), False)]
    for name, triples, expected in left_rows:
        agrees(f"A2 copy/limit > age, {name}", SEQ_LEFT_GT, data(*triples), expected)


def polarity_checks():
    """Each operator over (loan/start, copy/limit) on hand-picked pairs: a reversed or negated comparator is caught.
    Both sides are sequences, so every operator is structured non-Core (A > B compares A, A < B compares B)."""
    import operator as op
    python = {"<": op.lt, "<=": op.le, ">": op.gt, ">=": op.ge, "=": op.eq, "!=": op.ne}
    copy_ = URIRef(EX + "c1")
    for operator, compute in python.items():
        expression = compare_paths(p("loan", "start"), operator, p("copy", "limit"))
        loan = URIRef(EX + "l1")
        for left, right in ((5, 10), (10, 10), (10, 5)):
            graph = data(*values("loan", loan), *values("start", i(left), subject=loan), *values("copy", copy_),
                         *values("limit", i(right), subject=copy_))
            agrees(f"A10 polarity {left} {operator} {right}", expression, graph, compute(left, right))


A3_FIXTURES = {
    "OR(path = path, CARDINALITY)": ir.logical("OR", PATH_EQ, ir.card(1)),
    "AND(path = path, CLASS)": ir.logical("AND", PATH_EQ, ir.klass()),
    "NOT(path = path)": ir.logical("NOT", PATH_EQ),
    "XOR(path = path, CARDINALITY)": ir.logical("XOR", PATH_EQ, ir.card(1)),
    "IF path = path THEN CARDINALITY": ir.node("IF_THEN", condition=PATH_EQ, consequence=ir.card(1)),
    "OR(age < copy/limit, literal range)": ir.logical("OR", SEQ_LT, ir.compare("<=", ir.literal("3"))),
}


def logical_checks():
    for name, expression in A3_FIXTURES.items():
        guarded(f"A3 {name}: COMPILED_SPARQL for the whole tree, generated cases agree, verified",
                lambda e=expression: planned(e) == COMPILED and sparql_cases_agree(e) and sparql_verified(e))
    either = A3_FIXTURES["OR(path = path, CARDINALITY)"]
    agrees("A3 OR: path = path violated, CARDINALITY holds", either,
           data(*values("age", i(1)), *values("other", i(2)), *values("author", URIRef(EX + "a"))), True)
    agrees("A3 OR: both violated", either, data(*values("age", i(1)), *values("other", i(2))), False)
    agrees("A3 NOT(path = path): equal pair violates", A3_FIXTURES["NOT(path = path)"],
           data(*values("age", i(1)), *values("other", i(1))), False)


NODE_KIND_TABLE = {"IRI": (True, False, False), "BLANK_NODE": (False, True, False), "LITERAL": (False, False, True),
                   "BLANK_NODE_OR_IRI": (True, True, False), "BLANK_NODE_OR_LITERAL": (False, True, True),
                   "IRI_OR_LITERAL": (True, False, True)}
NODE_KIND_VALUES = (("an IRI", URIRef(EX + "v")), ("a blank node", BNode("step16b")), ("a literal", Literal("v")))


def node_kind_checks():
    for kind, expected in NODE_KIND_TABLE.items():
        expression = ir.logical("AND", PATH_EQ, ir.node_kind(kind, p("author")))
        guarded(f"A4 AND(path = path, NODE_KIND {kind}): COMPILED_SPARQL", lambda e=expression: planned(e) == COMPILED)
        for (label, value), conforms in zip(NODE_KIND_VALUES, expected):
            agrees(f"A4 NODE_KIND {kind}, {label}", expression, data(*values("author", value)), conforms)
        guarded(f"A4 NODE_KIND {kind}: generated cases agree", lambda e=expression: sparql_cases_agree(e))
    on_value = ir.logical("AND", PATH_EQ, ir.every_value(p("author"), ir.node_kind("IRI", ir.FOCUS)))
    agrees("A4 NODE_KIND on each value (empty path inside EVERY_VALUE): a literal author violates", on_value,
           data(*values("author", Literal("x"))), False)
    agrees("A4 NODE_KIND on each value: an IRI author conforms", on_value, data(*values("author", URIRef(EX + "a"))),
           True)


EV_CLASS = ir.logical("AND", PATH_EQ, ir.every_value(p("author"), ir.klass(EX + "Person", ir.FOCUS)))
EV_NON_CORE = ir.every_value(p("author"), PATH_EQ)
EV_CARD = ir.logical("AND", PATH_EQ, ir.every_value(p("author"), ir.card(1, None, "name")))
EV_NESTED = ir.every_value(p("author"), ir.every_value(p("friend"), PATH_EQ))
EV_INVERSE = ir.logical("OR", PATH_EQ, ir.every_value(inverse("author"), ir.klass(EX + "Person", ir.FOCUS)))


def every_value_checks():
    for name, expression in (("AND(path = path, EVERY_VALUE(author, CLASS))", EV_CLASS),
                             ("EVERY_VALUE(author, path = path)", EV_NON_CORE),
                             ("AND(path = path, EVERY_VALUE(author, CARDINALITY))", EV_CARD),
                             ("EVERY_VALUE(author, EVERY_VALUE(friend, path = path))", EV_NESTED),
                             ("OR(path = path, EVERY_VALUE(^author, CLASS))", EV_INVERSE)):
        guarded(f"A5 {name}: COMPILED_SPARQL, generated cases agree, verified",
                lambda e=expression: planned(e) == COMPILED and sparql_cases_agree(e) and sparql_verified(e))
    a1, a2 = URIRef(EX + "a1"), URIRef(EX + "a2")
    rows = [(EV_CLASS, "no author: vacuously true", [], True),
            (EV_CLASS, "an author typed Person", values("author", a1) + [(a1, RDF.type, PERSON)], True),
            (EV_CLASS, "an untyped author violates", values("author", a1), False),
            (EV_CLASS, "a literal author violates", values("author", Literal("x")), False),
            (EV_CLASS, "one good, one bad author", values("author", a1, a2) + [(a1, RDF.type, PERSON)], False),
            (EV_NON_CORE, "no author: vacuously true", [], True),
            (EV_NON_CORE, "an author with an equal pair", values("author", a1) + values("age", i(1), subject=a1)
             + values("other", i(1), subject=a1), True),
            (EV_NON_CORE, "an author with a different pair", values("author", a1) + values("age", i(1), subject=a1)
             + values("other", i(2), subject=a1), False),
            (EV_NON_CORE, "the pair is read on each author, never on the focus",
             values("author", a1) + values("age", i(1)) + values("other", i(2)), True),
            (EV_CARD, "no author: vacuously true", [], True),
            (EV_CARD, "an author with a name", values("author", a1) + values("name", Literal("n"), subject=a1), True),
            (EV_CARD, "an author without a name violates", values("author", a1), False),
            (EV_CARD, "two authors, one without a name", values("author", a1, a2)
             + values("name", Literal("n"), subject=a1), False),
            (EV_INVERSE, "nothing authored by the focus, path = path violated", values("age", i(1))
             + values("other", i(2)), True),
            (EV_INVERSE, "an untyped work authored by the focus, path = path violated",
             values("age", i(1)) + values("other", i(2)) + [(a1, URIRef(EX + "author"), FOCUS)], False)]
    for expression, name, triples, expected in rows:
        agrees(f"A5 {name}", expression, data(*triples), expected)


CLOSED_OR = ir.logical("OR", PATH_EQ, ir.closed([EX + "name"]))
CLOSED_AND = ir.logical("AND", PATH_EQ, ir.closed(CLOSED_DECLARED))
CLOSED_STRICT = ir.logical("AND", PATH_EQ, ir.closed(CLOSED_DECLARED, ()))


def closed_checks():
    for name, expression in (("OR(path = path, CLOSED)", CLOSED_OR), ("AND(path = path, CLOSED)", CLOSED_AND),
                             ("AND(path = path, CLOSED without rdf:type ignored)", CLOSED_STRICT)):
        guarded(f"A6 {name}: COMPILED_SPARQL, generated cases agree, verified",
                lambda e=expression: planned(e) == COMPILED and sparql_cases_agree(e) and sparql_verified(e))
    rows = [(CLOSED_AND, "only declared properties", values("name", Literal("n")) + values("age", i(1))
             + values("other", i(1)), True),
            (CLOSED_AND, "a declared property absent is allowed", [], True),
            (CLOSED_AND, "an unexpected outgoing property violates", values("title", Literal("t")), False),
            (CLOSED_AND, "rdf:type is allowed because it is listed as ignored", values("name", Literal("n")), True),
            (CLOSED_AND, "an incoming triple is not an outgoing property", [(URIRef(EX + "x"), URIRef(EX + "title"),
                                                                           FOCUS)], True),
            (CLOSED_STRICT, "rdf:type not listed: the typed focus violates (never ignored implicitly)", [], False),
            (CLOSED_OR, "path = path violated, closed holds", values("age", i(1)) + values("other", i(2)), False),
            (CLOSED_OR, "path = path holds, closed violated", values("title", Literal("t")), True),
            (CLOSED_OR, "both violated", values("age", i(1)) + values("other", i(2)) + values("title", Literal("t")),
             False)]
    for expression, name, triples, expected in rows:
        agrees(f"A6 {name}", expression, data(*triples), expected)
    # CLOSED_OR: a typed focus with age/other is closed only when age and other are declared; they are not here.
    agrees("A6 OR(path = path, CLOSED(name)), only a name: both hold", CLOSED_OR, data(*values("name", Literal("n"))),
           True)


def datatype_checks():
    for name in state_module.VALUE_DATATYPE_NAMES:
        expression = ir.logical("AND", PATH_EQ, ir.datatype(name))
        guarded(f"A7 AND(path = path, DATATYPE {name}): COMPILED_SPARQL, generated cases agree",
                lambda e=expression: planned(e) == COMPILED and sparql_cases_agree(e))
    xsd = XSD
    rows = [("FLOAT", typed("1.5", xsd.float), True), ("FLOAT", typed("1.5", xsd.double), False),
            ("FLOAT", typed("INF", xsd.float), True), ("FLOAT", Literal("1.5"), False),
            ("LANG_STRING", Literal("x", lang="en"), True), ("LANG_STRING", Literal("x"), False),
            ("LANG_STRING", typed("x", xsd.string), False),
            ("ANY_URI", typed("https://example.org/d", xsd.anyURI), True),
            ("ANY_URI", URIRef("https://example.org/d"), False), ("ANY_URI", Literal("https://example.org/d"), False),
            ("STRING", Literal("x", lang="en"), False), ("DOUBLE", typed("1e5", xsd.double), True)]
    for name, value, expected in rows:
        agrees(f"A7 DATATYPE {name} nested in path = path, value {value.n3()}",
               ir.logical("AND", PATH_EQ, ir.datatype(name)), data(*values("code", value)), expected)


LEXICAL_ROWS = [  # (datatype, lexical form): the XSD 1.1 lexical space decides, never a Python conversion
    ("INTEGER", "12"), ("INTEGER", "-0"), ("INTEGER", "+7"), ("INTEGER", "1_000"), ("INTEGER", " 12"),
    ("INTEGER", "1.0"), ("INTEGER", "١٢"),
    ("DECIMAL", "1."), ("DECIMAL", ".5"), ("DECIMAL", "1_0.5"), ("DECIMAL", "1e3"), ("DECIMAL", "-0.0"),
    ("FLOAT", "INF"), ("FLOAT", "-INF"), ("FLOAT", "NaN"), ("FLOAT", "Infinity"), ("FLOAT", "inf"), ("FLOAT", "1e5"),
    ("FLOAT", "1.5E-3"), ("FLOAT", "1_5"), ("FLOAT", "+INF"),
    ("DOUBLE", "1e5"), ("DOUBLE", "1_0"), ("DOUBLE", "nan"), ("DOUBLE", ".5e1"),
    ("BOOLEAN", "true"), ("BOOLEAN", "1"), ("BOOLEAN", "0"), ("BOOLEAN", "TRUE"),
    ("DATE", "2026-01-31"), ("DATE", "2026-02-30"), ("DATE", "2024-02-29"), ("DATE", "2023-02-29"),
    ("DATE", "2000-02-29"), ("DATE", "1900-02-29"), ("DATE", "2026-04-31"), ("DATE", "2026-13-01"),
    ("DATE", "2026-W01-1"), ("DATE", "2026-01-01Z"), ("DATE", "2026-01-01+14:00"), ("DATE", "2026-01-01+15:00"),
    ("DATE", "-0004-02-29"), ("DATE", "12026-02-29"), ("DATE", "0000-02-29"), ("DATE", "26-01-01"),
    ("DATETIME", "2026-01-01T10:00:00"), ("DATETIME", "2026-01-01"), ("DATETIME", "2026-04-31T00:00:00"),
    ("DATETIME", "2026-01-01T24:00:00"), ("DATETIME", "2026-01-01T24:00:01"), ("DATETIME", "2026-01-01T10:00:00.5Z"),
    ("DATETIME", "2026-01-01 10:00:00"), ("DATETIME", "2024-02-29T23:59:59-05:00"),
]


def _value_type_violated(expression, literal) -> bool:
    """The compiled query run directly (rdflib, $this pre-bound as pySHACL binds it): True when it reports $this."""
    _, plan = plan_for(expression)
    query = sparql_generator.compile_query(plan["sparql_plan"]["semantic_constraint"])
    graph = data(*values("code", literal))
    return bool(list(graph.query(query, initBindings={"this": FOCUS})))


def lexical_checks():
    """The IR contract: a datatype test is XSD lexical validity, exactly; the compiled SPARQL agrees."""
    for name, form in LEXICAL_ROWS:
        expression = ir.logical("AND", PATH_EQ, ir.datatype(name))
        literal = typed(form, URIRef(state_module.VALUE_DATATYPE_IRIS[name]))
        holds = semantic_validation.holds(expression, data(*values("code", literal)), FOCUS)
        # The oracle is XSD lexical validity, and never a literal rdflib could not read (ill_typed): the XSD-valid
        # forms Python cannot hold (year 0, a negative or five-digit year, 24:00:00) are not values of the datatype.
        guarded(f"A8 DATATYPE {name}, lexical form {form!r}: the compiled SPARQL agrees with the IR oracle "
                f"(oracle {'conforms' if holds else 'violates'}; XSD valid {xsd_lexically_valid(form, name)}, "
                f"rdflib ill-typed {literal.ill_typed})",
                lambda e=expression, lit=literal, h=holds: h == (not _value_type_violated(e, lit)))
        check(f"A8 the oracle for{name}{form!r} is XSD validity minus rdflib's ill-typed forms (unchanged)",
              holds == (xsd_lexically_valid(form, name) and not literal.ill_typed))
    integer = ir.logical("AND", PATH_EQ, ir.datatype("INTEGER"))
    agrees("A8 AND(path = path, DATATYPE INTEGER) on \"1_000\"^^xsd:integer (typed, lexically invalid): pySHACL on "
           "the compiled SPARQL reports it as the oracle does", integer,
           data(*values("code", typed("1_000", XSD.integer))), False)
    agrees("A8 ... and \"Infinity\"^^xsd:float under DATATYPE FLOAT", ir.logical("AND", PATH_EQ, ir.datatype("FLOAT")),
           data(*values("code", typed("Infinity", XSD.float))), False)
    agrees("A8 ... and an impossible date \"2026-02-30\"^^xsd:date under DATATYPE DATE",
           ir.logical("AND", PATH_EQ, ir.datatype("DATE")), data(*values("code", typed("2026-02-30", XSD.date))), False)


def compiler_declaration_checks():
    fixtures = [PATH_EQ, SEQ_LT, INV_LE, EV_CLASS, EV_NON_CORE, EV_CARD, EV_NESTED, CLOSED_OR, CLOSED_STRICT,
                *A3_FIXTURES.values(), *(ir.logical("AND", PATH_EQ, ir.node_kind(k)) for k in state_module.NODE_KINDS),
                *(ir.logical("AND", PATH_EQ, ir.datatype(d)) for d in state_module.VALUE_DATATYPE_NAMES)]
    guarded("A9 the SPARQL compiler declares every current structured non-Core fixture compiled "
            "(sparql_compilation_gap None) and compiles each without error",
            lambda: all(sparql_compilation.sparql_compilation_gap(meaning(e)) is None
                        and sparql_generator.compile_query(meaning(e)).startswith("SELECT DISTINCT $this")
                        for e in fixtures))
    guarded("A9b the capability is a declaration read before execution: sparql_compilation_gap never runs the "
            "compiler (compile_violation is not called by it)",
            lambda: "compile_violation(" not in inspect.getsource(sparql_compilation.sparql_compilation_gap))
    guarded("A9c CLOSED's declared and ignored properties are IRIs the compiled query may name (no stranger refused)",
            lambda: sparql_generator.compile_query(meaning(ir.logical("OR", PATH_EQ, ir.closed([EX + "zzz"],
                                                                                                 [EX + "yyy"]))))
            .count(f"<{EX}zzz>") >= 1)


# -- B: Core-first ---------------------------------------------------------------------------------------------

PURE_CORE = {"B1 NODE_KIND": ir.node_kind("IRI"), "B2 CLOSED": ir.closed([EX + "name"]),
             "B3 EVERY_VALUE": ir.every_value(p("author"), ir.klass()), "B4 datatype FLOAT": ir.datatype("FLOAT"),
             "B4 datatype LANG_STRING": ir.datatype("LANG_STRING"), "B4 datatype ANY_URI": ir.datatype("ANY_URI"),
             "B4 CARDINALITY": ir.card(1, 2), "B4 CLASS": ir.klass(),
             "B4 STRING_FORM": ir.node("STRING_FORM", path=p("code"), pattern="^[A-Z]+$"),
             "B4 literal comparison": ir.compare(">=", ir.literal("18")),
             "B4 Core logical composition": ir.logical("OR", ir.card(1), ir.node_kind("LITERAL", p("name")))}


def core_first_checks():
    for name, expression in PURE_CORE.items():
        guarded(f"{name}: SHACL_CORE -> COMPILED_CORE (AUTO, Core first), never SPARQL",
                lambda e=expression: planned(e) == CORE)
    guarded("B5 the planner agent (production) refuses PREFER_SPARQL: no ordinary path plans a Core meaning as SPARQL",
            lambda: _refused(lambda: planner.ConstraintPlannerAgent(REGISTRY, {"implementation_preference":
                                                                              "PREFER_SPARQL"})))
    from text2shacl.workflows.full.workflow import FullWorkflowConfig
    guarded("B5 the system configuration has no implementation preference: PREFER_SPARQL cannot be configured",
            lambda: _refused(lambda: FullWorkflowConfig(implementation_preference="PREFER_SPARQL").validate()))
    guarded("B5 the public run configuration refuses implementation_preference, retired, whatever its value "
            "(a RunConfigError, never a silent alias)",
            lambda: all(_run_config_refuses(v) for v in ("SPARQL", "AUTO", "CORE")))
    guarded("B5 no shipped configuration selects SPARQL", lambda: not _configs_with_sparql_preference())
    guarded("B6 PREFER_SPARQL stays the planner function's explicit test seam (plan_constraint): a Core meaning is then "
            "compiled SPARQL by preference, its capability still Core",
            lambda: planned(ir.card(1), "PREFER_SPARQL") == ("SPARQL_BY_PREFERENCE", "COMPILED_SPARQL")
            and plan_for(ir.card(1), "PREFER_SPARQL")[1]["capability"]["core_supported"])
    guarded("B7 the production preference is AUTO only (PREFER_CORE, an alias of AUTO, retired)",
            lambda: tuple(state_module.PRODUCTION_IMPLEMENTATION_PREFERENCES) == ("AUTO",)
            and _refused(lambda: planner.ConstraintPlannerAgent(REGISTRY, {"implementation_preference": "PREFER_CORE"})))


def _refused(build):
    try:
        build()
    except (ValueError, TypeError):
        return True
    return False


def _run_config_refuses(value):
    from text2shacl.config.loader import RunConfigError, parse_run_config
    document = {"system": {"implementation_preference": value},
                "input": {"constraint": "x", "ontology": "@prefix ex: <http://example.org/> ."},
                "inference": {"backend": "databricks", "model": "m"}}
    try:
        parse_run_config(document, base_dir=HERE)
    except RunConfigError as error:
        return "implementation_preference" in str(error)
    return False


# Every shipped configuration: the benchmark profile and the examples (single, batch, service).
SHIPPED_CONFIG_ROOTS = ("evaluation/nl2shacl", "examples")


def _configs_with_sparql_preference():
    found = []
    roots = [os.path.join(str(TEST_ROOT), root) for root in SHIPPED_CONFIG_ROOTS]
    missing = [root for root in roots if not os.path.isdir(root)]
    if missing:
        raise FileNotFoundError(f"shipped configuration roots missing: {missing}")
    walked = [(folder, files) for root in roots for folder, _, files in os.walk(root)]
    if not any(name.endswith((".yaml", ".yml")) for _, files in walked for name in files):
        raise FileNotFoundError("no shipped YAML configuration found")
    for folder, files in walked:
        for name in files:
            if name.endswith((".yaml", ".yml")):
                with open(os.path.join(folder, name), encoding="utf-8") as handle:
                    if any(line.split("#")[0].strip() == "implementation_preference: SPARQL" for line in handle):
                        found.append(name)
    return found


# -- Query fixtures ------------------------------------------------------------------------------------

NL_MISLEADING = "Every Loan must have a start date before the withdrawal date of its copy, at least 30 days earlier."
LOAN_IR = compare_paths(p("startDate"), "<", p("copy", "withdrawalDate"))
NL_QUERY = (f"SELECT DISTINCT $this WHERE {{ $this <{EX}startDate> ?s . $this <{EX}copy>/<{EX}withdrawalDate> ?w . "
            f"FILTER(!COALESCE(?s < ?w, false) && ?s != 30) }}")  # 30: the only literal, the NL's alone






def _messages_text(model):
    return "\n".join(str(getattr(m, "content", m)) for call in model.calls for m in call)




def _with_gap(kind, probe):
    with declared_sparql_gap(kind):
        return probe()


def _compile_refusal(expression):
    try:
        sparql_generator.compile_query(meaning(expression))
    except sparql_compilation.CompilationFailure as failure:
        return failure.type
    return None




def contract_checks():
    """The ten datatypes, NODE_KIND, EVERY_VALUE and CLOSED reach every structured SPARQL interface."""
    every = ir.logical("AND", PATH_EQ, ir.every_value(p("author"), ir.logical("AND", ir.node_kind("IRI", ir.FOCUS),
                                                                               ir.closed([EX + "name"]))))
    # G1/G2 (the IR SPARQL Synthesizer's payload and its ir_iris) retired with the synthesizer.
    clauses = synthesis.semantic_contract(every)
    guarded("G3 the semantic contract has a clause for EVERY_VALUE, CLOSED and VALUE_TYPE/NODE_KIND (no construct of "
            "the IR silently without its meaning)",
            lambda: all(any(c.startswith(f"{key}:") for c in clauses)
                        for key in ("EVERY_VALUE", "CLOSED", "VALUE_TYPE/NODE_KIND")))
    datatype_clause = next((c for c in synthesis.semantic_contract(ir.datatype("FLOAT")) if
                            c.startswith("VALUE_TYPE/DATATYPE:")), "")
    guarded("G4 the datatype clause states the ten datatypes' contract (LANG_STRING, ANY_URI, FLOAT, DOUBLE named)",
            lambda: all(name in datatype_clause for name in ("LANG_STRING", "ANY_URI", "FLOAT", "DOUBLE")))
    source = inspect.getsource(corrector_module.requirement_correction)
    guarded("G5 the Corrector's payload (FROM_REQUIREMENT, the only route) names the ten datatype IRIs (not the six "
            "literal ones)",
            lambda: "VALUE_DATATYPE_IRIS" in source and '"datatype_iris": DATATYPE_IRIS' not in source)


# -- D/E/F: system runs (scripted models) ----------------------------------------------------------------------

def _of(run, key, cid):
    return next((r for r in run.state.get(key) or [] if r["constraint_id"] == cid), None)


def _no_nl_route(run, cid):
    return (run.calls("direct_synthesizer") == 0 and run.calls(DRAFT_ROLE) == 0 and _of(run, "hitl_drafts", cid) is None
            and not run.state.get("implementation_fallbacks") and not run.state.get("route_history"))


def system_checks():
    run = s.Run(s.SPARQL)
    result = run.go()
    plan = (_of(run, "constraint_plans", "C1") or {}).get("plan") or {}
    entry = run.entry("C1")
    check(f"D0 GROUNDED multi-step comparison end to end: REQUIRES_SPARQL, COMPILED_SPARQL approved, no model "
          f"implementation call: {entry.get('generation_mode')}",
          plan.get("selection") == "REQUIRES_SPARQL" and entry["generation_mode"] == "COMPILED_SPARQL"
          and entry["approved"] and _no_nl_route(run, "C1") and result.valid)

    run = s.Run(s.DIRECT).script("direct_synthesizer", s.direct(s.EXISTS_QUERY, "C1")) \
        .script("critic_cases", s.cases("C1")).script("critic_review", s.review("C1"))
    run.go()
    check("D1 DIRECT_SYNTHESIS_REQUIRED -> SYNTHESIZED_FROM_REQUIREMENT (the grounder's own decision)",
          run.entry("C1")["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT" and run.calls("direct_synthesizer") == 1)

    run = s.Run(s.SPARQL)
    with declared_sparql_gap("COMPARISON"):
        run.go()
    failure = _of(run, "constraint_execution_failures", "C1") or {}
    check("D2 a structured compilation gap stops safely before any Direct call",
          failure.get("reason_code") == "planning_structured_lowering_unavailable" and _no_nl_route(run, "C1"))

    run = s.Run(s.SPARQL)
    with patched(sparql_generator, "compile_query", lambda original: _raise(RuntimeError("compiler defect"))):
        result = run.go()
    check(f"D3/E2 a declared-supported compiler that raises: a stop of the compiled route — no synthesis from IR, no "
          f"Direct, no HITL draft; the run reports the generator's failure: {run.details.get('system_error')}",
          _no_nl_route(run, "C1") and not result.valid
          and (run.details.get("system_error") or {}).get("agent") == "sparql_generator")

    run = s.Run(s.SPARQL)
    try:
        with buggy_compiler(lambda: sparql_compilation.CompilationFailure("unsupported_semantic_expression",
                                                                         "a defect raising the gap error")):
            result = run.go()
        plan = (_of(run, "constraint_plans", "C1") or {}).get("plan") or {}
    except Exception as exc:  # noqa: BLE001
        plan, result = {"crash": repr(exc)}, None
    check(f"E2b a compiler bug that raises the 'unsupported' error on a construct its declaration supports is not a "
          f"capability gap: still planned REQUIRES_SPARQL (the route is chosen from the declaration), the synthesizer "
          f"never called, no Direct, no draft: {plan.get('selection')}",
          plan.get("selection") == "REQUIRES_SPARQL"
          and _no_nl_route(run, "C1") and result is not None and not result.valid)

    # With the IR synthesizer retired, a planned structured SPARQL route that ran and failed is a compiled
    # artifact the validator rejects; that failure is final on its route (M11's detector).
    run = s.Run(s.SPARQL)
    with patched(sparql_generator, "compile_query",
                 lambda original: (lambda constraint: original(constraint).replace("$this", "?unbound"))):
        result = run.go()
    validation = _of(run, "constraint_validations", "C1") or {}
    check(f"D4 a compiled SPARQL artifact the validator rejects: that route's final diagnosis — never Direct, never an "
          f"R3/R4/HITL draft read from the words, no system error: {validation.get('status')}",
          validation.get("status") == "INVALID" and run.entry("C1")["status"] != "APPROVED"
          and not run.entry("C1").get("approved") and _no_nl_route(run, "C1")
          and not run.state.get("hitl_drafts") and not run.details.get("system_error") and not result.valid)

    run = s.Run(s.SPARQL)
    with reversed_polarity():
        result = run.go()
    validation = _of(run, "constraint_validations", "C1") or {}
    check("F3 a faulty deterministic compiler is not behaviourally tested at runtime; offline cases catch it",
          validation.get("status") == "VALID" and validation.get("assurance") == "COMPILED_FROM_IR"
          and validation.get("generation_mode") == "COMPILED_SPARQL"
          and run.calls("corrector") == 0 and _no_nl_route(run, "C1")
          and result.valid and not witness_ok_compiled(result.shape))


def witness_ok_compiled(turtle):
    shapes = Graph().parse(data=turtle, format="turtle")
    graph = Graph().parse(data=f'<urn:l> a <{EX}Loan> ; <{EX}startDate> "2020-01-01"^^<{XSD}date> ; <{EX}copy> <urn:b> . '
                         f'<urn:b> <{EX}withdrawalDate> "2021-01-01"^^<{XSD}date> .', format="turtle")
    return engine(shapes, graph, URIRef('urn:l'))


def _raise(exc):
    def raising(*args, **kwargs):
        raise exc
    return raising


# -- R: a runtime failure of an executed structured route keeps that route's diagnosis (closure) ---------

def _failure_run(kit=None, patch=None, **scripts):
    """A scripted run of ``kit`` (default: the multi-step comparison, STRUCTURED_NON_CORE) under ``patch``."""
    run = s.Run(kit or s.SPARQL)
    for role, replies in scripts.items():
        run.script(role, *replies)
    with patch() if patch else contextlib.nullcontext():
        result = run.go()
    error = run.details.get("system_error") or {}
    return run, result, error, error.get("constraint_failure") or {}


def _generator_bug():
    return patched(sparql_generator, "compile_query", lambda original: _raise(RuntimeError("compiler defect")))


def _core_generator_bug():
    from text2shacl.generation import core_generator
    return patched(core_generator, "generate_core_artifact", lambda original: _raise(RuntimeError("core defect")))




def generation_failure_checks():
    run, result, error, failure = _failure_run(patch=_generator_bug)
    route = failure.get("route") or {}
    check(f"R1 a declared-supported SPARQL generator that raises: the run still stops as system_error (top level "
          f"unchanged: agent sparql_generator, internal_generation_error, not valid): {error.get('type')}",
          error.get("agent") == "sparql_generator" and error.get("type") == "internal_generation_error"
          and not result.valid and result.status == "FAILED")
    check(f"R2 ... and the error keeps that constraint's structured route diagnosis: C1, stage GENERATION, "
          f"STRUCTURED_NON_CORE, selection REQUIRES_SPARQL, route COMPILED_SPARQL, deterministic SPARQL AVAILABLE, "
          f"generation mode attempted COMPILED_SPARQL: {failure}",
          failure.get("constraint_id") == "C1" and failure.get("stage") == "GENERATION"
          and failure.get("kind") == "OPERATIONAL" and route.get("semantic_family") == "STRUCTURED_NON_CORE"
          and route.get("selection") == "REQUIRES_SPARQL" and route.get("route_family") == "COMPILED_SPARQL"
          and route.get("deterministic_sparql") == "AVAILABLE" and failure.get("generation_mode") == "COMPILED_SPARQL")
    check(f"R3 ... with a precise runtime reason, never a capability gap: reason generation_internal_error, error "
          f"internal_generation_error, the defect's message ({failure.get('reason_code')})",
          failure.get("reason_code") == "generation_internal_error"
          and failure.get("error_type") == "internal_generation_error"
          and "compiler defect" in (failure.get("detail") or "")
          and not any(w in str(failure) for w in ("lowering_unavailable", "unsupported_semantic")))
    check("R4 ... and the result's details carry the same record (the plan still PLANNED REQUIRES_SPARQL, no "
          "route_history entry, nothing UNKNOWN)",
          result.details.get("system_error", {}).get("constraint_failure") == failure
          and ((_of(run, "constraint_plans", "C1") or {}).get("plan") or {}).get("selection") == "REQUIRES_SPARQL"
          and not run.state.get("route_history") and "UNKNOWN" not in str(failure))
    events = [e for e in run.events("generate_compiled_sparql") if e["outcome"] == "system_error"]
    check("R5 the trace records the failed generation attempt (generate_compiled_sparql, C1, system_error)",
          len(events) == 1 and events[0]["constraint_ids"] == ["C1"]
          and events[0]["error_type"] == "internal_generation_error")
    check("R6 the runtime bug selects no other route: no synthesis from the IR, no Direct, no R3/R4/HITL draft",
          _no_nl_route(run, "C1") and not run.state.get("hitl_drafts"))

    # The opposite case — a declared capability gap — is a planning stop (nothing synthesizes from the IR any
    # more), never a generation system_error (R-M8's detector).
    run, result, error, failure = _failure_run(patch=lambda: declared_sparql_gap("COMPARISON"))
    planned = _of(run, "constraint_plans", "C1") or {}
    stop = _of(run, "constraint_execution_failures", "C1") or {}
    check(f"R7 the opposite case stays apart: a declared capability gap stops at planning "
          f"(structured_lowering_unavailable), no system_error, no generator call, no other route: {stop}",
          not error and planned.get("status") != "PLANNED"
          and stop.get("reason_code") == "planning_structured_lowering_unavailable"
          and not run.state.get("sparql_artifacts") and _no_nl_route(run, "C1"))

    run, result, error, failure = _failure_run(s.CORE, patch=_core_generator_bug)
    route = failure.get("route") or {}
    check(f"R8 the Core generator's runtime failure keeps its own route the same way: SHACL_CORE, CORE, "
          f"COMPILED_CORE, stage GENERATION, generation_internal_error, no other route: {failure}",
          error.get("agent") == "core_generator" and route.get("semantic_family") == "SHACL_CORE"
          and route.get("selection") == "CORE" and route.get("route_family") == "COMPILED_CORE"
          and failure.get("generation_mode") == "COMPILED_CORE" and failure.get("stage") == "GENERATION"
          and failure.get("reason_code") == "generation_internal_error" and _no_nl_route(run, "C1"))

# -- G: query safety and target ---------------------------------------------------------------------------------

def safety_checks():
    injection = ir.node("STRING_FORM", path=p("code"), pattern=r'"\) \} \} SELECT \* WHERE \{ \?s \?p \?o')
    expression = ir.logical("AND", PATH_EQ, injection)
    from rdflib.plugins.sparql import prepareQuery
    from rdflib.term import Variable
    guarded("G6 a pattern that reads like SPARQL stays one string literal: the compiled query parses as one SELECT "
            "projecting $this alone, and agrees with the oracle (no code: conforms; \"abc\": violates)",
            lambda: prepareQuery(sparql_generator.compile_query(meaning(expression))).algebra["PV"] == [Variable("this")]
            and verdicts(expression, data()) == (True, True)
            and verdicts(expression, data(*values("code", Literal("abc")))) == (False, False))
    query = sparql_generator.compile_query(meaning(SEQ_LT))
    guarded("G7 the compiled query works on the pre-bound focus ($this): it never reconstructs the target "
            "(no test of the target class, no subjectsOf/targetClass inside the query)",
            lambda: query.startswith("SELECT DISTINCT $this") and f"<{EX}Book>" not in query
            and "targetClass" not in query and not inspect_sparql_query(query)["forbidden"])
    guarded("G8 no PREFIX, BASE or prefixed name in a compiled query",
            lambda: "PREFIX" not in query and "BASE" not in query and not inspect_sparql_query(query)["prefixed_names"])


# -- H: no benchmark leakage -----------------------------------------------------------------------------------

def leakage_checks():
    modules = (planner, sparql_compilation, sparql_generator)
    # The modules' text, and the routing functions in force (a patched one is read from where it was written).
    sources = [inspect.getsource(m) for m in modules] + [
        inspect.getsource(f) for f in (planner.plan_constraint, planner.structured_lowering_gap,
                                       planner.ConstraintPlannerAgent.__call__, sparql_compilation.sparql_compilation_gap)]
    words = ("case_id", "point12", "point 12", "gold", "benchmark", "nl2shacl")
    guarded("H1 routing reads no benchmark information: no case id, gold or benchmark word in the planner, the SPARQL "
            "compiler, generator or synthesizer, nor in the routing functions in force",
            lambda: not [w for source in sources for w in words if w in source.lower()])



# -- M: mutations (each must be caught by the groups above) ---------------------------------------------------------

def _both_compilers(wrap):
    """Patch compile_violation where it is called (the recursion in sparql_compilation, the root in the generator)."""
    @contextlib.contextmanager
    def patch():
        original = sparql_compilation.compile_violation
        mutated = wrap(original)
        sparql_compilation.compile_violation = mutated
        generator_original = sparql_generator.compile_violation
        sparql_generator.compile_violation = mutated
        try:
            yield
        finally:
            sparql_compilation.compile_violation = original
            sparql_generator.compile_violation = generator_original
    return patch


def _attr(target, name, replacement):
    return lambda: patched(target, name, replacement)


def _many(*patches):
    @contextlib.contextmanager
    def patch():
        with contextlib.ExitStack() as stack:
            for one in patches:
                stack.enter_context(one())
            yield
    return patch


def _lines(rewrite, kind=None):
    def wrap(original):
        def compiled(node, *args, **kwargs):
            lines = original(node, *args, **kwargs)
            return rewrite(node, lines, *args) if kind is None or node.get("kind") == kind else lines
        return compiled
    return wrap


def _closed_weakened(node, lines, *args):
    return [line.replace("NOT IN (", f"NOT IN (<{RDF_TYPE}>, ") for line in lines]


def _every_value_needs_one(node, lines, at="$", focus="$this"):
    tag = sparql_compilation._tag(at)
    return ["{", *sparql_compilation.indent_lines(lines), "}", "UNION",
            "{", f"  FILTER NOT EXISTS {{ {focus} {sparql_compilation.sparql_path(node['path'])} ?none_{tag} . }}", "}"]


def _equality_reversed(node, lines, *args):
    return [line.replace("FILTER(!sameTerm(?l_", "FILTER(sameTerm(?l_") for line in lines]


def _direction_reversed(original):
    return lambda path: original({"steps": [{**s, "inverse": not s["inverse"]} for s in path["steps"]]})


def _node_kinds_swapped(original):
    return {**original, "IRI": original["BLANK_NODE"], "BLANK_NODE": original["IRI"]}


def _lexical_dropped(original):
    return {k: v for k, v in original.items() if k != "INTEGER"}


def _preference_reopened(original):
    return state_module.IMPLEMENTATION_PREFERENCES


def _prefer_sparql_always(original):
    return lambda constraint, classification, registry, preferences=planner.AUTO: original(
        constraint, classification, registry, {"implementation_preference": "PREFER_SPARQL"})


def _gap_always(original):
    return lambda constraint: "$: everything goes to synthesis (mutation)"


def _gap_by_execution(original):
    """The pre-capability: run the compiler and read an 'unsupported' failure as a gap."""
    def gap(constraint):
        try:
            sparql_compilation.compile_violation(constraint["expression"])
        except sparql_compilation.CompilationFailure as failure:
            return str(failure) if failure.type == "unsupported_semantic_expression" else None
        return None
    return gap


def _gap_runs_compiler(original):
    def sparql_compilation_gap(constraint):
        try:
            sparql_compilation.compile_violation(constraint["expression"])
        except sparql_compilation.CompilationFailure as failure:
            return str(failure)
        return None
    return sparql_compilation_gap


def _admits_grounded(original):
    return lambda grounding, plan, *rest: original(grounding, plan, *rest) or (grounding or {}).get("status") == "GROUNDED"


def _routes_everything(original):
    return lambda groundings: list(groundings or [])


def _structured_failures_drafted(original):
    return lambda grounding, plan, failure: False




def _evidence_with_requirement(original):
    return lambda **kwargs: original(**{**kwargs, "texts": (NL_MISLEADING,)})


def _target_changed(original):
    return lambda constraint_id, target, *rest: original(constraint_id, {"kind": "CLASS", "iri": EX + "Loan"}, *rest)


def _foreign_iri_allowed(original):
    return lambda plan: original(plan) | {EX + "invented"}


def _cases_ignored(original):
    def execute(cases, shapes_graph):
        _, graph = original(cases, shapes_graph)
        return {c["case_id"]: c["expected_conforms"] for c in cases}, graph
    return execute


def _modes_collapsed(original):
    return lambda constraint_id, target, query, mode, *rest: original(constraint_id, target, query, "COMPILED_SPARQL",
                                                                      *rest)


def _six_datatypes(original):
    return dict(state_module.DATATYPE_IRIS)


def _target_reselected(original):
    return lambda kind, iri: original(kind, EX + "Person" if kind == "CLASS" else iri)


def _routing_reads_gold(original):
    def plan_constraint(constraint, classification, registry, preferences=planner.AUTO):
        if constraint.get("gold_has_sparql"):  # benchmark knowledge in production routing
            preferences = {"implementation_preference": "PREFER_SPARQL"}
        return original(constraint, classification, registry, preferences)
    return plan_constraint



def _record(edit):
    """A mutated route-failure record (``system._structured_route_failure``): ``edit(record)`` rewrites it."""
    def mutate(original):
        def record(*args):
            found = original(*args)
            return edit(copy.deepcopy(found)) if found else found
        return record
    return mutate


def _route_without(key):
    return _record(lambda r: {**r, "route": {k: v for k, v in r["route"].items() if k != key}})


def _local_generator_errors(original):
    return {**original, "sparql_generator": original["sparql_generator"] | {"internal_generation_error"}}


def _generator_swallows(original):
    def call(self, state):
        answer = original(self, state)
        return {"sparql_artifacts": []} if answer.get("sparql_generation_error") else answer
    return call


def _gap_ignored(original):
    return lambda constraint: None


from text2shacl.generation.direct_sparql import synthesizer as direct_module# noqa: E402

PLANNING = [path_equality_checks, comparison_checks, node_kind_checks, every_value_checks, closed_checks,
            datatype_checks, core_first_checks]
SEMANTICS = [path_equality_checks, comparison_checks, polarity_checks, logical_checks, node_kind_checks,
             every_value_checks, closed_checks, datatype_checks, lexical_checks]
MUTATIONS = [
    ("M1 Core IR routed to SPARQL by preference in production (the agent accepts PREFER_SPARQL again)",
     _attr(planner, "PRODUCTION_IMPLEMENTATION_PREFERENCES", _preference_reopened), [core_first_checks]),
    ("M1b Core IR planned as SPARQL whatever the preference", _attr(planner, "plan_constraint", _prefer_sparql_always),
     [core_first_checks]),
    ("M2 structured non-Core with deterministic support routed to LLM synthesis",
     _attr(planner, "structured_lowering_gap", _gap_always), PLANNING),
    ("M3 a declared deterministic SPARQL gap routed Direct", _many(
        _attr(system_module, "direct_route_admitted", _admits_grounded),
        _attr(direct_module, "routed_to_direct", _routes_everything)), [system_checks]),
    ("M4 a deterministic compiler crash silently rerouted to synthesis (capability read by running the compiler)",
     _attr(planner, "structured_lowering_gap", _gap_by_execution), [system_checks]),
    ("M4b the declared capability runs the compiler", _attr(sparql_compilation, "sparql_compilation_gap",
                                                             _gap_runs_compiler), [compiler_declaration_checks]),


    # SO-R: M5c (the Corrector's removed repair preflight reading the requirement text) retired with the removed repair
    # route; the remaining FROM_REQUIREMENT route reads the requirement text by contract (it is its authority).



    ("M10 a structured SPARQL failure reaches Direct", _many(
        _attr(system_module, "direct_route_admitted", _admits_grounded),
        _attr(direct_module, "routed_to_direct", _routes_everything)), [system_checks]),
    ("M11 a structured SPARQL failure reaches R3/R4/HITL NL fallback",
     _attr(system_module, "structured_route_final", _structured_failures_drafted), [system_checks]),
    ("M12 NODE_KIND inside a non-Core expression compiled incorrectly (IRI / BlankNode swapped)",
     _attr(sparql_compilation, "_NODE_KIND_FAILS", _node_kinds_swapped), [node_kind_checks]),
    ("M13 CLOSED inside a non-Core expression weakened (rdf:type always ignored)",
     _both_compilers(_lines(_closed_weakened, "CLOSED")), [closed_checks]),
    ("M14 EVERY_VALUE zero-values semantics broken (a value required)",
     _both_compilers(_lines(_every_value_needs_one, "EVERY_VALUE")), [every_value_checks]),
    ("M16 datatype lexical invalidity accepted by deterministic SPARQL (INTEGER without its lexical rule)",
     _attr(sparql_compilation, "_LEXICAL", _lexical_dropped), [lexical_checks, datatype_checks]),
    ("M17 path equality comparator polarity reversed", _both_compilers(_lines(_equality_reversed, "COMPARISON")),
     [path_equality_checks, polarity_checks]),
    ("M18 multi-step path direction reversed", _attr(sparql_compilation, "sparql_path", _direction_reversed),
     [comparison_checks]),
    # The IR-synthesis checks that used to catch M19 retired with the IR SPARQL Synthesizer; the compiled and
    # Core routes carry the plan's target into their artifacts, checked by the system and Core-first groups.
    ("M19 the target reselected downstream of the Target Selector", _attr(planner, "target_spec", _target_reselected),
     [system_checks, core_first_checks]),
    ("M20 benchmark / gold information affects production routing",
     _attr(planner, "plan_constraint", _routing_reads_gold), [leakage_checks]),
    # A runtime failure of the selected structured route (closure).
    ("R-M1 a generator failure loses the semantic family", _attr(system_module, "_structured_route_failure",
                                                                 _route_without("semantic_family")),
     [generation_failure_checks]),
    ("R-M2 a generator failure loses the planner's selection", _attr(system_module, "_structured_route_failure",
                                                                     _route_without("selection")),
     [generation_failure_checks]),
    ("R-M3 a generator failure loses COMPILED_SPARQL as the attempted mode", _attr(
        system_module, "_structured_route_failure", _record(lambda r: {k: v for k, v in r.items()
                                                                       if k != "generation_mode"})),
     [generation_failure_checks]),
    ("R-M4 the failure stage recorded as PLANNING", _attr(system_module, "_structured_route_failure",
                                                          _record(lambda r: {**r, "stage": "PLANNING"})),
     [generation_failure_checks]),

    ("R-M6 the runtime bug becomes Direct (the failure kept local, Direct admitting GROUNDED)", _many(
        _attr(system_module, "CONSTRAINT_LOCAL_ERRORS", _local_generator_errors),
        _attr(system_module, "direct_route_admitted", _admits_grounded),
        _attr(direct_module, "routed_to_direct", _routes_everything)), [generation_failure_checks]),
    ("R-M7 the runtime bug reaches R3/R4/HITL (the failure kept local, structured routes drafted)", _many(
        _attr(system_module, "CONSTRAINT_LOCAL_ERRORS", _local_generator_errors),
        _attr(system_module, "structured_route_final", _structured_failures_drafted)), [generation_failure_checks]),
    ("R-M8 a declared capability gap becomes a system_error (the planner ignores the declaration)",
     _attr(planner, "structured_lowering_gap", _gap_ignored), [generation_failure_checks]),
    ("R-M9 the route replaced by UNKNOWN", _attr(system_module, "_structured_route_failure",
                                                 _record(lambda r: {**r, "route": {**r["route"],
                                                                                   "route_family": "UNKNOWN"}})),
     [generation_failure_checks]),
    ("R-M10 the failure record claims COMPILED_CORE", _attr(system_module, "_ROUTE_IMPLEMENTERS",
                                                            lambda o: {**o, "sparql_generator": "COMPILED_CORE"}),
     [generation_failure_checks]),
    ("R-M11 the reason relabeled structured_lowering_unavailable", _attr(
        system_module, "_structured_route_failure",
        _record(lambda r: {**r, "reason_code": "generation_structured_lowering_unavailable"})),
     [generation_failure_checks]),
    ("R-M12 the top level turns the failure into no failure (the generator swallows it)",
     _attr(sparql_generator.SparqlGeneratorAgent, "__call__", _generator_swallows), [generation_failure_checks]),
]


def mutation_checks():
    global GROUPS
    caught = []
    for name, patch, groups in MUTATIONS:
        saved, GROUPS = GROUPS, groups
        try:
            with patch():
                failures = run_groups(quiet=True)
        finally:
            GROUPS = saved
        caught.append(failures > 0)
    # Reported after every mutation ran: a quiet pass appends its own checks, which must not count.
    return caught

# -- groups --------------------------------------------------------------------------------------------------------

GROUPS = [path_equality_checks, comparison_checks, polarity_checks, logical_checks, node_kind_checks,
          every_value_checks, closed_checks, datatype_checks, lexical_checks, compiler_declaration_checks,
          core_first_checks, contract_checks, system_checks, generation_failure_checks,
          safety_checks, leakage_checks]


def run_groups(quiet=False):
    """Every group, guarded against crashes; returns the failures. ``quiet``: no output (mutations)."""
    start = len(CHECKS)
    stdout = sys.stdout
    if quiet:
        sys.stdout = open(os.devnull, "w")
    try:
        for group in GROUPS:
            try:
                group()
            except Exception:  # noqa: BLE001 - a crashing group is one failed check
                check(f"{group.__name__} crashed:\n{traceback.format_exc()}", False)
    finally:
        if quiet:
            sys.stdout.close()
            sys.stdout = stdout
    return CHECKS[start:].count(False)


def main() -> int:
    failures = run_groups()
    checks = len(CHECKS)
    if not failures and os.environ.get("TEXT2SHACL_SKIP_MUTATIONS") != "1":
        caught = mutation_checks()
        del CHECKS[checks:]  # the mutated passes' own checks
        for (name, _, _), was_caught in zip(MUTATIONS, caught):
            check(f"{name}: caught", was_caught)
        print(f"mutations caught: {sum(caught)}/{len(caught)}")
        failures = CHECKS.count(False)
    print(f"\n{len(CHECKS)} checks, {'FAILED' if failures else 'all passed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
