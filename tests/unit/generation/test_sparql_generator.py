"""SparqlGeneratorAgent: the violation compiler, checked against the Core branch.

The central oracle is differential: every Semantic IR that Core can express is
also planned for SPARQL (PREFER_SPARQL), and both artifacts must agree with
pySHACL on the same data graphs. SPARQL-only meanings get hand-written expected
outcomes. No model, no ontology.

    python tests/unit/generation/test_sparql_generator.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import SEMANTIC_ROOT_MODULES
import ast

import copy
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from pyshacl import validate  # noqa: E402
from rdflib import RDF, SH, BNode, Graph, Literal, URIRef  # noqa: E402
from rdflib.plugins.sparql.parser import parseQuery  # noqa: E402

import text2shacl.generation.sparql.generator as sparql_generator  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.workflows import Agent, GenerationRequest  # noqa: E402
from text2shacl.generation.sparql.generator import SparqlGeneratorAgent  # noqa: E402
from text2shacl.generation.planning.planner import plan_constraint  # noqa: E402
from text2shacl.generation.core_generator import generate_core_artifact  # noqa: E402
from text2shacl.generation.sparql.generator import (  # noqa: E402
    CompilationFailure,
    compile_query,
    generate_sparql_artifact,
)
from text2shacl.generation.sparql.compiler import (  # noqa: E402
    compile_violation,
    sparql_literal,
    sparql_path,
    sparql_term,
)
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402

logging.getLogger("rdflib").setLevel(logging.ERROR)  # ill-typed literals in the data are intended
CHECKS = []
EX = "http://example.org/lib#"
NS = "http://example.org/shapes/"
XSD_NS = "http://www.w3.org/2001/XMLSchema#"
REGISTRY = default_constraint_registry()
DIFFERENTIAL = {"cases": 0, "expressions": 0}
QUERIES = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def path(*names):
    return {"steps": [{"property_iri": EX + n.lstrip("^"), "inverse": n.startswith("^"), "mention_id": None,
                       "supporting_fact_ids": []} for n in names]}


def node(kind, **fields):
    return {"kind": kind, **fields, "mention_ids": [], "supporting_fact_ids": []}


def lit(form, datatype="INTEGER"):
    return {"lexical_form": form, "datatype": datatype}


def card(*steps, low=None, high=None):
    return node("CARDINALITY", path=path(*steps), **{k: v for k, v in (("min_count", low), ("max_count", high))
                                                    if v is not None})


def compare(left, operator, right):
    return node("COMPARISON", path=left, operator=operator,
                **{"right_path" if "steps" in right else "right_literal": right})


def logical(operator, *operands):
    return node("LOGICAL", operator=operator, operands=list(operands))


def semantic(expression, constraint_id="C1"):
    return {"constraint_id": constraint_id,
            "focus": {"entity_iri": EX + "Book", "mention_id": "C1.M1", "supporting_fact_ids": [],
                      "target_kind": "CLASS"},
            "expression": expression, "provenance": {"entity_iris": [], "mention_ids": [], "fact_ids": []}}


def plan(expression, preference="AUTO", constraint_id="C1"):
    sc = semantic(expression, constraint_id)
    return plan_constraint(sc, classify(sc, REGISTRY), REGISTRY, {"implementation_preference": preference})


def sparql_artifact(expression):
    result = generate_sparql_artifact(plan(expression, "PREFER_SPARQL"), NS, "R1")
    QUERIES.append(result["graph"].value(URIRef(NS + "R1-C1-sparql"), SH.select))
    return result


def conforms(result, data):
    graph = Graph().parse(data=f"@prefix ex: <{EX}> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> . "
                               f"@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\nex:b a ex:Book . {data}",
                          format="turtle")
    return validate(graph, shacl_graph=result["graph"])[0]


def differential(label, expression, data):
    """Core and SPARQL artifacts of the same meaning agree on every data graph."""
    core = generate_core_artifact(plan(expression), NS, "R1")
    sparql = sparql_artifact(expression)
    core_results = [conforms(core, d) for d in data]
    sparql_results = [conforms(sparql, d) for d in data]
    DIFFERENTIAL["cases"] += len(data)
    DIFFERENTIAL["expressions"] += 1
    check(f"differential {label}: core {core_results} == sparql "
          f"({'same' if core_results == sparql_results else sparql_results})", core_results == sparql_results)


def expect(label, expression, cases):
    """A SPARQL-only meaning against hand-written outcomes {data: conforms}."""
    result = sparql_artifact(expression)
    observed = {d: conforms(result, d) for d in cases}
    check(f"{label}: {[observed[d] for d in cases]}", observed == cases)


V = "ex:b ex:p "  # a value statement on the focus


def values_and_required_value():
    """E: REQUIRED_VALUE and IRI values in SPARQL, against Core on the same data."""
    fiction = {"iri": EX + "Fiction"}
    draft = lit("draft", "STRING")
    check("sparql_term: an IRI as <...>, a literal exactly as sparql_literal writes it",
          sparql_term(fiction) == f"<{EX}Fiction>" and sparql_term(draft) == sparql_literal(draft) == '"draft"'
          and sparql_term(lit("18")) == sparql_literal(lit("18")))
    required = node("REQUIRED_VALUE", path=path("p"), value=fiction)
    check("REQUIRED_VALUE compiles to: no value of the path is sameTerm the required term",
          compile_violation(required) == [f"FILTER NOT EXISTS {{ $this <{EX}p> ?v_root . "
                                          f"FILTER(sameTerm(?v_root, <{EX}Fiction>)) }}"])
    check("REQUIRED_VALUE on a complex path reuses the path compiler (inverse, sequence)",
          f"$this ^<{EX}p>/<{EX}q> ?v_root" in compile_violation(node("REQUIRED_VALUE", path=path("^p", "q"),
                                                                      value=fiction))[0])
    check("VALUE_IN with an IRI member writes it as <...> (a literal member as before)",
          compile_violation(node("VALUE_IN", path=path("p"), values=[fiction, draft]))[-1]
          == f'FILTER(!(sameTerm(?v_root, <{EX}Fiction>) || sameTerm(?v_root, "draft")))')
    check("a literal-only VALUE_IN and a literal COMPARISON compile exactly as before",
          compile_violation(node("VALUE_IN", path=path("p"), values=[draft, lit("1")]))[-1]
          == f'FILTER(!(sameTerm(?v_root, "draft") || sameTerm(?v_root, "1"^^<{XSD_NS}integer>)))'
          and compile_violation(compare(path("p"), "=", draft))[-1] == 'FILTER(!sameTerm(?v_root, "draft"))'
          and compile_violation(compare(path("p"), ">=", lit("18")))[-1]
          == f'FILTER(!COALESCE(isNumeric(?v_root) && ?v_root >= "18"^^<{XSD_NS}integer>, false))')
    query = str(sparql_artifact(required)["graph"].value(URIRef(NS + "R1-C1-sparql"), SH.select))
    check("the compiled REQUIRED_VALUE query passes the generator's own IRI check (the value IRI is the constraint's)",
          f"<{EX}Fiction>" in query)

    iri_data = ["", V + "ex:Fiction .", V + "ex:Other .", V + "ex:Fiction , ex:Other .", V + f'"{EX}Fiction" .']
    differential("REQUIRED_VALUE IRI (none, the IRI, another, both, its string)", required, iri_data)
    differential("REQUIRED_VALUE string (none, it, another, both, xsd:string)",
                 node("REQUIRED_VALUE", path=path("p"), value=draft),
                 ["", V + '"draft" .', V + '"final" .', V + '"draft" , "final" .', V + '"draft"^^xsd:string .'])
    differential("REQUIRED_VALUE integer (none, 18, 018, 17)", node("REQUIRED_VALUE", path=path("p"), value=lit("18")),
                 ["", V + "18 .", V + '"018"^^xsd:integer .', V + "17 ."])
    differential("REQUIRED_VALUE IRI on an inverse path",
                 node("REQUIRED_VALUE", path=path("^p"), value=fiction),
                 ["", "ex:Fiction ex:p ex:b .", "ex:Other ex:p ex:b .", V + "ex:Fiction ."])
    differential("REQUIRED_VALUE IRI on a sequence",
                 node("REQUIRED_VALUE", path=path("p", "q"), value=fiction),
                 ["", V + "ex:x .", V + "ex:x . ex:x ex:q ex:Fiction .", V + "ex:x , ex:y . ex:y ex:q ex:Fiction ."])
    differential("NOT REQUIRED_VALUE (the IRI must not occur)", logical("NOT", required), iri_data)
    differential("IF isbn THEN REQUIRED_VALUE",
                 node("IF_THEN", condition=card("isbn", low=1), consequence=required),
                 ["", "ex:b ex:isbn 1 .", "ex:b ex:isbn 1 ; ex:p ex:Fiction .", "ex:b ex:p ex:Other ."])
    differential("VALUE_IN with IRI members", node("VALUE_IN", path=path("p"), values=[fiction, {"iri": EX + "Poetry"}]),
                 ["", V + "ex:Fiction .", V + "ex:Fiction , ex:Poetry .", V + "ex:Other .", V + f'"{EX}Fiction" .'])
    differential("VALUE_IN mixed IRI and literal", node("VALUE_IN", path=path("p"), values=[fiction, draft]),
                 ["", V + "ex:Fiction .", V + 'ex:Fiction , "draft" .', V + '"final" .', V + "ex:Other ."])
    differential("COMPARISON = vs the same data: '=' holds with no value, unlike REQUIRED_VALUE",
                 compare(path("p"), "=", draft), ["", V + '"draft" .', V + '"draft" , "final" .'])
    core_required = generate_core_artifact(plan(node("REQUIRED_VALUE", path=path("p"), value=draft)), NS, "R1")
    core_equal = generate_core_artifact(plan(compare(path("p"), "=", draft)), NS, "R1")
    check("on no value and on {draft, final}, '=' and REQUIRED_VALUE give opposite verdicts",
          [conforms(core_equal, d) for d in ("", V + '"draft" , "final" .')] == [True, False]
          and [conforms(core_required, d) for d in ("", V + '"draft" , "final" .')] == [False, True])


def main():
    check("SparqlGeneratorAgent is an Agent named sparql_generator, built without a model",
          isinstance(SparqlGeneratorAgent(), Agent) and SparqlGeneratorAgent.name == "sparql_generator")

    # -- differential: leaves -------------------------------------------------------------
    differential("CARDINALITY min 1", card("p", low=1), ["", V + "1 .", V + "1 , 2 ."])
    differential("CARDINALITY min 2", card("p", low=2), ["", V + "1 .", V + "1 , 2 .", V + "1 , 2 , 3 ."])
    differential("CARDINALITY max 1", card("p", high=1), ["", V + "1 .", V + "1 , 2 ."])
    differential("CARDINALITY exact 2", card("p", low=2, high=2), [V + "1 .", V + "1 , 2 .", V + "1 , 2 , 3 ."])
    differential("CARDINALITY max 0", card("p", high=0), ["", V + "1 ."])
    differential("CARDINALITY on a sequence", card("p", "q", low=1),
                 ["", V + "ex:x .", V + "ex:x . ex:x ex:q 1 .", V + "ex:x , ex:y . ex:y ex:q 1 ."])
    differential("CARDINALITY on an inverse", card("^p", high=0), ["", "ex:z ex:p ex:b ."])
    differential("CARDINALITY counts distinct values", card("p", "q", high=1),
                 [V + "ex:x , ex:y . ex:x ex:q 1 . ex:y ex:q 1 .", V + "ex:x , ex:y . ex:x ex:q 1 . ex:y ex:q 2 ."])
    person = node("VALUE_TYPE", path=path("p"), value_kind="CLASS", class_iri=EX + "Person")
    differential("VALUE_TYPE CLASS (instances, subclasses, untyped, literal, mixed)", person,
                 ["", V + "ex:a . ex:a a ex:Person .",
                  V + "ex:a . ex:a a ex:Author . ex:Author rdfs:subClassOf ex:Person .",
                  V + "ex:a . ex:Author rdfs:subClassOf ex:Agent . ex:a a ex:Author .",
                  V + "ex:a .", V + '"x" .', V + "ex:a , ex:c . ex:a a ex:Person ."])
    differential("VALUE_TYPE CLASS on the focus", node("VALUE_TYPE", path={"steps": []}, value_kind="CLASS",
                                                       class_iri=EX + "Work"), ["", "ex:b a ex:Work ."])
    differential("VALUE_TYPE DATATYPE date (typed, string, IRI, blank, ill-typed, lang)",
                 node("VALUE_TYPE", path=path("p"), value_kind="DATATYPE", datatype="DATE"),
                 ["", V + '"2026-01-01"^^xsd:date .', V + '"x" .', V + "ex:i .", V + "[] .",
                  V + '"abc"^^xsd:date .', V + '"x"@en .'])
    differential("VALUE_TYPE DATATYPE string (plain, xsd:string, lang, integer)",
                 node("VALUE_TYPE", path=path("p"), value_kind="DATATYPE", datatype="STRING"),
                 [V + '"x" .', V + '"x"^^xsd:string .', V + '"x"@en .', V + "1 ."])
    differential("VALUE_TYPE DATATYPE integer (typed, ill-typed, decimal)",
                 node("VALUE_TYPE", path=path("p"), value_kind="DATATYPE", datatype="INTEGER"),
                 [V + "12 .", V + '"1x"^^xsd:integer .', V + "1.5 ."])
    differential("VALUE_TYPE DATATYPE boolean / dateTime",
                 logical("OR", node("VALUE_TYPE", path=path("p"), value_kind="DATATYPE", datatype="BOOLEAN"),
                         node("VALUE_TYPE", path=path("p"), value_kind="DATATYPE", datatype="DATETIME")),
                 [V + "true .", V + '"2026-01-01T10:00:00"^^xsd:dateTime .', V + "1 ."])
    boolean = node("VALUE_TYPE", path=path("p"), value_kind="DATATYPE", datatype="BOOLEAN")
    weird = V + '"maybe"^^xsd:boolean .'
    observed = (conforms(generate_core_artifact(plan(boolean), NS, "R1"), weird), conforms(sparql_artifact(boolean), weird))
    check("documented rdflib limit: an ill-typed boolean is parsed as \"false\" (only an ill_typed flag remains), "
          f"so pySHACL rejects it and no SPARQL query can: {observed}", observed == (False, True))
    differential("VALUE_IN (member, outsider, none, mixed, typed string)",
                 node("VALUE_IN", path=path("p"), values=[lit("draft", "STRING"), lit("published", "STRING")]),
                 ["", V + '"draft" .', V + '"final" .', V + '"draft" , "final" .', V + '"draft"^^xsd:string .'])
    differential("STRING_FORM pattern with anchors and a character class + lengths",
                 node("STRING_FORM", path=path("p"), pattern="^[A-Z]{3}$", min_length=2, max_length=4),
                 [V + '"ABC" .', V + '"AB" .', V + '"abc" .', V + "ex:ABC .", V + "123 .", V + "[] ."])
    differential("STRING_FORM literal pattern (unanchored) and lengths alone",
                 logical("AND", node("STRING_FORM", path=path("p"), pattern="ERA"),
                         node("STRING_FORM", path=path("q"), min_length=3)),
                 [V + '"xERAy" .', V + '"era" .', 'ex:b ex:q "ab" .', 'ex:b ex:q "abc" .'])
    differential("STRING_FORM escapes (dot, digit class, quote, backslash)",
                 node("STRING_FORM", path=path("p"), pattern='^a\\.\\d"\\\\$'),
                 [V + '"a.1\\"\\\\" .', V + '"ax1\\"\\\\" .'])
    for operator in (">", ">=", "<", "<="):
        differential(f"literal range {operator} 18 (int, decimal, string, IRI, none, several)",
                     compare(path("p"), operator, lit("18")),
                     ["", V + "18 .", V + "17 .", V + "19 .", V + "18.5 .", V + '"abc" .', V + "ex:i .", V + "17 , 19 ."])
    date_value = V + '"2026-01-01"^^xsd:date .'
    observed = {op: (conforms(generate_core_artifact(plan(compare(path("p"), op, lit("18"))), NS, "R1"), date_value),
                     conforms(sparql_artifact(compare(path("p"), op, lit("18"))), date_value)) for op in ("<", ">")}
    check("documented pySHACL divergence: a date against an integer bound. SPARQL (as SHACL specifies: "
          f"incomparable -> violation) violates both ways; pySHACL Core orders the types: {observed}",
          observed == {"<": (True, False), ">": (False, False)})
    differential("literal range >= date (date, dateTime, string)", compare(path("p"), ">=", lit("2026-01-01", "DATE")),
                 [V + '"2026-02-01"^^xsd:date .', V + '"2025-02-01"^^xsd:date .',
                  V + '"2026-02-01T00:00:00"^^xsd:dateTime .', V + '"x" .'])
    differential("= literal", compare(path("p"), "=", lit("draft", "STRING")),
                 ["", V + '"draft" .', V + '"final" .', V + '"draft" , "final" .', V + '"draft"^^xsd:string .'])
    differential("!= literal", compare(path("p"), "!=", lit("draft", "STRING")),
                 ["", V + '"draft" .', V + '"final" .', V + '"draft" , "final" .', V + '"final" , "x" .'])
    differential("= literal on an integer (1 vs 01 as written)", compare(path("p"), "=", lit("1")),
                 [V + "1 .", V + "01 .", V + "1.0 ."])

    # -- differential: path comparisons Core can express -------------------------------------------
    pairs = ["", "ex:b ex:s 1 .", "ex:b ex:e 1 .", "ex:b ex:s 1 ; ex:e 2 .", "ex:b ex:s 3 ; ex:e 2 .",
             "ex:b ex:s 2 ; ex:e 2 .", "ex:b ex:s 1 , 3 ; ex:e 2 .", "ex:b ex:s 1 ; ex:e 2 , 3 .",
             'ex:b ex:s "a" ; ex:e 2 .', 'ex:b ex:s 2 ; ex:e "a" .', "ex:b ex:s ex:i ; ex:e 2 .",
             'ex:b ex:s "a" ; ex:e "b" .', "ex:b ex:s 1 ; ex:e 2.5 .",
             'ex:b ex:s "2026-01-01"^^xsd:date ; ex:e "2026-02-01"^^xsd:date .']
    for operator in ("<", "<=", ">", ">="):
        differential(f"path {operator} direct path (multi-valued, mixed types)",
                     compare(path("s"), operator, path("e")), pairs)
    differential("path != direct path = sh:disjoint", compare(path("s"), "!=", path("e")),
                 pairs + ["ex:b ex:s 1 , 2 ; ex:e 2 , 3 .", "ex:b ex:s 1 , 2 ; ex:e 1 , 2 .",
                          "ex:b ex:s 1 , 2 ; ex:e 3 , 4 ."])
    mixed = 'ex:b ex:s "2026-01-01"^^xsd:date ; ex:e "2026-02-01T00:00:00"^^xsd:dateTime .'
    observed = (conforms(generate_core_artifact(plan(compare(path("s"), "<", path("e"))), NS, "R1"), mixed),
                conforms(sparql_artifact(compare(path("s"), "<", path("e"))), mixed))
    check(f"documented pySHACL divergence: date < dateTime. SPARQL treats them as incomparable (distinct XSD "
          f"primitive types -> violation); pySHACL's sh:lessThan compares them: {observed}", observed == (True, False))
    differential("complex left < direct right (the left path is the shape's path)",
                 compare(path("loan", "s"), "<", path("e")),
                 ["", "ex:b ex:loan ex:l . ex:l ex:s 1 . ex:b ex:e 2 .", "ex:b ex:loan ex:l . ex:l ex:s 3 . ex:b ex:e 2 ."])

    # -- differential: logic, recursively -----------------------------------------------------------
    a, b, c = card("isbn", low=1), card("issn", low=1), compare(path("age"), ">=", lit("18"))
    data = ["", 'ex:b ex:isbn "1" .', 'ex:b ex:issn "2" .', 'ex:b ex:isbn "1" ; ex:issn "2" .',
            'ex:b ex:isbn "1" ; ex:age 10 .', 'ex:b ex:age 20 .', 'ex:b ex:isbn "1" ; ex:issn "2" ; ex:age 20 .']
    differential("AND", logical("AND", a, b), data)
    differential("AND of three", logical("AND", a, b, c), data)
    differential("OR", logical("OR", a, b), data)
    differential("OR of three", logical("OR", a, b, c), data)
    differential("NOT of a cardinality", logical("NOT", a), data)
    differential("NOT of a comparison (several values)", logical("NOT", c),
                 data + ["ex:b ex:age 20 , 30 .", "ex:b ex:age 10 , 30 ."])
    differential("XOR of two", logical("XOR", a, b), data)
    differential("XOR of three", logical("XOR", a, b, c), data)
    differential("nested NOT(OR(AND(a, b), c))", logical("NOT", logical("OR", logical("AND", a, b), c)), data)
    trigger = logical("AND", card("isElectronic", low=1), compare(path("isElectronic"), "=", lit("true", "BOOLEAN")))
    conditional = node("IF_THEN", condition=trigger, consequence=card("downloadURL", low=1))
    books = ["", "ex:b ex:isElectronic false .", "ex:b ex:isElectronic true .",
             'ex:b ex:isElectronic true ; ex:downloadURL "u" .']
    differential("IF_THEN (existential trigger): compiled directly vs Core's OR(NOT c, d)", conditional, books)
    check("IF_THEN: missing trigger, false trigger conform; true without URL violates; true with URL conforms",
          [conforms(sparql_artifact(conditional), d) for d in books] == [True, True, False, True])
    query = str(sparql_artifact(conditional)["graph"].value(URIRef(NS + "R1-C1-sparql"), SH.select))
    check("the SPARQL branch keeps IF_THEN (NOT EXISTS condition && EXISTS consequence), Core had OR/NOT",
          "NOT EXISTS {" in query and "&&" in query and "UNION" in query
          and plan(conditional)["core_plan"]["operator"] == "OR")

    # -- SPARQL only ---------------------------------------------------------------------------
    S, E = "ex:b ex:s", "ex:b ex:loan ex:l . ex:l ex:e"
    expect("complex right < (sequence): vacuous, all pairs, any failing pair",
           compare(path("s"), "<", path("loan", "e")),
           {"": True, f"{S} 1 .": True, f"{E} 1 .": True, f"{S} 1 . {E} 2 .": True, f"{S} 3 . {E} 2 .": False,
            f"{S} 1 , 3 . {E} 2 .": False, f"{S} 1 . {E} 2 , 3 .": True, f"{S} 2 . {E} 2 .": False})
    expect("complex right <= (sequence)", compare(path("s"), "<=", path("loan", "e")),
           {f"{S} 2 . {E} 2 .": True, f"{S} 3 . {E} 2 .": False, f"{S} 1 , 2 . {E} 2 , 3 .": True})
    expect("complex right < (inverse)", compare(path("s"), "<", path("^e")),
           {"": True, f"{S} 1 . ex:z ex:e ex:b .": False, f"{S} 1 .": True})
    expect("complex left > (cannot swap)", compare(path("loan", "e"), ">", path("s")),
           {"": True, f"{S} 1 . {E} 2 .": True, f"{S} 3 . {E} 2 .": False, f"{S} 1 . {E} 2 , 0 .": False})
    expect("complex left >= (cannot swap)", compare(path("loan", "e"), ">=", path("s")),
           {f"{S} 2 . {E} 2 .": True, f"{S} 3 . {E} 2 .": False})
    expect("path = path: empty, one side, single equal/different, same singleton, equal sets (not sh:equals)",
           compare(path("s"), "=", path("e")),
           {"": True, "ex:b ex:s 1 .": True, "ex:b ex:e 1 .": True, "ex:b ex:s 1 ; ex:e 1 .": True,
            "ex:b ex:s 1 ; ex:e 2 .": False, "ex:b ex:s ex:x ; ex:e ex:x .": True,
            "ex:b ex:s 1 , 2 ; ex:e 1 , 2 .": False, "ex:b ex:s ex:x ; ex:e ex:y .": False})
    expect("path = path is term equality: 1 vs 1.0 differ", compare(path("s"), "=", path("e")),
           {"ex:b ex:s 1 ; ex:e 1.0 .": False})
    expect("complex path != path (inverse right): disjointness over all pairs",
           compare(path("s"), "!=", path("^e")),
           {"": True, "ex:b ex:s ex:x .": True, "ex:b ex:s ex:x . ex:x ex:e ex:b .": False,
            "ex:b ex:s ex:x , ex:y . ex:z ex:e ex:b .": True, "ex:b ex:s ex:x , ex:z . ex:z ex:e ex:b .": False})
    expect("a composite with a SPARQL-only operand: OR(isbn, s = e)",
           logical("OR", card("isbn", low=1), compare(path("s"), "=", path("e"))),
           {"": True, "ex:b ex:s 1 ; ex:e 2 .": False, 'ex:b ex:isbn "1" ; ex:s 1 ; ex:e 2 .': True})
    expect("NOT of a SPARQL-only operand: NOT(s < loan/e)", logical("NOT", compare(path("s"), "<", path("loan", "e"))),
           {"": False, f"{S} 3 . {E} 2 .": True, f"{S} 1 . {E} 2 .": False})
    expect("IF_THEN with a SPARQL-only consequence",
           node("IF_THEN", condition=trigger, consequence=compare(path("s"), "<", path("loan", "e"))),
           {"": True, f"ex:b ex:isElectronic true . {S} 3 . {E} 2 .": False,
            f"ex:b ex:isElectronic false . {S} 3 . {E} 2 .": True, f"ex:b ex:isElectronic true . {S} 1 . {E} 2 .": True})

    # -- query shape, safety, determinism -------------------------------------------------------------
    check("property paths: <p>, ^<p>, <p>/<q>, <p>/^<q>, no prefixes",
          [sparql_path(path(*p)) for p in (("p",), ("^p",), ("p", "q"), ("p", "^q"))]
          == [f"<{EX}p>", f"^<{EX}p>", f"<{EX}p>/<{EX}q>", f"<{EX}p>/^<{EX}q>"])
    query = compile_query(semantic(logical("AND", card("isbn", low=1), compare(path("s"), "=", path("e")))))
    check("variables are named from the expression path, e.g. ?c_operands_0, ?l_operands_1, ?r_operands_1",
          all(v in query for v in ("?c_operands_0", "?v_operands_0", "?l_operands_1", "?r_operands_1")))
    check("the query is SELECT DISTINCT $this only, no PREFIX, no internal variable projected",
          query.startswith("SELECT DISTINCT $this\nWHERE {\n") and "PREFIX" not in query)
    expressions = [conditional, logical("XOR", a, b, c), compare(path("s"), "<", path("loan", "e")), person]
    check("deterministic: the same constraint compiles to a byte-identical query",
          all(compile_query(semantic(e)) == compile_query(semantic(e)) for e in expressions))
    check(f"every generated query parses with rdflib's SPARQL parser ({len(QUERIES)} queries)",
          all(parseQuery(str(q)) is not None for q in QUERIES))

    def forced(lines):
        original = sparql_generator.compile_violation
        sparql_generator.compile_violation = lambda *_: lines
        try:
            compile_query(semantic(card("p", low=1)))
        except CompilationFailure as failure:
            return failure.type
        finally:
            sparql_generator.compile_violation = original
        return None

    check("a forbidden form (SERVICE) is refused even if it were produced",
          forced(["SERVICE <http://x/> { $this ?p ?o }"]) == "query_compilation_error")
    check("an update keyword is refused", forced(["$this <http://example.org/lib#p> ?v . # INSERT"]) == "query_compilation_error")
    check("an IRI outside the constraint is refused", forced(["$this <http://evil.example/p> ?v ."]) == "query_compilation_error")
    check("an unparseable query is refused", forced(["FILTER("]) == "query_parse_error")
    try:
        compile_query(semantic({"kind": "AGGREGATE", "path": path("p")}))
        unsupported = None
    except CompilationFailure as failure:
        unsupported = failure.type
    check("an expression kind with no compilation -> unsupported_semantic_expression",
          unsupported == "unsupported_semantic_expression")

    # -- artifact ---------------------------------------------------------------------------------------
    p = plan(compare(path("s"), "=", path("e")))
    before = copy.deepcopy(p)
    result = generate_sparql_artifact(p, NS, "R1", "shape")
    root, constraint = URIRef(NS + "R1-C1"), URIRef(NS + "R1-C1-sparql")
    check("artifact: root NodeShape with targetClass and sh:sparql to <root>-sparql, a SPARQLConstraint with sh:select",
          set(result["graph"]) == {(root, RDF.type, SH.NodeShape), (root, SH.targetClass, URIRef(EX + "Book")),
                                   (root, SH.sparql, constraint), (constraint, RDF.type, SH.SPARQLConstraint),
                                   (constraint, SH.select, Literal(compile_query(p["sparql_plan"]["semantic_constraint"])))})
    check("the same ConstraintArtifact as Core: implementation SPARQL, the root mapped to $, the plan's reasons",
          set(result) == {"constraint_id", "implementation", "generation_mode", "graph", "root_shape_iri",
                          "shape_nodes", "planning_reasons"}
          and result["implementation"] == "SPARQL" and result["generation_mode"] == "COMPILED_SPARQL"
          and result["root_shape_iri"] == str(root)
          and result["shape_nodes"] == [{"expression_path": "$", "shape_iri": str(root), "role": "ROOT"}]
          and result["planning_reasons"] == p["planning_reasons"])
    check("the plan and its semantic constraint are not modified", p == before)
    again = generate_sparql_artifact(plan(compare(path("s"), "=", path("e"))), NS, "R1", "shape")
    check("deterministic artifact: equal root, shape nodes and triples", set(again["graph"]) == set(result["graph"])
          and again["shape_nodes"] == result["shape_nodes"])
    check("no blank node in a SPARQL artifact", not any(isinstance(n, BNode) for t in result["graph"] for n in t))
    check("pyshacl meta_shacl=True accepts the SPARQL shapes graph",
          validate(Graph(), shacl_graph=result["graph"], meta_shacl=True)[0])
    report = validate(Graph().parse(data=f"@prefix ex: <{EX}> . ex:b a ex:Book ; ex:s 1 ; ex:e 2 .", format="turtle"),
                      shacl_graph=result["graph"])[1]
    by_iri = {n["shape_iri"]: n for n in result["shape_nodes"]}
    sources = {str(o) for o in report.objects(None, SH.sourceShape)}
    components = {o for o in report.objects(None, SH.sourceConstraintComponent)}
    constraints = {o for o in report.objects(None, SH.sourceConstraint)}
    check("pySHACL reports a SPARQL violation with sourceShape = the root (-> $) and sourceConstraint = the "
          "SPARQL node, component sh:SPARQLConstraintComponent",
          sources == {str(root)} and by_iri[str(root)]["expression_path"] == "$"
          and constraints == {constraint} and components == {SH.SPARQLConstraintComponent})
    this_query = str(result["graph"].value(constraint, SH.select))
    variant = Graph()
    for t in result["graph"]:
        variant.add(t if t[1] != SH.select else (t[0], t[1], Literal(this_query.replace("$this", "?this"))))
    data_graphs = ["", "ex:b ex:s 1 ; ex:e 1 .", "ex:b ex:s 1 ; ex:e 2 ."]
    check("pySHACL pre-binds $this; ?this behaves the same (we write the SHACL-canonical $this)",
          [conforms(result, d) for d in data_graphs] == [conforms({"graph": variant}, d) for d in data_graphs]
          == [True, True, False])

    # -- the agent ---------------------------------------------------------------------------------------
    request = GenerationRequest(constraint="r", ontology="o", constraint_number="R1",
                                options={"generation": {"shape_namespace": NS, "shape_prefix": "shape"}})
    core_plan, sparql_a, sparql_b = (plan(card("p", low=1), constraint_id="C1"),
                                     plan(compare(path("s"), "=", path("e")), constraint_id="C2"),
                                     plan(compare(path("s"), "<", path("loan", "e")), constraint_id="C4"))
    results = [{"constraint_id": "C1", "status": "PLANNED", "plan": core_plan, "skip_reason": None},
               {"constraint_id": "C2", "status": "PLANNED", "plan": sparql_a, "skip_reason": None},
               {"constraint_id": "C3", "status": "SKIPPED", "plan": None, "skip_reason": "upstream_unresolved"},
               {"constraint_id": "C4", "status": "PLANNED", "plan": sparql_b, "skip_reason": None}]
    update = SparqlGeneratorAgent()({"request": request, "constraint_plans": results})
    check("the agent compiles SPARQL plans only, in order; CORE and SKIPPED are left alone",
          set(update) == {"sparql_artifacts"} and [a["constraint_id"] for a in update["sparql_artifacts"]] == ["C2", "C4"])
    check("no SPARQL plan -> no artifact",
          SparqlGeneratorAgent()({"request": request, "constraint_plans": results[:1]}) == {"sparql_artifacts": []})
    check("missing input / namespace -> operational errors",
          SparqlGeneratorAgent()({"request": request})["sparql_generation_error"]["type"] == "missing_input"
          and SparqlGeneratorAgent()({"request": GenerationRequest(constraint="r", ontology="o"),
                                      "constraint_plans": results})["sparql_generation_error"]["type"]
          == "missing_shape_namespace")
    broken = copy.deepcopy(sparql_b)
    broken["sparql_plan"]["semantic_constraint"]["expression"] = {"kind": "AGGREGATE", "path": path("p")}
    update = SparqlGeneratorAgent()({"request": request, "constraint_plans": results[:2] + [
        {"constraint_id": "C4", "status": "PLANNED", "plan": broken, "skip_reason": None}]})
    check("an uncompilable expression -> error, and no partial artifacts",
          update["sparql_artifacts"] == [] and update["sparql_generation_error"]["type"] == "unsupported_semantic_expression")
    try:
        generate_sparql_artifact(core_plan, NS, "R1")
        refused = None
    except CompilationFailure as failure:
        refused = failure.type
    check("a CORE plan given to the SPARQL compiler -> invalid_sparql_plan", refused == "invalid_sparql_plan")

    # -- what the generator does not touch -------------------------------------------------------------
    source = open(sparql_generator.__file__).read()
    tree = ast.parse(source)
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    check("no model, prompt, inference, ontology, term matching, context or registry",
          not any((m == "text2shacl.inference" or m.startswith((*SEMANTIC_ROOT_MODULES, "text2shacl.inference.providers", "text2shacl.inference.context", "text2shacl.inference.models", "text2shacl.inference.policy", "text2shacl.inference.rate_limit", "text2shacl.ontology", "text2shacl.ontology.retrieval.", "text2shacl.shacl.constraint_registry",
                                "text2shacl.inference.prompts")) or (m in ('text2shacl.understanding.context.node', 'text2shacl.understanding.context.expansion')))
                  for m in imported) and "invoke(" not in source and "PROMPT" not in source)
    check("no message or severity is written", "SH.message" not in source and "SH.severity" not in source)
    values_and_required_value()
    check(f"differential oracle: {DIFFERENTIAL['expressions']} meanings, {DIFFERENTIAL['cases']} data graphs",
          DIFFERENTIAL["expressions"] >= 40 and DIFFERENTIAL["cases"] >= 200)

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
