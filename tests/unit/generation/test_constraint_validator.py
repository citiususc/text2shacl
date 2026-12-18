"""ConstraintValidatorAgent: five layers of checks on compiled (and future synthesized) artifacts.

Valid artifacts of every IR family must pass, each manipulation must be caught
by the layer it belongs to, the semantic cases come from the IR alone, and the
known engine divergences are an explicit list. No model, no ontology.

    python tests/unit/generation/test_constraint_validator.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import SEMANTIC_ROOT_MODULES
import ast

import copy
import inspect
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from rdflib import OWL, RDF, RDFS, SH, XSD, BNode, Graph, Literal, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402

import text2shacl.generation.validation.validator as constraint_validator  # noqa: E402
import text2shacl.generation.sparql.generator as sparql_generator  # noqa: E402
import text2shacl.semantic_ir.semantics as semantic_validation  # noqa: E402
from text2shacl.generation.critic.validation import is_approved
from text2shacl.generation.artifact_lineage import artifact_digest  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.workflows import Agent, GenerationRequest  # noqa: E402
from text2shacl.generation.validation.validator import ConstraintValidatorAgent  # noqa: E402
from text2shacl.generation.sparql.inspection import inspect_sparql_query  # noqa: E402
from text2shacl.generation.planning.planner import plan_constraint  # noqa: E402
from text2shacl.generation.validation.validator import validate_artifact  # noqa: E402
from text2shacl.generation.core_generator import generate_core_artifact  # noqa: E402
from text2shacl.generation.sparql.generator import generate_sparql_artifact  # noqa: E402
from text2shacl.understanding.grounding.registry_classification import classify  # noqa: E402
from text2shacl.semantic_ir.semantics import (  # noqa: E402
    KNOWN_ENGINE_DIVERGENCES,
    MAX_CASES,
    generate_semantic_cases,
    holds,
    known_divergence,
)
from text2shacl.workflows.state import (  # noqa: E402
    GENERATION_MODES,
    VALIDATION_LAYERS,
)

logging.getLogger("rdflib").setLevel(logging.ERROR)  # ill-typed literals in the cases are intended
CHECKS = []
EX = "http://example.org/lib#"
BOOK_TARGET = {"kind": "CLASS", "iri": EX + "Book"}
NS = "http://example.org/shapes/"
ROOT = NS + "R1-C1"
REGISTRY = default_constraint_registry()
CASE_COUNTS = []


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


def dtype(datatype, *steps):
    return node("VALUE_TYPE", path=path(*(steps or ("p",))), value_kind="DATATYPE", datatype=datatype)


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


def build(expression, preference="AUTO", constraint_id="C1"):
    """(semantic constraint, plan, compiled artifact)."""
    sc = semantic(expression, constraint_id)
    plan = plan_constraint(sc, classify(sc, REGISTRY), REGISTRY, {"implementation_preference": preference})
    generate = generate_core_artifact if plan["implementation"] == "CORE" else generate_sparql_artifact
    return sc, plan, generate(plan, NS, "R1")


def verdict(artifact, plan, sc, **options):
    result = validate_artifact(artifact, plan, sc, shape_namespace=NS, requirement="R1", **options)
    return result


def clone(artifact, graph=None, **fields):
    copied = Graph()
    copied += artifact["graph"] if graph is None else graph
    return {**copy.deepcopy({k: v for k, v in artifact.items() if k != "graph"}), "graph": copied, **fields}


def edited(artifact, remove=(), add=(), **fields):
    result = clone(artifact, **fields)
    for triple in remove:
        result["graph"].remove(triple)
    for triple in add:
        result["graph"].add(triple)
    return result


def query_of(artifact):
    return str(artifact["graph"].value(URIRef(artifact["root_shape_iri"] + "-sparql"), SH.select))


def with_query(artifact, query, **fields):
    node_iri = URIRef(artifact["root_shape_iri"] + "-sparql")
    return edited(artifact, remove=[(node_iri, SH.select, None)], add=[(node_iri, SH.select, Literal(query))],
                  **fields)


def synthesized(artifact, mode="SYNTHESIZED_FROM_REQUIREMENT", query=None):
    """A future synthesizer's artifact: the compiled one, relabelled (and maybe rewritten)."""
    return with_query(artifact, query, generation_mode=mode) if query else clone(artifact, generation_mode=mode)


def synthesis_plan(plan):
    """The plan a synthesized artifact comes from: the same meaning, selected for synthesis."""
    plan = copy.deepcopy(plan)
    plan["selection"] = "UNSUPPORTED_SELECTION"
    return plan


def failed(result):
    return {(c["layer"], c["code"]) for c in result["checks"] if c["status"] == "FAIL"}


def warned(result):
    return {(c["layer"], c["code"]) for c in result["checks"] if c["status"] == "WARNING"}


def statuses(result, layer):
    return {c["status"] for c in result["checks"] if c["layer"] == layer}


PERSON = node("VALUE_TYPE", path=path("p"), value_kind="CLASS", class_iri=EX + "Person")
TRIGGER = logical("AND", card("isElectronic", low=1), compare(path("isElectronic"), "=", lit("true", "BOOLEAN")))
CONDITIONAL = node("IF_THEN", condition=TRIGGER, consequence=card("downloadURL", low=1))
FAMILIES = {
    "CARDINALITY min": card("p", low=1), "CARDINALITY exact": card("p", low=2, high=2),
    "CARDINALITY max 0 (inverse)": card("^p", high=0), "CARDINALITY on a sequence": card("p", "q", low=1),
    "CLASS": PERSON,
    "CLASS on the focus": node("VALUE_TYPE", path={"steps": []}, value_kind="CLASS", class_iri=EX + "Work"),
    **{f"DATATYPE {d}": dtype(d) for d in ("STRING", "INTEGER", "DECIMAL", "BOOLEAN", "DATE", "DATETIME")},
    "VALUE_IN strings": node("VALUE_IN", path=path("p"), values=[lit("draft", "STRING"), lit("published", "STRING")]),
    "VALUE_IN integers": node("VALUE_IN", path=path("p"), values=[lit("1"), lit("2")]),
    "STRING_FORM pattern + lengths": node("STRING_FORM", path=path("p"), pattern="^[A-Z]{3}$", min_length=2,
                                          max_length=4),
    "STRING_FORM lengths only": node("STRING_FORM", path=path("p"), min_length=2, max_length=4),
    "STRING_FORM pattern with escapes": node("STRING_FORM", path=path("p"), pattern="^[A-Z]{2}-\\d{4}$"),
    **{f"literal {o} 18": compare(path("p"), o, lit("18")) for o in (">", ">=", "<", "<=")},
    "literal >= date": compare(path("p"), ">=", lit("2026-01-01", "DATE")),
    "literal < dateTime": compare(path("p"), "<", lit("2026-01-01T10:00:00", "DATETIME")),
    "literal <= string": compare(path("p"), "<=", lit("m", "STRING")),
    "literal = string": compare(path("p"), "=", lit("draft", "STRING")),
    "literal != string": compare(path("p"), "!=", lit("draft", "STRING")),
    "literal = integer": compare(path("p"), "=", lit("1")),
    **{f"path {o} path": compare(path("s"), o, path("e")) for o in ("<", "<=", ">", ">=", "!=", "=")},
    "path < sequence": compare(path("s"), "<", path("loan", "e")),
    "path != inverse": compare(path("s"), "!=", path("^e")),
    "sequence < path": compare(path("loan", "s"), "<", path("e")),
    "AND": logical("AND", card("isbn", low=1), card("issn", low=1)),
    "OR of three": logical("OR", card("isbn", low=1), card("issn", low=1), compare(path("age"), ">=", lit("18"))),
    "XOR of three": logical("XOR", card("isbn", low=1), card("issn", low=1), compare(path("age"), ">=", lit("18"))),
    "NOT": logical("NOT", compare(path("age"), ">=", lit("18"))),
    "IF_THEN (existential trigger)": CONDITIONAL,
    "nested NOT(OR(AND(a, b), c))": logical("NOT", logical("OR", logical("AND", card("isbn", low=1),
                                                                         card("issn", low=1)),
                                                           compare(path("age"), ">=", lit("18")))),
}
ALLOWED_WARNINGS = {("SEMANTIC_BEHAVIOR", "known_engine_divergence"), ("SEMANTIC_BEHAVIOR", "witness_unsupported_pattern")}


FICTION, POETRY = {"iri": EX + "Fiction"}, {"iri": EX + "Poetry"}


def required(value, *steps):
    return node("REQUIRED_VALUE", path=path(*(steps or ("p",))), value=value)


def value_in(*values, steps=("p",)):
    return node("VALUE_IN", path=path(*steps), values=list(values))


# REQUIRED_VALUE and IRI values, compiled to Core and SPARQL and checked end to end.
VALUE_FAMILIES = {
    "REQUIRED_VALUE IRI": required(FICTION),
    "REQUIRED_VALUE string": required(lit("draft", "STRING")),
    "REQUIRED_VALUE integer": required(lit("1")),
    "REQUIRED_VALUE IRI, inverse path": required(FICTION, "^p"),
    "REQUIRED_VALUE IRI, sequence path": required(FICTION, "p", "q"),
    "VALUE_IN IRIs": value_in(FICTION, POETRY),
    "VALUE_IN mixed": value_in(FICTION, lit("draft", "STRING")),
    "NOT REQUIRED_VALUE": logical("NOT", required(FICTION)),
    "IF_THEN REQUIRED_VALUE": node("IF_THEN", condition=card("isbn", low=1), consequence=required(FICTION)),
    "OR(REQUIRED_VALUE, REQUIRED_VALUE)": logical("OR", required(FICTION), required(POETRY)),
}


def values_and_required_value():
    """B: the meaning of REQUIRED_VALUE and of IRI values, as the oracle and the cases see it."""
    p, focus = URIRef(EX + "p"), URIRef("urn:f")
    fiction, other_iri = URIRef(EX + "Fiction"), URIRef(EX + "Other")
    draft, other_literal = Literal("draft"), Literal("final")

    def graph(*values):
        g = Graph()
        for value in values:
            g.add((focus, p, value))
        return g

    for label, value, term, other in (("literal", lit("draft", "STRING"), draft, other_literal),
                                      ("IRI", FICTION, fiction, other_iri)):
        observed = {situation: holds(required(value), graph(*values), focus)
                    for situation, values in (("no value", ()), ("the required value", (term,)),
                                              ("another value", (other,)),
                                              ("the required value and another", (term, other)))}
        check(f"oracle, REQUIRED_VALUE {label}: {observed}",
              observed == {"no value": False, "the required value": True, "another value": False,
                           "the required value and another": True})
    check("oracle, REQUIRED_VALUE is sameTerm: an IRI is not its string, 'draft'^^xsd:string is not 'draft'",
          not holds(required(FICTION), graph(Literal(EX + "Fiction")), focus)
          and not holds(required(lit("draft", "STRING")), graph(Literal("draft", datatype=XSD.string)), focus))
    check("oracle, COMPARISON '=' sin valores -> se cumple; REQUIRED_VALUE sin valores -> NO se cumple",
          holds(compare(path("p"), "=", lit("draft", "STRING")), graph(), focus)
          and not holds(required(lit("draft", "STRING")), graph(), focus))
    check("oracle, the two differ the other way too: '=' fails on {draft, final}, REQUIRED_VALUE holds",
          not holds(compare(path("p"), "=", lit("draft", "STRING")), graph(draft, other_literal), focus)
          and holds(required(lit("draft", "STRING")), graph(draft, other_literal), focus))
    iris, mixed = value_in(FICTION, POETRY), value_in(FICTION, lit("draft", "STRING"))
    check("oracle, VALUE_IN with IRIs: no value holds (vacuous), members hold, another IRI or the IRI's string fails",
          holds(iris, graph(), focus) and holds(iris, graph(fiction, URIRef(EX + "Poetry")), focus)
          and not holds(iris, graph(fiction, other_iri), focus) and not holds(iris, graph(Literal(EX + "Fiction")), focus))
    check("oracle, VALUE_IN mixed: an IRI member and a literal member both count, nothing else does",
          holds(mixed, graph(fiction, draft), focus) and holds(mixed, graph(), focus)
          and not holds(mixed, graph(draft, other_literal), focus) and not holds(mixed, graph(other_iri), focus))

    def described(expression):
        result = generate_semantic_cases(semantic(expression), BOOK_TARGET)["cases"]
        CASE_COUNTS.append(len(result))
        return {c["description"]: c["expected_conforms"] for c in result}

    check("cases, REQUIRED_VALUE IRI: no value, the value, another, both, the IRI as a string",
          described(required(FICTION)) == {
              "no value": False, "the required value": True, "another value": False,
              "the required value and another value": True, "the IRI written as a string": False})
    check("cases, REQUIRED_VALUE literal: the four situations, another term for it, an IRI",
          described(required(lit("draft", "STRING"))) == {
              "no value": False, "the required value": True, "another value": False,
              "the required value and another value": True, "another term for it": False, "an IRI": False})
    inverse = generate_semantic_cases(semantic(required(FICTION, "^p")), BOOK_TARGET)["cases"]
    check("cases, REQUIRED_VALUE IRI on an inverse path: the IRI is put as the subject, so it can be required",
          any(c["expected_conforms"] for c in inverse)
          and any((fiction, p, c["focus_node"]) in c["data_graph"] for c in inverse))
    check("cases, VALUE_IN with IRI members only: the outsider is an IRI, no literal variant",
          described(iris) == {"no value": True, "a member": True, "every member": True, "a non-member": False,
                              "a member and a non-member": False, "an IRI": False,
                              "an IRI member and another IRI": False, "an IRI member written as a string": False})
    check("cases, VALUE_IN mixed: literal rows from its literal member, IRI rows from its IRI member",
          described(mixed) == {"no value": True, "a member": True, "every member": True, "a non-member": False,
                               "a member and a non-member": False, "another term for a member": False,
                               "an IRI": False, "an IRI member and another IRI": False,
                               "an IRI member written as a string": False})

    unexpected, verified = [], []
    for label, expression in VALUE_FAMILIES.items():
        for preference in ("AUTO", "PREFER_SPARQL"):
            sc_f, plan_f, artifact = build(expression, preference)
            result = verdict(artifact, plan_f, sc_f)
            if result["status"] == "INVALID" or warned(result) - ALLOWED_WARNINGS:
                unexpected.append((label, plan_f["implementation"], sorted(failed(result) | warned(result))))
            verified.append((plan_f["implementation"], result["assurance"]))
    check(f"REQUIRED_VALUE and IRI values, Core (AUTO) and SPARQL compiled, all VALID and COMPILED_FROM_IR "
          f"against pySHACL ({unexpected or 'no problem'})",
          not unexpected and verified == [("CORE", "COMPILED_FROM_IR"), ("SPARQL", "COMPILED_FROM_IR")]
          * len(VALUE_FAMILIES))
    sc_m, plan_m, art_m = build(required(FICTION), "PREFER_SPARQL")
    rewritten = query_of(art_m).replace("FILTER NOT EXISTS", "FILTER EXISTS")
    result = verdict(with_query(art_m, rewritten), plan_m, sc_m)
    check("a compiled REQUIRED_VALUE inversion fails exact regeneration and cannot gain approval",
          result["status"] == "INVALID" and not is_approved(result))
    sc_m, plan_m, art_m = build(compare(path("p"), "=", lit("draft", "STRING")))
    core_as_required = build(required(lit("draft", "STRING")))[2]
    result = verdict(clone(core_as_required, root_shape_iri=art_m["root_shape_iri"]), plan_m, sc_m)
    check("a REQUIRED_VALUE artifact standing in for COMPARISON '=' is rejected (the meanings differ)",
          result["status"] == "INVALID")


def main():
    check("ConstraintValidatorAgent is an Agent named constraint_validator, built without a model",
          isinstance(ConstraintValidatorAgent(), Agent) and ConstraintValidatorAgent.name == "constraint_validator")

    # -- GenerationMode ----------------------------------------------------------------------------------
    sc, core_plan, core = build(card("p", low=1))
    _, sparql_plan, sparql = build(card("p", low=1), "PREFER_SPARQL")
    check("four generation modes, compiled and synthesized",
          GENERATION_MODES == ("COMPILED_CORE", "COMPILED_SPARQL", "SYNTHESIZED_FROM_REQUIREMENT"))
    check("CoreGenerator -> COMPILED_CORE, SparqlGenerator -> COMPILED_SPARQL; implementation kept apart",
          (core["generation_mode"], core["implementation"]) == ("COMPILED_CORE", "CORE")
          and (sparql["generation_mode"], sparql["implementation"]) == ("COMPILED_SPARQL", "SPARQL"))

    # -- valid artifacts -----------------------------------------------------------------------------------
    result = verdict(core, core_plan, sc)
    check("a compiled Core artifact: VALID, COMPILED_FROM_IR, no issue",
          (result["status"], result["assurance"], result["issues"]) == ("VALID", "COMPILED_FROM_IR", []))
    check("the result is the documented IR: id, status, assurance, implementation, mode, reason, checks, issues, cases, "
          "and the exact artifact it judged",
          set(result) == {"constraint_id", "status", "assurance", "implementation", "generation_mode", "reason",
                          "checks", "issues", "artifact_query_sha256", "artifact_digest"}
          and result["artifact_digest"] == artifact_digest(core)
          and all(set(c) == {"layer", "code", "status", "detail"} for c in result["checks"]))
    check("every one of the five layers reports at least one check",
          {c["layer"] for c in result["checks"]} == set(VALIDATION_LAYERS) and len(VALIDATION_LAYERS) == 5)
    result = verdict(sparql, sparql_plan, sc)
    check("a compiled SPARQL artifact: VALID, COMPILED_FROM_IR",
          (result["status"], result["assurance"]) == ("VALID", "COMPILED_FROM_IR"))
    verified = {"CORE": 0, "SPARQL": 0}
    unexpected = []
    for label, expression in FAMILIES.items():
        for preference in ("AUTO", "PREFER_SPARQL"):
            sc_f, plan_f, artifact = build(expression, preference)
            if preference == "AUTO" and plan_f["implementation"] == "SPARQL":
                continue  # SPARQL-only meanings: covered by PREFER_SPARQL
            result = verdict(artifact, plan_f, sc_f)
            if result["status"] == "INVALID" or warned(result) - ALLOWED_WARNINGS:
                unexpected.append((label, plan_f["implementation"], sorted(failed(result) | warned(result))))
            verified[plan_f["implementation"]] += result["assurance"] == "COMPILED_FROM_IR"
    check(f"every family, Core and SPARQL, compiled: never INVALID, only divergence/oracle warnings "
          f"({unexpected or 'none'})", not unexpected)
    check(f"COMPILED_FROM_IR: {verified['CORE']} Core and {verified['SPARQL']} SPARQL artifacts",
          verified["CORE"] >= 30 and verified["SPARQL"] >= 40)
    for label in ("IF_THEN (existential trigger)", "nested NOT(OR(AND(a, b), c))", "XOR of three"):
        results = [verdict(a, p, s)["assurance"] for s, p, a in (build(FAMILIES[label]),
                                                                 build(FAMILIES[label], "PREFER_SPARQL"))]
        check(f"{label}: Core and SPARQL both COMPILED_FROM_IR", results == ["COMPILED_FROM_IR"] * 2)

    # -- layer 1: RDF structure -------------------------------------------------------------------------------
    prop = URIRef(ROOT + "-prop")
    result = verdict(clone(core, graph=Graph()), core_plan, sc)
    check("empty graph -> INVALID non_empty_graph; the other layers do not run",
          result["status"] == "INVALID" and failed(result) == {("RDF_STRUCTURE", "non_empty_graph")}
          and all(statuses(result, layer) == {"NOT_APPLICABLE"} for layer in VALIDATION_LAYERS[1:])
          and result["assurance"] is None)
    check("the root shape absent -> root_in_graph",
          ("RDF_STRUCTURE", "root_in_graph") in failed(verdict(clone(core, root_shape_iri=NS + "R1-C9"), core_plan, sc)))
    check("the root not a sh:NodeShape -> root_is_node_shape",
          ("RDF_STRUCTURE", "root_is_node_shape") in failed(verdict(
              edited(core, remove=[(URIRef(ROOT), RDF.type, SH.NodeShape)]), core_plan, sc)))
    check("a second target -> single_target",
          ("RDF_STRUCTURE", "single_target") in failed(verdict(
              edited(core, add=[(URIRef(ROOT), SH.targetSubjectsOf, URIRef(EX + "p"))]), core_plan, sc)))
    check("a blank node outside any property path -> blank_nodes_in_paths",
          ("RDF_STRUCTURE", "blank_nodes_in_paths") in failed(verdict(
              edited(core, add=[(prop, RDFS.comment, BNode())]), core_plan, sc)))
    sc_seq, plan_seq, seq = build(card("p", "^q", low=1))
    blank = [c["detail"] for c in verdict(seq, plan_seq, sc_seq)["checks"] if c["code"] == "blank_nodes_in_paths"]
    check(f"a sequence with an inverse step: its path blank nodes are allowed ({blank})",
          blank and blank[0].startswith("3 blank nodes"))
    _, _, seq_sparql = build(card("p", "^q", low=1), "PREFER_SPARQL")
    check("a compiled SPARQL artifact has no blank node at all",
          not any(isinstance(t, BNode) for triple in seq_sparql["graph"] for t in triple))
    check("a shape unreachable from the root -> subjects_reachable",
          ("RDF_STRUCTURE", "subjects_reachable") in failed(verdict(
              edited(core, add=[(URIRef(ROOT + "-orphan"), RDF.type, SH.NodeShape)]), core_plan, sc)))
    check("the Turtle round trip is checked", any(c["code"] == "turtle_roundtrip" and c["status"] == "PASS"
                                                  for c in verdict(core, core_plan, sc)["checks"]))

    # -- layer 2: SHACL meta and SPARQL safety --------------------------------------------------------------------
    result = verdict(edited(core, remove=[(prop, SH.minCount, None)], add=[(prop, SH.minCount, Literal("x"))]),
                     core_plan, sc)
    check("sh:minCount \"x\" -> SHACL-SHACL violation (a FAIL, not an operational error)",
          ("SHACL_META", "meta_shacl") in failed(result) and result["status"] == "INVALID")
    check("a Core artifact holding sh:sparql -> no_sparql_constraint",
          ("SHACL_META", "no_sparql_constraint") in failed(verdict(edited(core, add=[
              (URIRef(ROOT), SH.sparql, URIRef(ROOT + "-sparql")),
              (URIRef(ROOT + "-sparql"), SH.select, Literal("SELECT $this WHERE {}"))]), core_plan, sc)))
    query = query_of(sparql)
    service = synthesized(sparql, query=query.replace("WHERE {", f"WHERE {{\n  SERVICE <{EX}p> {{ }}", 1))
    result = verdict(service, sparql_plan, sc)
    check("SERVICE in the query -> sparql_forbidden_forms, a SAFETY_VIOLATION; the query is never run",
          ("SHACL_META", "sparql_forbidden_forms") in failed(result)
          and any(i["code"] == "sparql_forbidden_forms" and i["category"] == "SAFETY_VIOLATION" for i in result["issues"])
          and statuses(result, "SEMANTIC_BEHAVIOR") == set())
    check("forbidden words inside a string or an IRI are not forms",
          inspect_sparql_query(f'SELECT $this WHERE {{ $this <{EX}DELETE> ?v . FILTER(?v = "SERVICE GRAPH") }}')
          ["forbidden"] == [])
    check("an unparseable query -> sparql_parse",
          ("SHACL_META", "sparql_parse") in failed(verdict(synthesized(sparql, query=query + "}"), synthesis_plan(sparql_plan), sc)))
    check("a query not projecting $this -> sparql_select_form",
          ("SHACL_META", "sparql_select_form") in failed(verdict(
              synthesized(sparql, query=query.replace("SELECT DISTINCT $this", "SELECT ?c_root")), sparql_plan, sc)))
    check("two sh:select -> sparql_constraint_form",
          ("SHACL_META", "sparql_constraint_form") in failed(verdict(edited(sparql, add=[
              (URIRef(ROOT + "-sparql"), SH.select, Literal("SELECT $this WHERE { }"))]), sparql_plan, sc)))
    check("one safety inspection: the SPARQL generator and the validator call the same function, no local regex",
          sparql_generator.inspect_sparql_query is inspect_sparql_query
          is constraint_validator.inspect_sparql_query
          and not any(word in open(module.__file__).read() for word in ("SERVICE", "INSERT")
                      for module in (sparql_generator, constraint_validator)))
    check("the inspection reads IRIs hidden behind rdflib's default prefixes (schema:, owl:)",
          {"https://schema.org/name", str(OWL.sameAs)}
          <= set(inspect_sparql_query("SELECT $this WHERE { $this schema:name ?n ; owl:sameAs ?s }")["iris"]))

    # -- layer 3: plan consistency ----------------------------------------------------------------------------------
    result = verdict(edited(core, remove=[(prop, SH.minCount, None)]), core_plan, sc)
    check("minCount removed -> compiled_artifact_mismatch, an IMPLEMENTATION_BUG",
          {("PLAN_CONSISTENCY", "compiled_artifact_mismatch")}
          <= failed(result) and all(i["category"] in ("IMPLEMENTATION_BUG", "SEMANTIC_MISMATCH")
                                    for i in result["issues"]))
    sc_dt, plan_dt, core_dt = build(dtype("STRING"))
    dt_prop = URIRef(ROOT + "-prop")
    result = verdict(edited(core_dt, remove=[(dt_prop, SH.datatype, XSD.string)],
                            add=[(dt_prop, SH.datatype, XSD.integer)]), plan_dt, sc_dt)
    check("datatype changed -> regeneration mismatch, but no IRI problem (xsd:integer is vocabulary)",
          {("PLAN_CONSISTENCY", "compiled_artifact_mismatch")}
          <= failed(result) and not any(layer == "IRI_SAFETY" for layer, _ in failed(result)))
    result = verdict(edited(core, remove=[(prop, SH.path, URIRef(EX + "p"))], add=[(prop, SH.path, URIRef(EX + "other"))]),
                     core_plan, sc)
    check("property changed -> mismatch and unauthorized_iri",
          {("PLAN_CONSISTENCY", "compiled_artifact_mismatch"), ("IRI_SAFETY", "unauthorized_iri")} <= failed(result))
    sc_r, plan_r, sparql_r = build(compare(path("p"), ">=", lit("18")), "PREFER_SPARQL")
    result = verdict(with_query(sparql_r, query_of(sparql_r).replace("?v_root >= ", "?v_root > ")), plan_r, sc_r)
    check("SPARQL operator changed (>= -> >) -> query regeneration mismatch",
          {("PLAN_CONSISTENCY", "compiled_artifact_mismatch")}
          <= failed(result))
    result = verdict(with_query(sparql_r, query_of(sparql_r).replace("\n", "\n ")), plan_r, sc_r)
    check("the same query re-indented -> mismatch (byte-identical required), the semantics still agree",
          failed(result) == {("PLAN_CONSISTENCY", "compiled_artifact_mismatch")}
          and "query" in next(c["detail"] for c in result["checks"] if c["code"] == "compiled_artifact_mismatch"))
    sc_l, plan_l, core_l = build(FAMILIES["AND"])
    nodes = copy.deepcopy(core_l["shape_nodes"])
    nodes[1]["expression_path"] = "$.operands[1]"
    check("shape_nodes changed -> compiled_artifact_mismatch",
          ("PLAN_CONSISTENCY", "compiled_artifact_mismatch") in failed(verdict(clone(core_l, shape_nodes=nodes),
                                                                               plan_l, sc_l)))
    check("planning_reasons changed -> compiled_artifact_mismatch",
          ("PLAN_CONSISTENCY", "compiled_artifact_mismatch") in failed(verdict(clone(core, planning_reasons=[]),
                                                                               core_plan, sc)))
    result = verdict(clone(core, generation_mode="COMPILED_SPARQL"), core_plan, sc)
    check("CORE + COMPILED_SPARQL -> generation_mode_consistent",
          ("PLAN_CONSISTENCY", "generation_mode_consistent") in failed(result))
    check("implementation relabelled SPARQL on a Core plan -> implementation_matches_plan",
          ("PLAN_CONSISTENCY", "implementation_matches_plan") in failed(verdict(clone(core, implementation="SPARQL"),
                                                                                core_plan, sc)))
    result = verdict(edited(core, remove=[(URIRef(ROOT), SH.targetClass, None)],
                            add=[(URIRef(ROOT), SH.targetClass, URIRef(EX + "Person"))]), core_plan, sc)
    check("another target class -> target_matches_plan (and an unauthorized IRI)",
          {("PLAN_CONSISTENCY", "target_matches_plan"), ("IRI_SAFETY", "unauthorized_iri")} <= failed(result))
    tampered = copy.deepcopy(sparql_plan)
    tampered["sparql_plan"]["semantic_constraint"]["expression"]["min_count"] = 2
    check("a SPARQL plan whose IR differs from the grounding -> semantic_constraint_matches_grounding",
          ("PLAN_CONSISTENCY", "semantic_constraint_matches_grounding") in failed(verdict(sparql, tampered, sc)))

    # -- layer 4: IRI safety ----------------------------------------------------------------------------------------
    result = verdict(edited(core, add=[(prop, SH["class"], URIRef(EX + "Injected"))]), core_plan, sc)
    check("an injected class IRI -> unauthorized_iri, a SAFETY_VIOLATION",
          ("IRI_SAFETY", "unauthorized_iri") in failed(result)
          and any(i["code"] == "unauthorized_iri" and i["category"] == "SAFETY_VIOLATION" for i in result["issues"]))
    check("an IRI that only looks like one of the artifact's shapes -> unauthorized_iri",
          ("IRI_SAFETY", "unauthorized_iri") in failed(verdict(
              edited(core, add=[(prop, SH["class"], URIRef(ROOT + "-fake"))]), core_plan, sc)))
    evil = query.replace("WHERE {", "WHERE {\n  OPTIONAL { $this <http://evil.example/x> ?zz . }", 1)
    check("an injected IRI in the query -> unauthorized_query_iri",
          ("IRI_SAFETY", "unauthorized_query_iri") in failed(verdict(synthesized(sparql, query=evil), synthesis_plan(sparql_plan), sc)))
    hidden = query.replace("WHERE {", "WHERE {\n  OPTIONAL { $this schema:name ?zz . }", 1)
    check("an IRI hidden behind a default prefix in the query -> unauthorized_query_iri",
          ("IRI_SAFETY", "unauthorized_query_iri") in failed(verdict(synthesized(sparql, query=hidden), synthesis_plan(sparql_plan), sc)))
    extra = query.replace("WHERE {", f"WHERE {{\n  OPTIONAL {{ $this <{EX}extra> ?zz . }}", 1)
    check("an IRI outside the plan's terms is unauthorized whatever a synthesizer cited: no allowance widens the "
          "allowlist (a context fact authorizes nothing)",
          ("IRI_SAFETY", "unauthorized_query_iri") in failed(verdict(synthesized(sparql, query=extra), synthesis_plan(sparql_plan), sc))
          and "extra_allowed_iris" not in inspect.signature(validate_artifact).parameters)
    moved = generate_sparql_artifact(sparql_plan, "http://evil.example/shapes/", "R1")
    check("a root outside the request's shape namespace -> root_in_shape_namespace",
          ("IRI_SAFETY", "root_in_shape_namespace") in failed(verdict(synthesized(moved), synthesis_plan(sparql_plan), sc)))

    # -- layer 5: semantic behavior ----------------------------------------------------------------------------------
    g = Graph()
    focus, s_, e_ = URIRef("urn:f"), URIRef(EX + "s"), URIRef(EX + "e")
    for value in (1, 2):
        g.add((focus, s_, Literal(value)))
        g.add((focus, e_, Literal(value)))
    check("oracle: path = path is pairwise, so {1,2} = {1,2} fails; != is disjointness",
          not holds(compare(path("s"), "=", path("e")), g, focus) and not holds(compare(path("s"), "!=", path("e")), g, focus))
    g2 = Graph()
    g2.add((focus, URIRef(EX + "p"), Literal("2026-01-01", datatype=XSD.date)))
    check("oracle: a date against 18 is incomparable, a violation either way",
          not holds(compare(path("p"), "<", lit("18")), g2, focus) and not holds(compare(path("p"), ">", lit("18")), g2, focus))
    check("oracle: values constrain only what exists (vacuous), existence only through CARDINALITY",
          holds(compare(path("q"), ">", lit("18")), g2, focus) and not holds(card("q", low=1), g2, focus))
    g3 = Graph()
    g3.add((focus, URIRef(EX + "p"), Literal("01", datatype=XSD.integer, normalize=False)))
    check("oracle: equality is sameTerm (\"01\" is not \"1\")", not holds(compare(path("p"), "=", lit("1")), g3, focus))

    def cases(expression):
        result = generate_semantic_cases(semantic(expression), BOOK_TARGET)["cases"]
        CASE_COUNTS.append(len(result))
        return result

    def described(expression):
        return {c["description"]: c["expected_conforms"] for c in cases(expression)}

    check("cardinality boundaries n-1, n, n+1 (min 2, max 2)",
          described(card("p", low=2, high=2)) == {"no value": False, "1 distinct values": False,
                                                  "2 distinct values": True, "3 distinct values": False})
    check("class: instance, subclass instance, other class, untyped, literal, mixed",
          described(PERSON) == {"no value": True, "an instance": True, "a subclass instance": True,
                                "an instance of another class": False, "an untyped node": False, "a literal": False,
                                "an instance and another": False})
    date_cases = described(dtype("DATE"))
    check("datatype: well-formed, wrong datatype, plain, IRI, ill-typed (incl. impossible date)",
          date_cases["a well-formed value"] and not date_cases["another datatype"]
          and not date_cases["a plain string"] and not date_cases["an IRI"]
          and not date_cases["the ill-typed 'abc'"] and not date_cases["the ill-typed '2026-13-01'"])
    check("VALUE_IN: member, all, non-member, mixed, another term for a member",
          described(FAMILIES["VALUE_IN strings"]) == {
              "no value": True, "a member": True, "every member": True, "a non-member": False,
              "a member and a non-member": False, "another term for a member": False, "an IRI": False})
    form = described(FAMILIES["STRING_FORM pattern + lengths"])
    check("STRING_FORM: matching / non-matching strings, blank node, length boundaries min-1..max+1",
          form["a matching string"] and not form["a non-matching string"] and not form["a blank node"]
          and {f"a string of length {n}" for n in (1, 2, 3, 4, 5)} <= set(form))
    limited = generate_semantic_cases(semantic(node("STRING_FORM", path=path("p"), pattern="^(?:ab)+$")), BOOK_TARGET)
    sc_x, plan_x, art_x = build(node("STRING_FORM", path=path("p"), pattern="^(?:ab)+$"))
    result = verdict(art_x, plan_x, sc_x)
    check("offline witness limitation does not downgrade exact deterministic compilation",
          limited["limitations"] and not warned(result) and result["status"] == "VALID"
          and result["assurance"] == "COMPILED_FROM_IR")
    ranges = described(compare(path("p"), ">=", lit("18")))
    check("literal range: below, at, above, incomparable (string, date), mixed",
          (ranges["below the bound"], ranges["at the bound"], ranges["above the bound"], ranges["a string"],
           ranges["a date against a numeric bound"], ranges["below and above"]) == (False, True, True, False, False, False))
    pairs = described(compare(path("s"), "<", path("e")))
    check("path < path: both empty, one side empty, single sat/viol pair, multi all-sat, multi one violating pair",
          (pairs["no value"], pairs["left only (number)"], pairs["right only (number)"], pairs["1 and 2"],
           pairs["3 and 2"], pairs["{1, 2} and {3, 4}"], pairs["{1, 3} and 2"]) == (True, True, True, True, False, True,
                                                                                    False))
    inverse = cases(compare(path("s"), "!=", path("^e")))
    check("complex paths: an inverse-final side only ever holds IRIs (literals cannot be subjects)",
          all(not isinstance(o, Literal) for c in inverse for _, p, o in c["data_graph"] if p == URIRef(EX + "e")))
    sequence = cases(card("p", "q", low=1))
    check("complex paths: a sequence goes through intermediate nodes",
          any((None, URIRef(EX + "q"), None) in c["data_graph"] for c in sequence))
    situations = {}
    for case in cases(CONDITIONAL):
        graph, f = case["data_graph"], case["focus_node"]
        values = {str(v) for v in graph.objects(f, URIRef(EX + "isElectronic"))}
        url = (f, URIRef(EX + "downloadURL"), None) in graph
        key = ("no trigger" if not values else "trigger true" if values == {"true"} else
               "trigger false" if values == {"false"} else "other") + (" + URL" if url else "")
        situations.setdefault(key, set()).add(case["expected_conforms"])
    check(f"IF_THEN with an existential trigger: the four situations ({sorted(situations)})",
          situations.get("no trigger") == {True} and situations.get("trigger false") == {True}
          and situations.get("trigger true") == {False} and situations.get("trigger true + URL") == {True})
    logic = described(logical("XOR", card("isbn", low=1), card("issn", low=1)))
    check("logic: combinations of each operand's satisfying / violating representatives",
          logic["no value | 1 distinct values"] and logic["1 distinct values | no value"]
          and not logic["1 distinct values | 1 distinct values"] and not logic["no value | no value"])
    sizes = [len(cases(e)) for e in FAMILIES.values()]
    check(f"few cases: {min(sizes)}..{max(sizes)} per constraint, never above {MAX_CASES}", max(sizes) <= MAX_CASES)
    check("every case has its own focus node and names (one data graph for all)",
          all(str(c["focus_node"]).startswith(f"urn:text2shacl:case:{c['case_id']}/") for c in cases(CONDITIONAL)))

    # Runtime differential rejection is withdrawn; synthesized artifacts never receive automatic approval.
    sc_m, plan_m, art_m = build(FAMILIES["literal >= 18"], "PREFER_SPARQL")
    result = verdict(with_query(art_m, query_of(art_m).replace("?v_root >= ", "?v_root > ")), plan_m, sc_m)
    check("a structurally sound compiled mismatch is rejected and receives no automatic approval",
          result["status"] == "INVALID" and not is_approved(result))

    # -- engine divergences -----------------------------------------------------------------------------------------
    # retired sparql_date_lexical_approximation: the compiled SPARQL checks the XSD day-of-month rule exactly.
    check("the divergences are an explicit list: the four documented ones and one this validator found",
          [d["id"] for d in KNOWN_ENGINE_DIVERGENCES] == [
              "pyshacl_core_date_vs_numeric_bound", "pyshacl_core_date_vs_datetime_path",
              "pyshacl_core_date_vs_datetime_bound", "pyshacl_core_iri_path_ordering",
              "rdflib_normalized_ill_typed_boolean"]
          and all(set(d) == {"id", "implementation", "trait", "material", "detail"} for d in KNOWN_ENGINE_DIVERGENCES))
    sc_d, plan_d, core_d = build(compare(path("p"), "<", lit("18")))
    result = verdict(core_d, plan_d, sc_d)
    check("Core date/numeric engine divergence is offline only; exact compilation remains VALID",
          (result["status"], result["assurance"], result["issues"]) == ("VALID", "COMPILED_FROM_IR", []))
    sc_d, plan_d, sparql_d = build(dtype("DATE"), "PREFER_SPARQL")
    result = verdict(sparql_d, plan_d, sc_d)
    check("SPARQL date datatype: the compiled query checks the XSD day-of-month rule, so it agrees with the "
          "IR on the impossible date -> VALID, COMPILED_FROM_IR (no divergence left)",
          (result["status"], result["assurance"]) == ("VALID", "COMPILED_FROM_IR"))
    check("a divergence only matches its own implementation and trait",
          known_divergence("SPARQL", {"date_value_against_numeric_bound"}) is None
          and known_divergence("CORE", {"impossible_date_lexical"}) is None
          and known_divergence("CORE", {"date_value_against_numeric_bound"})["id"] == "pyshacl_core_date_vs_numeric_bound")

    # Audit of the five: one specific trait each, one implementation each, an exact positive case, near misses.
    generator_source = open(semantic_validation.__file__).read()
    check("each divergence's trait is produced by exactly one case row, and only its own",
          all(generator_source.count(f'"{d["trait"]}"') == 2 for d in KNOWN_ENGINE_DIVERGENCES)
          and len({d["trait"] for d in KNOWN_ENGINE_DIVERGENCES}) == 5
          and '"impossible_date_lexical"' not in generator_source)
    check("each divergence is documented as engine behaviour (pySHACL or rdflib), never as a rule of the IR",
          all("pySHACL" in d["detail"] or "rdflib" in d["detail"] for d in KNOWN_ENGINE_DIVERGENCES)
          and all(d["implementation"] in ("CORE", "SPARQL") for d in KNOWN_ENGINE_DIVERGENCES))
    positives = {
        "pyshacl_core_date_vs_numeric_bound": compare(path("p"), "<", lit("18")),
        "pyshacl_core_date_vs_datetime_path": compare(path("s"), "<", path("e")),
        "pyshacl_core_date_vs_datetime_bound": compare(path("p"), "<", lit("2026-01-01T10:00:00", "DATETIME")),
        "pyshacl_core_iri_path_ordering": compare(path("s"), "<=", path("e")),
        "rdflib_normalized_ill_typed_boolean": dtype("BOOLEAN"),
    }
    for divergence in KNOWN_ENGINE_DIVERGENCES:
        preference = "AUTO" if divergence["implementation"] == "CORE" else "PREFER_SPARQL"
        sc_p, plan_p, art_p = build(positives[divergence["id"]], preference)
        result = verdict(art_p, plan_p, sc_p)
        other = "SPARQL" if divergence["implementation"] == "CORE" else "CORE"
        check(f"near miss {divergence['id']}: the same trait on the other implementation matches nothing",
              known_divergence(other, {divergence["trait"]}) is None)
    # -- layer 6: provenance -------------------------------------------------------------------------------------
    check("constraint id disagreeing with plan/grounding -> constraint_id_consistent",
          ("PROVENANCE", "constraint_id_consistent") in failed(verdict(clone(core, constraint_id="C9"), core_plan, sc)))
    nodes = copy.deepcopy(core_l["shape_nodes"]) + [{"expression_path": "$.operands[1]",
                                                      "shape_iri": core_l["shape_nodes"][1]["shape_iri"], "role": "NODE"}]
    result = verdict(clone(core_l, shape_nodes=nodes), plan_l, sc_l)
    check("one shape mapped to two IR nodes -> shape_iri_paths_consistent, a PROVENANCE_ERROR",
          ("PROVENANCE", "shape_iri_paths_consistent") in failed(result)
          and any(i["category"] == "PROVENANCE_ERROR" for i in result["issues"]))
    nodes = copy.deepcopy(core_l["shape_nodes"])
    nodes[1]["expression_path"] = "$.operands[7]"
    check("a shape mapped to no IR node -> shape_nodes_resolve",
          ("PROVENANCE", "shape_nodes_resolve") in failed(verdict(clone(core_l, shape_nodes=nodes), plan_l, sc_l)))
    check("a Core shape left unmapped -> shapes_mapped",
          ("PROVENANCE", "shapes_mapped") in failed(verdict(clone(core_l, shape_nodes=core_l["shape_nodes"][:1]),
                                                            plan_l, sc_l)))
    check("a SPARQL artifact maps its root only; a finer mapping is not invented -> shapes_mapped otherwise",
          sparql["shape_nodes"] == [{"expression_path": "$", "shape_iri": ROOT, "role": "ROOT"}]
          and ("PROVENANCE", "shapes_mapped") in failed(verdict(
              clone(sparql, shape_nodes=sparql["shape_nodes"] + [{"expression_path": "$", "shape_iri": ROOT + "-sparql",
                                                                 "role": "NODE"}]), sparql_plan, sc)))
    # -- generation modes and future fixtures ------------------------------------------------------------------------
    direct_artifact = synthesized(sparql, "SYNTHESIZED_FROM_REQUIREMENT")
    direct_artifact["planning_reasons"] = []
    direct_result = {"constraint_id": "C1", "status": "GENERATED", "artifact": direct_artifact,
                     "target": BOOK_TARGET, "target_origin": "EXPLICIT_MENTION",
                     "used_iris": inspect_sparql_query(query)["iris"],
                     "supporting_fact_ids": [],
                     "interpretation": {"target_iri": EX + "Book", "path_bindings": [
                         {"role": "p", "path": [{"property_iri": EX + "p", "inverse": False}], "meaning": "p"}]}}
    origin = {"result": direct_result, "context": {"facts": [], "entities": []},
              "target": {"kind": "CLASS", "iri": EX + "Book", "origin": "EXPLICIT_MENTION", "mention_id": "C1.M1",
                         "supporting_fact_ids": []},
              "authorized_iris": {EX + "Book", EX + "p"},
              "meaning": semantic({"kind": "COMPLEX_CONDITION", "condition_text": "Every Book has a p.",
                                   "mentioned_entities": [], "mentioned_properties": [EX + "p"], "mention_ids": [],
                                   "supporting_fact_ids": []})}
    result = verdict(direct_artifact, None, None, direct=origin)
    check("SYNTHESIZED_FROM_REQUIREMENT of a COMPLEX_CONDITION: no plan, no oracle, no semantic cases -> at most "
          "STRUCTURALLY_VERIFIED; its terms checked against the decided meaning",
          statuses(result, "SEMANTIC_BEHAVIOR") == set() and result["status"] == "VALID"
          and result["assurance"] == "STRUCTURALLY_VERIFIED"
          and {c["code"]: c["status"] for c in result["checks"] if c["layer"] == "PLAN_CONSISTENCY"}
          == {"origin_consistent": "PASS", "generation_mode_consistent": "PASS", "target_matches_origin": "PASS",
              "artifact_result_linkage": "PASS", "plan_comparison": "NOT_APPLICABLE",
              "exact_regeneration": "NOT_APPLICABLE", "decided_meaning_present": "PASS",
              "direct_meaning_admitted": "PASS", "decided_terms_covered": "PASS", "decided_terms_only": "PASS"})
    result = verdict(direct_artifact, None, None, direct={**origin, "meaning": None})
    check("3. a direct artifact without its decided meaning -> decided_meaning_present FAIL (SEMANTIC_MISMATCH), "
          "INVALID",
          ("PLAN_CONSISTENCY", "decided_meaning_present") in failed(result) and result["status"] == "INVALID"
          and any(i["code"] == "decided_meaning_present" and i["category"] == "SEMANTIC_MISMATCH"
                  for i in result["issues"]))
    fallback = {**origin, "meaning": sc}
    result = verdict(direct_artifact, None, None, direct=fallback)
    check("a Direct artifact for specific IR is INVALID and never admitted or approved",
          result["status"] == "INVALID" and result["assurance"] is None
          and ("PLAN_CONSISTENCY", "direct_meaning_admitted") in failed(result)
          and not is_approved(result, {"status": "APPROVED"}))

    # -- the origin of an artifact: plan selection <-> generation mode -----------------------------------------
    def selected(plan, selection):
        plan = copy.deepcopy(plan)
        plan["selection"] = selection
        return plan

    sc_s, plan_s, sparql_s = build(compare(path("s"), "=", path("e")))
    pairs = [(core, core_plan, "COMPILED_CORE ↔ CORE"),
             (sparql_s, plan_s, "COMPILED_SPARQL ↔ REQUIRES_SPARQL"),
             (sparql, sparql_plan, "COMPILED_SPARQL ↔ SPARQL_BY_PREFERENCE")]
    check("each consistent pairing passes plan_selection_matches_mode: " + "; ".join(p[2] for p in pairs),
          all(any(c["code"] == "plan_selection_matches_mode" and c["status"] == "PASS"
                  for c in verdict(a, p, sc_s if a is sparql_s else sc)["checks"]) for a, p, _ in pairs))
    mismatches = [(core, selected(core_plan, "SPARQL_BY_PREFERENCE")),
                  (sparql, synthesis_plan(sparql_plan))]
    check("COMPILED_CORE on a SPARQL selection, COMPILED_SPARQL on UNSUPPORTED_SELECTION -> plan_selection_matches_mode FAIL",
          all(("PLAN_CONSISTENCY", "plan_selection_matches_mode") in failed(verdict(a, p, sc)) for a, p in mismatches))
    check("SYNTHESIZED_FROM_REQUIREMENT with a plan, or a compiled artifact without one -> origin_consistent FAIL",
          ("PLAN_CONSISTENCY", "origin_consistent") in failed(verdict(direct_artifact, sparql_plan, None, direct=origin))
          and ("PLAN_CONSISTENCY", "origin_consistent") in failed(verdict(sparql, None, sc))
          and ("PLAN_CONSISTENCY", "origin_consistent") in failed(verdict(sparql, sparql_plan, None)))
    result = verdict(with_query(direct_artifact, query + "}"), None, None, direct=origin)
    check("a synthesized artifact's own failure is a SYNTHESIS_ERROR, a compiled one's an IMPLEMENTATION_BUG",
          {i["category"] for i in result["issues"]} == {"SYNTHESIS_ERROR"}
          and {i["category"] for i in verdict(with_query(sparql, query + "}"), sparql_plan, sc)["issues"]}
          == {"IMPLEMENTATION_BUG"})
    check("a Core artifact cannot be SYNTHESIZED_* -> generation_mode_consistent",
          ("PLAN_CONSISTENCY", "generation_mode_consistent") in failed(verdict(synthesized(core), core_plan, sc)))

    # -- purity and determinism ------------------------------------------------------------------------------------
    before = (clone(core_l), copy.deepcopy(plan_l), copy.deepcopy(sc_l))
    first = verdict(core_l, plan_l, sc_l)
    check("validation modifies nothing: artifact graph (no OWL triples added by pySHACL), plan, IR",
          len(core_l["graph"]) == len(before[0]["graph"]) and isomorphic(core_l["graph"], before[0]["graph"])
          and not any(str(t).startswith(str(OWL)) for triple in core_l["graph"] for t in triple)
          and plan_l == before[1] and sc_l == before[2])
    check("deterministic: the same verdict twice", verdict(core_l, plan_l, sc_l) == first
          and verdict(sparql, sparql_plan, sc) == verdict(sparql, sparql_plan, sc))
    a, b = cases(CONDITIONAL), cases(CONDITIONAL)
    check("deterministic: the same cases twice (ids, descriptions, expectations, graphs)",
          [(c["case_id"], c["description"], c["expected_conforms"]) for c in a]
          == [(c["case_id"], c["description"], c["expected_conforms"]) for c in b]
          and all(isomorphic(x["data_graph"], y["data_graph"]) for x, y in zip(a, b)))

    # -- the agent -------------------------------------------------------------------------------------------------
    request = GenerationRequest(constraint="r", ontology="o", constraint_number="R1",
                                options={"generation": {"shape_namespace": NS, "shape_prefix": "shape"}})
    sc1, p1, a1 = build(card("p", low=1), constraint_id="C1")
    sc2, p2, a2 = build(compare(path("s"), "=", path("e")), constraint_id="C2")
    sc4, p4, a4 = build(CONDITIONAL, constraint_id="C4")
    results = [{"constraint_id": "C1", "status": "PLANNED", "plan": p1, "skip_reason": None},
               {"constraint_id": "C2", "status": "PLANNED", "plan": p2, "skip_reason": None},
               {"constraint_id": "C3", "status": "SKIPPED", "plan": None, "skip_reason": "upstream_unresolved"},
               {"constraint_id": "C4", "status": "PLANNED", "plan": p4, "skip_reason": None}]
    groundings = [{"constraint_id": c, "status": "GROUNDED", "semantic_constraint": s} for c, s in
                  (("C1", sc1), ("C2", sc2), ("C4", sc4))] + [{"constraint_id": "C3", "status": "UNRESOLVED",
                                                               "semantic_constraint": None}]
    state = {"request": request, "constraint_plans": results, "semantic_groundings": groundings,
             "core_artifacts": [a1, a4], "sparql_artifacts": [a2]}
    update = ConstraintValidatorAgent()(state)
    check("the agent: one result per plan, in plan order; SKIPPED -> NOT_APPLICABLE upstream_skipped",
          set(update) == {"constraint_validations"}
          and [(v["constraint_id"], v["status"]) for v in update["constraint_validations"]]
          == [("C1", "VALID"), ("C2", "VALID"), ("C3", "NOT_APPLICABLE"), ("C4", "VALID")]
          and update["constraint_validations"][2]["reason"] == "upstream_skipped")
    broken = edited(a1, remove=[(prop, SH.minCount, None)])
    update = ConstraintValidatorAgent()({**state, "core_artifacts": [broken, a4]})
    check("an INVALID artifact is a result, not an operational error",
          "constraint_validation_error" not in update and update["constraint_validations"][0]["status"] == "INVALID")

    def error(**changes):
        return ConstraintValidatorAgent()({**state, **changes}).get("constraint_validation_error") or {}

    check("PLANNED without its artifact -> inconsistent_state, and no partial results",
          error(core_artifacts=[a1])["type"] == "inconsistent_state"
          and ConstraintValidatorAgent()({**state, "core_artifacts": [a1]})["constraint_validations"] == [])
    check("two artifacts for one constraint -> duplicate_artifact",
          error(sparql_artifacts=[a2, clone(a1)])["type"] == "duplicate_artifact")
    check("an artifact without a PLANNED plan -> inconsistent_state",
          error(sparql_artifacts=[a2, clone(a2, constraint_id="C3")])["type"] == "inconsistent_state")
    check("missing plans or groundings -> missing_input",
          error(constraint_plans=None)["type"] == "missing_input" and error(semantic_groundings=None)["type"]
          == "missing_input")
    check("a PLANNED constraint without its grounding -> inconsistent_state",
          error(semantic_groundings=groundings[1:])["type"] == "inconsistent_state")
    original = constraint_validator.validate_artifact
    constraint_validator.validate_artifact = lambda *_, **__: 1 / 0
    try:
        crashed = error()
    finally:
        constraint_validator.validate_artifact = original
    check("the validator's own failure -> internal_validator_error",
          crashed.get("type") == "internal_validator_error" and crashed.get("constraint_id") == "C1")

    # -- what the validator does not touch --------------------------------------------------------------------------
    def imports(module):
        tree = ast.parse(open(module.__file__).read())
        return {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}

    forbidden = (*SEMANTIC_ROOT_MODULES, "text2shacl.inference.providers", "text2shacl.inference.context", "text2shacl.inference.models", "text2shacl.inference.policy", "text2shacl.inference.rate_limit", "text2shacl.inference.prompts", "text2shacl.ontology", "text2shacl.ontology.retrieval.term_matching", "langchain",
                 "text2shacl.shacl.constraint_registry")
    for module in (constraint_validator, semantic_validation):
        names = imports(module)
        source = open(module.__file__).read()
        check(f"{os.path.basename(module.__file__)}: no model, prompt, inference, ontology traversal, term matching, "
              f"ranking or context expansion",
              not any((m == "text2shacl.inference" or m.startswith(forbidden) or (m in ('text2shacl.understanding.context.node', 'text2shacl.understanding.context.expansion', 'text2shacl.understanding.grounding.grounder', 'text2shacl.understanding.grounding.node')))
                      for m in names) and "invoke(" not in source and "ask_json" not in source)
    check("the semantic cases import neither generator (independent of what they check)",
          not any((m in ('text2shacl.generation.core_generator', 'text2shacl.generation.sparql.generator', 'text2shacl.generation.planning.planner'))
                  for m in imports(semantic_validation)))

    values_and_required_value()

    print(f"\nsemantic cases per validated artifact: avg {sum(CASE_COUNTS) / len(CASE_COUNTS):.1f}, "
          f"max {max(CASE_COUNTS)}")
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
