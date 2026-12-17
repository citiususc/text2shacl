"""Regressions from an independent review.

Each section reproduces one confirmed defect through the real producers: real validator records, the real Linker and
Target Selector, the shared query preflight, and pySHACL on the emitted Shape. The contract is


    python tests/integration/workflows/test_semantic_completion_review_regressions.py
"""

import copy
import dataclasses
import os

HERE = os.path.dirname(os.path.abspath(__file__))

from pyshacl import validate  # noqa: E402
from rdflib import BNode, Graph, Literal, RDF, SH, URIRef  # noqa: E402

import tests.integration.workflows.test_generalized_hitl as h  # noqa: E402
import tests.support.workflow as s  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from tests.support.workflow import EX, Run  # noqa: E402
from tests.unit.generation.test_semantic_query_preflight import codes  # noqa: E402

from text2shacl.workflows.base import RequestedTarget, SemanticClarificationInput  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.validation.validator import validate_artifact  # noqa: E402
from text2shacl.composition.review_records import best_version, iri_safe  # noqa: E402
from text2shacl.generation.direct_sparql.synthesis import query_evidence  # noqa: E402
from text2shacl.generation.sparql.inspection import semantic_query_issues  # noqa: E402
from text2shacl.understanding.grounding.semantic_completion import faithfulness_floor, query_inert, vacuous_target  # noqa: E402

CHECKS = []
PROPERTY, CLASS = "https://example.org/p", "https://example.org/Class"
ROLES = {PROPERTY: "property", CLASS: "class"}
TYPE = str(RDF.type)
PAGES_LINK = ("pages", "PROPERTY", s.PAGES, s.DATATYPE)
AUTHOR_LINK = ("author", "PROPERTY", s.AUTHOR, s.OBJECT)
ADEQUATE = "Every Book must have an adequate number of pages."


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def kinds(run):
    return {a["kind"] for a in run.state.get("semantic_assumptions") or []}


def conforms(run, data):
    return validate(Graph().parse(data=s.PREFIXES + data, format="turtle"),
                    shacl_graph=Graph().parse(data=run.result.shape, format="turtle"))[0]


def contribution_modes(run):
    return [c["completion_mode"] for c in run.result.details["contributions"]]


# -- P11-01: resolving one ambiguity keeps the reply's other gaps ---------------------------------------------------

def one_sided_ambiguity_and_a_value_gap(messages):
    ref = p.property_ref(messages)
    required = {"kind": "CARDINALITY", "min_count": 1}
    return {"status": "SEMANTIC_GAP", "gaps": [
        p.value_gap("adequate")["gaps"][0],
        {"kind": "AMBIGUOUS_INTERPRETATION", "detail": "direction", "alternatives": [
            {"summary": "forward", "expression": {**required, "path": [{"property": ref}]}},
            {"summary": "inverse", "expression": {**required, "path": [{"property": ref, "inverse": True}]}}]}]}


def only_one_sided_ambiguity(messages):
    return {**one_sided_ambiguity_and_a_value_gap(messages), "gaps": one_sided_ambiguity_and_a_value_gap(messages)["gaps"][1:]}


def gap_composition():
    run = p.execute(Run(p.book(ADEQUATE, PAGES_LINK), grounder=[one_sided_ambiguity_and_a_value_gap, p.compared]))
    check("automatic: a resolved ambiguity keeps the reported value gap, and the value decision is recorded",
          run.result.status == "REVIEW_REQUIRED" and "VALUE" in kinds(run) and "100" in run.result.shape)

    run = h.hitl(Run(p.book(ADEQUATE, PAGES_LINK), grounder=[one_sided_ambiguity_and_a_value_gap]))
    check("hitl: a resolved ambiguity keeps the reported value gap, and its question opens",
          (h.pending(run) or {}).get("request_type") == "provide_value")

    def two_settled_disagreeing(messages):
        ref = p.property_ref(messages)
        def ambiguity(count):
            required = {"kind": "CARDINALITY", "min_count": count}
            return {"kind": "AMBIGUOUS_INTERPRETATION", "detail": "direction", "alternatives": [
                {"summary": "forward", "expression": {**required, "path": [{"property": ref}]}},
                {"summary": "inverse", "expression": {**required, "path": [{"property": ref, "inverse": True}]}}]}
        return {"status": "SEMANTIC_GAP", "gaps": [ambiguity(1), ambiguity(2)]}
    run = p.execute(Run(p.book("Every Book must have 2 pages.", PAGES_LINK), grounder=[two_settled_disagreeing]))
    check("two ambiguities settled differently are still one ambiguity: no silent choice, an assumption naming its reading",
          run.result.status == "REVIEW_REQUIRED" and any("alternative_id" in a["decision"] for a in run.state["semantic_assumptions"]))

    def disagreement_beside_a_value_gap(messages):
        return {"status": "SEMANTIC_GAP", "gaps": [p.value_gap("adequate")["gaps"][0], *two_settled_disagreeing(messages)["gaps"]]}
    run = h.hitl(Run(p.book("Every Book must have at least 2 adequate pages.", PAGES_LINK),
                     grounder=[disagreement_beside_a_value_gap]))
    check("the disagreement survives beside another gap: both stay open",
          {g["kind"] for g in run.state["semantic_gaps"]} == {"MISSING_VALUE", "AMBIGUOUS_INTERPRETATION"})

    answered = lambda messages: p.compared(messages, "250")  # noqa: E731
    run = h.hitl(Run(p.book("Every Book must have at least 2 adequate pages.", PAGES_LINK),
                     grounder=[disagreement_beside_a_value_gap, answered]))
    h.answer(run, action="provide", supplied={"value": {"lexical_form": "250", "datatype": "INTEGER"}})
    check("resume: a reading that stops reporting an unanswered ambiguity cannot reach READY",
          run.result.status == "REVIEW_REQUIRED" and any("AMBIGUOUS_INTERPRETATION" in a["decision"].get("detail", "")
                                                         for a in run.state["semantic_assumptions"]))

    run = p.execute(Run(p.book(ADEQUATE, PAGES_LINK), grounder=[only_one_sided_ambiguity]))
    check("an ambiguity the facts settle, alone, is still normal grounding with no assumption",
          run.result.status == "READY" and not kinds(run))


# -- P11-02: one canonical IRI for an explicit term, at every boundary ----------------------------------------------

def qname_terms():
    run = h.hitl(Run(p.kit("Must have pages.", PAGES_LINK), grounder=[p.has_property]))
    h.answer(run, action="provide", supplied={"term": {"iri": "ex:Book", "role": "class"}})
    targets = {str(o) for o in Graph().parse(data=run.result.shape, format="turtle").objects(None, SH.targetClass)}
    check("hitl: a QName target becomes the catalog IRI in the Shape", targets == {s.BOOK})
    check("hitl: a Book without pages is selected and violates", not conforms(run, "ex:b1 a ex:Book ."))
    check("hitl: the recorded answer holds the canonical IRI",
          run.state["semantic_clarifications"][-1]["answer"]["iri"] == s.BOOK)

    run = Run(p.book("Every Book must have an emergency contact.", ("emergency contact", "PROPERTY", None, ())),
              ontology=p.EXTRA, grounder=[p.term_gap("C1.M2"), p.has_property])
    run.request = dataclasses.replace(run.request, prefixes={"lib": EX}, semantic_clarifications=(
        SemanticClarificationInput(kind="TERM", selector={"mention_text": "emergency contact"},
                                   answer={"iri": "lib:contactEmail", "role": "property"}),))
    p.execute(run)
    check("request: a QName under the request's own prefix passes preparation and reaches the Shape",
          run.result.status == "READY" and p.paths(run) == {EX + "contactEmail"})
    check("request: the recorded clarification holds the canonical IRI",
          run.state["semantic_clarifications"][0]["answer"]["iri"] == EX + "contactEmail")

    run = Run(h.term_kit(), ontology=p.EXTRA, grounder=[p.term_gap("C1.M2"), p.has_property])
    run.request = dataclasses.replace(run.request, prefixes={"lib": EX})
    h.hitl(run)
    h.answer(run, action="provide", supplied={"term": {"iri": "lib:contactEmail", "role": "property"}})
    check("hitl: a QName under the request's own prefix is admitted by the Linker",
          run.result.status == "READY" and p.paths(run) == {EX + "contactEmail"})


# -- P11-03: an unwritten Boolean is a recorded value decision ------------------------------------------------------

def boolean_on(messages):
    return {"status": "GROUNDED", "expression": {"kind": "REQUIRED_VALUE", "path": [{"property": p.property_ref(messages)}],
                                                 "value": {"text": "true", "datatype": "BOOLEAN"}}}


def booleans():
    code = ("code", "PROPERTY", EX + "code", s.DATATYPE)
    run = p.execute(Run(p.book("Every Book must have a code.", code), ontology=p.EXTRA, grounder=[boolean_on]))
    check("an unwritten Boolean cannot reach READY", run.result.status == "REVIEW_REQUIRED")
    check("an unwritten Boolean is recorded as a VALUE assumption",
          any(a["kind"] == "VALUE" and a["decision"]["value"]["lexical_form"] == "true"
              for a in run.state["semantic_assumptions"]))

    run = p.execute(Run(p.book("Every Book must have a code that is true.", code), ontology=p.EXTRA, grounder=[boolean_on]))
    check("a written Boolean stays normal grounding, READY, with no assumption",
          run.result.status == "READY" and not kinds(run))

    run = Run(p.book("Every Book must have a code.", code), ontology=p.EXTRA, grounder=[boolean_on])
    run.request = dataclasses.replace(run.request, semantic_clarifications=(
        SemanticClarificationInput(kind="VALUE", selector={"phrase": "a code"},
                                   answer={"lexical_form": "true", "datatype": "BOOLEAN"}),))
    p.execute(run)
    check("a Boolean the request clarified is not an assumption", run.result.status == "READY" and not kinds(run))

    audit = system_module._completion_reasons({**run.state, "semantic_assumptions": [], "resolved_values": {}})
    check("the final audit reports an unaccounted Boolean even if no assumption was recorded",
          any(r["code"] == "unrecorded_material_decisions" for r in audit))


def booleans_elsewhere():
    from text2shacl.workflows.base import SupplementaryValue
    code = ("code", "PROPERTY", EX + "code", s.DATATYPE)
    def direct(messages):
        reply = s.complex_condition(messages)
        expression = reply["expression"]
        return {**reply, "expression": {**expression, "values": [*expression["values"], {"text": "true", "datatype": "BOOLEAN"}]}}
    run = Run({**s.DIRECT, "ground": lambda cid: direct}).script("direct_synthesizer", s.direct(s.EXISTS_QUERY, "C1")) \
        .script("critic_cases", s.cases("C1")).script("critic_review", s.review("C1"))
    p.execute(run)
    values = [a for a in run.state["semantic_assumptions"] if a["kind"] == "VALUE" and a["decision"]["value"]["lexical_form"] == "true"]
    materiality = {m["assumption_id"]: m for m in run.result.details["completion"]["assumption_materiality"]}
    check("direct route: an unwritten Boolean in the decided meaning is a VALUE assumption (recorded, active), and the "
          "direct Shape stays; follow-up: the approved query never uses it, so it is not material and does not "
          "drive REVIEW_REQUIRED (READY, no Review)",
          run.state["semantic_groundings"][0]["status"] == "DIRECT_SYNTHESIS_REQUIRED" and len(values) == 1
          and materiality[values[0]["assumption_id"]]["material"] is False and "true" not in s.EXISTS_QUERY
          and run.result.status == "READY" and not run.result.details.get("reviews"))
    audit = system_module._completion_reasons({**run.state, "semantic_assumptions": []})
    check("direct route: the final audit sees it too", any(r["code"] == "unrecorded_material_decisions" for r in audit))

    def supplied(messages):
        return {"status": "GROUNDED", "expression": {"kind": "REQUIRED_VALUE", "path": [{"property": p.property_ref(messages)}],
                                                     "value": {"supplementary_value": "SV1"}}}
    run = Run(p.book("Every Book must have a code equal to the supplied value.", code), ontology=p.EXTRA, grounder=[supplied])
    run.request = dataclasses.replace(run.request, supplementary_values=(SupplementaryValue("true", "LITERAL", "BOOLEAN"),))
    p.execute(run)
    check("a supplied Boolean keeps its explicit provenance: no model assumption", run.result.status == "READY" and not kinds(run))

    def typed(messages):
        return {"status": "GROUNDED", "expression": {"kind": "VALUE_TYPE", "path": [{"property": p.property_ref(messages)}],
                                                     "datatype": "STRING"}}
    run = Run(p.book("Every Book must have a code that is text.", code), ontology=p.EXTRA, grounder=[typed])
    run.request = dataclasses.replace(run.request, semantic_clarifications=(
        SemanticClarificationInput(kind="DATATYPE", selector={"phrase": "a code"}, answer={"datatype": "xsd:string"}),))
    p.execute(run)
    check("a datatype clarification as an XSD QName means the same as the IR's own name", run.result.status == "READY")


# -- P11-04: recovery honours the validator's own record format -----------------------------------------------------

def iri_safety():
    run = Run(s.CORE)
    run.go()
    state = run.state
    artifact = copy.copy((state.get("core_artifacts") or state["sparql_artifacts"])[0])
    plan = next(r["plan"] for r in state["constraint_plans"] if r["status"] == "PLANNED")
    semantic = state["semantic_groundings"][0]["semantic_constraint"]
    options = state["request"].options["generation"]
    requirement = artifact["root_shape_iri"][len(options["shape_namespace"]):].split("-")[0]
    damaged = Graph()
    for subject, predicate, obj in artifact["graph"]:
        damaged.add((subject, predicate, URIRef("https://outside.example/foreign") if obj == URIRef(s.AUTHOR) else obj))
    artifact["graph"] = damaged
    validation = validate_artifact(artifact, plan, semantic, shape_namespace=options["shape_namespace"],
                                   requirement=requirement, shape_prefix=options.get("shape_prefix"))
    failing = [c for c in validation["checks"] if c.get("layer") == "IRI_SAFETY" and c["status"] == "FAIL"]
    check("the real validator rejects the foreign IRI", bool(failing))
    check("a real IRI_SAFETY failure is recognised", not iri_safe(validation))
    versions = system_module._versions({**state, "core_artifacts": [artifact], "sparql_artifacts": [],
                                        "constraint_corrections": []}, "C1", [validation], [])
    check("the recorded version is unsafe", bool(versions) and versions[0]["iri_safe"] is False)
    check("best_version never returns it", best_version(versions) is None)


# -- P11-05: a role with no usable term leaves R1 to R3/R4, it does not crash ---------------------------------------

def no_individual():
    text = "Every Book must have an author called Alice."
    links = (AUTHOR_LINK, ("Alice", "INDIVIDUAL", None, ()))
    gap = p.term_gap("C1.M3", role="individual")
    run = p.execute(Run(p.book(text, *links), grounder=[gap]))
    # R4's bounded domain (tests/integration/workflows/test_fallback_admission.py B): sh:minCount 1 over ex:author would drop "called Alice",
    # so R4 abstains; the constraint is FAILED, the abstention recorded — no crash, no weaker Shape.
    def abstained(run):
        drafts = run.state.get("hitl_drafts") or []
        return run.result.status == "FAILED" and not p.paths(run) and [d["reason_code"] for d in drafts] == [
            "unsupported_fallback_semantics"] and "called" in (drafts[0].get("detail") or "")
    check("automatic: no individual in the ontology: recovery tried, R4 abstains on 'called Alice', FAILED, no crash",
          abstained(run))

    run = h.hitl(Run(p.book(text, *links), grounder=[gap]))
    check("hitl: the question opens, offering no invented candidate",
          h.pending(run)["request_type"] == "clarify_term" and not h.pending(run)["options"])
    h.answer(run, action="decline")
    check("hitl: declining it goes on to recovery, where R4 abstains the same way: FAILED, recorded",
          abstained(run))


# -- P11-06: vacuity means entailed by the target, nothing more -----------------------------------------------------

def meaning(*nodes, kind="SUBJECTS_OF", iri=s.AUTHOR):
    def node(entry):
        return {**entry, "path": {"steps": [{"property_iri": iri, "inverse": kind == "OBJECTS_OF"}]}}
    expression = node(nodes[0]) if len(nodes) == 1 else {"kind": "LOGICAL", "operator": "AND", "operands": [node(n) for n in nodes]}
    return {"focus": {"kind": kind, "entity_iri": iri}, "expression": expression}


def shape(*properties, predicate=SH.targetSubjectsOf):
    graph, root = Graph(), URIRef("urn:text2shacl:generated-shapes:r")
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add((root, predicate, URIRef(s.AUTHOR)))
    for entries in properties:
        node = BNode()
        graph.add((root, SH.property, node))
        graph.add((node, SH.path, URIRef(s.AUTHOR)))
        for key, value in entries.items():
            graph.add((node, SH[key], value))
    return {"graph": graph, "root_shape_iri": str(root)}


def vacuity():
    one = {"kind": "CARDINALITY", "min_count": 1}
    check("existence on the target's own property is vacuous", vacuous_target(meaning(one)))
    check("on the inverse too", vacuous_target(meaning(one, kind="OBJECTS_OF")))
    check("only existence tests in an AND are vacuous", vacuous_target(meaning(one, {"kind": "CARDINALITY", "min_count": 1})))
    check("a required value is not vacuous", not vacuous_target(meaning({"kind": "REQUIRED_VALUE", "value": {"iri": "x"}})))
    check("a count above one is not vacuous", not vacuous_target(meaning({"kind": "CARDINALITY", "min_count": 2})))
    check("exactly one is not vacuous", not vacuous_target(meaning({"kind": "CARDINALITY", "min_count": 1, "max_count": 1})))
    check("an AND with a real restriction is not vacuous",
          not vacuous_target(meaning(one, {"kind": "CARDINALITY", "max_count": 3})))

    check("the floor refuses a lone existence test", not faithfulness_floor(shape({"minCount": Literal(1)})))
    check("the floor keeps a required value", faithfulness_floor(shape({"hasValue": URIRef(EX + "Alice")})))
    check("the floor keeps a count above one", faithfulness_floor(shape({"minCount": Literal(2)})))
    check("the floor keeps existence with a bound", faithfulness_floor(shape({"minCount": Literal(1), "maxCount": Literal(1)})))
    check("the floor keeps a further property shape", faithfulness_floor(shape({"minCount": Literal(1)}, {"maxCount": Literal(3)})))

    def at_least_two(messages):
        return {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 2,
                                                     "path": [{"property": p.property_ref(messages)}]}}
    run = Run(p.kit("It must have at least 2 authors.", AUTHOR_LINK), grounder=[at_least_two])
    run.request = dataclasses.replace(run.request, target=RequestedTarget(iri=s.AUTHOR, kind="SUBJECTS_OF"))
    p.execute(run)
    check("a meaningful constraint on a configured SUBJECTS_OF target is READY", run.result.status == "READY")
    check("and it does test the data", not conforms(run, f"ex:b1 <{s.AUTHOR}> ex:bob ."))


def configured_vacuous():
    run = Run(p.kit("It must have an author.", AUTHOR_LINK), grounder=[p.has_property])
    run.request = dataclasses.replace(run.request, target=RequestedTarget(iri=s.AUTHOR, kind="SUBJECTS_OF"))
    p.execute(run)
    selection = run.state["ontology_target_selections"][0]["selection"]
    check("a truly vacuous constraint never replaces a configured target",
          selection["source"] == "configured" and selection["target"]["uri"] == s.AUTHOR)
    vacuity = [r for r in run.result.details.get("reviews") or [] if r["kind"] == "INTERPRETATION"
               and r["params"]["reason"] == "VACUOUS_CONFIGURED_TARGET"]
    check("it still yields the real Shape, on that target, with the vacuity recorded (a configured decision, "
          "so a Review without an Assumption and a completion reason, never an INTERPRETATION Assumption)",
          run.result.status == "REVIEW_REQUIRED" and "targetSubjectsOf" in run.result.shape and "INTERPRETATION" not in kinds(run)
          and run.result.details["completion"]["coverage"]["C1"]["status"] == "CONTRIBUTED"
          and [(r["source_kind"], r["assumption_ids"]) for r in vacuity] == [("CONFIGURED_TARGET", [])]
          and not [a for a in run.state.get("semantic_assumptions") or [] if a["kind"] == "INTERPRETATION"]
          and ("COMPLETION", "vacuous_configured_target") in {(r["stage"], r["code"]) for r in run.result.review_reasons})

    bad = {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": "X99"}]}}
    refusal = {"status": "FAILED", "constraint_id": "C1", "reason_code": "ambiguous_semantics", "detail": None}
    run = Run(p.kit("It must have an author.", AUTHOR_LINK), grounder=[bad, bad]).script("hitl_draft_fallback", refusal)
    run.request = dataclasses.replace(run.request, target=RequestedTarget(iri=s.AUTHOR, kind="SUBJECTS_OF"))
    p.execute(run)
    check("R4 also keeps a configured target when its reading is vacuous",
          run.state["ontology_target_selections"][0]["selection"]["source"] == "configured"
          and run.result.status == "REVIEW_REQUIRED" and "targetSubjectsOf" in run.result.shape
          and run.result.details["completion"]["coverage"]["C1"]["status"] == "CONTRIBUTED")


# -- P11-07: constant filters, and P11-08: static bindings ----------------------------------------------------------

def inert_queries():
    for name, query in (("a builtin on a constant", f"$this <{PROPERTY}> ?v FILTER(!isIRI(<{PROPERTY}>))"),
                        ("a variable-free comparison through a builtin", f'$this <{PROPERTY}> ?v FILTER(STRLEN("") > 0)'),
                        ("a non-deterministic builtin", f"$this <{PROPERTY}> ?v FILTER(RAND() > 2)"),
                        ("a filter over a BIND constant", f"$this <{PROPERTY}> ?v BIND(false AS ?f) FILTER(?f)")):
        check(f"inert: {name}", "query_inert" in codes(query))
    for name, query in (("a chain of BIND aliases", f"$this <{PROPERTY}> ?v BIND(false AS ?a) BIND(?a AS ?f) FILTER(?f)"),
                        ("a BIND of a constant expression", f"$this <{PROPERTY}> ?v BIND(!true AS ?f) FILTER(?f)"),
                        ("a constant a subquery projects",
                         f"$this <{PROPERTY}> ?v {{ SELECT ?f WHERE {{ BIND(false AS ?f) }} }} FILTER(?f)")):
        check(f"inert: {name}", "query_inert" in codes(query))
    check("not inert: an outer filter on data, whatever a subquery binds to the same name, unprojected",
          "query_inert" not in codes(f"$this <{PROPERTY}> ?v BIND(?v > 1 AS ?f) {{ SELECT $this WHERE {{ BIND(false AS ?f) }} }} FILTER(?f)"))
    check("inert: an alias chain inside EXISTS", "query_inert" in codes(
        f"$this <{PROPERTY}> ?v FILTER EXISTS {{ $this <{PROPERTY}> ?x BIND(false AS ?a) BIND(?a AS ?f) FILTER(?f) }}"))
    check("not inert: a UNION branch computes the filter's variable from data", "query_inert" not in codes(
        f"{{ $this <{PROPERTY}> ?v BIND(false AS ?f) }} UNION {{ $this <{PROPERTY}> ?v BIND(?v > 1 AS ?f) }} FILTER(?f)"))
    def with_local(name):
        return (f"FILTER EXISTS {{ $this <{PROPERTY}> ?value FILTER(?value > 1) }} "
                f"{{ SELECT DISTINCT $this WHERE {{ $this <{CLASS}> ?other BIND(1 AS ?{name}) FILTER(?other > ?{name}) }} }}")
    check("not inert: an EXISTS filter on data, whatever a subquery binds to the same name",
          "query_inert" not in codes(with_local("value")) and "query_inert" not in codes(with_local("threshold")))
    # VALUES is already a forbidden query form for writers; the floor also reads a query with no preflight in front of it.
    check("inert, for the floor: a filter over a VALUES constant",
          query_inert(f"SELECT $this WHERE {{ VALUES ?f {{ false }} $this <{PROPERTY}> ?v FILTER(?f) }}"))
    check("not inert: a VALUES variable that also joins the data",
          not query_inert(f"SELECT $this WHERE {{ VALUES ?v {{ 1 }} $this <{PROPERTY}> ?v FILTER(?v > 0) }}"))
    for name, query in (("a builtin on data", f"$this <{PROPERTY}> ?v FILTER(!isIRI(?v))"),
                        ("an EXISTS with constant terms depends on the graph",
                         f"$this <{PROPERTY}> ?v FILTER NOT EXISTS {{ <{CLASS}> <{PROPERTY}> ?v }}"),
                        ("an EXISTS with no variable depends on the graph",
                         f"$this <{PROPERTY}> ?v FILTER EXISTS {{ <{CLASS}> <{PROPERTY}> <{CLASS}> }}")):
        check(f"not inert: {name}", "query_inert" not in codes(query))

    query = f"SELECT DISTINCT $this WHERE {{ $this <{s.AUTHOR}> ?a FILTER(!isIRI(<{s.AUTHOR}>)) }}"
    bad = {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": "X99"}]}}
    reply = {"status": "DRAFTED", "constraint_id": "C1", "select_query": query, "used_iris": [s.AUTHOR],
             "summary": "An author is required", "uncertainties": []}
    run = Run(s.CORE, grounder=[bad, bad]).script("hitl_draft_fallback", reply, reply)
    p.execute(run)
    check("R3: a query that can never report a violation is not the contribution", "isIRI" not in run.result.shape
          and p.paths(run) == {s.AUTHOR} and not conforms(run, "ex:b1 a ex:Book ."))


def roles_through_bindings():
    for name, query in (("BIND into a predicate", f"BIND(<{CLASS}> AS ?p) $this ?p ?v"),
                        ("BIND into a class position", f"$this <{TYPE}> ?c BIND(<{PROPERTY}> AS ?c)"),
                        ("a subquery binding", f"{{ SELECT ?p WHERE {{ BIND(<{CLASS}> AS ?p) }} }} $this ?p ?v")):
        check(f"role refused: {name}", "term_role_position" in codes(query, term_roles=ROLES))
    for name, query in (("a chain of aliases into a predicate", f"BIND(<{CLASS}> AS ?a) BIND(?a AS ?p) $this ?p ?v"),
                        ("a projected subquery alias", f"{{ SELECT ?p WHERE {{ BIND(<{CLASS}> AS ?a) BIND(?a AS ?p) }} }} $this ?p ?v"),
                        ("a constant expression into a predicate", f"BIND(COALESCE(<{CLASS}>) AS ?p) $this ?p ?v")):
        check(f"role refused: {name}", "term_role_position" in codes(query, term_roles=ROLES))
    check("role refused: an alias chain inside EXISTS", "term_role_position" in codes(
        f"$this <{PROPERTY}> ?v FILTER EXISTS {{ BIND(<{CLASS}> AS ?a) BIND(?a AS ?p) $this ?p ?x }}", term_roles=ROLES))
    for name, expression in (("IF", f"IF(true, <{PROPERTY}>, <{CLASS}>)"), ("COALESCE", f"COALESCE(<{PROPERTY}>, <{CLASS}>)")):
        check(f"role accepted: {name} returns the property, not its unused operand", "term_role_position" not in codes(
            f"BIND({expression} AS ?p) FILTER NOT EXISTS {{ $this ?p ?v }}", term_roles=ROLES))
    check("role refused: IF returns the class", "term_role_position" in codes(
        f"BIND(IF(false, <{PROPERTY}>, <{CLASS}>) AS ?p) $this ?p ?v", term_roles=ROLES))
    check("role accepted: a subquery's own variable says nothing about the outer one", "term_role_position" not in codes(
        f"BIND(<{PROPERTY}> AS ?p) $this ?p ?v . {{ SELECT $this ?c WHERE {{ BIND(<{CLASS}> AS ?p) ?c <{TYPE}> ?p }} }}", term_roles=ROLES))
    for name, query in (("VALUES into a predicate", f"VALUES ?p {{ <{CLASS}> }} $this ?p ?v"),
                        ("VALUES into a class position", f"VALUES ?c {{ <{PROPERTY}> }} $this <{TYPE}> ?c")):
        issues = semantic_query_issues(f"SELECT DISTINCT $this WHERE {{ {query} }}", term_roles=ROLES)
        check(f"role refused, by the shared check: {name}", "term_role_position" in issues)
    for name, query in (("a property bound to a predicate", f"BIND(<{PROPERTY}> AS ?p) $this ?p ?v"),
                        ("a class bound to a class position", f"$this <{TYPE}> ?c BIND(<{CLASS}> AS ?c)"),
                        ("a variable predicate with no binding", f"$this ?p ?v FILTER(?p = <{PROPERTY}>)")):
        check(f"role accepted: {name}", "term_role_position" not in codes(query, term_roles=ROLES))

    evidence = query_evidence(terms=[{"uri": CLASS, "entity_types": ["class"]},
                                     {"uri": PROPERTY, "entity_types": ["object_property"]},
                                     {"uri": "https://example.org/i", "entity_types": ["individual"]}])
    check("roles come from the authorized terms, whatever the bounded context kept",
          evidence["term_roles"][CLASS] == {"class"} and evidence["term_roles"][PROPERTY] == {"object_property"}
          and evidence["term_roles"]["https://example.org/i"] == {"individual"})
    configured = query_evidence(terms=[{"uri": PROPERTY, "entity_types": [], "role": "property"}])
    check("a configured term's role counts, with no entity types", configured["term_roles"][PROPERTY] == {"property"})
    check("hence a configured property cannot be a class",
          "term_role_position" in codes(f"$this <{PROPERTY}> ?v . ?v <{TYPE}> <{PROPERTY}>", term_roles=configured["term_roles"]))
    check("hence a class outside the context cannot be a predicate",
          "term_role_position" in codes(f"$this <{CLASS}> ?v", term_roles=evidence["term_roles"]))
    check("rdf:value's own type is a property role",
          "term_role_position" not in codes(f"$this <{PROPERTY}> ?v", term_roles={PROPERTY: {"rdf_property"}}))


def writers_use_authorized_roles():
    """Every query writer with no decided path to read gets roles from the constraint's authorized terms."""
    from text2shacl.generation import corrector
    from text2shacl.generation.direct_sparql import synthesizer as direct_sparql_synthesizer
    from text2shacl.generation import hitl_draft_fallback
    import tests.integration.workflows.test_critic_corrector_contracts as contracts
    import tests.unit.generation.test_decided_terms as decided

    def spying(module, flow):
        seen, real = [], module.query_evidence
        def spy(**kwargs):
            seen.append(kwargs.get("terms"))
            return real(**kwargs)
        module.query_evidence = spy
        try:
            flow()
        finally:
            module.query_evidence = real
        return any(terms and any(t["uri"] == s.AUTHOR for t in terms) for terms in seen)

    bad = {"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1, "path": [{"property": "X99"}]}}
    refusal = {"status": "FAILED", "constraint_id": "C1", "reason_code": "ambiguous_semantics", "detail": None}
    check("R3 passes the authorized terms", spying(
        hitl_draft_fallback, lambda: p.execute(Run(s.CORE, grounder=[bad, bad]).script("hitl_draft_fallback", refusal))))
    check("direct synthesis passes the authorized terms", spying(direct_sparql_synthesizer, decided.direct_retrieval))
    check("the Corrector passes the authorized terms", spying(corrector, contracts.interpretation_only_correction))


# -- P11-09: no literal gets through by being short -----------------------------------------------------------------

def short_literals():
    check("a one-character value needs evidence", "query_literals_accounted" in codes(f'$this <{PROPERTY}> ?v FILTER(?v = "x")'))
    check("characters cannot compose a value",
          "query_literals_accounted" in codes(f'$this <{PROPERTY}> ?v FILTER(STR(?v) = CONCAT("g", "o", "l", "d"))'))
    check("a written one-character value is accepted",
          not codes(f'$this <{PROPERTY}> ?v FILTER(?v = "x")', accounted_texts=['grade must be x']))
    check("an empty string needs no evidence", not codes(f'$this <{PROPERTY}> ?v FILTER(STR(?v) != "")'))
    check("a whitespace separator needs no evidence",
          not codes(f'$this <{PROPERTY}> ?v FILTER(CONTAINS(STR(?v), " "))'))


def main():
    gap_composition()
    qname_terms()
    booleans()
    booleans_elsewhere()
    iri_safety()
    no_individual()
    vacuity()
    configured_vacuous()
    inert_queries()
    roles_through_bindings()
    writers_use_authorized_roles()
    short_literals()
    failed = len(CHECKS) - sum(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    assert not failed


if __name__ == "__main__":
    main()
