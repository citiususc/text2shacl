"""A characterization of the structural capabilities of Ontology Context. Two kinds of check live here:

* ``check``: a required architectural invariant (typed structure, no blank-node identifier, evidence only, no inference).
* ``limit``: an accepted current limitation, printed as such. It says what is true today and why nothing relies on more,
  never what must stay true: whoever closes one, with evidence for it, changes its check on purpose.

Real catalog, reader, registry, service, retrieval and Linker; scripted models only. No provider, no benchmark.

    python tests/unit/understanding/test_ontology_context_structural_audit.py
"""

import dataclasses
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import Graph  # noqa: E402
from rdflib.namespace import OWL, RDF, RDFS  # noqa: E402

import tests.unit.understanding.test_ontology_linker_context as L  # noqa: E402

from text2shacl.understanding.context.initial_retrieval import retrieve_context  # noqa: E402
from text2shacl.ontology.catalog import build_ontology_catalog  # noqa: E402
from text2shacl.understanding.context.consultation import (  # noqa: E402
    Consultation,
    ContextLimitExceeded,
    ContextPort,
    ContextRequestRejected,
    reference_table,
)
from text2shacl.understanding.context.registry import (  # noqa: E402
    OPERATION_NAMES,
    default_operation_registry,
    requester_allowed,
    validate_operation_request,
)
from text2shacl.understanding.context.service import execute_context_request  # noqa: E402
from text2shacl.understanding.linking.agent import LinkerModelOutputError, link_mention  # noqa: E402
from text2shacl.ontology.schema_reader import OntologySchemaReader  # noqa: E402

CHECKS = []
EX = "http://example.org/"
ONTOLOGY = """
@prefix ex: <http://example.org/> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .

ex:Person a owl:Class . ex:Employee a owl:Class ; rdfs:subClassOf ex:Person .
ex:Professor a owl:Class ; rdfs:subClassOf ex:Employee ,
    [ a owl:Restriction ; owl:onProperty ex:teaches ; owl:someValuesFrom ex:Course ] ,
    [ a owl:Restriction ; owl:onProperty ex:worksFor ; owl:maxQualifiedCardinality "1"^^xsd:nonNegativeInteger ;
      owl:onClass ex:Dept ] ,
    [ a owl:Restriction ; owl:onProperty [ owl:inverseOf ex:supervises ] ; owl:allValuesFrom ex:Dean ] ,
    [ a owl:Restriction ; owl:onProperty ex:status ; owl:hasValue "active" ] .
ex:Course a owl:Class . ex:Dept a owl:Class . ex:Dean a owl:Class . ex:University a owl:Class . ex:Student a owl:Class .
ex:teaches a owl:ObjectProperty . ex:worksFor a owl:ObjectProperty . ex:supervises a owl:ObjectProperty .
ex:status a owl:DatatypeProperty . ex:partOf a owl:ObjectProperty . ex:enrolledIn a owl:ObjectProperty .
ex:Student rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:enrolledIn ; owl:someValuesFrom ex:Dept ] .
ex:Dept rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:partOf ; owl:someValuesFrom ex:University ] .

ex:Margherita a owl:Class ; owl:equivalentClass [ owl:intersectionOf ( ex:Pizza
    [ a owl:Restriction ; owl:onProperty ex:hasTopping ; owl:someValuesFrom ex:Tomato ] ) ] .
ex:Pizza a owl:Class ; rdfs:subClassOf ex:Food . ex:Food a owl:Class . ex:Tomato a owl:Class .
ex:hasTopping a owl:ObjectProperty .
ex:NotPizza a owl:Class ; owl:equivalentClass [ owl:complementOf ex:Pizza ] .
ex:Parent a owl:Class ; owl:unionOf ( ex:Mother ex:Father ) . ex:Mother a owl:Class . ex:Father a owl:Class .
ex:Color a owl:Class ; owl:oneOf ( ex:red ex:green ) . ex:red a ex:Color . ex:green a ex:Color .
ex:Size a owl:Class ; owl:equivalentClass [ owl:oneOf ( "S" "M" ) ] .

ex:name a owl:DatatypeProperty ; rdfs:domain [ owl:unionOf ( ex:Person ex:Dept ) ] ; rdfs:range xsd:string .
ex:owner a owl:ObjectProperty ; rdfs:domain [ owl:intersectionOf ( ex:Person ex:Employee ) ] ; rdfs:range ex:Person .
ex:age a owl:DatatypeProperty ; rdfs:range [ a rdfs:Datatype ; owl:onDatatype xsd:integer ;
    owl:withRestrictions ( [ xsd:minInclusive 0 ] ) ] .
ex:hasParent a owl:ObjectProperty .
ex:hasGrandparent a owl:ObjectProperty ; owl:propertyChainAxiom ( ex:hasParent ex:hasParent ) .
ex:taughtBy a owl:ObjectProperty , owl:FunctionalProperty ; owl:inverseOf ex:teaches ; rdfs:subPropertyOf ex:relatedTo ;
    owl:equivalentProperty ex:instructedBy ; owl:propertyDisjointWith ex:takenBy .
ex:relatedTo a owl:ObjectProperty . ex:instructedBy a owl:ObjectProperty . ex:takenBy a owl:ObjectProperty .

ex:Cat a owl:Class ; owl:disjointWith ex:Dog . ex:Dog a owl:Class . ex:Fish a owl:Class .
[] a owl:AllDisjointClasses ; owl:members ( ex:Cat ex:Fish ) .
ex:Keyed a owl:Class ; owl:hasKey ( ex:name ) .

ex:BadList a owl:Class ; rdfs:subClassOf [ owl:unionOf _:cell ] . _:cell rdf:first ex:Cat ; rdf:rest _:cell .
ex:BrokenList a owl:Class ; rdfs:subClassOf [ owl:unionOf [ rdf:first ex:Cat ] ] .
ex:OneMember a owl:Class ; rdfs:subClassOf [ owl:unionOf ( ex:Cat ) ] .
ex:BadRestr a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:teaches ] .
ex:TwoKinds a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:teaches ;
    owl:someValuesFrom ex:Course ; owl:allValuesFrom ex:Course ] .
ex:NAry a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperties ( ex:teaches ex:worksFor ) ;
    owl:someValuesFrom xsd:string ] .
ex:Twin a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:teaches ; owl:someValuesFrom ex:Course ] ,
                    [ a owl:Restriction ; owl:onProperty ex:teaches ; owl:someValuesFrom ex:Course ] .
"""
ALL_AXIOMS = ["subclass_of_expression", "equivalent_class_expression", "restriction", "one_of", "disjoint_with",
              "datatype_definition"]
GRAPH = Graph().parse(data=ONTOLOGY, format="turtle")
CATALOG = build_ontology_catalog(GRAPH)
READER = OntologySchemaReader(GRAPH, CATALOG)
REGISTRY = default_operation_registry()
BLANK_NODE_ID = re.compile(r"\bN[0-9a-f]{32}\b|_:")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def limit(name, condition):
    check(f"accepted limitation: {name}", condition)


def uris(*names):
    return [EX + name for name in names]


def effective(operation, parameters, requester="semantic_grounder", validate=True):
    sources = {name: "agent" for name in parameters}
    if validate:
        validated = validate_operation_request(operation, parameters, REGISTRY)
        parameters, sources = validated["parameters"], validated["parameter_sources"]
    return {"request_id": "Q1", "execution_id": "X1", "constraint_id": "C1", "requester": requester,
            "ontology_ref": {"snapshot_id": "snap-1", "filename": "t.ttl", "format": "turtle"},
            "budget": {"call_index": 1, "remaining_calls": 0}, "request_type": operation, "purpose": "audit",
            "parameters": parameters, "parameter_sources": sources, "alias_resolution": {}}


def run(operation, requester="semantic_grounder", reader=READER, **parameters):
    return execute_context_request(effective(operation, parameters, requester), catalog=reader.catalog,
                                   schema_reader=reader)


def axioms(*names, types=ALL_AXIOMS):
    return run("get_axioms", entity_uris=uris(*names), axiom_types=types)


def warned(response, *fragments):
    return any(all(fragment in warning["message"] for fragment in fragments) for warning in response["warnings"])


def restrictions_of(response):
    return {result["expression"]["on_property"]["uri"][len(EX):]: result["expression"]
            for result in response["results"] if result["expression"]["expression_type"] == "restriction"}


# --- the anonymous expressions the operations state -------------------------------------------------------------

def expansion_checks():
    found = restrictions_of(run("get_axioms", entity_uris=uris("Professor")))
    check("restriction, default get_axioms: someValuesFrom with its property and filler, as structure",
          found["teaches"]["restriction_type"] == "some_values_from" and found["teaches"]["filler"]["uri"] == EX + "Course")
    check("restriction: a qualified cardinality keeps its count and its owl:onClass",
          found["worksFor"]["restriction_type"] == "max_cardinality" and found["worksFor"]["cardinality"] == 1
          and found["worksFor"]["qualifier"] == "on_class" and found["worksFor"]["filler"]["uri"] == EX + "Dept")
    check("restriction: owl:onProperty [ owl:inverseOf p ] is stated as an inverse of p",
          found["supervises"]["on_property"] == {"uri": EX + "supervises", "inverse": True})
    check("restriction: owl:hasValue with its literal",
          found["status"]["restriction_type"] == "has_value" and found["status"]["filler"]["lexical_form"] == "active")
    defined = {result["subject"][len(EX):]: result["expression"]
               for result in axioms("Margherita", "NotPizza", "Color", "Size")["results"]}
    check("intersection: operands in order, a named class and a nested restriction",
          defined["Margherita"]["expression_type"] == "intersection"
          and defined["Margherita"]["operands"][0]["uri"] == EX + "Pizza"
          and defined["Margherita"]["operands"][1]["on_property"]["uri"] == EX + "hasTopping")
    check("complement: its operand", defined["NotPizza"]["operand"]["uri"] == EX + "Pizza")
    check("enumeration: named members, and literal members, as members",
          [m["uri"] for m in defined["Color"]["members"]] == uris("red", "green")
          and [m["lexical_form"] for m in defined["Size"]["members"]] == ["S", "M"])
    declared = run("get_property_structure", property_uris=uris("name", "age"), include=["domain", "range"])["results"]
    check("domain: a union as operands, never flattened; range: a datatype restriction with its facets",
          declared[0]["domain_declarations"][0]["expression"]["expression_type"] == "union"
          and declared[1]["range_declarations"][0]["expression"]["facets"][0]["value"]["lexical_form"] == "0")
    hierarchy = run("get_hierarchy", entity_uris=uris("Professor"), hierarchy_kind="class")
    check("get_hierarchy returns the same restrictions as edges of the start, and its superclass's edges at depth 2",
          sum(edge["object"]["expression_type"] == "restriction" for edge in hierarchy["results"]) == 4
          and (EX + "Employee", EX + "Person", 2) in [(e["subject"], e["object"].get("uri"), e["depth"])
                                                      for e in hierarchy["results"]])
    around = run("get_neighborhood", entity_uris=uris("Professor"), direction="outgoing")
    check("get_neighborhood states a restriction as an {expression} object, with no fact key",
          sum("expression" in t["object"] and t["fact_key"] is None for t in around["results"]) == 4)


def blank_node_checks():
    responses = [axioms("Professor", "Margherita", "BadList", "NAry"),
                 run("get_hierarchy", entity_uris=uris("Professor", "Margherita"), hierarchy_kind="class"),
                 run("get_neighborhood", entity_uris=uris("Professor", "Student"), direction="both"),
                 run("find_connections", source_uris=uris("Professor"), target_uris=uris("Course")),
                 run("get_property_structure", property_uris=uris("name", "age", "hasGrandparent"),
                     include=["domain", "range", "property_chains"])]
    check("no response carries a blank node's identifier: nothing a model could ask for again",
          not any(BLANK_NODE_ID.search(json.dumps(response)) for response in responses))
    refused = validate_or_code("describe_entities", {"entity_uris": ["_:b0"]})
    check("a blank node cannot be asked for: it is no entity_uri", refused is not None)


def validate_or_code(operation, parameters):
    try:
        validate_operation_request(operation, parameters, REGISTRY)
    except Exception as exc:  # the registry's own refusal
        return getattr(exc, "code", type(exc).__name__)
    return None


# --- malformed structure, RDF lists ------------------------------------------------------------------------------

def malformed_checks():
    response = axioms("BadList", "BrokenList", "OneMember", "BadRestr", "TwoKinds", "NAry")
    kinds = {result["subject"][len(EX):]: result["expression"] for result in response["results"]}
    check("malformed forms are stated as unsupported, each with why; none raises and none is guessed",
          all(kinds[name]["expression_type"] == "unsupported" for name in ("BadList", "BrokenList", "OneMember",
                                                                           "BadRestr", "TwoKinds", "NAry")))
    check("a cyclic RDF list, a broken one and a one-member union are named as such",
          "is cycle" in kinds["BadList"]["construct"] and "is malformed" in kinds["BrokenList"]["construct"]
          and "1 member" in kinds["OneMember"]["construct"])
    check("a restriction with no kind, with several and an n-ary one are not read",
          "no supported restriction kind" in kinds["BadRestr"]["construct"]
          and "several restriction kinds" in kinds["TwoKinds"]["construct"] and "owl:onProperties" in kinds["NAry"]["construct"])
    check("unsupported is partial with a warning per entity, not a truncation",
          response["status"] == "partial" and not response["metadata"]["truncated"]
          and warned(response, "could not be read") and len(response["warnings"]) == 6)
    twins = axioms("Twin")
    check("two asserted restrictions that read alike stay two: no key merges them",
          len(twins["results"]) == 2 and all(result["fact_key"] is None for result in twins["results"]))


def list_checks():
    first, rest = str(RDF.first), str(RDF.rest)
    raw = run("get_neighborhood", entity_uris=uris("Cat"), predicate_filters=[first, rest])
    check("rdf:first and rdf:rest never appear as triples, even asked for by name: counted and warned about",
          raw["status"] == "empty" and raw["results"] == [] and warned(raw, "list's encoding"))
    check("nor as a path", run("find_connections", source_uris=uris("Cat"), target_uris=uris("Fish"),
                               allowed_predicates=[first, rest])["results"] == [])
    relation = run("check_relation", subject_uri=EX + "Cat", predicate_uri=first, object={"uri": EX + "Cat"})
    check("nor as a relation", relation["results"][0]["relation_status"] == "not_found")
    everything = json.dumps([axioms("Margherita", "Color"), run("get_property_structure", property_uris=uris(
        "hasGrandparent", "name"), include=["domain", "property_chains"])])
    check("what a list states comes as members, operands or a chain: no rdf:first, rdf:rest or rdf:nil anywhere",
          not any(term in everything for term in (first, rest, str(RDF.nil))))
    chain = run("get_property_structure", property_uris=uris("hasGrandparent"), include=["property_chains"])
    check("owl:propertyChainAxiom is exposed as written, in order, and on request only",
          chain["results"][0]["property_chains"] == [[{"uri": EX + "hasParent", "inverse": False}] * 2]
          and "property_chains" not in run("get_property_structure", property_uris=uris("hasGrandparent"))["results"][0])


# --- the limits the audit classified, with the invariants beside them -----------------------------------------------------------------------------

def walk_limit_checks():
    walk = run("get_hierarchy", entity_uris=uris("Margherita"), hierarchy_kind="class", max_depth=5)
    limit("get_hierarchy: an anonymous object ends the walk, without a warning: its named operand is shown, not walked",
         [edge["depth"] for edge in walk["results"]] == [1] and walk["status"] == "success"
         and EX + "Food" not in json.dumps(walk))
    around = run("get_neighborhood", entity_uris=uris("Person"))
    limit("get_neighborhood: a class that is only a union's or intersection's member does not see that domain's property",
         EX + "name" not in json.dumps(around["results"]) and around["warnings"] == [])
    limit("get_neighborhood: asking owl:onProperty of a property counts what it cannot state, and states nothing",
         warned(run("get_neighborhood", entity_uris=uris("teaches"), predicate_filters=[str(OWL.onProperty)]),
                "anonymous subject"))

    def connect(source, target, **options):
        return run("find_connections", source_uris=uris(source), target_uris=uris(target), **options)

    named = connect("Professor", "Course")
    limit("find_connections: no path through a restriction; a warning when the target is named inside it",
         named["status"] == "empty" and warned(named, "may pass through an anonymous node"))
    limit("find_connections: the same pair the other way round: empty, and no warning (the source holds no triple)",
         connect("Course", "Professor")["warnings"] == [] and connect("Course", "Professor")["status"] == "empty")
    far = connect("Student", "University", max_hops=5)
    limit("find_connections: a target beyond two restrictions: empty, and no warning (it is named in neither of the "
         "source's expressions)", far["status"] == "empty" and far["warnings"] == [])
    check("find_connections: a structural hub is no way through: two classes do not meet at owl:Class",
          connect("Course", "Dept", max_hops=5)["results"] == [])
    check("find_connections: a structural term may be the target", run(
        "find_connections", source_uris=uris("Course"), target_uris=[str(OWL.Class)])["status"] == "success")
    check("find_connections: fewest hops, each step a keyed asserted triple",
          [[step["object"] for step in path["steps"]] for path in connect("Professor", "Person")["results"]]
          == [uris("Employee", "Person")])


def axiom_limit_checks():
    named_union = axioms("Parent")
    limit("get_axioms: a named subject's owl:unionOf is warned about, not stated",
         named_union["status"] == "empty" and warned(named_union, "axioms not stated", "unionOf"))
    limit("get_axioms: owl:hasKey is warned about, not stated", warned(axioms("Keyed"), "hasKey"))
    disjoint = axioms("Cat", "Fish")
    check("get_axioms: owl:disjointWith is stated when asked for",
          [(r["axiom_type"], r["expression"]["uri"]) for r in disjoint["results"]] == [("disjoint_with", EX + "Dog")])
    check("get_axioms: owl:disjointWith is not among the defaults", run("get_axioms", entity_uris=uris("Cat"))["results"] == [])
    limit("get_axioms: owl:AllDisjointClasses is not read and not warned about, only the scope note says so",
         not any("AllDisjoint" in w["message"] for w in disjoint["warnings"])
         and EX + "Fish" not in json.dumps(disjoint["results"]) and "owl:AllDisjointClasses is not read"
         in disjoint["metadata"]["scope_note"])
    limit("get_axioms: a superclass's axioms are not inherited", axioms("Employee")["results"] == [])


def retrieval_is_not_reasoning_checks():
    def status(subject, predicate, obj):
        return run("check_relation", subject_uri=EX + subject, predicate_uri=str(predicate),
                   object={"uri": EX + obj})["results"][0]["relation_status"]

    check("check_relation: an asserted triple is asserted", status("Professor", RDFS.subClassOf, "Employee") == "asserted")
    check("check_relation: a transitive subclass is not_found, no closure",
          status("Professor", RDFS.subClassOf, "Person") == "not_found")
    check("check_relation: the inverse reading of an asserted triple is not_found, no symmetry",
          status("teaches", OWL.inverseOf, "taughtBy") == "not_found" and status("taughtBy", OWL.inverseOf, "teaches") == "asserted")
    check("check_relation: a subproperty's triple does not hold for its superproperty, an equivalent's neither",
          status("taughtBy", RDFS.subPropertyOf, "instructedBy") == "not_found")
    refused = execute_context_request(effective("check_relation", {
        "subject_uri": EX + "Professor", "predicate_uri": str(RDFS.subClassOf), "object": {"uri": EX + "Person"},
        "evidence_scope": "entailed"}, validate=False), catalog=CATALOG, schema_reader=READER)
    check("check_relation: the entailed scope is refused, nothing answers it",
          refused["status"] == "error" and refused["error"]["code"] == "unsupported_parameter_value")
    check("find_properties: no hierarchy: a domain on the superclass does not match the subclass; a union member does, an "
          "intersection member does not",
          run("find_properties", "ontology_linker", domain_uris=uris("Employee"))["results"] == []
          and [r["property_uri"] for r in run("find_properties", "ontology_linker", domain_uris=uris("Person"))["results"]]
          == uris("name"))
    check("find_properties: a property used only in restrictions has no match: it reads declarations",
          run("find_properties", "ontology_linker", domain_uris=uris("Professor"))["status"] == "empty")
    structure = run("get_property_structure", property_uris=uris("taughtBy"),
                    include=["domain", "range", "inverse_of", "characteristics", "sub_properties", "super_properties",
                             "equivalent_properties", "disjoint_properties"])["results"][0]
    check("get_property_structure: the inverse's domain and range are not carried over: asserted only",
          structure["domain_declarations"] == [] and structure["range_declarations"] == []
          and structure["inverse_of"] == uris("teaches") and structure["characteristics"] == ["functional"])


# --- what Initial Context already reads, and what it leaves out -------------------------------------------------

def initial(*names):
    anchors = {EX + name: [(("kind", "link"),)] for name in names}
    entities, facts, truncation = retrieve_context(GRAPH, anchors)
    return {entity["iri"] for entity in entities}, facts, truncation


def initial_context_checks():
    entities, facts, _ = initial("Student", "University")
    check("Initial Context crosses restrictions: from Student it reaches Dept and its restriction naming University",
          set(uris("enrolledIn", "Dept", "partOf")) <= entities
          and any(f["subject"] == EX + "Dept" and f["expression"]["on_property"] == EX + "partOf" for f in facts))
    entities, facts, _ = initial("Margherita")
    check("Initial Context crosses an intersection: Pizza, and Pizza's superclass, are evidence",
          EX + "Food" in entities and any(f["subject"] == EX + "Pizza" and f["object"] == EX + "Food" for f in facts))
    _, facts, _ = initial("Person")
    check("Initial Context finds a property whose domain is a union or intersection listing the anchor",
          {EX + "name", EX + "owner"} <= {f["subject"] for f in facts if f["kind"] == "DOMAIN"})
    _, facts, truncation = initial("Professor")
    restricted = {f["expression"]["on_property"] for f in facts if f["expression"]
                  and f["subject"] == EX + "Professor" and f["expression"].get("operator") == "RESTRICTION"}
    limit("Initial Context leaves out a restriction on an inverse and an owl:hasValue, with no truncation to tell: the "
         "on-demand get_axioms states both",
         restricted == set(uris("teaches", "worksFor")) and not truncation["omitted_facts"])
    _, facts, _ = initial("NotPizza")
    limit("Initial Context leaves out a complement: on-demand only", facts == [])
    _, facts, _ = initial("Course", "teaches")
    limit("Reverse lookup, in no mechanism: from a property and the class it restricts onto, the class holding the "
         "restriction is not reached", facts == [])


# --- who may ask, and what an answer allows --------------------------------------------------------------------

ALLOWED = {
    "ontology_linker": {"describe_entities", "compare_entities", "find_properties", "get_hierarchy"},
    "semantic_grounder": {"describe_entities", "get_hierarchy", "get_property_structure", "get_neighborhood",
                          "find_connections", "get_axioms", "check_relation"},

    "direct_sparql_synthesizer": {"describe_entities", "get_hierarchy", "get_property_structure", "find_connections",
                                  "get_axioms", "check_relation"},
    "constraint_critic": {"describe_entities", "get_hierarchy", "get_property_structure", "get_neighborhood",
                          "find_connections", "get_axioms", "check_relation"},
    "corrector": {"describe_entities", "get_hierarchy", "get_property_structure", "get_axioms", "check_relation"},
    "constraint_planner": set(), "ontology_target_selector": set(),
}


def allowlist_checks():
    for requester, operations in ALLOWED.items():
        check(f"allowlist: {requester}: {len(operations)} operations",
              {name for name in OPERATION_NAMES if requester_allowed(name, requester, REGISTRY)} == operations)
    check("nine operations, every one with an executor's result type",
          len(OPERATION_NAMES) == 9 and set(OPERATION_NAMES) == set(REGISTRY.operations))


def authorization_checks():
    port = ContextPort(reader=READER, execution_id="X1", ontology_ref={"snapshot_id": "s", "filename": "t", "format": None},
                       registry=REGISTRY)
    table = reference_table(uris("Professor"), ())
    consultation = Consultation(port, "semantic_grounder", "C1", table)
    call = consultation.read_request({"status": "CONTEXT_REQUEST", "request_type": "get_axioms", "purpose": "audit",
                                      "parameters": {"entity_uris": ["A1"]}})
    view = consultation.run(call)
    discovered = set(view["evidence_only_terms"].values())
    check("a structural discovery is listed as evidence only: its terms are X<n>, none an A<n>",
          set(uris("teaches", "Course", "worksFor", "Dept")) <= discovered
          and all(ref.startswith("X") for ref in view["evidence_only_terms"]))
    check("the table is never extended by an answer", consultation.refs == table)
    try:
        consultation.read_request({"status": "CONTEXT_REQUEST", "request_type": "get_axioms", "purpose": "again",
                                   "parameters": {"entity_uris": ["A1"]}})
        limited = False
    except ContextLimitExceeded:
        limited = True
    check("one request per decision: a discovered term cannot be followed in the same decision", limited)
    fresh = Consultation(port, "semantic_grounder", "C1", table)
    try:
        fresh.read_request({"status": "CONTEXT_REQUEST", "request_type": "get_axioms", "purpose": "follow",
                            "parameters": {"entity_uris": [next(iter(view["evidence_only_terms"]))]}})
        followed = True
    except ContextRequestRejected:
        followed = False
    check("nor in another one: an X<n> of an answer is no reference of a table the code built", not followed)
    created = json.dumps(view)
    check("nothing in an answer names a link, a configured term or an authorized term",
          not any(word in created for word in ("EntityLink", "link_id", "ConfiguredTerm", "authorized_terms")))


# --- the Linker: what its other evidence cannot tell apart ----------------------------------------------------------

LINK_SCOPE = "Every agent must have a licence number."
LINK_MENTION = {**L.MENTION, "text": "agent", "expected_kind": "CLASS",
                "span": {"start": LINK_SCOPE.index("agent"), "end": LINK_SCOPE.index("agent") + 5}}
LINK_ONTOLOGY = """
@prefix ex: <http://example.org/> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:InsuranceAgent a owl:Class ; rdfs:label "agent" ; rdfs:subClassOf ex:Employee .
ex:SoftwareAgent a owl:Class ; rdfs:label "agent" ; rdfs:subClassOf ex:Process .
ex:Employee a owl:Class ; rdfs:label "employee" . ex:Process a owl:Class ; rdfs:label "process" .
"""
LINK_GRAPH = Graph().parse(data=LINK_ONTOLOGY, format="turtle")
LINK_CATALOG = build_ontology_catalog(LINK_GRAPH)
LINK_READER = OntologySchemaReader(LINK_GRAPH, LINK_CATALOG)
LINK_COMBINED = L.combine_candidate_retrievals([L.channel(
    "exact",
    {**L.cand("InsuranceAgent", L.sig("exact", 1.0, "agent", "ev:run:1"), label="agent"), "entity_types": ["class"]},
    {**L.cand("SoftwareAgent", L.sig("exact", 1.0, "agent", "ev:run:2"), label="agent"), "entity_types": ["class"]},
    evidence=[L.record("ev:run:1", "exact", "InsuranceAgent", 1.0), L.record("ev:run:2", "exact", "SoftwareAgent", 1.0)])])
HIERARCHY_REQUEST = {"request_type": "get_hierarchy", "parameters": {"entity_uris": ["K1", "K2"], "hierarchy_kind": "class"},
                     "purpose": "two classes with one label: what are they kinds of?"}


def link_runtime():
    built, _ = L.runtime(mentions={LINK_MENTION["mention_id"]: LINK_MENTION})
    return dataclasses.replace(built, catalog=LINK_CATALOG, schema_reader=LINK_READER)


def link(model):
    return link_mention(LINK_MENTION, LINK_COMBINED, scope_text=LINK_SCOPE, model=model, decision_id="D:link:C1.M1#1",
                        context_runtime=link_runtime())


def linker_evidence_checks():
    candidates = uris("InsuranceAgent", "SoftwareAgent")
    compared = execute_context_request(effective("compare_entities", {
        "candidate_uris": candidates, "mention": LINK_MENTION["mention_id"],
        "comparison_aspects": ["lexical_alignment", "entity_type_fit", "declared_domain_range", "annotations"]},
        "ontology_linker"), catalog=LINK_CATALOG, schema_reader=LINK_READER,
        mentions={LINK_MENTION["mention_id"]: LINK_MENTION})
    check("without a hierarchy: compare_entities finds two same-labelled classes equal on all four aspects",
          compared["status"] == "success" and all(aspect["shared_with"] == [candidates[1]]
                                                  for aspect in compared["results"][0]["aspects"]))
    check("without a hierarchy: describe_entities has no field that could tell them apart",
          not {"hierarchy", "superclasses", "super_classes", "parents"}
          & set(REGISTRY.operation("describe_entities").parameters["fields"].allowed_values))
    check("without a hierarchy: find_properties finds nothing for either",
          execute_context_request(effective("find_properties", {"domain_uris": candidates}, "ontology_linker"),
                                  catalog=LINK_CATALOG, schema_reader=LINK_READER)["status"] == "empty")
    model = L.ScriptedModel(HIERARCHY_REQUEST, L.linked("K1", "This agent is a kind of employee."))
    selection = link(model)
    final = json.loads(model.calls[1][1]["content"].split("INPUT\n", 1)[1])["context"]
    objects = {(edge["subject"], edge["object"]["uri"]) for edge in final["response"]["results"]}
    check("with get_hierarchy, the real agent offers it and runs it by K<n> refs, and the two differ",
          objects == {(EX + "InsuranceAgent", EX + "Employee"), (EX + "SoftwareAgent", EX + "Process")}
          and selection.link["uri"] == EX + "InsuranceAgent")
    check("and what it finds is evidence only: a superclass is no candidate, no ref of it can be selected",
          set(final["evidence_only_terms"].values()) == set(uris("Employee", "Process")))
    check("and what it finds reads by its label", final["evidence_only_labels"] == {
        EX + "Employee": "employee", EX + "Process": "process"})
    model = L.ScriptedModel(HIERARCHY_REQUEST, L.linked("K3", "The superclass."))
    try:
        link(model)
        selected = True
    except LinkerModelOutputError:
        selected = False
    check("and a decision naming anything but a candidate is refused", not selected)


# --- determinism -------------------------------------------------------------------------------------------------

def determinism_checks():
    other = Graph()
    for triple in sorted(GRAPH, key=str, reverse=True):
        other.add(triple)
    reader = OntologySchemaReader(other, build_ontology_catalog(other))
    for operation, parameters in (
            ("get_axioms", {"entity_uris": uris("Professor", "Margherita", "Twin"), "axiom_types": ALL_AXIOMS}),
            ("get_hierarchy", {"entity_uris": uris("Professor", "Margherita"), "hierarchy_kind": "class", "direction": "both"}),
            ("get_property_structure", {"property_uris": uris("name", "taughtBy", "hasGrandparent")}),
            ("get_neighborhood", {"entity_uris": uris("Professor", "Person"), "max_depth": 2}),
            ("find_connections", {"source_uris": uris("Professor", "Student"), "target_uris": uris("Person", "Dept")})):
        check(f"{operation}: the same answer whatever the graph's insertion order",
              json.dumps(run(operation, **parameters), sort_keys=True)
              == json.dumps(run(operation, reader=reader, **parameters), sort_keys=True))


def main():
    expansion_checks()
    blank_node_checks()
    malformed_checks()
    list_checks()
    walk_limit_checks()
    axiom_limit_checks()
    retrieval_is_not_reasoning_checks()
    initial_context_checks()
    allowlist_checks()
    authorization_checks()
    linker_evidence_checks()
    determinism_checks()
    failed = CHECKS.count(False)
    print(f"\n{len(CHECKS)} checks, {'FAILED' if failed else 'all passed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
