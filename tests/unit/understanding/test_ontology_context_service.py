"""Ontology Context execution (``text2shacl.understanding.context.service``, 4C.1): describe_entities,
compare_entities, get_property_structure, find_properties, check_relation, get_hierarchy, get_axioms,
get_neighborhood and find_connections — registry checks (operation, requester, parameters), declared but
unimplemented operations and aspects, fields and languages, expression depth, coverage and status, evidence and
provenance, no ranking, no authorization, determinism, immutability, import isolation.

Small ontologies written in the tests; no model.

    python tests/unit/understanding/test_ontology_context_service.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import references_module, semantic_core_file
import copy
import importlib
import inspect
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import BNode, Graph, URIRef  # noqa: E402
from rdflib.namespace import OWL, RDF, RDFS as RDFS_TERMS  # noqa: E402

import text2shacl.understanding.context.service as service  # noqa: E402
import text2shacl.understanding.linking.decision as linker  # noqa: E402
from text2shacl.ontology.catalog import build_ontology_catalog  # noqa: E402
from text2shacl.understanding.context.contracts import (  # noqa: E402
    COMPARISON_ASPECTS,
    PROPERTY_STRUCTURE_FIELDS,
    UNSUPPORTED_STRUCTURE,
    axiom_type_of,
    validate_axiom,
    validate_connection_path,
    validate_hierarchy_edge,
    validate_neighborhood_triple,
    validate_relation_check,
    validate_candidate_comparison,
    validate_property_match,
    validate_property_structure,
    validate_response,
)
from text2shacl.understanding.context.registry import (  # noqa: E402
    OPERATION_NAMES,
    OPERATIONS_FILE,
    default_operation_registry,
    load_operation_registry,
    validate_operation_request,
)
from text2shacl.understanding.context.service import (  # noqa: E402
    COMPARISON_ASPECT_EXECUTORS,
    EXECUTORS,
    execute_context_request,
)
from text2shacl.understanding.ontology_contracts import (  # noqa: E402
    ContractViolation,
    evidence_id,
    fact_key,
    validate_entity_card,
    validate_evidence,
)
from text2shacl.ontology.schema_reader import DEFAULT_TRAVERSAL_PREDICATES, OntologySchemaReader  # noqa: E402

CHECKS = []
EX = "http://example.org/"
IMPLEMENTED = ["check_relation", "compare_entities", "describe_entities", "find_connections", "find_properties",
               "get_axioms", "get_hierarchy", "get_neighborhood", "get_property_structure"]
PREFIXES = """@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""
ONTOLOGY = """
ex:Book a owl:Class ; rdfs:label "Book"@en, "Libro"@es, "Book" ; skos:altLabel "Volume" ;
    skos:definition "A written work"@en ; rdfs:seeAlso ex:doc ; ex:note "42"^^xsd:integer .
ex:note a owl:AnnotationProperty .
ex:Article a owl:Class ; rdfs:label "Article"@en .
ex:Person a owl:Class ; rdfs:label "Person"@en ; skos:definition "A human being"@en .
ex:PersonRole a owl:ObjectProperty ; rdfs:label "Person"@en .
ex:aPerson a ex:Person ; rdfs:label "Person"@en .
ex:Author a owl:Class ; rdfs:label "Author" .
ex:hasAuthor a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:label "has author"@en ;
    rdfs:domain [ a owl:Class ; owl:unionOf ( ex:Book ex:Article ) ] ; rdfs:range ex:Person .
ex:writtenBy a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:authoredBy a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:deep a owl:ObjectProperty ;
    rdfs:domain [ a owl:Class ; owl:unionOf ( ex:Book [ a owl:Class ;
        owl:intersectionOf ( ex:Article [ a owl:Class ; owl:complementOf ex:Person ] ) ] ) ] .
"""
GRAPH = Graph().parse(data=PREFIXES + ONTOLOGY, format="turtle")
CATALOG = build_ontology_catalog(GRAPH)
MENTIONS = {
    "C1.M1": {"mention_id": "C1.M1", "text": "Person", "expected_kind": "CLASS", "text_scope": "constraint",
              "scope_ref": "C1", "span": {"start": 6, "end": 12}},
    "C1.M2": {"mention_id": "C1.M2", "text": "has author", "expected_kind": "PROPERTY", "text_scope": "constraint",
              "scope_ref": "C1", "span": {"start": 13, "end": 23}},
}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


# Operations the Linker may ask; any other is asked here as the Semantic Grounder, which may ask them.
LINKER_OPERATIONS = ("describe_entities", "compare_entities", "find_properties")


def request(operation, parameters, requester=None, request_id="Q1", validate=True):
    requester = requester or ("ontology_linker" if operation in LINKER_OPERATIONS else "semantic_grounder")
    if validate:
        validated = validate_operation_request(operation, parameters)
        parameters, sources = validated["parameters"], validated["parameter_sources"]
    else:
        sources = {name: "agent" for name in parameters}
    return {"request_id": request_id, "execution_id": "X1", "constraint_id": "C1", "requester": requester,
            "ontology_ref": {"snapshot_id": "snap-1", "filename": "test.ttl", "format": "turtle"},
            "budget": {"call_index": 1, "remaining_calls": 3}, "request_type": operation, "purpose": "test",
            "parameters": parameters, "parameter_sources": sources, "alias_resolution": {}}


def run(operation, parameters, catalog=CATALOG, **options):
    req = request(operation, parameters, **{k: options.pop(k) for k in ("requester", "validate") if k in options})
    return execute_context_request(req, catalog=catalog, mentions=options.pop("mentions", MENTIONS), **options)


def describe(uris, new_evidence_id=None, **parameters):
    return run("describe_entities", {"entity_uris": [EX + u for u in uris], **parameters},
               new_evidence_id=new_evidence_id)


def compare(uris, mention="C1.M1", **options):
    parameters = {"candidate_uris": [EX + u for u in uris], "mention": mention}
    if "aspects" in options:
        parameters["comparison_aspects"] = options.pop("aspects")
    return run("compare_entities", parameters, **options)


def allocator():
    counter = itertools.count(1)
    return lambda: evidence_id("ctx", next(counter))


def coverage(response):
    return [(item["input"].replace(EX, ""), item["status"]) for item in response["metadata"]["input_coverage"]]


def aspect(comparison, name):
    return next(a for a in comparison["aspects"] if a["aspect"] == name)


def main():
    describe_checks()
    field_checks()
    status_checks()
    language_checks()
    expression_checks()
    compare_checks()
    shared_checks()
    provenance_checks()
    availability_checks()
    validator_checks()
    compare_status_checks()
    requester_checks()
    unimplemented_checks()
    evidence_checks()
    authorization_checks()
    determinism_checks()
    immutability_checks()
    extension_checks()
    property_coverage_checks()
    property_declaration_checks()
    property_hierarchy_checks()
    property_relation_checks()
    property_characteristic_checks()
    property_chain_checks()
    property_include_checks()
    property_evidence_checks()
    property_limit_checks()
    property_negative_checks()
    property_determinism_checks()
    find_direct_checks()
    find_declaration_checks()
    find_filter_checks()
    find_kind_checks()
    find_coverage_checks()
    find_limit_checks()
    find_structural_only_checks()
    find_evidence_checks()
    find_negative_checks()
    find_determinism_checks()
    find_incomplete_checks()
    relation_checks()
    hierarchy_direct_checks()
    hierarchy_walk_checks()
    hierarchy_equivalent_checks()
    hierarchy_anonymous_checks()
    hierarchy_coverage_checks()
    hierarchy_provenance_checks()
    axiom_form_checks()
    axiom_classification_checks()
    axiom_unsupported_checks()
    axiom_limit_checks()
    axiom_evidence_checks()
    limit_kinds_checks()
    wiring_checks()
    neighborhood_direction_checks()
    neighborhood_walk_checks()
    neighborhood_predicate_checks()
    neighborhood_object_checks()
    neighborhood_limit_checks()
    neighborhood_coverage_evidence_checks()
    connection_path_checks()
    connection_direction_checks()
    connection_multiple_checks()
    connection_cycle_checks()
    connection_predicate_checks()
    connection_structural_checks()
    connection_anonymous_checks()
    connection_limit_checks()
    connection_provenance_checks()
    connection_no_ranking_checks()
    discovery_authorizes_nothing_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def describe_checks():
    response = describe(["Book"])
    card = response["results"][0] if response["results"] else {}
    check("describe Book: success, one EntityCard, contract-valid response and card",
          response["status"] == "success" and len(response["results"]) == 1 and validate_response(response)
          and validate_entity_card(card) and card["uri"] == EX + "Book" and card["entity_types"] == ["class"])
    check("describe: the YAML's default fields (labels, definitions, domain_declarations, range_declarations)",
          card["fields_included"] == ["labels", "definitions", "domain_declarations", "range_declarations"]
          and set(card) == {"uri", "entity_types", "fields_included", "truncation", "evidence_ids", "labels",
                            "definitions", "domain_declarations", "range_declarations"})
    check("describe: values come from the catalog, with their fact keys (provenance)",
          card["labels"] == CATALOG[EX + "Book"]["labels"] and all(v["fact_key"] for v in card["labels"])
          and card["definitions"][0]["value"] == "A written work" and card["definitions"][0]["fact_key"])
    check("describe: metadata — ontology_ref propagated, coverage, scope note, no truncation",
          response["metadata"]["ontology_ref"] == "snap-1" and coverage(response) == [("Book", "found")]
          and not response["metadata"]["truncated"] and "never negation" in response["metadata"]["scope_note"]
          and response["error"] is None and response["warnings"] == [])
    derived = describe(["hasAuthor"], fields=["derived_names", "characteristics", "qname", "deprecated"])["results"][0]
    check("describe: derived names reported as derived (method, version), no fact key; other fields as asserted",
          {d["method"] for d in derived["derived_names"]} == {"local_name", "split_local_name"}
          and all("fact_key" not in d for d in derived["derived_names"])
          and derived["characteristics"] == ["functional"] and derived["qname"] == "ex:hasAuthor"
          and derived["deprecated"] is None)


def field_checks():
    only = describe(["Book"], fields=["labels"])["results"][0]
    check("fields: only labels requested -> only labels present (no definitions key)",
          only["fields_included"] == ["labels"] and "definitions" not in only and "domain_declarations" not in only)
    empty = describe(["Author"], fields=["labels", "definitions", "domain_declarations"])["results"][0]
    check("fields: a requested field the entity lacks is present and empty, and listed in fields_included",
          empty["definitions"] == [] and "definitions" in empty["fields_included"]
          and empty["domain_declarations"] == [] and empty["labels"][0]["value"] == "Author")
    check("fields: an unknown field is refused by the registry (error invalid_parameter, parameter fields)",
          (lambda r: r["status"] == "error" and r["error"]["code"] == "invalid_parameter"
           and r["error"]["parameter"] == "fields" and r["results"] == [])(
              run("describe_entities", {"entity_uris": [EX + "Book"], "fields": ["labels", "bogus"]}, validate=False)))


def status_checks():
    two = describe(["Person", "Book"])
    check("several entities: success, in the request's order (Person, Book — not URI order)",
          two["status"] == "success" and [c["uri"] for c in two["results"]] == [EX + "Person", EX + "Book"])
    partial = describe(["Book", "Missing", "Person"])
    check("one URI missing: partial, coverage found / not_found / found, cards for the found two",
          partial["status"] == "partial" and coverage(partial) == [("Book", "found"), ("Missing", "not_found"),
                                                                   ("Person", "found")]
          and [c["uri"] for c in partial["results"]] == [EX + "Book", EX + "Person"] and partial["error"] is None)
    empty = describe(["Missing", "Gone"])
    check("every URI missing: empty (not an error), coverage not_found for each",
          empty["status"] == "empty" and empty["results"] == [] and empty["error"] is None
          and coverage(empty) == [("Missing", "not_found"), ("Gone", "not_found")])
    for label, parameters in (("no URI", {"entity_uris": []}), ("depth 9", {"entity_uris": [EX + "Book"],
                                                                            "max_expression_depth": 9}),
                              ("an unknown parameter", {"entity_uris": [EX + "Book"], "limit": 3})):
        response = run("describe_entities", parameters, validate=False)
        check(f"invalid parameters ({label}): an error response, nothing executed",
              response["status"] == "error" and response["results"] == [] and response["error"]["retryable"] is False
              and response["error"]["code"] in ("invalid_parameter", "unknown_parameter"))


def language_checks():
    def labels(**parameters):
        return [(v["value"], v["language"]) for v in describe(["Book"], fields=["labels"], **parameters)["results"][0]["labels"]]

    catalog_order = [(v["value"], v["language"]) for v in CATALOG[EX + "Book"]["labels"]]
    check("languages: no preference keeps the catalog's order, every language", labels() == catalog_order
          and len(catalog_order) == 3)
    spanish = labels(preferred_languages=["es"])
    check("languages: preferred es puts Libro@es first, keeps every other value (en and untagged), nothing removed",
          spanish[0] == ("Libro", "es") and sorted(map(repr, spanish)) == sorted(map(repr, catalog_order)))
    check("languages: tags compared case-insensitively ('EN' prefers @en; the untagged value stays, after)",
          labels(preferred_languages=["EN"])[0] == ("Book", "en") and ("Book", None) in labels(preferred_languages=["EN"])
          and labels(preferred_languages=["EN"]).index(("Book", None)) > 0)
    card = describe(["hasAuthor"], fields=["labels", "range_declarations", "characteristics"],
                    preferred_languages=["es"])["results"][0]
    check("languages: only annotation fields are reordered; URI, range and characteristics untouched",
          card["range_declarations"] == CATALOG[EX + "hasAuthor"]["range_declarations"]
          and card["characteristics"] == ["functional"] and card["uri"] == EX + "hasAuthor")


def expression_checks():
    card = describe(["hasAuthor"])["results"][0]
    domain = card["domain_declarations"][0]["expression"]
    check("expressions: domain union(Book, Article) kept as a union with its operands, in order",
          domain["expression_type"] == "union"
          and [o["uri"] for o in domain["operands"]] == [EX + "Book", EX + "Article"]
          and card["range_declarations"][0]["expression"]["uri"] == EX + "Person")
    full = describe(["deep"], fields=["domain_declarations"])
    check("expressions: depth 4 (default) keeps union -> intersection -> complement whole, success",
          full["status"] == "success" and not full["metadata"]["truncated"]
          and full["results"][0]["domain_declarations"] == CATALOG[EX + "deep"]["domain_declarations"])
    cut = describe(["deep"], fields=["domain_declarations"], max_expression_depth=2)
    expression = cut["results"][0]["domain_declarations"][0]["expression"]
    check("expressions: depth 2 cuts the intersection into a truncated marker counting its 4 nodes",
          expression["expression_type"] == "union" and expression["operands"][0]["uri"] == EX + "Book"
          and expression["operands"][1] == {"expression_type": "truncated", "reason": "max_depth",
                                            "expression_id": None, "omitted_node_count": 4})
    check("expressions: a cut makes the response partial, truncated, with a TruncationRecord and the card's record",
          cut["status"] == "partial" and cut["metadata"]["truncated"]
          and cut["metadata"]["truncation"] == [{"dimension": "max_expression_depth", "limit": 2, "omitted": 4}]
          and cut["results"][0]["truncation"] == [{"field": "domain_declarations", "reason": "max_depth", "omitted": 4}])
    one = describe(["deep"], fields=["domain_declarations"], max_expression_depth=1)
    check("expressions: depth 1 leaves only a marker for the whole union (6 nodes)",
          one["results"][0]["domain_declarations"][0]["expression"]["omitted_node_count"] == 6)
    check("expressions: the catalog keeps the full expression after a cut",
          CATALOG[EX + "deep"]["domain_declarations"][0]["expression"]["operands"][1]["expression_type"] == "intersection")


ALL_ASPECTS = ["lexical_alignment", "entity_type_fit", "declared_domain_range", "annotations"]
RDFS = "http://www.w3.org/2000/01/rdf-schema#"


def compare_checks():
    response = compare(["Person", "PersonRole", "aPerson"], aspects=ALL_ASPECTS)
    person, role, individual = response["results"]
    compared = [EX + "Person", EX + "PersonRole", EX + "aPerson"]
    check("compare Person / PersonRole / aPerson: success, one CandidateComparison each, contract-valid",
          response["status"] == "success" and validate_response(response)
          and all(validate_candidate_comparison(c, compared) for c in response["results"])
          and [c["candidate_uri"] for c in response["results"]] == compared)
    check("compare: mention kept as a reference (no mention text copied), every aspect in the requested order",
          all(c["mention_id"] == "C1.M1" and set(c) == {"candidate_uri", "mention_id", "aspects"}
              for c in response["results"])
          and [a["aspect"] for a in person["aspects"]] == ALL_ASPECTS
          and all(set(a) == {"aspect", "data", "shared_with", "different_from", "evidence_ids"}
                  for c in response["results"] for a in c["aspects"]))
    label = next(a for a in aspect(person, "lexical_alignment")["data"]["alignments"] if a["source_kind"] == "label")
    check("lexical_alignment: the label 'Person' as data — source, text, language, match kind, predicate, fact key",
          label == {"source_kind": "label", "text": "Person", "language": "en", "match_kind": "literal_exact",
                    "normalization": None, "predicate": RDFS + "label",
                    "fact_key": CATALOG[EX + "Person"]["labels"][0]["fact_key"],
                    "derived_method": None, "derived_method_version": None})
    derived = [a for a in aspect(person, "lexical_alignment")["data"]["alignments"] if a["source_kind"] == "derived_name"]
    check("lexical_alignment: a derived name aligns with its method and version, no fact key",
          derived and derived[0]["derived_method"] == "local_name" and derived[0]["derived_method_version"]
          and derived[0]["fact_key"] is None and derived[0]["predicate"] is None)
    check("lexical_alignment: the shared label is structural — Person shares with PersonRole and aPerson",
          aspect(person, "lexical_alignment")["shared_with"] == [EX + "PersonRole", EX + "aPerson"]
          and aspect(person, "lexical_alignment")["different_from"] == [])
    fit = {c["candidate_uri"]: aspect(c, "entity_type_fit")["data"] for c in response["results"]}
    check("entity_type_fit: compatible true for the class, false for the individual and the property (CLASS)",
          fit[EX + "Person"] == {"entity_types": ["class"], "expected_kind": "CLASS", "compatible": True}
          and fit[EX + "aPerson"] == {"entity_types": ["individual"], "expected_kind": "CLASS", "compatible": False}
          and fit[EX + "PersonRole"]["compatible"] is False)
    check("entity_type_fit: three different results, nothing shared",
          all(aspect(c, "entity_type_fit")["shared_with"] == [] for c in response["results"])
          and aspect(individual, "entity_type_fit")["different_from"] == [EX + "Person", EX + "PersonRole"])
    check("annotations: Person has a definition, PersonRole none ([]): different, as data",
          [d["value"] for d in aspect(person, "annotations")["data"]["definitions"]] == ["A human being"]
          and aspect(role, "annotations")["data"]["definitions"] == []
          and EX + "PersonRole" in aspect(person, "annotations")["different_from"])
    dump = json.dumps([response["results"], response["evidence"], response["warnings"]]).lower()
    check("compare: no ranking — no score, rank, winner, best, recommendation, confidence or selection",
          not any(word in dump for word in ("score", "rank", "winner", "best", "recommend", "confidence", "selected")))
    reversed_ = compare(["aPerson", "PersonRole", "Person"], aspects=["entity_type_fit"])
    check("compare: results and shared/different lists follow the request's order",
          [c["candidate_uri"] for c in reversed_["results"]] == list(reversed(compared))
          and aspect(reversed_["results"][2], "entity_type_fit")["different_from"] == [EX + "aPerson", EX + "PersonRole"])
    check("compare: the default aspects are the YAML's (lexical_alignment, entity_type_fit, declared_domain_range)",
          [a["aspect"] for a in compare(["Person", "Book"])["results"][0]["aspects"]]
          == ["lexical_alignment", "entity_type_fit", "declared_domain_range"])
    kinds = {a["text"]: (a["match_kind"], a["normalization"]) for a in aspect(
        compare(["hasAuthor", "writtenBy"], mention="C1.M2", aspects=["lexical_alignment"])["results"][0],
        "lexical_alignment")["data"]["alignments"]}
    check("lexical_alignment: the three match kinds ('has author' vs label, split name, local name)",
          kinds == {"has author": ("literal_exact", None), "has Author": ("normalized_exact", "exact-normalization/1"),
                    "hasAuthor": ("lexical_normalized", "lexical-normalization/1")})
    nothing = compare(["hasAuthor", "writtenBy"], mention="C1.M2", aspects=["lexical_alignment"])["results"][1]
    check("lexical_alignment: no aligned name is an empty list, not a sentence",
          aspect(nothing, "lexical_alignment")["data"] == {"alignments": []}
          and aspect(nothing, "lexical_alignment")["different_from"] == [EX + "hasAuthor"])


def shared_checks():
    response = compare(["Person", "Author", "PersonRole"], aspects=["entity_type_fit"])
    a, b, c = (aspect(r, "entity_type_fit") for r in response["results"])
    check("shared/different: Person and Author (class, compatible) share; PersonRole differs",
          (a["shared_with"], a["different_from"]) == ([EX + "Author"], [EX + "PersonRole"])
          and (b["shared_with"], b["different_from"]) == ([EX + "Person"], [EX + "PersonRole"])
          and (c["shared_with"], c["different_from"]) == ([], [EX + "Person", EX + "Author"]))
    domains = compare(["hasAuthor", "writtenBy", "authoredBy", "PersonRole"], mention="C1.M2",
                      aspects=["declared_domain_range"])
    has_author, written_by, authored_by, role = (aspect(r, "declared_domain_range") for r in domains["results"])
    check("declared_domain_range: union domain and named range kept as the catalog's Declarations",
          has_author["data"] == {"domain_declarations": CATALOG[EX + "hasAuthor"]["domain_declarations"],
                                 "range_declarations": CATALOG[EX + "hasAuthor"]["range_declarations"]}
          and has_author["data"]["domain_declarations"][0]["expression"]["expression_type"] == "union"
          and [o["uri"] for o in has_author["data"]["domain_declarations"][0]["expression"]["operands"]]
          == [EX + "Book", EX + "Article"]
          and has_author["data"]["range_declarations"][0]["expression"]["uri"] == EX + "Person")
    check("declared_domain_range: no declaration is [] (no assertion found, not negation)",
          role["data"] == {"domain_declarations": [], "range_declarations": []})
    check("declared_domain_range: writtenBy and authoredBy share (same Book/Person, fact keys aside)",
          written_by["shared_with"] == [EX + "authoredBy"] and authored_by["shared_with"] == [EX + "writtenBy"]
          and written_by["data"]["range_declarations"][0]["fact_key"]
          != authored_by["data"]["range_declarations"][0]["fact_key"]
          and has_author["shared_with"] == [] and role["different_from"] == [EX + "hasAuthor", EX + "writtenBy",
                                                                             EX + "authoredBy"])
    book = aspect(compare(["Book", "Article"], aspects=["annotations"])["results"][0], "annotations")["data"]
    check("annotations: labels in every language with fact keys, untagged included",
          [(v["value"], v["language"]) for v in book["labels"]]
          == [(v["value"], v["language"]) for v in CATALOG[EX + "Book"]["labels"]]
          and all(v["fact_key"] for v in book["labels"]) and len(book["labels"]) == 3)
    check("annotations: alias and definition with predicate, language, fact key",
          [(v["value"], v["predicate"].rsplit("#", 1)[1]) for v in book["aliases"]] == [("Volume", "altLabel")]
          and book["definitions"][0]["language"] == "en" and book["definitions"][0]["fact_key"])
    by_predicate = {v["predicate"]: v for v in book["annotations"]}
    check("annotations: generic annotations, an IRI value (value_kind iri) and a typed literal (datatype)",
          by_predicate[RDFS + "seeAlso"]["value_kind"] == "iri"
          and by_predicate[RDFS + "seeAlso"]["value"] == EX + "doc"
          and by_predicate[EX + "note"]["datatype"] == "http://www.w3.org/2001/XMLSchema#integer"
          and all(v["fact_key"] for v in book["annotations"]))


def provenance_checks():
    plain = compare(["Person", "PersonRole", "hasAuthor"], aspects=ALL_ASPECTS)
    person, _, has_author = plain["results"]
    check("without an allocator: no evidence at all, every evidence_ids empty",
          plain["evidence"] == [] and all(a["evidence_ids"] == [] for c in plain["results"] for a in c["aspects"]))
    check("without an allocator: the data still carries fact keys (labels, definitions, alignments, range)",
          all(v["fact_key"] for v in aspect(person, "annotations")["data"]["labels"] + aspect(person, "annotations")
              ["data"]["definitions"])
          and any(a["fact_key"] for a in aspect(person, "lexical_alignment")["data"]["alignments"])
          and aspect(has_author, "declared_domain_range")["data"]["range_declarations"][0]["fact_key"])
    check("without an allocator: derived names keep their method and version",
          any(a["derived_method"] == "local_name" and a["derived_method_version"]
              for a in aspect(person, "lexical_alignment")["data"]["alignments"]))


def availability_checks():
    spec = default_operation_registry().operation("compare_entities").parameters["comparison_aspects"]
    check("hierarchy_position is retired: get_hierarchy states a candidate's hierarchy",
          "hierarchy_position" not in spec.allowed_values)
    for name in ("compatibility_with_linked_entities",):
        check(f"{name}: in allowed_values, not in available_values",
              name in spec.allowed_values and name not in spec.available_values)
        parameters = {"candidate_uris": [EX + "Person", EX + "Book"], "mention": "C1.M1",
                      "comparison_aspects": ["entity_type_fit", name]}
        check(f"{name}: schema-valid without availability, unsupported_parameter_value with it",
              validate_operation_request("compare_entities", parameters, enforce_availability=False)
              and getattr(_raises(lambda parameters=parameters: validate_operation_request("compare_entities",
                                                                                          parameters)), "code", None)
              == "unsupported_parameter_value")
        response = run("compare_entities", parameters, validate=False)
        check(f"{name}: the service refuses it through the registry (unsupported_parameter_value), no executor runs",
              response["status"] == "error" and response["error"]["code"] == "unsupported_parameter_value"
              and response["error"]["parameter"] == "comparison_aspects" and response["results"] == [])
    check("the four implemented aspects are available and execute",
          compare(["Person", "Book"], aspects=ALL_ASPECTS)["status"] == "success")
    check("no drift: registry available_values == service aspect executors == contract result shapes",
          set(spec.available_values) == set(COMPARISON_ASPECT_EXECUTORS) == set(COMPARISON_ASPECTS))
    check("available_values is a subset of allowed_values", set(spec.available_values) <= set(spec.allowed_values))


def validator_checks():
    good = compare(["Person", "PersonRole"], aspects=ALL_ASPECTS)["results"][0]
    compared = [EX + "Person", EX + "PersonRole"]

    def broken(change):
        value = copy.deepcopy(good)
        change(value)
        return isinstance(_raises(lambda: validate_candidate_comparison(value, compared)), ContractViolation)

    fit = 1  # entity_type_fit's index in ALL_ASPECTS
    cases = {
        "an unknown aspect": lambda v: v["aspects"][fit].update(aspect="hierarchy_position"),
        "incomplete data": lambda v: v["aspects"][fit]["data"].pop("compatible"),
        "a wrong type": lambda v: v["aspects"][fit]["data"].update(compatible="yes"),
        "an invalid URI in shared_with": lambda v: v["aspects"][fit].update(shared_with=["not a uri"]),
        "itself in shared_with": lambda v: v["aspects"][fit].update(shared_with=[EX + "Person"]),
        "a URI outside the comparison": lambda v: v["aspects"][fit].update(different_from=[EX + "Elsewhere"]),
        "a URI both shared and different": lambda v: v["aspects"][fit].update(shared_with=[EX + "PersonRole"]),
        "an extra key (score)": lambda v: v["aspects"][fit].update(score=0.9),
        "an extra key on the comparison (winner)": lambda v: v.update(winner=True),
        "an aspect twice": lambda v: v["aspects"].append(copy.deepcopy(v["aspects"][fit])),
        "a derived alignment with a fact key": lambda v: next(
            a for a in v["aspects"][0]["data"]["alignments"] if a["source_kind"] == "derived_name").update(
            fact_key="fk:" + "0" * 64),
        "a match kind with the wrong normalization": lambda v: v["aspects"][0]["data"]["alignments"][0].update(
            normalization="lexical-normalization/1"),
        "a malformed declaration list": lambda v: v["aspects"][2]["data"].update(domain_declarations=[{"x": 1}]),
    }
    for label, change in cases.items():
        check(f"validate_candidate_comparison rejects {label}", broken(change))
    check("validate_candidate_comparison accepts the service's output", validate_candidate_comparison(good, compared))


def compare_status_checks():
    partial = compare(["Person", "Missing"])
    check("compare with a missing candidate: partial, only the found one compared, nothing invented for it",
          partial["status"] == "partial" and [c["candidate_uri"] for c in partial["results"]] == [EX + "Person"]
          and coverage(partial) == [("Person", "found"), ("Missing", "not_found"), ("C1.M1", "found")]
          and "Missing" not in json.dumps(partial["results"]))
    empty = compare(["Missing", "Gone"])
    check("compare with every candidate missing: empty, not an error",
          empty["status"] == "empty" and empty["error"] is None and empty["results"] == [])
    no_mention = compare(["Person", "PersonRole"], mention="C9.M9")
    check("compare with a mention absent from the store: partial, mention not_found, a warning, only the "
          "aspects that do not read it",
          no_mention["status"] == "partial" and ("C9.M9", "not_found") in coverage(no_mention)
          and [w["code"] for w in no_mention["warnings"]] == ["mention_not_found"]
          and [a["aspect"] for a in no_mention["results"][0]["aspects"]] == ["declared_domain_range"])
    no_store = compare(["Person", "PersonRole"], aspects=["declared_domain_range", "annotations"], mentions=None)
    check("compare without mention-reading aspects needs no mention store (coverage not_applicable), success",
          no_store["status"] == "success" and ("C1.M1", "not_applicable") in coverage(no_store))
    one = run("compare_entities", {"candidate_uris": [EX + "Person"], "mention": "C1.M1"}, validate=False)
    check("compare with one candidate: refused by the registry (min_items 2), an error response",
          one["status"] == "error" and one["error"]["code"] == "invalid_parameter"
          and one["error"]["parameter"] == "candidate_uris")


def requester_checks():
    check("compare by ontology_linker: executed", compare(["Person", "Book"])["status"] == "success")
    refused = compare(["Person", "Book"], requester="semantic_grounder")
    check("compare by semantic_grounder: requester_not_allowed, nothing executed",
          refused["status"] == "error" and refused["error"]["code"] == "requester_not_allowed"
          and refused["results"] == [] and refused["metadata"]["input_coverage"] == [])
    check("describe by semantic_grounder: allowed by the registry",
          run("describe_entities", {"entity_uris": [EX + "Book"]}, requester="semantic_grounder")["status"] == "success")
    text = OPERATIONS_FILE.read_text(encoding="utf-8").replace(
        "    allowed_requesters: [ontology_linker]\n    parameters:\n      candidate_uris:",
        "    allowed_requesters: [ontology_linker, semantic_grounder]\n    parameters:\n      candidate_uris:")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "operations.yaml"
        path.write_text(text, encoding="utf-8")
        widened = load_operation_registry(path)
    req = request("compare_entities", {"candidate_uris": [EX + "Person", EX + "Book"], "mention": "C1.M1"},
                  requester="semantic_grounder")
    check("the requester policy comes from the registry: a registry allowing semantic_grounder lets it compare",
          "semantic_grounder" in text
          and execute_context_request(req, catalog=CATALOG, registry=widened, mentions=MENTIONS)["status"] == "success")


def unimplemented_checks():
    declared = without_executor("get_neighborhood", {"entity_uris": [EX + "Book"]})
    check("an operation with no executor (declared, valid request): operation_not_implemented, not unknown, nothing executed",
          declared["status"] == "error" and declared["error"]["code"] == "operation_not_implemented"
          and declared["results"] == [] and "get_neighborhood" in default_operation_registry().operations)
    unknown = execute_context_request({**request("describe_entities", {"entity_uris": [EX + "Book"]}),
                                       "request_type": "totally_unknown_operation"}, catalog=CATALOG)
    check("an operation the registry does not know: unknown_operation (the registry's refusal)",
          unknown["status"] == "error" and unknown["error"]["code"] == "unknown_operation")
    invalid = run("get_hierarchy", {"entity_uris": [EX + "Book"], "hierarchy_kind": "everything"}, validate=False)
    check("get_hierarchy with invalid parameters: invalid_parameter (validation comes first)",
          invalid["error"]["code"] == "invalid_parameter")
    check("every operation of the registry has an executor and a scope note",
          sorted(EXECUTORS) == IMPLEMENTED == sorted(OPERATION_NAMES) and sorted(service.SCOPE_NOTES) == IMPLEMENTED)
    uris = [EX + "Book"]
    refused = run("find_properties", {"domain_uris": uris, "match_mode": "hierarchy_aware"}, validate=False)
    check("find_properties with hierarchy_aware: invalid_parameter, before any executor",
          refused["status"] == "error" and refused["error"]["code"] == "invalid_parameter"
          and refused["error"]["parameter"] == "match_mode")
    refused = run("get_axioms", {"entity_uris": uris, "axiom_types": ["has_key"]}, validate=False)
    check("get_axioms with has_key: invalid_parameter, before any executor",
          refused["status"] == "error" and refused["error"]["code"] == "invalid_parameter")
    refused = run("get_hierarchy", {"entity_uris": uris, "hierarchy_kind": "class", "max_expression_depth": 9},
                  validate=False)
    check("get_hierarchy beyond max_expression_depth: invalid_parameter",
          refused["status"] == "error" and refused["error"]["parameter"] == "max_expression_depth")
    pending = without_executor("find_connections", {"source_uris": uris, "target_uris": uris})
    check("with no executor, a valid find_connections: operation_not_implemented",
          pending["error"]["code"] == "operation_not_implemented")
    xsd_string = "http://www.w3.org/2001/XMLSchema#string"
    structural = run("describe_entities", {"entity_uris": [xsd_string]})
    check("describe_entities' coverage is unchanged: a URI outside the catalog is not_found",
          coverage(structural) == [(xsd_string, "not_found")] and structural["status"] == "empty")


def evidence_checks():
    described = describe(["Book", "Person"], new_evidence_id=allocator())
    check("describe with an allocator: one operation_result evidence per card, pointer and citation, valid",
          [e["kind"] for e in described["evidence"]] == ["operation_result", "operation_result"]
          and [e["result_pointer"] for e in described["evidence"]] == ["results[0]", "results[1]"]
          and [c["evidence_ids"] for c in described["results"]] == [["ev:ctx:1"], ["ev:ctx:2"]]
          and all(validate_evidence(e) for e in described["evidence"]))
    check("evidence produced_by the context service for this request, about this ontology",
          all(e["produced_by"] == {"component": "ontology_context", "request_id": "Q1"}
              and e["ontology_ref"] == "snap-1" for e in described["evidence"]))
    check("describe: the card keeps the ontological provenance (fact keys) next to the pointer evidence",
          all(v["fact_key"] for v in described["results"][0]["labels"]))
    compared = compare(["Person", "PersonRole"], aspects=["lexical_alignment", "annotations"],
                       new_evidence_id=allocator())
    by_id = {e["evidence_id"]: e for e in compared["evidence"]}
    person = compared["results"][0]
    label = CATALOG[EX + "Person"]["labels"][0]
    check("compare with an allocator: aspects cite ontology_annotation evidence carrying the label's fact key",
          all(by_id[i]["kind"] == "ontology_annotation" for a in person["aspects"] for i in a["evidence_ids"])
          and any(by_id[i]["fact_key"] == label["fact_key"] and by_id[i]["subject"] == EX + "Person"
                  for i in aspect(person, "lexical_alignment")["evidence_ids"]))
    check("compare: one fact, one evidence (the label cited by two aspects shares its id); all ids unique",
          set(aspect(person, "lexical_alignment")["evidence_ids"]) <= set(aspect(person, "annotations")["evidence_ids"])
          and len(by_id) == len(compared["evidence"]))
    domains = compare(["hasAuthor", "writtenBy"], mention="C1.M2", aspects=["declared_domain_range"],
                      new_evidence_id=allocator())
    assertions = [e for e in domains["evidence"] if e["kind"] == "ontology_assertion"]
    check("compare declared_domain_range: ontology_assertion evidence per declaration, with fact key when it has one",
          len(assertions) == 4 and {e["predicate"].rsplit("#", 1)[1] for e in assertions} == {"domain", "range"}
          and any(e["object"] == {"uri": EX + "Person"} and e["fact_key"] for e in assertions)
          and any("expression" in e["object"] and e["fact_key"] is None for e in assertions))
    derived = compare(["hasAuthor", "writtenBy"], mention="C1.M2", aspects=["lexical_alignment"],
                      new_evidence_id=allocator())
    check("compare: derived names cited by no evidence (no triple), labels are",
          len(derived["evidence"]) == 1 and derived["evidence"][0]["value"] == "has author")
    plain = compare(["Person", "PersonRole"], aspects=["lexical_alignment", "annotations"])
    check("without an allocator: no evidence, no id invented, the operation still runs",
          plain["evidence"] == [] and plain["status"] == "success"
          and all(a["evidence_ids"] == [] for c in plain["results"] for a in c["aspects"])
          and all(c["evidence_ids"] == [] for c in describe(["Book"])["results"]))


def authorization_checks():
    calls = []
    original = linker.finalize_link_selection
    linker.finalize_link_selection = lambda *a, **k: calls.append(a)
    try:
        response = compare(["Person", "PersonRole"], aspects=["lexical_alignment", "entity_type_fit", "annotations"])
    finally:
        linker.finalize_link_selection = original
    dump = json.dumps(response)
    check("no authorization: comparing creates no EntityLink, calls no finalize_link_selection",
          calls == [] and "link_id" not in dump and "EntityLink" not in dump and '"outcome"' not in dump)
    check("no authorization: no accepted-terms structure in the response",
          not any(key in dump for key in ("accepted_terms", "AcceptedTerms", "authorized")))


def determinism_checks():
    lines = Graph().parse(data=PREFIXES + ONTOLOGY, format="turtle").serialize(format="nt").strip().splitlines()
    dumps = set()
    for seed in (1, 2, 3):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        catalog = build_ontology_catalog(Graph().parse(data="\n".join(shuffled), format="nt"))
        dumps.add(json.dumps([
            run("describe_entities", {"entity_uris": [EX + "hasAuthor", EX + "Book", EX + "deep"],
                                      "fields": ["labels", "aliases", "domain_declarations"],
                                      "max_expression_depth": 2}, catalog=catalog, new_evidence_id=allocator()),
            run("compare_entities", {"candidate_uris": [EX + "Person", EX + "PersonRole", EX + "hasAuthor"],
                                     "mention": "C1.M1", "comparison_aspects": ALL_ASPECTS},
                catalog=catalog, new_evidence_id=allocator())]))
    check("determinism: catalogs from other triple orders give the same responses (describe and compare)",
          len(dumps) == 1)


def immutability_checks():
    catalog_before = json.dumps({uri: CATALOG[uri] for uri in CATALOG})
    registry = default_operation_registry()
    registry_before = repr(registry.operations["describe_entities"])
    req = request("describe_entities", {"entity_uris": [EX + "deep", EX + "Book"], "max_expression_depth": 1})
    req_before = copy.deepcopy(req)
    response = execute_context_request(req, catalog=CATALOG, new_evidence_id=allocator())
    response["results"][1]["labels"].clear()
    compare(["Person", "PersonRole"], aspects=ALL_ASPECTS, new_evidence_id=allocator())
    check("immutability: catalog, request and registry unchanged by describe (with a cut) and compare",
          json.dumps({uri: CATALOG[uri] for uri in CATALOG}) == catalog_before and req == req_before
          and repr(registry.operations["describe_entities"]) == registry_before)
    check("a malformed EffectiveContextRequest raises (no request to answer)",
          isinstance(_raises(lambda: execute_context_request({**req, "budget": None}, catalog=CATALOG)),
                     ContractViolation))
    check("a catalog that is not an OntologyCatalog raises", isinstance(
        _raises(lambda: execute_context_request(req, catalog={EX + "Book": {}})), TypeError))


def without_executor(operation, parameters, **options):
    executors = service.EXECUTORS
    service.EXECUTORS = {name: run_it for name, run_it in executors.items() if name != operation}
    try:
        return run(operation, parameters, **options)
    finally:
        service.EXECUTORS = executors


def with_executor(executor, operation="get_property_structure"):
    """Runs a stand-in executor through the real dispatcher: nothing of it is registered outside this call."""
    executors, notes = service.EXECUTORS, service.SCOPE_NOTES

    def call(**options):
        service.EXECUTORS, service.SCOPE_NOTES = {**executors, operation: executor}, {**notes, operation: "stand-in"}
        try:
            return run(operation, {"property_uris": [EX + "hasAuthor"]}, **options)
        finally:
            service.EXECUTORS, service.SCOPE_NOTES = executors, notes
    return call


def extension_checks():
    reader = OntologySchemaReader(GRAPH, CATALOG)
    seen = {}

    def spy(inputs, outcome):
        seen.update(inputs=inputs)
        outcome.coverage.append({"input": EX + "hasAuthor", "status": "found"})
        outcome.results.append({"property_uri": EX + "hasAuthor", "entity_types": ["object_property"],
                                "fields_included": [], "support_fact_keys": [], "evidence_ids": []})

    response = with_executor(spy)(schema_reader=reader)
    inputs = seen["inputs"]
    check("an executor receives the catalog, the validated parameters and the evidence writer in its inputs",
          response["status"] == "success" and inputs.catalog is CATALOG and "include" in inputs.parameters
          and inputs.parameters["property_uris"] == [EX + "hasAuthor"] and inputs.evidence is not None)
    check("and the graph, through schema()", inputs.schema() is reader)

    def needs_graph(inputs, outcome):
        inputs.schema()

    check("an operation that reads the graph, with no reader wired: an error of the caller, not of the request",
          isinstance(_raises(with_executor(needs_graph)), ValueError))

    def invalid(inputs, outcome):
        outcome.results.append({"property_uri": EX + "hasAuthor", "score": 1})

    check("a result that breaks its type's contract never becomes a response: the dispatcher validates it",
          isinstance(_raises(with_executor(invalid)), ContractViolation))
    failure = _raises(with_executor(invalid))
    check("the failure locates the result", "results[0]" in str(failure))

    def wrong_type(inputs, outcome):
        outcome.results.append({"subject": EX + "Book", "relation": "subclass_of",
                                "object": {"expression_type": "named_entity", "uri": EX + "Book", "entity_types": []},
                                "depth": 1, "fact_key": None, "evidence_id": None})

    check("nor does a result of another type", isinstance(_raises(with_executor(wrong_type)), ContractViolation))

    def citing(inputs, outcome):
        spy(inputs, outcome)
        outcome.results[0]["evidence_ids"] = ["ev:X1:99"]

    check("a valid result citing evidence the response lacks: refused after the validator",
          isinstance(_raises(with_executor(citing)), ContractViolation))
    check("no executor of the two sees or needs the reader: neither reads the graph",
          "schema" not in inspect.getsource(service._describe_entities)
          and "schema" not in inspect.getsource(service._compare_entities))
    other = build_ontology_catalog(Graph().parse(data=PREFIXES + ONTOLOGY, format="turtle"))
    req = request("describe_entities", {"entity_uris": [EX + "Book"]})
    check("a reader over another catalog is refused", isinstance(_raises(lambda: execute_context_request(
        req, catalog=CATALOG, schema_reader=OntologySchemaReader(GRAPH, other))), ValueError))
    check("what is not a reader is refused", isinstance(_raises(lambda: execute_context_request(
        req, catalog=CATALOG, schema_reader=GRAPH)), TypeError))
    for name, parameters in (("describe_entities", {"entity_uris": [EX + "Book", EX + "hasAuthor", EX + "Absent"]}),
                             ("compare_entities", {"candidate_uris": [EX + "Person", EX + "PersonRole"],
                                                   "mention": "C1.M1"})):
        check(f"{name}: the same response with a reader as without, evidence included",
              run(name, parameters, new_evidence_id=allocator()) == run(name, parameters, new_evidence_id=allocator(),
                                                                        schema_reader=reader))
    check("EXECUTORS is unchanged after all of this", sorted(service.EXECUTORS) == IMPLEMENTED
          and sorted(service.SCOPE_NOTES) == IMPLEMENTED)
    check("a real operation without an executor still answers operation_not_implemented, with a reader too",
          without_executor("get_neighborhood", {"entity_uris": [EX + "hasAuthor"]},
                           schema_reader=reader)["error"]["code"] == "operation_not_implemented")
    for limit in range(1, 9):
        card = run("describe_entities", {"entity_uris": [EX + "deep"], "fields": ["domain_declarations"],
                                         "max_expression_depth": limit})["results"][0]
        read = [t.declaration() for t in reader.declarations(EX + "deep", "domain", max_expression_depth=limit)]
        check(f"depth {limit}: the reader cuts an expression exactly as describe_entities does",
              read == card["domain_declarations"])


STRUCTURE = """
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
ex:Book a owl:Class . ex:Article a owl:Class . ex:Person a owl:Class . ex:Org a owl:Class .
ex:anIndividual a ex:Person .
ex:p a owl:ObjectProperty, owl:TransitiveProperty, owl:FunctionalProperty, owl:AsymmetricProperty ;
    rdfs:domain ex:Book, ex:Article ; rdfs:range ex:Person, ex:Org ;
    rdfs:subPropertyOf ex:mid ; owl:inverseOf ex:outInverse, ex:bothWays ; owl:equivalentProperty ex:outEquivalent ;
    owl:propertyDisjointWith ex:outDisjoint .
ex:mid a owl:ObjectProperty ; rdfs:subPropertyOf ex:top .
ex:top a owl:ObjectProperty .
ex:low a owl:ObjectProperty ; rdfs:subPropertyOf ex:p .
ex:lower a owl:ObjectProperty ; rdfs:subPropertyOf ex:low .
ex:inInverse owl:inverseOf ex:p .
ex:bothWays owl:inverseOf ex:p .
ex:inEquivalent owl:equivalentProperty ex:p .
ex:inDisjoint owl:propertyDisjointWith ex:p .
ex:plain a owl:ObjectProperty .
ex:bare a owl:ObjectProperty .
ex:unionDomain a owl:ObjectProperty ; rdfs:domain [ a owl:Class ; owl:unionOf ( ex:Book ex:Article ) ] .
ex:restricted a owl:ObjectProperty ;
    rdfs:range [ a owl:Restriction ; owl:onProperty ex:p ; owl:someValuesFrom ex:Person ] .
ex:deep a owl:ObjectProperty ;
    rdfs:domain [ a owl:Class ; owl:unionOf ( ex:Book [ a owl:Class ;
        owl:intersectionOf ( ex:Article [ a owl:Class ; owl:complementOf ex:Person ] ) ] ) ] .
ex:unknownDomain a owl:ObjectProperty ; rdfs:domain [ ex:strange ex:Person ] .
ex:chained a owl:ObjectProperty ;
    owl:propertyChainAxiom ( ex:q ex:r ), ( ex:p [ owl:inverseOf ex:q ] ), ( ex:a ex:b ex:c ) .
ex:shortChain a owl:ObjectProperty ; owl:propertyChainAxiom ( ex:p ) .
ex:strangeChain a owl:ObjectProperty ; owl:propertyChainAxiom ( ex:p [ a owl:Class ] ) .
ex:cyclicChain a owl:ObjectProperty ; owl:propertyChainAxiom _:cell .
_:cell rdf:first ex:p ; rdf:rest _:cell .
ex:brokenChain a owl:ObjectProperty ; owl:propertyChainAxiom _:broken .
_:broken rdf:first ex:p .
ex:mixedChain a owl:ObjectProperty ; owl:propertyChainAxiom ( ex:p ex:q ), ( ex:p ) .
ex:anonymousSuper a owl:ObjectProperty ; rdfs:subPropertyOf [ owl:inverseOf ex:plain ] .
ex:anonymousSub a owl:ObjectProperty .
[ owl:inverseOf ex:q ] rdfs:subPropertyOf ex:anonymousSub .
ex:encodedInverse a owl:ObjectProperty .
ex:usesInverse a owl:ObjectProperty ; rdfs:subPropertyOf [ owl:inverseOf ex:encodedInverse ] .
ex:someone ex:undeclaredUse ex:someoneElse .
ex:PunnedClass a owl:Class .
ex:someone ex:PunnedClass ex:someoneElse .
ex:untypedDomain rdfs:domain ex:UndeclaredClass .
ex:untypedSub rdfs:subPropertyOf ex:plain .
ex:UndeclaredClass rdfs:subClassOf ex:Book .
ex:onlyRestricted a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:onlyOnProperty ;
    owl:someValuesFrom ex:Book ] .
"""
STRUCTURE_GRAPH = Graph().parse(data=PREFIXES + STRUCTURE, format="turtle")
STRUCTURE_CATALOG = build_ontology_catalog(STRUCTURE_GRAPH)
STRUCTURE_READER = OntologySchemaReader(STRUCTURE_GRAPH, STRUCTURE_CATALOG)
RDFS_NS = "http://www.w3.org/2000/01/rdf-schema#"
ALL_INCLUDE = sorted(PROPERTY_STRUCTURE_FIELDS)


def structure(uris, reader=STRUCTURE_READER, **options):
    parameters = {"property_uris": [EX + u if ":" not in u else u for u in uris]}
    for name in ("include", "max_expression_depth"):
        if name in options:
            parameters[name] = options.pop(name)
    return run("get_property_structure", parameters, catalog=reader.catalog, schema_reader=reader, **options)


def one(uri, *include, **options):
    return structure([uri], include=list(include), **options)["results"][0]


def uris(*names):
    return [EX + name for name in names]


def declared(items):
    return [(d["predicate"].rsplit("#", 1)[1], d["expression"].get("uri", d["expression"]["expression_type"]))
            for d in items]


def property_coverage_checks():
    found = structure(["p"])
    check("a catalogued property: found, one contract-valid result, success, the YAML's default include",
          coverage(found) == [("p", "found")] and found["status"] == "success" and found["error"] is None
          and validate_property_structure(found["results"][0]) and validate_response(found)
          and found["results"][0]["property_uri"] == EX + "p"
          and found["results"][0]["entity_types"] == ["object_property"]
          and found["results"][0]["fields_included"] == ["domain", "range", "inverse_of", "characteristics"])
    check("a class in the catalog: not_applicable, no result, not an error",
          (lambda r: coverage(r) == [("Book", "not_applicable")] and r["status"] == "empty" and r["results"] == []
           and r["error"] is None)(structure(["Book"])))
    check("an individual in the catalog: not_applicable", coverage(structure(["anIndividual"]))
          == [("anIndividual", "not_applicable")])
    check("a class also used as a predicate is declared a class: not_applicable, and no invalid result",
          "predicate" in STRUCTURE_READER.uri_positions(EX + "PunnedClass")
          and coverage(structure(["PunnedClass"])) == [("PunnedClass", "not_applicable")])
    label = RDFS_NS + "subClassOf"
    thing = str(OWL.ObjectProperty)
    check("structural terms in the graph, outside the catalog (a predicate, a class): not_applicable, not not_found",
          label not in STRUCTURE_CATALOG and thing not in STRUCTURE_CATALOG
          and coverage(structure([label, thing])) == [(label, "not_applicable"), (thing, "not_applicable")])
    absent = structure(["Absent"])
    check("a URI nowhere in the graph: not_found, empty, not an error",
          coverage(absent) == [("Absent", "not_found")] and absent["status"] == "empty" and absent["error"] is None)
    mixed = structure(["plain", "Absent", "Book", "p"])
    check("mixed: the request's order, coverage for each, results for the properties, partial for the not_found",
          coverage(mixed) == [("plain", "found"), ("Absent", "not_found"), ("Book", "not_applicable"), ("p", "found")]
          and [r["property_uri"] for r in mixed["results"]] == uris("plain", "p") and mixed["status"] == "partial")
    check("a not_applicable input alone leaves nothing unresolved: success",
          structure(["plain", "Book"])["status"] == "success")
    for name, reason in (("undeclaredUse", "used as a predicate"), ("untypedDomain", "the subject of rdfs:domain"),
                         ("untypedSub", "the subject of rdfs:subPropertyOf"),
                         ("onlyOnProperty", "the property of a restriction")):
        check(f"undeclared and {reason}: reads as a property, found, typed undeclared",
              (lambda r: coverage(r) == [(name, "found")] and r["results"][0]["entity_types"] == ["undeclared"])(
                  structure([name])))
    check("undeclared but only a class by its use (object of rdfs:domain, subject of rdfs:subClassOf): not_applicable",
          STRUCTURE_CATALOG.types_of(EX + "UndeclaredClass") == ["undeclared"]
          and coverage(structure(["UndeclaredClass"])) == [("UndeclaredClass", "not_applicable")])
    check("describe_entities' coverage stays its own: a structural term is still not_found there",
          coverage(run("describe_entities", {"entity_uris": [thing]}, catalog=STRUCTURE_CATALOG))
          == [(thing, "not_found")])
    bare = structure(["bare"], include=ALL_INCLUDE)
    check("a property with no structure: every requested field empty, no warning, success (absence is no error)",
          all(bare["results"][0][field] == [] for field in PROPERTY_STRUCTURE_FIELDS.values())
          and bare["warnings"] == [] and bare["status"] == "success" and bare["results"][0]["support_fact_keys"] == [])


def property_declaration_checks():
    p = one("p", "domain", "range")
    check("two domains stay two declarations, each with its own key: no union invented",
          declared(p["domain_declarations"]) == [("domain", EX + "Article"), ("domain", EX + "Book")]
          and all(d["expression"]["expression_type"] == "named_entity" for d in p["domain_declarations"])
          and [d["fact_key"] for d in p["domain_declarations"]]
          == [fact_key(EX + "p", RDFS_NS + "domain", {"uri": EX + name}) for name in ("Article", "Book")])
    check("two ranges stay two declarations, each with its own key",
          declared(p["range_declarations"]) == [("range", EX + "Org"), ("range", EX + "Person")]
          and [d["fact_key"] for d in p["range_declarations"]]
          == [fact_key(EX + "p", RDFS_NS + "range", {"uri": EX + name}) for name in ("Org", "Person")])
    check("the declarations are the catalog's, in its order",
          p["domain_declarations"] == STRUCTURE_CATALOG[EX + "p"]["domain_declarations"]
          and p["range_declarations"] == STRUCTURE_CATALOG[EX + "p"]["range_declarations"])
    check("a declaration's key is its own: not repeated in support_fact_keys", p["support_fact_keys"] == [])
    union = one("unionDomain", "domain")["domain_declarations"]
    check("an anonymous union stays one OntologyExpression with its operands, fact_key None",
          len(union) == 1 and union[0]["expression"]["expression_type"] == "union" and union[0]["fact_key"] is None
          and [o["uri"] for o in union[0]["expression"]["operands"]] == uris("Book", "Article"))
    restriction = one("restricted", "range")["range_declarations"]
    check("an anonymous restriction stays structured, fact_key None",
          len(restriction) == 1 and restriction[0]["fact_key"] is None
          and restriction[0]["expression"]["expression_type"] == "restriction"
          and restriction[0]["expression"]["on_property"] == {"uri": EX + "p", "inverse": False}
          and restriction[0]["expression"]["filler"]["uri"] == EX + "Person")
    whole = structure(["deep"], include=["domain"])
    check("depth 4 (default): the whole expression, success",
          whole["status"] == "success" and not whole["metadata"]["truncated"])
    cut = structure(["deep"], include=["domain"], max_expression_depth=2)
    expression = cut["results"][0]["domain_declarations"][0]["expression"]
    check("depth 2: cut into a truncated marker, partial, with its TruncationRecord",
          expression["expression_type"] == "union" and expression["operands"][1]["expression_type"] == "truncated"
          and expression["operands"][1]["omitted_node_count"] == 4 and cut["status"] == "partial"
          and cut["metadata"]["truncation"] == [{"dimension": "max_expression_depth", "limit": 2, "omitted": 4}])
    for limit in range(1, 9):
        card = run("describe_entities", {"entity_uris": [EX + "deep"], "fields": ["domain_declarations"],
                                         "max_expression_depth": limit}, catalog=STRUCTURE_CATALOG)["results"][0]
        check(f"depth {limit}: the same declarations as describe_entities",
              one("deep", "domain", max_expression_depth=limit)["domain_declarations"]
              == card["domain_declarations"])
    unknown = structure(["unknownDomain"], include=["domain"])
    check("an anonymous form no expression states: an unsupported node, an unsupported warning, partial, no truncation",
          unknown["results"][0]["domain_declarations"][0]["expression"]["expression_type"] == "unsupported"
          and [w["code"] for w in unknown["warnings"]] == [UNSUPPORTED_STRUCTURE]
          and unknown["warnings"][0]["item"] == EX + "unknownDomain" and unknown["status"] == "partial"
          and unknown["metadata"]["truncation"] == [] and not unknown["metadata"]["truncated"])


def property_hierarchy_checks():
    sub_of = RDFS_NS + "subPropertyOf"
    p = one("p", "sub_properties", "super_properties")
    check("p subPropertyOf mid: mid is a direct super property", p["super_properties"] == uris("mid"))
    check("low subPropertyOf p: low is a direct sub property", p["sub_properties"] == uris("low"))
    check("no transitive closure: top (via mid) and lower (via low) do not appear",
          EX + "top" not in p["super_properties"] and EX + "lower" not in p["sub_properties"])
    check("each read through its own triple's key, in the triple's direction",
          p["support_fact_keys"] == sorted([fact_key(EX + "p", sub_of, {"uri": EX + "mid"}),
                                            fact_key(EX + "low", sub_of, {"uri": EX + "p"})]))
    check("the middle of the chain sees only its neighbours",
          one("mid", "sub_properties", "super_properties")["sub_properties"] == uris("p")
          and one("mid", "super_properties")["super_properties"] == uris("top"))


def property_relation_checks():
    p = one("p", "inverse_of", "equivalent_properties", "disjoint_properties")
    check("inverse_of: stated from p, towards p or both ways, each property once, sorted",
          p["inverse_of"] == uris("bothWays", "inInverse", "outInverse"))
    check("equivalent_properties: stated either way, sorted", p["equivalent_properties"] == uris("inEquivalent",
                                                                                                 "outEquivalent"))
    check("disjoint_properties: stated either way, sorted", p["disjoint_properties"] == uris("inDisjoint", "outDisjoint"))
    inverse, equivalent, disjoint = (str(x) for x in (OWL.inverseOf, OWL.equivalentProperty, OWL.propertyDisjointWith))
    expected = sorted([
        fact_key(EX + "p", inverse, {"uri": EX + "outInverse"}), fact_key(EX + "p", inverse, {"uri": EX + "bothWays"}),
        fact_key(EX + "bothWays", inverse, {"uri": EX + "p"}), fact_key(EX + "inInverse", inverse, {"uri": EX + "p"}),
        fact_key(EX + "p", equivalent, {"uri": EX + "outEquivalent"}),
        fact_key(EX + "inEquivalent", equivalent, {"uri": EX + "p"}),
        fact_key(EX + "p", disjoint, {"uri": EX + "outDisjoint"}), fact_key(EX + "inDisjoint", disjoint, {"uri": EX + "p"})])
    check("support_fact_keys: exactly the asserted triples, in their real orientation, both for a two-way statement",
          p["support_fact_keys"] == expected)
    check("no second hop through a relation: inInverse's structure names only p",
          one("inInverse", "inverse_of")["inverse_of"] == uris("p"))
    anonymous = structure(["anonymousSuper"], include=["super_properties"])
    check("subPropertyOf an anonymous inverse: not in the URI list, not a blank node, unsupported, partial, not cut",
          anonymous["results"][0]["super_properties"] == [] and anonymous["results"][0]["support_fact_keys"] == []
          and [w["code"] for w in anonymous["warnings"]] == [UNSUPPORTED_STRUCTURE]
          and anonymous["status"] == "partial" and anonymous["metadata"]["truncation"] == [])
    below = structure(["anonymousSub"], include=["sub_properties"])
    check("an anonymous sub property: left out and reported the same way",
          below["results"][0]["sub_properties"] == [] and below["status"] == "partial"
          and [w["code"] for w in below["warnings"]] == [UNSUPPORTED_STRUCTURE])
    encoded = structure(["encodedInverse"], include=["inverse_of"])
    check("[ owl:inverseOf p ] encodes inverse(p) inside an expression: no relation to report, no warning, success",
          encoded["results"][0]["inverse_of"] == [] and encoded["warnings"] == [] and encoded["status"] == "success")


def property_characteristic_checks():
    p = one("p", "characteristics")
    check("several characteristics, in the contract's order, not the graph's",
          p["characteristics"] == ["functional", "transitive", "asymmetric"])
    check("each one's provenance: the key of its rdf:type triple",
          p["support_fact_keys"] == sorted(fact_key(EX + "p", str(RDF.type), {"uri": str(t)})
                                           for t in (OWL.FunctionalProperty, OWL.TransitiveProperty,
                                                     OWL.AsymmetricProperty)))
    check("the same ones as the catalog's",
          sorted(p["characteristics"]) == sorted(STRUCTURE_CATALOG[EX + "p"]["characteristics"]))


def chain_member(name, inverse=False):
    return {"uri": EX + name, "inverse": inverse}


def property_chain_checks():
    chains = one("chained", "property_chains")
    check("several chains, each once, in a fixed order; members in list order, of plain properties",
          chains["property_chains"] == [[chain_member("a"), chain_member("b"), chain_member("c")],
                                        [chain_member("p"), chain_member("q", True)],
                                        [chain_member("q"), chain_member("r")]])
    check("an inverse member stays structured (uri, inverse), never a string",
          chains["property_chains"][1][1] == {"uri": EX + "q", "inverse": True})
    check("a chain adds no support key: an RDF list has none", chains["support_fact_keys"] == [])
    for name, problem in (("shortChain", "too_short"), ("strangeChain", "unsupported_member"),
                          ("cyclicChain", "cycle"), ("brokenChain", "malformed")):
        response = structure([name], include=["property_chains"])
        check(f"{name}: no chain invented, an unsupported warning naming {problem}, partial, no truncation",
              response["results"][0]["property_chains"] == []
              and [(w["code"], w["item"]) for w in response["warnings"]] == [(UNSUPPORTED_STRUCTURE, EX + name)]
              and problem in response["warnings"][0]["message"] and response["status"] == "partial"
              and response["metadata"]["truncation"] == [])
    mixed = structure(["mixedChain"], include=["property_chains"])
    check("a good chain next to a bad one: the good one is kept whole, the bad one reported",
          mixed["results"][0]["property_chains"] == [[chain_member("p"), chain_member("q")]]
          and mixed["status"] == "partial" and "too_short" in mixed["warnings"][0]["message"])


def property_include_checks():
    identity = {"property_uri", "entity_types", "fields_included", "support_fact_keys", "evidence_ids"}
    for name, field in PROPERTY_STRUCTURE_FIELDS.items():
        result = one("p", name)
        check(f"include {name}: fills {field} and nothing else", set(result) == identity | {field}
              and result["fields_included"] == [name])
    check("the two names that differ are mapped: domain -> domain_declarations, range -> range_declarations",
          "domain" not in one("p", "domain") and "domain_declarations" in one("p", "domain")
          and "range" not in one("p", "range") and "range_declarations" in one("p", "range"))
    combined = one("p", "range", "characteristics", "sub_properties")
    check("a combination: exactly its fields, fields_included in the requested order",
          set(combined) == identity | {"range_declarations", "characteristics", "sub_properties"}
          and combined["fields_included"] == ["range", "characteristics", "sub_properties"])
    check("support_fact_keys holds only what the requested fields rest on",
          one("p", "range")["support_fact_keys"] == [] and len(one("p", "super_properties")["support_fact_keys"]) == 1)
    calls = []

    class Counting(OntologySchemaReader):
        def property_chains(self, uri, **options):
            calls.append("chains")
            return super().property_chains(uri, **options)

        def characteristics(self, uri):
            calls.append("characteristics")
            return super().characteristics(uri)

        def declarations(self, uri, kind, **options):
            calls.append(kind)
            return super().declarations(uri, kind, **options)

    structure(["p"], include=["inverse_of"], reader=Counting(STRUCTURE_GRAPH, STRUCTURE_CATALOG))
    check("a field not requested is not computed", calls == [])
    structure(["p"], include=["domain", "property_chains"], reader=Counting(STRUCTURE_GRAPH, STRUCTURE_CATALOG))
    check("a field requested is", calls == ["domain", "chains"])
    check("an unread problem stays unread: a bad chain does not touch a request without property_chains",
          structure(["shortChain"], include=["domain"])["status"] == "success")


def property_evidence_checks():
    all_fields = {"include": ALL_INCLUDE}
    plain = structure(["p", "chained", "unionDomain"], **all_fields)
    recorded = structure(["p", "chained", "unionDomain"], new_evidence_id=allocator(), **all_fields)
    check("without an allocator (record_evidence false): no evidence, every evidence_ids empty, still valid",
          plain["evidence"] == [] and all(r["evidence_ids"] == [] for r in plain["results"])
          and validate_response(plain))

    def without_ids(response):
        return [{k: v for k, v in r.items() if k != "evidence_ids"} for r in response["results"]]

    check("evidence is another layer: the structure and its keys are the same with it and without it",
          without_ids(plain) == without_ids(recorded))
    by_id = {e["evidence_id"]: e for e in recorded["evidence"]}
    check("with an allocator: every cited id is a record of the response, every record cited, each valid",
          validate_response(recorded) and set(by_id) == {i for r in recorded["results"] for i in r["evidence_ids"]}
          and all(validate_evidence(e) for e in recorded["evidence"]))
    p, chained, union = recorded["results"]
    facts = [by_id[i] for i in p["evidence_ids"]]
    declarations = p["domain_declarations"] + p["range_declarations"]
    check("each fact's evidence carries its real key: declarations and support keys, and only those",
          {e["fact_key"] for e in facts} == {d["fact_key"] for d in declarations} | set(p["support_fact_keys"])
          and all(e["kind"] == "ontology_assertion" for e in facts))
    incoming = next(e for e in facts if e["subject"] == EX + "low")
    check("evidence of an incoming relation states the triple as asserted (subject low, object p)",
          incoming["object"] == {"uri": EX + "p"} and incoming["predicate"] == RDFS_NS + "subPropertyOf")
    functional = next(e for e in facts if e["object"] == {"uri": str(OWL.FunctionalProperty)})
    check("a characteristic's evidence is its rdf:type triple",
          functional["predicate"] == str(RDF.type) and functional["subject"] == EX + "p")
    anonymous = [by_id[i] for i in union["evidence_ids"]]
    check("an anonymous declaration: evidence with the expression and fact_key None, no invented key",
          union["domain_declarations"][0]["fact_key"] is None and len(anonymous) == 1
          and anonymous[0]["fact_key"] is None and anonymous[0]["kind"] == "ontology_assertion"
          and anonymous[0]["object"] == {"expression": union["domain_declarations"][0]["expression"]})
    pointers = [by_id[i] for i in chained["evidence_ids"]]
    check("chains, which have no key: one pointer to that field of the result, supporting nothing by itself",
          [(e["kind"], e["fact_key"], e["result_pointer"], e["supporting_evidence_ids"]) for e in pointers]
          == [("operation_result", None, "results[1].property_chains", [])])
    check("no chain, no pointer", one("plain", "property_chains", new_evidence_id=allocator())["evidence_ids"] == [])
    shared = structure(["p", "bothWays"], include=["inverse_of"], new_evidence_id=allocator())
    keys = [e["fact_key"] for e in shared["evidence"]]
    check("one fact, one evidence: the triple cited for both its ends has one id",
          len(keys) == len(set(keys)) and set(shared["results"][0]["evidence_ids"])
          & set(shared["results"][1]["evidence_ids"]))
    loop_graph = Graph().parse(data=PREFIXES + "ex:loop a owl:ObjectProperty ; rdfs:subPropertyOf ex:loop .",
                               format="turtle")
    loop_catalog = build_ontology_catalog(loop_graph)
    loop = structure(["loop"], reader=OntologySchemaReader(loop_graph, loop_catalog),
                     include=["sub_properties", "super_properties"], new_evidence_id=allocator())
    check("a triple behind two fields is one key and one evidence (ex:loop subPropertyOf ex:loop, as asserted)",
          loop["results"][0]["sub_properties"] == uris("loop") == loop["results"][0]["super_properties"]
          and len(loop["results"][0]["support_fact_keys"]) == 1 and len(loop["evidence"]) == 1)
    dump = json.dumps([recorded, structure(["cyclicChain", "strangeChain", "anonymousSuper", "anonymousSub"],
                                           include=ALL_INCLUDE)])
    check("no blank node identifier in results, evidence or warnings",
          not any(str(node) in dump for node in STRUCTURE_GRAPH.all_nodes() if isinstance(node, BNode)))
    check("no authorization: no link, decision or accepted term in the response",
          not any(word in dump for word in ("link_id", "EntityLink", "accepted_terms", "authorized")))


def property_limit_checks():
    members = " ".join(f"ex:m{n}" for n in range(257))
    graph = Graph().parse(data=PREFIXES + f"ex:long a owl:ObjectProperty ; owl:propertyChainAxiom ( {members} ) .",
                          format="turtle")
    reader = OntologySchemaReader(graph, build_ontology_catalog(graph))
    long_chain = structure(["long"], reader=reader, include=["property_chains"])
    check("a chain over the list limit: left out, partial, truncated on property_chain_items at 256",
          long_chain["results"][0]["property_chains"] == [] and long_chain["status"] == "partial"
          and long_chain["metadata"]["truncation"] == [{"dimension": "property_chain_items", "limit": 256, "omitted": 1}]
          and long_chain["warnings"] == [])
    nested = "ex:Book"
    for _ in range(12):
        nested = f"[ a owl:Class ; owl:complementOf {nested} ]"
    graph = Graph().parse(data=PREFIXES + f"ex:huge a owl:ObjectProperty ; rdfs:domain {nested} .", format="turtle")
    reader = OntologySchemaReader(graph, build_ontology_catalog(graph))
    huge = structure(["huge"], reader=reader, include=["domain"], max_expression_depth=8)
    check("an expression over the catalog's limit at depth 8: a limit, so partial and truncated, not unsupported",
          huge["status"] == "partial" and huge["warnings"] == []
          and {"dimension": "expression_build_limit", "limit": 8, "omitted": None} in huge["metadata"]["truncation"])
    several = structure(["deep", "shortChain", "anonymousSuper"], include=["domain", "property_chains",
                                                                           "super_properties"],
                        max_expression_depth=2)
    check("both in one response stay told apart: the cut a truncation record, the rest one warning per input",
          several["metadata"]["truncation"] == [{"dimension": "max_expression_depth", "limit": 2, "omitted": 4}]
          and [(w["code"], w["item"]) for w in several["warnings"]]
          == [(UNSUPPORTED_STRUCTURE, EX + "shortChain"), (UNSUPPORTED_STRUCTURE, EX + "anonymousSuper")]
          and several["status"] == "partial")
    check("the scope note states what the operation is not",
          all(word in structure(["p"])["metadata"]["scope_note"] for word in ("no inference", "transitive closure",
                                                                              "semantic ranking")))


def property_negative_checks():
    def refused(parameters):
        return run("get_property_structure", parameters, catalog=STRUCTURE_CATALOG, schema_reader=STRUCTURE_READER,
                   validate=False)

    invalid = {"an unknown include": ({"property_uris": uris("p"), "include": ["hierarchy"]}, "include"),
               "an empty property_uris": ({"property_uris": []}, "property_uris"),
               "21 property_uris": ({"property_uris": [EX + f"p{n}" for n in range(21)]}, "property_uris"),
               "a URI that is not one": ({"property_uris": ["not a uri"]}, "property_uris"),
               "depth 0": ({"property_uris": uris("p"), "max_expression_depth": 0}, "max_expression_depth"),
               "depth 9": ({"property_uris": uris("p"), "max_expression_depth": 9}, "max_expression_depth")}
    for label, (parameters, name) in invalid.items():
        response = refused(parameters)
        check(f"{label}: invalid_parameter on {name}, nothing executed",
              response["status"] == "error" and response["error"]["code"] == "invalid_parameter"
              and response["error"]["parameter"] == name and response["results"] == [])
    check("a parameter the YAML does not declare: unknown_parameter",
          refused({"property_uris": uris("p"), "limit": 1})["error"]["code"] == "unknown_parameter")
    check("a requester the YAML does not allow: requester_not_allowed", run(
        "get_property_structure", {"property_uris": uris("p")}, catalog=STRUCTURE_CATALOG, requester="entity_linker",
        schema_reader=STRUCTURE_READER)["error"]["code"] == "requester_not_allowed")
    check("no schema_reader wired: a caller's error, not a response",
          isinstance(_raises(lambda: run("get_property_structure", {"property_uris": uris("p")},
                                         catalog=STRUCTURE_CATALOG)), ValueError))
    good = one("p", "inverse_of", "property_chains", "domain")
    chained = one("chained", "property_chains")

    def broken(value, change, needle=""):
        value = copy.deepcopy(value)
        change(value)
        failure = _raises(lambda: validate_property_structure(value))
        return isinstance(failure, ContractViolation) and needle in str(failure)

    check("the validator refuses an item without its key", broken(good, lambda v: v.update(support_fact_keys=[]),
                                                                  "support"))
    check("the validator refuses a key of no listed fact", broken(good, lambda v: v["inverse_of"].pop()))
    check("the validator refuses a field not in fields_included", broken(good, lambda v: v.update(range_declarations=[])))
    check("the validator refuses a requested field left out", broken(good, lambda v: v.pop("inverse_of")))
    check("the validator refuses an inverse flattened into a string",
          broken(chained, lambda v: v["property_chains"][1].__setitem__(1, "inverse " + EX + "q")))
    check("the validator refuses a one-member chain", broken(chained, lambda v: v["property_chains"].append(
        [chain_member("p")])))

    def tampered(inputs, outcome):
        service._get_property_structure(inputs, outcome)
        outcome.results[0]["inverse_of"].append(EX + "invented")

    check("a result built wrong never leaves the dispatcher", isinstance(
        _raises(lambda: with_executor(tampered)(schema_reader=OntologySchemaReader(GRAPH, CATALOG))), ContractViolation))


def property_determinism_checks():
    lines = STRUCTURE_GRAPH.serialize(format="nt").strip().splitlines()
    dumps = set()
    uris_asked = ["p", "chained", "unionDomain", "restricted", "deep", "unknownDomain", "shortChain", "cyclicChain",
                  "anonymousSuper", "Book", "Absent"]
    for seed in range(12):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        graph = Graph().parse(data="\n".join(shuffled), format="nt")
        reader = OntologySchemaReader(graph, build_ontology_catalog(graph))
        dumps.add(json.dumps(structure(uris_asked, reader=reader, include=ALL_INCLUDE, max_expression_depth=2,
                                       new_evidence_id=allocator()), sort_keys=True))
    check("determinism: 12 triple orders, the same response byte for byte, evidence ids included", len(dumps) == 1)
    before = sorted(STRUCTURE_GRAPH.serialize(format="nt").splitlines())
    catalog_before = json.dumps({uri: STRUCTURE_CATALOG[uri] for uri in STRUCTURE_CATALOG})
    req = request("get_property_structure", {"property_uris": uris("p"), "include": ALL_INCLUDE})
    req_before = copy.deepcopy(req)
    execute_context_request(req, catalog=STRUCTURE_CATALOG, schema_reader=STRUCTURE_READER)
    check("immutability: request, catalog and triple count unchanged",
          req == req_before and catalog_before == json.dumps({uri: STRUCTURE_CATALOG[uri] for uri in STRUCTURE_CATALOG})
          and len(before) == len(STRUCTURE_GRAPH))


FIND = """
ex:Book a owl:Class . ex:Article a owl:Class . ex:Thesis a owl:Class ; rdfs:subClassOf ex:Book .
ex:Work a owl:Class . ex:Book rdfs:subClassOf ex:Work . ex:Tome a owl:Class ; owl:equivalentClass ex:Book .
ex:Person a owl:Class . ex:Org a owl:Class . ex:Unused a owl:Class .
ex:bookOnly a owl:ObjectProperty ; rdfs:domain ex:Book .
ex:rangeOnly a owl:ObjectProperty ; rdfs:range ex:Person .
ex:bookPerson a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:bookOrg a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Org .
ex:articlePerson a owl:ObjectProperty ; rdfs:domain ex:Article ; rdfs:range ex:Person .
ex:twoDomains a owl:ObjectProperty ; rdfs:domain ex:Book, ex:Article .
ex:inUnion a owl:ObjectProperty ; rdfs:domain [ a owl:Class ; owl:unionOf ( ex:Book ex:Article ) ] .
ex:inIntersection a owl:ObjectProperty ; rdfs:domain [ a owl:Class ; owl:intersectionOf ( ex:Book ex:Article ) ] .
ex:nestedUnion a owl:ObjectProperty ; rdfs:domain [ a owl:Class ; owl:unionOf (
    ex:Org [ a owl:Class ; owl:intersectionOf ( ex:Book ex:Article ) ] ) ] .
ex:inRestriction a owl:ObjectProperty ;
    rdfs:domain [ a owl:Restriction ; owl:onProperty ex:bookOnly ; owl:someValuesFrom ex:Book ] .
ex:inComplement a owl:ObjectProperty ; rdfs:domain [ a owl:Class ; owl:complementOf ex:Book ] .
ex:sameUnionTwice a owl:ObjectProperty ; rdfs:domain [ a owl:Class ; owl:unionOf ( ex:Org ex:Thesis ) ],
    [ a owl:Class ; owl:unionOf ( ex:Org ex:Thesis ) ] .
ex:title a owl:DatatypeProperty ; rdfs:domain ex:Article ; rdfs:range xsd:string .
ex:note a owl:AnnotationProperty ; rdfs:domain ex:Article .
ex:plainRdf a <http://www.w3.org/1999/02/22-rdf-syntax-ns#Property> ; rdfs:domain ex:Article .
ex:both a owl:ObjectProperty, owl:DatatypeProperty ; rdfs:domain ex:Article .
ex:zOne a owl:ObjectProperty ; rdfs:domain ex:Article .
ex:zTwo a owl:ObjectProperty ; rdfs:domain ex:Article .
ex:untyped rdfs:domain ex:Article .
ex:classWithDomain a owl:Class ; rdfs:domain ex:Article .
ex:punned a owl:Class, owl:ObjectProperty ; rdfs:domain ex:Article .
ex:schemaOrg a owl:ObjectProperty ; rdfs:domain ex:Unused ;
    <http://schema.org/domainIncludes> ex:Unused ; <https://schema.org/rangeIncludes> ex:Unused .
ex:circular a owl:ObjectProperty ; rdfs:domain ex:Org ; rdfs:range ex:Org .
ex:misleading a owl:ObjectProperty ; rdfs:label "Book", "Person" ; skos:altLabel "Book" ;
    skos:definition "Relates a Book to a Person" ; rdfs:domain ex:Org .
ex:Book rdfs:label "misleading" ; skos:altLabel "circular" .
"""
FIND_GRAPH = Graph().parse(data=PREFIXES + FIND, format="turtle")
FIND_CATALOG = build_ontology_catalog(FIND_GRAPH)
FIND_READER = OntologySchemaReader(FIND_GRAPH, FIND_CATALOG)
XSD_STRING = "http://www.w3.org/2001/XMLSchema#string"


def find(domain=(), range_=(), reader=FIND_READER, validate=True, **parameters):
    parameters = {"domain_uris": [EX + u if ":" not in u else u for u in domain],
                  "range_uris": [EX + u if ":" not in u else u for u in range_], **parameters}
    return run("find_properties", parameters, catalog=reader.catalog, schema_reader=reader, validate=validate,
               **({"new_evidence_id": parameters.pop("new_evidence_id")} if "new_evidence_id" in parameters else {}))


def found(*args, **options):
    return [r["property_uri"].replace(EX, "") for r in find(*args, limit=50, **options)["results"]]


def match_of(name, *args, **options):
    return next(r for r in find(*args, limit=50, **options)["results"] if r["property_uri"] == EX + name)


def find_direct_checks():
    named = match_of("bookOnly", ["Book"])
    declaration = named["matched_declarations"][0]
    check("a named domain matches: criterion, the declaration whole, the matched URI, its real key",
          named["matched_on"] == ["domain"] and declaration["criterion"] == "domain"
          and declaration["matched_uris"] == [EX + "Book"]
          and declaration["declaration"] == FIND_CATALOG[EX + "bookOnly"]["domain_declarations"][0]
          and declaration["declaration"]["fact_key"] == fact_key(EX + "bookOnly", RDFS_NS + "domain", {"uri": EX + "Book"}))
    check("the result is a contract-valid PropertyMatch with the property's types",
          validate_property_match(named) and named["entity_types"] == ["object_property"])
    ranged = match_of("rangeOnly", (), ["Person"])
    check("a named range matches, criterion range, real key",
          ranged["matched_on"] == ["range"] and ranged["matched_declarations"][0]["criterion"] == "range"
          and ranged["matched_declarations"][0]["declaration"]["fact_key"]
          == fact_key(EX + "rangeOnly", RDFS_NS + "range", {"uri": EX + "Person"}))
    check("a domain query does not read ranges, nor a range query domains",
          "rangeOnly" not in found(["Person"]) and "bookOnly" not in found((), ["Book"]))
    union = match_of("inUnion", ["Book"])["matched_declarations"]
    check("a direct member of a root union matches; the union stays whole, fact_key None, only the asked URI listed",
          len(union) == 1 and union[0]["declaration"]["expression"]["expression_type"] == "union"
          and [o["uri"] for o in union[0]["declaration"]["expression"]["operands"]] == uris("Book", "Article")
          and union[0]["declaration"]["fact_key"] is None and union[0]["matched_uris"] == uris("Book"))
    check("the other member matches too", "inUnion" in found(["Article"]))
    book = found(["Book"])
    check("a member of a root intersection only: no match", "inIntersection" not in book)
    check("inside a restriction: no match", "inRestriction" not in book)
    check("inside a complement: no match", "inComplement" not in book)
    check("an intersection nested in a union: no match for its members",
          "nestedUnion" not in book and "nestedUnion" not in found(["Article"]))
    check("the union's direct named member beside it still matches, and lists only itself",
          match_of("nestedUnion", ["Org"])["matched_declarations"][0]["matched_uris"] == uris("Org"))
    check("no hierarchy: Work (a superclass of Book) and Thesis (a subclass) do not reach Book's properties",
          "bookOnly" not in found(["Work"]) and "bookOnly" not in found(["Thesis"]))
    check("no equivalence: Tome (equivalent to Book) does not reach them", found(["Tome"]) == [])


def find_declaration_checks():
    both = match_of("twoDomains", ["Book", "Article"])["matched_declarations"]
    check("two domains, both asked: two declarations, each with its URI and its key, no union invented",
          [(d["declaration"]["expression"]["uri"], d["matched_uris"]) for d in both]
          == [(EX + "Article", uris("Article")), (EX + "Book", uris("Book"))]
          and len({d["declaration"]["fact_key"] for d in both}) == 2
          and all(d["declaration"]["expression"]["expression_type"] == "named_entity" for d in both))
    single = match_of("twoDomains", ["Book"])["matched_declarations"]
    check("only one asked: only the declaration that caused the match", len(single) == 1
          and single[0]["declaration"]["expression"]["uri"] == EX + "Book")
    union = match_of("inUnion", ["Article", "Book"])["matched_declarations"]
    check("two URIs of one union: one declaration, matched_uris in the request's order",
          len(union) == 1 and union[0]["matched_uris"] == uris("Article", "Book"))
    twice = match_of("sameUnionTwice", ["Org"])["matched_declarations"]
    check("two triples with equal anonymous objects: two declarations, as the catalog keeps them", len(twice) == 2)
    schema = match_of("schemaOrg", ["Unused"], ["Unused"])
    check("schema.org's domainIncludes and rangeIncludes are read like the catalog reads them, each its own declaration",
          [d["declaration"]["predicate"] for d in schema["matched_declarations"]]
          == ["http://schema.org/domainIncludes", RDFS_NS + "domain", "https://schema.org/rangeIncludes"])
    two_sides = match_of("bookPerson", ["Book"], ["Person"])
    check("domain and range: both criteria in matched_on, domain first, each declaration under its own",
          two_sides["matched_on"] == ["domain", "range"]
          and [d["criterion"] for d in two_sides["matched_declarations"]] == ["domain", "range"])


def find_filter_checks():
    check("OR within domain_uris: Book or Article", {"bookOnly", "articlePerson"} <= set(found(["Book", "Article"])))
    check("OR within range_uris: Person or Org", {"bookPerson", "bookOrg"} <= set(found((), ["Person", "Org"])))
    check("AND between the sides: (domain Book) AND (range Person)", found(["Book"], ["Person"]) == ["bookPerson"])
    check("(domain Book OR Article) AND (range Person): the YAML's reading",
          found(["Book", "Article"], ["Person"]) == ["articlePerson", "bookPerson"])
    check("(domain Book) AND (range Person OR Org)", found(["Book"], ["Person", "Org"]) == ["bookOrg", "bookPerson"])
    check("the range matters when a domain is given: bookOnly (no range) and bookOrg are out",
          not {"bookOnly", "bookOrg"} & set(found(["Book"], ["Person"])))
    check("a property with no declaration on a side does not match that side",
          "rangeOnly" not in found(["Book"], ["Person"]))
    check("an empty list is no criterion: an empty range_uris does not require a range", "bookOnly" in found(["Book"], []))
    for parameters, label in (({}, "nothing given"), ({"domain_uris": [], "range_uris": []}, "both lists empty"),
                              ({"property_kinds": ["object_property"]}, "property_kinds alone")):
        response = run("find_properties", parameters, catalog=FIND_CATALOG, schema_reader=FIND_READER, validate=False)
        check(f"{label}: refused by the YAML's at_least_one_non_empty, nothing executed",
              response["status"] == "error" and response["error"]["code"] == "constraint_violation"
              and response["results"] == [])


def find_kind_checks():
    article = found(["Article"])
    check("no property_kinds: every kind of property, undeclared ones used as properties too",
          {"title", "note", "plainRdf", "both", "untyped", "articlePerson"} <= set(article))
    for kind, name in (("datatype_property", "title"), ("annotation_property", "note"), ("rdf_property", "plainRdf")):
        check(f"property_kinds [{kind}]: {name}, by its type", name in found(["Article"], property_kinds=[kind])
              and "articlePerson" not in found(["Article"], property_kinds=[kind]))
    objects = found(["Article"], property_kinds=["object_property"])
    check("a non-matching kind is out", "title" not in objects and "note" not in objects and "articlePerson" in objects)
    several = found(["Article"], property_kinds=["object_property", "datatype_property"])
    check("several kinds: any of them; a property of both types appears once",
          several.count("both") == 1 and "title" in several and "articlePerson" in several)
    check("property_kinds excludes an undeclared one, which has no kind", "untyped" not in objects)
    check("what is no property never matches, however declared: a class with a domain", "classWithDomain" not in article)
    check("a class also typed as a property is one", "punned" in article and "punned" in objects
          and match_of("punned", ["Article"])["entity_types"] == ["class", "object_property"])
    check("a filter on kinds does not count as a criterion for matched_on",
          match_of("title", ["Article"], property_kinds=["datatype_property"])["matched_on"] == ["domain"])


def find_coverage_checks():
    catalogued = find(["Book"], limit=50)
    check("a catalogued URI: found, success", coverage(catalogued) == [("Book", "found")]
          and catalogued["status"] == "success")
    structural = find((), [XSD_STRING])
    check("a URI only in the graph (xsd:string): not_applicable, not not_found, and it still filters",
          XSD_STRING not in FIND_CATALOG and coverage(structural) == [(XSD_STRING, "not_applicable")]
          and [r["property_uri"] for r in structural["results"]] == uris("title")
          and structural["status"] == "success")
    check("being a filter does not make it a candidate: xsd:string is in no result as a property",
          all(r["property_uri"] != XSD_STRING for r in structural["results"]))
    absent = find(["Absent"])
    check("a URI nowhere: not_found, empty, not an error",
          coverage(absent) == [("Absent", "not_found")] and absent["status"] == "empty" and absent["error"] is None)
    no_match = find(["Unused"], ["Org"])
    check("a catalogued URI nothing declares: found, empty, complete; nothing matched is no input not found",
          coverage(no_match) == [("Unused", "found"), ("Org", "found")] and no_match["status"] == "empty"
          and not no_match["metadata"]["truncated"] and no_match["warnings"] == [])
    mixed = find(["Book", "Absent"], ["Person", XSD_STRING], limit=50)
    check("mixed: coverage for each, domain side first, in the request's order; a not_found makes it partial",
          coverage(mixed) == [("Book", "found"), ("Absent", "not_found"), ("Person", "found"),
                              (XSD_STRING, "not_applicable")] and mixed["status"] == "partial"
          and [r["property_uri"] for r in mixed["results"]] == uris("bookPerson"))
    same = find(["Org"], ["Org"])
    check("a URI on both sides is one input: one coverage entry, and it must match on both",
          coverage(same) == [("Org", "found")] and [r["property_uri"] for r in same["results"]] == uris("circular"))
    property_filter = find(["bookOnly"])
    check("a property given as a filter is an entity like any other: found, and nothing matches it",
          coverage(property_filter) == [("bookOnly", "found")] and property_filter["status"] == "empty")
    check("the operation needs its reader, whatever the inputs: a missing one is the caller's error",
          isinstance(_raises(lambda: run("find_properties", {"domain_uris": uris("Book")}, catalog=FIND_CATALOG)),
                     ValueError))


def find_limit_checks():
    everything = found(["Article"])
    check("results in ascending URI order", everything == sorted(everything) and len(everything) >= 8)
    default = find(["Article"])
    check("the default limit is the YAML's, 10; over it the response is partial, with a limit record",
          len(everything) > 10 and len(default["results"]) == 10 and default["status"] == "partial"
          and default["metadata"]["truncated"]
          and default["metadata"]["truncation"] == [{"dimension": "limit", "limit": 10, "omitted": len(everything) - 10}])
    two = find(["Article"], limit=2)
    check("limit 2: the first two of the same order; omitted counts the rest",
          [r["property_uri"].replace(EX, "") for r in two["results"]] == everything[:2]
          and two["metadata"]["truncation"] == [{"dimension": "limit", "limit": 2, "omitted": len(everything) - 2}])
    exact = find(["Book"], ["Person"], limit=1)
    check("exactly as many as the limit: nothing truncated, success",
          len(exact["results"]) == 1 and exact["status"] == "success" and not exact["metadata"]["truncated"])
    names = found(["Book", "Article"])
    check("no order by number of matches: twoDomains, with the most declarations, keeps its URI's place",
          names == sorted(names) and names[0] != "twoDomains"
          and len(match_of("twoDomains", ["Book", "Article"])["matched_declarations"]) == 2
          and max(len(r["matched_declarations"]) for r in find(["Book", "Article"], limit=50)["results"]) == 2)
    allowed = {"property_uri", "entity_types", "matched_on", "matched_declarations", "declaration_evidence_ids"}
    check("no field but the contract's: no score, similarity or rank",
          all(set(r) == allowed for r in default["results"]))
    dump = json.dumps(default).lower()
    check("nor anywhere in the response", not any(word in dump.replace("truncation", "") for word in (
        '"score', "similarity", '"rank', "confidence", "winner")))
    note = default["metadata"]["scope_note"]
    check("the scope note states it", all(word in note for word in ("No hierarchy", "no ranking", "URI order")))
    check("a result of the limit's cut cites no evidence of what was cut",
          len(find(["Article"], limit=2, new_evidence_id=allocator())["evidence"]) == 2)


def find_structural_only_checks():
    check("a label, an alias or a definition never matches: 'misleading' is labelled Book, Person, defined so",
          "misleading" not in found(["Book"]) and "misleading" not in found((), ["Person"])
          and "misleading" in found(["Org"]))
    check("a class labelled like a property does not bring that property: Book is labelled 'misleading'",
          "misleading" not in found(["Book"]) and "circular" not in found(["Book"]))
    lexical = found(["Book"])
    stripped = Graph()
    for triple in FIND_GRAPH:
        if str(triple[1]) not in (RDFS_NS + "label", "http://www.w3.org/2004/02/skos/core#altLabel",
                                  "http://www.w3.org/2004/02/skos/core#definition"):
            stripped.add(triple)
    reader = OntologySchemaReader(stripped, build_ontology_catalog(stripped))
    check("the same results with every label, alias and definition removed", found(["Book"], reader=reader) == lexical)
    source = inspect.getsource(service._find_properties) + inspect.getsource(service._matched_declarations)
    check("no lexical field and no ranking in the executor's source",
          not any(word in source for word in ("candidate_retrieval", "normalize_", '"labels"', '"aliases"',
                                              '"definitions"', "derived_names")))
    check("no other operation runs: the executor does not call get_property_structure",
          "_get_property_structure" not in source and "_StructureRead" not in source)
    dump = json.dumps(find(["Book"], limit=50)["results"])
    check("the results carry no label nor any name text", "misleading" not in dump.replace(EX + "misleading", "")
          and '"labels"' not in dump)


def find_evidence_checks():
    plain = find(["Book"], ["Person", "Org"], limit=50)
    recorded = find(["Book"], ["Person", "Org"], limit=50, new_evidence_id=allocator())

    def without_ids(response):
        return [{k: v for k, v in r.items() if k != "declaration_evidence_ids"} for r in response["results"]]

    check("without an allocator: no evidence, ids empty, and the same matches",
          plain["evidence"] == [] and all(r["declaration_evidence_ids"] == [] for r in plain["results"])
          and without_ids(plain) == without_ids(recorded) and recorded["evidence"])
    by_id = {e["evidence_id"]: e for e in recorded["evidence"]}
    first = recorded["results"][0]
    check("with an allocator: one ontology_assertion per matched declaration, with its key, subject and object",
          [(by_id[i]["kind"], by_id[i]["fact_key"], by_id[i]["subject"], by_id[i]["object"])
           for i in first["declaration_evidence_ids"]]
          == [("ontology_assertion", d["declaration"]["fact_key"], first["property_uri"],
               {"uri": d["declaration"]["expression"]["uri"]}) for d in first["matched_declarations"]])
    check("every cited id is a record of the response, every record cited, each valid",
          validate_response(recorded) and set(by_id) == {i for r in recorded["results"]
                                                         for i in r["declaration_evidence_ids"]}
          and all(validate_evidence(e) for e in recorded["evidence"]))
    union = find(["Org"], limit=50, new_evidence_id=allocator())
    match = next(r for r in union["results"] if r["property_uri"] == EX + "sameUnionTwice")
    records = [e for e in union["evidence"] if e["evidence_id"] in match["declaration_evidence_ids"]]
    check("anonymous: the expression and fact_key None; two equal ones stay two declarations, one evidence",
          len(match["matched_declarations"]) == 2 and len(records) == 1 and records[0]["fact_key"] is None
          and records[0]["object"] == {"expression": match["matched_declarations"][0]["declaration"]["expression"]})
    check("only what was used: a declaration that did not match has no evidence",
          [by_id_e["object"] for by_id_e in find(["Book"], limit=50, new_evidence_id=allocator())["evidence"]
           if by_id_e["subject"] == EX + "twoDomains"] == [{"uri": EX + "Book"}])
    dump = json.dumps(find(["Book", "Org"], limit=50, new_evidence_id=allocator()))
    check("no blank node identifier, and no authorization, in the response",
          not any(str(node) in dump for node in FIND_GRAPH.all_nodes() if isinstance(node, BNode))
          and not any(word in dump for word in ("link_id", "EntityLink", "accepted_terms", "authorized")))


def find_negative_checks():
    def refused(parameters):
        return run("find_properties", parameters, catalog=FIND_CATALOG, schema_reader=FIND_READER, validate=False)

    book = uris("Book")
    invalid = {"hierarchy_aware": ({"domain_uris": book, "match_mode": "hierarchy_aware"}, "match_mode"),
               "an invalid property kind": ({"domain_uris": book, "property_kinds": ["class"]}, "property_kinds"),
               "an invalid domain URI": ({"domain_uris": ["not a uri"]}, "domain_uris"),
               "an invalid range URI": ({"range_uris": ["not a uri"]}, "range_uris"),
               "6 domain URIs": ({"domain_uris": [EX + f"c{n}" for n in range(6)]}, "domain_uris"),
               "limit 0": ({"domain_uris": book, "limit": 0}, "limit"),
               "limit 51": ({"domain_uris": book, "limit": 51}, "limit"),
               "limit true": ({"domain_uris": book, "limit": True}, "limit")}
    for label, (parameters, name) in invalid.items():
        response = refused(parameters)
        check(f"{label}: invalid_parameter on {name}, nothing executed",
              response["status"] == "error" and response["error"]["code"] == "invalid_parameter"
              and response["error"]["parameter"] == name and response["results"] == [])
    check("a requester other than the Linker: requester_not_allowed", run(
        "find_properties", {"domain_uris": book}, catalog=FIND_CATALOG, schema_reader=FIND_READER,
        requester="semantic_grounder")["error"]["code"] == "requester_not_allowed")
    text = OPERATIONS_FILE.read_text(encoding="utf-8").replace("allowed_values: [direct]", "allowed_values: [direct, x]")
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "operations.yaml"
        file.write_text(text, encoding="utf-8")
        widened = load_operation_registry(file)
    req = request("find_properties", {"domain_uris": book, "match_mode": "x"}, validate=False)
    check("a registry that widens match_mode with no implementation: drift raises, never silently direct",
          isinstance(_raises(lambda: execute_context_request(req, catalog=FIND_CATALOG, registry=widened,
                                                             schema_reader=FIND_READER)), ValueError))
    good = match_of("bookOnly", ["Book"])

    def broken(change):
        value = copy.deepcopy(good)
        change(value)
        return isinstance(_raises(lambda: validate_property_match(value)), ContractViolation)

    check("the validator refuses a score", broken(lambda v: v.update(score=1)))
    check("the validator refuses a lost declaration list", broken(lambda v: v.update(matched_declarations=[])))
    check("the validator refuses a URI the declaration does not match",
          broken(lambda v: v["matched_declarations"][0].update(matched_uris=uris("Article"))))
    in_intersection = {"criterion": "domain", "matched_uris": uris("Book"),
                       "declaration": FIND_CATALOG[EX + "inIntersection"]["domain_declarations"][0]}
    check("the validator refuses a member of an intersection", broken(lambda v: v.update(
        property_uri=EX + "inIntersection", matched_declarations=[in_intersection])))

    def tampered(inputs, outcome):
        service._find_properties(inputs, outcome)
        outcome.results[0]["score"] = 0.9

    executors, notes = service.EXECUTORS, service.SCOPE_NOTES
    service.EXECUTORS = {**executors, "find_properties": tampered}
    try:
        failure = _raises(lambda: find(["Book"]))
    finally:
        service.EXECUTORS, service.SCOPE_NOTES = executors, notes
    check("a result built wrong never leaves the dispatcher", isinstance(failure, ContractViolation)
          and "results[0]" in str(failure))
    check("get_property_structure's answers did not move: the same for a property of this ontology",
          run("get_property_structure", {"property_uris": uris("twoDomains")}, catalog=FIND_CATALOG,
              schema_reader=FIND_READER)["results"][0]["domain_declarations"]
          == FIND_CATALOG[EX + "twoDomains"]["domain_declarations"])


def find_incomplete_checks():
    graph = Graph().parse(data=PREFIXES + """
    ex:Book a owl:Class . ex:Org a owl:Class .
    ex:named a owl:ObjectProperty ; rdfs:domain ex:Book .
    ex:unreadable a owl:ObjectProperty ; rdfs:domain [ ex:strange ex:Book ] .
    ex:unionWithGap a owl:ObjectProperty ; rdfs:domain [ a owl:Class ; owl:unionOf ( ex:Org [ ex:strange ex:Book ] ) ] .
    ex:deepGap a owl:ObjectProperty ; rdfs:range [ a owl:Class ; owl:unionOf ( ex:Org [ a owl:Class ;
        owl:intersectionOf ( ex:Org [ ex:strange ex:Book ] ) ] ) ] .
    ex:deepGapOnly a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Org .
    ex:aClass a owl:Class ; rdfs:domain [ ex:strange ex:Book ] .
    """, format="turtle")
    reader = OntologySchemaReader(graph, build_ontology_catalog(graph))
    result = find(["Book"], reader=reader, limit=50)
    check("an unreadable declaration invents no match: only the property that declares Book",
          [r["property_uri"] for r in result["results"]] == uris("deepGapOnly", "named"))
    check("the search says it was incomplete, as unsupported, not as a truncation; partial",
          [w["code"] for w in result["warnings"]] == [UNSUPPORTED_STRUCTURE]
          and "2" in result["warnings"][0]["message"] and "incomplete" in result["warnings"][0]["message"]
          and result["warnings"][0]["item"] is None
          and result["metadata"]["truncation"] == [] and result["status"] == "partial")
    nothing = find(["Org"], reader=reader, property_kinds=["annotation_property"])
    check("nothing evaluated, nothing incomplete: a filtered-out kind reads no declaration",
          nothing["warnings"] == [] and nothing["status"] == "empty")
    empty = find(["Absent"], reader=reader)
    check("no results and an incomplete search: empty, and the warning says why it may be",
          empty["status"] == "empty" and [w["code"] for w in empty["warnings"]] == [UNSUPPORTED_STRUCTURE])
    gap = match_of("unionWithGap", ["Org"], reader=reader)
    check("an unsupported member does not hide the union's named one: it matches, the gap stays visible",
          gap["matched_declarations"][0]["matched_uris"] == uris("Org")
          and gap["matched_declarations"][0]["declaration"]["expression"]["operands"][1]["expression_type"]
          == "unsupported")
    ranged = find((), ["Org"], reader=reader, limit=50)
    check("an unreadable node deeper than a direct member cannot change a direct match: no warning",
          ranged["warnings"] == [] and ranged["status"] == "success"
          and [r["property_uri"] for r in ranged["results"]] == uris("deepGap", "deepGapOnly"))
    check("the side not asked is not evaluated: a range query does not read an unreadable domain",
          EX + "unreadable" not in [r["property_uri"] for r in ranged["results"]] and ranged["warnings"] == [])


def find_determinism_checks():
    lines = FIND_GRAPH.serialize(format="nt").strip().splitlines()
    dumps = set()
    for seed in range(12):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        graph = Graph().parse(data="\n".join(shuffled), format="nt")
        reader = OntologySchemaReader(graph, build_ontology_catalog(graph))
        dumps.add(json.dumps([find(["Book", "Article", "Org"], limit=50, reader=reader, new_evidence_id=allocator()),
                              find(["Article"], ["Person", XSD_STRING], limit=2, reader=reader,
                                   new_evidence_id=allocator())], sort_keys=True))
    check("determinism: 12 triple orders, the same response byte for byte, evidence ids included", len(dumps) == 1)
    before = json.dumps({uri: FIND_CATALOG[uri] for uri in FIND_CATALOG})
    size = len(FIND_GRAPH)
    req = request("find_properties", {"domain_uris": uris("Book", "Article")})
    req_before = copy.deepcopy(req)
    response = execute_context_request(req, catalog=FIND_CATALOG, schema_reader=FIND_READER)
    response["results"][0]["matched_declarations"].clear()
    check("immutability: request, catalog and graph unchanged, even if a response is changed afterwards",
          req == req_before and before == json.dumps({uri: FIND_CATALOG[uri] for uri in FIND_CATALOG})
          and size == len(FIND_GRAPH))


RELATION = """
ex:s a owl:Class ; ex:rel ex:o, "plain", "with tag"@es, "5"^^xsd:integer, "01"^^xsd:integer,
    "typed"^^xsd:string .
ex:o a owl:Class . ex:rel a owl:ObjectProperty .
ex:low a owl:Class ; rdfs:subClassOf ex:mid . ex:mid a owl:Class ; rdfs:subClassOf ex:high . ex:high a owl:Class .
ex:someone ex:rel ex:o .
ex:Enum owl:oneOf ( ex:o ) .
ex:list <http://www.w3.org/1999/02/22-rdf-syntax-ns#first> ex:o .
"""
REL_GRAPH = Graph().parse(data=PREFIXES + RELATION, format="turtle")
REL_CATALOG = build_ontology_catalog(REL_GRAPH)
REL_READER = OntologySchemaReader(REL_GRAPH, REL_CATALOG)
XSD = "http://www.w3.org/2001/XMLSchema#"


def relation(subject, predicate, term, reader=REL_READER, validate=True, **parameters):
    predicate = predicate if ":" in predicate else EX + predicate
    allocate = parameters.pop("new_evidence_id", None)
    return run("check_relation", {"subject_uri": EX + subject, "predicate_uri": predicate, "object": term,
                                  **parameters}, catalog=reader.catalog, schema_reader=reader, validate=validate,
               new_evidence_id=allocate)


def literal(form, datatype=None, language=None):
    return {"literal": {"lexical_form": form, "datatype": datatype, "language": language}}


def relation_checks():
    uri = relation("s", "rel", {"uri": EX + "o"})
    result = uri["results"][0]
    check("an asserted IRI object: exactly one RelationCheck, asserted, the triple's key, success",
          len(uri["results"]) == 1 and validate_relation_check(result) and result["relation_status"] == "asserted"
          and result["fact_key"] == fact_key(EX + "s", EX + "rel", {"uri": EX + "o"})
          and result["evidence_scope"] == "asserted" and uri["status"] == "success" and result["evidence_ids"] == [])
    check("every URI input is covered", coverage(uri) == [("s", "found"), ("rel", "found"), ("o", "found")])
    missing = relation("s", "rel", {"uri": EX + "high"})
    gone = missing["results"][0]
    check("a missing relation: not_found, what was asked, no key, no evidence; the request succeeded",
          gone["relation_status"] == "not_found" and gone["fact_key"] is None and gone["object"] == {"uri": EX + "high"}
          and gone["evidence_ids"] == [] and missing["status"] == "success" and missing["warnings"] == [])
    check("not_found is never false: no such word, and the scope note says so",
          "false" not in json.dumps(gone) and "contradict" not in json.dumps(gone)
          and "never false" in missing["metadata"]["scope_note"])
    plain = relation("s", "rel", {"literal": {"lexical_form": "plain"}})["results"][0]
    check("a plain literal: asserted, stated with its three fields, its key",
          plain["relation_status"] == "asserted" and plain["object"] == literal("plain")
          and plain["fact_key"] == fact_key(EX + "s", EX + "rel", literal("plain")))
    typed = relation("s", "rel", {"literal": {"lexical_form": "5", "datatype": XSD + "integer"}})["results"][0]
    check("a typed literal: asserted", typed["relation_status"] == "asserted"
          and typed["object"] == literal("5", XSD + "integer"))
    tagged = relation("s", "rel", {"literal": {"lexical_form": "with tag", "language": "es"}})["results"][0]
    check("a language-tagged literal: asserted", tagged["relation_status"] == "asserted"
          and tagged["object"] == literal("with tag", language="es"))
    for label, term in (("another datatype", {"lexical_form": "5", "datatype": XSD + "string"}),
                        ("no datatype", {"lexical_form": "5"}), ("another language", {"lexical_form": "with tag",
                                                                                      "language": "en"}),
                        ("no language", {"lexical_form": "with tag"})):
        check(f"the same text with {label} is another term: not_found",
              relation("s", "rel", {"literal": term})["results"][0]["relation_status"] == "not_found")
    check("xsd:string and no datatype are told apart, as rdflib keeps them",
          relation("s", "rel", {"literal": {"lexical_form": "typed"}})["results"][0]["relation_status"] == "not_found"
          and relation("s", "rel", {"literal": {"lexical_form": "typed", "datatype": XSD + "string"}})["results"][0][
              "relation_status"] == "asserted")
    normalized = relation("s", "rel", {"literal": {"lexical_form": "01", "datatype": XSD + "integer"}})["results"][0]
    check("a literal rdflib normalizes: asserted, stating the term the graph holds, with that term's key",
          normalized["relation_status"] == "asserted" and normalized["object"] == literal("1", XSD + "integer")
          and normalized["fact_key"] == fact_key(EX + "s", EX + "rel", literal("1", XSD + "integer"))
          and validate_relation_check(normalized))
    derived = relation("low", str(RDFS_TERMS.subClassOf), {"uri": EX + "high"})
    check("inferred is never produced: low -> mid -> high does not make (low, high) anything but not_found",
          derived["results"][0]["relation_status"] == "not_found"
          and relation("low", str(RDFS_TERMS.subClassOf), {"uri": EX + "mid"})["results"][0]["relation_status"]
          == "asserted")
    entailed = relation("s", "rel", {"uri": EX + "o"}, evidence_scope="entailed", validate=False)
    check("evidence_scope entailed: refused as unsupported_parameter_value, nothing simulated",
          entailed["status"] == "error" and entailed["error"]["code"] == "unsupported_parameter_value"
          and entailed["error"]["parameter"] == "evidence_scope" and entailed["results"] == [])
    check("evidence_scope asserted, given: the same as the default",
          relation("s", "rel", {"uri": EX + "o"}, evidence_scope="asserted") == uri)
    text = OPERATIONS_FILE.read_text(encoding="utf-8").replace("available_values: [asserted]",
                                                               "available_values: [asserted, entailed]")
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "operations.yaml"
        file.write_text(text, encoding="utf-8")
        widened = load_operation_registry(file)
    req = request("check_relation", {"subject_uri": EX + "s", "predicate_uri": EX + "rel", "object": {"uri": EX + "o"},
                                     "evidence_scope": "entailed"}, validate=False)
    check("a registry that makes entailed available with no reasoner: drift raises, nothing is simulated",
          isinstance(_raises(lambda: execute_context_request(req, catalog=REL_CATALOG, registry=widened,
                                                             schema_reader=REL_READER)), ValueError))
    absent = relation("Absent", "rel", {"uri": EX + "o"})
    check("an absent subject: not_found coverage, not_found relation, partial",
          ("Absent", "not_found") in coverage(absent) and absent["status"] == "partial"
          and absent["results"][0]["relation_status"] == "not_found")
    structural = relation("s", str(RDF.type), {"uri": str(OWL.Class)})
    check("structural terms: not_applicable coverage, and the triple is still asserted",
          coverage(structural) == [("s", "found"), (str(RDF.type), "not_applicable"), (str(OWL.Class), "not_applicable")]
          and structural["results"][0]["relation_status"] == "asserted")
    uncatalogued = relation("someone", "rel", {"uri": EX + "o"})
    check("a subject only in the graph: not_applicable coverage, the triple asserted, success",
          coverage(uncatalogued)[0] == ("someone", "not_applicable") and uncatalogued["status"] == "success"
          and uncatalogued["results"][0]["relation_status"] == "asserted")
    valued = relation("s", "rel", {"literal": {"lexical_form": "plain"}})
    check("a literal object is an input that is no entity: not_applicable", ("plain", "not_applicable") in coverage(valued))
    check("the same URI as subject and object is one input",
          coverage(relation("s", "rel", {"uri": EX + "s"})) == [("s", "found"), ("rel", "found")])
    encoded = relation("list", str(RDF.first), {"uri": EX + "o"})
    check("a list's encoding is not stated as a triple: not_found, and an unsupported warning says it exists",
          encoded["results"][0]["relation_status"] == "not_found" and encoded["status"] == "partial"
          and [w["code"] for w in encoded["warnings"]] == [UNSUPPORTED_STRUCTURE])
    enum = relation("Enum", str(OWL.oneOf), {"uri": str(RDF.nil)})
    check("a list construct asked as a triple: no invalid result (not_found, even if it is no such list)",
          enum["results"][0]["relation_status"] == "not_found" and validate_relation_check(enum["results"][0]))
    recorded = relation("s", "rel", literal("5", XSD + "integer"), new_evidence_id=allocator())
    record = recorded["evidence"][0]
    check("with an allocator: an ontology_assertion of the triple, cited; a literal stated as a literal",
          recorded["results"][0]["evidence_ids"] == [record["evidence_id"]] and record["kind"] == "ontology_assertion"
          and record["object"] == literal("5", XSD + "integer") and record["fact_key"] == recorded["results"][0]["fact_key"]
          and validate_evidence(record))
    check("an asserted IRI's evidence states the URI",
          relation("s", "rel", {"uri": EX + "o"}, new_evidence_id=allocator())["evidence"][0]["object"]
          == {"uri": EX + "o"})
    check("not_found with an allocator: no evidence", relation("s", "rel", {"uri": EX + "high"},
                                                               new_evidence_id=allocator())["evidence"] == [])
    without = relation("s", "rel", {"uri": EX + "o"})
    check("without an allocator: the same result, no evidence, the key kept",
          {**relation("s", "rel", {"uri": EX + "o"}, new_evidence_id=allocator())["results"][0], "evidence_ids": []}
          == without["results"][0] and without["results"][0]["fact_key"] and without["evidence"] == [])
    bad = relation("s", "rel", {"literal": {"lexical_form": "x", "datatype": XSD + "string", "language": "en"}},
                   validate=False)
    check("a literal with both a datatype and a language: invalid_parameter",
          bad["status"] == "error" and bad["error"]["code"] == "invalid_parameter")
    forged = copy.deepcopy(without["results"][0])
    forged["relation_status"] = "inferred"
    check("the validator refuses inferred in the asserted scope",
          isinstance(_raises(lambda: validate_relation_check(forged)), ContractViolation))


HIERARCHY = """
ex:A a owl:Class ; rdfs:subClassOf ex:B . ex:B a owl:Class ; rdfs:subClassOf ex:C .
ex:C a owl:Class ; rdfs:subClassOf ex:D . ex:D a owl:Class ; rdfs:subClassOf ex:E . ex:E a owl:Class .
ex:Leaf a owl:Class ; rdfs:subClassOf ex:A . ex:Leaf2 a owl:Class ; rdfs:subClassOf ex:A .
ex:Below a owl:Class ; rdfs:subClassOf ex:Leaf .
ex:Many a owl:Class ; rdfs:subClassOf ex:Z, ex:X, ex:Y . ex:X a owl:Class . ex:Y a owl:Class . ex:Z a owl:Class .
ex:Cyc1 a owl:Class ; rdfs:subClassOf ex:Cyc2 . ex:Cyc2 a owl:Class ; rdfs:subClassOf ex:Cyc3 .
ex:Cyc3 a owl:Class ; rdfs:subClassOf ex:Cyc1 .
ex:Self a owl:Class ; rdfs:subClassOf ex:Self .
ex:Eq a owl:Class ; rdfs:subClassOf ex:EqParent ; owl:equivalentClass ex:EqOut .
ex:EqIn a owl:Class ; owl:equivalentClass ex:Eq .
ex:EqParent a owl:Class . ex:EqOut a owl:Class ; rdfs:subClassOf ex:EqOutParent . ex:EqOutParent a owl:Class .
ex:EqSelf a owl:Class ; owl:equivalentClass ex:EqSelf .
ex:EqPair a owl:Class ; owl:equivalentClass ex:EqPairOther . ex:EqPairOther a owl:Class .
ex:Anon a owl:Class ; rdfs:subClassOf ex:Named, [ a owl:Restriction ; owl:onProperty ex:p ;
    owl:someValuesFrom ex:Filler ] .
ex:Named a owl:Class . ex:Filler a owl:Class ; rdfs:subClassOf ex:NeverReached . ex:NeverReached a owl:Class .
ex:AnonEq a owl:Class ; owl:equivalentClass [ a owl:Class ; owl:unionOf ( ex:Filler ex:Named ) ] .
ex:AnonDeep a owl:Class ; rdfs:subClassOf [ a owl:Class ; owl:unionOf ( ex:Named [ a owl:Class ;
    owl:intersectionOf ( ex:Filler [ a owl:Class ; owl:complementOf ex:Named ] ) ] ) ] .
ex:AnonTwice a owl:Class ; rdfs:subClassOf [ a owl:Class ; owl:unionOf ( ex:X ex:Y ) ],
    [ a owl:Class ; owl:unionOf ( ex:X ex:Y ) ] .
ex:Unreadable a owl:Class ; rdfs:subClassOf [ ex:strange ex:Named ] .
ex:ToThing a owl:Class ; rdfs:subClassOf owl:Thing . owl:Thing rdfs:subClassOf ex:Odd . ex:Odd a owl:Class .
ex:LiteralSuper a owl:Class ; rdfs:subClassOf "text" .
ex:Gci a owl:Class .
[ a owl:Class ; owl:unionOf ( ex:X ex:Y ) ] rdfs:subClassOf ex:Gci .
ex:p a owl:ObjectProperty ; rdfs:subPropertyOf ex:pMid ; owl:equivalentProperty ex:pEq .
ex:pMid a owl:ObjectProperty ; rdfs:subPropertyOf ex:pTop . ex:pTop a owl:ObjectProperty .
ex:pEq a owl:ObjectProperty . ex:pLow a owl:ObjectProperty ; rdfs:subPropertyOf ex:p .
ex:Punned a owl:Class, owl:ObjectProperty ; rdfs:subClassOf ex:PunnedClass ; rdfs:subPropertyOf ex:PunnedProperty .
ex:PunnedClass a owl:Class . ex:PunnedProperty a owl:ObjectProperty .
ex:aThing a ex:A . ex:UsedAsClass rdfs:subClassOf ex:A . ex:usedAsProperty rdfs:subPropertyOf ex:p .
ex:someone ex:undeclaredPredicate ex:someoneElse .
"""
HIER_GRAPH = Graph().parse(data=PREFIXES + HIERARCHY, format="turtle")
HIER_CATALOG = build_ontology_catalog(HIER_GRAPH)
HIER_READER = OntologySchemaReader(HIER_GRAPH, HIER_CATALOG)
SUBCLASS_OF = str(RDFS_TERMS.subClassOf)


def hierarchy(names, kind="class", reader=HIER_READER, validate=True, **parameters):
    allocate = parameters.pop("new_evidence_id", None)
    return run("get_hierarchy", {"entity_uris": [n if ":" in n else EX + n for n in names], "hierarchy_kind": kind,
                                 **parameters}, catalog=reader.catalog, schema_reader=reader, validate=validate,
               new_evidence_id=allocate)


def edges(response):
    return [(e["subject"].replace(EX, ""), e["relation"], e["object"].get("uri", e["object"]["expression_type"]).replace(
        EX, ""), e["depth"]) for e in response["results"]]


def hierarchy_direct_checks():
    up = hierarchy(["A"], max_depth=1)
    check("a direct superclass: the triple as written, depth 1, its key, contract-valid",
          edges(up) == [("A", "subclass_of", "B", 1)] and validate_hierarchy_edge(up["results"][0])
          and up["results"][0]["fact_key"] == fact_key(EX + "A", SUBCLASS_OF, {"uri": EX + "B"}))
    check("the default direction is the YAML's: up", edges(hierarchy(["A"], max_depth=1)) ==
          edges(hierarchy(["A"], max_depth=1, direction="up")))
    down = hierarchy(["A"], direction="down", max_depth=1)
    check("direct subclasses: each triple as written (Leaf subClassOf A), never turned around, in order",
          edges(down) == [("Leaf", "subclass_of", "A", 1), ("Leaf2", "subclass_of", "A", 1),
                          ("UsedAsClass", "subclass_of", "A", 1)])
    prop = hierarchy(["p"], "property", include_equivalents=False, max_depth=1)
    check("a direct superproperty", edges(prop) == [("p", "subproperty_of", "pMid", 1)]
          and prop["results"][0]["fact_key"] == fact_key(EX + "p", str(RDFS_TERMS.subPropertyOf), {"uri": EX + "pMid"}))
    check("a direct subproperty", edges(hierarchy(["p"], "property", direction="down", include_equivalents=False,
                                                  max_depth=1)) == [("pLow", "subproperty_of", "p", 1),
                                                                    ("usedAsProperty", "subproperty_of", "p", 1)])
    check("class and property hierarchies stay apart",
          edges(hierarchy(["Punned"], "class", max_depth=1)) == [("Punned", "subclass_of", "PunnedClass", 1)]
          and edges(hierarchy(["Punned"], "property", max_depth=1)) == [("Punned", "subproperty_of", "PunnedProperty", 1)])
    both = hierarchy(["A"], direction="both", max_depth=1)
    check("both directions: both, by depth and then in order",
          edges(both) == [("A", "subclass_of", "B", 1), ("Leaf", "subclass_of", "A", 1), ("Leaf2", "subclass_of", "A", 1),
                          ("UsedAsClass", "subclass_of", "A", 1)])
    siblings = edges(hierarchy(["Leaf"], direction="both", max_depth=3))
    check("both is never a zigzag: up from Leaf and down from Leaf, not to its sibling Leaf2",
          not any(edge[0] == "Leaf2" for edge in siblings) and ("Below", "subclass_of", "Leaf", 1) in siblings)
    check("no edge means empty, not an error", (lambda r: r["status"] == "empty" and r["error"] is None and
                                                coverage(r) == [("E", "found")])(hierarchy(["E"])))


def hierarchy_walk_checks():
    walk = hierarchy(["A"], max_depth=3)
    check("A -> B -> C -> D, max_depth 3: the three real edges, at their depths",
          edges(walk) == [("A", "subclass_of", "B", 1), ("B", "subclass_of", "C", 2), ("C", "subclass_of", "D", 3)])
    pairs = {(e["subject"], e["object"].get("uri")) for e in walk["results"]}
    check("never an invented assertion: (A, C) and (A, D) are no edge", (EX + "A", EX + "C") not in pairs
          and (EX + "A", EX + "D") not in pairs)
    check("each edge's key names its own triple, and that triple exists",
          all(e["fact_key"] == fact_key(e["subject"], SUBCLASS_OF, {"uri": e["object"]["uri"]}) for e in walk["results"])
          and all((URIRef(e["subject"]), RDFS_TERMS.subClassOf, URIRef(e["object"]["uri"])) in HIER_GRAPH
                  for e in walk["results"]))
    check("the path is its edges: each one starts where the one before ends",
          all(a["object"]["uri"] == b["subject"] for a, b in zip(walk["results"], walk["results"][1:])))
    deep = hierarchy(["Below"], direction="up", max_depth=2)
    check("max_depth 2 stops at 2, and says an edge was left unread (a limit, so a truncation)",
          edges(deep) == [("Below", "subclass_of", "Leaf", 1), ("Leaf", "subclass_of", "A", 2)]
          and deep["status"] == "partial" and deep["warnings"] == []
          and deep["metadata"]["truncation"] == [{"dimension": "max_depth", "limit": 2, "omitted": None}])
    whole = hierarchy(["D"], max_depth=5)
    check("a walk that ends before max_depth: nothing truncated, success",
          edges(whole) == [("D", "subclass_of", "E", 1)] and whole["status"] == "success"
          and not whole["metadata"]["truncated"])
    exact = hierarchy(["C"], max_depth=2)
    check("exactly at max_depth with nothing beyond: not truncated",
          len(exact["results"]) == 2 and exact["status"] == "success")
    cycle = hierarchy(["Cyc1"], max_depth=5)
    check("a cycle ends: each edge once, at its depth, nothing truncated",
          edges(cycle) == [("Cyc1", "subclass_of", "Cyc2", 1), ("Cyc2", "subclass_of", "Cyc3", 2),
                           ("Cyc3", "subclass_of", "Cyc1", 3)] and cycle["status"] == "success")
    reads = []

    class Counting(OntologySchemaReader):
        def outgoing(self, uri, **options):
            reads.append(uri)
            return super().outgoing(uri, **options)

    hierarchy(["Cyc1"], reader=Counting(HIER_GRAPH, HIER_CATALOG), max_depth=5, include_equivalents=False)
    check("cycle protection: each node of the cycle is read once, not once per round",
          sorted(reads[-3:]) == uris("Cyc1", "Cyc2", "Cyc3") and len(reads) - reads.index(EX + "Cyc2") == 2
          and reads.count(EX + "Cyc1") <= 2)
    check("a cycle at max_depth: the edge back is really unread, so truncated",
          hierarchy(["Cyc1"], max_depth=2)["metadata"]["truncation"] == [{"dimension": "max_depth", "limit": 2,
                                                                          "omitted": None}])
    check("a self-loop is one edge", edges(hierarchy(["Self"], max_depth=5)) == [("Self", "subclass_of", "Self", 1)])
    two = hierarchy(["A", "B"], max_depth=1)
    check("several starts: an edge once, at its depth from the nearest start",
          edges(two) == [("A", "subclass_of", "B", 1), ("B", "subclass_of", "C", 1)])
    nearest = hierarchy(["A", "C"], max_depth=2)
    check("(C, D) is depth 1 from C, though depth 3 from A; the order is by depth",
          ("C", "subclass_of", "D", 1) in edges(nearest) and [e[3] for e in edges(nearest)]
          == sorted(e[3] for e in edges(nearest)))
    many = hierarchy(["Many"], max_depth=1)
    check("several parents: in URI order, not the graph's", [e[2] for e in edges(many)] == ["X", "Y", "Z"])
    cut = hierarchy(["Many"], max_results=2, max_depth=1)
    check("max_results: the first in order, the rest counted; a limit, not unsupported",
          [e[2] for e in edges(cut)] == ["X", "Y"]
          and cut["metadata"]["truncation"] == [{"dimension": "max_results", "limit": 2, "omitted": 1}]
          and cut["warnings"] == [] and cut["status"] == "partial")
    limits = hierarchy(["Many", "A"], max_results=2, max_depth=1)
    check("two limits reached: one record each",
          [t["dimension"] for t in limits["metadata"]["truncation"]] == ["max_depth", "max_results"])
    path = hierarchy(["A"], max_results=2, max_depth=4)
    check("a cut keeps the path to what it keeps: depth first",
          edges(path) == [("A", "subclass_of", "B", 1), ("B", "subclass_of", "C", 2)])
    check("a walk stops at a structural term: owl:Thing's own edge is not read",
          edges(hierarchy(["ToThing"], max_depth=5)) == [("ToThing", "subclass_of", str(OWL.Thing), 1)])
    check("the edge to it is still returned, with its key", hierarchy(["ToThing"])["results"][0]["fact_key"]
          == fact_key(EX + "ToThing", SUBCLASS_OF, {"uri": str(OWL.Thing)}))


def hierarchy_equivalent_checks():
    with_eq = edges(hierarchy(["Eq"], max_depth=1))
    check("include_equivalents (the default): the parent and each equivalence, either way, as written",
          with_eq == [("Eq", "subclass_of", "EqParent", 1), ("Eq", "equivalent_class", "EqOut", 1),
                      ("EqIn", "equivalent_class", "Eq", 1)])
    check("include_equivalents false: none", edges(hierarchy(["Eq"], include_equivalents=False, max_depth=1))
          == [("Eq", "subclass_of", "EqParent", 1)])
    check("a walk goes on through an asserted equivalence, in the same direction: EqOut's own parent, at depth 2",
          ("EqOut", "subclass_of", "EqOutParent", 2) in edges(hierarchy(["Eq"], max_depth=2)))
    check("and not when equivalents are off", ("EqOut", "subclass_of", "EqOutParent", 2)
          not in edges(hierarchy(["Eq"], include_equivalents=False, max_depth=2)))
    check("the triple read from both of its ends is one edge",
          sum(e[:3] == ("Eq", "equivalent_class", "EqOut") for e in edges(hierarchy(["Eq", "EqOut"], max_depth=2))) == 1)
    check("a self-equivalence read both ways is one edge", edges(hierarchy(["EqSelf"], max_depth=2))
          == [("EqSelf", "equivalent_class", "EqSelf", 1)])
    check("property equivalence uses its own predicate and relation",
          ("p", "equivalent_property", "pEq", 1) in edges(hierarchy(["p"], "property", max_depth=1))
          and hierarchy(["p"], "property", max_depth=1)["results"][0]["relation"] in ("subproperty_of",
                                                                                      "equivalent_property"))
    pair = hierarchy(["EqPair"], max_depth=1)
    check("at max_depth, the far end's only edge is the one just read: nothing is left unread, no truncation",
          edges(pair) == [("EqPair", "equivalent_class", "EqPairOther", 1)] and pair["status"] == "success"
          and not pair["metadata"]["truncated"])


def hierarchy_anonymous_checks():
    anon = hierarchy(["Anon"], max_depth=5)
    forms = [e["object"]["expression_type"] for e in anon["results"]]
    restriction = next(e for e in anon["results"] if e["object"]["expression_type"] == "restriction")
    check("an anonymous superclass: an edge with its OntologyExpression, fact_key None, valid",
          sorted(forms) == ["named_entity", "restriction"] and restriction["fact_key"] is None
          and restriction["object"]["filler"]["uri"] == EX + "Filler" and validate_hierarchy_edge(restriction))
    check("it is not walked: nothing from the restriction's filler, however deep",
          not any("Filler" in edge[0] or "NeverReached" in edge[2] for edge in edges(anon)))
    check("no truncation either: nothing lies beyond it", not anon["metadata"]["truncated"] and anon["warnings"] == [])
    check("an anonymous equivalent is not walked", edges(hierarchy(["AnonEq"], max_depth=5))
          == [("AnonEq", "equivalent_class", "union", 1)])
    cut = hierarchy(["AnonDeep"], max_expression_depth=2)
    check("max_expression_depth cuts the object into a marker: a limit, so a truncation record, partial",
          cut["results"][0]["object"]["operands"][1]["expression_type"] == "truncated"
          and cut["metadata"]["truncation"] == [{"dimension": "max_expression_depth", "limit": 2, "omitted": 4}]
          and cut["status"] == "partial" and cut["warnings"] == [])
    check("at depth 4 it is whole", hierarchy(["AnonDeep"])["status"] == "success")
    check("two triples with equal anonymous objects stay two edges", len(hierarchy(["AnonTwice"])["results"]) == 2)
    unreadable = hierarchy(["Unreadable"])
    check("an unknown form: returned as unsupported, warned as unsupported, no truncation",
          unreadable["results"][0]["object"]["expression_type"] == "unsupported"
          and [w["code"] for w in unreadable["warnings"]] == [UNSUPPORTED_STRUCTURE]
          and unreadable["metadata"]["truncation"] == [] and unreadable["status"] == "partial")
    gci = hierarchy(["Gci"], direction="down")
    check("an anonymous subject: no edge, no blank node, warned as unsupported",
          gci["results"] == [] and gci["status"] == "empty" and [w["item"] for w in gci["warnings"]] == uris("Gci"))
    literal_object = hierarchy(["LiteralSuper"])
    check("a literal object: no edge the contract can state, warned, never an invalid result",
          literal_object["results"] == [] and [w["code"] for w in literal_object["warnings"]] == [UNSUPPORTED_STRUCTURE])
    both = hierarchy(["AnonDeep", "Unreadable"], max_expression_depth=2)
    check("a cut and an unsupported form together stay told apart",
          both["metadata"]["truncation"] == [{"dimension": "max_expression_depth", "limit": 2, "omitted": 4}]
          and [w["item"] for w in both["warnings"]] == uris("Unreadable") and both["status"] == "partial")
    beyond = hierarchy(["Below"], max_depth=1)
    check("what lies beyond max_depth is not read for warnings", beyond["warnings"] == [])
    dump = json.dumps([anon, gci, unreadable])
    check("no blank node identifier", not any(str(n) in dump for n in HIER_GRAPH.all_nodes() if isinstance(n, BNode)))


def hierarchy_coverage_checks():
    mixed = hierarchy(["A", "p", "aThing", "Absent", str(OWL.Thing)], max_depth=1)
    check("class hierarchy: a class found; a property and an individual not_applicable; absent not_found; a structural "
          "term not_applicable; partial for the not_found",
          coverage(mixed) == [("A", "found"), ("p", "not_applicable"), ("aThing", "not_applicable"),
                              ("Absent", "not_found"), (str(OWL.Thing), "not_applicable")]
          and mixed["status"] == "partial" and edges(mixed) == [("A", "subclass_of", "B", 1)])
    check("property hierarchy: a property found, a class not_applicable",
          coverage(hierarchy(["p", "A"], "property", max_depth=1)) == [("p", "found"), ("A", "not_applicable")])
    check("punning: found in both", coverage(hierarchy(["Punned"], "class")) == [("Punned", "found")]
          and coverage(hierarchy(["Punned"], "property")) == [("Punned", "found")])
    check("undeclared, used as a class: found in the class hierarchy, not in the property one",
          coverage(hierarchy(["UsedAsClass"], "class")) == [("UsedAsClass", "found")]
          and coverage(hierarchy(["UsedAsClass"], "property")) == [("UsedAsClass", "not_applicable")])
    check("undeclared, used as a property: the other way round",
          coverage(hierarchy(["usedAsProperty"], "property")) == [("usedAsProperty", "found")]
          and coverage(hierarchy(["usedAsProperty"], "class")) == [("usedAsProperty", "not_applicable")])
    check("a predicate merely used is no class", coverage(hierarchy(["undeclaredPredicate"], "class"))
          == [("undeclaredPredicate", "not_applicable")])
    wrong = hierarchy(["p"], max_depth=1)
    check("only a wrong-kind URI: empty, no walk, no error", wrong["status"] == "empty" and wrong["results"] == []
          and wrong["error"] is None)
    for label, parameters, name in (("an unknown kind", {"entity_uris": uris("A"), "hierarchy_kind": "x"},
                                     "hierarchy_kind"),
                                    ("an unknown direction", {"entity_uris": uris("A"), "hierarchy_kind": "class",
                                                              "direction": "sideways"}, "direction"),
                                    ("max_depth 6", {"entity_uris": uris("A"), "hierarchy_kind": "class",
                                                     "max_depth": 6}, "max_depth"),
                                    ("max_results 0", {"entity_uris": uris("A"), "hierarchy_kind": "class",
                                                       "max_results": 0}, "max_results")):
        response = run("get_hierarchy", parameters, catalog=HIER_CATALOG, schema_reader=HIER_READER, validate=False)
        check(f"{label}: invalid_parameter", response["error"]["code"] == "invalid_parameter"
              and response["error"]["parameter"] == name)


def hierarchy_provenance_checks():
    plain = hierarchy(["A", "Anon"], max_depth=2)
    recorded = hierarchy(["A", "Anon"], max_depth=2, new_evidence_id=allocator())
    by_id = {e["evidence_id"]: e for e in recorded["evidence"]}
    check("without an allocator: no evidence, evidence_id None, the keys kept",
          plain["evidence"] == [] and all(e["evidence_id"] is None for e in plain["results"])
          and any(e["fact_key"] for e in plain["results"]))
    check("the same edges either way",
          [{k: v for k, v in e.items() if k != "evidence_id"} for e in plain["results"]]
          == [{k: v for k, v in e.items() if k != "evidence_id"} for e in recorded["results"]])
    check("with an allocator: each edge cites its own triple, as written; none is a triple that does not exist",
          all(by_id[e["evidence_id"]]["subject"] == e["subject"] and by_id[e["evidence_id"]]["fact_key"] == e["fact_key"]
              and by_id[e["evidence_id"]]["predicate"] == SUBCLASS_OF for e in recorded["results"])
          and all(validate_evidence(e) for e in recorded["evidence"]))
    anonymous = next(e for e in recorded["results"] if e["fact_key"] is None)
    check("an anonymous object: evidence with the expression, fact_key None",
          by_id[anonymous["evidence_id"]]["object"] == {"expression": anonymous["object"]}
          and by_id[anonymous["evidence_id"]]["fact_key"] is None)
    twice = hierarchy(["AnonTwice"], new_evidence_id=allocator())
    check("two equal anonymous edges share one evidence", len(twice["evidence"]) == 1
          and len({e["evidence_id"] for e in twice["results"]}) == 1)
    cut = hierarchy(["Many"], max_results=1, new_evidence_id=allocator())
    check("an edge cut by max_results has no evidence", len(cut["evidence"]) == 1)
    forged = copy.deepcopy(next(e for e in plain["results"] if e["subject"] == EX + "B"))
    forged["subject"] = EX + "A"
    check("the validator refuses a key of another triple: a transitive edge cannot borrow one",
          forged["object"]["uri"] == EX + "C" and isinstance(_raises(lambda: validate_hierarchy_edge(forged)),
                                                             ContractViolation))
    lines = HIER_GRAPH.serialize(format="nt").strip().splitlines()
    dumps = set()
    for seed in range(12):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        graph = Graph().parse(data="\n".join(shuffled), format="nt")
        reader = OntologySchemaReader(graph, build_ontology_catalog(graph))
        dumps.add(json.dumps(hierarchy(["A", "Anon", "Cyc1", "Many", "Eq", "AnonDeep", "Gci", "Unreadable", "Absent"],
                                       reader=reader, direction="both", max_depth=3, max_expression_depth=2,
                                       max_results=25, new_evidence_id=allocator()), sort_keys=True))
    check("determinism: 12 triple orders, the same response byte for byte", len(dumps) == 1)


AXIOMS = """
ex:A a owl:Class . ex:B a owl:Class . ex:D a owl:Class . ex:E a owl:Class .
ex:p a owl:ObjectProperty .
ex:Forms a owl:Class ; rdfs:subClassOf ex:NamedSuper,
    [ a owl:Restriction ; owl:onProperty ex:p ; owl:someValuesFrom ex:A ],
    [ a owl:Class ; owl:unionOf ( ex:A ex:B ) ], [ a owl:Class ; owl:intersectionOf ( ex:A ex:B ) ],
    [ a owl:Class ; owl:complementOf ex:A ], [ a owl:Class ; owl:oneOf ( ex:i1 ex:i2 ) ] .
ex:NamedSuper a owl:Class .
ex:Equivalents a owl:Class ; owl:equivalentClass ex:NamedEq,
    [ a owl:Restriction ; owl:onProperty ex:p ; owl:allValuesFrom ex:A ],
    [ a owl:Class ; owl:unionOf ( ex:A ex:B ) ], [ a owl:Class ; owl:intersectionOf ( ex:A ex:B ) ],
    [ a owl:Class ; owl:oneOf ( ex:i1 ) ] .
ex:NamedEq a owl:Class .
ex:Disjoint a owl:Class ; owl:disjointWith ex:D, [ a owl:Class ; owl:unionOf ( ex:A ex:B ) ] .
ex:DisjointIn a owl:Class ; owl:disjointWith ex:Disjoint .
ex:Enum a owl:Class ; owl:oneOf ( ex:i2 ex:i1 ) .
ex:EnumAnon a owl:Class ; owl:oneOf ( ex:i1 [ a owl:Class ] ) .
ex:i1 a ex:A . ex:i2 a ex:A .
ex:Age a <http://www.w3.org/2000/01/rdf-schema#Datatype> ; owl:equivalentClass [
    a <http://www.w3.org/2000/01/rdf-schema#Datatype> ; owl:onDatatype xsd:integer ;
    owl:withRestrictions ( [ xsd:minInclusive 0 ] ) ] .
ex:NamedOnly a owl:Class ; rdfs:subClassOf ex:A ; owl:equivalentClass ex:B .
ex:Keyed a owl:Class ; owl:hasKey ( ex:p ) ; rdfs:subClassOf [ a owl:Class ; owl:complementOf ex:A ] .
ex:KeyedOnly a owl:Class ; owl:hasKey ( ex:p ) .
ex:DisjointUnion a owl:Class ; owl:disjointUnionOf ( ex:A ex:B ) .
ex:NamedUnion a owl:Class ; owl:unionOf ( ex:A ex:B ) .
ex:NamedRestriction a owl:Restriction ; owl:onProperty ex:p ; owl:someValuesFrom ex:A .
ex:UsesRestriction a owl:Class ; rdfs:subClassOf ex:NamedRestriction .
ex:Gci a owl:Class .
[ a owl:Class ; owl:unionOf ( ex:A ex:B ) ] rdfs:subClassOf ex:Gci .
ex:Unknown a owl:Class ; rdfs:subClassOf [ ex:strange ex:A ] .
ex:Deep a owl:Class ; rdfs:subClassOf [ a owl:Class ; owl:unionOf ( ex:A [ a owl:Class ;
    owl:intersectionOf ( ex:B [ a owl:Class ; owl:complementOf ex:D ] ) ] ) ] .
ex:DeepRestriction a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:p ;
    owl:someValuesFrom [ a owl:Class ; owl:unionOf ( ex:A ex:B ) ] ] .
ex:Both a owl:Class ; rdfs:subClassOf [ ex:strange ex:A ], [ a owl:Class ; owl:unionOf ( ex:A [ a owl:Class ;
    owl:intersectionOf ( ex:B [ a owl:Class ; owl:complementOf ex:D ] ) ] ) ] .
ex:Twice a owl:Class ; rdfs:subClassOf [ a owl:Class ; owl:unionOf ( ex:A ex:B ) ],
    [ a owl:Class ; owl:unionOf ( ex:A ex:B ) ] .
ex:LiteralEq a owl:Class ; owl:equivalentClass "text" .
"""
AX_GRAPH = Graph().parse(data=PREFIXES + AXIOMS, format="turtle")
AX_CATALOG = build_ontology_catalog(AX_GRAPH)
AX_READER = OntologySchemaReader(AX_GRAPH, AX_CATALOG)
ALL_AXIOMS = ["subclass_of_expression", "equivalent_class_expression", "restriction", "one_of", "disjoint_with",
              "datatype_definition"]


def axioms(names, reader=AX_READER, validate=True, **parameters):
    allocate = parameters.pop("new_evidence_id", None)
    return run("get_axioms", {"entity_uris": [n if ":" in n else EX + n for n in names], **parameters},
               catalog=reader.catalog, schema_reader=reader, validate=validate, new_evidence_id=allocate)


def kinds(response):
    return [(a["axiom_type"], a["expression"]["expression_type"]) for a in response["results"]]


def axiom_form_checks():
    forms = axioms(["Forms"])
    check("subClassOf each form: one axiom each, contract-valid, as OntologyExpression, fact_key None",
          sorted(kinds(forms)) == [("one_of", "one_of"), ("restriction", "restriction"),
                                   ("subclass_of_expression", "complement"), ("subclass_of_expression", "intersection"),
                                   ("subclass_of_expression", "union")]
          and all(validate_axiom(a) and a["fact_key"] is None and a["subject"] == EX + "Forms"
                  and a["predicate"] == SUBCLASS_OF for a in forms["results"]) and forms["status"] == "success")
    union = next(a for a in forms["results"] if a["expression"]["expression_type"] == "union")
    check("a union keeps its operands, in order", [o["uri"] for o in union["expression"]["operands"]] == uris("A", "B"))
    equivalents = axioms(["Equivalents"])
    check("equivalentClass each form, classified by its root",
          sorted(kinds(equivalents)) == [("equivalent_class_expression", "intersection"),
                                         ("equivalent_class_expression", "union"), ("one_of", "one_of"),
                                         ("restriction", "restriction")])
    enum = axioms(["Enum"])["results"]
    check("a named class with owl:oneOf: one_of, its list structured, in list order, as the contract says fact_key None",
          len(enum) == 1 and enum[0]["predicate"] == str(OWL.oneOf) and enum[0]["fact_key"] is None
          and enum[0]["expression"]["expression_type"] == "one_of"
          and [m["uri"] for m in enum[0]["expression"]["members"]] == uris("i2", "i1"))
    anon_member = axioms(["EnumAnon"])
    check("owl:oneOf with an anonymous member is not faked: no axiom, warned as unsupported",
          anon_member["results"] == [] and anon_member["status"] == "empty"
          and [w["code"] for w in anon_member["warnings"]] == [UNSUPPORTED_STRUCTURE]
          and "oneOf" in anon_member["warnings"][0]["message"])
    check("disjoint_with is not in the YAML's default", axioms(["Disjoint"])["results"] == []
          and axioms(["Disjoint"])["status"] == "empty")
    disjoint = axioms(["Disjoint"], axiom_types=["disjoint_with"], max_results=10)
    keyed = [a for a in disjoint["results"] if a["fact_key"]]
    check("disjoint_with: named with its key, anonymous without, and a triple stating it towards the entity, as written",
          sorted(a["subject"].replace(EX, "") for a in disjoint["results"]) == ["Disjoint", "Disjoint", "DisjointIn"]
          and fact_key(EX + "Disjoint", str(OWL.disjointWith), {"uri": EX + "D"}) in [a["fact_key"] for a in keyed]
          and fact_key(EX + "DisjointIn", str(OWL.disjointWith), {"uri": EX + "Disjoint"})
          in [a["fact_key"] for a in keyed] and len(keyed) == 2)
    check("two entities on one disjointness: one axiom",
          [a["fact_key"] for a in axioms(["Disjoint", "DisjointIn"], axiom_types=["disjoint_with"])["results"]].count(
              fact_key(EX + "DisjointIn", str(OWL.disjointWith), {"uri": EX + "Disjoint"})) == 1)
    datatype = axioms(["Age"], axiom_types=["datatype_definition"])
    check("a datatype definition", kinds(datatype) == [("datatype_definition", "datatype_restriction")]
          and validate_axiom(datatype["results"][0]))
    check("axiom_types filters: only restrictions", kinds(axioms(["Forms"], axiom_types=["restriction"]))
          == [("restriction", "restriction")])


def axiom_classification_checks():
    named = axioms(["NamedOnly"], axiom_types=ALL_AXIOMS)
    check("a named superclass or equivalent class is a hierarchy edge: no axiom, empty, no warning",
          named["results"] == [] and named["status"] == "empty" and named["warnings"] == []
          and coverage(named) == [("NamedOnly", "found")])
    check("and get_hierarchy has it", len(run("get_hierarchy", {"entity_uris": uris("NamedOnly"),
                                                                "hierarchy_kind": "class", "max_depth": 1},
                                              catalog=AX_CATALOG, schema_reader=AX_READER)["results"]) == 2)
    check("the anonymous ones of the same subject are axioms, the named one is not",
          "NamedSuper" not in json.dumps(axioms(["Forms"], axiom_types=ALL_AXIOMS)["results"])
          and "NamedEq" not in json.dumps(axioms(["Equivalents"], axiom_types=ALL_AXIOMS)["results"]))
    every = axioms(["Forms", "Equivalents", "Disjoint", "Enum", "Age", "Deep"], axiom_types=ALL_AXIOMS, max_results=100)
    check("every triple has one classification, the one axiom_type_of gives",
          all(a["axiom_type"] == axiom_type_of(a["predicate"], a["expression"]) for a in every["results"]))
    triples = [(a["subject"], a["predicate"], json.dumps(a["expression"], sort_keys=True)) for a in every["results"]]
    check("one triple, one axiom: none repeated under another type", len(triples) == len(set(triples)))
    check("two triples with equal anonymous objects stay two axioms", len(axioms(["Twice"])["results"]) == 2)
    cut = axioms(["DeepRestriction"], max_expression_depth=1)
    check("a type is decided before the cut: a restriction cut to a marker stays restriction",
          kinds(cut) == [("restriction", "truncated")] and validate_axiom(cut["results"][0]))
    ordered = axioms(["Forms", "Equivalents"], axiom_types=ALL_AXIOMS, max_results=100)["results"]
    check("ordered by subject and predicate, not by the request or the graph",
          [(a["subject"], a["predicate"]) for a in ordered] == sorted((a["subject"], a["predicate"]) for a in ordered))
    lines = AX_GRAPH.serialize(format="nt").strip().splitlines()
    dumps = set()
    for seed in range(12):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        graph = Graph().parse(data="\n".join(shuffled), format="nt")
        reader = OntologySchemaReader(graph, build_ontology_catalog(graph))
        dumps.add(json.dumps(axioms(["Forms", "Equivalents", "Disjoint", "Enum", "EnumAnon", "Keyed", "Gci", "Both"],
                                    reader=reader, axiom_types=ALL_AXIOMS, max_expression_depth=2, max_results=12,
                                    new_evidence_id=allocator()), sort_keys=True))
    check("determinism: 12 triple orders, the same response byte for byte", len(dumps) == 1)


def axiom_unsupported_checks():
    keyed = axioms(["Keyed"])
    check("owl:hasKey: no axiom of it, the other axiom kept, an unsupported warning naming it, partial, no truncation",
          kinds(keyed) == [("subclass_of_expression", "complement")]
          and [(w["code"], w["item"]) for w in keyed["warnings"]] == [(UNSUPPORTED_STRUCTURE, EX + "Keyed")]
          and "hasKey" in keyed["warnings"][0]["message"] and keyed["status"] == "partial"
          and not keyed["metadata"]["truncated"])
    only = axioms(["KeyedOnly"])
    check("only owl:hasKey: empty, and the warning says why", only["status"] == "empty"
          and [w["code"] for w in only["warnings"]] == [UNSUPPORTED_STRUCTURE])
    check("has_key is no value of axiom_types: invalid_parameter",
          axioms(["Keyed"], axiom_types=["has_key"], validate=False)["error"]["code"] == "invalid_parameter")
    available = default_operation_registry().operation("get_axioms").parameters["axiom_types"]
    check("nor is it declared", "has_key" not in available.allowed_values)
    for name, predicate in (("DisjointUnion", "disjointUnionOf"), ("NamedUnion", "unionOf"),
                            ("NamedRestriction", "onProperty")):
        response = axioms([name])
        check(f"{predicate} on a named subject: no contract states it, warned as unsupported",
              response["results"] == [] and predicate in response["warnings"][0]["message"]
              and response["warnings"][0]["code"] == UNSUPPORTED_STRUCTURE)
    gci = axioms(["Gci"])
    check("an anonymous subject is omitted: no axiom, no blank node, warned for the entity it is about",
          gci["results"] == [] and [(w["code"], w["item"]) for w in gci["warnings"]]
          == [(UNSUPPORTED_STRUCTURE, EX + "Gci")] and "anonymous subject" in gci["warnings"][0]["message"])
    unknown = axioms(["Unknown"])
    check("an unknown form: an unsupported node in the axiom, warned, never a truncation",
          unknown["results"][0]["expression"]["expression_type"] == "unsupported"
          and [w["code"] for w in unknown["warnings"]] == [UNSUPPORTED_STRUCTURE]
          and unknown["metadata"]["truncation"] == [] and unknown["status"] == "partial")
    filtered = axioms(["Unknown"], axiom_types=["restriction"])
    check("an axiom not asked for raises no warning about itself", filtered["warnings"] == [] and filtered["results"] == [])
    literal_eq = axioms(["LiteralEq"], axiom_types=ALL_AXIOMS)
    check("a literal object is no axiom: warned, never an invalid result",
          literal_eq["results"] == [] and [w["code"] for w in literal_eq["warnings"]] == [UNSUPPORTED_STRUCTURE])
    dump = json.dumps([axioms(["Forms", "Keyed", "Gci", "Unknown", "EnumAnon"], axiom_types=ALL_AXIOMS,
                              new_evidence_id=allocator())])
    check("no blank node identifier in results, evidence or warnings",
          not any(str(n) in dump for n in AX_GRAPH.all_nodes() if isinstance(n, BNode)) and "_:" not in dump)
    coverage_mix = axioms(["Forms", "Absent", str(OWL.Class)])
    check("coverage: a catalog entry found; absent not_found; a structural term not_applicable, read for nothing",
          coverage(coverage_mix) == [("Forms", "found"), ("Absent", "not_found"), (str(OWL.Class), "not_applicable")]
          and coverage_mix["status"] == "partial")


def axiom_limit_checks():
    deep = axioms(["Deep"], max_expression_depth=2)
    check("max_expression_depth: a marker and a truncation record; no unsupported warning",
          deep["results"][0]["expression"]["operands"][1]["expression_type"] == "truncated"
          and deep["metadata"]["truncation"] == [{"dimension": "max_expression_depth", "limit": 2, "omitted": 4}]
          and deep["warnings"] == [] and deep["status"] == "partial")
    limited = axioms(["Forms"], max_results=2)
    every = axioms(["Forms"], max_results=100)
    check("max_results: the first in order, the rest counted, and a limit is no warning",
          limited["results"] == every["results"][:2] and limited["warnings"] == []
          and limited["metadata"]["truncation"] == [{"dimension": "max_results", "limit": 2, "omitted": 3}])
    check("an evidence record only for what is returned", len(axioms(["Forms"], max_results=2,
                                                                     new_evidence_id=allocator())["evidence"]) == 2)
    for label, parameters, name in (("max_results 101", {"entity_uris": uris("A"), "max_results": 101}, "max_results"),
                                    ("depth 9", {"entity_uris": uris("A"), "max_expression_depth": 9},
                                     "max_expression_depth"), ("no entity", {"entity_uris": []}, "entity_uris")):
        response = run("get_axioms", parameters, catalog=AX_CATALOG, schema_reader=AX_READER, validate=False)
        check(f"{label}: invalid_parameter", response["error"]["code"] == "invalid_parameter"
              and response["error"]["parameter"] == name)


def axiom_evidence_checks():
    plain = axioms(["Disjoint", "Forms"], axiom_types=ALL_AXIOMS, max_results=100)
    recorded = axioms(["Disjoint", "Forms"], axiom_types=ALL_AXIOMS, max_results=100, new_evidence_id=allocator())
    check("without an allocator: no evidence, evidence_id None, the same axioms",
          plain["evidence"] == [] and all(a["evidence_id"] is None for a in plain["results"])
          and [{k: v for k, v in a.items() if k != "evidence_id"} for a in recorded["results"]]
          == [{k: v for k, v in a.items() if k != "evidence_id"} for a in plain["results"]])
    by_id = {e["evidence_id"]: e for e in recorded["evidence"]}
    check("with an allocator: each axiom cites one ontology_assertion of its own triple",
          all(by_id[a["evidence_id"]]["kind"] == "ontology_assertion" and by_id[a["evidence_id"]]["subject"] == a["subject"]
              and by_id[a["evidence_id"]]["predicate"] == a["predicate"] and by_id[a["evidence_id"]]["fact_key"] == a["fact_key"]
              for a in recorded["results"]) and validate_response(recorded))
    named = next(a for a in recorded["results"] if a["fact_key"])
    anonymous = next(a for a in recorded["results"] if not a["fact_key"])
    check("a named object states its URI; an anonymous one its expression, no invented key",
          by_id[named["evidence_id"]]["object"] == {"uri": named["expression"]["uri"]}
          and by_id[anonymous["evidence_id"]]["object"] == {"expression": anonymous["expression"]})
    twice = axioms(["Twice"], new_evidence_id=allocator())
    check("two equal anonymous axioms share one evidence", len(twice["evidence"]) == 1
          and len({a["evidence_id"] for a in twice["results"]}) == 1)
    forged = copy.deepcopy(plain["results"][0])
    forged["axiom_type"] = "restriction"
    check("the validator refuses another classification of the same triple",
          isinstance(_raises(lambda: validate_axiom(forged)), ContractViolation))


def limit_kinds_checks():
    cut_and_unsupported = axioms(["Both"], max_expression_depth=2)
    check("a representable expression cut by depth is a truncation record, with no warning of its own",
          cut_and_unsupported["metadata"]["truncation"] == [{"dimension": "max_expression_depth", "limit": 2,
                                                             "omitted": 4}])
    check("an unrepresentable form is a warning, with no record of its own",
          [w["code"] for w in cut_and_unsupported["warnings"]] == [UNSUPPORTED_STRUCTURE]
          and all(t["dimension"] != UNSUPPORTED_STRUCTURE for t in cut_and_unsupported["metadata"]["truncation"]))
    check("both at once: partial, each where it belongs", cut_and_unsupported["status"] == "partial"
          and cut_and_unsupported["metadata"]["truncated"] and cut_and_unsupported["warnings"])
    only_unsupported = axioms(["Unknown"])
    check("metadata.truncated says only what it says: false for an unsupported form alone",
          only_unsupported["metadata"]["truncated"] is False and only_unsupported["status"] == "partial")
    every = [structure(["cyclicChain", "anonymousSuper", "unknownDomain"], include=ALL_INCLUDE),
             hierarchy(["Unreadable", "Gci"], direction="both"), axioms(["Keyed", "Gci", "Unknown"])]
    check("no operation states an unsupported form as a truncation: every record is a limit reached",
          all(t["limit"] >= 1 and t["dimension"] in ("max_expression_depth", "expression_build_limit", "max_results",
                                                     "max_depth", "limit", "property_chain_items")
              for r in every for t in r["metadata"]["truncation"]))


def wiring_checks():
    check("EXECUTORS: the nine, and a scope note for each", sorted(service.EXECUTORS) == IMPLEMENTED
          and sorted(service.SCOPE_NOTES) == IMPLEMENTED)
    check("no consumer: the Linker's forms are still the two",
          sorted(importlib.import_module("text2shacl.understanding.linking.agent")._CONTEXT_FORMS)
          == ["compare_entities", "describe_entities"])
    for name, parameters in (("check_relation", {"subject_uri": EX + "A", "predicate_uri": EX + "p",
                                                 "object": {"uri": EX + "B"}}),
                             ("get_hierarchy", {"entity_uris": uris("A"), "hierarchy_kind": "class"}),
                             ("get_axioms", {"entity_uris": uris("A")})):
        check(f"{name} without a reader: the caller's error, not a response",
              isinstance(_raises(lambda: run(name, parameters, catalog=AX_CATALOG)), ValueError))
        report = run(name, parameters, catalog=AX_CATALOG, schema_reader=AX_READER, new_evidence_id=allocator())
        check(f"{name}: no authorization in the response", not any(
            word in json.dumps(report) for word in ("link_id", "EntityLink", "accepted_terms", "authorized")))
    before = json.dumps({uri: HIER_CATALOG[uri] for uri in HIER_CATALOG})
    size = len(HIER_GRAPH)
    req = request("get_hierarchy", {"entity_uris": uris("A"), "hierarchy_kind": "class", "direction": "both"})
    req_before = copy.deepcopy(req)
    execute_context_request(req, catalog=HIER_CATALOG, schema_reader=HIER_READER)
    check("immutability: request, catalog and graph unchanged", req == req_before and size == len(HIER_GRAPH)
          and before == json.dumps({uri: HIER_CATALOG[uri] for uri in HIER_CATALOG}))


NEIGHBORS = """
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
ex:A a owl:Class ; rdfs:subClassOf ex:B ; ex:knows ex:C ; ex:note "text" ; rdfs:label "A label" .
ex:B a owl:Class ; rdfs:subClassOf ex:Far . ex:C a owl:Class . ex:Far a owl:Class ; rdfs:subClassOf ex:Farther .
ex:Farther a owl:Class . ex:Low a owl:Class ; rdfs:subClassOf ex:A .
ex:knows a owl:ObjectProperty . ex:note a owl:AnnotationProperty .
ex:Cy1 a owl:Class ; rdfs:subClassOf ex:Cy2 . ex:Cy2 a owl:Class ; rdfs:subClassOf ex:Cy1 .
ex:Self a owl:Class ; rdfs:subClassOf ex:Self .
ex:OtherClass a owl:Class .
ex:p a owl:ObjectProperty ; rdfs:domain ex:Dom ; rdfs:range xsd:string . ex:Dom a owl:Class .
ex:q a owl:ObjectProperty ; rdfs:range xsd:string .
ex:Anon a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:p ; owl:someValuesFrom ex:Dom ] .
ex:Strange a owl:Class ; rdfs:subClassOf [ ex:strange ex:B ] .
ex:Deep a owl:Class ; rdfs:subClassOf [ a owl:Class ; owl:unionOf ( ex:B [ a owl:Class ; owl:intersectionOf (
    ex:C [ a owl:Class ; owl:unionOf ( ex:Far [ a owl:Class ; owl:complementOf ex:Dom ] ) ] ) ] ) ] .
ex:Twice a owl:Class ; rdfs:subClassOf [ a owl:Class ; owl:unionOf ( ex:B ex:C ) ],
    [ a owl:Class ; owl:unionOf ( ex:B ex:C ) ] .
ex:Gci a owl:Class .
[ a owl:Class ; owl:unionOf ( ex:B ex:C ) ] rdfs:subClassOf ex:Gci .
ex:Inverted a owl:ObjectProperty .
ex:UsesInverse a owl:ObjectProperty ; rdfs:subPropertyOf [ owl:inverseOf ex:Inverted ] .
ex:Listed a owl:Class ; ex:members ( ex:M1 ex:M2 ) ; rdf:first ex:M1 .
ex:M1 a owl:Class .
ex:Many a owl:Class ; rdfs:subClassOf ex:Z, ex:X, ex:Y . ex:X a owl:Class . ex:Y a owl:Class . ex:Z a owl:Class .
"""
NB_GRAPH = Graph().parse(data=PREFIXES + NEIGHBORS, format="turtle")
NB_CATALOG = build_ontology_catalog(NB_GRAPH)
NB_READER = OntologySchemaReader(NB_GRAPH, NB_CATALOG)
SUB = str(RDFS_TERMS.subClassOf)
NB_ONLY_SUB = {"predicate_filters": [SUB]}


def neighborhood(names, reader=NB_READER, **parameters):
    allocate = parameters.pop("new_evidence_id", None)
    return run("get_neighborhood", {"entity_uris": [n if ":" in n else EX + n for n in names], **parameters},
               catalog=reader.catalog, schema_reader=reader, new_evidence_id=allocate)


def short(uri):
    return uri.replace(EX, "")


def triples_of(response):
    rows = []
    for t in response["results"]:
        obj = t["object"]
        end = short(obj["uri"]) if "uri" in obj else obj["literal"]["lexical_form"] if "literal" in obj else \
            obj["expression"]["expression_type"]
        rows.append((short(t["subject"]), t["predicate"].rsplit("#", 1)[-1].rsplit("/", 1)[-1], end, t["direction"],
                     t["distance"]))
    return rows


def neighborhood_direction_checks():
    out = neighborhood(["A"], direction="outgoing", **NB_ONLY_SUB)
    check("outgoing: the triple as written, distance 1, its key, contract-valid",
          triples_of(out) == [("A", "subClassOf", "B", "outgoing", 1)]
          and out["results"][0]["fact_key"] == fact_key(EX + "A", SUB, {"uri": EX + "B"})
          and validate_neighborhood_triple(out["results"][0]))
    incoming = neighborhood(["A"], direction="incoming", **NB_ONLY_SUB)
    check("incoming: never turned around (Low subClassOf A, reached from A)",
          triples_of(incoming) == [("Low", "subClassOf", "A", "incoming", 1)]
          and incoming["results"][0]["fact_key"] == fact_key(EX + "Low", SUB, {"uri": EX + "A"}))
    both = neighborhood(["A"], **NB_ONLY_SUB)
    check("both, the YAML's default: each with its direction",
          triples_of(both) == [("A", "subClassOf", "B", "outgoing", 1), ("Low", "subClassOf", "A", "incoming", 1)])


def neighborhood_walk_checks():
    deep = neighborhood(["A"], direction="outgoing", max_depth=2, **NB_ONLY_SUB)
    check("depth 2: the next triple at distance 2, and no triple (A, Far) invented",
          triples_of(deep) == [("A", "subClassOf", "B", "outgoing", 1), ("B", "subClassOf", "Far", "outgoing", 2)])
    check("the default depth is the YAML's: 1", [r[4] for r in triples_of(neighborhood(["B"], **NB_ONLY_SUB))] == [1, 1])
    cycle = neighborhood(["Cy1"], direction="outgoing", max_depth=3, **NB_ONLY_SUB)
    check("a cycle ends: each triple once, nothing truncated",
          triples_of(cycle) == [("Cy1", "subClassOf", "Cy2", "outgoing", 1), ("Cy2", "subClassOf", "Cy1", "outgoing", 2)]
          and cycle["status"] == "success")
    loop = neighborhood(["Self"], max_depth=3, **NB_ONLY_SUB)
    check("a self-loop, walking both ways: one triple, outgoing",
          triples_of(loop) == [("Self", "subClassOf", "Self", "outgoing", 1)])
    two = neighborhood(["A", "B"], direction="outgoing", max_depth=2, **NB_ONLY_SUB)
    check("several anchors: a triple once, at its distance from the nearest; (B, Far) is 1 from B though 2 from A",
          ("B", "subClassOf", "Far", "outgoing", 1) in triples_of(two)
          and sum(row[:3] == ("B", "subClassOf", "Far") for row in triples_of(two)) == 1)
    near = neighborhood(["A", "Far"], direction="both", max_depth=2, **NB_ONLY_SUB)
    check("minimum distance from any anchor: (B, Far) at 1 through Far",
          ("B", "subClassOf", "Far", "incoming", 1) in triples_of(near))
    check("a triple between two anchors, equally near: outgoing on the tie",
          ("A", "subClassOf", "B", "outgoing", 1) in triples_of(neighborhood(["A", "B"], direction="both", **NB_ONLY_SUB)))
    check("whichever anchor is read first: A sorts before Low, and (Low, A) is still outgoing",
          ("Low", "subClassOf", "A", "outgoing", 1) in triples_of(neighborhood(["A", "Low"], direction="both",
                                                                               **NB_ONLY_SUB)))
    reads = []

    class Counting(OntologySchemaReader):
        def outgoing(self, uri, **options):
            reads.append(uri)
            return super().outgoing(uri, **options)

    neighborhood(["Cy1"], reader=Counting(NB_GRAPH, NB_CATALOG), direction="outgoing", max_depth=3, **NB_ONLY_SUB)
    check("cycle protection: each node of the cycle is read once, not once per round", reads == uris("Cy1", "Cy2"))
    ordered = neighborhood(["Many"], direction="outgoing", **NB_ONLY_SUB)
    check("order: by distance, subject, predicate, object", [row[2] for row in triples_of(ordered)] == ["X", "Y", "Z"])
    mixed = neighborhood(["A"], direction="both", max_depth=2, predicate_filters=[SUB])
    check("distance is the order's first key", [r[4] for r in triples_of(mixed)] == sorted(r[4] for r in triples_of(mixed)))
    lines = NB_GRAPH.serialize(format="nt").strip().splitlines()
    dumps = set()
    for seed in range(12):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        graph = Graph().parse(data="\n".join(shuffled), format="nt")
        reader = OntologySchemaReader(graph, build_ontology_catalog(graph))
        dumps.add(json.dumps(neighborhood(["A", "Anon", "Strange", "Twice", "Gci"], reader=reader, max_depth=3,
                                          max_results=30, new_evidence_id=allocator()), sort_keys=True))
    check("determinism: 12 triple orders, the same response byte for byte", len(dumps) == 1)


def neighborhood_predicate_checks():
    default = {row[1] for row in triples_of(neighborhood(["A"]))}
    check("no filter: only the default RDF, RDFS and OWL relations; never a domain predicate or an annotation",
          default == {"type", "subClassOf"})
    check("the default is the reader's", set(DEFAULT_TRAVERSAL_PREDICATES) >= {SUB, str(RDF.type)})
    check("an explicit domain predicate is allowed, and only it",
          triples_of(neighborhood(["A"], predicate_filters=[EX + "knows"]))
          == [("A", "knows", "C", "outgoing", 1)])
    annotated = neighborhood(["A"], predicate_filters=[str(RDFS_TERMS.label), EX + "note"])
    check("explicit predicates with literal objects: stated as literals",
          sorted(row[2] for row in triples_of(annotated)) == ["A label", "text"])
    for predicate in (str(RDF.first), str(RDF.rest)):
        listed = neighborhood(["Listed"], predicate_filters=[predicate], direction="both")
        check(f"{predicate.rsplit('#', 1)[1]}, even asked for: no triple shows it",
              predicate not in [t["predicate"] for t in listed["results"]])
    first = neighborhood(["Listed"], predicate_filters=[str(RDF.first)], direction="outgoing")
    check("and a list's encoding that exists is warned as unsupported, not truncated",
          first["results"] == [] and [w["code"] for w in first["warnings"]] == [UNSUPPORTED_STRUCTURE]
          and not first["metadata"]["truncated"] and first["status"] == "empty")
    member = neighborhood(["M1"], predicate_filters=[str(RDF.first)], direction="incoming")
    check("reaching a list cell from its member: same, and no blank node",
          member["results"] == [] and [w["code"] for w in member["warnings"]] == [UNSUPPORTED_STRUCTURE])
    hub = neighborhood(["A"], direction="both", max_depth=3, predicate_filters=[str(RDF.type)])
    check("a structural hub is reached and not expanded: (A, type, owl:Class), and no other class through it",
          triples_of(hub) == [("A", "type", str(OWL.Class), "outgoing", 1)] and hub["status"] == "success")
    range_hub = neighborhood(["p"], direction="both", max_depth=3, predicate_filters=[str(RDFS_TERMS.range)])
    check("xsd:string is no way through either: q is not reached from p",
          triples_of(range_hub) == [("p", "range", str(XSD_STRING), "outgoing", 1)])


def neighborhood_object_checks():
    iri = neighborhood(["A"], predicate_filters=[SUB], direction="outgoing")["results"][0]
    check("an IRI object: {uri}, with its key", iri["object"] == {"uri": EX + "B"} and iri["fact_key"])
    value = neighborhood(["A"], predicate_filters=[EX + "note"])["results"][0]
    check("a literal object: {literal}, with its key",
          value["object"] == {"literal": {"lexical_form": "text", "datatype": None, "language": None}}
          and value["fact_key"] == fact_key(EX + "A", EX + "note", value["object"]))
    anon = neighborhood(["Anon"], direction="outgoing", max_depth=3, **NB_ONLY_SUB)
    check("an anonymous expression: {expression}, fact_key None, and it is no node: nothing beyond the restriction",
          len(anon["results"]) == 1 and anon["results"][0]["object"]["expression"]["expression_type"] == "restriction"
          and anon["results"][0]["fact_key"] is None and anon["status"] == "success" and anon["warnings"] == [])
    strange = neighborhood(["Strange"], direction="outgoing", **NB_ONLY_SUB)
    check("an anonymous form no contract states: an unsupported node, warned as unsupported, not truncated",
          strange["results"][0]["object"]["expression"]["expression_type"] == "unsupported"
          and [w["code"] for w in strange["warnings"]] == [UNSUPPORTED_STRUCTURE]
          and strange["metadata"]["truncation"] == [] and strange["status"] == "partial")
    check("two triples with equal anonymous objects stay two",
          len(neighborhood(["Twice"], direction="outgoing", **NB_ONLY_SUB)["results"]) == 2)
    gci = neighborhood(["Gci"], direction="incoming", **NB_ONLY_SUB)
    check("an anonymous subject: no triple, no blank node, warned, with the anchor as its item",
          gci["results"] == [] and [(w["code"], w["item"]) for w in gci["warnings"]]
          == [(UNSUPPORTED_STRUCTURE, EX + "Gci")])
    encoded = neighborhood(["Inverted"], predicate_filters=[str(OWL.inverseOf)])
    check("[ owl:inverseOf p ] encodes a term: no warning", encoded["warnings"] == [] and encoded["results"] == [])
    listed = neighborhood(["Listed"], predicate_filters=[EX + "members"], direction="outgoing")
    check("a list as an object: an unsupported node, its cells never shown as triples",
          listed["results"][0]["object"]["expression"]["expression_type"] == "unsupported" and listed["warnings"])
    dump = json.dumps([anon, strange, gci, listed, neighborhood(["A", "Twice", "Gci", "Listed"], max_depth=3)])
    check("no blank node identifier", not any(str(n) in dump for n in NB_GRAPH.all_nodes() if isinstance(n, BNode)))


def neighborhood_limit_checks():
    limited = neighborhood(["B"], direction="outgoing", max_depth=1, **NB_ONLY_SUB)
    check("max_depth 1 from B: Far's own triple is unread: truncated at max_depth",
          limited["metadata"]["truncation"] == [{"dimension": "max_depth", "limit": 1, "omitted": None}]
          and limited["status"] == "partial" and limited["warnings"] == [])
    whole = neighborhood(["Farther"], direction="outgoing", **NB_ONLY_SUB)
    check("nothing out of Farther: empty, not truncated", whole["status"] == "empty" and not whole["metadata"]["truncated"])
    pair = neighborhood(["Cy1"], direction="both", max_depth=1, **NB_ONLY_SUB)
    cut = neighborhood(["Many"], direction="outgoing", max_results=2, **NB_ONLY_SUB)
    check("max_results: the first in order, the rest counted, a truncation",
          [row[2] for row in triples_of(cut)] == ["X", "Y"]
          and cut["metadata"]["truncation"] == [{"dimension": "max_results", "limit": 2, "omitted": 1}]
          and cut["warnings"] == [] and cut["status"] == "partial")
    check("max_depth with only known triples beyond: not truncated", not pair["metadata"]["truncated"])
    deep = neighborhood(["Deep"], direction="outgoing", **NB_ONLY_SUB)
    check("an expression past the default depth: a real truncation, at 4",
          deep["metadata"]["truncation"][0]["dimension"] == "max_expression_depth"
          and deep["metadata"]["truncation"][0]["limit"] == 4 and deep["warnings"] == [])
    both = neighborhood(["Deep", "Strange"], direction="outgoing", **NB_ONLY_SUB)
    check("a cut and an unsupported form together: each where it belongs",
          [t["dimension"] for t in both["metadata"]["truncation"]] == ["max_expression_depth"]
          and [(w["code"], w["item"]) for w in both["warnings"]] == [(UNSUPPORTED_STRUCTURE, EX + "Strange")]
          and both["status"] == "partial")
    for label, parameters, name in (("depth 4", {"entity_uris": uris("A"), "max_depth": 4}, "max_depth"),
                                    ("results 201", {"entity_uris": uris("A"), "max_results": 201}, "max_results"),
                                    ("a bad direction", {"entity_uris": uris("A"), "direction": "up"}, "direction"),
                                    ("a bad predicate", {"entity_uris": uris("A"), "predicate_filters": ["x"]},
                                     "predicate_filters")):
        response = run("get_neighborhood", parameters, catalog=NB_CATALOG, schema_reader=NB_READER, validate=False)
        check(f"{label}: invalid_parameter", response["error"]["code"] == "invalid_parameter"
              and response["error"]["parameter"] == name)
    forged = copy.deepcopy(neighborhood(["A"], direction="outgoing", **NB_ONLY_SUB)["results"][0])
    forged["subject"] = EX + "B"
    check("the validator refuses a key of another triple",
          isinstance(_raises(lambda: validate_neighborhood_triple(forged)), ContractViolation))


def neighborhood_coverage_evidence_checks():
    mixed = neighborhood(["A", "Absent", str(OWL.Class)], direction="outgoing", **NB_ONLY_SUB)
    check("coverage: found, not_found, a structural term not_applicable and not expanded; partial for the not_found",
          coverage(mixed) == [("A", "found"), ("Absent", "not_found"), (str(OWL.Class), "not_applicable")]
          and triples_of(mixed) == [("A", "subClassOf", "B", "outgoing", 1)] and mixed["status"] == "partial")
    hub = neighborhood([str(OWL.Class)], direction="incoming")
    check("a structural anchor reads nothing: not one class through it", hub["results"] == [] and hub["status"] == "empty")
    plain = neighborhood(["A", "Anon"], direction="both", max_depth=2)
    recorded = neighborhood(["A", "Anon"], direction="both", max_depth=2, new_evidence_id=allocator())
    check("without an allocator: no evidence, evidence_id None, the keys kept",
          plain["evidence"] == [] and all(t["evidence_id"] is None for t in plain["results"])
          and any(t["fact_key"] for t in plain["results"]))
    check("the same triples either way", [{k: v for k, v in t.items() if k != "evidence_id"} for t in plain["results"]]
          == [{k: v for k, v in t.items() if k != "evidence_id"} for t in recorded["results"]])
    by_id = {e["evidence_id"]: e for e in recorded["evidence"]}
    check("with an allocator: each triple cites an ontology_assertion of itself, as written",
          all(by_id[t["evidence_id"]]["kind"] == "ontology_assertion" and by_id[t["evidence_id"]]["subject"] == t["subject"]
              and by_id[t["evidence_id"]]["predicate"] == t["predicate"]
              and by_id[t["evidence_id"]]["fact_key"] == t["fact_key"] and by_id[t["evidence_id"]]["object"] == t["object"]
              for t in recorded["results"]) and validate_response(recorded))
    check("an evidence only for what is returned", len(neighborhood(["Many"], direction="outgoing", max_results=1,
                                                                    new_evidence_id=allocator(), **NB_ONLY_SUB)["evidence"]) == 1)


CONNECTIONS = """
ex:Book a owl:Class ; rdfs:subClassOf ex:Work . ex:Work a owl:Class ; rdfs:subClassOf ex:Thing .
ex:Thing a owl:Class . ex:Person a owl:Class . ex:Lonely a owl:Class . ex:Other a owl:Class .
ex:hasAuthor a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:S a owl:Class ; ex:r ex:M1, ex:M2, ex:T ; ex:other ex:OnlyOther .
ex:M1 a owl:Class ; ex:r ex:T . ex:M2 a owl:Class ; ex:r ex:T . ex:T a owl:Class ; ex:r ex:T2 . ex:T2 a owl:Class .
ex:OnlyOther ex:other ex:T .
ex:Long1 a owl:Class ; ex:s ex:Long2 . ex:Long2 a owl:Class ; ex:s ex:Long3 . ex:Long3 a owl:Class ; ex:s ex:Long4 .
ex:Long4 a owl:Class ; ex:s ex:Long5 . ex:Long5 a owl:Class ; ex:s ex:Long6 . ex:Long6 a owl:Class ; ex:s ex:Long7 .
ex:Long7 a owl:Class .
ex:C1 a owl:Class ; ex:c ex:C2 . ex:C2 a owl:Class ; ex:c ex:C3 . ex:C3 a owl:Class ; ex:c ex:C1 .
ex:Loop a owl:Class ; ex:l ex:Loop, ex:AfterLoop . ex:AfterLoop a owl:Class .
ex:BeforeLoop a owl:Class ; ex:l ex:Loop .
ex:Pair1 a owl:Class ; ex:pp ex:Pair2 . ex:Pair2 a owl:Class ; ex:pp ex:Pair1 .
ex:ClassA a owl:Class . ex:ClassB a owl:Class .
ex:prop1 a owl:ObjectProperty ; rdfs:range xsd:string . ex:prop2 a owl:ObjectProperty ; rdfs:range xsd:string .
ex:Blocked a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:hasAuthor ;
    owl:someValuesFrom ex:Hidden ] . ex:Hidden a owl:Class .
ex:WithRestriction a owl:Class ; rdfs:subClassOf ex:Lonely2, [ a owl:Restriction ; owl:onProperty ex:hasAuthor ;
    owl:someValuesFrom ex:Other ] . ex:Lonely2 a owl:Class .
ex:Strange a owl:Class ; rdfs:subClassOf [ ex:strange ex:Other ] .
ex:Gci a owl:Class .
[ a owl:Class ; owl:unionOf ( ex:ClassA ex:ClassB ) ] rdfs:subClassOf ex:Gci .
ex:Link1 ex:listed ( ex:Link2 ) . ex:Link2 a owl:Class .
ex:Labelled a owl:Class ; rdfs:label "Book Person connection" ; skos:definition "connects Book and Person" .
"""
CN_GRAPH = Graph().parse(data=PREFIXES + CONNECTIONS, format="turtle")
CN_CATALOG = build_ontology_catalog(CN_GRAPH)
CN_READER = OntologySchemaReader(CN_GRAPH, CN_CATALOG)


def connect(sources, targets, reader=CN_READER, **parameters):
    allocate = parameters.pop("new_evidence_id", None)
    expand = lambda items: [n if ":" in n else EX + n for n in items]  # noqa: E731
    return run("find_connections", {"source_uris": expand(sources), "target_uris": expand(targets), **parameters},
               catalog=reader.catalog, schema_reader=reader, new_evidence_id=allocate)


def legs(path):
    return [(short(s["subject"]), s["predicate"].rsplit("#", 1)[-1].replace(EX, ""), short(s["object"]), s["direction"][0])
            for s in path["steps"]]


def shapes(response):
    return [legs(path) for path in response["results"]]


ONLY_R = {"allowed_predicates": [EX + "r"]}


def connection_path_checks():
    one = connect(["M1"], ["T"], traversal_direction="forward", **ONLY_R)
    check("a direct path: one step, the real triple, forward, its key, contract-valid",
          shapes(one) == [[("M1", "r", "T", "f")]] and validate_connection_path(one["results"][0])
          and one["results"][0]["source_uri"] == EX + "M1" and one["results"][0]["target_uri"] == EX + "T"
          and one["results"][0]["steps"][0]["fact_key"] == fact_key(EX + "M1", EX + "r", {"uri": EX + "T"})
          and one["status"] == "success")
    two = connect(["S"], ["T2"], traversal_direction="forward", **ONLY_R)
    check("a two-hop path, and every path by fewest hops", [len(p) for p in shapes(two)] == [2, 3, 3]
          and shapes(two)[0] == [("S", "r", "T", "f"), ("T", "r", "T2", "f")])
    alternatives = connect(["S"], ["T"], traversal_direction="forward", **ONLY_R)
    check("several paths: the shortest first, then by their steps",
          shapes(alternatives) == [[("S", "r", "T", "f")],
                                   [("S", "r", "M1", "f"), ("M1", "r", "T", "f")],
                                   [("S", "r", "M2", "f"), ("M2", "r", "T", "f")]])
    check("no triple (S, r, T2) stands for a path", all(len(p) > 1 for p in shapes(two))
          and (URIRef(EX + "S"), URIRef(EX + "r"), URIRef(EX + "T2")) not in CN_GRAPH)
    default = connect(["Book"], ["Person"])
    check("through a property's declarations, by the default set: Book <- domain hasAuthor range -> Person",
          shapes(default) == [[("hasAuthor", "domain", "Book", "b"), ("hasAuthor", "range", "Person", "f")]])
    check("nothing connects: empty, not an error, not a negation",
          (lambda r: r["status"] == "empty" and r["error"] is None and "never that the entities are unrelated"
           in r["metadata"]["scope_note"])(connect(["Lonely"], ["Person"])))
    for label, parameters, name in (("no source", {"source_uris": [], "target_uris": uris("T")}, "source_uris"),
                                    ("max_hops 6", {"source_uris": uris("S"), "target_uris": uris("T"), "max_hops": 6},
                                     "max_hops"),
                                    ("max_paths 21", {"source_uris": uris("S"), "target_uris": uris("T"),
                                                      "max_paths": 21}, "max_paths"),
                                    ("backward alone", {"source_uris": uris("S"), "target_uris": uris("T"),
                                                        "traversal_direction": "backward"}, "traversal_direction")):
        response = run("find_connections", parameters, catalog=CN_CATALOG, schema_reader=CN_READER, validate=False)
        check(f"{label}: invalid_parameter", response["error"]["code"] == "invalid_parameter"
              and response["error"]["parameter"] == name)


def connection_direction_checks():
    back = connect(["T"], ["M1"], **ONLY_R)
    check("a backward step keeps the triple as written; only direction says how it was walked",
          shapes(back)[0] == [("M1", "r", "T", "b")] and validate_connection_path(back["results"][0])
          and back["results"][0]["steps"][0]["fact_key"] == fact_key(EX + "M1", EX + "r", {"uri": EX + "T"}))
    check("forward does not walk it", connect(["T"], ["M1"], traversal_direction="forward", **ONLY_R)["results"] == [])
    check("both is the YAML's default", connect(["T"], ["M1"], traversal_direction="both", **ONLY_R)["results"]
          == connect(["T"], ["M1"], **ONLY_R)["results"])
    mixed = connect(["M1"], ["M2"], **ONLY_R)
    check("both mixes directions along a path, each step with its own",
          [("M1", "r", "T", "f"), ("M2", "r", "T", "b")] in shapes(mixed))
    check("a forward search has only forward steps",
          all(leg[3] == "f" for path in shapes(connect(["S"], ["T2"], traversal_direction="forward", **ONLY_R))
              for leg in path))


def connection_multiple_checks():
    many = connect(["M1", "M2"], ["T", "T2"], traversal_direction="forward", **ONLY_R)
    check("several sources and targets: each path with its own, by hops, then by steps",
          [(short(p["source_uri"]), short(p["target_uri"]), len(p["steps"])) for p in many["results"]]
          == [("M1", "T", 1), ("M2", "T", 1), ("M1", "T2", 2), ("M2", "T2", 2)])
    check("every path walks from its own source to its own target",
          all(validate_connection_path(p) for p in many["results"]))
    through = connect(["M1"], ["T", "T2"], traversal_direction="forward", **ONLY_R)
    check("a target is no end of the walk: T2 is reached through T",
          [len(p) for p in shapes(through)] == [1, 2])
    absent = connect(["M1", "Nowhere"], ["T"], traversal_direction="forward", **ONLY_R)
    check("a source not found does not stop the others: results, partial",
          coverage(absent) == [("M1", "found"), ("Nowhere", "not_found"), ("T", "found")]
          and absent["status"] == "partial" and len(absent["results"]) == 1)
    overlap = connect(["M1", "T"], ["T", "T2"], traversal_direction="forward", **ONLY_R)
    check("sources and targets may overlap: T is covered once, and no empty path T -> T",
          coverage(overlap) == [("M1", "found"), ("T", "found"), ("T2", "found")]
          and all(p["steps"] for p in overlap["results"])
          and (EX + "T", EX + "T") not in [(p["source_uri"], p["target_uri"]) for p in overlap["results"]])
    check("each path once", len({json.dumps(p["steps"], sort_keys=True) for p in overlap["results"]})
          == len(overlap["results"]))


def connection_cycle_checks():
    cycle = connect(["C1"], ["C3"], traversal_direction="forward", max_hops=5, allowed_predicates=[EX + "c"])
    check("a cycle: only the simple path, the search ends",
          shapes(cycle) == [[("C1", "c", "C2", "f"), ("C2", "c", "C3", "f")]] and cycle["status"] == "success")
    around = connect(["C1"], ["C1"], traversal_direction="forward", max_hops=5, allowed_predicates=[EX + "c"])
    check("source == target with only a cycle: no node repeats on a path, so nothing; no empty path",
          around["results"] == [] and around["status"] == "empty")
    check("source == target with nothing at all: nothing", connect(["Lonely"], ["Lonely"])["results"] == [])
    back_and_forth = connect(["Pair1"], ["Pair1"], max_hops=5, allowed_predicates=[EX + "pp"])
    check("nor through a pair of opposite triples", back_and_forth["results"] == [])
    loop = connect(["Loop"], ["Loop"], max_hops=4, allowed_predicates=[EX + "l"])
    check("a real self-loop is a path of one hop, once, forward",
          shapes(loop) == [[("Loop", "l", "Loop", "f")]] and validate_connection_path(loop["results"][0]))
    after = connect(["Loop"], ["AfterLoop"], max_hops=4, allowed_predicates=[EX + "l"])
    check("a self-loop is no step inside a longer path", shapes(after) == [[("Loop", "l", "AfterLoop", "f")]])
    into = connect(["BeforeLoop"], ["Loop"], traversal_direction="forward", max_hops=4, allowed_predicates=[EX + "l"])
    check("nor at the end of one: reaching a node with a self-loop is one path, not two",
          shapes(into) == [[("BeforeLoop", "l", "Loop", "f")]])
    check("the validator refuses a path with no step", isinstance(_raises(lambda: validate_connection_path(
        {"source_uri": EX + "A", "target_uri": EX + "A", "steps": []})), ContractViolation))


def connection_predicate_checks():
    only = connect(["S"], ["T"], traversal_direction="forward", allowed_predicates=[EX + "other"])
    check("allowed_predicates: only these, nothing added",
          shapes(only) == [[("S", "other", "OnlyOther", "f"), ("OnlyOther", "other", "T", "f")]])
    check("and the default set is not added to them: Book and Work are related by subClassOf, not by ex:r",
          connect(["Book"], ["Work"], allowed_predicates=[EX + "r"])["results"] == []
          and shapes(connect(["Book"], ["Work"], traversal_direction="forward"))
          == [[("Book", "subClassOf", "Work", "f")]])
    check("the default set adds no predicate of the domain: S and T are not connected by ex:r without asking",
          connect(["S"], ["T"], traversal_direction="forward")["results"] == [])
    check("the default set does connect what it covers: subClassOf",
          shapes(connect(["Book"], ["Thing"], traversal_direction="forward"))
          == [[("Book", "subClassOf", "Work", "f"), ("Work", "subClassOf", "Thing", "f")]])
    for predicate in (str(RDF.first), str(RDF.rest)):
        listed = connect(["Link1"], ["Link2"], allowed_predicates=[predicate, EX + "listed"])
        check(f"{predicate.rsplit('#', 1)[1]}, even allowed: no list cell is a node of a path",
              listed["results"] == [] and predicate not in json.dumps(listed["results"]))


def connection_structural_checks():
    types = connect(["ClassA"], ["ClassB"], allowed_predicates=[str(RDF.type)], max_hops=5)
    check("no connection through owl:Class: ClassA -type-> owl:Class <-type- ClassB is no path",
          types["results"] == [] and types["status"] == "empty")
    check("nor by default", connect(["ClassA"], ["ClassB"], max_hops=5)["results"] == [])
    ranges = connect(["prop1"], ["prop2"], max_hops=5)
    check("no connection through xsd:string: two properties of the same range",
          ranges["results"] == [])
    end = connect(["ClassA"], [str(OWL.Class)], allowed_predicates=[str(RDF.type)])
    check("a structural term may be an explicit target: reached, and its coverage still not_applicable",
          shapes(end) == [[("ClassA", "type", str(OWL.Class), "f")]]
          and coverage(end) == [("ClassA", "found"), (str(OWL.Class), "not_applicable")]
          and end["status"] == "success")
    check("reached as a target, not gone through: ClassA to both owl:Class and ClassB gives only the first",
          shapes(connect(["ClassA"], [str(OWL.Class), "ClassB"], allowed_predicates=[str(RDF.type)], max_hops=5))
          == [[("ClassA", "type", str(OWL.Class), "f")]])
    start = connect([str(OWL.Class)], ["ClassA"], allowed_predicates=[str(RDF.type)])
    check("a structural source reads nothing: not_applicable, no path from the hub",
          start["results"] == [] and coverage(start)[0] == (str(OWL.Class), "not_applicable"))
    check("nor may another target be reached past a structural one",
          connect(["prop1"], [str(XSD_STRING), "prop2"], max_hops=5)["results"][0]["target_uri"] == XSD_STRING
          and len(connect(["prop1"], [str(XSD_STRING), "prop2"], max_hops=5)["results"]) == 1)


def connection_anonymous_checks():
    blocked = connect(["Blocked"], ["Hidden"], max_hops=5)
    check("a route through an anonymous node: no connection invented, and unsupported says it may exist, not truncated",
          blocked["results"] == [] and [(w["code"], w["item"]) for w in blocked["warnings"]]
          == [(UNSUPPORTED_STRUCTURE, EX + "Blocked")] and blocked["metadata"]["truncation"] == []
          and blocked["status"] == "empty")
    plain = connect(["WithRestriction"], ["Lonely2"])
    check("an anonymous object that names no target is irrelevant: success, no warning",
          shapes(plain) == [[("WithRestriction", "subClassOf", "Lonely2", "f")]] and plain["warnings"] == []
          and plain["status"] == "success")
    strange = connect(["Strange"], ["Other"])
    check("a form that cannot be read may hide one: unsupported", strange["results"] == []
          and [w["code"] for w in strange["warnings"]] == [UNSUPPORTED_STRUCTURE])
    subject = connect(["Gci"], ["ClassA"], max_hops=4)
    check("an anonymous subject: no path, unsupported", subject["results"] == []
          and [w["code"] for w in subject["warnings"]] == [UNSUPPORTED_STRUCTURE])
    check("forward reads no incoming anonymous subject: no warning",
          connect(["Gci"], ["ClassA"], traversal_direction="forward")["warnings"] == [])
    dump = json.dumps([blocked, strange, subject, connect(["Blocked", "Gci"], ["Hidden", "ClassA"], max_hops=5)])
    check("no blank node identifier", not any(str(n) in dump for n in CN_GRAPH.all_nodes() if isinstance(n, BNode)))
    check("every step's ends are IRIs", all(s["subject"].startswith("http") and s["object"].startswith("http")
                                            for path in connect(["Book"], ["Person"])["results"]
                                            for s in path["steps"]))


def connection_limit_checks():
    hops = connect(["Long1"], ["Long4"], allowed_predicates=[EX + "s"], traversal_direction="forward", max_hops=2)
    check("max_hops: no longer path, and a path known one hop further is a truncation",
          hops["results"] == [] and hops["metadata"]["truncation"] == [{"dimension": "max_hops", "limit": 2,
                                                                        "omitted": None}]
          and hops["warnings"] == [])
    enough = connect(["Long1"], ["Long4"], allowed_predicates=[EX + "s"], traversal_direction="forward", max_hops=3)
    check("exactly max_hops: the path", len(enough["results"]) == 1 and len(enough["results"][0]["steps"]) == 3
          and enough["status"] == "success")
    five = connect(["Long1"], ["Long6"], allowed_predicates=[EX + "s"], traversal_direction="forward", max_hops=5)
    check("the deepest allowed: 5", len(five["results"][0]["steps"]) == 5)
    default = connect(["Long1"], ["Long5"], allowed_predicates=[EX + "s"], traversal_direction="forward")
    check("the default max_hops is the YAML's, 3", default["results"] == [])
    paths = connect(["S"], ["T"], traversal_direction="forward", max_paths=2, **ONLY_R)
    check("max_paths: the first in the order, the rest counted, a truncation; partial",
          shapes(paths) == [[("S", "r", "T", "f")], [("S", "r", "M1", "f"), ("M1", "r", "T", "f")]]
          and paths["metadata"]["truncation"] == [{"dimension": "max_paths", "limit": 2, "omitted": None}]
          and paths["status"] == "partial" and paths["warnings"] == [])
    counted = connect(["S"], ["T"], traversal_direction="forward", max_paths=2, max_hops=2, **ONLY_R)
    check("when the search reached max_hops, how many were left out is known",
          counted["metadata"]["truncation"] == [{"dimension": "max_paths", "limit": 2, "omitted": 1}])
    exact = connect(["S"], ["T"], traversal_direction="forward", max_paths=3, **ONLY_R)
    check("exactly max_paths: nothing truncated", exact["status"] == "success" and not exact["metadata"]["truncated"])
    early = connect(["S"], ["T"], traversal_direction="forward", max_paths=1, **ONLY_R)
    check("max_paths met before the last hop: the search stops; how many more is unknown or counted, never hidden",
          shapes(early) == [[("S", "r", "T", "f")]] and early["metadata"]["truncation"][0]["dimension"] == "max_paths")
    known = service.MAX_SEARCH_STATES
    check("the exploration bound is an explicit constant of the operation, not a parameter",
          known == 10_000 and "search_states" not in default_operation_registry().operation(
              "find_connections").parameters)
    service.MAX_SEARCH_STATES = 3
    try:
        bounded = connect(["S"], ["T2"], traversal_direction="forward", **ONLY_R)
        again = connect(["S"], ["T2"], traversal_direction="forward", **ONLY_R)
    finally:
        service.MAX_SEARCH_STATES = known
    check("the bound reached: a truncation on search_states, what was found kept, deterministic, no warning",
          bounded["metadata"]["truncation"] == [{"dimension": "search_states", "limit": 3, "omitted": None}]
          and bounded["warnings"] == [] and bounded == again and bounded["status"] != "error")
    dense = Graph().parse(data=PREFIXES + "".join(
        f"ex:N{a} ex:d ex:N{b} .\nex:N{a} a owl:Class .\n" for a in range(14) for b in range(14) if a != b),
        format="turtle")
    reader = OntologySchemaReader(dense, build_ontology_catalog(dense))
    burst = connect(["N0"], ["N13"], reader=reader, allowed_predicates=[EX + "d"], traversal_direction="forward",
                    max_hops=5, max_paths=20)
    check("a dense graph stops at the bound or by max_paths, with the shortest path first",
          shapes(burst)[0] == [("N0", "d", "N13", "f")] and burst["metadata"]["truncated"])
    service.MAX_SEARCH_STATES = 50
    try:
        capped = connect(["N0"], ["N13"], reader=reader, allowed_predicates=[EX + "d"], traversal_direction="forward",
                         max_hops=5, max_paths=20)
    finally:
        service.MAX_SEARCH_STATES = known
    check("and at a low bound, says it was the bound",
          "search_states" in [t["dimension"] for t in capped["metadata"]["truncation"]]
          and shapes(capped)[0] == [("N0", "d", "N13", "f")])
    lines = CN_GRAPH.serialize(format="nt").strip().splitlines()
    dumps = set()
    for seed in range(12):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        graph = Graph().parse(data="\n".join(shuffled), format="nt")
        shuffled_reader = OntologySchemaReader(graph, build_ontology_catalog(graph))
        dumps.add(json.dumps([connect(["S", "M1"], ["T", "T2"], reader=shuffled_reader, max_paths=4, max_hops=4,
                                      new_evidence_id=allocator(), **ONLY_R),
                              connect(["Blocked", "Book", "Gci"], ["Hidden", "Person", "ClassA"], reader=shuffled_reader,
                                      new_evidence_id=allocator())], sort_keys=True))
    check("determinism: 12 triple orders, the same response byte for byte, tie-breaks and evidence ids included",
          len(dumps) == 1)


def connection_provenance_checks():
    plain = connect(["Book"], ["Person"])
    recorded = connect(["Book"], ["Person"], new_evidence_id=allocator())
    check("without an allocator: no evidence, steps with evidence_id None, the keys kept",
          plain["evidence"] == [] and all(s["evidence_id"] is None and s["fact_key"] for p in plain["results"]
                                          for s in p["steps"]))
    by_id = {e["evidence_id"]: e for e in recorded["evidence"]}
    steps = recorded["results"][0]["steps"]
    check("with an allocator: each step cites an ontology_assertion of its own triple, as written, backward included",
          len(by_id) == 2 and all(by_id[s["evidence_id"]]["kind"] == "ontology_assertion"
                                  and by_id[s["evidence_id"]]["subject"] == s["subject"]
                                  and by_id[s["evidence_id"]]["predicate"] == s["predicate"]
                                  and by_id[s["evidence_id"]]["object"] == {"uri": s["object"]}
                                  and by_id[s["evidence_id"]]["fact_key"] == s["fact_key"] for s in steps)
          and steps[0]["direction"] == "backward" and validate_response(recorded))
    check("the same paths either way",
          [[{k: v for k, v in s.items() if k != "evidence_id"} for s in p["steps"]] for p in plain["results"]]
          == [[{k: v for k, v in s.items() if k != "evidence_id"} for s in p["steps"]] for p in recorded["results"]])
    check("no evidence states the path: none relates source and target",
          not any(e["subject"] == EX + "Book" and e.get("object") == {"uri": EX + "Person"} for e in recorded["evidence"]))
    shared = connect(["S"], ["T2"], traversal_direction="forward", new_evidence_id=allocator(), **ONLY_R)
    ids = [s["evidence_id"] for p in shared["results"] for s in p["steps"]]
    check("a triple on several paths is one evidence, cited by each", len(set(ids)) == len(shared["evidence"]) < len(ids))
    cut = connect(["S"], ["T"], traversal_direction="forward", max_paths=1, new_evidence_id=allocator(), **ONLY_R)
    check("an evidence only for the paths returned", len(cut["evidence"]) == 1)
    for forged, label in ((lambda p: p["steps"][0].update(direction="forward"), "a backward step called forward"),
                          (lambda p: p["steps"][0].update(fact_key="fk:" + "0" * 64), "a key of no triple"),
                          (lambda p: p.update(steps=[{**p["steps"][0], "subject": EX + "Book", "predicate":
                                                      EX + "connectedTo", "object": EX + "Person",
                                                      "fact_key": "fk:" + "0" * 64}]), "an invented direct triple")):
        value = copy.deepcopy(plain["results"][0])
        forged(value)
        check(f"the validator refuses {label}",
              isinstance(_raises(lambda: validate_connection_path(value)), ContractViolation))


def connection_no_ranking_checks():
    results = connect(["S"], ["T"], traversal_direction="forward", **ONLY_R)
    check("a path is exactly its source, target and steps: no score, weight, confidence, similarity or rank",
          all(set(p) == {"source_uri", "target_uri", "steps"} for p in results["results"])
          and all(set(s) == {"subject", "predicate", "object", "direction", "fact_key", "evidence_id"}
                  for p in results["results"] for s in p["steps"]))
    dump = json.dumps(results["results"]).lower()
    check("nor anywhere in the results", not any(word in dump for word in ("score", "weight", "confidence", "similarity",
                                                                           '"rank')))
    stripped = Graph()
    for triple in CN_GRAPH:
        if str(triple[1]) not in (str(RDFS_TERMS.label), "http://www.w3.org/2004/02/skos/core#definition"):
            stripped.add(triple)
    reader = OntologySchemaReader(stripped, build_ontology_catalog(stripped))
    relabelled = Graph() + CN_GRAPH
    relabelled.parse(data=PREFIXES + 'ex:T2 rdfs:label "Book" . ex:M2 rdfs:label "the best shortest path" ; '
                                     'skos:definition "Person" .', format="turtle")
    other = OntologySchemaReader(relabelled, build_ontology_catalog(relabelled))
    baseline = connect(["S", "Book"], ["T", "T2", "Person"], **ONLY_R)["results"]
    check("labels and definitions change no path: removed or misleading",
          connect(["S", "Book"], ["T", "T2", "Person"], reader=reader, **ONLY_R)["results"] == baseline
          == connect(["S", "Book"], ["T", "T2", "Person"], reader=other, **ONLY_R)["results"])
    check("a misleading label connects nothing", connect(["Labelled"], ["Book"])["results"] == []
          and connect(["Labelled"], ["Person"])["results"] == [])


def discovery_authorizes_nothing_checks():
    calls = []
    original = linker.finalize_link_selection
    linker.finalize_link_selection = lambda *a, **k: calls.append(a)
    try:
        catalog_before = json.dumps({uri: CN_CATALOG[uri] for uri in CN_CATALOG})
        neighbors = run("get_neighborhood", {"entity_uris": uris("Book"), "max_depth": 3}, catalog=CN_CATALOG,
                        schema_reader=CN_READER, mentions=MENTIONS, new_evidence_id=allocator())
        paths = connect(["Book"], ["Person"], new_evidence_id=allocator())
    finally:
        linker.finalize_link_selection = original
    check("discovering a URI selects no link: finalize_link_selection is never called", calls == [])
    dump = json.dumps([neighbors, paths])
    check("a discovered URI is there as evidence", EX + "hasAuthor" in dump)
    check("and nothing makes it usable: no EntityLink, authorized term, ontology_iris or focus in the response",
          not any(word in dump for word in ("link_id", "EntityLink", "accepted_terms", "authorized", "ontology_iris",
                                            "ConstraintAuthority", "focus", "ConfiguredTerm")))
    check("nothing is written: the catalog is the same, the mentions are the same",
          catalog_before == json.dumps({uri: CN_CATALOG[uri] for uri in CN_CATALOG}))
    source = inspect.getsource(service)
    check("the service names no authorization mechanism at all",
          not any(word in source for word in ("ConstraintAuthority", "ontology_iris", "finalize_link_selection",
                                              "ConfiguredTerm", "accepted_terms")))
    check("no evidence kind that would support a link by itself: only assertions",
          {e["kind"] for e in neighbors["evidence"] + paths["evidence"]} == {"ontology_assertion"})
    check("no consumer: the Linker's forms are still the two",
          sorted(importlib.import_module("text2shacl.understanding.linking.agent")._CONTEXT_FORMS)
          == ["compare_entities", "describe_entities"])


def isolation_checks():
    code = ("import sys, text2shacl.understanding.context.service; print(sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai', 'torch', 'httpx') "
            "or m.startswith(('text2shacl.workflows', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit', 'text2shacl.workflows.full.workflow', 'text2shacl.workflows.state', "
            "'text2shacl.understanding.linking.decision'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("imports no LangGraph, LangChain, LLM client, inference, agent, state or Linker module",
          done.returncode == 0 and done.stdout.strip() == "[]")

    text2shacl_root = os.path.join(REPO, "src", "text2shacl")
    users = []
    for root, _, files in os.walk(os.path.join(REPO, "src", "text2shacl")):
        for name in files:
            if name.endswith((".py", ".json")) and not semantic_core_file(os.path.join(root, name), text2shacl_root):
                with open(os.path.join(root, name), encoding="utf-8") as handle:
                    source = handle.read()
                if "ontology_context_service" in source or "execute_context_request" in source \
                        or references_module(source, "text2shacl.understanding.context.service"):
                    users.append(os.path.relpath(os.path.join(root, name), REPO))
    check(f"no module outside the semantic core uses the service directly ({users or 'none'})", not users)


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


if __name__ == "__main__":
    sys.exit(main())
