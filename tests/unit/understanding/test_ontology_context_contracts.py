"""The result contracts of the Ontology Context operations still without an executor (6A): the validators, structural
provenance independent of recorded Evidence, citations at any depth, the direct-match and axiom-classification rules,
property chains and input coverage. Pure data: no graph is queried, no operation is executed, no model.

    python tests/unit/understanding/test_ontology_context_contracts.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib.namespace import OWL, RDFS  # noqa: E402

from text2shacl.ontology import DOMAIN_PREDICATES, RANGE_PREDICATES  # noqa: E402
from text2shacl.ontology.catalog import CHARACTERISTIC_TYPES  # noqa: E402
from text2shacl.understanding.context.contracts import (  # noqa: E402
    AXIOM_TYPES,
    CHARACTERISTIC_CLASSES,
    MATCH_PREDICATES,
    PROPERTY_STRUCTURE_FIELDS,
    UNSUPPORTED_STRUCTURE,
    RESULT_TYPES,
    RESULT_VALIDATORS,
    axiom_type_of,
    direct_match_uris,
    uri_coverage,
    validate_axiom,
    validate_connection_path,
    validate_hierarchy_edge,
    validate_neighborhood_triple,
    validate_property_match,
    validate_property_structure,
    validate_relation_check,
    validate_response,
)
from text2shacl.understanding.context.registry import default_operation_registry  # noqa: E402
from text2shacl.understanding.ontology_contracts import ContractViolation, fact_key  # noqa: E402

CHECKS = []
EX = "http://example.org/"
BOOK, ARTICLE, PERSON, AUTHOR, NAME = EX + "Book", EX + "Article", EX + "Person", EX + "author", EX + "name"
SUBCLASS, SUBPROPERTY, EQUIVALENT = str(RDFS.subClassOf), str(RDFS.subPropertyOf), str(OWL.equivalentClass)
DOMAIN, RANGE, INVERSE = str(RDFS.domain), str(RDFS.range), str(OWL.inverseOf)
DISJOINT, ONE_OF = str(OWL.disjointWith), str(OWL.oneOf)
EV = "ev:run-1:1"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def refused(validator, value, *fragments):
    """``value`` breaks the contract, with every fragment in the error."""
    try:
        validator(value)
    except ContractViolation as exc:
        return all(fragment in str(exc) for fragment in fragments)
    return False


def changed(value, **fields):
    """A copy of ``value`` with ``fields`` replaced (a None-free way to spell a broken record)."""
    return {**copy.deepcopy(value), **fields}


def without(value, field):
    return {key: item for key, item in copy.deepcopy(value).items() if key != field}


def named(uri):
    return {"expression_type": "named_entity", "uri": uri, "entity_types": ["class"]}


def union(*uris):
    return {"expression_type": "union", "operands": [named(uri) for uri in uris]}


def intersection(*uris):
    return {"expression_type": "intersection", "operands": [named(uri) for uri in uris]}


def restriction():
    return {"expression_type": "restriction", "on_property": {"uri": AUTHOR, "inverse": False},
            "restriction_type": "some_values_from", "cardinality": None, "filler": named(PERSON)}


def one_of():
    return {"expression_type": "one_of", "members": [named(EX + "red"), named(EX + "blue")]}


def datatype_restriction():
    return {"expression_type": "datatype_restriction", "on_datatype": "http://www.w3.org/2001/XMLSchema#integer",
            "facets": [{"facet": "http://www.w3.org/2001/XMLSchema#minInclusive",
                        "value": {"expression_type": "literal", "lexical_form": "1", "datatype": None,
                                  "language": None}}]}


TRUNCATED = {"expression_type": "truncated", "reason": "max_depth", "expression_id": None, "omitted_node_count": 3}


def edge(**fields):
    return {"subject": BOOK, "relation": "subclass_of", "object": named(ARTICLE), "depth": 1,
            "fact_key": fact_key(BOOK, SUBCLASS, {"uri": ARTICLE}), "evidence_id": None, **fields}


def structure(**fields):
    return {"property_uri": AUTHOR, "entity_types": ["object_property"],
            "fields_included": ["inverse_of", "characteristics", "property_chains"],
            "support_fact_keys": [fact_key(AUTHOR, INVERSE, {"uri": EX + "wrote"})], "evidence_ids": [],
            "inverse_of": [EX + "wrote"], "characteristics": [], "property_chains": [], **fields}


def declaration(predicate, expression, subject=AUTHOR):
    key = fact_key(subject, predicate, {"uri": expression["uri"]}) if expression["expression_type"] == "named_entity" \
        else None
    return {"predicate": predicate, "expression": expression, "fact_key": key}


def match(*declarations, **fields):
    items = list(declarations) or [{"criterion": "domain", "declaration": declaration(DOMAIN, named(BOOK)),
                                    "matched_uris": [BOOK]}]
    return {"property_uri": AUTHOR, "entity_types": ["object_property"],
            "matched_on": list(dict.fromkeys(item["criterion"] for item in items)), "matched_declarations": items,
            "declaration_evidence_ids": [], **fields}


def triple(**fields):
    return {"subject": AUTHOR, "predicate": RANGE, "object": {"uri": PERSON}, "direction": "outgoing", "distance": 1,
            "fact_key": fact_key(AUTHOR, RANGE, {"uri": PERSON}), "evidence_id": None, **fields}


def step(subject, predicate, obj, direction="forward", evidence_id=None):
    return {"subject": subject, "predicate": predicate, "object": obj, "direction": direction,
            "fact_key": fact_key(subject, predicate, {"uri": obj}), "evidence_id": evidence_id}


def path(evidence_id=None):
    return {"source_uri": BOOK, "target_uri": PERSON,
            "steps": [step(AUTHOR, DOMAIN, BOOK, "backward", evidence_id), step(AUTHOR, RANGE, PERSON)]}


def axiom(**fields):
    return {"subject": BOOK, "axiom_type": "restriction", "predicate": SUBCLASS, "expression": restriction(),
            "fact_key": None, "evidence_id": None, **fields}


def relation(**fields):
    return {"subject_uri": BOOK, "predicate_uri": SUBCLASS, "object": {"uri": ARTICLE}, "relation_status": "asserted",
            "evidence_scope": "asserted", "fact_key": fact_key(BOOK, SUBCLASS, {"uri": ARTICLE}), "evidence_ids": [],
            **fields}


def response(results, evidence=(), status="success"):
    return {"request_id": "Q:run-1:1", "request_type": "get_hierarchy", "status": status, "results": results,
            "evidence": list(evidence), "warnings": [], "error": None,
            "metadata": {"ontology_ref": "run-local:run-1", "truncated": False, "truncation": [], "input_coverage": [],
                         "scope_note": "asserted triples only"}}


def assertion_evidence(evidence_id=EV):
    return {"evidence_id": evidence_id, "kind": "ontology_assertion", "dedupe_key": None, "fact_key": None,
            "ontology_ref": "run-local:run-1", "produced_by": {"component": "ontology_context", "request_id": "Q"},
            "subject": AUTHOR, "predicate": DOMAIN, "object": {"uri": BOOK}}


def main():
    drift_checks()
    hierarchy_checks()
    property_structure_checks()
    incompleteness_checks()
    property_match_checks()
    neighborhood_checks()
    connection_checks()
    axiom_checks()
    relation_checks()
    provenance_checks()
    coverage_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def drift_checks():
    registry = default_operation_registry()
    check("every result type has a validator, and only those",
          set(RESULT_VALIDATORS) == set(RESULT_TYPES) == {spec.result_type for spec in registry.operations.values()})
    include = registry.operation("get_property_structure").parameters["include"]
    check("the include values of the YAML are exactly PROPERTY_STRUCTURE_FIELDS' keys",
          set(include.allowed_values) == set(PROPERTY_STRUCTURE_FIELDS))
    check("each field of PROPERTY_STRUCTURE_FIELDS is a field of PropertyStructure",
          set(PROPERTY_STRUCTURE_FIELDS.values()) <= set(RESULT_TYPES["PropertyStructure"].__annotations__))
    kinds = registry.operation("get_axioms").parameters["axiom_types"]
    check("the axiom_types of the YAML are exactly AXIOM_TYPES", set(kinds.allowed_values) == set(AXIOM_TYPES))
    check("MATCH_PREDICATES are text2shacl.ontology's domain and range predicates",
          set(MATCH_PREDICATES["domain"]) == {str(p) for p in DOMAIN_PREDICATES}
          and set(MATCH_PREDICATES["range"]) == {str(p) for p in RANGE_PREDICATES})
    check("CHARACTERISTIC_CLASSES are the catalog's characteristic types",
          {name: iri for iri, name in CHARACTERISTIC_TYPES.items()} == dict(CHARACTERISTIC_CLASSES))


def hierarchy_checks():
    check("a named edge with its key, no evidence: valid", validate_hierarchy_edge(edge()))
    check("each relation reads its own predicate", all(
        validate_hierarchy_edge(edge(relation=relation_name, fact_key=fact_key(BOOK, predicate, {"uri": ARTICLE})))
        for relation_name, predicate in (("subproperty_of", SUBPROPERTY), ("equivalent_class", EQUIVALENT),
                                         ("equivalent_property", str(OWL.equivalentProperty)))))
    check("an anonymous object is returned, structured, with no key",
          validate_hierarchy_edge(edge(object=restriction(), fact_key=None)))
    check("a truncated object is valid (the limit is explicit)",
          validate_hierarchy_edge(edge(object=TRUNCATED, fact_key=None)))
    check("an anonymous object claiming a key: refused",
          refused(validate_hierarchy_edge, edge(object=restriction()), "fact_key"))
    check("a named object without its key: refused", refused(validate_hierarchy_edge, edge(fact_key=None), "fact_key"))
    check("the key of another triple: refused",
          refused(validate_hierarchy_edge, edge(fact_key=fact_key(BOOK, EQUIVALENT, {"uri": ARTICLE})), "fact_key"))
    check("an unknown relation: refused", refused(validate_hierarchy_edge, edge(relation="part_of"), "relation"))
    check("a literal object: refused", refused(validate_hierarchy_edge, edge(
        object={"expression_type": "literal", "lexical_form": "x", "datatype": None, "language": None}, fact_key=None),
        "literal"))
    check("a malformed object expression: refused",
          refused(validate_hierarchy_edge, edge(object={"expression_type": "union", "operands": []}), "operands"))
    check("depth 0: refused", refused(validate_hierarchy_edge, edge(depth=0), "depth"))
    check("a boolean depth: refused", refused(validate_hierarchy_edge, edge(depth=True), "depth"))
    check("a non-IRI subject: refused", refused(validate_hierarchy_edge, edge(subject="Book"), "subject"))
    check("an extra field (a score): refused", refused(validate_hierarchy_edge, edge(score=1), "score"))
    check("a missing field: refused", refused(validate_hierarchy_edge, without(edge(), "depth"), "depth"))
    check("a malformed evidence id: refused", refused(validate_hierarchy_edge, edge(evidence_id="e1"), "evidence_id"))


def incompleteness_checks():
    result = {"subject_uri": BOOK}
    meta = {"ontology_ref": "snap", "truncated": False, "truncation": [], "scope_note": "note",
            "input_coverage": [{"input": BOOK, "status": "found"}]}
    warning = {"code": UNSUPPORTED_STRUCTURE, "message": "an owl:hasKey", "item": BOOK}

    def answer(status, results=(result,), warnings=(), **metadata):
        return {"request_id": "Q", "request_type": "get_axioms", "status": status, "results": list(results),
                "evidence": [], "metadata": {**meta, **metadata}, "warnings": list(warnings), "error": None}

    check("an unsupported structure makes results partial, with no truncation",
          validate_response(answer("partial", warnings=[warning])))
    check("and they are not a success", refused(validate_response, answer("success", warnings=[warning]), "success"))
    check("with no result it is empty, the warning kept", validate_response(answer("empty", (), [warning])))
    check("any other warning does not make a response partial",
          refused(validate_response, answer("partial", warnings=[{**warning, "code": "other"}]), "partial")
          and validate_response(answer("success", warnings=[{**warning, "code": "other"}])))
    check("a truncation still makes it partial", validate_response(answer(
        "partial", truncated=True, truncation=[{"dimension": "max_results", "limit": 5, "omitted": 1}])))
    check("both at once are valid and stay told apart", validate_response(answer(
        "partial", warnings=[warning], truncated=True,
        truncation=[{"dimension": "max_results", "limit": 5, "omitted": 1}])))
    check("a truncation names a limit that was reached: limit 0 refused", refused(validate_response, answer(
        "partial", truncated=True, truncation=[{"dimension": "unsupported", "limit": 0, "omitted": 1}]), "limit"))
    check("metadata.truncated follows truncation, not warnings",
          refused(validate_response, answer("partial", warnings=[warning], truncated=True), "truncated"))


def property_structure_checks():
    check("a structure with its support keys: valid", validate_property_structure(structure()))
    check("a chain of plain properties: valid", validate_property_structure(structure(property_chains=[
        [{"uri": EX + "p", "inverse": False}, {"uri": EX + "q", "inverse": False}]])))
    inverse_chain = [{"uri": EX + "p", "inverse": False}, {"uri": EX + "q", "inverse": True}]
    checked = validate_property_structure(structure(property_chains=[inverse_chain]))
    check("a chain with an inverse member: valid, kept structured",
          checked["property_chains"][0][1] == {"uri": EX + "q", "inverse": True})
    check("a chain member as an opaque string: refused",
          refused(validate_property_structure, structure(property_chains=[["owl:inverseOf ex:q", EX + "p"]]),
                  "property_chains"))
    check("a chain of one member: refused",
          refused(validate_property_structure, structure(property_chains=[inverse_chain[:1]]), "at least two"))
    check("a chain member with a non-boolean inverse: refused", refused(validate_property_structure, structure(
        property_chains=[[{"uri": EX + "p", "inverse": "no"}, inverse_chain[1]]]), "inverse"))
    check("inverse_of supported by the triple read the other way: valid", validate_property_structure(structure(
        support_fact_keys=[fact_key(EX + "wrote", INVERSE, {"uri": AUTHOR})])))
    check("a listed item without a supporting key: refused",
          refused(validate_property_structure, structure(support_fact_keys=[]), "support"))
    check("a support key of no listed fact: refused", refused(validate_property_structure, structure(
        support_fact_keys=[fact_key(AUTHOR, INVERSE, {"uri": EX + "wrote"}),
                           fact_key(AUTHOR, INVERSE, {"uri": EX + "other"})]), "support_fact_keys"))
    sub = structure(fields_included=["sub_properties"], support_fact_keys=[fact_key(EX + "x", SUBPROPERTY,
                                                                                    {"uri": AUTHOR})],
                    sub_properties=[EX + "x"])
    for field in ("inverse_of", "characteristics", "property_chains"):
        del sub[field]
    check("sub_properties read (value, subPropertyOf, property)", validate_property_structure(sub))
    check("the opposite reading does not support sub_properties",
          refused(validate_property_structure, changed(sub, support_fact_keys=[fact_key(AUTHOR, SUBPROPERTY,
                                                                                        {"uri": EX + "x"})]), "support"))
    functional = structure(fields_included=["characteristics"], support_fact_keys=[
        fact_key(AUTHOR, "http://www.w3.org/1999/02/22-rdf-syntax-ns#type", {"uri": str(OWL.FunctionalProperty)})],
        characteristics=["functional"])
    del functional["inverse_of"], functional["property_chains"]
    check("a characteristic is supported by its rdf:type triple", validate_property_structure(functional))
    check("an unknown characteristic: refused",
          refused(validate_property_structure, changed(functional, characteristics=["cyclic"]), "characteristics"))
    domain = {"property_uri": AUTHOR, "entity_types": ["undeclared"], "fields_included": ["domain"],
              "support_fact_keys": [], "evidence_ids": [],
              "domain_declarations": [declaration(DOMAIN, union(BOOK, ARTICLE))] * 2}
    check("include domain fills domain_declarations; two equal declarations are kept (one per triple)",
          validate_property_structure(domain))
    check("a field listed but absent: refused",
          refused(validate_property_structure, without(structure(), "inverse_of"), "inverse_of"))
    check("a field present but not listed: refused",
          refused(validate_property_structure, changed(domain, range_declarations=[]), "range_declarations"))
    check("an unknown include value: refused",
          refused(validate_property_structure, changed(domain, fields_included=["hierarchy"]), "fields_included"))
    check("not a property (a class): refused",
          refused(validate_property_structure, structure(entity_types=["class"]), "no property"))
    check("not a mapping: refused", refused(validate_property_structure, [], "mapping"))


def property_match_checks():
    check("a root named declaration: valid, its key the provenance", validate_property_match(match()))
    in_union = {"criterion": "domain", "declaration": declaration(DOMAIN, union(BOOK, ARTICLE)), "matched_uris": [BOOK]}
    checked = validate_property_match(match(in_union))
    check("a direct member of a root union: valid, the blank-node declaration traced whole (no key exists)",
          checked["matched_declarations"][0]["declaration"]["fact_key"] is None)
    check("an intersection member alone: refused", refused(validate_property_match, match(
        {"criterion": "domain", "declaration": declaration(DOMAIN, intersection(BOOK, ARTICLE)),
         "matched_uris": [BOOK]}), "matched_uris"))
    nested = {"expression_type": "union", "operands": [intersection(BOOK, ARTICLE), named(PERSON)]}
    check("a union member nested in an intersection does not match; its direct named member does",
          direct_match_uris(nested) == [PERSON])
    check("direct_match_uris: root, union members, nothing else",
          direct_match_uris(named(BOOK)) == [BOOK] and direct_match_uris(union(BOOK, ARTICLE)) == [BOOK, ARTICLE]
          and direct_match_uris(intersection(BOOK, ARTICLE)) == [] and direct_match_uris(restriction()) == [])
    check("a URI the declaration does not name: refused", refused(validate_property_match, match(
        {"criterion": "domain", "declaration": declaration(DOMAIN, named(BOOK)), "matched_uris": [ARTICLE]}),
        "matched_uris"))
    check("no matched URI: refused", refused(validate_property_match, match(
        {"criterion": "domain", "declaration": declaration(DOMAIN, named(BOOK)), "matched_uris": []}), "matched_uris"))
    check("a range predicate under the domain criterion: refused", refused(validate_property_match, match(
        {"criterion": "domain", "declaration": declaration(RANGE, named(BOOK)), "matched_uris": [BOOK]}), "predicate"))
    check("schema.org's domainIncludes is a domain predicate", validate_property_match(match(
        {"criterion": "domain", "declaration": declaration("http://schema.org/domainIncludes", named(BOOK)),
         "matched_uris": [BOOK]})))
    check("a declaration's key of another fact: refused", refused(validate_property_match, match(
        {"criterion": "domain", "declaration": {**declaration(DOMAIN, named(BOOK)),
                                                "fact_key": fact_key(AUTHOR, DOMAIN, {"uri": ARTICLE})},
         "matched_uris": [BOOK]}), "fact_key"))
    check("no declaration: refused", refused(validate_property_match, match(matched_declarations=[]), "at least one"))
    check("matched_on not the declarations' criteria: refused",
          refused(validate_property_match, match(matched_on=["range"]), "matched_on"))
    both = match({"criterion": "range", "declaration": declaration(RANGE, named(PERSON)), "matched_uris": [PERSON]},
                 {"criterion": "domain", "declaration": declaration(DOMAIN, named(BOOK)), "matched_uris": [BOOK]})
    check("matched_on in canonical order: domain, then range",
          refused(validate_property_match, both, "matched_on")
          and validate_property_match(changed(both, matched_on=["domain", "range"])))
    check("an unknown criterion: refused", refused(validate_property_match, match(
        {"criterion": "label", "declaration": declaration(DOMAIN, named(BOOK)), "matched_uris": [BOOK]}), "criterion"))
    check("a similarity score riding along: refused", refused(validate_property_match, match(score=0.9), "score"))
    check("not a property: refused", refused(validate_property_match, match(entity_types=["class"]), "no property"))


def neighborhood_checks():
    check("an IRI object with its key: valid", validate_neighborhood_triple(triple()))
    literal = {"lexical_form": "Ana", "datatype": None, "language": "es"}
    check("a literal object with its key: valid", validate_neighborhood_triple(triple(
        object={"literal": literal}, fact_key=fact_key(AUTHOR, RANGE, {"literal": literal}))))
    check("an expression object, no key: valid",
          validate_neighborhood_triple(triple(object={"expression": union(BOOK, ARTICLE)}, fact_key=None)))
    check("a named entity stated as an expression: refused",
          refused(validate_neighborhood_triple, triple(object={"expression": named(BOOK)}, fact_key=None), "expression"))
    check("an object in two forms: refused",
          refused(validate_neighborhood_triple, triple(object={"uri": BOOK, "literal": literal}), "object"))
    check("an empty object: refused", refused(validate_neighborhood_triple, triple(object={}), "object"))
    check("an unknown direction: refused", refused(validate_neighborhood_triple, triple(direction="up"), "direction"))
    check("distance 0: refused", refused(validate_neighborhood_triple, triple(distance=0), "distance"))
    check("the key of another fact: refused",
          refused(validate_neighborhood_triple, triple(object={"uri": BOOK}), "fact_key"))
    check("an expression with a key: refused",
          refused(validate_neighborhood_triple, triple(object={"expression": union(BOOK, ARTICLE)}), "fact_key"))
    check("a literal without its three fields: refused",
          refused(validate_neighborhood_triple, triple(object={"literal": {"lexical_form": "x"}}), "literal"))
    check("a non-IRI predicate: refused", refused(validate_neighborhood_triple, triple(predicate="range"), "predicate"))
    check("a missing key field: refused", refused(validate_neighborhood_triple, without(triple(), "fact_key"), "fact_key"))


def connection_checks():
    check("a path walking its triples, without evidence: valid", validate_connection_path(path()))
    check("a step's direction decides the walk (forward only, three steps)", validate_connection_path({
        "source_uri": BOOK, "target_uri": EX + "c",
        "steps": [step(BOOK, EX + "p", EX + "a"), step(EX + "a", EX + "p", EX + "b"),
                  step(EX + "b", EX + "p", EX + "c")]}))
    check("a cycle back to the source is a path (sources and targets may overlap)", validate_connection_path({
        "source_uri": BOOK, "target_uri": BOOK, "steps": [step(BOOK, EX + "p", EX + "a"),
                                                          step(BOOK, EX + "p", EX + "a", "backward")]}))
    check("no step: refused", refused(validate_connection_path, changed(path(), steps=[]), "at least one step"))
    broken = path()
    broken["steps"][1]["direction"] = "backward"
    check("a step that does not start where the last one ended: refused",
          refused(validate_connection_path, broken, "steps[1]", "starts at"))
    wrong_start = path()
    wrong_start["steps"][0]["direction"] = "forward"
    check("a first step that does not start at the source: refused",
          refused(validate_connection_path, wrong_start, "steps[0]"))
    check("a path ending elsewhere: refused",
          refused(validate_connection_path, changed(path(), target_uri=ARTICLE), "not at the target"))
    no_key = path()
    no_key["steps"][1]["fact_key"] = None
    check("a nested step without its key: refused", refused(validate_connection_path, no_key, "steps[1].fact_key"))
    other_key = path()
    other_key["steps"][1]["fact_key"] = fact_key(AUTHOR, DOMAIN, {"uri": PERSON})
    check("a nested step with another fact's key: refused",
          refused(validate_connection_path, other_key, "steps[1].fact_key"))
    bad_id = path()
    bad_id["steps"][1]["evidence_id"] = "e1"
    check("a nested malformed evidence id: refused",
          refused(validate_connection_path, bad_id, "steps[1].evidence_id"))
    extra = path()
    extra["steps"][0]["weight"] = 0.5
    check("a weight on a step: refused", refused(validate_connection_path, extra, "steps[0]", "weight"))
    check("a score on a path: refused", refused(validate_connection_path, changed(path(), score=1), "score"))
    anonymous = path()
    anonymous["steps"][1]["object"] = "_:b0"
    check("a blank node as a step's object: refused", refused(validate_connection_path, anonymous, "steps[1].object"))
    check("steps that are not a list: refused", refused(validate_connection_path, changed(path(), steps={}), "steps"))


def axiom_checks():
    table = [(SUBCLASS, restriction(), "restriction"), (SUBCLASS, one_of(), "one_of"),
             (SUBCLASS, union(BOOK, ARTICLE), "subclass_of_expression"),
             (SUBCLASS, intersection(BOOK, ARTICLE), "subclass_of_expression"),
             (SUBCLASS, datatype_restriction(), "subclass_of_expression"),
             (EQUIVALENT, restriction(), "restriction"), (EQUIVALENT, one_of(), "one_of"),
             (EQUIVALENT, union(BOOK, ARTICLE), "equivalent_class_expression"),
             (EQUIVALENT, datatype_restriction(), "datatype_definition"),
             (DISJOINT, named(ARTICLE), "disjoint_with"), (DISJOINT, union(BOOK, ARTICLE), "disjoint_with"),
             (ONE_OF, one_of(), "one_of")]
    check("one triple, one classification: from the predicate and the root form",
          all(axiom_type_of(predicate, expression) == kind for predicate, expression, kind in table))
    check("a named superclass or equivalent class is no axiom: a hierarchy edge",
          axiom_type_of(SUBCLASS, named(ARTICLE)) is None and axiom_type_of(EQUIVALENT, named(ARTICLE)) is None)
    check("every axiom type is reachable from the rules",
          {kind for _, _, kind in table} == set(AXIOM_TYPES))
    check("has_key is no axiom type", "has_key" not in AXIOM_TYPES)
    check("has_key as an axiom: refused", refused(validate_axiom, axiom(axiom_type="has_key"), "axiom_type"))
    check("owl:hasKey as a predicate: refused", refused(validate_axiom, axiom(
        predicate=str(OWL.hasKey), axiom_type="subclass_of_expression"), "predicate"))
    check("a classified axiom: valid", validate_axiom(axiom()))
    check("the same triple under another classification: refused",
          refused(validate_axiom, axiom(axiom_type="subclass_of_expression"), "axiom_type"))
    check("a named superclass as an axiom: refused", refused(validate_axiom, axiom(
        axiom_type="subclass_of_expression", expression=named(ARTICLE),
        fact_key=fact_key(BOOK, SUBCLASS, {"uri": ARTICLE})), "axiom_type"))
    disjoint = axiom(axiom_type="disjoint_with", predicate=DISJOINT, expression=named(ARTICLE),
                     fact_key=fact_key(BOOK, DISJOINT, {"uri": ARTICLE}))
    check("disjoint_with a named class: valid with its key", validate_axiom(disjoint))
    check("disjoint_with without its key: refused", refused(validate_axiom, changed(disjoint, fact_key=None), "fact_key"))
    check("a oneOf on a named class: valid, no key (its object is an RDF list)", validate_axiom(axiom(
        axiom_type="one_of", predicate=ONE_OF, expression=one_of())))
    check("owl:oneOf with a key: refused", refused(validate_axiom, axiom(
        axiom_type="one_of", predicate=ONE_OF, expression=one_of(), fact_key=fact_key(BOOK, ONE_OF, {"uri": EX + "l"})),
        "fact_key"))
    check("a root cut by the depth limit keeps a type of its predicate",
          validate_axiom(axiom(expression=TRUNCATED))
          and validate_axiom(axiom(expression=TRUNCATED, axiom_type="subclass_of_expression")))
    check("a cut root under a type of another predicate: refused",
          refused(validate_axiom, axiom(expression=TRUNCATED, axiom_type="disjoint_with"), "axiom_type"))
    check("a malformed expression: refused",
          refused(validate_axiom, axiom(expression={"expression_type": "blank"}), "expression_type"))
    check("an opaque string expression: refused", refused(validate_axiom, axiom(expression="B some C"), "expression"))
    check("a malformed evidence id: refused", refused(validate_axiom, axiom(evidence_id="x"), "evidence_id"))
    check("a missing predicate: refused", refused(validate_axiom, without(axiom(), "predicate"), "predicate"))


def relation_checks():
    check("asserted, with the triple's key: valid", validate_relation_check(relation()))
    literal = {"lexical_form": "5", "datatype": "http://www.w3.org/2001/XMLSchema#integer", "language": None}
    check("asserted with a literal object: valid", validate_relation_check(relation(
        object={"literal": literal}, fact_key=fact_key(BOOK, SUBCLASS, {"literal": literal}))))
    not_found = relation(relation_status="not_found", fact_key=None)
    check("not_found: valid, no key, no evidence", validate_relation_check(not_found))
    check("not_found citing evidence: refused",
          refused(validate_relation_check, changed(not_found, evidence_ids=[EV]), "not_found"))
    check("not_found with a key: refused",
          refused(validate_relation_check, changed(not_found, fact_key=relation()["fact_key"]), "fact_key"))
    check("asserted without the key: refused", refused(validate_relation_check, relation(fact_key=None), "fact_key"))
    check("the key of another triple: refused", refused(validate_relation_check, relation(object={"uri": BOOK}), "fact_key"))
    check("inferred in the asserted scope: refused", refused(validate_relation_check, relation(
        relation_status="inferred", fact_key=None), "entailed"))
    check("inferred in the entailed scope: the contract's shape (no operation can produce it)",
          validate_relation_check(relation(relation_status="inferred", evidence_scope="entailed", fact_key=None)))
    check("false is no status: refused", refused(validate_relation_check, relation(relation_status="false"),
                                                 "relation_status"))
    check("an unknown scope: refused", refused(validate_relation_check, relation(evidence_scope="closed"), "evidence_scope"))
    check("an expression object: refused", refused(validate_relation_check, relation(
        object={"expression": union(BOOK, ARTICLE)}), "object"))
    check("a missing key field: refused", refused(validate_relation_check, without(relation(), "fact_key"), "fact_key"))


def provenance_checks():
    results = [edge(), path(), triple(), axiom(), relation(), match()]
    check("record_evidence=false: results valid in a response with no Evidence at all",
          validate_response(response(results)))
    check("the fact stays traceable without Evidence: key of the triple the edge states",
          edge()["fact_key"] == fact_key(BOOK, SUBCLASS, {"uri": ARTICLE}) and edge()["evidence_id"] is None)
    check("a path's steps stay traceable without Evidence",
          all(s["fact_key"] and s["evidence_id"] is None for s in validate_connection_path(path())["steps"]))
    check("a match stays traceable without Evidence: its declaration",
          validate_property_match(match())["matched_declarations"][0]["declaration"]["fact_key"] is not None)
    check("an edge citing recorded Evidence: valid",
          validate_response(response([edge(evidence_id=EV)], [assertion_evidence()])))
    check("an edge citing Evidence not emitted: refused",
          refused(validate_response, response([edge(evidence_id=EV)]), "results[0].evidence_id", "not in"))
    check("a nested step citing recorded Evidence: valid",
          validate_response(response([path(evidence_id=EV)], [assertion_evidence()])))
    check("a nested step citing Evidence not emitted: refused",
          refused(validate_response, response([path(evidence_id=EV)]), "results[0].steps[0].evidence_id", "not in"))
    check("a nested step citing a malformed id: refused",
          refused(validate_response, response([path(evidence_id="e1")]), "steps[0].evidence_id"))
    deep = changed(match(), matched_declarations=[{"criterion": "domain", "evidence_ids": [EV]}])
    check("a citation at any depth is checked, whatever the type",
          refused(validate_response, response([deep]), "matched_declarations[0].evidence_ids", "not in"))
    check("a citation that is neither an id, a list nor null: refused",
          refused(validate_response, response([edge(evidence_id=7)]), "evidence_id"))
    check("declaration_evidence_ids citing Evidence not emitted: refused",
          refused(validate_response, response([match(declaration_evidence_ids=[EV])]), "declaration_evidence_ids"))
    check("no evidence is invented: a null citation asks for nothing",
          validate_response(response([edge(evidence_id=None)]))["evidence"] == [])


def coverage_checks():
    check("a catalog entry is found", uri_coverage(catalogued=True, in_graph=True) == "found")
    check("in the graph, not in the catalog (xsd:string, owl:Thing): not_applicable, not not_found",
          uri_coverage(catalogued=False, in_graph=True) == "not_applicable")
    check("in neither: really absent, not_found", uri_coverage(catalogued=False, in_graph=False) == "not_found")
    cover = lambda status: {**response([edge()]), "metadata": {
        **response([edge()])["metadata"], "input_coverage": [{"input": str(OWL.Thing), "status": status}]}}
    check("a not_applicable input leaves a response complete: success",
          validate_response(cover("not_applicable")))
    check("a not_found input makes success invalid: the response is partial",
          refused(validate_response, cover("not_found"), "success")
          and validate_response({**cover("not_found"), "status": "partial"}))


def isolation_checks():
    code = ("import sys, text2shacl.understanding.context.contracts; print(sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('rdflib', 'langgraph', 'langchain_core', 'openai', 'torch', 'httpx') "
            "or m.startswith(('text2shacl.workflows', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit', 'text2shacl.understanding.linking.decision'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("the contracts import no rdflib, LangGraph, LLM client, inference, agent or Linker module",
          done.returncode == 0 and done.stdout.strip() == "[]")


if __name__ == "__main__":
    sys.exit(main())
