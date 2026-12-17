"""The canonical ontology catalog (``text2shacl.ontology.catalog``): entities, annotations, types, domain/range,
expressions, limits, determinism — and that nothing outside the semantic core uses or changes because of it.

Small ontologies written in the tests; no external file, no model.

    python tests/unit/ontology/test_ontology_catalog.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import semantic_core_file
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import BNode, Graph, URIRef  # noqa: E402
from rdflib.namespace import OWL, RDF, RDFS, XSD  # noqa: E402

from text2shacl.ontology.graph_cache import SharedGraphCache  # noqa: E402
from text2shacl.ontology import ontology_entities, parse_ontology_graph  # noqa: E402
from text2shacl.ontology.catalog import (  # noqa: E402
    ANNOTATION_CATEGORIES,
    CATALOG_SCHEMA_VERSION,
    OntologyCatalog,
    build_expression,
    build_ontology_catalog,
    derived_names,
    read_rdf_list,
    ListProblem,
)
from text2shacl.understanding.ontology_contracts import ContractViolation, validate_annotation, validate_entity, validate_expression  # noqa: E402

CHECKS = []
EX = "http://example.org/"
PREFIXES = """@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix dct: <http://purl.org/dc/terms/> .
@prefix schema: <http://schema.org/> .
"""
# Two independent domain triples whose blank nodes have the same structure.
DUPLICATE_DOMAINS = """
ex:p rdfs:domain _:a .
ex:p rdfs:domain _:b .
_:a owl:unionOf (ex:A ex:B) .
_:b owl:unionOf (ex:A ex:B) .
"""
# The human example: what a reader expects to find.
HUMAN = """
ex:Book a owl:Class ; rdfs:label "Book" .
ex:Person a owl:Class ; rdfs:label "Person" .
ex:author a owl:ObjectProperty ; rdfs:label "author" ; rdfs:domain ex:Book ; rdfs:range ex:Person .
"""
ONTOLOGY = HUMAN + """
ex:Book rdfs:label "Libro"@es ; skos:altLabel "Volume"@en ; skos:definition "A written work." ;
    rdfs:comment "Bound pages." ; dct:description "A book." ; owl:versionInfo "1.2" ; rdfs:seeAlso ex:Work ;
    ex:note "curated" .
ex:note a owl:AnnotationProperty .
ex:Human a owl:Class ; rdfs:label "Person" .
ex:Untitled a owl:Class .
ex:comment a owl:AnnotationProperty ; rdfs:label "comment" .
ex:related a rdf:Property .
ex:age a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:range xsd:integer .
ex:knows a owl:ObjectProperty, owl:SymmetricProperty, owl:TransitiveProperty ; owl:deprecated true .
ex:sizeOf a owl:FunctionalProperty .
ex:p a owl:ObjectProperty ; rdfs:domain ex:A, ex:B ; schema:domainIncludes ex:C .
ex:alice a ex:Person ; ex:age 30 .
ex:bob a owl:NamedIndividual .
ex:carol a ex:Unknown .
ex:Category a owl:Class .
ex:Novel a owl:Class, ex:Category ; rdfs:subClassOf ex:Book .
ex:old a owl:Class ; owl:deprecated false .
ex:hasAuthor a owl:ObjectProperty .
ex:publicationDate a owl:DatatypeProperty .
ex:Thing2 rdfs:subClassOf ex:Book .
ex:range_holder a owl:ObjectProperty ; rdfs:range ex:Undeclared .
dct:title a owl:DatatypeProperty .
"""


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def graph(text):
    return Graph().parse(data=PREFIXES + text, format="turtle")


def values(entity, field):
    return [(a["value"], a["language"]) for a in entity[field]]


def main():
    catalog = build_ontology_catalog(graph(ONTOLOGY))
    human_checks()
    entity_checks(catalog)
    annotation_checks(catalog)
    type_checks(catalog)
    derived_checks(catalog)
    declaration_checks(catalog)
    predicate_checks()
    expression_checks()
    robustness_checks()
    determinism_checks()
    contract_checks(catalog)
    entities_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def human_checks():
    catalog = build_ontology_catalog(graph(HUMAN))
    book, person, author = catalog[EX + "Book"], catalog[EX + "Person"], catalog[EX + "author"]
    check("human example: Book, Person and author, nothing else",
          list(catalog) == [EX + "Book", EX + "Person", EX + "author"] and len(catalog) == 3)
    check("human example: Book is a class labelled 'Book'",
          book["entity_types"] == ["class"] and values(book, "labels") == [("Book", None)])
    check("human example: Person is a class labelled 'Person'",
          person["entity_types"] == ["class"] and values(person, "labels") == [("Person", None)])
    check("human example: author is an object property, domain Book, range Person (named, with fact keys)",
          author["entity_types"] == ["object_property"]
          and [d["expression"] for d in author["domain_declarations"]]
          == [{"expression_type": "named_entity", "uri": EX + "Book", "entity_types": ["class"]}]
          and [d["expression"] for d in author["range_declarations"]]
          == [{"expression_type": "named_entity", "uri": EX + "Person", "entity_types": ["class"]}]
          and all(d["fact_key"] for d in author["domain_declarations"] + author["range_declarations"]))


def entity_checks(catalog):
    check("a class without label stays in the catalog", catalog[EX + "Untitled"]["labels"] == []
          and catalog[EX + "Untitled"]["entity_types"] == ["class"])
    check("duplicate labels: both entities keep 'Person' (no label -> URI index)",
          values(catalog[EX + "Person"], "labels") == [("Person", None)]
          and values(catalog[EX + "Human"], "labels") == [("Person", None)]
          and not any(hasattr(catalog, name) for name in ("label_index", "lexical_index", "exact_lookup",
                                                          "embedding_index")))
    check("catalog API: get, [], len, iter in URI order, read-only copies",
          catalog.get(EX + "nothing") is None and list(catalog) == sorted(catalog)
          and isinstance(catalog, OntologyCatalog) and catalog.schema_version == CATALOG_SCHEMA_VERSION
          and catalog.entity_count == len(catalog))
    copy_ = catalog[EX + "Book"]
    copy_["labels"].clear()
    check("reading returns a copy: the catalog cannot be changed through it", catalog[EX + "Book"]["labels"])
    check("the catalog's own mapping is read-only",
          _raises(lambda: catalog._entities.__setitem__("x", {})) and _raises(lambda: setattr(catalog,
                                                                                               "schema_version", "x")))


def annotation_checks(catalog):
    book = catalog[EX + "Book"]
    check("labels: rdfs:label in two languages, two values (never merged)",
          values(book, "labels") == [("Book", None), ("Libro", "es")])
    check("alias: skos:altLabel with its language", values(book, "aliases") == [("Volume", "en")])
    check("definitions: skos:definition, rdfs:comment, dcterms:description",
          sorted(a["predicate"] for a in book["definitions"]) == sorted(
              p for p, c in ANNOTATION_CATEGORIES.items() if c == "definitions"))
    others = {a["predicate"]: a for a in book["annotations"]}
    check("annotations: the remaining ones (owl:versionInfo, a declared annotation property, rdfs:seeAlso)",
          set(others) == {str(OWL.versionInfo), EX + "note", str(RDFS.seeAlso)})
    check("an IRI-valued annotation is kept as an IRI (value_kind iri)",
          others[str(RDFS.seeAlso)]["value_kind"] == "iri" and others[str(RDFS.seeAlso)]["value"] == EX + "Work")
    check("a classified value is never repeated in annotations",
          not ({a["predicate"] for a in book["annotations"]} & set(ANNOTATION_CATEGORIES)))
    check("every annotation keeps predicate, value, language, datatype and a fact key",
          all(set(a) >= {"predicate", "value", "language", "datatype", "fact_key"} and a["fact_key"]
              for field in ("labels", "aliases", "definitions", "annotations") for a in book[field]))
    check("an individual's data assertion is not an annotation (ex:age 30 on alice)",
          catalog[EX + "alice"]["annotations"] == [])


def type_checks(catalog):
    types = {uri: catalog[uri]["entity_types"] for uri in catalog}
    check("annotation_property kept (never datatype_property)", types[EX + "comment"] == ["annotation_property"])
    check("rdf:Property kept as rdf_property", types[EX + "related"] == ["rdf_property"])
    check("object and datatype properties", types[EX + "author"] == ["object_property"]
          and types[EX + "age"] == ["datatype_property"])
    check("a characteristic alone declares an rdf_property (no OWL kind inferred)",
          types[EX + "sizeOf"] == ["rdf_property"])
    check("individuals: typed with a declared class, or owl:NamedIndividual",
          types[EX + "alice"] == ["individual"] and types[EX + "bob"] == ["individual"])
    check("a resource typed only with an undeclared class is not an individual; its class is undeclared",
          EX + "carol" not in catalog and types[EX + "Unknown"] == ["undeclared"])
    check("punning: class + individual, every rdf:type kept in declared_types",
          types[EX + "Novel"] == ["class", "individual"]
          and catalog[EX + "Novel"]["declared_types"] == sorted([str(OWL.Class), EX + "Category"]))
    check("undeclared: used by the schema without a declaration (subClassOf subject, range object)",
          types[EX + "Thing2"] == ["undeclared"] and types[EX + "Undeclared"] == ["undeclared"]
          and catalog[EX + "Thing2"]["declared_types"] == [])
    check("the structural vocabulary is never an entry (rdf:type, rdfs:label, owl:Class, xsd:integer)",
          not any(uri.startswith((str(RDF), str(RDFS), str(OWL), str(XSD))) for uri in catalog))
    check("a declared term of a non-structural standard vocabulary is an entity (dct:title)",
          types["http://purl.org/dc/terms/title"] == ["datatype_property"])
    check("characteristics from the declared OWL types, in a fixed order",
          catalog[EX + "knows"]["characteristics"] == ["transitive", "symmetric"]
          and catalog[EX + "age"]["characteristics"] == ["functional"])
    check("deprecated: true and false only when asserted, else None (absence is not false)",
          catalog[EX + "knows"]["deprecated"] is True and catalog[EX + "old"]["deprecated"] is False
          and catalog[EX + "Book"]["deprecated"] is None)


def derived_checks(catalog):
    names = lambda uri: [(d["value"], d["method"]) for d in catalog[uri]["derived_names"]]  # noqa: E731
    check("derived: local name only when nothing to split", names(EX + "author") == [("author", "local_name")])
    check("derived: hasAuthor -> 'has Author', publicationDate -> 'publication Date', in a fixed order",
          names(EX + "hasAuthor") == [("hasAuthor", "local_name"), ("has Author", "split_local_name")]
          and names(EX + "publicationDate") == [("publicationDate", "local_name"),
                                                ("publication Date", "split_local_name")])
    check("derived: '#' and '/' namespaces, underscores; versioned",
          [d["value"] for d in derived_names("http://example.org#Book")] == ["Book"]
          and [d["value"] for d in derived_names(EX + "range_holder")] == ["range_holder", "range holder"]
          and derived_names(EX) == [] and all(d["method_version"] == "1" for d in derived_names(EX + "hasAuthor")))
    check("derived names are never labels or aliases", catalog[EX + "hasAuthor"]["labels"] == []
          and catalog[EX + "hasAuthor"]["aliases"] == [])


def declaration_checks(catalog):
    p = catalog[EX + "p"]
    check("several domain declarations stay separate (no union invented), schema:domainIncludes too",
          [(d["predicate"], d["expression"]["uri"]) for d in p["domain_declarations"]]
          == [("http://schema.org/domainIncludes", EX + "C"), (str(RDFS.domain), EX + "A"),
              (str(RDFS.domain), EX + "B")])
    check("no domain/range: empty lists", catalog[EX + "related"]["domain_declarations"] == []
          and catalog[EX + "related"]["range_declarations"] == [])
    check("a standard datatype in a range is a named datatype expression, not an entry",
          catalog[EX + "age"]["range_declarations"][0]["expression"]
          == {"expression_type": "named_entity", "uri": str(XSD.integer), "entity_types": ["datatype"]}
          and str(XSD.integer) not in catalog)
    shared = build_ontology_catalog(graph("""
        ex:q a owl:ObjectProperty ; rdfs:range _:u . ex:r a owl:ObjectProperty ; rdfs:range _:u .
        _:u owl:unionOf (ex:A ex:B) ."""))
    union = {"expression_type": "union", "operands": [
        {"expression_type": "named_entity", "uri": EX + "A", "entity_types": ["undeclared"]},
        {"expression_type": "named_entity", "uri": EX + "B", "entity_types": ["undeclared"]}]}
    check("a blank node shared by two declarations is expanded in each, fully; its fact key is None",
          [d["expression"] for d in shared[EX + "q"]["range_declarations"]] == [union]
          and [d["expression"] for d in shared[EX + "r"]["range_declarations"]] == [union]
          and shared[EX + "q"]["range_declarations"][0]["fact_key"] is None)
    twice = build_ontology_catalog(graph("""ex:s a owl:ObjectProperty ;
        rdfs:range [ owl:unionOf (ex:A ex:B) ], [ owl:unionOf (ex:A ex:B) ] ."""))
    ranges = twice[EX + "s"]["range_declarations"]
    check("two independent RDF declarations remain two Declarations even when their expanded expressions are "
          "identical (range)", len(ranges) == 2 and ranges[0] == ranges[1] and ranges[0]["fact_key"] is None)
    domains = build_ontology_catalog(graph(DUPLICATE_DOMAINS))[EX + "p"]["domain_declarations"]
    check("two independent RDF declarations remain two Declarations even when their expanded expressions are "
          "identical (domain)", len(domains) == 2 and domains[0]["expression"] == domains[1]["expression"]
          and domains[0]["expression"]["expression_type"] == "union")
    named = build_ontology_catalog(graph("ex:p rdfs:domain ex:A . ex:p rdfs:domain ex:B ."))[EX + "p"]
    check("two named domain declarations stay two, each with its fact key",
          [d["expression"]["uri"] for d in named["domain_declarations"]] == [EX + "A", EX + "B"]
          and all(d["fact_key"] for d in named["domain_declarations"]))
    variants = []
    lines = graph(DUPLICATE_DOMAINS).serialize(format="nt").strip().splitlines()
    for seed in (1, 2, 3):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        text = re.sub(r"_:(\w+)", lambda m: f"_:d{seed}{m.group(1)}", "\n".join(shuffled))
        catalog = build_ontology_catalog(Graph().parse(data=text, format="nt"))
        variants.append(json.dumps({uri: catalog[uri] for uri in catalog}))
    check("duplicated declarations stay deterministic with other triple orders and blank-node labels",
          len(set(variants)) == 1 and json.loads(variants[0])[EX + "p"]["domain_declarations"] == domains)


def predicate_checks():
    used = build_ontology_catalog(graph("""
        ex:book1 ex:author ex:alice .
        ex:book2 ex:title "A title" .
        ex:book3 ex:mixed ex:x . ex:book4 ex:mixed "text" .
        ex:book5 ex:typedOdd "v" . ex:typedOdd a ex:SomeMetaType ."""))
    check("an undeclared predicate with an IRI object is undeclared, never object_property",
          used[EX + "author"]["entity_types"] == ["undeclared"] and used[EX + "author"]["declared_types"] == [])
    check("an undeclared predicate with a literal object is undeclared, never datatype_property",
          used[EX + "title"]["entity_types"] == ["undeclared"])
    check("a predicate used with IRIs and literals stays undeclared (no type inferred)",
          used[EX + "mixed"]["entity_types"] == ["undeclared"])
    check("an undeclared predicate keeps an unrecognized rdf:type in declared_types",
          used[EX + "typedOdd"]["entity_types"] == ["undeclared"]
          and used[EX + "typedOdd"]["declared_types"] == [EX + "SomeMetaType"])
    check("subjects and objects of data triples are not entities by that use alone",
          not ({EX + "book1", EX + "alice", EX + "x"} & set(used)))
    normal = build_ontology_catalog(graph("""
        ex:C a owl:Class ; rdfs:label "C" ; skos:prefLabel "C" ; skos:altLabel "c" ; skos:definition "d" ;
            dct:description "d" ; rdfs:comment "c" ;
            rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:q ; owl:someValuesFrom ex:C ] .
        ex:q a owl:ObjectProperty ; rdfs:domain ex:C ; rdfs:range ex:C ."""))
    check("normal use of rdf:type, rdfs:label, rdfs:domain, owl:onProperty and the SKOS / DC annotation "
          "predicates creates no spurious entry", list(normal) == [EX + "C", EX + "q"])
    declared = build_ontology_catalog(graph("skos:prefLabel a owl:AnnotationProperty . ex:D a owl:Class ; "
                                            "skos:prefLabel \"D\" ."))
    check("an annotation predicate the ontology itself declares keeps the declared behaviour",
          declared["http://www.w3.org/2004/02/skos/core#prefLabel"]["entity_types"] == ["annotation_property"]
          and values(declared[EX + "D"], "labels") == [("D", None)])


def expression_checks():
    g = graph("""
    ex:X rdfs:subClassOf [ owl:intersectionOf ( ex:Person
            [ a owl:Restriction ; owl:onProperty ex:wrote ; owl:someValuesFrom [ owl:unionOf ( ex:Book ex:Paper ) ] ] ) ] ,
        [ owl:complementOf ex:Robot ] ,
        [ owl:oneOf ( ex:red "blue" ) ] ,
        [ a owl:Restriction ; owl:onProperty ex:child ; owl:allValuesFrom ex:Person ] ,
        [ a owl:Restriction ; owl:onProperty ex:status ; owl:hasValue "active" ] ,
        [ a owl:Restriction ; owl:onProperty ex:isbn ; owl:cardinality "1"^^xsd:nonNegativeInteger ] ,
        [ a owl:Restriction ; owl:onProperty ex:child ; owl:minQualifiedCardinality "2"^^xsd:nonNegativeInteger ;
          owl:onClass ex:Person ] ,
        [ a owl:Restriction ; owl:onProperty ex:age ; owl:maxQualifiedCardinality "1"^^xsd:nonNegativeInteger ;
          owl:onDataRange xsd:integer ] ,
        [ a owl:Restriction ; owl:onProperty [ owl:inverseOf ex:wrote ] ; owl:someValuesFrom ex:Person ] ,
        [ a owl:Restriction ; owl:onProperty ex:loves ; owl:hasSelf true ] .
    ex:age rdfs:range [ a rdfs:Datatype ; owl:onDatatype xsd:integer ;
        owl:withRestrictions ( [ xsd:minInclusive 0 ] [ xsd:maxExclusive 150 ] ) ] .
    """)
    built = sorted((build_expression(g, node) for node in g.objects(URIRef(EX + "X"), RDFS.subClassOf)),
                   key=lambda e: json.dumps(e, sort_keys=True))
    by_kind = {}
    for expression in built:
        key = expression.get("restriction_type", expression["expression_type"])
        by_kind.setdefault(key, []).append(expression)
    named = lambda name, *types: {"expression_type": "named_entity", "uri": EX + name,  # noqa: E731
                                  "entity_types": list(types)}
    check("nested: intersection(Person, some wrote (union Book Paper)) — exact structure", by_kind["intersection"]
          == [{"expression_type": "intersection", "operands": [named("Person"), {
              "expression_type": "restriction", "on_property": {"uri": EX + "wrote", "inverse": False},
              "restriction_type": "some_values_from", "cardinality": None,
              "filler": {"expression_type": "union", "operands": [named("Book"), named("Paper")]}}]}])
    check("complement", by_kind["complement"] == [{"expression_type": "complement", "operand": named("Robot")}])
    check("oneOf with a named member and a literal", by_kind["one_of"] == [{"expression_type": "one_of", "members": [
        named("red"), {"expression_type": "literal", "lexical_form": "blue", "datatype": None, "language": None}]}])
    check("allValuesFrom is not someValuesFrom", by_kind["all_values_from"][0]["filler"] == named("Person")
          and by_kind["all_values_from"][0]["on_property"]["uri"] == EX + "child")
    check("hasValue with a literal", by_kind["has_value"][0]["filler"]["lexical_form"] == "active")
    exact = by_kind["exact_cardinality"][0]
    check("unqualified cardinality: count, no filler, no qualifier",
          exact["cardinality"] == 1 and exact["filler"] is None and "qualifier" not in exact)
    minimum = by_kind["min_cardinality"][0]
    check("qualified cardinality with owl:onClass: count, filler, qualifier on_class",
          minimum["cardinality"] == 2 and minimum["filler"] == named("Person") and minimum["qualifier"] == "on_class")
    maximum = by_kind["max_cardinality"][0]
    check("qualified cardinality with owl:onDataRange: qualifier on_data_range",
          maximum["qualifier"] == "on_data_range" and maximum["filler"]["uri"] == str(XSD.integer))
    inverse = [e for e in by_kind["some_values_from"] if e["on_property"]["inverse"]]
    check("an inverse property in owl:onProperty is kept as inverse = true (nothing flipped)",
          len(inverse) == 1 and inverse[0]["on_property"] == {"uri": EX + "wrote", "inverse": True})
    check("hasSelf", by_kind["has_self"][0]["filler"] is None)
    datatype = build_expression(g, g.value(URIRef(EX + "age"), RDFS.range))
    check("datatype restriction: on_datatype and facets (URI + literal), in list order", datatype == {
        "expression_type": "datatype_restriction", "on_datatype": str(XSD.integer), "facets": [
            {"facet": str(XSD.minInclusive), "value": {"expression_type": "literal", "lexical_form": "0",
                                                       "datatype": str(XSD.integer), "language": None}},
            {"facet": str(XSD.maxExclusive), "value": {"expression_type": "literal", "lexical_form": "150",
                                                       "datatype": str(XSD.integer), "language": None}}]})
    check("every built expression satisfies the contract",
          all(validate_expression(e) for e in built + [datatype]))


def robustness_checks():
    g = Graph()
    root, l1, l2 = BNode(), BNode(), BNode()
    g.add((root, OWL.unionOf, l1))
    g.add((l1, RDF.first, URIRef(EX + "A")))
    g.add((l1, RDF.rest, l2))
    g.add((l2, RDF.first, URIRef(EX + "B")))
    g.add((l2, RDF.rest, l1))
    cyclic = build_expression(g, root)
    check("an RDF list with a cycle: unsupported, named, no loop",
          cyclic["expression_type"] == "unsupported" and "cycle" in cyclic["construct"])
    check("read_rdf_list raises ListProblem on a cycle", isinstance(_raises(lambda: read_rdf_list(g, l1, 100)),
                                                                   ListProblem))
    g.add((l2, RDF.first, URIRef(EX + "C")))
    check("a malformed list (two rdf:first) is unsupported, not guessed",
          "malformed" in build_expression(g, root)["construct"])
    deep = graph("ex:X rdfs:subClassOf [ owl:complementOf [ owl:complementOf [ owl:complementOf "
                 "[ owl:complementOf ex:Y ] ] ] ] .")
    node = deep.value(URIRef(EX + "X"), RDFS.subClassOf)
    shallow = build_expression(deep, node, max_depth=2)
    check("deeper than max_depth: an explicit truncated node (never None)",
          shallow["operand"]["operand"] == {"expression_type": "truncated", "reason": "max_depth",
                                            "expression_id": None, "omitted_node_count": None})
    many = graph("ex:X rdfs:subClassOf [ owl:unionOf ( [ owl:complementOf ex:A ] [ owl:complementOf ex:B ] "
                 "[ owl:complementOf ex:C ] ) ] .")
    root_node = many.value(URIRef(EX + "X"), RDFS.subClassOf)
    budget = build_expression(many, root_node, max_nodes=3)
    check("more anonymous nodes than max_nodes: the rest is truncated (reason max_nodes)",
          [o["expression_type"] for o in budget["operands"]] == ["complement", "complement", "truncated"]
          and budget["operands"][2]["reason"] == "max_nodes" and validate_expression(budget))
    long_list = build_expression(many, root_node, max_nodes=2)
    check("an RDF list longer than max_nodes: the whole list expression is truncated",
          long_list == {"expression_type": "truncated", "reason": "max_nodes", "expression_id": None,
                        "omitted_node_count": None})
    loop = Graph()
    a, b = BNode(), BNode()
    loop.add((a, OWL.complementOf, b))
    loop.add((b, OWL.complementOf, a))
    cycle = build_expression(loop, a)
    check("a blank-node cycle: cycle_ref with a local, deterministic id",
          cycle == {"expression_type": "complement", "operand": {"expression_type": "complement", "operand": {
              "expression_type": "cycle_ref", "expression_id": "local:$"}}})
    odd = graph("ex:X rdfs:subClassOf [ a owl:Restriction ; owl:onProperties ( ex:a ex:b ) ; "
                "owl:someValuesFrom xsd:integer ] .")
    unsupported = build_expression(odd, odd.value(URIRef(EX + "X"), RDFS.subClassOf))
    check("an unsupported construct is reported, not dropped",
          unsupported["expression_type"] == "unsupported" and "owl:onProperties" in unsupported["construct"])
    check("a restriction with two kinds or a malformed count is unsupported",
          build_expression(graph("ex:X rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:p ; "
                                 "owl:minCardinality \"many\" ] ."), _first_sub(graph(
                                     "ex:X rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:p ; "
                                     "owl:minCardinality \"many\" ] ."), "X"))["expression_type"] == "unsupported")
    check("an empty ontology gives an empty catalog", len(build_ontology_catalog(Graph())) == 0)
    vocabulary = graph("owl:Class a rdfs:Class . rdfs:label a owl:AnnotationProperty . owl:Thing a owl:Class . "
                       "xsd:string a rdfs:Datatype . rdf:type rdfs:domain rdfs:Resource .")
    check("a graph of RDF/OWL vocabulary only gives an empty catalog", len(build_ontology_catalog(vocabulary)) == 0)


def determinism_checks():
    base = graph(ONTOLOGY + "ex:age rdfs:range [ owl:unionOf ( xsd:integer xsd:decimal ) ] .")
    lines = base.serialize(format="nt").strip().splitlines()
    variants = []
    for seed in (1, 2):
        shuffled = list(lines)
        random.Random(seed).shuffle(shuffled)
        # Blank-node labels renamed too: nothing may depend on them.
        text = re.sub(r"_:(\w+)", lambda m: f"_:x{seed}{m.group(1)}", "\n".join(shuffled))
        g = Graph().parse(data=text, format="nt")
        for prefix, namespace in base.namespaces():
            g.bind(prefix, namespace, override=True, replace=True)
        variants.append(g)
    dumps = [json.dumps({uri: c[uri] for uri in c}, sort_keys=False)
             for c in (build_ontology_catalog(base), *(build_ontology_catalog(v) for v in variants))]
    check("determinism: the same graph with triples in other orders and other blank-node labels gives an "
          "identical catalog", len(set(dumps)) == 1)


def contract_checks(catalog):
    check("every record satisfies the OntologyEntity contract", all(validate_entity(catalog[u]) for u in catalog))
    check("contract extension: value_kind iri needs an IRI and no language/datatype",
          isinstance(_raises(lambda: validate_annotation({"predicate": str(RDFS.seeAlso), "value": "not an iri",
                                                          "language": None, "datatype": None, "fact_key": None,
                                                          "value_kind": "iri"})), ContractViolation))
    check("contract extension: a qualifier only on a qualified cardinality",
          isinstance(_raises(lambda: validate_expression({
              "expression_type": "restriction", "on_property": {"uri": EX + "p", "inverse": False},
              "restriction_type": "some_values_from", "cardinality": None,
              "filler": {"expression_type": "named_entity", "uri": EX + "A", "entity_types": []},
              "qualifier": "on_class"})), ContractViolation))


def entities_checks():
    g = graph(ONTOLOGY)
    entities = {term["full_iri"]: term["kind"] for term in ontology_entities(g)}
    check("ontology_entities() (the run's ontology_terms) is unchanged by the catalog (still maps "
          "AnnotationProperty / rdf:Property to 'DatatypeProperty' there)",
          entities[EX + "comment"] == "DatatypeProperty" and entities[EX + "related"] == "DatatypeProperty")
    cache = SharedGraphCache()
    first = cache.get("k", lambda: parse_ontology_graph(PREFIXES + HUMAN, "o.ttl"))
    before = len(first)
    build_ontology_catalog(first)
    second = cache.get("k", lambda: None)
    check("SharedGraphCache keeps its semantics (a private copy; building a catalog changes no graph)",
          second is not first and len(second) == before and len(first) == before)
    # a STRUCTURAL guard (AST) instead of a substring search. A module "uses the catalog" when it imports it
    # (``import text2shacl.ontology.catalog``, ``from text2shacl.ontology import catalog``, ``from text2shacl.ontology.catalog import
    # …``, ``from text2shacl import ontology_catalog``, also inside functions) or names it as a module string (a dynamic
    # import). A comment or docstring mentioning the catalog is not a use (the substring search flagged those). Prompt
    # resources (.json) keep the textual rule: no prompt may name it.
    import ast
    catalog_modules = {"text2shacl.ontology.catalog", "text2shacl.ontology.catalog"}

    def uses_catalog(tree, package="text2shacl") -> bool:
        # ``package``: the dotted package of the scanned module (relative imports are resolved against it;
        # finding 1: ``from. import ontology_catalog`` / ``from.ontology_catalog import …``).
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name in catalog_modules or a.name.startswith(
                    tuple(m + "." for m in catalog_modules)) for a in node.names):
                return True
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split(".")
                    base = parts[:len(parts) - node.level + 1]
                    module = ".".join(base + ([node.module] if node.module else []))
                else:
                    module = node.module or ""
                if module in catalog_modules or module.startswith(tuple(m + "." for m in catalog_modules)):
                    return True
                if any(f"{module}.{a.name}" in catalog_modules for a in node.names):
                    return True
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in catalog_modules:
                return True
        return False

    text2shacl_root = os.path.join(REPO, "src", "text2shacl")
    sources = []
    for root, _, files in os.walk(os.path.join(REPO, "src", "text2shacl")):
        for name in files:
            # The semantic core (text2shacl/ontology_*.py) may use it; agents, system, prompts, text2shacl/ontology.py and
            # every other module may not.
            # Since 2026-12-03 the core also lives in the package src/text2shacl/ontology/ (catalog, model, reader).
            # Since 2026-12-04 also in src/text2shacl/ontology_embeddings/ (term representations and vector indexes are
            # built from the catalog; kept out of text2shacl.ontology by test_ontology_package_boundaries: numpy).
            if name.endswith((".py", ".json")) and not semantic_core_file(os.path.join(root, name), text2shacl_root) \
                    and os.path.relpath(root, os.path.join(REPO, "src", "text2shacl")) not in ("ontology",
                                                                                          "ontology/embeddings"):
                with open(os.path.join(root, name), encoding="utf-8") as handle:
                    text = handle.read()
                rel = os.path.relpath(root, os.path.join(REPO, "src"))
                package = rel.replace(os.sep, ".")  # the module's package (an __init__.py: the package itself)
                used = uses_catalog(ast.parse(text), package) if name.endswith(".py") else "ontology_catalog" in text
                if used:
                    sources.append(os.path.relpath(os.path.join(root, name), REPO))
    probes = {"import text2shacl.ontology.catalog": True, "from text2shacl.ontology.catalog import build_ontology_catalog": True,
              "from text2shacl.ontology import catalog": True, "from text2shacl.ontology import catalog as c": True,
              "def f():\n    import text2shacl.ontology.catalog as c": True,
              "importlib.import_module('text2shacl.ontology.catalog')": True,
              "# the ontology_catalog is not used here": False, '"""ontology_catalog docs"""': False,
              "from text2shacl.ontology import model": False}
    relative = {("from .ontology import catalog", "text2shacl"): True,
                ("from .ontology.catalog import build_ontology_catalog", "text2shacl"): True,
                ("from ..ontology import catalog", "text2shacl.workflows"): True,
                ("from ..ontology import catalog", "text2shacl.workflows"): True,
                ("from ...ontology.catalog import build_ontology_catalog", "text2shacl.workflows.full"): True,
                ("from .ontology import model", "text2shacl"): False, ("from .catalog import x", "text2shacl.ontology"): True}
    check("the catalog-use guard detects every import form, relative ones included, and ignores comments / prose "
          "(probe sources)",
          all(uses_catalog(ast.parse(code)) == expected for code, expected in probes.items())
          and all(uses_catalog(ast.parse(code), package) == expected for (code, package), expected in relative.items()))
    check(f"no module outside the semantic core uses the catalog ({sources or 'none'})", not sources)


def _first_sub(g, name):
    return g.value(URIRef(EX + name), RDFS.subClassOf)


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


if __name__ == "__main__":
    sys.exit(main())
