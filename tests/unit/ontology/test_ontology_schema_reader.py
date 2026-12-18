"""The schema reader (``text2shacl.ontology.schema_reader``): one-hop triples, presence, terms, expressions, RDF lists,
property chains, the default predicates — blank nodes contained, order deterministic, nothing walked.

Small ontologies written in the tests; no external file, no model.

    python tests/unit/ontology/test_ontology_schema_reader.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import inspect
import json
import logging
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import BNode, Graph, Literal, URIRef  # noqa: E402
from rdflib.namespace import OWL, RDF, RDFS, XSD  # noqa: E402

import text2shacl.ontology.schema_reader as reader_module  # noqa: E402
from text2shacl.ontology.catalog import build_expression, build_ontology_catalog, is_structural  # noqa: E402
from text2shacl.understanding.context.contracts import (  # noqa: E402
    uri_coverage,
    validate_axiom,
    validate_hierarchy_edge,
    validate_neighborhood_triple,
    validate_relation_check,
)
from text2shacl.understanding.context.registry import default_operation_registry  # noqa: E402
from text2shacl.understanding.ontology_contracts import ContractViolation, validate_declaration, validate_expression, validate_restricted_property  # noqa: E402
from text2shacl.ontology.schema_reader import (  # noqa: E402
    DEFAULT_EXPRESSION_DEPTH,
    DEFAULT_TRAVERSAL_PREDICATES,
    EXPRESSION_PREDICATES,
    MAX_EXPRESSION_DEPTH,
    RDF_LIST_PREDICATES,
    OntologySchemaReader,
)

logging.getLogger("rdflib.term").setLevel(logging.ERROR)  # the IRIs left invalid on purpose

CHECKS = []
EX = "http://example.org/"
PREFIXES = """@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix schema: <http://schema.org/> .
"""
ONTOLOGY = """
ex:Book a owl:Class ; rdfs:label "Book"@en, "Libro"@es ; rdfs:subClassOf ex:Work ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty ex:author ; owl:someValuesFrom ex:Person ] .
ex:Work a owl:Class .
ex:Person a owl:Class ; owl:disjointWith ex:Book .
ex:Mix a owl:Class ; owl:equivalentClass [ owl:unionOf ( ex:Book ex:Person ) ] ;
    rdfs:subClassOf [ owl:intersectionOf ( ex:Book ex:Work ) ] ;
    rdfs:subClassOf [ owl:complementOf ex:Person ] .
ex:Colour a owl:Class ; owl:oneOf ( ex:red ex:green ) .
ex:red a ex:Colour .
ex:green a ex:Colour .
ex:Nowhere a owl:Class ; owl:oneOf () .
ex:author a owl:ObjectProperty, owl:FunctionalProperty, owl:TransitiveProperty ;
    rdfs:domain ex:Book ; rdfs:range ex:Person ; rdfs:subPropertyOf ex:creator ;
    owl:inverseOf ex:wrote ; owl:equivalentProperty ex:writer ; owl:propertyDisjointWith ex:editor .
ex:multi a owl:ObjectProperty ; rdfs:domain [ owl:unionOf ( ex:Book ex:Work ) ], ex:Person ; schema:rangeIncludes ex:Work .
ex:age a owl:DatatypeProperty ; rdfs:range [ a rdfs:Datatype ; owl:onDatatype xsd:integer ;
    owl:withRestrictions ( [ xsd:minInclusive 0 ] ) ] .
ex:book1 a ex:Book ; ex:year 1999 ; ex:title "Dune"@en ; ex:code "x1"^^xsd:token ; ex:seeAlso "http://example.org/LiteralOnly" .
ex:grand owl:propertyChainAxiom ( ex:parent ex:parent ) .
ex:uncle owl:propertyChainAxiom ( ex:parent [ owl:inverseOf ex:child ] ex:brother ) .
ex:dup owl:propertyChainAxiom ( ex:a ex:b ), ( ex:a ex:b ) .
ex:several owl:propertyChainAxiom ( ex:z ex:y ), ( ex:m ex:n ), ( ex:b ex:a ), ( ex:x ex:w ), ( ex:c ex:d ) .
ex:short owl:propertyChainAxiom ( ex:only ) .
ex:empty owl:propertyChainAxiom () .
ex:oddMember owl:propertyChainAxiom ( ex:a [ owl:unionOf ( ex:b ex:c ) ] ) .
ex:literalMember owl:propertyChainAxiom ( ex:a "text" ) .
ex:notAList owl:propertyChainAxiom ex:thing .
"""


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def graph(text):
    return Graph().parse(data=PREFIXES + text, format="turtle")


def reader_of(g):
    return OntologySchemaReader(g, build_ontology_catalog(g))


READER = reader_of(graph(ONTOLOGY))


def objects(read):
    return [triple.term.object for triple in read.triples]


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


def main():
    triple_checks()
    presence_checks()
    term_checks()
    expression_checks()
    depth_checks()
    list_checks()
    one_of_checks()
    chain_checks()
    structure_checks()
    blank_node_checks()
    predicate_checks()
    order_checks()
    bound_checks()
    contract_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def triple_checks():
    out = READER.outgoing(EX + "Book", predicates=[str(RDFS.subClassOf)])
    check("outgoing: the subject's triples of that predicate, IRI object before anonymous",
          [next(iter(o)) for o in objects(out)] == ["uri", "expression"] and objects(out)[0] == {"uri": EX + "Work"})
    check("outgoing with no filter reads every predicate",
          {str(RDF.type), str(RDFS.label), str(RDFS.subClassOf)} == {t.predicate for t in READER.outgoing(EX + "Book").triples})
    into = READER.incoming(EX + "Person", predicates=[str(RDFS.range)])
    check("incoming: the triples whose object is the URI, stated as written",
          [(t.subject, t.predicate) for t in into.triples] == [(EX + "author", str(RDFS.range))])
    exact = READER.triples(subject=EX + "author", predicates=[str(RDFS.domain)], object={"uri": EX + "Book"})
    check("subject + predicate + object: the one triple", len(exact.triples) == 1 and exact.total == 1)
    check("a triple that is not asserted: nothing, no error",
          READER.triples(subject=EX + "Book", predicates=[str(RDFS.domain)], object={"uri": EX + "Person"}).triples == ())
    check("an absent URI: nothing, no error",
          READER.outgoing(EX + "Absent").triples == () and READER.incoming(EX + "Absent").triples == ())
    both = READER.outgoing(EX + "author", predicates=[str(RDFS.range), str(RDFS.domain), str(RDFS.domain)])
    check("several predicates: each once, whatever the order given", [t.predicate for t in both.triples]
          == [str(RDFS.domain), str(RDFS.range)])
    literal = READER.triples(subject=EX + "book1", object={"literal": {"lexical_form": "Dune", "language": "en"}})
    check("a literal object can be asked for", [t.predicate for t in literal.triples] == [EX + "title"])
    check("the same text in another language is another term",
          READER.triples(subject=EX + "book1", object={"literal": {"lexical_form": "Dune", "language": "es"}}).triples == ())
    check("a literal is not matched as a URI of the same text",
          READER.triples(subject=EX + "book1", object={"uri": EX + "LiteralOnly"}).triples == ())


def presence_checks():
    check("presence as subject only", READER.uri_positions(EX + "uncle") == ("subject",))
    check("presence as predicate only", READER.uri_positions(EX + "year") == ("predicate",))
    check("presence as object only", READER.uri_positions(EX + "writer") == ("object",))
    check("presence in several positions", READER.uri_positions(EX + "Book") == ("subject", "object"))
    check("a structural term is present as object, never catalogued",
          READER.contains_uri(str(OWL.Class)) and str(OWL.Class) not in READER.catalog)
    check("a member of an RDF list is present", READER.contains_uri(EX + "parent"))
    check("absent: no position", READER.uri_positions(EX + "Absent") == () and not READER.contains_uri(EX + "Absent"))
    check("a literal's lexical form is not the URI", not READER.contains_uri(EX + "LiteralOnly"))
    check("a literal's datatype is not a term of a triple", not READER.contains_uri(str(XSD.token)))
    check("a blank-node identifier is not a URI: refused",
          isinstance(_raises(lambda: READER.uri_positions("_:b1")), ContractViolation))
    check("a text that is not an IRI is refused", isinstance(_raises(lambda: READER.contains_uri("Book")), ContractViolation))
    check("uri_coverage reads it: catalogued found, in the graph not_applicable, else not_found",
          [uri_coverage(catalogued=u in READER.catalog, in_graph=READER.contains_uri(u))
           for u in (EX + "Book", str(OWL.Class), EX + "Absent")] == ["found", "not_applicable", "not_found"])


def term_checks():
    read = READER.read_term(URIRef(EX + "Book"))
    check("a named IRI: uri, entity types from the catalog", read.object == {"uri": EX + "Book"}
          and read.expression["entity_types"] == ["class"] and read.complete and read.omitted_nodes == 0)
    check("a structural IRI not in the catalog keeps the standard datatype hint",
          READER.read_term(XSD.integer).expression["entity_types"] == ["datatype"])
    plain = READER.read_term(Literal("x"))
    check("a plain literal", plain.object == {"literal": {"lexical_form": "x", "datatype": None, "language": None}})
    typed = READER.read_term(Literal("1", datatype=XSD.integer))
    check("a literal keeps its datatype", typed.object["literal"]["datatype"] == str(XSD.integer))
    tagged = READER.read_term(Literal("x", lang="en"))
    check("a literal keeps its language tag",
          tagged.object["literal"]["language"] == "en" and tagged.object["literal"]["datatype"] is None)
    year = READER.outgoing(EX + "book1", predicates=[EX + "year"]).triples[0]
    check("a literal object has its fact key", year.fact_key and year.fact_key.startswith("fk:"))
    check("not an RDF term: refused", isinstance(_raises(lambda: READER.read_term(EX + "Book")), TypeError))
    weird = reader_of(Graph())
    bad = weird.read_term(URIRef("not an iri"))
    check("a URIRef no contract can state is an explicit unsupported node",
          bad.expression["expression_type"] == "unsupported" and bad.gaps == {"unsupported": 1})
    g = graph("ex:A ex:p ex:B .")
    g.add((URIRef(EX + "A"), URIRef(EX + "q"), URIRef("bad iri")))
    g.add((URIRef("bad subject"), URIRef(EX + "q"), URIRef(EX + "B")))
    r = OntologySchemaReader(g, build_ontology_catalog(graph("ex:A ex:p ex:B .")))
    held = r.outgoing(EX + "A", predicates=[EX + "q"]).triples[0]
    check("such an object: no fact key, no crash", held.fact_key is None and "expression" in held.term.object)
    check("such a subject: left out and counted",
          r.incoming(EX + "B", predicates=[EX + "q"]).omitted == {"invalid_iri": 1})


def expression_checks():
    subclass = READER.outgoing(EX + "Mix", predicates=[str(RDFS.subClassOf)]).triples
    kinds = sorted(t.term.expression["expression_type"] for t in subclass)
    check("complementOf and intersectionOf blank nodes become expressions", kinds == ["complement", "intersection"])
    union = READER.outgoing(EX + "Mix", predicates=[str(OWL.equivalentClass)]).triples[0]
    check("unionOf: operands in list order", union.term.expression["expression_type"] == "union"
          and [o["uri"] for o in union.term.expression["operands"]] == [EX + "Book", EX + "Person"])
    check("an anonymous object: no fact key", union.fact_key is None)
    restriction = READER.outgoing(EX + "Book", predicates=[str(RDFS.subClassOf)]).triples[1].term.expression
    check("a restriction", restriction["expression_type"] == "restriction"
          and restriction["on_property"] == {"uri": EX + "author", "inverse": False}
          and restriction["filler"]["uri"] == EX + "Person")
    datatype = READER.declarations(EX + "age", "range")[0].term.expression
    check("a datatype restriction", datatype["expression_type"] == "datatype_restriction"
          and datatype["facets"][0]["facet"] == str(XSD.minInclusive))
    g = graph("ex:X rdfs:subClassOf [ owl:complementOf _:self ] . _:self owl:complementOf _:self .")
    cycle = reader_of(g).outgoing(EX + "X", predicates=[str(RDFS.subClassOf)]).triples[0].term
    check("a cycle in an expression: a cycle_ref naming a local path, reported",
          cycle.gaps.get("cycle_ref") == 1 and "local:$" in json.dumps(cycle.whole) and not cycle.complete)


def nested(levels):
    text = "ex:X rdfs:subClassOf " + "[ owl:complementOf " * levels + "ex:Y" + " ]" * levels + " ."
    return reader_of(graph(text))


def depth_checks():
    deep = nested(6)
    read = lambda limit: deep.outgoing(EX + "X", max_expression_depth=limit).triples[0].term  # noqa: E731
    term = read(2)
    check("an expression past the depth is cut with an explicit truncated node",
          term.expression["operand"]["expression_type"] == "truncated" and term.gaps == {"truncated": 1})
    check("omitted_nodes counts what the cut left out", term.omitted_nodes == 6)
    check("whole stays uncut, for what must be decided first", term.whole["operand"]["expression_type"] == "complement")
    check("the deepest depth shows all of it", read(MAX_EXPRESSION_DEPTH).complete)
    one = read(1)
    check("depth 1: an anonymous root with sub-expressions is itself cut",
          one.expression["expression_type"] == "truncated" and one.whole["expression_type"] == "complement")
    check("the default is the registry's", read(DEFAULT_EXPRESSION_DEPTH).omitted_nodes == 4)
    check("a named object is never cut", READER.read_term(URIRef(EX + "Book"), max_expression_depth=1).complete)
    too_deep = nested(12).outgoing(EX + "X", max_expression_depth=8).triples[0].term
    check("recursion is bounded: past the limit of the build, a truncated node",
          too_deep.gaps == {"truncated": 1})
    for bad in (0, 9, True, "4"):
        check(f"max_expression_depth {bad!r} refused", isinstance(_raises(lambda: READER.read_term(
            URIRef(EX + "Book"), max_expression_depth=bad)), ValueError))
    many = "ex:X rdfs:subClassOf [ owl:unionOf ( " + " ".join("[ owl:complementOf ex:Y ]" for _ in range(300)) + " ) ] ."
    budget = reader_of(graph(many)).outgoing(EX + "X", max_expression_depth=8).triples[0].term
    check("a node budget is explicit too", budget.gaps.get("truncated", 0) > 0)
    registry = default_operation_registry()
    declared = [spec.parameters["max_expression_depth"] for spec in registry.operations.values()
                if "max_expression_depth" in spec.parameters]
    check("the depth bounds are the registry's, in every operation that has one",
          len(declared) >= 3 and all((p.default, p.minimum, p.maximum) == (DEFAULT_EXPRESSION_DEPTH, 1, MAX_EXPRESSION_DEPTH)
                                     for p in declared))


LISTS = """
ex:good ex:items ( ex:A "two" [ owl:complementOf ex:B ] ) .
ex:nil ex:items () .
ex:twice ex:items ( ex:B ), ( ex:A ) .
ex:mal ex:items _:m . _:m rdf:first ex:A .
ex:mal2 ex:items _:n . _:n rdf:first ex:A, ex:B ; rdf:rest () .
ex:notlist ex:items ex:A .
ex:lit ex:items "text" .
ex:cyc ex:items _:c1 . _:c1 rdf:first ex:A ; rdf:rest _:c2 . _:c2 rdf:first ex:B ; rdf:rest _:c1 .
ex:long ex:items ( ex:A ex:B ex:C ) .
"""


def list_checks():
    r = reader_of(graph(LISTS))
    read = lambda name, **k: r.read_lists(EX + name, EX + "items", **k)  # noqa: E731
    good = read("good")[0]
    check("a valid list: members in order, structured", good.problem is None and [next(iter(m.object)) for m in good.members]
          == ["uri", "literal", "expression"])
    check("an empty list: no member, no problem", read("nil")[0].members == () and read("nil")[0].problem is None)
    check("two lists: one read each, in order of their contents",
          [read_.members[0].object["uri"] for read_ in read("twice")] == [EX + "A", EX + "B"])
    check("a list with no rdf:rest is malformed", read("mal")[0].problem == "malformed")
    check("a list with two rdf:first is malformed", read("mal2")[0].problem == "malformed")
    check("an IRI that is no list is malformed", read("notlist")[0].problem == "malformed")
    check("a literal is no list", read("lit")[0].problem == "malformed")
    cyclic = read("cyc")[0]
    check("a cyclic list: reported, no partial list, no endless loop", cyclic.problem == "cycle" and cyclic.members == ())
    check("past max_items: too_long", read("long", max_items=2)[0].problem == "too_long")
    check("at max_items: read", read("long", max_items=3)[0].problem is None)
    check("no triple: no list", read("Absent") == ())
    check("max_items must be positive", isinstance(_raises(lambda: read("long", max_items=0)), ValueError))
    shown = json.dumps([[m.whole for m in read_.members] for read_ in r.read_lists(EX + "good", EX + "items")])
    check("rdf:first and rdf:rest do not show in what a list gives", "22-rdf-syntax-ns#first" not in shown
          and "22-rdf-syntax-ns#rest" not in shown)
    head = r.outgoing(EX + "nil", predicates=[EX + "items"]).triples[0].term
    check("an unread empty list is the object rdf:nil, as asserted", head.object == {"uri": str(RDF.nil)})
    cell = r.outgoing(EX + "good", predicates=[EX + "items"]).triples[0].term
    check("a list head read as a term: an explicit unsupported, no identifier",
          cell.expression["expression_type"] == "unsupported" and cell.gaps == {"unsupported": 1})


def one_of_checks():
    colour = READER.outgoing(EX + "Colour", predicates=[str(OWL.oneOf)]).triples
    expression = colour[0].term.expression
    check("a named class's owl:oneOf: the enumeration, ready for an Axiom", len(colour) == 1
          and expression["expression_type"] == "one_of" and [m["uri"] for m in expression["members"]] == [EX + "red", EX + "green"])
    check("its fact key is None: the object is a list", colour[0].fact_key is None)
    check("the axiom validator accepts it", validate_axiom({
        "subject": EX + "Colour", "axiom_type": "one_of", "predicate": str(OWL.oneOf), "expression": expression,
        "fact_key": colour[0].fact_key, "evidence_id": None}))
    check("members carry their entity types", expression["members"][0]["entity_types"] == ["individual"])
    empty = READER.outgoing(EX + "Nowhere", predicates=[str(OWL.oneOf)]).triples[0]
    check("an empty owl:oneOf: explicit unsupported, named as such",
          empty.term.expression["expression_type"] == "unsupported" and empty.fact_key is None
          and "named node" in empty.term.expression["construct"] and "no member" in empty.term.expression["construct"])
    g = graph("ex:C owl:oneOf ( [ owl:complementOf ex:B ] ) . ex:D owl:oneOf ( ex:A ), ( ex:B ) . ex:U owl:unionOf ( ex:A ex:B ) .")
    r = reader_of(g)
    check("an anonymous member: unsupported",
          r.outgoing(EX + "C", predicates=[str(OWL.oneOf)]).triples[0].term.gaps == {"unsupported": 1})
    check("two owl:oneOf: two axioms, one per triple", [t.term.expression["members"][0]["uri"]
                                                        for t in r.outgoing(EX + "D", predicates=[str(OWL.oneOf)]).triples]
          == [EX + "A", EX + "B"])
    check("a named class's owl:unionOf is read as well",
          r.outgoing(EX + "U", predicates=[str(OWL.unionOf)]).triples[0].term.expression["expression_type"] == "union")
    bnode = graph("ex:X rdfs:subClassOf [ owl:oneOf ( ex:A ex:B ) ] .")
    anon = reader_of(bnode).outgoing(EX + "X", predicates=[str(RDFS.subClassOf)]).triples[0].term
    check("an anonymous owl:oneOf is an expression as ever", anon.expression["expression_type"] == "one_of")


def chain_checks():
    plain = READER.property_chains(EX + "grand")
    check("a normal chain", plain.chains == ([{"uri": EX + "parent", "inverse": False}] * 2,) and plain.problems == ())
    check("a member may repeat: a chain is a sequence", len(plain.chains[0]) == 2)
    uncle = READER.property_chains(EX + "uncle")
    check("an inverse member, written as a blank node: inverse true, in place", uncle.chains[0] == [
        {"uri": EX + "parent", "inverse": False}, {"uri": EX + "child", "inverse": True},
        {"uri": EX + "brother", "inverse": False}])
    check("every member fits the contract",
          all(validate_restricted_property(m) for chain in uncle.chains for m in chain))
    check("the same chain twice: once", len(READER.property_chains(EX + "dup").chains) == 1)
    several = READER.property_chains(EX + "several").chains
    check("several chains: each in its own order, the chains in order of their contents",
          len(several) == 5 and several[0][0]["uri"] == EX + "b" and several == tuple(sorted(several, key=json.dumps)))
    for name, problem in (("short", "too_short"), ("empty", "too_short"), ("oddMember", "unsupported_member"),
                          ("literalMember", "unsupported_member"), ("notAList", "malformed")):
        read = READER.property_chains(EX + name)
        check(f"{name}: {problem}, and no partial chain", read.chains == () and read.problems == (problem,))
    g = graph("ex:p owl:propertyChainAxiom _:c1 . _:c1 rdf:first ex:a ; rdf:rest _:c2 . _:c2 rdf:first ex:b ; rdf:rest _:c1 ."
              "ex:q owl:propertyChainAxiom ( ex:a [ owl:inverseOf ex:b ; owl:inverseOf ex:c ] ) ."
              "ex:r owl:propertyChainAxiom ( ex:a [ owl:inverseOf ex:b ; rdfs:label \"x\" ] ) ."
              "ex:s owl:propertyChainAxiom ( ex:a ex:b ), ( ex:c ) .")
    r = reader_of(g)
    check("a cyclic chain: cycle", r.property_chains(EX + "p").problems == ("cycle",))
    check("two inverses on a member: unsupported", r.property_chains(EX + "q").problems == ("unsupported_member",))
    check("an inverse with more on it: unsupported", r.property_chains(EX + "r").problems == ("unsupported_member",))
    both = r.property_chains(EX + "s")
    check("a good chain and a bad one: each reported", len(both.chains) == 1 and both.problems == ("too_short",))
    check("past max_items: too_long", READER.property_chains(EX + "uncle", max_items=2).problems == ("too_long",))
    check("no chain: nothing", READER.property_chains(EX + "Absent").chains == ())


def structure_checks():
    catalog = READER.catalog
    for uri in (EX + "multi", EX + "author", EX + "age"):
        for kind, field in (("domain", "domain_declarations"), ("range", "range_declarations")):
            read = [t.declaration() for t in READER.declarations(uri, kind, max_expression_depth=8)]
            check(f"declarations({uri.rsplit('/', 1)[1]}, {kind}) equal the catalog's, in its order",
                  read == catalog[uri][field])
    check("each is a Declaration", all(validate_declaration(t.declaration()) for t in READER.declarations(EX + "multi", "domain")))
    check("schema.org's rangeIncludes is a range declaration",
          [t.predicate for t in READER.declarations(EX + "multi", "range")] == ["http://schema.org/rangeIncludes"])
    check("another kind is refused", isinstance(_raises(lambda: READER.declarations(EX + "multi", "other")), ValueError))
    mixed = reader_of(graph("ex:p rdfs:domain ex:Z, ex:B ; rdfs:domain [ owl:unionOf (ex:Y ex:Z) ] . ex:Z a owl:Class ."))
    check("the catalog's order holds when type hints differ from URI order",
          [t.declaration() for t in mixed.declarations(EX + "p", "domain", max_expression_depth=8)]
          == mixed.catalog[EX + "p"]["domain_declarations"])
    twins = reader_of(graph("ex:p rdfs:domain _:a, _:b . _:a owl:unionOf (ex:A ex:B) . _:b owl:unionOf (ex:A ex:B) ."))
    check("two triples that look alike stay two", len(twins.declarations(EX + "p", "domain")) == 2)
    found = READER.characteristics(EX + "author")
    check("characteristics: in the contract's order", [c["characteristic"] for c in found] == ["functional", "transitive"])
    typed = READER.outgoing(EX + "author", predicates=[str(RDF.type)]).triples
    check("their keys are the rdf:type triples'", {c["fact_key"] for c in found} <= {t.fact_key for t in typed})
    check("none: empty", READER.characteristics(EX + "Book") == [])
    for predicate, uri in ((RDFS.subPropertyOf, "creator"), (OWL.inverseOf, "wrote"), (OWL.equivalentProperty, "writer"),
                           (OWL.propertyDisjointWith, "editor")):
        check(f"{predicate.rsplit('#', 1)[1]} reads as a triple with its key", [
            (o, t.fact_key is not None) for t in READER.outgoing(EX + "author", predicates=[str(predicate)]).triples
            for o in [t.term.object]] == [({"uri": EX + uri}, True)])
    check("disjointWith reads as a triple", objects(READER.outgoing(EX + "Person", predicates=[str(OWL.disjointWith)]))
          == [{"uri": EX + "Book"}])
    check("equivalentClass reads as a triple", len(READER.outgoing(EX + "Mix", predicates=[str(OWL.equivalentClass)]).triples) == 1)


def _secret_graph():
    g = Graph()
    x, y, secret, unknown, list_head = URIRef(EX + "X"), URIRef(EX + "Y"), BNode("SECRETBNODE"), BNode("SECRETODD"), BNode("SECRETLIST")
    g.add((x, RDFS.subClassOf, secret))
    g.add((secret, OWL.complementOf, y))
    g.add((x, RDFS.subClassOf, unknown))
    g.add((unknown, URIRef(EX + "whatever"), y))
    g.add((x, URIRef(EX + "items"), list_head))
    g.add((list_head, RDF.first, y))
    g.add((list_head, RDF.rest, RDF.nil))
    g.add((BNode("SECRETSUBJECT"), RDFS.subClassOf, y))
    return g


def blank_node_checks():
    r = reader_of(_secret_graph())
    out = r.outgoing(EX + "X", predicates=[str(RDFS.subClassOf)]).triples
    kinds = sorted(t.term.expression["expression_type"] for t in out)
    check("a blank node of a known form is an expression; of no known form, unsupported",
          kinds == ["complement", "unsupported"])
    odd = next(t.term for t in out if t.term.expression["expression_type"] == "unsupported")
    check("the signal is explicit", odd.gaps == {"unsupported": 1} and not odd.complete)
    check("unsupported names what it found, not the node", odd.expression["construct"].startswith("blank node (")
          and odd.expression["expression_id"] is None)
    into = r.incoming(EX + "Y")
    check("an anonymous subject is not exposed: left out and counted",
          into.triples == () and into.omitted == {"anonymous_subject": 3, "rdf_list_encoding": 1})
    check("a triple with a named subject still shows", r.outgoing(EX + "X").total == 3)
    def dump(value):
        return json.dumps(value, default=lambda item: repr(item))
    reads = [r.outgoing(EX + "X"), r.incoming(EX + "Y"), r.read_lists(EX + "X", EX + "items"), r.property_chains(EX + "X"),
             r.declarations(EX + "X", "domain"), r.characteristics(EX + "X"), r.read_term(BNode("SECRETBNODE"))]
    text = dump(reads) + repr(reads)
    check("no identifier of a blank node reaches any result", "SECRET" not in text and "_:" not in text)
    check("nor does rdflib's type", "BNode" not in text)
    check("a blank node cannot be asked for as a subject",
          isinstance(_raises(lambda: r.outgoing("_:SECRETBNODE")), ContractViolation))
    check("nor as an object", isinstance(_raises(lambda: r.triples(object={"uri": "_:SECRETBNODE"})), ContractViolation))
    check("nor raw", isinstance(_raises(lambda: r.triples(subject=BNode("SECRETBNODE"))), ContractViolation))
    check("every expression read validates", all(validate_expression(t.term.whole) for t in r.outgoing(EX + "X").triples))
    a = reader_of(graph("ex:X rdfs:subClassOf [ owl:complementOf ex:Y ] .")).outgoing(EX + "X").triples
    b = reader_of(graph("ex:X rdfs:subClassOf [ owl:complementOf ex:Y ] .")).outgoing(EX + "X").triples
    check("the same structure under other blank nodes reads the same",
          [t.term.object for t in a] == [t.term.object for t in b])


def predicate_checks():
    defaults, internal = set(DEFAULT_TRAVERSAL_PREDICATES), set(RDF_LIST_PREDICATES) | set(EXPRESSION_PREDICATES)
    check("the default set: exactly the general RDF, RDFS and OWL relations", defaults == {str(p) for p in (
        RDF.type, RDFS.subClassOf, RDFS.subPropertyOf, RDFS.domain, RDFS.range, OWL.equivalentClass,
        OWL.equivalentProperty, OWL.inverseOf, OWL.disjointWith, OWL.propertyDisjointWith)})
    check("nothing of a domain or a dataset: every default is structural vocabulary",
          all(is_structural(p) for p in defaults))
    check("traversable and decoding predicates are disjoint", not defaults & internal)
    check("rdf:first and rdf:rest are not traversable",
          str(RDF.first) not in defaults and str(RDF.rest) not in defaults)
    check("a property chain's predicate is not traversable: its object is a list",
          str(OWL.propertyChainAxiom) not in defaults)
    check("a list member reached from the list is not a triple of a consumer",
          all(t.predicate not in RDF_LIST_PREDICATES for t in READER.incoming(EX + "parent").triples)
          and READER.incoming(EX + "parent").omitted.get("rdf_list_encoding", 0) >= 1)
    g = graph("ex:cell rdf:first ex:A ; rdf:rest () ; ex:p ex:B .")
    named = reader_of(g).outgoing(EX + "cell")
    check("even with a named list cell, rdf:first and rdf:rest stay hidden",
          [t.predicate for t in named.triples] == [EX + "p"] and named.omitted == {"rdf_list_encoding": 2})
    check("nor can a filter ask for them", reader_of(g).outgoing(
        EX + "cell", predicates=RDF_LIST_PREDICATES).triples == ())
    walked = READER.outgoing(EX + "Book", predicates=DEFAULT_TRAVERSAL_PREDICATES).triples
    check("the default set read on an entity", {t.predicate for t in walked} == {str(RDF.type), str(RDFS.subClassOf)})


def order_checks():
    expected = None
    stable = True
    text = PREFIXES + ONTOLOGY
    for seed in range(20):
        random.seed(seed)
        g = Graph().parse(data=text, format="turtle")
        shuffled = Graph()
        triples = list(g)
        random.shuffle(triples)
        for triple in triples:
            shuffled.add(triple)
        r = reader_of(shuffled)
        seen = [
            [(t.subject, t.predicate, t.term.object, t.fact_key) for t in r.outgoing(EX + "Book").triples],
            [(t.subject, t.predicate, t.term.object) for t in r.incoming(EX + "Book").triples],
            [t.declaration() for t in r.declarations(EX + "multi", "domain")],
            r.property_chains(EX + "uncle").chains,
            r.property_chains(EX + "several").chains,
            r.characteristics(EX + "author"),
            [t.term.object for t in r.triples(predicates=[str(RDFS.subClassOf)], limit=50).triples],
        ]
        stable = stable and (expected is None or seen == expected)
        expected = seen
    check("whatever the insertion order (shuffled 20 times): the same results, in the same order", stable)
    book = [t.predicate for t in READER.outgoing(EX + "Book").triples]
    check("triples: by predicate", book == sorted(book))
    labels = [t.term.object["literal"]["language"] for t in READER.outgoing(EX + "Book", predicates=[str(RDFS.label)]).triples]
    check("within a predicate: by canonical term", labels == ["en", "es"])
    forms = [next(iter(t.term.object)) for t in reader_of(graph(
        'ex:A ex:p [ owl:complementOf ex:B ], "b", ex:C .')).outgoing(EX + "A").triples]
    check("IRI objects, then literals, then anonymous", forms == ["uri", "literal", "expression"])
    named = [t.term.object["uri"] for t in reader_of(graph("ex:A ex:p ex:Z, ex:B . ex:Z a owl:Class .")).outgoing(EX + "A").triples]
    check("IRI objects by URI, not by their type hint", named == [EX + "B", EX + "Z"])
    subjects = [t.subject for t in READER.incoming(str(OWL.Class), predicates=[str(RDF.type)]).triples]
    check("incoming: by subject", subjects == sorted(subjects))
    check("expression order ignores blank-node ids: the catalog's, too", [
        t.declaration()["expression"] for t in READER.declarations(EX + "multi", "domain", max_expression_depth=8)]
        == [d["expression"] for d in READER.catalog[EX + "multi"]["domain_declarations"]])
    twice = [READER.outgoing(EX + "Book").triples, READER.outgoing(EX + "Book").triples]
    check("stateless: nothing kept between calls; each read its own value",
          twice[0] == twice[1] and twice[0][0].term.object is not twice[1][0].term.object)
    check("no cache or state on the reader", set(vars(READER)) == {"graph", "catalog"})


def bound_checks():
    check("no pattern at all: refused", isinstance(_raises(lambda: READER.triples()), ValueError))
    check("a scan of a predicate without a limit: refused",
          isinstance(_raises(lambda: READER.triples(predicates=[str(RDF.type)])), ValueError))
    cut = READER.triples(predicates=[str(RDF.type)], limit=2)
    check("with one: at most the limit, and how many there were", len(cut.triples) == 2 and cut.total > 2
          and cut.truncated == cut.total - 2)
    first = READER.outgoing(EX + "Book", limit=1)
    check("a limit around a node keeps the first in order", first.triples[0] == READER.outgoing(EX + "Book").triples[0]
          and first.truncated == READER.outgoing(EX + "Book").total - 1)
    check("nothing cut: truncated 0", READER.outgoing(EX + "Work").truncated == 0)
    for bad in (0, -1, True):
        check(f"limit {bad!r} refused", isinstance(_raises(lambda: READER.outgoing(EX + "Book", limit=bad)), ValueError))
    check("a malformed object pattern is refused",
          isinstance(_raises(lambda: READER.triples(object={"expression": {}})), ContractViolation))
    check("two forms at once are refused",
          isinstance(_raises(lambda: READER.triples(object={"uri": EX + "A", "literal": {}})), ContractViolation))
    check("a predicate that is no IRI is refused",
          isinstance(_raises(lambda: READER.outgoing(EX + "Book", predicates=["label"])), ContractViolation))
    source = inspect.getsource(reader_module)
    check("no walk here: no transitive closure, path search or reasoning",
          not any(word in source for word in ("transitive_objects", "transitive_subjects", "hierarchy_closure",
                                              "deque", "heapq", "owlrl")))
    check("every public method of the reader is a named primitive", {
        name for name, _ in inspect.getmembers(OntologySchemaReader, inspect.isfunction) if not name.startswith("_")} == {
        "uri_positions", "contains_uri", "read_term", "triples", "outgoing", "incoming", "declarations", "characteristics",
        "read_lists", "property_chains"})
    check("the constructor refuses what it cannot read",
          isinstance(_raises(lambda: OntologySchemaReader({}, READER.catalog)), TypeError)
          and isinstance(_raises(lambda: OntologySchemaReader(READER.graph, {})), TypeError))
    before = sorted(READER.graph)
    READER.outgoing(EX + "Book"), READER.property_chains(EX + "uncle"), READER.read_lists(EX + "Book", EX + "items")
    check("the graph is not changed", sorted(READER.graph) == before)


def contract_checks():
    subclass = READER.outgoing(EX + "Book", predicates=[str(RDFS.subClassOf)]).triples
    edges = [validate_hierarchy_edge({"subject": t.subject, "relation": "subclass_of", "object": t.term.expression,
                                      "depth": 1, "fact_key": t.fact_key, "evidence_id": None}) for t in subclass]
    check("a triple makes a valid HierarchyEdge, IRI or anonymous object", len(edges) == 2)
    near = [validate_neighborhood_triple({"subject": t.subject, "predicate": t.predicate, "object": t.term.object,
                                          "direction": "outgoing", "distance": 1, "fact_key": t.fact_key,
                                          "evidence_id": None}) for t in READER.outgoing(EX + "book1").triples]
    check("a triple makes a valid NeighborhoodTriple, its fact key recomputed", len(near) == 5)
    axiom = next(t for t in subclass if "expression" in t.term.object)
    deep = nested(3).outgoing(EX + "X", max_expression_depth=1).triples[0]
    check("a valid Axiom, cut root included", validate_axiom({
        "subject": axiom.subject, "axiom_type": "restriction", "predicate": axiom.predicate,
        "expression": axiom.term.expression, "fact_key": axiom.fact_key, "evidence_id": None}) and validate_axiom({
            "subject": deep.subject, "axiom_type": "subclass_of_expression", "predicate": deep.predicate,
            "expression": deep.term.expression, "fact_key": None, "evidence_id": None}))
    title = READER.triples(subject=EX + "book1", predicates=[EX + "title"]).triples[0]
    check("a valid RelationCheck", validate_relation_check({
        "subject_uri": title.subject, "predicate_uri": title.predicate, "object": title.term.object,
        "relation_status": "asserted", "evidence_scope": "asserted", "fact_key": title.fact_key, "evidence_ids": []}))
    check("the expression equals the one build_expression gives", READER.read_term(
        next(iter(READER.graph.objects(URIRef(EX + "age"), RDFS.range))), max_expression_depth=8).whole
        == build_expression(READER.graph, next(iter(READER.graph.objects(URIRef(EX + "age"), RDFS.range))),
                            types_of=READER.catalog.types_of))


def isolation_checks():
    code = ("import sys, text2shacl.ontology.schema_reader; print(sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai', 'torch', 'httpx') "
            "or m.startswith(('text2shacl.workflows', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit', 'text2shacl.workflows.full.workflow', 'text2shacl.workflows.state', "
            "'text2shacl.understanding.linking.decision', 'text2shacl.understanding.grounding', 'text2shacl.understanding.target_selection'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("imports no agent, Linker, Selector, grounding, LangGraph or LLM module",
          done.returncode == 0 and done.stdout.strip() == "[]")
    source = inspect.getsource(reader_module)
    check("no authority, no decision, no domain", not any(word in source for word in (
        "ConstraintAuthority", "grounding_authority", "authorize", "EntityLink", "mesh", "chemrof", "MeSH", "CHEMROF")))


if __name__ == "__main__":
    sys.exit(main())
