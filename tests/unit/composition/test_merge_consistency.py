"""Pure contradiction detection remains available to SHACL composition."""
import sys
from rdflib import Graph, URIRef
from text2shacl.shacl.consistency import contradictions

P = "@prefix : <http://ex.org/o#> . @prefix sh: <http://www.w3.org/ns/shacl#> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
CHECKS = []

def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")

def found(left, right):
    graph = Graph().parse(data=P + f"<urn:left> {left} . <urn:right> {right} .", format="turtle")
    return [c['rule'] for c in contradictions(graph, [URIRef('urn:left'), URIRef('urn:right')])]

def main():
    check('minCount above maxCount is a contradiction', found('sh:minCount 2', 'sh:maxCount 1') == ['MIN_COUNT_ABOVE_MAX_COUNT'])
    for label, left, right, expected in CASES:
        check(label, found(left, right) == expected)
    check('existing contradictions still detected', found('sh:minCount 3 ; sh:maxCount 2', 'sh:maxCount 1') == ['MIN_COUNT_ABOVE_MAX_COUNT'])
    check('duplicate findings are collapsed', len(found('sh:hasValue :v', 'sh:in ( :a ) ; sh:in ( :a )')) == 1)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1

CASES = (
            ("minCount 1 AND maxCount 1", "sh:minCount 1", "sh:maxCount 1", []),
            ("sh:class A AND sh:class B (a node may be both)", "sh:class :A", "sh:class :B", []),
            ("hasValue :v AND sh:in (:a :b)", "sh:hasValue :v", "sh:in ( :a :b )", ["HAS_VALUE_NOT_IN"]),
            ("hasValue :a AND sh:in (:a :b)", "sh:hasValue :a", "sh:in ( :a :b )", []),
            ("hasValue an IRI AND nodeKind sh:Literal", "sh:hasValue :v", "sh:nodeKind sh:Literal",
             ["HAS_VALUE_NODE_KIND"]),
            ("hasValue an IRI AND nodeKind sh:BlankNodeOrIRI", "sh:hasValue :v", "sh:nodeKind sh:BlankNodeOrIRI", []),
            ("hasValue 1 (integer) AND datatype xsd:string", "sh:hasValue 1", "sh:datatype xsd:string",
             ["HAS_VALUE_DATATYPE"]),
            ('hasValue "x" (plain: xsd:string) AND datatype xsd:string', 'sh:hasValue "x"', "sh:datatype xsd:string",
             []),
            ('hasValue "x"@en (rdf:langString) AND datatype xsd:string', 'sh:hasValue "x"@en',
             "sh:datatype xsd:string", ["HAS_VALUE_DATATYPE"]),
            ("hasValue an IRI AND datatype xsd:string", "sh:hasValue :v", "sh:datatype xsd:string",
             ["HAS_VALUE_DATATYPE"]),
            ("datatype integer AND datatype string, a value required", "sh:minCount 1 ; sh:datatype xsd:integer",
             "sh:datatype xsd:string", ["DATATYPES_DISJOINT_WITH_REQUIRED_VALUE"]),
            ("datatype integer AND datatype string, no value required (no value conforms)",
             "sh:datatype xsd:integer", "sh:datatype xsd:string", []),
            ("two distinct hasValue terms AND maxCount 1", "sh:hasValue :a , :b", "sh:maxCount 1",
             ["MIN_COUNT_ABOVE_MAX_COUNT"]),
            ("a deactivated second shape is no constraint", "sh:minCount 2", "sh:maxCount 1 ; sh:deactivated true",
             []),
            ("a Warning-severity second shape reports, never violates", "sh:minCount 2",
             "sh:maxCount 1 ; sh:severity sh:Warning", []),
            ("components nested in sh:or are out of scope (no claim)", "sh:minCount 2",
             "sh:or ( [ sh:maxCount 1 ] [ sh:maxCount 5 ] )", []),
            ("a broken sh:in list: no claim", "sh:hasValue :v", "sh:in :notAList", []))

if __name__ == '__main__':
    sys.exit(main())
