"""The SHACL target helpers: the one place that maps a TargetSpec kind to SHACL.

    python tests/unit/shacl/test_targets.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import WORKFLOW_COMPONENT_PATHS
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import RDF, SH, BNode, Graph, Literal, URIRef  # noqa: E402

from text2shacl.understanding.context.initial_retrieval import (  # noqa: E402
    retrieve_context,
    source_key,
)
from text2shacl.shacl import target_specs as targets# noqa: E402
from text2shacl.generation.critic.validation import (  # noqa: E402
    materialize_critic_case,
)
from text2shacl.semantic_ir.semantics import (  # noqa: E402
    execute_semantic_cases,
    generate_semantic_cases,
)
from text2shacl.shacl.target_specs import (  # noqa: E402
    TargetConfigurationError,
    check_configured_class,
    check_configured_property,
    check_configured_target,
    declared_targets,
    describe_target,
    focus_membership_triples,
    is_target_spec,
    root_target,
    shacl_target_predicate,
    target_spec,
    target_triple,
)
from text2shacl.workflows.state import TARGET_KINDS  # noqa: E402

EX = "http://example.org/lib#"
PACKAGE = os.path.join(str(TEST_ROOT), "src", "text2shacl")
CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def main():
    check("the four kinds, each with its SHACL predicate",
          TARGET_KINDS == ("CLASS", "NODE", "SUBJECTS_OF", "OBJECTS_OF")
          and [shacl_target_predicate(k) for k in TARGET_KINDS]
          == [SH.targetClass, SH.targetNode, SH.targetSubjectsOf, SH.targetObjectsOf])
    check("target_spec checks its kind and IRI; is_target_spec recognises one",
          target_spec("CLASS", EX + "Book") == {"kind": "CLASS", "iri": EX + "Book"}
          and raises(lambda: target_spec("SHAPE", EX + "Book")) and raises(lambda: target_spec("NODE", ""))
          and raises(lambda: shacl_target_predicate("class")) and is_target_spec({"kind": "NODE", "iri": EX + "b1"})
          and not is_target_spec({"kind": "CLASS", "class_iri": EX + "Book"}) and not is_target_spec(None))
    check("describe_target, as messages write it",
          describe_target({"kind": "CLASS", "iri": EX + "Book"}) == f"sh:targetClass {EX}Book"
          and describe_target({"kind": "OBJECTS_OF", "iri": EX + "author"}) == f"sh:targetObjectsOf {EX}author")

    root = URIRef("urn:shape:R1-C1")
    for kind in TARGET_KINDS:
        spec = target_spec(kind, EX + "x")
        graph = Graph()
        graph.add(target_triple(root, spec))
        check(f"{kind}: written by target_triple, read back by root_target", root_target(graph, root) == spec
              and declared_targets(graph, root) == [(shacl_target_predicate(kind), URIRef(EX + "x"))])
    graph = Graph()
    graph.add((root, SH.targetClass, URIRef(EX + "Book")))
    graph.add((root, SH.targetNode, URIRef(EX + "b1")))
    check("two declarations: no single target", root_target(graph, root) is None
          and len(declared_targets(graph, root)) == 2)
    graph = Graph()
    graph.add((root, SH.target, BNode()))
    check("sh:target (SHACL-AF) is a declaration but no TargetSpec", root_target(graph, root) is None
          and len(declared_targets(graph, root)) == 1)

    focus = URIRef("urn:case:focus")
    member = {kind: focus_membership_triples(focus, target_spec(kind, EX + "t")) for kind in TARGET_KINDS}
    check("focus membership: CLASS an rdf:type, NODE nothing, SUBJECTS_OF / OBJECTS_OF one triple of the property",
          member["CLASS"] == [(focus, RDF.type, URIRef(EX + "t"))] and member["NODE"] == []
          and len(member["SUBJECTS_OF"]) == 1 and member["SUBJECTS_OF"][0][:2] == (focus, URIRef(EX + "t"))
          and isinstance(member["SUBJECTS_OF"][0][2], BNode)
          and len(member["OBJECTS_OF"]) == 1 and member["OBJECTS_OF"][0][1:] == (URIRef(EX + "t"), focus)
          and isinstance(member["OBJECTS_OF"][0][0], BNode))

    # -- a configured target and property against the ontology --------------------------------------------------
    ontology = Graph().parse(format="turtle", data=f"""
        @prefix ex: <{EX}> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
        ex:Book a owl:Class . ex:Thing2 a rdfs:Class .
        ex:Used rdfs:subClassOf ex:Book . ex:Ranged rdfs:label "only a range" . ex:p rdfs:range ex:Ranged .
        ex:b1 a ex:Typed .
        ex:Untyped rdfs:comment "no type, no class use" .
        ex:Punned a owl:Class, owl:ObjectProperty .
        ex:author a owl:ObjectProperty ; rdfs:domain ex:Book .
        ex:title a owl:DatatypeProperty . ex:note a owl:AnnotationProperty . ex:rel a rdf:Property .
        ex:both a owl:ObjectProperty, owl:DatatypeProperty .
        ex:trans a owl:TransitiveProperty .
        ex:b1 ex:untypedPredicate "x" .
        """)

    def refused(fn, field):
        try:
            fn()
        except TargetConfigurationError as exc:
            return exc.field == field
        return False

    check("class: declared (owl:Class, rdfs:Class) or used as a class (subClassOf, range, rdf:type object), punning "
          "with a property included: accepted, no warning",
          all(check_configured_class(ontology, EX + n) == []
              for n in ("Book", "Thing2", "Used", "Ranged", "Typed", "Punned")))
    check("class: in the ontology without a type or class use -> accepted with a warning",
          len(check_configured_class(ontology, EX + "Untyped")) == 1)
    check("class: absent, or only a property (declared or used as a predicate) -> invalid configuration",
          refused(lambda: check_configured_class(ontology, EX + "Missing"), "target.iri")
          and refused(lambda: check_configured_class(ontology, EX + "author"), "target.iri")
          and refused(lambda: check_configured_class(ontology, EX + "untypedPredicate"), "target.iri"))
    check("property type derived from all its rdf:types (an OWL characteristic counts; untyped predicate: property)",
          [check_configured_property(ontology, EX + n, None) for n in
           ("author", "title", "note", "rel", "trans", "untypedPredicate", "Punned")]
          == [("object_property", "derived"), ("datatype_property", "derived"), ("annotation_property", "derived"),
              ("property", "derived"), ("object_property", "derived"), ("property", "derived"),
              ("object_property", "derived")])
    check("property type configured: kept when compatible (property fits any; a refinement of rdf:Property too)",
          check_configured_property(ontology, EX + "author", "property") == ("property", "explicit")
          and check_configured_property(ontology, EX + "rel", "object_property") == ("object_property", "explicit")
          and check_configured_property(ontology, EX + "both", "datatype_property")
          == ("datatype_property", "explicit"))
    check("property refused: absent, a class only, an incompatible configured type, object and datatype at once "
          "without a configured type",
          refused(lambda: check_configured_property(ontology, EX + "missing", None), "target.property.iri")
          and refused(lambda: check_configured_property(ontology, EX + "Book", None), "target.property.iri")
          and refused(lambda: check_configured_property(ontology, EX + "title", "object_property"),
                      "target.property.type")
          and refused(lambda: check_configured_property(ontology, EX + "both", None), "target.property.type"))

    # -- node and property targets against the ontology ----------------------------------------------------------
    check("NODE: an individual accepted; a schema term or an untyped resource with a warning; absent refused",
          check_configured_target(ontology, "NODE", EX + "b1") == []
          and len(check_configured_target(ontology, "NODE", EX + "Book")) == 1
          and len(check_configured_target(ontology, "NODE", EX + "Untyped")) == 1
          and refused(lambda: check_configured_target(ontology, "NODE", EX + "nobody"), "target.iri"))
    check("SUBJECTS_OF: any property or used predicate (annotation with a warning); a class or absent refused",
          all(check_configured_target(ontology, "SUBJECTS_OF", EX + n) == []
              for n in ("author", "title", "rel", "untypedPredicate"))
          and len(check_configured_target(ontology, "SUBJECTS_OF", EX + "note")) == 1
          and refused(lambda: check_configured_target(ontology, "SUBJECTS_OF", EX + "Book"), "target.iri")
          and refused(lambda: check_configured_target(ontology, "SUBJECTS_OF", EX + "missing"), "target.iri"))
    check("OBJECTS_OF: object property, rdf:Property, untyped predicate, both object and datatype accepted; a "
          "datatype property refused (its objects are literals)",
          all(check_configured_target(ontology, "OBJECTS_OF", EX + n) == []
              for n in ("author", "rel", "untypedPredicate", "both"))
          and refused(lambda: check_configured_target(ontology, "OBJECTS_OF", EX + "title"), "target.iri")
          and refused(lambda: check_configured_target(ontology, "OBJECTS_OF", EX + "Book"), "target.iri"))

    # -- the oracle's cases for each kind ---------------------------------------------------------------------
    author = URIRef(EX + "author")
    meaning = {"constraint_id": "C1", "focus": {"entity_iri": EX + "x", "mention_id": None, "supporting_fact_ids": [],
                                                "target_kind": "CLASS", "origin": "EXPLICIT_MENTION"},
               "expression": {"kind": "CARDINALITY", "path": {"steps": [
                   {"property_iri": EX + "name", "inverse": False, "mention_id": None, "supporting_fact_ids": []}]},
                   "min_count": 1, "max_count": 1}}

    def shapes(spec, min_count):
        graph = Graph()
        shape, prop = URIRef("urn:shape:R1-C1"), URIRef("urn:shape:R1-C1-prop")
        graph.add(target_triple(shape, spec))
        graph.add((shape, RDF.type, SH.NodeShape))
        graph.add((shape, SH.property, prop))
        graph.add((prop, SH.path, URIRef(EX + "name")))
        graph.add((prop, SH.minCount, Literal(min_count)))
        graph.add((prop, SH.maxCount, Literal(1)))
        return graph

    for kind, iri in (("CLASS", EX + "Book"), ("NODE", EX + "b1"), ("SUBJECTS_OF", EX + "author"),
                      ("OBJECTS_OF", EX + "author")):
        spec = target_spec(kind, iri)
        cases = generate_semantic_cases(meaning, spec)["cases"]
        right, _ = execute_semantic_cases(cases, shapes(spec, 1))
        wrong, _ = execute_semantic_cases(cases, shapes(spec, 2))
        foci = {c["focus_node"] for c in cases}
        member = all((c["focus_node"], RDF.type, URIRef(iri)) in c["data_graph"] if kind == "CLASS" else
                     (c["focus_node"], author, None) in c["data_graph"] if kind == "SUBJECTS_OF" else
                     (None, author, c["focus_node"]) in c["data_graph"] if kind == "OBJECTS_OF" else True
                     for c in cases)
        check(f"{kind}: every case's focus is a focus node of the target "
              f"({'the node itself, shared' if kind == 'NODE' else 'one per case'}); the right shape meets every "
              f"expectation, a wrong one (minCount 2) is caught",
              member and (foci == {URIRef(iri)} if kind == "NODE" else len(foci) == len(cases))
              and {c["expected_conforms"] for c in cases} == {True, False}
              and all(right[c["case_id"]] == c["expected_conforms"] for c in cases)
              and any(wrong[c["case_id"]] != c["expected_conforms"] for c in cases))

    graph, focus, _ = materialize_critic_case(
        {"case_id": "K1", "triples": [{"subject": "focus", "predicate_iri": EX + "name",
                                       "object": {"literal": {"lexical_form": "x", "datatype_iri": None,
                                                              "language": None}}}]},
        target_spec("NODE", EX + "b1"), "urn:critic:")
    check("critic case, NODE target: the local 'focus' is the target node itself, no rdf:type added",
          focus == URIRef(EX + "b1") and (focus, URIRef(EX + "name"), None) in graph and len(graph) == 1)
    graph, focus, _ = materialize_critic_case(
        {"case_id": "K2", "triples": [{"subject": "focus", "predicate_iri": EX + "author", "object": {"node": "p"}}]},
        target_spec("SUBJECTS_OF", EX + "author"), "urn:critic:")
    check("critic case, SUBJECTS_OF target: no membership triple added when the case already gives the focus a value",
          len(graph) == 1 and focus == URIRef("urn:critic:K2:focus"))
    graph, focus, _ = materialize_critic_case({"case_id": "K3", "triples": []}, target_spec("OBJECTS_OF", EX + "author"),
                                              "urn:critic:")
    check("... and one added (from a fresh node) when it does not", len(graph) == 1
          and (None, URIRef(EX + "author"), focus) in graph)

    library = Graph().parse(format="turtle", data=f"""
        @prefix ex: <{EX}> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        ex:Work a owl:Class . ex:Book a owl:Class ; rdfs:subClassOf ex:Work .
        ex:author a owl:ObjectProperty ; rdfs:domain ex:Work .
        ex:b1 a ex:Book, owl:NamedIndividual .""")
    configured = source_key({"source": "configured", "configured_term_id": "ev:run-1.configuration:1", "role": "target"})
    _, facts, _ = retrieve_context(library, {EX + "b1": [configured]})
    found = {(f["kind"], f["subject"], f["object"]) for f in facts}
    check("context of a NODE anchor (an individual): its class (TYPE, never owl:NamedIndividual) and, through the "
          "class's hierarchy, the properties that apply to it",
          ("TYPE", EX + "b1", EX + "Book") in found and ("DOMAIN", EX + "author", EX + "Work") in found
          and not any(f["kind"] == "TYPE" and "owl#" in f["object"] for f in facts))
    linked = source_key({"source": "link", "mention_id": "C1.M1", "link_id": "L:C1.M1#1"})
    _, facts, _ = retrieve_context(library, {EX + "Book": [linked]})
    check("... a class anchor gets no TYPE fact (owl:Class says what it is, not its domain class)",
          not any(f["kind"] == "TYPE" for f in facts))

    pattern = re.compile(r"SH\.target(Class|Node|SubjectsOf|ObjectsOf)\b")
    writers = sorted(path for path in WORKFLOW_COMPONENT_PATHS
                     if pattern.search(open(os.path.join(PACKAGE, path), encoding="utf-8").read()))
    mapping = os.path.join(PACKAGE, "shacl", "targets.py")
    check(f"no module of the system names a SHACL target predicate ({writers}): the one kind -> predicate mapping is "
          f"text2shacl/shacl/targets.py, shared with the baseline merge, and shared/targets.py goes through it",
          writers == [] and pattern.search(open(mapping, encoding="utf-8").read())
          and "TARGET_PREDICATES" in open(targets.__file__, encoding="utf-8").read())

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
