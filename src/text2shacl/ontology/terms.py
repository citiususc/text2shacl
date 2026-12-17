"""The plain class/property term list of an ontology graph (``ontology_entities``, the run's ``ontology_terms``)
and ``parse_ontology`` (terms + the ontology's own namespace data; never the generated shapes' namespace).

``text2shacl.ontology`` re-exports every name for compatibility. ``parse_ontology``
reaches the parser through its module (``_parsing.parse_ontology_graph``), so a test that replaces
``text2shacl.ontology.parsing.parse_ontology_graph`` observes every parse.
"""

from __future__ import annotations

from rdflib import BNode, Literal, OWL, RDF, RDFS, URIRef

from text2shacl.ontology import parsing as _parsing
from text2shacl.ontology.namespaces import analyze_base_namespace, build_prefix_block
from text2shacl.ontology.vocabulary import DC, DCTERMS, SCHEMA, SKOS


def qname(graph, value):
    if not value:
        return ""
    if isinstance(value, BNode):
        return "blank node"
    if isinstance(value, Literal):
        return str(value)
    try:
        return graph.namespace_manager.normalizeUri(value)
    except Exception:
        return f"<{value}>"


def label_for(graph, subject):
    for predicate in (RDFS.label, SKOS.prefLabel, DC.title, DCTERMS.title):
        for value in graph.objects(subject, predicate):
            return str(value)
    tail = str(subject).rstrip("/#").split("/")[-1].split("#")[-1]
    return tail or str(subject)


def first_object(graph, subject, predicates):
    for predicate in predicates:
        for value in graph.objects(subject, predicate):
            return value
    return None


def comment_for(graph, subject):
    for value in graph.objects(subject, RDFS.comment):
        return str(value)
    return ""


def entity_note(kind, iri, domain="", range_value="", comment=""):
    if comment:
        return comment
    if kind == "Class":
        return f"{iri} is an ontology class."
    pieces = [f"{iri} is a {kind}"]
    if domain:
        pieces.append(f"with domain {domain}")
    if range_value:
        pieces.append(f"and range {range_value}")
    return " ".join(pieces) + "."


def add_entity(entities, graph, subject, entity_type, kind):
    iri = qname(graph, subject)
    domain = range_value = ""
    if entity_type == "property":
        domain = qname(graph, first_object(graph, subject, (RDFS.domain, SCHEMA.domainIncludes)))
        range_value = qname(graph, first_object(graph, subject, (RDFS.range, SCHEMA.rangeIncludes)))
    comment = comment_for(graph, subject)
    superclasses = []
    if entity_type == "class":
        superclasses = [
            qname(graph, value)
            for value in graph.objects(subject, RDFS.subClassOf)
            if isinstance(value, URIRef)
        ]

    entities.append({
        "id": f"{entity_type}-{len(entities)}",
        "type": entity_type,
        "label": label_for(graph, subject),
        "iri": iri,
        "full_iri": str(subject),
        "kind": kind,
        "domain": iri if entity_type == "class" else domain,
        "range": "" if entity_type == "class" else range_value,
        "superclasses": superclasses,
        "comment": comment,
        "ontologyNote": entity_note(kind, iri, domain, range_value, comment),
        "businessRule": "",
        "rules": [],
    })


def term_index(terms):
    """Map every id, IRI, full IRI and label to its term; later terms win on collisions."""
    index = {}
    for term in terms:
        for key in (term.get("id"), term.get("iri"), term.get("full_iri"), term.get("label")):
            if key:
                index[str(key)] = term
    return index


def ontology_entities(graph):
    """Return the sorted class and property catalog of a parsed ontology graph."""
    entities = []
    seen = set()

    classes = set(graph.subjects(RDF.type, OWL.Class)) | set(graph.subjects(RDF.type, RDFS.Class))
    for subject in sorted(classes, key=str):
        if subject in seen or not isinstance(subject, URIRef):
            continue
        seen.add(subject)
        add_entity(entities, graph, subject, "class", "Class")

    property_types = [
        (OWL.ObjectProperty, "ObjectProperty"),
        (OWL.DatatypeProperty, "DatatypeProperty"),
        (OWL.AnnotationProperty, "DatatypeProperty"),
        (RDF.Property, "DatatypeProperty"),
    ]
    for rdf_type, kind in property_types:
        for subject in sorted(set(graph.subjects(RDF.type, rdf_type)), key=str):
            key = ("property", subject)
            if key in seen or not isinstance(subject, URIRef):
                continue
            seen.add(key)
            add_entity(entities, graph, subject, "property", kind)
    entities.sort(key=lambda item: (item["type"], item["label"].lower()))
    return entities


def parse_ontology(filename, content, graph=None):
    """Parse an ontology (or reuse ``graph``) into the term catalog and namespace data."""
    if graph is None:
        graph = _parsing.parse_ontology_graph(content, filename)
    entities = ontology_entities(graph)

    namespace_analysis = analyze_base_namespace(graph)
    base_ns = namespace_analysis["namespace"]
    declared_prefixes = {str(prefix or "") for prefix, _ in graph.namespaces()}
    has_primary_prefix = any(prefix and str(namespace) == base_ns for prefix, namespace in graph.namespaces())
    managed_prefixes = ["onto"] if base_ns and not has_primary_prefix and "onto" not in declared_prefixes else []
    namespace_analysis = {**namespace_analysis, "managed_prefixes": managed_prefixes}
    prefixes = build_prefix_block(graph, base_ns)
    return {
        "prefixes": prefixes,
        "entities": entities,
        "base_namespace": base_ns,
        "namespace_analysis": namespace_analysis,
    }
