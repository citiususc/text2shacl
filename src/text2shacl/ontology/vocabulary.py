"""Vocabulary constants and graph primitives shared by every ontology reader: annotation namespaces, the
domain/range predicates (RDFS and schema.org under both of its namespaces), RDF lists and hierarchy closure.

``text2shacl.ontology`` re-exports every name for compatibility.
"""

from __future__ import annotations

from typing import Any, List

from rdflib import Namespace, RDFS, URIRef
from rdflib.collection import Collection

SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
DC = Namespace("http://purl.org/dc/elements/1.1/")
DCTERMS = Namespace("http://purl.org/dc/terms/")
SCHEMA = Namespace("http://schema.org/")

SCHEMA_HTTPS = Namespace("https://schema.org/")

# A property's domain and range, as RDFS and schema.org (under both of its
# namespaces) declare them.
DOMAIN_PREDICATES = (RDFS.domain, SCHEMA.domainIncludes, SCHEMA_HTTPS.domainIncludes)
RANGE_PREDICATES = (RDFS.range, SCHEMA.rangeIncludes, SCHEMA_HTTPS.rangeIncludes)


def rdf_list_members(graph, head) -> List[Any]:
    """The members of the RDF list starting at ``head``, in list order."""
    return list(Collection(graph, head))


def hierarchy_closure(graph, node, predicate=RDFS.subClassOf) -> set:
    """``node`` and every named node it reaches through ``predicate*``
    (``rdfs:subClassOf`` by default, or ``rdfs:subPropertyOf``)."""
    return {value for value in graph.transitive_objects(node, predicate) if isinstance(value, URIRef)}
