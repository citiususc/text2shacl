"""Copy RDF subgraphs and inspect RDF lists."""

from typing import Any, List

from rdflib import BNode, Graph, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF



def copy_bnode_closure(source: Graph, target: Graph, node: Any) -> None:
    """Copy the triples of a blank node and every blank node reachable from it."""
    if not isinstance(node, BNode):
        return
    pending = [node]
    seen = set()
    while pending:
        subject = pending.pop()
        if subject in seen:
            continue
        seen.add(subject)
        for predicate, obj in source.predicate_objects(subject):
            target.add((subject, predicate, obj))
            if isinstance(obj, BNode):
                pending.append(obj)


def rdf_list_members(graph: Graph | None, head: Any) -> List[Any] | None:
    """Return the members of an RDF collection, or ``None`` if it is not a valid list."""
    if graph is None:
        return None
    if head == RDF.nil:
        return []
    if not isinstance(head, (BNode, URIRef)):
        return None
    try:
        return list(Collection(graph, head))
    except Exception:
        return None
