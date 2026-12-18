"""Parsing an ontology document into an rdflib Graph, and the process-wide shared parse.

``text2shacl.ontology`` re-exports every name for compatibility.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from rdflib import Graph

from text2shacl.ontology.graph_cache import SharedGraphCache


def guess_format(filename: str = "") -> str:
    suffix = Path(filename or "").suffix.lower()
    return {
        ".ttl": "turtle",
        ".trig": "trig",
        ".nt": "nt",
        ".nq": "nquads",
        ".rdf": "xml",
        ".owl": "xml",
        ".xml": "xml",
    }.get(suffix, "turtle")


def parse_ontology_graph(
    content: str,
    filename: str = "",
    *,
    format_hint: Optional[str] = None,
) -> Graph:
    """Parse ontology content into an rdflib Graph. With ``format_hint`` the
    content is parsed in that syntax only (a declared format is never second-
    guessed); without one, the format is guessed from ``filename`` with a
    conservative fallback."""
    if not content:
        raise ValueError("Missing ontology content.")

    graph = Graph(bind_namespaces="none")
    fmt = format_hint or guess_format(filename)
    try:
        graph.parse(data=content, format=fmt)
        return graph
    except Exception as first_exc:
        if format_hint:
            raise ValueError(f"Could not parse ontology as {fmt}: {first_exc}") from first_exc
        fallback = "xml" if fmt != "xml" else "turtle"
        try:
            graph = Graph(bind_namespaces="none")
            graph.parse(data=content, format=fallback)
            return graph
        except Exception as second_exc:
            raise ValueError(
                f"Could not parse ontology as {fmt} or {fallback}: {second_exc}"
            ) from first_exc


# Parsed ontologies shared by content digest and syntax: a run (or a batch)
# parses each effective ontology once. Bounded (LRU); every caller gets its own
# copy, so no caller's change ever reaches another; failures are not kept.
SHARED_ONTOLOGIES = SharedGraphCache()


def shared_ontology_graph(content: str, filename: str = "", *, format_hint: Optional[str] = None,
                          read_only: bool = False) -> Graph:
    """``parse_ontology_graph``, parsed once per content and syntax: a private
    copy of the shared parse (``text2shacl.ontology.graph_cache``) — or, with ``read_only``, the shared parse itself as a
    ``FrozenGraph`` (no copy; mutations raise). Only the read-only view is tagged with its content key, so derived
    read-only resources (``text2shacl.ontology.resources``: catalog, indexes) are built once per content; a mutable copy
    gets its own (untagged)."""
    from text2shacl.ontology.resources import register_once, tag_graph
    key = shared_key(content, filename, format_hint)
    # The content itself, so the run's ontology can be prepared in the Ontology Store (its vector index).
    register_once(key, "source", (content, filename or "", format_hint))
    parse = lambda: parse_ontology_graph(content, filename, format_hint=format_hint)  # noqa: E731
    if not read_only:
        # A private, mutable copy is NOT tagged: a same-size change (a label edited) would keep the
        # tag valid and poison the shared resources of every pristine reader. It gets fresh, unshared resources.
        return SHARED_ONTOLOGIES.get(key, parse)
    # A read-only view (mutations raise) is tagged, and carries its source (the resource LRU may evict
    # the "source" entry while the graph is still in use; the graph keeps what preparing it needs).
    return tag_graph(SHARED_ONTOLOGIES.view(key, parse), key, source=(content, filename or "", format_hint))


def shared_key(content: str, filename: str = "", format_hint: Optional[str] = None) -> tuple:
    """The key of the shared parse of ``content`` (and of its shared resources)."""
    return (hashlib.sha256((content or "").encode("utf-8")).hexdigest(), filename or "", format_hint or "")
