"""Process-wide, read-only ontology resources keyed by the ontology's content: built once, shared by every agent.

    graph = shared_ontology_graph(text, filename, format_hint=fmt, read_only=True)   # tagged with its content key
    catalog = ontology_catalog(graph)              # built once per content key per process (or seeded by the store)
    index = shared_resource(graph, "lexical_index", lambda: build_lexical_index(catalog))

Sharing avoids rebuilding the catalog at every Linker / Target Selector / Ontology Context call site from
its graph (5.2 s for the 170 000-triple DCAT bundle) and rebuilding the linking runner's indexes per run.

Keys. A graph returned by ``shared_ontology_graph`` carries its parse key (content sha256, filename, syntax) and its
triple count. ``ontology_catalog(graph)`` reuses the catalog registered for that key only while the graph still has
that many triples (a caller that copied and changed its graph gets a fresh catalog, never a stale one; a graph with
no key — built by hand — gets a fresh catalog and nothing is cached). The Ontology Store seeds the catalog it already
verified (``PreparedOntology.register_shared``): a benchmark run then builds no catalog at all.

Safety. Every resource kept here is immutable (``OntologyCatalog`` is a read-only mapping whose records are deep
copies; indexes are frozen dataclasses over read-only mappings). Nothing run-specific is kept: evidence allocators,
mention stores, decisions and caches of a run stay in the run. Bounded LRU (``MAX_ONTOLOGIES`` contents); thread-safe.
``stats()`` counts builds and reuses to measure sharing.
"""

from __future__ import annotations

import threading
from collections import Counter, OrderedDict
from typing import Any, Callable, Hashable, Optional

from rdflib import Graph

MAX_ONTOLOGIES = 8
_TAG = "_text2shacl_ontology_key"
_SOURCE = "_text2shacl_ontology_source"
_LOCK = threading.RLock()
_RESOURCES: "OrderedDict[Hashable, dict]" = OrderedDict()
_STATS: Counter = Counter()


def tag_graph(graph: Graph, key: Hashable, source: Optional[tuple] = None) -> Graph:
    """Mark ``graph`` as the parse of the content ``key`` (with its current triple count) and, when given, keep its
    ``source`` (content, filename, syntax) with it. Only read-only graphs should be tagged (a mutable graph changed
    without changing its size would keep a valid tag: ``text2shacl.ontology.parsing`` tags only ``FrozenGraph`` views)."""
    try:
        setattr(graph, _TAG, (key, len(graph)))
        if source is not None:
            setattr(graph, _SOURCE, source)
    except AttributeError:  # an exotic graph class without __dict__: simply untagged
        pass
    return graph


def graph_source(graph: Graph) -> Optional[tuple]:
    """The (content, filename, syntax) a tagged graph was parsed from: kept with the graph (it outlives the LRU
    entry), else the registered one, else None."""
    source = getattr(graph, _SOURCE, None)
    if source is None:
        key = graph_key(graph)
        source = lookup(key, "source") if key is not None else None
    return source


def graph_key(graph: Graph) -> Optional[Hashable]:
    """The content key of ``graph`` while it still has the tagged triple count, else None."""
    tag = getattr(graph, _TAG, None)
    if tag is None:
        return None
    key, size = tag
    return key if len(graph) == size else None


def _slot(key: Hashable) -> dict:
    slot = _RESOURCES.get(key)
    if slot is None:
        slot = _RESOURCES[key] = {}
        while len(_RESOURCES) > MAX_ONTOLOGIES:
            _RESOURCES.popitem(last=False)
    else:
        _RESOURCES.move_to_end(key)
    return slot


def register(key: Hashable, name: str, value: Any) -> None:
    """Seed resource ``name`` of content ``key`` (e.g. the store's verified catalog)."""
    with _LOCK:
        _slot(key)[name] = value
        _STATS[f"{name}:seeded"] += 1


def lookup(key: Hashable, name: str) -> Any:
    """Resource ``name`` registered for content ``key``, or None (never builds)."""
    with _LOCK:
        slot = _RESOURCES.get(key)
        return None if slot is None else slot.get(name)


def find(graph: Graph, prefix: str) -> Any:
    """The first resource of ``graph``'s content whose name starts with ``prefix`` (by name), or None."""
    key = graph_key(graph)
    if key is None:
        return None
    with _LOCK:
        slot = _RESOURCES.get(key) or {}
        names = sorted(name for name in slot if name.startswith(prefix))
        return slot[names[0]] if names else None


def register_once(key: Hashable, name: str, value: Any) -> None:
    """Seed ``name`` for ``key`` unless already there (no stats: a parse registering its own source)."""
    with _LOCK:
        _slot(key).setdefault(name, value)


def shared_resource(graph: Graph, name: str, build: Callable[[], Any]) -> Any:
    """Resource ``name`` of ``graph``'s content: the shared one when the graph is tagged, else freshly built (and
    not kept). ``build`` must return an immutable value."""
    key = graph_key(graph)
    if key is None:
        _STATS[f"{name}:built_untagged"] += 1
        return build()
    with _LOCK:
        slot = _slot(key)
        if name in slot:
            _STATS[f"{name}:reused"] += 1
            return slot[name]
    value = build()
    with _LOCK:
        slot = _slot(key)
        if name in slot:  # another thread won: keep one value
            _STATS[f"{name}:reused"] += 1
            return slot[name]
        slot[name] = value
        _STATS[f"{name}:built"] += 1
    return value


def ontology_catalog(graph: Graph):
    """The ``OntologyCatalog`` of ``graph``, built at most once per content (see the module docstring)."""
    from text2shacl.ontology.catalog import build_ontology_catalog
    return shared_resource(graph, "catalog", lambda: build_ontology_catalog(graph))


def stats() -> dict:
    return dict(sorted(_STATS.items()))


def clear() -> None:
    with _LOCK:
        _RESOURCES.clear()
        _STATS.clear()
