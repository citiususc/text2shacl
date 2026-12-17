"""Parsed RDF graphs, parsed once and shared without sharing mutation.

A run (or a batch of them) parses the same ontology, external input or profile many
times over. ``SharedGraphCache`` parses each once, keyed by a stable content
key (a SHA-256 of the text, plus the syntax where it matters), keeps at most
``maxsize`` of them (least recently used first out) and never hands out the
graph it keeps: every ``get`` returns a private copy — the same triples and
namespace bindings in a new ``Graph``. A caller may then change its graph
freely; no other caller, item or run ever sees it. A parse that fails is not
kept.

Read-only callers may ask for ``view`` instead: the one shared graph itself, as a
``FrozenGraph`` whose triple-mutating operations raise — no copy (a copy of a 170 000-triple ontology costs ~1.8 s and
an earlier implementation made several per requirement), and still no caller can change what another one reads.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Hashable

from rdflib import Graph

# The default bound of every shared cache: a few distinct documents per run or batch.
DEFAULT_MAXSIZE = 8


def copy_graph(graph: Graph) -> Graph:
    """A new graph with ``graph``'s triples and exactly its namespace bindings."""
    copy = Graph(bind_namespaces="none")
    for prefix, namespace in graph.namespaces():
        copy.bind(prefix, namespace, override=True, replace=True)
    copy += graph
    return copy


class FrozenGraphError(TypeError):
    """A read-only shared graph was asked to change."""


class FrozenGraph(Graph):
    """A graph over a shared store whose triples cannot be changed through it (add / remove / parse / ``+=`` ...
    raise ``FrozenGraphError``). Reading — triples, SPARQL, serialization, set operations into a new graph — is
    unrestricted."""

    def _refuse(self, *args, **kwargs):
        raise FrozenGraphError("this ontology graph is shared and read-only: copy it (text2shacl.ontology.graph_cache.copy_graph) "
                               "to change it")

    add = addN = remove = set = parse = _refuse
    __iadd__ = __isub__ = _refuse
    # Namespace bindings live in the shared store too: ``bind`` would change them for every reader.
    bind = _refuse

    # Set operations build a NEW, ordinary (mutable) graph: rdflib would build ``type(self)()`` and fill it.
    def _derived(self, triples) -> Graph:
        return _graph_from(list(self.namespaces()), triples)

    def __or__(self, other):
        return self._derived(list(self) + list(other))

    __add__ = __or__

    def __and__(self, other):
        return self._derived([t for t in self if t in other])

    __mul__ = __and__

    def __sub__(self, other):
        return self._derived([t for t in self if t not in other])

    def __xor__(self, other):
        return self._derived([t for t in self if t not in other] + [t for t in other if t not in self])

    def __reduce__(self):  # pickles as an ordinary (mutable) graph with the same triples and bindings
        return (_graph_from, (list(self.namespaces()), list(self)))


def _graph_from(bindings, triples) -> Graph:
    graph = Graph(bind_namespaces="none")
    for prefix, namespace in bindings:
        graph.bind(prefix, namespace, override=True, replace=True)
    for triple in triples:
        graph.add(triple)
    return graph


def frozen_view(graph: Graph) -> FrozenGraph:
    view = FrozenGraph(store=graph.store, identifier=graph.identifier, bind_namespaces="none",
                       namespace_manager=graph.namespace_manager)
    return view


class SharedGraphCache:
    """A bounded LRU of parsed graphs; ``get`` always returns a private copy."""

    def __init__(self, maxsize: int = DEFAULT_MAXSIZE):
        if maxsize < 1:
            raise ValueError("a shared graph cache holds at least one graph")
        self.maxsize = maxsize
        self._graphs: "OrderedDict[Hashable, Graph]" = OrderedDict()
        self._views: dict = {}

    def get(self, key: Hashable, parse: Callable[[], Graph]) -> Graph:
        """A private copy of the graph cached under ``key``, parsed by ``parse`` the first time."""
        graph = self._graphs.get(key)
        if graph is None:
            graph = parse()
            self._graphs[key] = graph
            while len(self._graphs) > self.maxsize:
                self._graphs.popitem(last=False)
        else:
            self._graphs.move_to_end(key)
        return copy_graph(graph)

    def view(self, key: Hashable, parse: Callable[[], Graph]) -> FrozenGraph:
        """The graph cached under ``key`` (parsed by ``parse`` the first time) as a shared read-only ``FrozenGraph``:
        the same object for every caller while the key stays cached."""
        graph = self._graphs.get(key)
        if graph is None:
            graph = parse()
            self._graphs[key] = graph
            while len(self._graphs) > self.maxsize:
                evicted, _ = self._graphs.popitem(last=False)
                self._views.pop(evicted, None)
        else:
            self._graphs.move_to_end(key)
        view = self._views.get(key)
        if view is None or view.store is not graph.store:
            view = self._views[key] = frozen_view(graph)
        return view

    def __len__(self) -> int:
        return len(self._graphs)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._graphs

    def clear(self) -> None:
        self._graphs.clear()
        self._views.clear()
