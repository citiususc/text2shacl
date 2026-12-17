"""Atomic, offline persistent ontology cache for trusted local storage.

Pickles are executable data: their SHA-256 digests are verified against the
manifest before deserialization. This detects accidental corruption, not an
attacker able to replace both manifest and artifacts. The store root must be
trusted. Prepared handles retain the verified bytes, avoiding later file races.

Canonical Turtle: sorted full-IRI statements (the N-Triples subset of Turtle)
with canonical blank-node labels and explicit namespace declarations. It avoids
Turtle serializer traversal order and generated prefix names entirely.

Blank-node labels (``_canonical_bnode_labels``). Ontology blank nodes are
almost always forests (OWL restrictions, class expressions, RDF lists): every
blank node is the object of at most one triple and blank nodes form no cycle.
For a forest the labels come from colour refinement (a stable, isomorphism-
invariant hash of each blank node's neighbourhood) assigned top-down: a blank
node's label hashes its parent's label, the linking predicate, its colour and
its rank among siblings with that same parent, predicate and colour. In a forest
such siblings have isomorphic subtrees, so any rank order gives the same
document: the labelling is canonical, in near-linear time. Any other blank-node
structure falls back to rdflib's canonical labelling (RGDA1), which is exact but
can be very slow on large graphs with many similar blank nodes (ePO 5.2.0, 1 873
blank nodes, did not finish in 460 s; the forest labelling takes < 0.5 s).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import fcntl
import io
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import sys
import tempfile
import time
from typing import Optional
import uuid

import rdflib
from rdflib import BNode, Graph, URIRef
from rdflib.compare import to_canonical_graph

from text2shacl.ontology.catalog import CATALOG_SCHEMA_VERSION, OntologyCatalog, build_ontology_catalog
from text2shacl.ontology.loader import OntologySpec, load_ontology, ontology_identity
from text2shacl.ontology.parsing import SHARED_ONTOLOGIES

STORE_VERSION = 'ontology_store/1'


def default_store_root() -> Path:
    """The persistent store shared by runs and processes: ``$TEXT2SHACL_ONTOLOGY_STORE`` or ``~/.cache/text2shacl/ontology_store``.
    A prepared ontology (canonical document, parse, catalog, vector indexes) is reused from here by every later run."""
    return Path(os.environ.get('TEXT2SHACL_ONTOLOGY_STORE') or Path.home() / '.cache' / 'text2shacl' / 'ontology_store')


class OntologyStoreError(RuntimeError):
    """An entry could not be validated or built."""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _versions():
    return {'python': f'{sys.version_info.major}.{sys.version_info.minor}', 'rdflib': rdflib.__version__}


CANONICAL_LABELS_VERSION = 'forest-refinement/1'


def _canonical_bnode_labels(graph):
    """Canonical labels for the blank nodes of a blank-node forest, or ``None`` for any other structure."""
    outgoing, incoming = {}, {}
    for s, p, o in graph:
        if isinstance(s, BNode):
            outgoing.setdefault(s, []).append((p, o))
            incoming.setdefault(s, [])
        if isinstance(o, BNode):
            incoming.setdefault(o, []).append((s, p))
            outgoing.setdefault(o, [])
    nodes = list(incoming)
    if not nodes:
        return {}
    if any(len(parents) > 1 for parents in incoming.values()):
        return None
    # Acyclic: every blank node is reached walking down from a root (no parent) or from an IRI/literal parent.
    reached = []
    frontier = [b for b in nodes if not incoming[b] or not isinstance(incoming[b][0][0], BNode)]
    seen = set(frontier)
    while frontier:
        node = frontier.pop()
        reached.append(node)
        for _, child in outgoing[node]:
            if isinstance(child, BNode) and child not in seen:
                seen.add(child)
                frontier.append(child)
    if len(seen) != len(nodes):
        return None
    colour = dict.fromkeys(nodes, '')
    distinct = 1
    for _ in range(len(nodes) + 1):
        def rep(term):
            return '_:' + colour[term] if isinstance(term, BNode) else term.n3()
        refined = {}
        for node in nodes:
            signature = sorted(['o ' + p.n3() + ' ' + rep(o) for p, o in outgoing[node]]
                               + ['i ' + rep(s) + ' ' + p.n3() for s, p in incoming[node]])
            refined[node] = _sha((colour[node] + '\n' + '\n'.join(signature)).encode('utf-8'))
        colour = refined
        count = len(set(refined.values()))
        if count == distinct or count == len(nodes):
            break
        distinct = count
    labels = {}

    def assign(children, parent_label):
        ranks = {}
        for predicate, child in sorted(children, key=lambda pc: (pc[0].n3(), colour[pc[1]])):
            key = (predicate.n3(), colour[child])
            rank = ranks[key] = ranks.get(key, -1) + 1
            labels[child] = 'b' + _sha(f'{parent_label}\n{key[0]}\n{key[1]}\n{rank}'.encode('utf-8'))[:40]

    roots = [b for b in nodes if not incoming[b]]
    assign([(_ROOT, b) for b in roots], '')
    iri_parented = {}
    for b in nodes:
        if incoming[b] and not isinstance(incoming[b][0][0], BNode):
            iri_parented.setdefault(incoming[b][0][0].n3(), []).append((incoming[b][0][1], b))
    for parent, children in iri_parented.items():
        assign(children, parent)
    pending = [b for b in reached if b in labels]
    while pending:
        node = pending.pop()
        children = [(p, o) for p, o in outgoing[node] if isinstance(o, BNode)]
        assign(children, labels[node])
        pending.extend(o for _, o in children)
    if len(set(labels.values())) != len(nodes):  # a hash collision: never silently merge blank nodes
        return None
    return labels


_ROOT = URIRef('urn:text2shacl:canonical-root')  # nominal identity; persisted ontology/index migration required


def _canonical_lines(graph):
    labels = _canonical_bnode_labels(graph)
    if labels is None:
        triples, method = list(to_canonical_graph(graph)), 'rdflib-rgda1'
    else:
        triples = [tuple(BNode(labels[t]) if isinstance(t, BNode) else t for t in triple) for triple in graph]
        method = CANONICAL_LABELS_VERSION
    return sorted(' '.join(term.n3() for term in triple) + ' .\n' for triple in triples), method


def _canonical_document(graph):
    """The canonical Turtle text of ``graph`` and the blank-node labelling method used."""
    # Namespace bindings are content of S (Text2SHACL reads prefixes from the graph); sorted, so that the same
    # triples and bindings give the same text whatever the binding order.
    prefixes = [f'@prefix {prefix}: <{namespace}> .\n' for prefix, namespace in sorted(graph.namespaces())]
    lines, method = _canonical_lines(graph)
    return ''.join(prefixes) + '\n' + ''.join(lines), method


def _restore_graph(store, identifier):
    # rdflib's default pickle reducer reconstructs Graph() with automatic
    # namespace binding. Use its public constructor with bindings disabled.
    return Graph(store=store, identifier=identifier, bind_namespaces='none')


def _reduce_graph(graph):
    return _restore_graph, (graph.store, graph.identifier)


def _pickle_graph(graph):
    buffer = io.BytesIO()
    writer = pickle.Pickler(buffer, protocol=pickle.HIGHEST_PROTOCOL)
    writer.dispatch_table = {Graph: _reduce_graph}
    writer.dump(graph)
    return buffer.getvalue()


@dataclass(frozen=True)
class PreparedOntology:
    identity: str
    directory: Path
    manifest: dict
    document_text: str
    reused: bool
    rebuilt_reason: Optional[str]
    _graph_bytes: bytes = field(repr=False)
    _catalog_bytes: bytes = field(repr=False)
    # The graph deserialized during validation, handed over once to the shared parse (never to two owners).
    _validated: dict = field(default_factory=dict, repr=False, compare=False)

    def graph(self) -> Graph:
        return pickle.loads(self._graph_bytes)

    def catalog(self) -> OntologyCatalog:
        return pickle.loads(self._catalog_bytes)

    def register_shared(self, filename: str = 'ontology.ttl', format_hint: str = 'turtle') -> tuple:
        key = (_sha(self.document_text.encode('utf-8')), filename or '', format_hint or '')
        SHARED_ONTOLOGIES.get(key, lambda: self._validated.pop('graph', None) or self.graph())
        # The verified catalog serves every agent of the process (no rebuild from the graph).
        from text2shacl.ontology.resources import register
        register(key, 'catalog', self.catalog())
        # The entry itself, so the run finds this ontology's vector index (text2shacl.ontology.embeddings.vector_resources).
        register(key, 'prepared', self)
        return key


class OntologyStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def _identity(self, identity):
        if not isinstance(identity, str) or not re.fullmatch(r'ont-[0-9a-f]{64}', identity):
            raise OntologyStoreError(f'{identity!r}: invalid ontology identity')
        return self.root / identity

    def _validate(self, identity, reused=True, reason=None):
        directory = self._identity(identity)
        try:
            manifest = json.loads((directory / 'manifest.json').read_bytes())
            if manifest['identity'] != identity:
                raise ValueError('manifest identity differs from directory identity')
            if manifest['store_version'] != STORE_VERSION:
                raise ValueError('store_version mismatch')
            if manifest['catalog']['schema_version'] != CATALOG_SCHEMA_VERSION:
                raise ValueError('catalog schema_version mismatch')
            if manifest['versions'] != _versions():
                raise ValueError('python/rdflib versions mismatch')
            if manifest['loader']['identity'] != identity:
                raise ValueError('loader identity mismatch')
            if manifest['document']['file'] != 'ontology.ttl' or manifest['document']['format'] != 'turtle':
                raise ValueError('canonical document metadata mismatch')
            # S depends on the blank-node labelling algorithm: an entry built by another one is rebuilt, so
            # every store keeps producing the same S for the same identity.
            if manifest['document'].get('bnode_labelling') not in (CANONICAL_LABELS_VERSION, 'rdflib-rgda1'):
                raise ValueError('blank-node labelling version mismatch')
            artifacts = {}
            for filename, metadata in [('ontology.ttl', 'document'), ('graph.pickle', 'graph_pickle'),
                                       ('catalog.pickle', 'catalog')]:
                data = (directory / filename).read_bytes()
                if _sha(data) != manifest[metadata]['sha256']:
                    raise ValueError(f'{filename}: sha256 mismatch')
                artifacts[filename] = data
            if len(artifacts['ontology.ttl']) != manifest['document']['bytes']:
                raise ValueError('ontology.ttl: byte count mismatch')
            # All digests are checked before either pickle is interpreted.
            graph = pickle.loads(artifacts['graph.pickle'])
            catalog = pickle.loads(artifacts['catalog.pickle'])
            if not isinstance(graph, Graph) or len(graph) != manifest['document']['triples']:
                raise ValueError('graph.pickle: graph/triple count mismatch')
            if not isinstance(catalog, OntologyCatalog) or len(catalog) != manifest['catalog']['entities']:
                raise ValueError('catalog.pickle: catalog/entity count mismatch')
            if catalog.schema_version != CATALOG_SCHEMA_VERSION:
                raise ValueError('catalog.pickle: schema mismatch')
            return PreparedOntology(identity, directory, manifest, artifacts['ontology.ttl'].decode('utf-8'),
                                    reused, reason, artifacts['graph.pickle'], artifacts['catalog.pickle'],
                                    {'graph': graph})
        except Exception as exc:
            raise OntologyStoreError(f'{directory}: invalid entry: {exc}') from exc

    def _quarantine(self, directory):
        target = self.root / f'.invalid-{directory.name}-{time.time_ns()}-{uuid.uuid4().hex}'
        try:
            os.rename(directory, target)
            self._sync_root()
        except FileNotFoundError:
            pass
        return target

    def _sync_root(self):
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def open(self, identity: str) -> PreparedOntology:
        directory = self._identity(identity)
        if not directory.exists():
            raise OntologyStoreError(f'{directory}: no existing entry')
        try:
            with (self.root / f'.lock-{identity}').open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    return self._validate(identity)
                except OntologyStoreError:
                    self._quarantine(directory)
                    raise
        except OSError as exc:
            raise OntologyStoreError(f'{directory}: {exc}') from exc

    def prepare(self, spec: OntologySpec) -> PreparedOntology:
        identity = ontology_identity(spec)
        directory = self._identity(identity)
        temporary = None
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with (self.root / f'.lock-{identity}').open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                reason = None
                if directory.exists():
                    try:
                        return self._validate(identity)
                    except OntologyStoreError as exc:
                        reason = str(exc)
                        self._quarantine(directory)
                start = time.perf_counter()
                loaded = load_ontology(spec)
                if loaded.identity != identity:
                    raise OntologyStoreError(f'{identity}: inputs changed before build')
                loaded_seconds = time.perf_counter() - start
                then = time.perf_counter()
                text, labelling = _canonical_document(loaded.graph)
                canonical_seconds = time.perf_counter() - then
                then = time.perf_counter()
                graph = Graph(bind_namespaces='none').parse(data=text, format='turtle')
                catalog = build_ontology_catalog(graph)
                # MappingProxyType is not pickleable. Preserve the catalog class,
                # settings and every record with a plain private backing dict.
                catalog = replace(catalog, _entities=dict(catalog))
                artifacts = {'ontology.ttl': text.encode('utf-8'),
                             'graph.pickle': _pickle_graph(graph),
                             'catalog.pickle': pickle.dumps(catalog, protocol=pickle.HIGHEST_PROTOCOL)}
                manifest = {'store_version': STORE_VERSION, 'identity': identity, 'loader': loaded.manifest(),
                            'document': {'file': 'ontology.ttl', 'format': 'turtle', 'bnode_labelling': labelling,
                                         'sha256': _sha(artifacts['ontology.ttl']), 'bytes': len(artifacts['ontology.ttl']),
                                         'triples': len(graph)},
                            'graph_pickle': {'sha256': _sha(artifacts['graph.pickle'])},
                            'catalog': {'schema_version': CATALOG_SCHEMA_VERSION, 'entities': len(catalog),
                                        'sha256': _sha(artifacts['catalog.pickle'])},
                            'versions': _versions(), 'build_seconds': {'load': loaded_seconds,
                                'canonical': canonical_seconds, 'parse_catalog_pickle': time.perf_counter() - then,
                                'total': time.perf_counter() - start}}
                if ontology_identity(spec) != identity:
                    raise OntologyStoreError(f'{identity}: inputs changed during build')
                artifacts['manifest.json'] = (json.dumps(manifest, sort_keys=True, indent=2) + '\n').encode('utf-8')
                temporary = Path(tempfile.mkdtemp(prefix=f'.tmp-{identity}-{os.getpid()}-', dir=self.root))
                for filename, data in artifacts.items():
                    with (temporary / filename).open('wb') as handle:
                        handle.write(data)
                        handle.flush()
                        os.fsync(handle.fileno())
                fd = os.open(temporary, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                try:
                    os.rename(temporary, directory)
                except OSError:
                    # Even a builder that ignores flock cannot overwrite a
                    # published nonempty directory. Validate the winning entry.
                    if not directory.exists():
                        raise
                    return self._validate(identity, reason=reason)
                self._sync_root()
                return self._validate(identity, reused=False, reason=reason)
        except OntologyStoreError:
            raise
        except Exception as exc:
            raise OntologyStoreError(f'{identity}: preparation failed: {exc}') from exc
        finally:
            if temporary is not None and temporary.exists():
                shutil.rmtree(temporary)
