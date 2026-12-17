"""Offline multi-document ontology loading and content-addressed specifications.

Relative RDF IRIs use a fixed, path-independent base. Imports are data until
explicitly mapped to local files. JSON-LD context references (including local
references and @import) are refused, so its parser cannot open another source.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Mapping, Optional, Tuple

import rdflib
from rdflib import BNode, Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from text2shacl.ontology.catalog import CATALOG_SCHEMA_VERSION

LOADER_VERSION = 'ontology_loader/1'
_FORMATS = frozenset(('turtle', 'xml', 'nt', 'nquads', 'trig', 'n3', 'json-ld'))
_BASE = 'https://text2shacl.invalid/ontology/'


class OntologyLoadError(ValueError):
    """Invalid specification, local source, syntax, or import policy."""


@dataclass(frozen=True)
class OntologyDocument:
    path: str
    format: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.path, str) or not self.path:
            raise OntologyLoadError(f'document path {self.path!r}: expected a nonempty string')
        if self.format is not None and self.format not in _FORMATS:
            raise OntologyLoadError(f'{self.path}: unsupported declared format {self.format!r}')


@dataclass(frozen=True)
class OntologySpec:
    name: str
    documents: Tuple[OntologyDocument, ...]
    base_dir: str = '.'
    imports: str = 'local'
    import_map: Mapping[str, str] = field(default_factory=dict)
    unresolved_imports: str = 'record'

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise OntologyLoadError(f'spec {self.name!r}: name must be nonempty')
        if not isinstance(self.documents, (tuple, list)) or not self.documents or not all(
                isinstance(d, OntologyDocument) for d in self.documents):
            raise OntologyLoadError(f'{self.name}: documents must be a nonempty sequence of OntologyDocument')
        if not isinstance(self.base_dir, str) or not self.base_dir:
            raise OntologyLoadError(f'{self.name}: invalid base_dir {self.base_dir!r}')
        if self.imports not in ('none', 'local') or self.unresolved_imports not in ('record', 'error'):
            raise OntologyLoadError(f'{self.name}: invalid import policy {self.imports!r}/{self.unresolved_imports!r}')
        if not isinstance(self.import_map, Mapping) or not all(
                isinstance(k, str) and k and isinstance(v, str) and v for k, v in self.import_map.items()):
            raise OntologyLoadError(f'{self.name}: import_map must map IRI strings to local path strings')
        object.__setattr__(self, 'documents', tuple(self.documents))
        object.__setattr__(self, 'import_map', dict(self.import_map))

    @classmethod
    def from_mapping(cls, data, base_dir):
        try:
            if not isinstance(data, Mapping):
                raise ValueError('expected a mapping')
            allowed = {'name', 'documents', 'imports', 'import_map', 'unresolved_imports'}
            if set(data) - allowed:
                raise ValueError(f'unknown fields: {sorted(set(data) - allowed)}')
            docs = data['documents']
            if not isinstance(docs, (list, tuple)):
                raise ValueError('documents must be a sequence')
            documents = []
            for doc in docs:
                if not isinstance(doc, Mapping) or set(doc) - {'path', 'format'}:
                    raise ValueError(f'invalid document {doc!r}')
                documents.append(OntologyDocument(**doc))
            return cls(data['name'], tuple(documents), str(base_dir), data.get('imports', 'local'),
                       data.get('import_map', {}), data.get('unresolved_imports', 'record'))
        except (KeyError, TypeError, ValueError) as exc:
            raise OntologyLoadError(f'spec {data!r}: {exc}') from exc

    def to_mapping(self):
        return {'name': self.name, 'documents': [asdict(d) for d in self.documents],
                'imports': self.imports, 'import_map': dict(sorted(self.import_map.items())),
                'unresolved_imports': self.unresolved_imports}


_TEXT_SUFFIXES = {'.ttl': 'turtle', '.nt': 'nt', '.nq': 'nquads', '.trig': 'trig', '.n3': 'n3',
                  '.jsonld': 'json-ld'}


def detect_format(data: bytes, path: str) -> str:
    """Bytes that no text syntax can start with decide (an XML declaration, comment or DOCTYPE; ``{`` outside
    TriG/N3); then an unambiguous text-syntax extension; then, only without one, a leading ``[`` (JSON-LD) or an
    XML start tag (``<rdf:RDF>``: ambiguous with a Turtle IRI such as ``<urn:s>``, so never over a text
    extension); otherwise turtle."""
    suffix = Path(path).suffix.lower()
    text = _TEXT_SUFFIXES.get(suffix)
    stripped = data.removeprefix(b'\xef\xbb\xbf').lstrip()
    if stripped.startswith((b'<?xml', b'<!--', b'<!DOCTYPE')):
        return 'xml'
    if stripped.startswith(b'{') and text not in ('trig', 'n3'):
        return 'json-ld'
    if text is not None:
        return text
    if stripped.startswith(b'['):
        return 'json-ld'
    if re.match(rb'<[A-Za-z_][\w.-]*(?::[A-Za-z_][\w.-]*)?(?:\s|/?>)', stripped):
        return 'xml'
    return 'turtle'


def _path(spec, path):
    return (Path(spec.base_dir) / path).resolve()


def _relative(spec, path):
    return Path(os.path.relpath(path, Path(spec.base_dir).resolve())).as_posix()


def _read(path):
    try:
        data = path.read_bytes()
    except (OSError, ValueError) as exc:
        raise OntologyLoadError(f'{path}: cannot read local file: {exc}') from exc
    if not data.removeprefix(b'\xef\xbb\xbf').strip():
        raise OntologyLoadError(f'{path}: empty ontology file')
    return data


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def ontology_identity(spec: OntologySpec) -> str:
    documents, seen = [], set()
    for doc in spec.documents:
        path = _path(spec, doc.path)
        if path in seen:
            raise OntologyLoadError(f'{path}: duplicate document path')
        seen.add(path)
        data = _read(path)
        # The effective format (declared, or detected from the bytes and the extension), not only the declared one.
        documents.append({'sha256': _sha(data), 'declared_format': doc.format,
                          'format': doc.format or detect_format(data, str(path))})
    mapped = []
    if spec.imports == 'local':
        for iri, path in sorted(spec.import_map.items()):
            try:
                data = _read(_path(spec, path))
                mapped.append({'iri': iri, 'sha256': _sha(data), 'format': detect_format(data, str(path))})
            except OntologyLoadError as exc:
                raise OntologyLoadError(f'import {iri}: {exc}') from exc
    payload = {'LOADER_VERSION': LOADER_VERSION, 'CATALOG_SCHEMA_VERSION': CATALOG_SCHEMA_VERSION,
               'documents': documents, 'imports': spec.imports, 'unresolved_imports': spec.unresolved_imports,
               'import_map': mapped}
    return 'ont-' + _sha(json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8'))


@dataclass(frozen=True)
class SourceRecord:
    path: str
    role: str
    sha256: str
    bytes: int
    format: str
    format_source: str
    triples: int
    ontology_iris: tuple
    imports: tuple


@dataclass(frozen=True)
class LoadedOntology:
    spec: OntologySpec
    identity: str
    graph: Graph
    sources: tuple
    imports: tuple
    namespace_conflicts: tuple
    complete: bool

    def manifest(self) -> dict:
        classes = set()
        properties = set()
        for kind in (OWL.Class, RDFS.Class):
            classes.update(self.graph.subjects(RDF.type, kind))
        for kind in (RDF.Property, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty,
                     OWL.FunctionalProperty, OWL.InverseFunctionalProperty, OWL.TransitiveProperty,
                     OWL.SymmetricProperty, OWL.AsymmetricProperty, OWL.ReflexiveProperty, OWL.IrreflexiveProperty):
            properties.update(self.graph.subjects(RDF.type, kind))
        return {'identity': self.identity, 'loader_version': LOADER_VERSION, 'rdflib_version': rdflib.__version__,
                'sources': [asdict(source) for source in self.sources], 'imports': [dict(r) for r in self.imports],
                'namespace_conflicts': [dict(c) for c in self.namespace_conflicts], 'complete': self.complete,
                'totals': {'triples': len(self.graph), 'classes': len(classes), 'properties': len(properties)}}


def _check_contexts(value, path):
    if isinstance(value, dict):
        for key, child in value.items():
            if key == '@context':
                def context(item):
                    if isinstance(item, str):
                        raise OntologyLoadError(f'{path}: JSON-LD external @context refused: {item}')
                    if isinstance(item, list):
                        for element in item:
                            context(element)
                context(child)
            if key == '@import':
                raise OntologyLoadError(f'{path}: JSON-LD @import refused: {child}')
            _check_contexts(child, path)
    elif isinstance(value, list):
        for child in value:
            _check_contexts(child, path)


def load_ontology(spec: OntologySpec) -> LoadedOntology:
    identity = ontology_identity(spec)
    union = Graph(bind_namespaces='none')
    sources, conflicts, import_records = [], [], []
    loaded_paths, known_iris, prefixes, namespaces = {}, {}, {}, set()

    def add(path, role, declared=None):
        data = _read(path)
        fmt = declared if declared is not None else detect_format(data, str(path))
        graph = Graph(bind_namespaces='none')
        try:
            if fmt == 'json-ld':
                _check_contexts(json.loads(data), path)
            # Refuse external XML entities/DTDs rather than relying on SAX defaults.
            if fmt == 'xml' and re.search(rb'<!\s*(?:DOCTYPE|ENTITY)\b[^>]*\b(?:SYSTEM|PUBLIC)\b', data, re.I):
                raise OntologyLoadError(f'{path}: external XML DTD/entity refused')
            graph.parse(data=data, format=fmt, publicID=_BASE)
        except Exception as exc:
            raise OntologyLoadError(f'{path}: could not parse format {fmt}: {exc}') from exc
        # TriG/N-Quads may put statements in named contexts; this API returns their union.
        triples = {triple for triple, contexts in graph.store.triples((None, None, None), None)}
        flat = Graph(bind_namespaces='none')
        for triple in triples:
            flat.add(triple)
        iri_set, declared_imports = set(), set()
        for header in flat.subjects(RDF.type, OWL.Ontology):
            if isinstance(header, URIRef):
                iri_set.add(str(header))
            iri_set.update(str(v) for v in flat.objects(header, OWL.versionIRI) if isinstance(v, URIRef))
        # Every owl:imports statement counts, whether or not its subject is typed owl:Ontology.
        declared_imports.update(str(v) for v in flat.objects(None, OWL.imports))
        relative = _relative(spec, path)
        for prefix, namespace in graph.namespaces():
            prefix, namespace = prefix or '', str(namespace)
            if prefix in prefixes and prefixes[prefix] != namespace:
                conflicts.append({'prefix': prefix, 'kept': prefixes[prefix], 'ignored': namespace, 'source': relative})
            elif namespace not in namespaces:
                prefixes[prefix] = namespace
                namespaces.add(namespace)
                union.bind(prefix, URIRef(namespace), override=False, replace=False)
        bnodes = {}
        for triple in triples:
            union.add(tuple(bnodes.setdefault(term, BNode()) if isinstance(term, BNode) else term for term in triple))
        record = SourceRecord(relative, role, _sha(data), len(data), fmt,
                              'declared' if declared is not None else 'detected', len(triples),
                              tuple(sorted(iri_set)), tuple(sorted(declared_imports)))
        sources.append(record)
        loaded_paths[path] = record
        for iri in sorted(iri_set):
            known_iris.setdefault(iri.rstrip('#/'), relative)
        return record

    for document in spec.documents:
        add(_path(spec, document.path), 'document', document.format)
    pending = sorted({iri for source in sources for iri in source.imports})
    seen_imports = set()
    while pending:
        following = set()
        for iri in pending:
            if iri in seen_imports:
                continue
            seen_imports.add(iri)
            record = {'iri': iri}
            if spec.imports == 'none':
                record['status'] = 'not_followed'
            elif iri.rstrip('#/') in known_iris:
                record.update(status='satisfied_by_document', path=known_iris[iri.rstrip('#/')])
            elif iri in spec.import_map:
                path = _path(spec, spec.import_map[iri])
                source = loaded_paths.get(path)
                if source is None:
                    try:
                        source = add(path, 'import')
                    except OntologyLoadError as exc:
                        raise OntologyLoadError(f'import {iri}: {exc}') from exc
                    following.update(source.imports)
                record.update(status='satisfied_by_document' if source.role == 'document' else 'resolved_by_map',
                              path=source.path)
            else:
                record['status'] = 'unresolved'
            import_records.append(record)
        pending = sorted(following - seen_imports)
    unresolved = [r['iri'] for r in import_records if r['status'] == 'unresolved']
    if unresolved and spec.unresolved_imports == 'error':
        raise OntologyLoadError(f'{spec.name}: unresolved imports: {", ".join(unresolved)}')
    # Detect a source changing while this snapshot was being assembled.
    if ontology_identity(spec) != identity:
        raise OntologyLoadError(f'{spec.name}: source files changed during loading')
    return LoadedOntology(spec, identity, union, tuple(sources), tuple(import_records), tuple(conflicts), not unresolved)
