"""Offline /5/6 contracts. Run with the text2shacl Python and -B.

Every provider is fake; all persistent artifacts live in a TemporaryDirectory.
FAIL lines remain failures (including known defects); no expected-failure masking.
"""
from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = TEST_ROOT
sys.dont_write_bytecode = True
# Set before importing Text2SHACL; never consult the user's persistent cache.
REPORT_DIR = Path('/tmp/text2shacl-cx-test-20261204')
REPORT_DIR.mkdir(parents=True, exist_ok=True)
_SANDBOX = tempfile.TemporaryDirectory(prefix='fixtures-', dir=REPORT_DIR)
BASE = Path(_SANDBOX.name)
os.environ['TEXT2SHACL_EMBEDDING_CACHE'] = str(BASE / 'embedding-cache')
os.environ['TEXT2SHACL_ONTOLOGY_STORE'] = str(BASE / 'ontology-store')

import numpy as np
from rdflib import BNode, Graph, Namespace
from rdflib.namespace import OWL, RDF
from rdflib.compare import isomorphic
from text2shacl.ontology.graph_cache import FrozenGraph, FrozenGraphError, SharedGraphCache
from text2shacl.ontology.catalog import build_ontology_catalog
from text2shacl.ontology.embeddings import representations as rep
from text2shacl.ontology.embeddings.embeddings import (
    DatabricksEmbeddingProvider, Embedder, EmbeddingCache, EmbeddingError,
    EmbeddingModelChanged, EmbeddingModelSpec, ProviderBatch, text_key, validate_vectors,
)
from text2shacl.ontology.loader import OntologyDocument, OntologySpec
from text2shacl.ontology.parsing import SHARED_ONTOLOGIES, shared_ontology_graph
from text2shacl.ontology import resources
from text2shacl.ontology.store import OntologyStore
from text2shacl.ontology.embeddings import vector_index as vi
from text2shacl.ontology.retrieval.candidates import build_exact_index, build_lexical_index
from text2shacl.ontology.retrieval.hybrid import (
    HybridConfig, HybridResources, HybridRetriever, HybridRetrievalError,
    VECTOR_CHANNELS, rrf, schema_neighbours,
)

EX = Namespace('https://cx-test.invalid/')
PREFIX = '''@prefix ex: <https://cx-test.invalid/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
'''
TTL = PREFIX + '''
ex:Animal a owl:Class ; rdfs:label "Animal"@en .
ex:Dog a owl:Class ; rdfs:label "Dog"@en ; rdfs:comment "A canine companion"@en ;
    rdfs:subClassOf ex:Animal, [ a owl:Restriction ; owl:onProperty ex:owner ; owl:hasValue ex:required ] .
ex:Person a owl:Class ; rdfs:label "Person" .
ex:owner a owl:ObjectProperty ; rdfs:label "owner" ; rdfs:domain ex:Dog ; rdfs:range ex:Person ;
    rdfs:comment "The person responsible for a dog" .
ex:age a owl:DatatypeProperty .
ex:annotation a owl:AnnotationProperty .
ex:generic a rdf:Property .
ex:FrenchOnly a owl:Class ; rdfs:label "SeulementFrancais"@fr ; rdfs:comment "TexteFrancais"@fr .
ex:Regional a owl:Class ; rdfs:label "Regional name"@en-GB .
ex:CHEBI_36371 a owl:Class ; rdfs:label "Chemical entity"@en .
ex:CHEBI_99999 a owl:Class .
ex:concept a owl:NamedIndividual, skos:Concept .
ex:schemeMember a owl:NamedIndividual ; skos:inScheme ex:scheme .
ex:enumeration a owl:Class ; owl:oneOf (ex:enumMember) .
ex:enumMember a owl:NamedIndividual .
ex:required a owl:NamedIndividual .
ex:ordinary a owl:NamedIndividual .
ex:datatype a rdfs:Datatype .
ex:Dog ex:undeclared ex:ordinary .
ex:TwinA a owl:Class ; rdfs:label "Shared name" .
ex:TwinB a owl:Class ; rdfs:label "Shared name" .
ex:Many a owl:Class ; rdfs:subClassOf ''' + ', '.join('ex:Parent%02d' % i for i in range(13)) + ' .\n' + '\n'.join(
    'ex:Parent%02d a owl:Class .' % i for i in range(13))

TOTAL = 0
FAILURES = []


def check(name, condition):
    global TOTAL
    TOTAL += 1
    good = bool(condition)
    print(('ok   ' if good else 'FAIL ') + name, flush=True)
    if not good:
        FAILURES.append(name)
    return good


def rejects(name, error, operation):
    try:
        operation()
    except error:
        return check(name, True)
    except Exception as exc:
        print('  unexpected %s: %s' % (type(exc).__name__, exc), flush=True)
    return check(name, False)


class FakeProvider:
    """Stable hashed bag of words; no random seeds, model libraries or network."""
    def __init__(self, dimensions=16, batch_size=3, fail_after=None):
        self.spec = EmbeddingModelSpec('fake', 'hashed-bow-v1', dimensions, 'Find a term')
        self.batch_size = batch_size
        self.calls = []
        self.successful = []
        self.version = 'fake-v1'
        self.fail_after = fail_after

    def vector(self, text):
        out = np.zeros(self.spec.dimensions, dtype=np.float32)
        for word in re.findall(r'\w+', text.lower()) or [text]:
            digest = hashlib.sha256(word.encode()).digest()
            out[int.from_bytes(digest[:4], 'big') % len(out)] += 1
        return out / np.linalg.norm(out)

    def embed(self, texts):
        self.calls.append(tuple(texts))
        if self.fail_after is not None and len(self.successful) >= self.fail_after:
            raise EmbeddingError('injected interruption')
        self.successful.append(tuple(texts))
        return ProviderBatch(np.array([self.vector(t) for t in texts]), self.version, len(texts))


def embedder_at(name, **kwargs):
    provider = FakeProvider(**kwargs)
    return provider, Embedder(provider, EmbeddingCache(BASE / name / 'cache.sqlite', provider.spec))


def representations_checks(graph, catalog):
    before = set(graph)
    result = rep.build_term_representations(catalog, graph)
    check('representations deterministic', result == rep.build_term_representations(catalog, graph))
    check('representation builder leaves graph unchanged', before == set(graph))
    records = {(r.uri, r.representation): r for r in result.records}
    def text(local, channel):
        return records.get((str(EX[local]), channel), NS(text='')).text
    check('representations never empty and always have provenance', all(r.text.strip() and r.provenance for r in result.records))
    check('lexical exists with a name', bool(text('Dog', 'lexical')))
    check('descriptive uses actual comment', text('Dog', 'descriptive') == 'A canine companion.')
    check('no invented descriptive or structural data', not text('Animal', 'descriptive') and not text('Animal', 'structural'))
    check('French-only label falls back to derived name', 'French' in text('FrenchOnly', 'lexical') and 'SeulementFrancais' not in text('FrenchOnly', 'lexical'))
    check('French-only definition excluded', not text('FrenchOnly', 'descriptive'))
    check('English regional and untagged literals included', 'Regional name' in text('Regional', 'lexical') and text('Person', 'lexical') == 'Person')
    check('opaque identifier dropped when labeled', '36371' not in text('CHEBI_36371', 'lexical') and 'Chemical entity' in text('CHEBI_36371', 'lexical'))
    check('opaque identifier retained without label', '99999' in text('CHEBI_99999', 'lexical'))
    for local in ('Dog', 'owner', 'age', 'annotation', 'generic', 'concept', 'schemeMember', 'enumMember', 'required'):
        check('eligible ' + local, getattr(result.eligibility.get(str(EX[local])), 'eligible', False))
    for local in ('ordinary', 'datatype', 'undeclared'):
        check('ineligible ' + local, not getattr(result.eligibility.get(str(EX[local])), 'eligible', False))
    check('blank nodes never terms', all(not str(r.uri).startswith('_:') and r.uri not in {str(n) for n in graph.all_nodes() if isinstance(n, BNode)} for r in result.records))
    check('structural domain and range', 'Domain: Dog' in text('owner', 'structural') and 'Range: Person' in text('owner', 'structural'))
    check('structural superclass', 'Subclass of: Animal' in text('Dog', 'structural'))
    check('bounded structural lists count omissions', '(+3 more)' in text('Many', 'structural'))
    return result


def embedding_checks():
    normalized = validate_vectors([[3, 4], [0, 7]], 2, 2)
    check('validate normalizes to float32 unit rows', normalized.dtype == np.float32 and np.allclose(normalized, [[.6, .8], [0, 1]]))
    for name, raw, count, dim in (
        ('count', [[1, 0]], 2, 2), ('dimension', [[1, 0]], 1, 3),
        ('NaN', [[float('nan'), 1]], 1, 2), ('zero', [[0, 0]], 1, 2),
        ('non-numeric', [['no', 1]], 1, 2), ('infinity', [[float('inf'), 1]], 1, 2),
    ):
        rejects('validate rejects ' + name, EmbeddingError, lambda: validate_vectors(raw, count, dim))
    p, e = embedder_at('persistent', batch_size=2)
    texts = ['alpha', 'beta', 'gamma', 'alpha', 'delta']
    vectors = e.embed_documents(texts)
    check('Embedder batches and deduplicates', list(map(len, p.calls)) == [2, 2] and np.array_equal(vectors[0], vectors[3]))
    p2 = FakeProvider(batch_size=2)
    e2 = Embedder(p2, EmbeddingCache(e.cache.path, p2.spec))
    check('cache persists across Embedder instances', np.array_equal(vectors, e2.embed_documents(texts)) and not p2.calls and e2.stats.cache_hits == len(texts))
    e2.embed_queries(['alpha'])
    check('query and document keys differ', text_key('query', 'alpha', p2.spec.query_instruction) != text_key('document', 'alpha') and len(e2.cache) == 5)
    check('query instruction exact format', p2.calls == [('Instruct: Find a term\nQuery:alpha',)])
    rejects('different dimension refuses existing cache file', EmbeddingError, lambda: EmbeddingCache(e.cache.path, replace(p.spec, dimensions=17)))
    p2.version = 'fake-v2'
    rejects('model version change refuses mixed session', EmbeddingModelChanged, lambda: e2.embed_documents(['new document']))
    p3 = FakeProvider()
    rejects('cached model version checked too', EmbeddingModelChanged, lambda: Embedder(p3, e.cache, expected_model_version='fake-v2').embed_documents(['alpha']))
    check('default cache stays in temporary directory', EmbeddingCache.default(p.spec).path.is_relative_to(BASE))

    spec = EmbeddingModelSpec('databricks', 'databricks-qwen3-embedding-0-6b', 2)
    def response(vectors):
        return NS(data=[NS(index=i, embedding=v) for i, v in enumerate(vectors)], model='mock-version', usage=NS(total_tokens=7))
    class StatusError(Exception):
        def __init__(self, status):
            self.status_code = status
    def provider(effects):
        from unittest.mock import Mock
        client = NS(embeddings=NS(create=Mock(side_effect=effects)))
        return DatabricksEmbeddingProvider(spec, client=client, min_interval=0, batch_size=2, max_attempts=3), client
    with patch('text2shacl.ontology.embeddings.embeddings.time.sleep') as sleep:
        db, client = provider([StatusError(429), response([[3, 4]])])
        batch = db.embed(['alpha'])
        check('fake Databricks 429 retries then succeeds', client.embeddings.create.call_count == 2 and db.retries == 1 and sleep.call_count == 1 and np.allclose(batch.vectors, [[.6, .8]]))
        check('Databricks preserves model version and tokens', batch.model_version == 'mock-version' and batch.tokens == 7)
        db, client = provider([StatusError(400)])
        rejects('Databricks 400 raises EmbeddingError', EmbeddingError, lambda: db.embed(['alpha']))
        check('Databricks 400 fails immediately', client.embeddings.create.call_count == 1 and db.retries == 0)
        for label, reply in (
            ('malformed', NS()), ('count', response([])), ('dimension', response([[1, 0, 0]])),
            ('NaN', response([[np.nan, 1]])), ('zero', response([[0, 0]])),
        ):
            db, client = provider([reply])
            rejects('Databricks rejects ' + label, EmbeddingError, lambda: db.embed(['alpha']))
            check('Databricks invalid ' + label + ' not retried', client.embeddings.create.call_count == 1)
        db, client = provider([response([[1, 0], [0, 1]]), response([[1, 1]])])
        Embedder(db).embed_documents(['one', 'two', 'three'])
        check('Databricks receives at most batch_size inputs', [len(c.kwargs['input']) for c in client.embeddings.create.call_args_list] == [2, 1])


def verify_index(name, index):
    files = index.manifest['files']
    check(name + ' all expected files', set(files) == {'rows.json', 'texts.jsonl', 'lexical.npy', 'descriptive.npy', 'structural.npy'} and (index.directory / 'manifest.json').is_file())
    check(name + ' every published hash matches', all(hashlib.sha256((index.directory / f).read_bytes()).hexdigest() == digest for f, digest in files.items()))
    rows = json.loads((index.directory / 'rows.json').read_text())
    texts = [json.loads(line) for line in (index.directory / 'texts.jsonl').read_text().splitlines()]
    check(name + ' rows counts and text hashes align', all(
        len(rows[r]) == index.manifest['counts'][r] == len(index.matrices[r]) and
        [(t['uri'], t['kind'], hashlib.sha256(t['text'].encode()).hexdigest()) for t in texts if t['representation'] == r] == [tuple(row) for row in rows[r]]
        for r in rep.REPRESENTATIONS))
    check(name + ' matrices immutable and unit', all(not m.flags.writeable and np.allclose(np.linalg.norm(m, axis=1), 1) for m in index.matrices.values()))


def vector_checks(prepared, representations):
    p, e = embedder_at('index-main')
    index = vi.ensure_vector_index(prepared, e)
    check('index cold build', not index.reused and bool(p.calls))
    verify_index('index build', index)
    p2, e2 = embedder_at('index-reopen')
    opened = vi.open_vector_index(prepared, e2)
    reused = vi.ensure_vector_index(prepared, e2)
    check('index reopen and ensure reused with zero calls', opened.key == index.key == reused.key and opened.reused and reused.reused and not p2.calls)
    p3, e3 = embedder_at('index-dimension', dimensions=17)
    check('different dimension has no old index', vi.open_vector_index(prepared, e3) is None)
    changed = vi.ensure_vector_index(prepared, e3)
    check('dimension change invalidates key', changed.key != index.key)
    # Explicit representation contracts support controlled template invalidation.
    changed_reps = replace(representations, template_version='term-representations/CX-TEST')
    changed_template = vi.ensure_vector_index(prepared, e, representations=changed_reps)
    check('template contract change invalidates key', changed_template.key != index.key)
    with patch.object(rep, 'TEMPLATE_VERSION', 'term-representations/CX-MONKEYPATCH'):
        patched = vi.ensure_vector_index(prepared, e)
        check('template version constant invalidates index key', patched.key != index.key)
    (index.directory / 'lexical.npy').write_bytes(b'interrupted or corrupted npy')
    rejects('corrupt npy rejected by open', vi.VectorIndexError, lambda: vi.open_vector_index(prepared, e))
    before_calls = len(p.calls)
    rebuilt = vi.ensure_vector_index(prepared, e)
    check('corrupt npy quarantined and rebuilt through cache', not rebuilt.reused and len(p.calls) == before_calls and bool(list(index.directory.parent.glob('.invalid-' + index.key + '-*'))))
    verify_index('index rebuilt', rebuilt)
    text_path = rebuilt.directory / 'texts.jsonl'
    saved = text_path.read_bytes()
    try:
        text_path.write_bytes(b'corrupted text provenance\n')
        rejects('corrupted texts.jsonl hash rejected on open', vi.VectorIndexError, lambda: vi.open_vector_index(prepared, e))
    finally:
        text_path.write_bytes(saved)

    # Use another space so no published index can bypass the injected interruption.
    pf, ef = embedder_at('index-resume', dimensions=18, batch_size=2, fail_after=2)
    rejects('interrupted index build raises', EmbeddingError, lambda: vi.ensure_vector_index(prepared, ef))
    completed_texts = {t for batch in pf.successful for t in batch}
    check('interruption commits completed batches', len(ef.cache) == len(completed_texts) == 4)
    check('interruption publishes no partial index', vi.open_vector_index(prepared, ef) is None)
    pr = FakeProvider(dimensions=18, batch_size=2)
    er = Embedder(pr, EmbeddingCache(ef.cache.path, pr.spec))
    resumed = vi.ensure_vector_index(prepared, er)
    requested = [t for batch in pr.calls for t in batch]
    expected = {r.text for r in representations.records} - completed_texts
    check('resume requests only and all missing texts', set(requested) == expected and len(requested) == len(expected) and not completed_texts.intersection(requested))
    verify_index('index resumed', resumed)

    gate = threading.Barrier(2)
    def builder(n):
        provider, emb = embedder_at('concurrent-%d' % n, dimensions=19, batch_size=2)
        gate.wait(timeout=10)
        built = vi.ensure_vector_index(prepared, emb)
        return built, provider
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(builder, n) for n in range(2)]
        pair = [f.result(timeout=20) for f in futures]
    check('concurrent builders publish one consistent index', pair[0][0].key == pair[1][0].key and pair[0][0].manifest == pair[1][0].manifest and sorted(i.reused for i, _ in pair) == [False, True])
    check('concurrent loser never calls provider', sorted(bool(provider.calls) for _, provider in pair) == [False, True])
    verify_index('index concurrent', pair[0][0])

    # A directly constructed index isolates exact numeric search semantics.
    rows = {'lexical': ((str(EX.A), 'class'), (str(EX.B), 'property'), (str(EX.C), 'class'), (str(EX.D), 'property'))}
    toy = vi.VectorIndex('toy', BASE, {}, rows, {'lexical': np.array([[1, 0], [.6, .8], [.6, -.8], [-1, 0]], dtype=np.float32)}, False)
    found = toy.search(np.array([1, 0]), 'lexical')
    check('search exact cosine order and URI ties', [u for u, _ in found] == [str(EX[x]) for x in 'ABCD'] and np.allclose([s for _, s in found], [1, .6, .6, -1]))
    check('search kind filter', [u for u, _ in toy.search([1, 0], 'lexical', kinds={'property'})] == [str(EX.B), str(EX.D)])
    for k in (1, 2, 20):
        check('search k bound %d' % k, len(toy.search([1, 0], 'lexical', k=k)) == min(k, 4))
    check('search empty kind filter', toy.search([1, 0], 'lexical', kinds=set()) == [])
    return rebuilt, e


def resource_checks(prepared):
    resources.clear()
    SHARED_ONTOLOGIES.clear()
    graph = shared_ontology_graph(TTL, 'cx.ttl', format_hint='turtle', read_only=True)
    first = resources.ontology_catalog(graph)
    second_graph = shared_ontology_graph(TTL, 'cx.ttl', format_hint='turtle', read_only=True)
    second = resources.ontology_catalog(second_graph)
    check('tagged read-only catalog built once then reused', first is second and second_graph is graph and resources.stats().get('catalog:built') == 1 and resources.stats().get('catalog:reused') == 1)
    mutable = shared_ontology_graph(TTL, 'cx.ttl', format_hint='turtle')
    mutable.add((EX.New, RDF.type, OWL.Class))
    changed = resources.ontology_catalog(mutable)
    check('changed-length tagged graph gets fresh catalog', changed is not first and str(EX.New) in changed and str(EX.New) not in first)
    untagged = Graph().parse(data=TTL, format='turtle')
    a, b = resources.ontology_catalog(untagged), resources.ontology_catalog(untagged)
    check('untagged catalog never cached', a is not b and resources.stats().get('catalog:built_untagged') == 3)
    triple = (EX.New, RDF.type, OWL.Class)
    for name, operation in (
        ('add', lambda: graph.add(triple)), ('remove', lambda: graph.remove((None, None, None))),
        ('+=', lambda: graph.__iadd__(untagged)), ('parse', lambda: graph.parse(data=PREFIX + 'ex:x a owl:Class .', format='turtle')),
    ):
        rejects('FrozenGraph refuses ' + name, FrozenGraphError, operation)
    check('FrozenGraph queries allowed', len(list(graph.query('SELECT ?s WHERE { ?s a <http://www.w3.org/2002/07/owl#Class> }'))) > 0)
    extra = Graph()
    extra.add(triple)
    try:
        union = graph | extra
        union.add((EX.Another, RDF.type, OWL.Class))
        union_ok = set(graph) | {triple, (EX.Another, RDF.type, OWL.Class)} == set(union)
    except FrozenGraphError:
        union_ok = False
    check('FrozenGraph union allowed and mutable', union_ok)
    check('FrozenGraph serialize allowed', isomorphic(graph, Graph().parse(data=graph.serialize(format='turtle'), format='turtle')))
    restored = pickle.loads(pickle.dumps(graph))
    restored.add(triple)
    check('FrozenGraph pickle restores mutable independent Graph', type(restored) is Graph and triple in restored and triple not in graph and len(restored) == len(graph) + 1)
    cache = SharedGraphCache(maxsize=1)
    calls = []
    def parse():
        calls.append(1)
        return Graph().parse(data=PREFIX + 'ex:a a owl:Class .', format='turtle')
    view = cache.view('a', parse)
    check('SharedGraphCache.view same object and one parse', isinstance(view, FrozenGraph) and cache.view('a', parse) is view and len(calls) == 1)
    cache.view('b', parse)
    check('SharedGraphCache.view evicts LRU', 'a' not in cache and cache.view('a', parse) is not view and len(calls) == 3)
    resources.clear()
    SHARED_ONTOLOGIES.clear()
    prepared.register_shared()
    seeded_graph = shared_ontology_graph(prepared.document_text, 'ontology.ttl', format_hint='turtle', read_only=True)
    seeded = resources.ontology_catalog(seeded_graph)
    check('store register_shared seeds catalog with zero builds', dict(seeded) == dict(prepared.catalog()) and resources.stats().get('catalog:seeded') == 1 and resources.stats().get('catalog:built', 0) == 0 and resources.stats().get('catalog:reused') == 1)


def hybrid_checks(graph, catalog, index, embedder):
    exact, lexical = build_exact_index(catalog), build_lexical_index(catalog)
    neighbours = schema_neighbours(graph, catalog)
    resource = HybridResources(catalog, exact, lexical, index, embedder, neighbours)
    def retrieve(text, channels=('exact',), **kwargs):
        return HybridRetriever(resource, HybridConfig(channels=channels, **kwargs)).retrieve(text)
    scores = rrf({'a': ['x', 'y'], 'b': ['y', 'z']}, 10, {'a': 2})
    check('RRF toy formula and weights', np.isclose(scores['x'], 2 / 11) and np.isclose(scores['y'], 2 / 12 + 1 / 11) and np.isclose(scores['z'], 1 / 12))
    pinned = retrieve('Shared name', limit=1)
    check('all ambiguous exacts pinned beyond limit', pinned.uris() == [str(EX.TwinA), str(EX.TwinB)] and pinned.exact_status == 'ambiguous' and all(c.exact for c in pinned.candidates))
    check('unambiguous exact status', retrieve('owner').exact_status == 'unambiguous')
    check('no exact status', retrieve('zzzzzzzzzz').exact_status == 'none')
    mixed = retrieve('Dog', channels=('exact', 'lexical', 'vec_lexical'), depth=100, limit=1)
    check('exact match first across channels', mixed.candidates[0].uri == str(EX.Dog) and mixed.candidates[0].exact)
    check('dedup URI across channels with evidence', len(mixed.uris()) == len(set(mixed.uris())) and {'exact', 'lexical', 'vec_lexical'} <= set(mixed.candidates[0].channels))
    check('hybrid deterministic tie-break by URI', retrieve('Shared name', limit=None).uris() == pinned.uris())
    property_result = HybridRetriever(resource, HybridConfig(channels=VECTOR_CHANNELS, limit=None)).retrieve('owner', 'PROPERTY')
    check('PROPERTY filters every vector channel', bool(property_result.candidates) and all(any(t in ('object_property', 'datatype_property', 'annotation_property', 'rdf_property') for t in c.entity_types) for c in property_result.candidates))
    rejects('vector config without index raises', HybridRetrievalError, lambda: HybridRetriever(replace(resource, vector_index=None), HybridConfig(channels=('vec_lexical',))))
    rejects('vector config without embedder raises', HybridRetrievalError, lambda: HybridRetriever(replace(resource, embedder=None), HybridConfig(channels=('vec_lexical',))))
    with patch.object(embedder, 'embed_queries', side_effect=EmbeddingError('injected query failure')):
        rejects('query embedding failure never silently degrades', HybridRetrievalError, lambda: HybridRetriever(resource).retrieve('Dog'))

    # Real VectorIndex + Embedder, controlled fake query/document vectors: one
    # three-representation term, with exact numeric fusion expectations.
    dog = str(EX.Dog)
    one_rows = {r: ((dog, 'class'),) for r in rep.REPRESENTATIONS}
    one = vi.VectorIndex('controlled', BASE, {}, one_rows, {r: np.array([[1, 0]], dtype=np.float32) for r in rep.REPRESENTATIONS}, False)
    class QueryProvider(FakeProvider):
        def vector(self, text):
            return np.array([1, 0], dtype=np.float32)
    qp = QueryProvider(dimensions=2)
    qe = Embedder(qp, EmbeddingCache(BASE / 'hybrid-query.sqlite', qp.spec))
    controlled = replace(resource, vector_index=one, embedder=qe)
    for fusion, expected in (('flat', 3 / 61), ('grouped', 1 / 61), ('max', 1 / 61)):
        result = HybridRetriever(controlled, HybridConfig(channels=VECTOR_CHANNELS, vector_fusion=fusion)).retrieve('zzzzzzzzzz')
        check('vector fusion ' + fusion + ' exact score', result.uris() == [dog] and np.isclose(result.candidates[0].fused_score, expected, rtol=0, atol=1e-10))
    # 'zzzz...' shares no characters with the fixture's names: the actual
    # lexical engine must produce no candidates, without mocking its result.
    off = HybridRetriever(controlled, HybridConfig(channels=('exact', 'lexical'))).retrieve('zzzzzzzzzz')
    on = HybridRetriever(controlled, HybridConfig(channels=('exact', 'lexical', 'vec_lexical'))).retrieve('zzzzzzzzzz')
    check('embeddings alone change an otherwise empty retrieval', off.uris() == [] and on.uris() == [dog] and bool(qp.calls))
    check('neighbour graph domain and range', (str(EX.Dog), 'domain') in neighbours[str(EX.owner)] and (str(EX.Person), 'range') in neighbours[str(EX.owner)])
    check('neighbour graph superclass', (str(EX.Animal), 'superclass') in neighbours[dog])
    for seed, expected in (('owner', {str(EX.Dog), str(EX.Person)}), ('Dog', {str(EX.Animal)})):
        off = retrieve(seed, expansion=False, limit=None)
        on = retrieve(seed, expansion=True, expansion_seeds=1, limit=None)
        check('expansion off absent for ' + seed, not (expected & set(off.uris())) and 'expansion' not in off.channel_rankings)
        check('expansion adds schema neighbours for ' + seed, expected <= set(on.uris()) and all('expansion' in c.channels and any(r.startswith('expansion') for r in c.reasons) for c in on.candidates if c.uri in expected))


def main():
    started = time.monotonic()
    # An unexpected network operation is an immediate test error.
    with patch.object(socket.socket, 'connect', side_effect=AssertionError('network forbidden')), patch.object(socket, 'create_connection', side_effect=AssertionError('network forbidden')):
        graph = Graph().parse(data=TTL, format='turtle')
        catalog = build_ontology_catalog(graph)
        path = BASE / 'fixture.ttl'
        path.write_text(TTL, encoding='utf-8')
        prepared = OntologyStore(BASE / 'store').prepare(OntologySpec('CX-TEST', (OntologyDocument(str(path), 'turtle'),), str(BASE), imports='none'))
        representations = None
        index = embedder = None
        for name, operation in (
            ('representations', lambda: representations_checks(graph, catalog)),
            ('embeddings', embedding_checks),
            ('resources', lambda: resource_checks(prepared)),
        ):
            try:
                value = operation()
                if name == 'representations':
                    representations = value
            except Exception as exc:
                import traceback
                traceback.print_exc()
                check(name + ' section completed: ' + repr(exc), False)
        try:
            index, embedder = vector_checks(prepared, representations or rep.build_term_representations(catalog, graph))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            check('vector section completed: ' + repr(exc), False)
        if index is not None:
            try:
                hybrid_checks(graph, catalog, index, embedder)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                check('hybrid section completed: ' + repr(exc), False)
        else:
            check('hybrid prerequisites available', False)
    elapsed = time.monotonic() - started
    check('runtime below 60 seconds', elapsed < 60)
    print('elapsed %.3fs' % elapsed)
    print('\n%d checks, %s' % (TOTAL, 'FAILED' if FAILURES else 'all passed'), flush=True)
    for failure in FAILURES:
        print('FINDING: ' + failure, flush=True)
    return 1 if FAILURES else 0


if __name__ == '__main__':
    try:
        code = main()
    finally:
        _SANDBOX.cleanup()
    raise SystemExit(code)
