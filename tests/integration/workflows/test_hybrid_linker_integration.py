"""Offline integration contracts; run with the text2shacl Python and -B.

Only deterministic fake embeddings; all caches and inputs are temporary. Failures,
including production FINDINGs, remain failing checks and yield exit status 1.
"""
from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = TEST_ROOT
sys.dont_write_bytecode = True
_SANDBOX = tempfile.TemporaryDirectory(prefix='text2shacl-hybrid-test-')
BASE = Path(_SANDBOX.name)
os.environ['TEXT2SHACL_ONTOLOGY_STORE'] = str(BASE / 'store')
os.environ['TEXT2SHACL_EMBEDDING_CACHE'] = str(BASE / 'cache')
os.environ['TEXT2SHACL_ONTOLOGY_EMBEDDINGS'] = 'off'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import numpy as np
from rdflib import Graph, Namespace, URIRef
from text2shacl.ontology import resources
from text2shacl.ontology.parsing import shared_ontology_graph
from text2shacl.ontology.embeddings.embeddings import Embedder, EmbeddingCache, EmbeddingError, EmbeddingModelSpec, ProviderBatch
from text2shacl.ontology.embeddings.vector_resources import prepared_ontology, shared_vector_index, embeddings_disabled
from text2shacl.ontology.embeddings.vector_index import VectorIndexError
from text2shacl.ontology.retrieval.combination import combine_candidate_retrievals
from text2shacl.ontology.retrieval.hybrid import LinkerHybridPolicy, retrieve_linker_candidates
from text2shacl.understanding.linking.contracts import validate_candidate_set
from text2shacl.understanding.linking.runner import RetrievalPolicy, build_constraint_linking_runner
from text2shacl.config import load_run_config, RunConfigError, OntologyLinkerSettings
from text2shacl.config.schema import SemanticRetrievalSettings
from text2shacl.workflows.full.workflow import _linker_factory
from text2shacl.understanding.context import initial_retrieval as cr
from text2shacl.understanding.target_selection import selector as ts

EX = Namespace('https://cx-test2.invalid/')
TTL = '''@prefix ex: <https://cx-test2.invalid/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:TwinA a owl:Class; rdfs:label "Twin" .
ex:TwinB a owl:Class; rdfs:label "Twin" .
ex:Opaque a owl:Class; rdfs:label "Opaque"; rdfs:comment "quasar nebula pulsar" .
ex:Book a owl:Class; rdfs:label "Book" .
ex:Person a owl:Class; rdfs:label "Person" .
ex:author a owl:ObjectProperty; rdfs:label "author"; rdfs:domain ex:Book; rdfs:range ex:Person .
ex:age a owl:DatatypeProperty; rdfs:label "age" .
'''
CHECKS = []
FAILURES = []


def check(name, condition):
    good = bool(condition)
    CHECKS.append(good)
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
        print('unexpected exception:', repr(exc), flush=True)
    return check(name, False)


class FakeProvider:
    """SHA256 bag-of-words unit vectors; no model client exists."""
    def __init__(self):
        self.spec = EmbeddingModelSpec('fake', 'cx-test2-hashed-bow', 1024, '')
        self.batch_size = 8
        self.calls = []
        self.fail = False

    def vector(self, text):
        row = np.zeros(self.spec.dimensions, dtype=np.float32)
        for word in re.findall(r'\w+', text.lower()) or [text]:
            row[int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], 'big') % len(row)] += 1
        return row / np.linalg.norm(row)

    def embed(self, texts):
        self.calls.append(tuple(texts))
        if self.fail:
            raise EmbeddingError('injected query failure')
        return ProviderBatch(np.array([self.vector(t) for t in texts]), 'cx-test2-v1', len(texts))


def fixture():
    graph = shared_ontology_graph(TTL, 'x.ttl', format_hint='turtle', read_only=True)
    provider = FakeProvider()
    embedder = Embedder(provider, EmbeddingCache(BASE / 'fake.sqlite', provider.spec))
    return graph, provider, embedder


def resource_checks(graph, provider, embedder):
    key = resources.graph_key(graph)
    check('parser registers exact source', resources.lookup(key, 'source') == (TTL, 'x.ttl', 'turtle'))
    resources.register_once(key, 'source', ('wrong', '', ''))
    check('register_once preserves source', resources.lookup(key, 'source')[0] == TTL)
    prepared = prepared_ontology(graph)
    inline = BASE / 'store' / 'inline' / (hashlib.sha256(TTL.encode()).hexdigest() + '.ttl')
    check('inline content identical', inline.is_file() and inline.read_text() == TTL)
    check('prepared resource reused', prepared_ontology(graph) is prepared)
    index = shared_vector_index(graph, embedder)
    count = len(provider.calls)
    check('vector index cold build calls fake provider', count > 0)
    check('vector index reused without embedding', shared_vector_index(graph, embedder) is index and len(provider.calls) == count)
    check('find returns vector index', resources.find(graph, 'vector_index:') is index)
    check('find missing and untagged return None', resources.find(graph, 'absent:') is None and resources.find(Graph(), 'vector_index:') is None)
    registered = prepared.register_shared('prepared.ttl')
    check('store registers prepared resource', resources.lookup(registered, 'prepared') is prepared)
    seeded = shared_ontology_graph(prepared.document_text, 'prepared.ttl', format_hint='turtle', read_only=True)
    check('store prepared graph reuses entry', prepared_ontology(seeded) is prepared)
    rejects('untagged graph refused', VectorIndexError, lambda: shared_vector_index(Graph(), embedder))
    for value, expected in [('off', True), ('0', True), ('false', True), ('on', False), (None, False)]:
        with patch.dict(os.environ):
            if value is None:
                os.environ.pop('TEXT2SHACL_ONTOLOGY_EMBEDDINGS', None)
            else:
                os.environ['TEXT2SHACL_ONTOLOGY_EMBEDDINGS'] = value
            check('embedding switch ' + str(value), embeddings_disabled() is expected)


def mention(text):
    return {'mention_id': 'C1.M1', 'text': text, 'expected_kind': 'CLASS'}


def runner(graph, embedder=None, policy=None):
    # Retrieval never invokes these model roles; an accidental call fails loudly.
    class NoModel:
        def invoke(self, *args, **kwargs):
            raise AssertionError('real/model call forbidden')
    return build_constraint_linking_runner(graph, execution_id='cx-test2',
        ontology_ref={'snapshot_id': 'cx-test2', 'filename': 'x.ttl', 'format': 'turtle'},
        mention_model=NoModel(), linker_model=NoModel(), retrieval=RetrievalPolicy(lexical_limit=50, lexical_min_score=0.8, semantic_limit=None, semantic_min_score=None),
        vector_embedder=embedder, hybrid=policy)


def inspect_retrieval(label, combined, fusion, index, vector, exact_uris, candidate_limit=1):
    cs = combined.candidate_set
    check(label + ' CandidateSet validates', validate_candidate_set(cs) == cs)
    check(label + ' methods exactly once', sorted(m['method'] for m in cs['methods_run']) == ['exact', 'lexical', 'semantic'])
    candidates = cs['candidates']
    uris = {c['uri'] for c in candidates}
    check(label + ' all exact matches pinned', set(exact_uris) <= uris)
    check(label + ' non-exact limit', len(uris - set(exact_uris)) <= candidate_limit)
    evidence_ids = [r['evidence_id'] for r in combined.evidence]
    check(label + ' evidence unique sequential', evidence_ids == ['ev:cx-test2:' + str(n) for n in range(1, len(evidence_ids) + 1)])
    check(label + ' signals resolve evidence', all(s['evidence_id'] in evidence_ids for c in candidates for s in c['retrieval_evidence']))
    for c in candidates:
        signals = [s for s in c['retrieval_evidence'] if s['method'] == 'semantic']
        expected = {rep: dict(index.search(vector, rep, k=50, kinds={'class'})).get(c['uri']) for rep in ('lexical', 'descriptive', 'structural')}
        expected = {rep: score for rep, score in expected.items() if score is not None}
        actual = {re.search(r'repr:(\w+)', s['method_version']).group(1): s['score'] for s in signals if 'repr:' in s['method_version']}
        check(label + ' semantic representations and cosine ' + c['uri'], len(signals) == len(expected) and actual.keys() == expected.keys() and all(np.isclose(actual[r], expected[r]) and -1 <= actual[r] <= 1 for r in actual))
    kept = fusion['kept']
    check(label + ' fusion kept URIs', {r['uri'] for r in kept} == uris)
    check(label + ' fusion sequential exact first', [r['fused_rank'] for r in kept] == list(range(1, len(kept) + 1)) and [r['uri'] for r in kept[:len(exact_uris)]] == sorted(exact_uris))


def hybrid_checks(graph, provider, embedder):
    policy = LinkerHybridPolicy(candidate_limit=1)
    run = runner(graph, embedder, policy)
    m = mention('Twin')
    vector = embedder.embed_queries([m['text']])[0]
    ids = itertools.count(1)
    found = retrieve_linker_candidates(m, exact_index=run.resources.exact_index,
        lexical_index=run.resources.lexical_index, vector_index=run.resources.vector_index,
        query_vector=vector, policy=policy, new_evidence_id=lambda: 'ev:cx-test2:' + str(next(ids)),
        produced_by={'component': 'ontology_linker', 'request_id': None}, ontology_ref='cx-test2')
    combined = combine_candidate_retrievals([found.exact, found.lexical, found.semantic])
    inspect_retrieval('adapter', combined, found.fusion, run.resources.vector_index, vector, [str(EX.TwinA), str(EX.TwinB)])
    result = run.retrieve(m)
    # (CombinedRetrieval keeps its three-field contract: the fusion record is the runner's fusion_log)
    result_fusion = {k: v for k, v in run.fusion_log[-1].items() if k != 'mention_id'}
    inspect_retrieval('runner', result, result_fusion, run.resources.vector_index, vector, [str(EX.TwinA), str(EX.TwinB)])
    check('runner and adapter agree', result.candidate_set == combined.candidate_set and result.evidence == combined.evidence and result_fusion == found.fusion)
    check('runner fusion log', run.fusion_log == [{'mention_id': m['mention_id'], **found.fusion}])
    again = runner(graph, embedder, policy).retrieve(m)
    check('two independent runs equal', result == again)
    query = mention('quasar nebula pulsar')
    semantic_runner = runner(graph, embedder)
    semantic = semantic_runner.retrieve(query)
    semantic_fusion = {k: v for k, v in semantic_runner.fusion_log[-1].items() if k != 'mention_id'}
    lexical = runner(graph).retrieve(query)
    inspect_retrieval('definition query', semantic, semantic_fusion, run.resources.vector_index,
                      embedder.embed_queries([query['text']])[0], [], candidate_limit=10)
    check('definition-only term participates through embeddings', str(EX.Opaque) in {c['uri'] for c in semantic.candidate_set['candidates']} and str(EX.Opaque) not in {c['uri'] for c in lexical.candidate_set['candidates']})
    check('definition-only cosine is one', any(np.isclose(s['score'], 1) and 'repr:descriptive' in s['method_version'] for c in semantic.candidate_set['candidates'] if c['uri'] == str(EX.Opaque) for s in c['retrieval_evidence']))
    provider.fail = True
    try:
        rejects('query embedding failure propagates', EmbeddingError, lambda: run.retrieve(mention('uncached failing query')))
    finally:
        provider.fail = False


def config_checks(graph, provider, embedder):
    counter = itertools.count()
    def load(semantic=None, hybrid=None):
        # The in-run index's keys live in semantic.in_run, the hybrid policy's in ontology_linker.hybrid.
        doc = {'input': {'constraint': 'Every Book must have an author.', 'ontology': TTL},
               'inference': {'backend': 'databricks', 'model': 'offline-never-built'}}
        linker = {}
        if semantic is not None:
            linker['semantic'] = semantic
        if hybrid is not None:
            linker['hybrid'] = hybrid
        if linker:
            doc['ontology_linker'] = linker
        path = BASE / ('config-%d.json' % next(counter))
        path.write_text(json.dumps(doc))
        return load_run_config(str(path)).ontology_linker
    defaults = load()
    check('loaded default semantic vector enabled', defaults.semantic.enabled and defaults.semantic.source == 'vector_index')
    off = load({'enabled': False})
    check('loaded semantic disabled', off.semantic.enabled is False)
    in_run = {'backend': 'databricks', 'model': 'fake', 'limit': 3, 'min_score': .1}
    check('an in_run block of four keys selects in_run', load({'in_run': in_run}).semantic.source == 'in_run')
    for key in in_run:
        rejects('in_run requires ' + key, RunConfigError,
                lambda key=key: load({'in_run': {k: v for k, v in in_run.items() if k != key}}))
    rejects('the retired flat in-run keys are refused', RunConfigError, lambda: load(in_run))
    for key, value in [('candidate_limit', 1), ('depth', 50), ('rrf_k', 60), ('vector_fusion', 'grouped')]:
        rejects('disabled refuses hybrid.' + key, RunConfigError,
                lambda key=key, value=value: load({'enabled': False}, {key: value}))
        rejects('in_run refuses hybrid.' + key, RunConfigError,
                lambda key=key, value=value: load({'in_run': in_run}, {key: value}))
    rejects('candidate_limit exceeds depth refused', RunConfigError, lambda: load(None, {'candidate_limit': 3, 'depth': 2}))
    with patch.dict(os.environ, {'TEXT2SHACL_ONTOLOGY_EMBEDDINGS': 'off'}):
        check('factory environment channel recorded', _linker_factory(defaults).semantic_channel.startswith('disabled_by_environment'))
        factory = _linker_factory(defaults, embedder)
        check('factory injected Embedder channel', factory.semantic_channel == 'vector_index')
        check('factory configuration off channel', _linker_factory(off, embedder).semantic_channel == 'disabled_by_configuration')
        rejects('factory rejects non-Embedder', RunConfigError, lambda: _linker_factory(defaults, NS(embed=lambda texts: [])))
        request = NS(ontology=TTL, ontology_filename='x.ttl', ontology_format='turtle')
        wired = factory(request, 'cx-test2', {'ontology_mention_extractor': None, 'ontology_linker': None})
        check('runtime factory wires shared vector resources', wired.resources.query_embedder is embedder and wired.resources.vector_index is shared_vector_index(graph, embedder))
        check('runtime factory retrieves semantic candidates', any(m['method'] == 'semantic' for m in wired.retrieve(mention('quasar nebula pulsar')).candidate_set['methods_run']))
    check('schema semantic defaults agree', SemanticRetrievalSettings() == OntologyLinkerSettings().semantic)


def context_checks(graph, provider, embedder):
    terms = [{'full_iri': str(EX[name])} for name in ('TwinA', 'TwinB', 'Opaque', 'Book', 'Person', 'author', 'age')]
    small = cr.adaptive_vocabulary(terms, [], budget=len(terms))
    check('small vocabulary includes every class/property', {u for u, _ in small} == {t['full_iri'] for t in terms})
    check('small vocabulary reasons', all(r == 'whole_vocabulary' for _, r in small))
    check('small vocabulary characterization', [u for u, _ in small] == cr.small_vocabulary(terms, max_entities=len(terms)))
    # M1 linked, M2 and M3 unlinked; duplicate Book and existing Person.
    result = {'constraint_id': 'C1', 'links': [{'mention_id': 'C1.M1', 'outcome': 'linked', 'uri': str(EX.TwinA)}], 'evidence': []}
    for mid, names in [('C1.M1', ['TwinA', 'author', 'age']), ('C1.M2', ['Book', 'Opaque', 'Person']), ('C1.M3', ['TwinB', 'Book', 'age'])]:
        for n, name in enumerate(names):
            result['evidence'].append({'kind': 'retrieval_signal', 'mention_id': mid, 'uri': str(EX[name]), 'method': 'semantic', 'score': 1 - n * .1})
    present = [str(EX.Person)]
    alternatives = cr.retrieval_alternatives(result, exclude=present)
    expected = [str(EX[n]) for n in ('Book', 'TwinB', 'author', 'Opaque', 'age')]
    check('alternatives unlinked first and round robin', alternatives == expected)
    check('alternatives unique, linked and present excluded', len(alternatives) == len(set(alternatives)) and str(EX.TwinA) not in alternatives and not set(alternatives) & set(present))
    adaptive = cr.adaptive_vocabulary(terms, present, linking_result=result, budget=4)
    check('large vocabulary uses only bounded alternatives', adaptive == [(u, 'retrieval_alternative') for u in expected[:4]])
    check('large vocabulary no linking result yields none', cr.adaptive_vocabulary(terms, [], budget=2) == [])
    check('small vocabulary removes present', cr.adaptive_vocabulary(terms, present, budget=7) == [(u, r) for u, r in small if u not in present])
    seed = {'constraint_id': 'C1', 'anchors': [], 'unlinked_mentions': []}
    context = cr.retrieve_constraint_context(context_seed=seed, graph=graph, terms=terms, linking_result=result, vocabulary_budget=4)
    check('constraint context appends existing alternatives', [e['iri'] for e in context.context['entities']] == cr.retrieval_alternatives(result)[:4])
    check('appended alternatives exist with no anchor provenance', all((URIRef(e['iri']), None, None) in graph and not e['anchor_sources'] for e in context.context['entities']))


def t4_checks(graph, provider, embedder):
    # Revised by review after (D9 revised, 2026-12-04): T4 keeps the former reading — the class the subject
    # words name catalog-wide, then a linked property's declared domain — authorized only when it is exactly an offered
    # candidate (never a substitute: tests/test_target_fallback_authority A6). Redundant work removed: nothing is read
    # without offered classes; the scan is a shared token index. The earlier reuse-first rule was withdrawn.
    catalog = resources.ontology_catalog(graph)
    book, person = NS(uri=str(EX.Book)), NS(uri=str(EX.Person))
    linking = {'constraint_id': 'C1', 'mentions': []}
    before = len(ts.T4_READING_LOG)
    with patch.object(ts, 't4_reading', side_effect=AssertionError('unexpected reading')):
        check('T4 no offered class: nothing is read (nothing could be authorized)',
              ts.t4_target([], 'Every Book', graph, catalog, linking) is None)
    check('T4 no offered class leaves the reading log unchanged', len(ts.T4_READING_LOG) == before)
    check('T4 reading: the class the subject names', ts.t4_reading('Every Book', graph, catalog) == str(EX.Book))
    check('T4 reading: declared domain of a linked property when no class word matches',
          ts.t4_reading('astral focus', graph, catalog, [{'uri': str(EX.author)}]) == str(EX.Book))
    check('T4 reading: nothing when neither', ts.t4_reading('astral focus', graph, catalog) is None)
    check('T4 authorizes the reading when it is offered', ts.t4_target([person, book], 'Every Book', graph, catalog,
                                                                       linking) is book)
    check('T4 never substitutes another offered class for the reading',
          ts.t4_target([person], 'Every Book', graph, catalog, linking) is None)
    check('T4 logs each reading performed with the offered universe',
          len(ts.T4_READING_LOG) == before + 2 and ts.T4_READING_LOG[-1] == {
              'constraint_id': 'C1', 'reading': str(EX.Book), 'offered': [str(EX.Person)]})
    calls = len(provider.calls)
    with patch.object(resources, 'find', side_effect=AssertionError('no ambient resource discovery')):
        ts.t4_target([book], 'quasar nebula pulsar', graph, catalog, linking)
    check('T4 uses no vector index nor embedder (deterministic per ontology content)', len(provider.calls) == calls)


def main():
    started = time.monotonic()
    def no_network(*args, **kwargs):
        raise AssertionError('hybrid retrieval test forbids network access')
    with patch.object(socket.socket, 'connect', no_network), patch.object(socket, 'create_connection', no_network):
        graph, provider, embedder = fixture()
        for group in (resource_checks, hybrid_checks, config_checks, context_checks, t4_checks):
            try:
                group(graph, provider, embedder)
            except Exception:
                traceback.print_exc()
                check(group.__name__ + ' completes without unexpected exception', False)
    check('runtime below 90 seconds', time.monotonic() - started < 90)
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'), flush=True)
    for failure in FAILURES:
        print('FINDING: ' + failure, flush=True)
    _SANDBOX.cleanup()
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    raise SystemExit(main())
