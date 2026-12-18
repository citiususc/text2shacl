"""Persistent-store contract, spawn concurrency, corruption, and real timings."""
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

from rdflib import Graph
from rdflib.compare import isomorphic

from text2shacl.ontology.catalog import build_ontology_catalog
from text2shacl.ontology.loader import OntologyDocument, OntologySpec
from text2shacl.ontology.parsing import SHARED_ONTOLOGIES, shared_ontology_graph
from text2shacl.ontology.store import OntologyStore, OntologyStoreError, _canonical_document
from tests.unit.ontology.test_ontology_loader import ROOT, PREFIX, check, raises, real_specs, offline
import tests.unit.ontology.test_ontology_loader as checks


def worker(root, spec, queue, gate=None):
    try:
        if gate is not None:
            gate.wait(60)
        prepared = OntologyStore(root).prepare(spec)
        queue.put({'identity': prepared.identity, 'manifest': prepared.manifest,
                   'text': prepared.document_text, 'reused': prepared.reused})
    except Exception as exc:
        queue.put({'error': repr(exc)})


def process_prepare(root, spec):
    ctx = mp.get_context('spawn')
    queue = ctx.Queue()
    process = ctx.Process(target=worker, args=(str(root), spec, queue))
    process.start()
    result = queue.get(timeout=180)
    process.join(180)
    check('child exits successfully', process.exitcode == 0 and 'error' not in result)
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result


def fixture_checks(base):
    path = base / 'input.ttl'
    path.write_text(PREFIX + 'ex:a a owl:Class ; ex:p [ ex:q "v" ] .', encoding='utf-8')
    spec = OntologySpec('fixture', (OntologyDocument(str(path)),), str(base))
    root = base / 'cache'
    first = process_prepare(root, spec)
    second = process_prepare(root, spec)
    other = process_prepare(base / 'other', spec)
    check('cold then warm in fresh processes', not first['reused'] and second['reused'])
    check('canonical across fresh processes and stores', first['text'] == second['text'] == other['text'])
    check('warm manifest unchanged', first['manifest'] == second['manifest'])
    store = OntologyStore(root)
    prepared = store.open(first['identity'])
    parsed = Graph(bind_namespaces='none').parse(data=prepared.document_text, format='turtle')
    graph = prepared.graph()
    check('graph matches canonical parse', isomorphic(graph, parsed) and set(graph.namespaces()) == set(parsed.namespaces()))
    graph.remove((None, None, None))
    check('new private graph each call', len(prepared.graph()) == len(parsed) > 0)
    expected = build_ontology_catalog(parsed)
    check('catalog every entity', dict(prepared.catalog()) == dict(expected))
    SHARED_ONTOLOGIES.clear()
    key = prepared.register_shared()
    with patch('text2shacl.ontology.parsing.parse_ontology_graph', side_effect=AssertionError('cache miss')) as factory:
        shared = shared_ontology_graph(prepared.document_text, 'ontology.ttl', format_hint='turtle')
        check('shared factory cache hit', factory.call_count == 0 and key in SHARED_ONTOLOGIES
              and isomorphic(shared, parsed) and set(shared.namespaces()) == set(parsed.namespaces()))
    directory = prepared.directory
    for case in ('graph.pickle', 'ontology.ttl', 'manifest.json', 'rdflib', 'catalog.pickle', 'identity', 'schema', 'python', 'store', 'labelling'):
        prepared = store.prepare(spec)
        if case in ('graph.pickle', 'catalog.pickle'):
            (directory / case).write_bytes(b'broken pickle')
        elif case == 'ontology.ttl':
            (directory / case).write_text('edited', encoding='utf-8')
        elif case == 'manifest.json':
            (directory / case).write_text('{', encoding='utf-8')
        else:
            manifest = json.loads((directory / 'manifest.json').read_text())
            if case in ('rdflib', 'python'):
                manifest['versions'][case] = 'wrong'
            elif case == 'identity':
                manifest['identity'] = 'wrong'
            elif case == 'schema':
                manifest['catalog']['schema_version'] = 'wrong'
            elif case == 'labelling':  # an entry built by another blank-node labelling algorithm
                manifest['document']['bnode_labelling'] = 'forest-refinement/0'
            else:
                manifest['store_version'] = 'wrong'
            (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        check('open rejects ' + case, isinstance(raises(lambda: store.open(prepared.identity)), OntologyStoreError))
        # open quarantines the bad entry; reintroduce a corrupt entry to exercise prepare's own reason.
        directory.mkdir(exist_ok=True)
        (directory / 'manifest.json').write_text('{', encoding='utf-8')
        rebuilt = store.prepare(spec)
        check('quarantine and rebuild ' + case, not rebuilt.reused and bool(rebuilt.rebuilt_reason)
              and bool(list(root.glob('.invalid-*'))))
    check('no temps after corruptions', not list(root.glob('.tmp-*')))
    old = {p.name: p.read_bytes() for p in directory.iterdir()}
    path.write_text(path.read_text() + '\n' + PREFIX + 'ex:b a owl:Class .', encoding='utf-8')
    changed = store.prepare(spec)
    check('changed input new entry old untouched', changed.identity != prepared.identity
          and old == {p.name: p.read_bytes() for p in directory.iterdir()})
    concurrent = base / 'concurrent'
    ctx = mp.get_context('spawn')
    queue, gate = ctx.Queue(), ctx.Event()
    processes = [ctx.Process(target=worker, args=(str(concurrent), spec, queue, gate)) for _ in range(6)]
    for process in processes:
        process.start()
    gate.set()
    results = [queue.get(timeout=180) for _ in processes]
    for process in processes:
        process.join(180)
    check('six concurrent successes', all(p.exitcode == 0 for p in processes) and all('error' not in r for r in results))
    check('six identical manifests', len({json.dumps(r['manifest'], sort_keys=True) for r in results}) == 1)
    check('one published entry and no temps', len(list(concurrent.glob('ont-*'))) == 1
          and not list(concurrent.glob('.tmp-*')))
    check('missing open errors', isinstance(raises(lambda: store.open('ont-' + '0'*64)), OntologyStoreError))
    check('invalid identity rejected', isinstance(raises(lambda: store.open('../escape')), OntologyStoreError))
    with patch('text2shacl.ontology.store.build_ontology_catalog', side_effect=RuntimeError('injected')):
        failedroot = base / 'failure'
        check('build failure reported', isinstance(raises(lambda: OntologyStore(failedroot).prepare(spec)), OntologyStoreError))
        check('build exception cleans temp', not list(failedroot.glob('.tmp-*')))


def canonical_label_checks():
    """Blank-node labelling (added by review after the ePO escalation): canonical, fast for forests, exact fallback."""
    import random
    from rdflib import BNode, Literal, URIRef
    from text2shacl.ontology.store import CANONICAL_LABELS_VERSION, _canonical_document
    ex = 'http://example.org/'
    P, Q, R = URIRef(ex + 'p'), URIRef(ex + 'q'), URIRef(ex + 'r')

    def build(shape, seed):
        rng = random.Random(seed)
        triples, names = [], {}
        for s, p, o in shape:
            triples.append(tuple(names.setdefault(t, BNode()) if isinstance(t, str) and t.startswith('_') else t
                                 for t in (s, p, o)))
        rng.shuffle(triples)
        graph = Graph(bind_namespaces='none')
        graph.bind('ex', ex)
        for t in triples:
            graph.add(t)
        return graph

    a = URIRef(ex + 'A')
    # Two identical sibling trees (a tie), each with a nested identical child (a tie below a tie), plus a root tree.
    forest = [(a, P, '_x'), (a, P, '_y'), ('_x', Q, '_x1'), ('_y', Q, '_y1'), ('_x1', R, Literal('v')),
              ('_y1', R, Literal('v')), ('_x', R, Literal('w')), ('_y', R, Literal('w')),
              ('_root', P, a), ('_root', Q, '_rc'), ('_rc', R, Literal('z'))]
    texts = {_canonical_document(build(forest, seed)) for seed in range(12)}
    check('forest labelling is canonical under relabelling and order', len(texts) == 1)
    text, method = next(iter(texts))
    check('forest labelling used', method == CANONICAL_LABELS_VERSION)
    back = Graph(bind_namespaces='none').parse(data=text, format='turtle')
    check('forest labelling keeps every blank node', len(back) == len(forest)
          and len({t for tr in back for t in tr if isinstance(t, BNode)}) == 6)
    check('forest labelling idempotent', _canonical_document(back) == (text, method))
    different = list(forest)
    different[-1] = ('_rc', R, Literal('other'))
    check('forest labelling distinguishes non-isomorphic graphs',
          _canonical_document(build(different, 0))[0] != text)
    first, second = Graph(bind_namespaces='none'), Graph(bind_namespaces='none')
    for graph, order in ((first, ('a', 'b')), (second, ('b', 'a'))):
        graph.add((URIRef('urn:s'), URIRef('urn:p'), Literal('x')))
        for prefix in order:
            graph.bind(prefix, f'urn:{prefix}:')
    check('R1 the same triples and bindings give the same document whatever the binding order',
          _canonical_document(first) == _canonical_document(second))
    shared = [(a, P, '_s'), (URIRef(ex + 'B'), P, '_s'), ('_s', Q, Literal('v'))]
    cycle = [('_c1', P, '_c2'), ('_c2', P, '_c1'), (a, Q, '_c1')]
    for name, shape in (('shared blank node', shared), ('blank-node cycle', cycle)):
        results = {_canonical_document(build(shape, seed)) for seed in range(6)}
        check(f'{name}: exact rdflib fallback, canonical', len(results) == 1
              and next(iter(results))[1] == 'rdflib-rgda1')


def main():
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        base = Path(folder)
        fixture_checks(base)
        canonical_label_checks()
        guard, urlguard = offline()
        with guard, urlguard:
            for spec in real_specs():
                store = OntologyStore(base / spec.name)
                then = time.perf_counter()
                prepared = store.prepare(spec)
                cold = time.perf_counter() - then
                then = time.perf_counter()
                warm = store.prepare(spec)
                elapsed = time.perf_counter() - then
                size = sum(p.stat().st_size for p in prepared.directory.iterdir())
                parsed = Graph(bind_namespaces='none').parse(data=prepared.document_text, format='turtle')
                # rdflib's isomorphic() runs RGDA1, which does not finish on ePO; equal canonical documents are an
                # exact isomorphism proof (each document is a bijective relabelling of its graph).
                check('real canonical graph ' + spec.name,
                      _canonical_document(prepared.graph())[0] == _canonical_document(parsed)[0]
                      and set(prepared.graph().namespaces()) == set(parsed.namespaces()))
                check('real catalog ' + spec.name, dict(prepared.catalog()) == dict(build_ontology_catalog(parsed)))
                check('real reuse ' + spec.name, warm.reused)
                print(f'PERF {spec.name}: cold={cold:.3f}s warm={elapsed:.3f}s bytes={size} '
                      f'canonical={prepared.manifest["build_seconds"]["canonical"]:.3f}s', flush=True)
                # Separate fresh stores/processes also test deterministic S for all real ontologies.
                fresh = process_prepare(base / (spec.name + '-fresh'), spec)
                check('real deterministic ' + spec.name, fresh['text'] == prepared.document_text)
    print(f'Store elapsed: {time.perf_counter()-start:.3f}s')
    print(f'{checks.CHECKS} checks, ' + ('FAILED' if checks.FAILED else 'all passed'), flush=True)
    return bool(checks.FAILED)


if __name__ == '__main__':
    raise SystemExit(main())
