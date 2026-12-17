"""Offline script tests for the pinned embedding space and legacy migration."""
from tests.support.paths import ROOT as TEST_ROOT
import hashlib
import importlib.util
import json
import shutil
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from text2shacl.ontology.embeddings import embeddings as em
from text2shacl.ontology.embeddings import vector_index as vi
from text2shacl.ontology.embeddings.representations import TermRepresentations, TermRepresentation

TOTAL = 0
FAILURES = []
ROOT = TEST_ROOT


def check(name, condition):
    global TOTAL
    TOTAL += 1
    print(('ok   ' if condition else 'FAIL ') + name, flush=True)
    if not condition:
        FAILURES.append(name)


def rejects(name, error, fn):
    try:
        fn()
    except error:
        check(name, True)
    else:
        check(name, False)


class Fake:
    batch_size = 2
    def __init__(self, spec, version='r1'):
        self.spec, self.version, self.calls = spec, version, 0
    def embed(self, texts):
        self.calls += 1
        return em.ProviderBatch(np.tile(np.eye(1, self.spec.dimensions, dtype=np.float32), (len(texts), 1)), self.version, 0)


def fixture(base, spec):
    reps = TermRepresentations((TermRepresentation('urn:a', 'class', 'lexical', 'Alpha', ()),), {})
    prepared = NS(directory=base / 'store' / 'entry', identity='ontology', manifest={'document': {'sha256': 'abc'}})
    return prepared, reps


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned_regression(base):
    cache = em.EmbeddingCache(base / 'qwen.sqlite', em.QWEN3_SPEC)
    rejects('Qwen pin rejects endpoint serving a different revision', em.EmbeddingModelChanged,
            lambda: em.Embedder(Fake(em.QWEN3_SPEC, 'unexpected-revision'), cache).embed_documents(['must reject']))
    check('wrong revision never persisted', len(cache) == 0)


def identity_checks(base):
    spec = em.EmbeddingModelSpec('fake', 'endpoint', 2, revision='r1')
    other = replace(spec, revision='r2')
    check('legacy identity unchanged across revisions', spec.document_key() == other.document_key())
    check('space changes with revision and dimensions', spec.space_key() != other.space_key() != replace(spec, dimensions=3).space_key())
    check('space excludes instruction, includes normalization', spec.space_key() == replace(spec, query_instruction='other').space_key() and spec.space_key() != replace(spec, normalization='other').space_key())
    check('default Qwen revision pinned', em.QWEN3_SPEC.revision == 'qwen3-embedding-0-6b-112025')
    for version, error in [('r2', em.EmbeddingModelChanged), (None, em.EmbeddingVersionUnverifiable)]:
        cache = em.EmbeddingCache(base / ('bad-' + str(version) + '.sqlite'), spec)
        rejects('wrong/missing served revision rejected ' + str(version), error, lambda: em.Embedder(Fake(spec, version), cache).embed_documents(['a']))
        check('rejected response writes no rows ' + str(version), len(cache) == 0)
    caches = []
    for s in (spec, other):
        p = Fake(s, s.revision)
        cache = em.EmbeddingCache.default(s)
        e = em.Embedder(p, cache)
        e.embed_queries(['same'])
        check('each revision has own cold query', p.calls == 1 and len(cache) == 1)
        e.embed_queries(['same'])
        check('same revision query hits', p.calls == 1)
        caches.append(cache)
    check('v2 filenames separate', caches[0].path != caches[1].path and all(c.path.name.endswith('.v2.sqlite') for c in caches))
    p = Fake(other, 'r2')
    with sqlite3.connect(caches[1].path) as db:
        db.execute('update vectors set vector=?', (b'bad',))
    em.Embedder(p, caches[1]).embed_queries(['same'])
    check('damaged vectors are recomputed', p.calls == 1)
    instruction_spec = replace(other, query_instruction='different instruction')
    p = Fake(instruction_spec, 'r2')
    em.Embedder(p, em.EmbeddingCache.default(instruction_spec)).embed_queries(['same'])
    check('query instruction isolates entries inside same document space', p.calls == 1 and len(caches[1]) == 2)
    with sqlite3.connect(caches[0].path) as db:
        check('specified v2 key derivation', db.execute('select key from vectors').fetchone()[0] == hashlib.sha256(('embedding_cache/2\0' + spec.space_key() + '\0' + em.text_key('query', 'same', spec.query_instruction)).encode()).hexdigest())
        db.execute('update vectors set model_version=?', ('r2',))
    rejects('pinned damaged version is integrity error', em.EmbeddingModelChanged, lambda: em.Embedder(Fake(spec), caches[0]).embed_queries(['same']))
    # Concurrent constructors and transactions use independent thread-local SQLite connections.
    def writer(n):
        c = em.EmbeddingCache(base / 'concurrent.sqlite', spec)
        em.Embedder(Fake(spec), c).embed_documents(['shared', str(n)])
        return True
    with ThreadPoolExecutor(2) as pool:
        check('concurrent cache writers', all(pool.map(writer, range(2))))
    check('concurrent rows complete', len(em.EmbeddingCache(base / 'concurrent.sqlite', spec)) == 3)
    # Regression (integration): two connections opening a NEW file could get SQLITE_BUSY from
    # "PRAGMA journal_mode=WAL" outside the busy handler (pre-existing, ~6-8% of fresh concurrent opens).
    def fresh_open(path):
        em.EmbeddingCache(path, spec)
        return True
    races = 0
    for n in range(200):
        path = base / 'wal-race' / f'{n}.sqlite'
        with ThreadPoolExecutor(2) as pool:
            races += not all(pool.map(lambda _: fresh_open(path), range(2)))
    check('concurrent first opens of a new cache file never fail', races == 0)
    u = replace(spec, revision=None)
    check('unpinned space isolated', u.space_key() != spec.space_key())
    p = Fake(u)
    e = em.Embedder(p)
    e.embed_documents(['a'])
    p.version = 'r2'
    rejects('unpinned still refuses session mixing', em.EmbeddingModelChanged, lambda: e.embed_documents(['b']))
    em.Embedder(Fake(u, None)).embed_documents(['a'])
    check('unpinned accepts missing reported version', True)
    prepared, reps = fixture(base, spec)
    first = vi.ensure_vector_index(prepared, em.Embedder(Fake(spec)), representations=reps)
    p = Fake(spec)
    check('compatible index reuse without provider', vi.ensure_vector_index(prepared, em.Embedder(p), representations=reps).reused and p.calls == 0)
    for s in (other, replace(spec, dimensions=3)):
        p = Fake(s, s.revision)
        check('incompatible index not opened ' + str(s), vi.open_vector_index(prepared, em.Embedder(p), representations=reps) is None and p.calls == 0)
    from text2shacl.ontology.embeddings import vector_resources as vr
    from text2shacl.ontology.parsing import shared_ontology_graph
    graph = shared_ontology_graph('@prefix owl: <http://www.w3.org/2002/07/owl#> . <urn:a> a owl:Class .', 'version.ttl', format_hint='turtle', read_only=True)
    with patch.object(vr, 'prepared_ontology', return_value=prepared), patch.object(vi, '_representations', return_value=reps):
        a = vr.shared_vector_index(graph, em.Embedder(Fake(spec)), base / 'store')
        b = vr.shared_vector_index(graph, em.Embedder(Fake(other, 'r2')), base / 'store')
        again = vr.shared_vector_index(graph, em.Embedder(Fake(spec)), base / 'store')
        check('shared memory separates revisions and reuses same space', a is again and a is not b and a.key != b.key)
    changed = replace(reps, template_version='next')
    check('template invalidation', vi.open_vector_index(prepared, em.Embedder(Fake(spec)), representations=changed) is None)
    manifest_path = first.directory / 'manifest.json'
    m = json.loads(manifest_path.read_bytes())
    m['model_version'] = 'r2'
    manifest_path.write_text(json.dumps(m))
    rejects('manifest version enforced', (em.EmbeddingModelChanged, vi.VectorIndexError), lambda: vi.open_vector_index(prepared, em.Embedder(Fake(spec)), representations=reps))
    p = Fake(spec)
    rejects('ensure refuses incompatible manifest without rebuilding', em.EmbeddingModelChanged,
            lambda: vi.ensure_vector_index(prepared, em.Embedder(p), representations=reps))
    check('incompatible manifest triggers no provider calls', p.calls == 0)


def migration_checks(base):
    path = ROOT / 'tests/support/embedding_identity_fixture.py'
    module_spec = importlib.util.spec_from_file_location('migration', path)
    migration = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(migration)
    spec = em.EmbeddingModelSpec('fake', 'endpoint', 2, revision='r1')
    cache_dir = base / 'legacy-cache'
    cache_dir.mkdir()
    legacy = cache_dir / ('fake-endpoint-2-' + spec.document_key() + '.sqlite')
    blob = np.array([1, 0], np.float32).tobytes()
    with sqlite3.connect(legacy) as db:
        db.execute('create table meta(key text primary key, value text not null)')
        db.execute('insert into meta values (?, ?)', ('spec', json.dumps(dict(version='embedding_cache/1', provider='fake', endpoint='endpoint', dimensions=2), sort_keys=True)))
        db.execute('create table vectors(key text primary key, role text not null, model_version text, vector blob not null)')
        db.executemany('insert into vectors values (?, ?, ?, ?)', [(em.text_key('document', t), 'document', v, blob) for t, v in [('Alpha', 'r1'), ('Beta', 'r1'), ('old', 'old'), ('unknown', None)]])
        db.execute('insert into vectors values (?, ?, ?, ?)', (em.text_key('query', 'Alpha', spec.query_instruction), 'query', 'r1', blob))
    prepared, reps = fixture(base, spec)
    index = vi.ensure_vector_index(prepared, em.Embedder(Fake(spec)), representations=reps)
    # Convert the fixture to the exact legacy contract and key without a provider.
    m = dict(index.manifest)
    m['contract'] = dict(m['contract'])
    m['contract']['embedding_space'] = {k: v for k, v in spec.record().items() if k not in ('revision', 'normalization', 'space', 'query_instruction')}
    m['key'] = vi.index_key(m['contract'])
    old = index.directory.parent / m['key']
    index.directory.rename(old)
    (old / 'manifest.json').write_text(json.dumps(m))
    originals = {p: digest(p) for p in [legacy, *old.iterdir()]}
    ledger = base / 'ledger.json'
    kwargs = dict(cache_dir=cache_dir, store_root=base / 'store', revision='r1', ledger=ledger, batch_size=1)
    rejects('legacy cache refuses direct writable open', em.EmbeddingError, lambda: em.EmbeddingCache(legacy, spec))
    check('refused legacy open preserves bytes', digest(legacy) == originals[legacy])
    dry = migration.migrate(**kwargs, dry_run=True)
    check('dry run exact eligible counts', dry['rows']['eligible'] == 3 and dry['indexes']['eligible'] == 1 and not ledger.exists())
    def interrupt(stage):
        if stage == 'cache_batch':
            raise InterruptedError('simulated kill after committed batch')
    rejects('interruption after first batch', InterruptedError, lambda: migration.migrate(**kwargs, checkpoint=interrupt))
    result = migration.migrate(**kwargs, verify=True)
    check('resume + verification rows/index', result['verified']['rows'] == 3 and result['verified']['indexes'] == 1)
    check('skips NULL and other revision', result['rows']['skipped_null'] == 1 and result['rows']['skipped_version'] == 1)
    c = em.EmbeddingCache(cache_dir / migration.cache_filename(spec), spec)
    p = Fake(spec)
    e = em.Embedder(p, c)
    check('migrated cache reused without calls', e.embed_documents(['Alpha', 'Beta']).tobytes() == blob * 2 and p.calls == 0)
    check('migrated query reused without calls', e.embed_queries(['Alpha']).tobytes() == blob and p.calls == 0)
    c._local.db.close()
    opened = vi.open_vector_index(prepared, em.Embedder(Fake(spec)), representations=reps)
    check('migrated index byte equality', opened is not None and all((opened.directory / n).read_bytes() == (old / n).read_bytes() for n in m['files']))
    before = {p: digest(p) for p in [ledger, opened.directory / 'manifest.json', c.path]}
    second = migration.migrate(**kwargs, verify=True)
    check('idempotence creates nothing', second['rows']['migrated'] == second['indexes']['migrated'] == 0 and all(digest(p) == h for p, h in before.items()))
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: migration.migrate(**kwargs), range(2)))
    check('concurrent migrations idempotent', all(r['rows']['migrated'] == r['indexes']['migrated'] == 0 for r in results))
    # the temporary ``--revert`` is retired with the legacy artifacts. Its checks (H1
    # and the revert-preservation checks) are replaced by: the option is gone (API and CLI), and the scenarios below
    # restore their starting point with a test-local reset (the ledger, the created cache and the migrated index are
    # temporary test files) instead of the retired revert.
    rejects('revert retired: migrate(revert=True) is refused', TypeError,
            lambda: migration.migrate(**kwargs, revert=True))
    cli = subprocess.run([sys.executable, '-B', str(path), '--cache-dir', str(cache_dir), '--store-root',
                          str(base / 'store'), '--revert'], cwd=ROOT, capture_output=True, text=True)
    check('revert retired: the CLI rejects --revert', cli.returncode == 2 and '--revert' in cli.stderr)

    def reset():
        """Back to the legacy-only starting point (test files only): no ledger, no created cache, no migrated index."""
        for item in (ledger, cache_dir / migration.cache_filename(spec)):
            for side in (item, Path(str(item) + '-wal'), Path(str(item) + '-shm')):
                if side.exists():
                    side.unlink()
        for directory in (base / 'store').glob('*/vectors/vix-*'):
            if 'migrated_from' in json.loads((directory / 'manifest.json').read_text()):
                shutil.rmtree(directory)
        for directory in (base / 'store').glob('*/vectors/.tmp-migrate-*'):
            shutil.rmtree(directory)
    reset()
    check('legacy hashes unchanged', all(digest(p) == h for p, h in originals.items()))
    def before_rename(stage):
        if stage == 'before_rename':
            raise InterruptedError('simulated kill before rename')
    rejects('interruption before rename', InterruptedError, lambda: migration.migrate(**kwargs, checkpoint=before_rename))
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: migration.migrate(**kwargs, verify=True), range(2)))
    check('two migrations publish one index', sum(r['indexes']['migrated'] for r in results) == 1)
    check('resumed index verifies', all(r['verified']['indexes'] == 1 for r in results))
    reset()
    for stage in ('cache_batch', 'before_rename'):
        code = """
import importlib.util, os
from pathlib import Path
s = importlib.util.spec_from_file_location('migration', %r)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
def stop(stage):
    if stage == %r:
        os._exit(73)
m.migrate(cache_dir=Path(%r), store_root=Path(%r), revision='r1', ledger=Path(%r), batch_size=1, checkpoint=stop)
""" % (str(path), stage, str(cache_dir), str(base / 'store'), str(ledger))
        killed = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True)
        check('hard process interruption ' + stage, killed.returncode == 73)
        result = migration.migrate(**kwargs, verify=True)
        check('hard kill resume verifies ' + stage, result['verified'] == dict(rows=3, indexes=1))
        check('hard kill leaves no partial published or temporary indexes ' + stage,
              not list((base / 'store').glob('*/vectors/.tmp-migrate-*')))
        reset()
    code = """
import importlib.util, os
from pathlib import Path
s = importlib.util.spec_from_file_location('migration', %r)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
def stop(stage):
    if stage == 'cache_before_commit':
        os._exit(73)
m.migrate(cache_dir=Path(%r), store_root=Path(%r), revision='r1', ledger=Path(%r), batch_size=1, checkpoint=stop)
""" % (str(path), str(cache_dir), str(base / 'store'), str(ledger))
    killed = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True)
    check('hard process interruption before SQLite commit', killed.returncode == 73)
    result = migration.migrate(**kwargs, verify=True)
    check('hard kill before commit resumes and verifies', result['verified'] == dict(rows=3, indexes=1))
    reset()
    killed = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True)
    check('hard interruption in newly created cache before commit', killed.returncode == 73)
    result = migration.migrate(**kwargs, verify=True)
    check('uncommitted first batch in a new cache resumes and verifies', result['verified'] == dict(rows=3, indexes=1))
    check('legacy unchanged after hard kills', all(digest(p) == h for p, h in originals.items()))


def main():
    with tempfile.TemporaryDirectory(prefix='text2shacl-versioning-') as name:
        base = Path(name)
        with patch.dict(os.environ, TEXT2SHACL_EMBEDDING_CACHE=str(base / 'cache'), TEXT2SHACL_ONTOLOGY_STORE=str(base / 'store')), patch.object(socket.socket, 'connect', side_effect=AssertionError('network forbidden')):
            for label, fn in [('pinned_regression', pinned_regression), ('identity', identity_checks), ('migration', migration_checks)]:
                section = base / label
                section.mkdir()
                try:
                    fn(section)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    check(label + ' completed: ' + repr(exc), False)
    print('\n%d checks, %s' % (TOTAL, 'FAILED' if FAILURES else 'all passed'))
    return bool(FAILURES)


if __name__ == '__main__':
    raise SystemExit(main())
