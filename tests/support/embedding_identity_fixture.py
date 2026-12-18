"""Synthetic legacy embedding migration fixture; no supported user command.

The completed one-shot script was retired under. This test-only copy
preserves test_embedding_versioning's interruption, integrity and idempotence
checks unchanged; it is never imported by runtime or scripts. All callers use
temporary synthetic caches, stores and ledgers. No original cache is read.

Sources are read-only (SQLite immutable=1); publication uses the index builder's
per-key flock and atomic directory rename. The durable ledger is written BEFORE
mutation so retries recover after either SQLite commits or directory publication.
No embedding provider is constructed or called. A reported revision is a Text2SHACL
pin, not a remote immutable model hash.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
from types import SimpleNamespace
import uuid

from text2shacl.ontology.embeddings.embeddings import EmbeddingCache, EmbeddingModelSpec, Embedder, QWEN3_SPEC, cache_key
from text2shacl.ontology.embeddings import vector_index as vi


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cache_filename(spec):
    return f'{spec.provider}-{spec.endpoint}-{spec.dimensions}-{spec.space_key()}.v2.sqlite'


@contextmanager
def readonly(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?immutable=1', uri=True)) as db:
        yield db


def read_json(path):
    return json.loads(Path(path).read_bytes())


def durable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('wb') as out:
            out.write((json.dumps(value, sort_keys=True, indent=2) + '\n').encode())
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
        vi._fsync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def exclusive(path):
    with Path(path).open('a+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


class OfflineProvider:
    def __init__(self, spec):
        self.spec = spec
    def embed(self, texts):
        raise AssertionError('migration must never call a provider')


class ContractRepresentations:
    """Use recorded, validated policies without reparsing or changing an ontology."""
    def __init__(self, contract):
        self.value = {k: v for k, v in contract.items() if k not in (
            'format', 'ontology_identity', 'document_sha256', 'embedding_space')}
    def contract(self):
        return self.value


def plans(cache_dir, store_root, revision, report):
    caches, indexes = [], []
    for path in sorted(cache_dir.glob('*.sqlite')):
        if path.name.endswith('.v2.sqlite'):
            continue
        with readonly(path) as db:
            meta = db.execute("select value from meta where key='spec'").fetchone()
            record = json.loads(meta[0]) if meta else {}
            if record.get('version') != 'embedding_cache/1':
                raise ValueError(f'{path}: not a legacy cache')
            spec = EmbeddingModelSpec(record['provider'], record['endpoint'], record['dimensions'], revision=revision)
            if record.get('normalization', 'l2-unit/1') != spec.normalization:
                raise ValueError(f'{path}: unsupported legacy normalization')
            rows = db.execute('select model_version, count(*) from vectors group by model_version').fetchall()
            for version, count in rows:
                report['rows']['eligible' if version == revision else 'skipped_null' if version is None else 'skipped_version'] += count
        destination = cache_dir / cache_filename(spec)
        if destination.resolve().parent != cache_dir or path.is_symlink():
            raise ValueError(f'unsafe cache source/destination: {path}')
        if any(version == revision and count for version, count in rows):
            caches.append((path, spec, destination))
    for directory in sorted(store_root.glob('*/vectors/vix-*')):
        if directory.resolve().parent.parent.parent != store_root:
            raise ValueError(f'unsafe index source: {directory}')
        mpath = directory / 'manifest.json'
        manifest = read_json(mpath)
        old = manifest['contract']
        if 'space' in old['embedding_space']:
            continue
        key = vi.index_key(old)
        if directory.name != key or old.get('format') != vi.INDEX_FORMAT:
            raise vi.VectorIndexError(f'{directory}: invalid legacy key/format')
        # Full legacy validation (every hash, shape, dtype, norm and count), no provider.
        vi._load(directory, key, old, reused=True)
        expected_files = {'rows.json', 'texts.jsonl', *(r + '.npy' for r in vi.REPRESENTATIONS)}
        if set(manifest['files']) != expected_files or any((directory / n).is_symlink() for n in expected_files):
            raise vi.VectorIndexError(f'{directory}: unexpected legacy file set')
        if manifest.get('model_version') != revision:
            report['indexes']['skipped_null' if manifest.get('model_version') is None else 'skipped_version'] += 1
            continue
        space = old['embedding_space']
        spec = EmbeddingModelSpec(space['provider'], space['endpoint'], space['dimensions'], revision=revision)
        legacy_space = {k: v for k, v in spec.record().items() if k not in ('revision', 'normalization', 'space', 'query_instruction')}
        if space != legacy_space:
            raise vi.VectorIndexError(f'{directory}: unsupported legacy embedding space')
        contract = dict(old, embedding_space={k: v for k, v in spec.record().items() if k != 'query_instruction'})
        if {k: v for k, v in old.items() if k != 'embedding_space'} != {k: v for k, v in contract.items() if k != 'embedding_space'}:
            raise vi.VectorIndexError(f'{directory}: non-space contract changed')
        destination = directory.parent / vi.index_key(contract)
        report['indexes']['eligible'] += 1
        indexes.append((directory, destination, manifest, contract, spec, sha(mpath.read_bytes())))
    return caches, indexes


def verify_plans(caches, indexes, report):
    for source, spec, destination in caches:
        if not destination.exists():
            raise ValueError(f'missing migrated cache {destination}')
        cache = EmbeddingCache(destination, spec)
        with readonly(source) as old, cache._connect() as new:
            for key, role, version, blob in old.execute('select key, role, model_version, vector from vectors where model_version=?', (spec.revision,)):
                actual = new.execute('select role, model_version, vector from vectors where key=?', (cache_key(spec, key),)).fetchone()
                if actual != (role, version, blob):
                    raise ValueError(f'{destination}: vector bytes differ for {key}')
                report['verified']['rows'] += 1
        cache._local.db.close()
    for source, destination, manifest, contract, spec, source_sha in indexes:
        prepared = SimpleNamespace(directory=destination.parent.parent, identity=contract['ontology_identity'],
                                   manifest={'document': {'sha256': contract['document_sha256']}})
        index = vi.open_vector_index(prepared, Embedder(OfflineProvider(spec)), representations=ContractRepresentations(contract))
        if index is None:
            raise ValueError(f'missing migrated index {destination}')
        expected = {'key': source.name, 'manifest_sha256': source_sha, 'legacy_contract': manifest['contract']}
        if index.manifest.get('migrated_from') != expected:
            raise ValueError(f'{destination}: migration provenance mismatch')
        for name in manifest['files']:
            if (source / name).read_bytes() != (destination / name).read_bytes():
                raise ValueError(f'{destination / name}: source bytes differ')
        report['verified']['indexes'] += 1


def validate_ledger(state, cache_dir, store_root):
    """Never let a malformed ledger name a destination outside the cache / store roots."""
    for item in state['caches']:
        path = Path(item['destination'])
        if path.resolve().parent != cache_dir or path.is_symlink() or path.parent != cache_dir or not path.name.endswith('.v2.sqlite'):
            raise ValueError(f'unsafe cache ledger destination: {path}')
    for item in state['indexes']:
        path = Path(item['destination'])
        if path.resolve().parent.parent.parent != store_root or path.is_symlink() or path.parent.name != 'vectors' or path.parent.parent.parent != store_root \
                or path.name != vi.index_key(item['manifest']['contract']):
            raise ValueError(f'unsafe index ledger destination: {path}')
        temporary = item.get('temporary')
        if temporary is not None:
            tmp = Path(temporary)
            if tmp.is_symlink() or tmp.parent != path.parent or not tmp.name.startswith('.tmp-migrate-' + path.name + '-'):
                raise ValueError(f'unsafe temporary ledger destination: {tmp}')


def migrate(*, cache_dir, store_root, revision=QWEN3_SPEC.revision, ledger=None,
            dry_run=False, verify=False, batch_size=500, checkpoint=None):
    started = time.monotonic()
    cache_dir, store_root = Path(cache_dir).resolve(), Path(store_root).resolve()
    ledger = Path(ledger or cache_dir / 'embedding-identity-ledger.json').resolve()
    if not revision or batch_size < 1:
        raise ValueError('a nonempty revision and positive batch size are required')
    if not cache_dir.is_dir() or not store_root.is_dir():
        raise ValueError('cache and store roots must already exist')
    report = {'rows': dict(eligible=0, migrated=0, existing=0, skipped_null=0, skipped_version=0),
              'indexes': dict(eligible=0, migrated=0, existing=0, skipped_null=0, skipped_version=0),
              'verified': dict(rows=0, indexes=0), 'revision': revision,
              'dry_run': dry_run, 'ledger': str(ledger)}
    # Dry run performs no filesystem mutation, including locks or a ledger.
    if dry_run:
        plans(cache_dir, store_root, revision, report)
    else:
        with exclusive(cache_dir / '.embedding-identity-migration.lock'):
            with exclusive(store_root / '.embedding-identity-migration.lock'):
                state = read_json(ledger) if ledger.exists() else {
                    'format': 'embedding-identity-migration/1', 'cache_dir': str(cache_dir),
                    'store_root': str(store_root), 'revision': revision, 'caches': [], 'indexes': []}
                if any(state.get(k) != v for k, v in [('format', 'embedding-identity-migration/1'),
                        ('cache_dir', str(cache_dir)), ('store_root', str(store_root)), ('revision', revision)]):
                    raise ValueError('ledger belongs to another migration')
                validate_ledger(state, cache_dir, store_root)
                # (the former ``revert`` branch is retired)
                caches, indexes = plans(cache_dir, store_root, revision, report)
                for source, spec, destination in caches:
                    item = next((i for i in state['caches'] if i['destination'] == str(destination)), None)
                    if item is None:
                        item = dict(destination=str(destination), created=not destination.exists(), rows={}, owner=uuid.uuid4().hex)
                        state['caches'].append(item)
                        durable_json(ledger, state)
                    cache = EmbeddingCache(destination, spec)
                    try:
                        with cache._connect() as db:
                            db.execute('create table if not exists migration_rows (key text primary key, owner text not null)')
                        with readonly(source) as old:
                            cursor = old.execute('select key, role, model_version, vector from vectors where model_version=? order by key', (revision,))
                            while True:
                                batch = cursor.fetchmany(batch_size)
                                if not batch:
                                    break
                                with cache._connect() as db:
                                    pending = []
                                    for key, role, version, blob in batch:
                                        new_key = cache_key(spec, key)
                                        expected = [role, version, sha(blob)]
                                        found = db.execute('select role, model_version, vector from vectors where key=?', (new_key,)).fetchone()
                                        if found is not None:
                                            if found != (role, version, blob):
                                                raise ValueError(f'conflicting v2 row {new_key}')
                                            report['rows']['existing'] += 1
                                        else:
                                            item['rows'][new_key] = expected
                                            pending.append((new_key, role, version, blob))
                                    if pending:
                                        durable_json(ledger, state)
                                        db.executemany('insert into vectors values (?, ?, ?, ?)', pending)
                                        db.executemany('insert into migration_rows values (?, ?)', ((r[0], item['owner']) for r in pending))
                                        report['rows']['migrated'] += len(pending)
                                        if checkpoint:
                                            checkpoint('cache_before_commit')
                                if checkpoint:
                                    checkpoint('cache_batch')
                    finally:
                        cache._local.db.close()
                for source, destination, manifest, contract, spec, source_sha in indexes:
                    with exclusive(destination.parent / f'.lock-{destination.name}'):
                        new_manifest = dict(manifest, key=destination.name, contract=contract,
                                            migrated_from=dict(key=source.name, manifest_sha256=source_sha,
                                                               legacy_contract=manifest['contract']))
                        if destination.exists():
                            vi._load(destination, destination.name, contract, reused=True)
                            report['indexes']['existing'] += 1
                            continue
                        item = next((i for i in state['indexes'] if i['destination'] == str(destination)), None)
                        if item is None:
                            item = dict(destination=str(destination), manifest=new_manifest,
                                        temporary=str(destination.parent / ('.tmp-migrate-' + destination.name + '-' + uuid.uuid4().hex)))
                            state['indexes'].append(item)
                            durable_json(ledger, state)
                        elif item['manifest'] != new_manifest:
                            raise ValueError(f'legacy manifest changed since interrupted migration: {source}')
                        if 'temporary' not in item:
                            item['temporary'] = str(destination.parent / ('.tmp-migrate-' + destination.name + '-' + uuid.uuid4().hex))
                            durable_json(ledger, state)
                        temporary = Path(item['temporary'])
                        if temporary.exists():
                            shutil.rmtree(temporary)  # only this ledger's stale partial copy, under the key lock
                        temporary.mkdir()
                        try:
                            for name in manifest['files']:
                                # Reflink when the filesystem supports it; never use mutable hardlinks.
                                with (source / name).open('rb') as src, (temporary / name).open('wb') as dst:
                                    try:
                                        fcntl.ioctl(dst.fileno(), 0x40049409, src.fileno())  # Linux FICLONE
                                    except OSError:
                                        dst.seek(0)
                                        dst.truncate()
                                        shutil.copyfileobj(src, dst)
                                    dst.flush()
                                    os.fsync(dst.fileno())
                            durable_json(temporary / 'manifest.json', new_manifest)
                            vi._load(temporary, destination.name, contract, reused=True)
                            vi._fsync_directory(temporary)
                            if checkpoint:
                                checkpoint('before_rename')
                            os.rename(temporary, destination)
                            vi._fsync_directory(destination.parent)
                            report['indexes']['migrated'] += 1
                        finally:
                            if temporary.exists():
                                shutil.rmtree(temporary)
                if verify:
                    verify_plans(caches, indexes, report)
    report['seconds'] = round(time.monotonic() - started, 6)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', required=True, type=Path)
    parser.add_argument('--store-root', required=True, type=Path)
    parser.add_argument('--revision', default=QWEN3_SPEC.revision)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--ledger', type=Path)
    args = parser.parse_args(argv)
    try:
        report = migrate(**vars(args))
    except Exception as exc:
        print(json.dumps({'error': type(exc).__name__, 'message': str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
