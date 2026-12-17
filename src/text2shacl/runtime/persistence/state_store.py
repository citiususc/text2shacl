"""Private continuity storage and fail-closed public-path resolution.

This is an internal path service. It never changes serialized configuration,
consumes a checkpoint, or treats a copied public directory as a new execution.
No collection or expiry policy is applied here.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
import uuid

from .readers import read_object, safe_path
from .records import PersistenceError

_MANAGED = ContextVar('text2shacl_managed_private_directories', default=())
KINDS = ('single', 'independent', 'combined', 'benchmark')


@dataclass(frozen=True)
class RunPaths:
    public_dir: Path
    state_dir: Path
    storage_id: str | None
    run_id: str | None
    kind: str | None
    legacy: bool = False
    managed: bool = False


def _normalize(directory) -> Path:
    path = Path(os.path.abspath(os.path.expanduser(os.fspath(directory))))
    safe_path(path, 'identity.json')  # reject symlink ancestors, without reading a file
    return path


def _private(directory: Path) -> None:
    _normalize(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)


def state_root() -> Path:
    anchor = os.environ.get('TEXT2SHACL_PROVIDER_STATE_DIR')
    if anchor:
        return _normalize(Path(anchor) / 'runtime')
    base = os.environ.get('XDG_STATE_HOME') or str(Path.home() / '.local/state')
    return _normalize(Path(base) / 'text2shacl/runtime')


@contextmanager
def managed_private_directory(directory):
    """Executor-only context for an existing service-owned private subtree."""
    path = _normalize(directory)
    token = _MANAGED.set((*_MANAGED.get(), path))
    try:
        yield
    finally:
        _MANAGED.reset(token)


def _managed(path: Path) -> bool:
    return any(path == root or root in path.parents for root in _MANAGED.get())


@contextmanager
def _connect(root: Path):
    _private(root)
    _private(root / 'runs')
    database = root / 'registry.sqlite3'
    safe_path(root, 'registry.sqlite3')
    fd = os.open(database, os.O_CREAT | os.O_RDWR, 0o600)
    os.close(fd)
    database.chmod(0o600)
    connection = sqlite3.connect(database, timeout=30)
    connection.execute('PRAGMA synchronous=FULL')
    connection.execute('''CREATE TABLE IF NOT EXISTS runs (
        storage_id TEXT PRIMARY KEY, public_path TEXT NOT NULL UNIQUE,
        run_id TEXT NOT NULL, kind TEXT NOT NULL, device INTEGER NOT NULL, inode INTEGER NOT NULL)''')
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _identity(directory: Path):
    stat = directory.stat()
    return stat.st_dev, stat.st_ino


def _public_id(directory: Path) -> str | None:
    ids = set()
    for name in ('result.json', 'interaction_request.json', 'details/manifest.json'):
        path = safe_path(directory, name)
        if path.is_file():
            value = read_object(path).get('run_id')
            if value is not None:
                if not isinstance(value, str) or not value:
                    raise PersistenceError('Invalid public run identity')
                ids.add(value)
    if len(ids) > 1:
        raise PersistenceError('Conflicting public run identities')
    return next(iter(ids), None)


def _paths(root, row, public) -> RunPaths:
    storage, _, run_id, kind, _, _ = row
    state = safe_path(root, f'runs/{storage}')
    if not state.is_dir():
        raise PersistenceError('Private continuity directory is missing')
    return RunPaths(public, state, storage, run_id, kind)


def create_run(directory, run_id: str, kind='single', *, adopt=False) -> RunPaths:
    """Register a new, empty public destination. Existing bindings never get replaced."""
    public = _normalize(directory)
    if not isinstance(run_id, str) or not run_id or kind not in KINDS:
        raise PersistenceError('Invalid run identity or storage kind')
    if _managed(public):
        return RunPaths(public, public, None, run_id, kind, managed=True)
    root = state_root()
    if public == root or root in public.parents or public in root.parents:
        raise PersistenceError('Public and private directories overlap')
    if public.exists() and (not public.is_dir() or (any(public.iterdir()) and not (adopt and kind == 'benchmark'))):
        raise PersistenceError('Public destination must be empty')
    with _connect(root) as db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute('SELECT 1 FROM runs WHERE public_path=?', (str(public),)).fetchone():
            raise PersistenceError('Public destination already bound to a run')
        public.mkdir(parents=True, exist_ok=True)
        storage = uuid.uuid4().hex
        state = root / 'runs' / storage
        _private(state)
        device, inode = _identity(public)
        db.execute('INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)',
                   (storage, str(public), run_id, kind, device, inode))
    return RunPaths(public, state, storage, run_id, kind)


def resolve_run(directory) -> RunPaths:
    """Exact binding, unique proven move, complete legacy layout; otherwise refuse.

    An OFF pause has no public identity: it is resolvable only at its registered
    path. A live original plus a copy is rejected before any continuity read.
    """
    public = _normalize(directory)
    if _managed(public):
        return RunPaths(public, public, None, _public_id(public), None, managed=True)
    if not public.is_dir():
        raise PersistenceError('Public directory does not exist')
    root = state_root()
    identity = _public_id(public)
    # Detection alone must not create a registry, even for legacy input.
    if (root / 'registry.sqlite3').exists():
        with _connect(root) as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT * FROM runs WHERE public_path=?', (str(public),)).fetchone()
            if row:
                if _identity(public) != row[4:6] or identity is not None and identity != row[2]:
                    raise PersistenceError('Public destination no longer matches its binding')
                return _paths(root, row, public)
            if identity is not None:
                rows = db.execute('SELECT * FROM runs WHERE run_id=?', (identity,)).fetchall()
                if len(rows) > 1:
                    raise PersistenceError('Ambiguous moved run identity')
                if rows:
                    row = rows[0]
                    original = _normalize(row[1])
                    if original.exists():
                        raise PersistenceError('Public copy cannot claim a live run binding')
                    paths = _paths(root, row, public)
                    device, inode = _identity(public)
                    db.execute('UPDATE runs SET public_path=?, device=?, inode=? WHERE storage_id=?',
                               (str(public), device, inode, row[0]))
                    return paths
    required = ('run_config.json', 'resolved_config.json', 'manifest.json')
    if all(safe_path(public, name).is_file() for name in required) and any(
            safe_path(public, name).is_file() for name in ('suspended_state.json', 'batch_request.json', 'interruption.json')):
        config = read_object(public / 'resolved_config.json')
        manifest = read_object(public / 'manifest.json')
        run_id = config.get('run_id')
        if not isinstance(run_id, str) or manifest.get('run_id') != run_id or not manifest.get('started_at'):
            raise PersistenceError('Incomplete legacy continuity identity')
        return RunPaths(public, public, None, run_id, None, legacy=True)
    raise PersistenceError('No unambiguous continuity state for this public directory')


def paths_for_state(directory) -> RunPaths | None:
    """Internal reverse lookup, including batch item paths; never claims a public copy."""
    state = _normalize(directory)
    if _managed(state):
        return None
    root = state_root()
    if not (root / 'registry.sqlite3').is_file():
        return None
    with _connect(root) as db:
        for row in db.execute('SELECT * FROM runs'):
            base = root / 'runs' / row[0]
            if state == base or base in state.parents:
                relative = state.relative_to(base)
                return RunPaths(Path(row[1]) / relative, state, row[0], row[2], row[3])
    return None


def continuity_directory(directory) -> str:
    """Resolve public entry points, allowing internal calls already using private paths."""
    paths = paths_for_state(directory)
    return str(paths.state_dir if paths else resolve_run(directory).state_dir)
