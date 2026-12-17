"""Workspace-scoped catalog over the canonical ontology loader and store.

Only trusted server-created staging paths enter register(); HTTP must stream its
file under the workspace and enforce the byte limit before calling this method.
No uploaded filename is ever used as a filesystem path. No inference occurs here.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
import uuid
import copy

from rdflib.namespace import OWL

from text2shacl.ontology.loader import OntologyDocument, OntologySpec, load_ontology, ontology_identity
from text2shacl.ontology.store import OntologyStore
from .errors import ServiceError, not_found
from .jobs import require_workspace, TERMINAL
from .public_catalog import PublicCatalog

FORMATS = {'turtle': 'ttl', 'xml': 'rdf', 'nt': 'nt', 'n3': 'n3', 'json-ld': 'jsonld'}


class Catalog:
    def __init__(self, workspaces):
        self.workspaces = workspaces
        self.db, self.settings, self.clock = workspaces.db, workspaces.settings, workspaces.clock
        self.public = PublicCatalog(self.db, self.settings)

    def _row(self, connection, workspace, identifier):
        require_workspace(connection, workspace)
        row = connection.execute('SELECT * FROM ontologies WHERE workspace_id=? AND id=? AND deleted=0',
                                 (workspace, identifier)).fetchone()
        if row is None:
            raise not_found()
        return row

    @staticmethod
    def _public(row):
        return dict(ontology_id=row['id'], name=row['name'], origin='private',
                    content_sha256=row['content_sha256'], identity=row['identity'], format=row['format'],
                    triples=row['triples'], terms=row['terms'],
                    preparation={'status': 'READY', 'error': None}, indexes=[], created_at=row['created'])

    def get(self, workspace, identifier):
        with self.db.read() as connection:
            require_workspace(connection, workspace)
            if identifier in self.public.entries:
                return copy.deepcopy(self.public.entries[identifier])
            return self._public(self._row(connection, workspace, identifier))

    def list(self, workspace, *, include_preinstalled=False):
        with self.db.read() as connection:
            require_workspace(connection, workspace)
            private = [self._public(row) for row in connection.execute(
                'SELECT * FROM ontologies WHERE workspace_id=? AND deleted=0 ORDER BY created,id', (workspace,))]
            return private + copy.deepcopy(list(self.public.entries.values())) if include_preinstalled else private

    def _storage_bytes(self, workspace):
        return sum(path.stat().st_size for path in (self.workspaces.root / workspace).rglob('*') if path.is_file())

    def _limit(self, value, limit):
        if self.settings.deployment_mode == 'remote' and value > limit:
            raise ServiceError('PAYLOAD_TOO_LARGE', 'Ontology exceeds the workspace resource limit.', 413)

    def register(self, workspace, staging, *, format, name='Ontology'):
        """Publish one complete lexical entry, or return an existing same-workspace byte duplicate.

        Returns (public_entry, created). A failed parse/quota check publishes no
        catalog row and removes any newly built store entry. Index preparation is
        a separate budgeted job, never silently performed by registration.
        """
        if format not in FORMATS:
            raise ServiceError('VALIDATION_ERROR', 'Unsupported ontology format.', 422)
        with self.workspaces.mutation(workspace):
            with self.db.read() as connection:
                require_workspace(connection, workspace)
            directory = (self.workspaces.root / workspace).resolve()
            staging = Path(staging)
            if staging.is_symlink() or not staging.resolve().is_relative_to(directory):
                raise ValueError('Staging file is outside the owning workspace.')
            # Registration defensively repeats the byte check; the adapter must
            # already have enforced it while streaming, without Content-Length.
            self._limit(staging.stat().st_size, self.settings.quotas.max_upload_bytes)
            data = staging.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            with self.db.read() as connection:
                duplicate = connection.execute('SELECT * FROM ontologies WHERE workspace_id=? AND content_sha256=?',
                                               (workspace, digest)).fetchone()
                if duplicate is not None and not duplicate['deleted']:
                    return self._public(duplicate), False
                if duplicate is not None:
                    format = duplicate['format']
            # XML DTDs/entities are unnecessary for RDF upload. Refuse all of
            # them, including internal expansion and UTF-16/32 encodings. The
            # canonical loader separately refuses JSON-LD contexts and @import.
            if format == 'xml' and re.search(rb'<!\s*(?:DOCTYPE|ENTITY)\b', data.replace(b'\x00', b''), re.I):
                raise ServiceError('VALIDATION_ERROR', 'XML DTDs and entities are not permitted.', 422)
            spec = OntologySpec('uploaded', (OntologyDocument(str(staging), format),),
                                base_dir=str(directory), imports='none')
            try:
                loaded = load_ontology(spec)
                if self.settings.deployment_mode == 'remote' and any(loaded.graph.triples((None, OWL.imports, None))):
                    raise ServiceError('VALIDATION_ERROR', 'Ontology imports are not permitted.', 422)
                self._limit(len(loaded.graph), self.settings.quotas.max_triples)
            except ServiceError:
                raise
            except Exception:
                raise ServiceError('VALIDATION_ERROR', 'Ontology could not be parsed safely.', 422) from None
            store_root = directory / 'ontology_store'
            identity = ontology_identity(spec)
            existed = (store_root / identity).exists()
            lock_path = store_root / ('.lock-' + identity)
            lock_existed = lock_path.exists()
            source = None
            published = False
            try:
                prepared = OntologyStore(store_root).prepare(spec)
                # The term quota reads the store's own catalog count (the semantic core builds the catalog once):
                # over it, the new store entry is rolled back below like any other failed publication.
                self._limit(prepared.manifest['catalog']['entities'], self.settings.quotas.max_terms)
                identifier = duplicate['id'] if duplicate is not None else 'ont_' + uuid.uuid4().hex
                uploads = directory / 'uploads'
                uploads.mkdir(mode=0o700, exist_ok=True)
                source = uploads / (identifier + '.' + FORMATS[format])
                projected = self._storage_bytes(workspace) - (staging.stat().st_size if source.exists() else 0)
                self._limit(projected, self.settings.quotas.max_workspace_bytes)
                # Retain exact uploaded bytes for the same canonical store
                # identity on execution. Rename adds no second quota charge.
                if not source.exists():
                    staging.replace(source)
                    published = True
                # Only a safe presentation basename is retained; not a path.
                display = str(name).replace('\\', '/').rsplit('/', 1)[-1]
                display = ''.join(c for c in display if c.isprintable()).strip() or 'Ontology'
                with self.db.transaction() as connection:
                    require_workspace(connection, workspace)
                    if duplicate is not None:  # an explicitly deleted upload may be registered again
                        connection.execute('UPDATE ontologies SET deleted=0,name=? WHERE workspace_id=? AND id=?',
                                           (display, workspace, identifier))
                    else:
                        connection.execute('''INSERT INTO ontologies(id,workspace_id,content_sha256,name,format,
                            identity,triples,terms,created) VALUES(?,?,?,?,?,?,?,?,?)''',
                                           (identifier, workspace, digest, display, format, identity,
                                            prepared.manifest['document']['triples'],
                                            prepared.manifest['catalog']['entities'], self.clock()))
                return self.get(workspace, identifier), True
            except BaseException:
                if published:
                    source.unlink(missing_ok=True)
                if not existed and (store_root / identity).exists():
                    shutil.rmtree(store_root / identity)
                if not lock_existed:
                    lock_path.unlink(missing_ok=True)
                raise

    def delete(self, workspace, identifier):
        with self.workspaces.mutation(workspace), self.db.transaction() as connection:
            require_workspace(connection, workspace)
            if identifier in self.public.entries:
                raise ServiceError('PREINSTALLED_READ_ONLY', 'Preinstalled ontologies are read-only.', 403)
            row = self._row(connection, workspace, identifier)
            references = connection.execute('''SELECT j.status FROM ontology_references r JOIN jobs j
                ON j.id=r.run_id AND j.workspace_id=r.workspace_id
                WHERE r.workspace_id=? AND r.ontology_id=?''', (workspace, identifier)).fetchall()
            if any(ref['status'] not in TERMINAL for ref in references):
                raise ServiceError('ONTOLOGY_IN_USE', 'Ontology is referenced by an unfinished run.', 409)
            connection.execute('UPDATE ontologies SET deleted=1 WHERE workspace_id=? AND id=?', (workspace, identifier))
            if not references:
                path = self.workspaces.root / workspace / 'ontology_store' / row['identity']
                if path.exists():
                    shutil.rmtree(path)
                (self.workspaces.root / workspace / 'uploads' /
                 (identifier + '.' + FORMATS[row['format']])).unlink(missing_ok=True)

    def content(self, workspace, identifier):
        """Private execution input; never returned as an unfiltered HTTP record."""
        with self.workspaces.lease(workspace), self.db.read() as connection:
            require_workspace(connection, workspace)
            if identifier in self.public.entries:
                return self.public.content(identifier)
            row = self._row(connection, workspace, identifier)
            path = self.workspaces.root / workspace / 'uploads' / (identifier + '.' + FORMATS[row['format']])
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != row['content_sha256']:
                raise ServiceError('SERVICE_UNAVAILABLE', 'Ontology content failed its integrity check.', 503)
            return data, row['format'], row['identity']

    def reference(self, connection, workspace, identifier, run):
        if identifier in self.public.entries:
            require_workspace(connection, workspace)
            if connection.execute('SELECT 1 FROM jobs WHERE workspace_id=? AND id=?', (workspace, run)).fetchone() is None:
                raise not_found()
            connection.execute('INSERT OR IGNORE INTO public_ontology_references VALUES(?,?,?)', (workspace, run, identifier))
            return
        self._row(connection, workspace, identifier)
        if connection.execute('SELECT 1 FROM jobs WHERE workspace_id=? AND id=?', (workspace, run)).fetchone() is None:
            raise not_found()
        connection.execute('INSERT OR IGNORE INTO ontology_references VALUES(?,?,?)', (workspace, run, identifier))
