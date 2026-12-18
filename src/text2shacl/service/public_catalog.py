"""Admin-declared preinstalled ontologies. Open trusted stores; never prepare or lock them."""
import hashlib
import uuid

from text2shacl.ontology.loader import ontology_identity, load_ontology
from text2shacl.ontology.manifest import load_ontology_manifest, verify_files
from text2shacl.ontology.store import OntologyStore
from text2shacl.ontology.embeddings.embeddings import Embedder
from text2shacl.ontology.embeddings.vector_index import open_vector_index
from .errors import ServiceError


class PublicCatalog:
    def __init__(self, db, settings):
        self.db, self.settings = db, settings
        self.entries = {}
        self.handles = {}
        self.specs = {}

    def load(self):
        # The canonical manifest reader belongs to the installable package; pinned paths are
        # relative to the administrator's base_dir, never to wherever the package happens to be installed.
        path, repo = self.settings.preinstalled.locations()
        entries, handles, specs = {}, {}, {}
        if path is None:
            self.entries, self.handles, self.specs = entries, handles, specs
            return
        manifest = load_ontology_manifest(path, repo)
        for name, entry in manifest.datasets.items():
            if entry.status == 'blocked':
                continue
            verify_files(entry, repo)
            spec = entry.spec(repo)
            identity = ontology_identity(spec)
            prepared = None
            for root in self.settings.shared_store_roots():
                if (root / identity).is_dir():
                    # _validate verifies pinned artifact hashes before deserializing;
                    # unlike open(), it does not create locks/quarantine bad entries.
                    prepared = OntologyStore(root)._validate(identity)
                    break
            if prepared is not None:
                triples = prepared.manifest['document']['triples']
                terms = prepared.manifest['catalog']['entities']
                digest = prepared.manifest['document']['sha256']
            else:
                # Not prepared: its triples from the loader; its catalog (terms) exists only once prepared.
                loaded = load_ontology(spec)
                triples, terms = len(loaded.graph), None
                digest = hashlib.sha256(''.join(d['sha256'] for d in entry.documents).encode()).hexdigest()
            key = name + ':' + identity
            with self.db.transaction() as connection:
                row = connection.execute('SELECT id FROM public_ontologies WHERE entry_key=?', (key,)).fetchone()
                identifier = row[0] if row else 'ont_' + uuid.uuid4().hex
                if row is None:
                    connection.execute('INSERT INTO public_ontologies VALUES(?,?)', (identifier, key))
            indexes = []
            for provider in self.settings.providers:
                for model in provider.embedding:
                    embedding_spec = self.settings.embedding_spec(model)
                    # Listing never constructs an inference provider/cache. open_vector_index
                    # only needs spec and version verification, not an embedding transport.
                    embedder = Embedder(_IdentityProvider(embedding_spec))
                    ready = prepared is not None and open_vector_index(prepared, embedder) is not None
                    indexes.append({'embedding_model': model, 'status': 'READY' if ready else 'NOT_PREPARED'})
            entries[identifier] = dict(ontology_id=identifier, name=name, origin='preinstalled', content_sha256=digest,
                identity=identity, format='turtle', triples=triples, terms=terms,
                preparation={'status': 'READY' if prepared else 'NOT_PREPARED', 'error': None},
                indexes=indexes, created_at=0.0)
            handles[identifier], specs[identifier] = prepared, spec
        self.entries, self.handles, self.specs = entries, handles, specs

    def content(self, identifier):
        prepared = self.register(identifier)
        return prepared.document_text.encode(), 'turtle', prepared.identity

    def register(self, identifier):
        """Make the administrator's prepared entry (its graph, catalog and vector indexes) this process's resource for
        the run input it is written as (``public-<id>.ttl``, see ``Executor.config``): the runtime then links on it
        and never prepares the ontology again. Every execution registers it, a resumption in a
        later process included."""
        prepared = self.handles[identifier]
        if prepared is None:
            raise ServiceError('SERVICE_UNAVAILABLE', 'Preinstalled ontology requires administrator preparation.', 503)
        prepared.register_shared('public-' + identifier + '.ttl')
        return prepared


class _IdentityProvider:
    def __init__(self, spec):
        self.spec = spec

    def embed(self, texts):
        raise RuntimeError('Catalog inspection never embeds content.')
