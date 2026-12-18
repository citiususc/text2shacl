"""A run's ontology → its persistent Ontology Store entry → its vector index: shared, read-only, per content.

    embedder = default_embedder()                       # Qwen3 Embedding 0.6B on Databricks, persistent query cache
    index = shared_vector_index(graph, embedder)        # graph from shared_ontology_graph (tagged)

How a run gets the vector index of the ontology it reads:

1. a graph seeded by the store (``PreparedOntology.register_shared``: the benchmark) already names its prepared
   entry;
2. any other graph parsed by ``shared_ontology_graph`` (a CLI run on a file) is prepared now: its exact content is
   written once to ``<store>/inline/<sha256>.<ext>`` (content-addressed) and prepared as a one-document ontology
   (imports not followed: the run reads exactly that content); a later run, in any process, reuses the entry;
3. ``ensure_vector_index`` then reuses the entry's index for this embedding contract, or builds it (first use of an
   ontology: every eligible term is embedded once, through the persistent cache).

An untagged graph (built by hand) has no content key: ``shared_vector_index`` refuses it (``VectorIndexError``) —
never a silent run without the semantic channel. ``embeddings_disabled()`` is the explicit switch
(``TEXT2SHACL_ONTOLOGY_EMBEDDINGS=off``) for ablations, historical reproduction and the offline test harness; a caller that
honours it must record that the semantic channel was disabled.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path
from typing import Optional

from text2shacl.ontology.embeddings.embeddings import QWEN3_SPEC, DatabricksEmbeddingProvider, Embedder, EmbeddingCache
from text2shacl.ontology.resources import graph_key, graph_source, lookup, shared_resource
from text2shacl.ontology.embeddings.vector_index import VectorIndex, VectorIndexError, ensure_vector_index

EMBEDDINGS_SWITCH = "TEXT2SHACL_ONTOLOGY_EMBEDDINGS"
_EXTENSIONS = {"turtle": "ttl", "xml": "rdf", "nt": "nt", "nquads": "nq", "trig": "trig", "n3": "n3",
               "json-ld": "jsonld"}


def embeddings_disabled() -> bool:
    """True when ``TEXT2SHACL_ONTOLOGY_EMBEDDINGS`` is ``off`` / ``0`` / ``false`` (explicit; never inferred)."""
    return os.environ.get(EMBEDDINGS_SWITCH, "").strip().lower() in ("off", "0", "false", "no")


def default_embedder(attempt_limiter=None) -> Embedder:
    """The default embedding space: Qwen3 Embedding 0.6B (Databricks), 1024 dims, persistent cache.
    ``attempt_limiter``: an execution's admission of every physical request."""
    provider = (DatabricksEmbeddingProvider(QWEN3_SPEC) if attempt_limiter is None
                else DatabricksEmbeddingProvider(QWEN3_SPEC, attempt_limiter=attempt_limiter))
    return Embedder(provider, EmbeddingCache.default(QWEN3_SPEC))


def _format(filename: str, format_hint: Optional[str]) -> str:
    if format_hint in _EXTENSIONS:
        return format_hint
    from rdflib.util import guess_format
    guessed = guess_format(filename or "") or "turtle"
    return guessed if guessed in _EXTENSIONS else "turtle"


def prepared_ontology(graph, store_root: Optional[Path] = None, *, binding=None):
    """The ``PreparedOntology`` of ``graph``'s content (see the module docstring).

    ``binding`` (``text2shacl.runtime.execution.OntologyStoreBinding``): an entry registered in
    this process from one of its shared read-only stores (a preinstalled ontology) is used as it is; any other content
    is prepared under ``binding.root`` — never in a shared store, never an entry prepared under another root."""
    if binding is not None:
        if store_root is not None:
            raise ValueError("give store_root or binding, not both")
        registered = lookup(graph_key(graph), "prepared") if graph_key(graph) is not None else None
        if registered is not None and binding.is_shared(registered.directory):
            return registered
        store_root = binding.root
    key = graph_key(graph)
    if key is None:
        raise VectorIndexError("the ontology graph has no content key (not from shared_ontology_graph): its vector "
                               "index cannot be identified")

    def prepare():
        from text2shacl.ontology.loader import OntologyDocument, OntologySpec
        from text2shacl.ontology.store import OntologyStore, default_store_root
        source = graph_source(graph)
        if source is None:
            raise VectorIndexError("the ontology content of this graph is not available to prepare it")
        content, filename, format_hint = source
        fmt = _format(filename, format_hint)
        root = Path(store_root or default_store_root())
        inline = root / "inline"
        inline.mkdir(parents=True, exist_ok=True)
        sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        path = inline / f"{sha}.{_EXTENSIONS[fmt]}"
        if not path.exists():
            temporary = inline / f".tmp-{sha}-{os.getpid()}-{uuid.uuid4().hex}"  # unique per thread
            temporary.write_text(content, encoding="utf-8")
            os.replace(temporary, path)
        spec = OntologySpec(name=f"inline-{sha[:16]}", documents=(OntologyDocument(path.name, fmt),),
                            base_dir=str(inline), imports="none")
        return OntologyStore(root).prepare(spec)

    prepared = lookup(key, "prepared") if store_root is None else None
    return prepared if prepared is not None else shared_resource(
        graph, f"prepared:{Path(store_root).resolve() if store_root else 'default'}", prepare)


def shared_vector_index(graph, embedder: Embedder, store_root: Optional[Path] = None, *,
                        binding=None) -> VectorIndex:
    """The vector index of ``graph``'s content in ``embedder``'s space, opened (or built) once per process.
    With ``binding`` an entry of a shared read-only store is only opened: a missing index for this embedding
    space is an explicit ``VectorIndexError`` (it was not prepared), never a build into the shared store."""
    from text2shacl.ontology.embeddings.representations import INCLUSION_VERSION, LANGUAGE_POLICY, TEMPLATE_VERSION
    from text2shacl.ontology.resources import ontology_catalog
    from text2shacl.ontology.embeddings.vector_index import INDEX_FORMAT, open_vector_index
    prepared = prepared_ontology(graph, store_root, binding=binding)
    if binding is not None and binding.is_shared(prepared.directory):
        name = (f"vector_index:{embedder.spec.space_key()}|{TEMPLATE_VERSION}|{LANGUAGE_POLICY}|{INCLUSION_VERSION}"
                f"|{INDEX_FORMAT}|{prepared.identity}|{Path(prepared.directory).resolve()}")

        def open_only():
            index = open_vector_index(prepared, embedder, graph=graph, catalog=ontology_catalog(graph))
            if index is None:
                raise VectorIndexError(f"the shared ontology entry {prepared.identity} is not prepared for the "
                                       f"embedding space {embedder.spec.space_key()}: its index must be built by the "
                                       f"administrator's preparation, never during a run")
            return index
        index = shared_resource(graph, name, open_only)
        embedder._check_version(index.model_version)
        return index
    # The process cache is keyed by the whole representation contract and the store entry, and every
    # index it returns is checked against this embedder's model version, as opening one from disk is.
    name = (f"vector_index:{embedder.spec.space_key()}|{TEMPLATE_VERSION}|{LANGUAGE_POLICY}|{INCLUSION_VERSION}"
            f"|{INDEX_FORMAT}|{prepared.identity}|{Path(prepared.directory).resolve()}")
    index = shared_resource(graph, name, lambda: ensure_vector_index(prepared, embedder, graph=graph,
                                                                     catalog=ontology_catalog(graph)))
    embedder._check_version(index.model_version)
    return index


__all__ = ["EMBEDDINGS_SWITCH", "embeddings_disabled", "default_embedder", "prepared_ontology",
           "shared_vector_index"]
