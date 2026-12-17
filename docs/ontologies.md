# Ontologies

Every run needs a domain ontology (OWL or RDFS). It provides the vocabulary the shapes may use: only terms the
Ontology Linker finds and authorizes in it, terms configured explicitly, and targets derived from them by recorded
fallback rules reach the generated SHACL. The domain
context and the generation guidance never authorize a term that the ontology does not contain.

## Giving the ontology to a run

`input.ontology_file` names a local file; its syntax is inferred from the file name: `.ttl` (Turtle), `.rdf`, `.owl`
or `.xml` (RDF/XML), `.nt` (N-Triples), `.nq` (N-Quads), `.trig` (TriG); any other name is read as Turtle.
`input.ontology` gives it inline, read as Turtle. A run uses exactly that
content: `owl:imports` are not followed, so an ontology that depends on imported modules must be given as one
document that contains them.

From the ontology, the run builds a *term catalog*: the classes, properties and individuals with their labels,
descriptions, domains, ranges, hierarchies and inverses. The Ontology Linker retrieves candidate terms from the
catalog, and Ontology Context answers the agents' bounded questions about it (see [Architecture](architecture.md)).

## Retrieval and vector indexes

The Ontology Linker ranks candidate terms with three channels, fused by Reciprocal Rank Fusion: exact name matches,
lexical similarity (normalized Levenshtein) and, optionally, vector similarity over embeddings of the terms' names,
descriptions and relations. Exact matches are always kept.

The vector channel needs a *vector index* of the ontology in the embedding space of the Qwen3 Embedding 0.6B model
(1,024 dimensions), served by the Databricks endpoint `databricks-qwen3-embedding-0-6b`.

- The first run over an ontology prepares it in the *ontology store* (`TEXT2SHACL_ONTOLOGY_STORE`, by default
  `~/.cache/text2shacl/ontology_store`) and builds its index once; later runs over the same content reuse it.
  Embeddings are cached in `TEXT2SHACL_EMBEDDING_CACHE`.
- The queries (the mentions of each requirement) are embedded at run time.
- `ontology_linker.semantic.enabled: false` turns the vector channel off, and so does
  `TEXT2SHACL_ONTOLOGY_EMBEDDINGS=off` in the environment for the persistent index (the default
  `semantic.source: vector_index`): the Linker then uses exact and lexical retrieval only.

An index is identified by the exact ontology document it was built from and by its embedding space. A changed
ontology gets a new index; a damaged index is detected and never used.

## Preparing an ontology in advance

Any ontology can be prepared before its first run. `scripts/prepare_ontology.py` (in the repository) prepares an
ontology in the store; this generic preparation is independent of the benchmark ontologies, which have their own
preparation (see [Evaluation](evaluation.md#benchmark-ontologies)). Its argument is
a small JSON specification whose paths are relative to it:

```json
{"name": "library", "documents": [{"path": "library.ttl"}], "imports": "none"}
```

```bash
python scripts/prepare_ontology.py spec.json                        # graph, catalog and vector index
python scripts/prepare_ontology.py spec.json --embeddings off       # graph and catalog only (no embedding call)
python scripts/prepare_ontology.py spec.json --manifest prepared.json  # also write what was prepared
python scripts/prepare_ontology.py spec.json --import-index DIR      # install a distributed index
```

`--store DIR` selects another store. A specification may list several documents (each with an optional `format`)
and may resolve `owl:imports` from local files (`"imports": "local"`, with an `import_map` from import IRIs to
local paths).

### Distributed indexes

A vector index can be shipped with an ontology as a directory of six files (`manifest.json`, `rows.json`,
`texts.jsonl`, `lexical.npy`, `descriptive.npy`, `structural.npy`). `--import-index DIR` installs it in the store
without embedding anything: it is first validated against the prepared ontology and the embedding space, and an
index of another ontology, of another embedding space, or with a damaged or missing file is refused.

An index built elsewhere can be installed this way, but rebuilding an index needs a compatible embedding provider
with access to the same embedding model, and an index rebuilt later is not guaranteed to be identical to an earlier
one.

In this copy of the repository, the indexes of five of the six NL2SHACL-Bench ontologies (DBpedia, DCAT, ePO, Invoice
and SNIK) are still in `external/ontologies/<dataset>/index/`. <span class="t2s-planned">final release</span> The benchmark ontologies and their indexes
are not distributed: they are obtained and indexed locally (see [Evaluation](evaluation.md#benchmark-ontologies)).

## Ontologies in the HTTP service

The service keeps each workspace's uploaded ontologies separately, and an administrator may offer preinstalled
ontologies whose files are verified against a pinned manifest. See [HTTP API](http-api.md).
