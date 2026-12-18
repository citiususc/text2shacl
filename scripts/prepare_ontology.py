"""Prepare local ontology graph/catalog and optionally its framework vector index.

SPEC.json paths are relative to its directory; --manifest writes resource state.
--embeddings off prepares no vectors. Default 'auto' honours
TEXT2SHACL_ONTOLOGY_EMBEDDINGS; 'on' explicitly enables the default pinned space.
--import-index DIR installs a distributed index (its six files) instead of building
one: validated against the prepared ontology and the default embedding space, never
embedded again (an incompatible or damaged index is an error).
No source fetching, dotenv loading or alternate embedding algorithm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))

from text2shacl.ontology.loader import OntologySpec  # noqa: E402
from text2shacl.ontology.store import OntologyStore, default_store_root  # noqa: E402
from text2shacl.ontology.embeddings.vector_index import (VectorIndexError, ensure_vector_index,  # noqa: E402
                                                         import_vector_index)
from text2shacl.ontology.embeddings.embeddings import EmbeddingModelChanged  # noqa: E402
from text2shacl.ontology.embeddings.vector_resources import default_embedder, embeddings_disabled  # noqa: E402


def prepare(spec, store, *, embeddings='auto', embedder_factory=None, import_index=None):
    """One preparation path, also injectable with a fake embedder for offline checks. ``import_index``: the directory
    of a distributed vector index to install (validated, never rebuilt) instead of building one."""
    if import_index is not None and embeddings == 'off':
        raise ValueError('--import-index installs a vector index: it cannot be combined with --embeddings off')
    ready = OntologyStore(store).prepare(spec)
    record = {**ready.manifest, 'identity': ready.identity, 'state': 'reused' if ready.reused else 'built',
              'path': str(ready.directory), 'document': ready.manifest['document'],
              'catalog': ready.manifest['catalog'], 'loader': ready.manifest['loader']}
    enabled = embeddings == 'on' or embeddings == 'auto' and not embeddings_disabled()
    if import_index is not None:
        embedder = (embedder_factory or default_embedder)()
        index = import_vector_index(ready, import_index, embedder)
        record['vectors'] = {**index.stats(), 'state': 'imported', 'path': str(index.directory),
                             'contract': index.manifest['contract'], 'embedder': embedder.stats.record()}
    elif enabled:
        embedder = (embedder_factory or default_embedder)()
        index = ensure_vector_index(ready, embedder)
        record['vectors'] = {**index.stats(), 'path': str(index.directory),
                             'contract': index.manifest['contract'], 'embedder': embedder.stats.record()}
    else:
        record['vectors'] = {'state': 'disabled'}
    return ready, record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path, nargs='?')
    parser.add_argument('--store', type=Path, default=None)
    parser.add_argument('--output', type=Path, help='canonical Turtle (single spec only)')
    parser.add_argument('--manifest', '--summary', dest='manifest', type=Path)
    parser.add_argument('--embeddings', choices=('auto', 'on', 'off'), default='auto')
    parser.add_argument('--import-index', type=Path, help='directory of a distributed vector index to install')
    args = parser.parse_args(argv)
    if not args.spec:
        parser.error('provide one SPEC.json')
    try:
        spec = OntologySpec.from_mapping(json.loads(args.spec.read_text(encoding='utf-8')),
                                         base_dir=str(args.spec.resolve().parent))
        ready, record = prepare(spec, args.store or default_store_root(), embeddings=args.embeddings,
                                import_index=args.import_index)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(ready.document_text, encoding='utf-8')
        print(json.dumps({spec.name: record}, sort_keys=True))
        if args.manifest:
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    except Exception as exc:
        # Provider exception text can carry a request/secret. Only local input and index
        # validation errors are suitable for display.
        local = (OSError, ValueError, VectorIndexError, EmbeddingModelChanged)
        message = str(exc) if isinstance(exc, local) else type(exc).__name__
        print(f'error: {message}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
