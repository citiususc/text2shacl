"""Real ontology services with fake vectors / embeddings off, and the explicit import of a distributed index."""
from tests.support.paths import ROOT as TEST_ROOT
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

ROOT = TEST_ROOT
import numpy as np  # noqa: E402
import scripts.prepare_ontology as po  # noqa: E402
from text2shacl.ontology.embeddings.embeddings import Embedder, EmbeddingModelSpec, ProviderBatch  # noqa: E402
from text2shacl.ontology.embeddings.vector_index import VectorIndexError, open_vector_index  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(('ok  ' if condition else 'FAIL') + name)


class Fake:
    spec = EmbeddingModelSpec('fake', 'offline', 2, revision='fixture-v1')
    def __init__(self):
        self.calls = 0
    def embed(self, texts):
        self.calls += 1
        return ProviderBatch(np.tile(np.array([[1., 0.]], dtype=np.float32), (len(texts), 1)), 'fixture-v1', len(texts))


def _published(store, ready):
    vectors = store / ready.directory.name / 'vectors'
    return sorted(p.name for p in vectors.iterdir() if p.name.startswith('vix-')) if vectors.exists() else []


def import_checks(base, spec, source):
    """A distributed index (the six files of one index directory) is installed, never rebuilt."""
    builder = Fake()
    ready, built = po.prepare(spec, base / 'built', embeddings='on', embedder_factory=lambda: Embedder(builder))
    distributed = base / 'distributed'
    shutil.copytree(built['path'] + '/vectors/' + Path(built['vectors']['path']).name, distributed)
    fake = Fake()
    target, record = po.prepare(spec, base / 'clean', import_index=distributed, embedder_factory=lambda: Embedder(fake))
    index = open_vector_index(target, Embedder(fake))
    query = np.array([1., 0.], dtype=np.float32)
    check('import into a clean store: published, opened and searched with zero embedding calls',
          fake.calls == 0 and record['vectors']['state'] == 'imported' and index is not None
          and Path(record['vectors']['path']).name == Path(built['vectors']['path']).name
          and index.search(query, 'lexical', k=5) == built_index(ready, builder).search(query, 'lexical', k=5))
    _, again = po.prepare(spec, base / 'clean', import_index=distributed, embedder_factory=lambda: Embedder(fake))
    check('a second import reuses the installed index (no embedding call)', fake.calls == 0 and again['vectors']['reused'])
    corrupt = base / 'corrupt'
    shutil.copytree(distributed, corrupt)
    data = bytearray((corrupt / 'lexical.npy').read_bytes())
    data[-1] ^= 0xFF
    (corrupt / 'lexical.npy').write_bytes(bytes(data))
    check('a damaged index is refused, nothing is published and nothing is embedded',
          raises(VectorIndexError, lambda: po.prepare(spec, base / 'fresh', import_index=corrupt,
                                                      embedder_factory=lambda: Embedder(fake)))
          and fake.calls == 0 and not _published(base / 'fresh', target))
    other = base / 'other.ttl'
    other.write_text(source.read_text() + '<urn:Author> a <http://www.w3.org/2002/07/owl#Class> .\n')
    other_spec = po.OntologySpec.from_mapping({'name': 'other', 'documents': [{'path': 'other.ttl'}], 'imports': 'none'},
                                              base_dir=str(base))
    check('the index of another ontology document is refused (no embedding call)',
          raises(VectorIndexError, lambda: po.prepare(other_spec, base / 'fresh', import_index=distributed,
                                                      embedder_factory=lambda: Embedder(fake))) and fake.calls == 0)
    class OtherSpace(Fake):
        spec = EmbeddingModelSpec('fake', 'offline', 2, revision='fixture-v2')
    check('an index of another embedding space is refused (no embedding call)',
          raises(VectorIndexError, lambda: po.prepare(spec, base / 'space', import_index=distributed,
                                                      embedder_factory=lambda: Embedder(OtherSpace()))))
    extra = base / 'extra'
    shutil.copytree(distributed, extra)
    (extra / 'notes.txt').write_text('x')
    missing = base / 'missing'
    shutil.copytree(distributed, missing)
    (missing / 'texts.jsonl').unlink()
    check('an index directory with an unexpected or a missing file is refused',
          raises(VectorIndexError, lambda: po.prepare(spec, base / 'fresh', import_index=extra,
                                                      embedder_factory=lambda: Embedder(fake)))
          and raises(VectorIndexError, lambda: po.prepare(spec, base / 'fresh', import_index=missing,
                                                          embedder_factory=lambda: Embedder(fake))))
    installed = Path(record['vectors']['path'])
    damaged = bytearray((installed / 'descriptive.npy').read_bytes())
    damaged[-1] ^= 0xFF
    (installed / 'descriptive.npy').write_bytes(bytes(damaged))
    _, repaired = po.prepare(spec, base / 'clean', import_index=distributed, embedder_factory=lambda: Embedder(fake))
    check('a damaged installed index is quarantined and replaced by the validated copy, without embedding',
          fake.calls == 0 and not repaired['vectors']['reused']
          and (installed / 'descriptive.npy').read_bytes() == (distributed / 'descriptive.npy').read_bytes())
    mapping = base / 'spec.json'
    capture = io.StringIO()
    with contextlib.redirect_stderr(capture), contextlib.redirect_stdout(io.StringIO()):
        refused = po.main([str(mapping), '--store', str(base / 'cli'), '--import-index', str(distributed),
                           '--embeddings', 'off'])
    with patch.object(po, 'default_embedder', lambda: Embedder(fake)), contextlib.redirect_stdout(io.StringIO()):
        imported = po.main([str(mapping), '--store', str(base / 'cli'), '--import-index', str(distributed)])
    check('CLI --import-index installs the index; with --embeddings off it is a usage error',
          refused == 2 and 'cannot be combined' in capture.getvalue() and imported == 0 and fake.calls == 0)


def built_index(ready, builder):
    return open_vector_index(ready, Embedder(builder))


def raises(kind, action):
    try:
        action()
    except kind:
        return True
    return False


def main():
    with tempfile.TemporaryDirectory(prefix='prepare-test-') as tmp:
        base = Path(tmp)
        source = base / 'source.ttl'
        source.write_text('@prefix owl: <http://www.w3.org/2002/07/owl#> .\n'
                          '@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n'
                          '<urn:Book> a owl:Class; rdfs:label "Book" .\n')
        spec = po.OntologySpec.from_mapping({'name': 'tiny', 'documents': [{'path': 'source.ttl'}], 'imports': 'none'}, base_dir=str(base))
        with patch.object(po, 'default_embedder', side_effect=AssertionError('off means no embedder')):
            ready, record = po.prepare(spec, base / 'store', embeddings='off')
        check('off prepares graph/catalog and no vector files', record['vectors']['state'] == 'disabled'
              and not (ready.directory / 'vectors').exists() and len(ready.catalog()) == 1)
        fake = Fake()
        _, first = po.prepare(spec, base / 'store', embeddings='on', embedder_factory=lambda: Embedder(fake))
        calls = fake.calls
        _, second = po.prepare(spec, base / 'store', embeddings='on', embedder_factory=lambda: Embedder(fake))
        check('real index built with fake vectors then reused without embedding calls', calls > 0 and fake.calls == calls
              and not first['vectors']['reused'] and second['vectors']['reused'])
        check('resource identity/hash/path retained', first['identity'] == ready.identity
              and first['document']['sha256'] == hashlib.sha256(ready.document_text.encode()).hexdigest()
              and Path(first['path']) == ready.directory)
        mapping = base / 'spec.json'
        mapping.write_text(json.dumps({'name': 'tiny', 'documents': [{'path': 'source.ttl'}], 'imports': 'none'}))
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            code = po.main([str(mapping), '--store', str(base / 'store'), '--output', str(base / 'out.ttl'), '--embeddings', 'off'])
        check('CLI off uses same service and canonical document', code == 0 and (base / 'out.ttl').read_text() == ready.document_text)
        import_checks(base, spec, source)
    ok = all(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
