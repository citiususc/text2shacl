"""Benchmark ontology acquisition: pinned public sources, build recipes and the preparation entry point, offline.

    python tests/evaluation/test_benchmark_ontology_sources.py

* The pinned manifests (``evaluation/nl2shacl/ontologies/{sources,bundles}.json``) are consistent with each other and
  with the benchmark ontology manifest: every source a recipe reads is pinned by URL, bytes and SHA-256 at an
  immutable location (a commit of a Git repository, a versioned EU release, an official document), and nothing in
  them is a machine path.
* ``fetch`` downloads through an injected opener (no network): a present file with its pin is reused without any
  download; bytes that differ from the pin are refused and nothing is written for them; an EU table keeps the
  official file untouched and writes its pinned ``eu-skos-core-en/1`` derivative.
* ``build`` (copy, convert, union) installs an output only when it matches the benchmark pin; ``--check`` writes
  nothing; a missing or altered source and an unsafe path are refused.
* ``prepare_ontologies`` in a synthetic repository: obtains (downloads + builds) a missing file, prepares it with the
  generic preparation and a fake embedding space (dimensions, unit rows, model revision), reuses everything on a
  second run, imports an existing index without embedding, refuses an index of another embedding space, prepares
  without vectors with ``--embeddings off`` and reports a dataset whose source is altered as a failure.
"""
from tests.support.paths import ROOT as TEST_ROOT

import contextlib
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = TEST_ROOT
from evaluation.nl2shacl import prepare_ontologies  # noqa: E402
from evaluation.nl2shacl.ontologies import build as bundles  # noqa: E402
from evaluation.nl2shacl.ontologies import fetch as sources  # noqa: E402
from text2shacl.ontology.embeddings.embeddings import Embedder, EmbeddingModelSpec, ProviderBatch  # noqa: E402

CHECKS = []
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(("ok   " if condition else "FAIL ") + name)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Fake:
    """An offline embedding space whose provider returns unit rows (as a real provider's adapter does)."""

    def __init__(self, dimensions=2, revision="fixture-v1"):
        self.spec = EmbeddingModelSpec("fake", "offline", dimensions, revision=revision)
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        rows = np.zeros((len(texts), self.spec.dimensions), dtype=np.float32)
        for n, text in enumerate(texts):
            rows[n, len(text) % self.spec.dimensions] = 0.6
            rows[n, (len(text) + 1) % self.spec.dimensions] += 0.8
        return ProviderBatch(rows, self.spec.revision, len(texts))


class Opener:
    """url -> bytes; counts every request."""

    def __init__(self, served):
        self.served, self.requests = dict(served), []

    def __call__(self, url, accept):
        self.requests.append(url)
        return 200, url, self.served[url]


TOY = b"""@prefix ex: <http://example.org/toy#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Book a owl:Class ; rdfs:label "Book"@en ; rdfs:comment "A written work." .
ex:Author a owl:Class ; rdfs:label "Author" .
ex:writtenBy a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Author ; rdfs:label "written by" .
ex:title a owl:DatatypeProperty ; rdfs:domain ex:Book ; rdfs:label "title" .
"""
TOY_XML = b"""<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Class rdf:about="http://example.org/x#Thing"><rdfs:label xml:lang="en">Thing</rdfs:label></owl:Class>
</rdf:RDF>
"""
PART_A = b'@prefix ex: <http://example.org/u#> . ex:A ex:p [ ex:q "a" ] .\n'
PART_B = b'@prefix ex: <http://example.org/u#> . ex:B ex:p [ ex:q "b" ] .\n'
SCHEME = "http://publications.europa.eu/resource/authority/toy-table"
EU_TABLE = f"""<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:skos="http://www.w3.org/2004/02/skos/core#"
         xmlns:owl="http://www.w3.org/2002/07/owl#" xmlns:dc="http://purl.org/dc/elements/1.1/">
  <skos:ConceptScheme rdf:about="{SCHEME}"><owl:versionInfo>20990101-0</owl:versionInfo></skos:ConceptScheme>
  <skos:Concept rdf:about="{SCHEME}/ONE">
    <skos:inScheme rdf:resource="{SCHEME}"/>
    <skos:prefLabel xml:lang="en">one</skos:prefLabel><skos:prefLabel xml:lang="fr">un</skos:prefLabel>
    <skos:notation>1</skos:notation><dc:identifier>ONE</dc:identifier>
  </skos:Concept>
</rdf:RDF>
""".encode("utf-8")


def manifest_checks():
    pinned = sources.load_sources()
    recipe = json.loads(bundles.RECIPE.read_text(encoding="utf-8"))
    benchmark = json.loads(bundles.BENCHMARK_MANIFEST.read_text(encoding="utf-8"))
    check(f"sources.json pins every source by path, URL, bytes and SHA-256 ({len(pinned)} sources)",
          len(pinned) == 24 and all(r["path"] and r["url"].startswith(("http://", "https://"))
                                    and isinstance(r["bytes"], int) and r["bytes"] > 0 and HEX64.match(r["sha256"])
                                    for r in pinned.values()))
    eu = {k: r for k, r in pinned.items() if k.startswith("eu:")}
    check(f"each EU authority table is pinned to its versioned release, with the official file pinned ({len(eu)})",
          len(eu) == 11 and all(f"/distribution/{k[3:]}/{r['scheme_version']}/rdf/skos_core/" in r["url"]
                                and HEX64.match(r["official_copy"]["sha256"])
                                and r["derivative"]["filter"] == sources.EU_FILTER_VERSION for k, r in eu.items()))
    commit = re.compile(r"^https://raw\.githubusercontent\.com/[^/]+/[^/]+/[0-9a-f]{40}/")
    check("ChemROF and DBpedia come from a pinned commit of their repositories",
          commit.match(pinned["chemrof"]["url"]) and commit.match(pinned["dbpedia"]["url"]))
    by_path = {r["path"] for r in pinned.values()}
    read = [p for e in recipe["datasets"].values() for p in bundles.recipe_paths(e)]
    check("every source file a recipe reads is pinned in sources.json; the rest is the NL2SHACL-Dataset checkout",
          all(p[len(bundles.SOURCES_PREFIX):] in by_path for p in read if p.startswith(bundles.SOURCES_PREFIX))
          and all(p.startswith("external/nl2shacl/dataset/") for p in read
                  if not p.startswith(bundles.SOURCES_PREFIX)))
    pins = bundles.pinned_outputs()
    check("one recipe per benchmark dataset, and the copied sources carry the benchmark's pinned SHA-256",
          sorted(recipe["datasets"]) == sorted(benchmark["datasets"])
          and all(e["sha256"] == pins[d]["sha256"] for d, e in recipe["datasets"].items() if e["mode"] == "copy"))
    text = (bundles.RECIPE.read_text(encoding="utf-8") + sources.SOURCES_MANIFEST.read_text(encoding="utf-8"))
    check("no machine path in the pinned manifests", not re.search(r"/home/|/Users/|[A-Z]:\\\\|~/", text))


def fetch_checks(tmp: Path):
    toy = {"path": "toy/toy.ttl", "url": "https://example.invalid/toy.ttl", "accept": "text/turtle",
           "bytes": len(TOY), "sha256": sha(TOY)}
    derived, stats = sources.derive_eu_table(EU_TABLE, SCHEME)
    lines = derived.decode("utf-8").splitlines()
    check("the EU derivative keeps SKOS core statements and English or untagged literals only",
          len(lines) == 6 and not any("@fr" in line or "identifier" in line for line in lines)
          and stats["concepts"] == 1 and stats["scheme_version"] == ["20990101-0"])
    table = {"path": "op/authority/toy-table.nt", "url": "https://example.invalid/toy-table/20990101-0/skos.rdf",
             "scheme": SCHEME, "bytes": len(derived), "sha256": sha(derived),
             "official_copy": {"path": "op/authority/official/toy-skos.rdf", "bytes": len(EU_TABLE),
                               "sha256": sha(EU_TABLE)}, "derivative": {"filter": sources.EU_FILTER_VERSION}}
    pinned = {"toy": toy, "eu:toy-table": table}
    opener = Opener({toy["url"]: TOY, table["url"]: EU_TABLE})
    directory = tmp / "sources"
    records = sources.fetch(directory, sources=pinned, opener=opener)
    check("fetch downloads and stores each source as received, the EU table with its derivative",
          records["toy"]["state"] == records["eu:toy-table"]["state"] == "downloaded"
          and (directory / "toy/toy.ttl").read_bytes() == TOY
          and (directory / "op/authority/official/toy-skos.rdf").read_bytes() == EU_TABLE
          and (directory / "op/authority/toy-table.nt").read_bytes() == derived
          and set(json.loads((directory / sources.RECORD).read_text())) == {"toy", "eu:toy-table"})
    again = sources.fetch(directory, sources=pinned, opener=Opener({}))
    check("a source present with its pinned SHA-256 is reused without any download",
          all(r["state"] == "present" for r in again.values()))
    altered = Opener({toy["url"]: TOY + b"# changed upstream\n", table["url"]: EU_TABLE})
    elsewhere = tmp / "sources-altered"
    try:
        sources.fetch(elsewhere, sources=pinned, opener=altered)
        refused = False
    except sources.SourceError as exc:
        refused = "Not used" in str(exc)
    check("bytes that differ from the pin are refused and never written; the other sources are still fetched",
          refused and not (elsewhere / "toy/toy.ttl").exists()
          and (elsewhere / "op/authority/toy-table.nt").read_bytes() == derived)
    wrong = {"eu:toy-table": {**table, "sha256": "0" * 64}}
    try:
        sources.fetch(tmp / "sources-wrong-derivative", sources=wrong, opener=Opener({table["url"]: EU_TABLE}))
        refused = False
    except sources.SourceError as exc:
        refused = "derivative" in str(exc)
    check("an EU derivative that differs from its pin is refused and nothing is written",
          refused and not (tmp / "sources-wrong-derivative" / "op").exists())
    try:
        sources.fetch(directory, ["nope"], sources=pinned, opener=Opener({}))
        unknown = False
    except ValueError:
        unknown = True
    check("an unknown source name is an error", unknown)


def atomic_write_checks(tmp: Path):
    """Files are written through a fresh temporary file: an existing link is never followed, nothing is left behind."""
    import os
    directory = tmp / "atomic"
    directory.mkdir()
    outside = tmp / "outside.txt"
    outside.write_text("untouched")
    target = directory / "file.ttl"
    os.symlink(outside, directory / "file.ttl.tmp")  # the old, predictable temporary name
    sources.write_atomically(target, b"data")
    check("an atomic write never follows a link at a predictable temporary name, and leaves no temporary file",
          target.read_bytes() == b"data" and outside.read_text() == "untouched"
          and sorted(p.name for p in directory.iterdir()) == ["file.ttl", "file.ttl.tmp"])

    failed = False
    try:
        sources.write_atomically(directory / "broken.ttl", "not bytes")  # type: ignore[arg-type]
    except TypeError:
        failed = True
    check("a failed atomic write raises and removes its temporary file, writing nothing",
          failed and not (directory / "broken.ttl").exists()
          and not [p for p in directory.iterdir() if p.name.startswith(".broken.ttl.")])


def build_checks(tmp: Path):
    import rdflib
    from rdflib.compare import isomorphic
    srcdir = tmp / "build-sources"
    for relative, data in (("toy/toy.ttl", TOY), ("toy/thing.rdf", TOY_XML), ("toy/a.ttl", PART_A),
                           ("toy/b.ttl", PART_B)):
        (srcdir / relative).parent.mkdir(parents=True, exist_ok=True)
        (srcdir / relative).write_bytes(data)
    pinned = {name: {"path": relative, "url": "https://example.invalid/" + relative, "bytes": len(data),
                     "sha256": sha(data)}
              for name, relative, data in (("toy", "toy/toy.ttl", TOY), ("thing", "toy/thing.rdf", TOY_XML),
                                           ("a", "toy/a.ttl", PART_A), ("b", "toy/b.ttl", PART_B))}
    prefix = bundles.SOURCES_PREFIX
    recipe = {"datasets": {
        "copied": {"mode": "copy", "source": prefix + "toy/toy.ttl", "sha256": sha(TOY)},
        "converted": {"mode": "convert", "source": prefix + "toy/thing.rdf", "format": "xml"},
        "united": {"mode": "union", "documents": [{"path": prefix + "toy/a.ttl"}, {"path": prefix + "toy/b.ttl"}],
                   "imports": "none"}}}
    recipe_path = tmp / "bundles.json"
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    loose = {d: {"sha256": None} for d in recipe["datasets"]}
    try:
        bundles.build(srcdir, tmp / "unpinned", recipe_path=recipe_path, sources=pinned, pins=loose)
        refused = False
    except bundles.BuildError as exc:
        refused = str(exc).count("Not installed") == 3
    check("an output without a matching benchmark pin is never installed",
          refused and not any((tmp / "unpinned").rglob("ontology.ttl")))
    first = {d: bundles.BUILDERS[e["mode"]](d, e, srcdir)[0] for d, e in recipe["datasets"].items()}
    pins = {d: {"sha256": sha(data), "bytes": len(data)} for d, data in first.items()}
    out = tmp / "out"
    records = bundles.build(srcdir, out, recipe_path=recipe_path, sources=pinned, pins=pins)
    union = rdflib.Graph().parse(out / "united/ontology.ttl", format="turtle")
    check("copy keeps the source bytes; convert writes isomorphic Turtle; union keeps each document's blank nodes apart",
          (out / "copied/ontology.ttl").read_bytes() == TOY
          and isomorphic(rdflib.Graph().parse(data=TOY_XML, format="xml"),
                         rdflib.Graph().parse(out / "converted/ontology.ttl", format="turtle"))
          and len(union) == 4 and len(set(union.objects(None, rdflib.URIRef("http://example.org/u#p")))) == 2
          and all(r["state"] == "built" and r["matches_pin"] for r in records.values())
          and (out / "PROVENANCE.json").is_file())
    second = bundles.build(srcdir, out, recipe_path=recipe_path, sources=pinned, pins=pins)
    check("a second build is deterministic and finds every file already present",
          all(r["state"] == "present" for r in second.values()))
    checked = bundles.build(srcdir, out, check=True, recipe_path=recipe_path, sources=pinned, pins=pins)
    check("--check compares with the files on disk and writes nothing",
          all(r["state"] == "identical" for r in checked.values()))
    (srcdir / "toy/a.ttl").write_bytes(PART_A.replace(b'"a"', b'"z"'))
    try:
        bundles.build(srcdir, tmp / "altered", ["united"], recipe_path=recipe_path, sources=pinned, pins=pins)
        refused = False
    except bundles.BuildError as exc:
        refused = "fetch" in str(exc)
    check("an altered source is refused before building, pointing at the fetch command",
          refused and not (tmp / "altered").exists())
    try:
        bundles.source_path(prefix + "../escape.ttl", srcdir)
        unsafe = False
    except bundles.BuildError:
        unsafe = True
    check("a recipe path escaping the sources directory is refused", unsafe)


def synthetic_repository(tmp: Path):
    """A repository root with one benchmark dataset ``toy`` whose definitive file is a copy of one public source."""
    root = tmp / "repo"
    (root / "evaluation").mkdir(parents=True)
    manifest = {"manifest_version": "nl2shacl-ontologies/2", "datasets": {"toy": {
        "status": "verified", "version": "toy 1", "provenance": "synthetic", "limitations": [],
        "documents": [{"path": "external/ontologies/toy/ontology.ttl", "format": "turtle", "sha256": sha(TOY),
                       "bytes": len(TOY)}],
        "imports": "none", "import_map": {}, "unresolved_imports": "record"}}}
    (root / "evaluation/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    recipe = {"datasets": {"toy": {"mode": "copy", "source": bundles.SOURCES_PREFIX + "toy/toy.ttl",
                                   "sha256": sha(TOY)}}}
    (root / "evaluation/bundles.json").write_text(json.dumps(recipe), encoding="utf-8")
    pinned = {"manifest_version": "nl2shacl-ontology-sources/2", "sources": {"toy": {
        "path": "toy/toy.ttl", "url": "https://example.invalid/toy.ttl", "bytes": len(TOY), "sha256": sha(TOY)}}}
    (root / "evaluation/sources.json").write_text(json.dumps(pinned), encoding="utf-8")
    return root


@contextlib.contextmanager
def patched(root: Path):
    saved = (prepare_ontologies.REPO_ROOT, bundles.REPO, bundles.RECIPE, bundles.BENCHMARK_MANIFEST,
             bundles.DEFAULT_OUTPUT_DIR, sources.SOURCES_MANIFEST)
    prepare_ontologies.REPO_ROOT = bundles.REPO = root
    bundles.RECIPE = root / "evaluation/bundles.json"
    bundles.BENCHMARK_MANIFEST = root / "evaluation/manifest.json"
    bundles.DEFAULT_OUTPUT_DIR = root / "external/ontologies"
    sources.SOURCES_MANIFEST = root / "evaluation/sources.json"
    try:
        yield
    finally:
        (prepare_ontologies.REPO_ROOT, bundles.REPO, bundles.RECIPE, bundles.BENCHMARK_MANIFEST,
         bundles.DEFAULT_OUTPUT_DIR, sources.SOURCES_MANIFEST) = saved


def prepare_checks(tmp: Path):
    root = synthetic_repository(tmp)
    manifest = root / "evaluation/manifest.json"
    with patched(root):
        opener = Opener({"https://example.invalid/toy.ttl": TOY})
        fake = Fake()
        records, failures = prepare_ontologies.prepare_datasets(
            tmp / "store", manifest_path=manifest, sources_dir=root / "external/ontology_sources", embeddings="on",
            embedder_factory=lambda: Embedder(fake), opener=opener)
        record = records["toy"]
        index_dir = Path(record["vectors"]["path"])
        matrices = [np.load(index_dir / f"{r}.npy", allow_pickle=False) for r in ("descriptive", "lexical")]
        contract = json.loads((index_dir / "manifest.json").read_text())["contract"]
        check("a missing definitive file is downloaded, built and verified, then prepared with its index",
              failures == [] and record["ontology"] == "built" and len(opener.requests) == 1
              and (root / "external/ontologies/toy/ontology.ttl").read_bytes() == TOY and fake.calls > 0)
        check("the index has the embedding space's dimensions, unit rows and recorded model revision",
              contract["embedding_space"]["dimensions"] == 2 and contract["embedding_space"]["revision"] == "fixture-v1"
              and all(m.shape[1] == 2 and np.allclose(np.linalg.norm(m, axis=1), 1.0, atol=1e-5)
                      for m in matrices if len(m)))
        calls = fake.calls
        again, failures = prepare_ontologies.prepare_datasets(
            tmp / "store", manifest_path=manifest, sources_dir=root / "external/ontology_sources", embeddings="on",
            embedder_factory=lambda: Embedder(fake), opener=Opener({}))
        check("a second preparation downloads, builds and embeds nothing",
              failures == [] and again["toy"]["ontology"] == "present" and again["toy"]["state"] == "reused"
              and fake.calls == calls)
        exported = tmp / "exported/toy/index"
        shutil.copytree(index_dir, exported)
        spy = Fake()
        imported, failures = prepare_ontologies.prepare_datasets(
            tmp / "clean-store", manifest_path=manifest, import_index=tmp / "exported",
            embedder_factory=lambda: Embedder(spy), opener=Opener({}))
        check("--import-index installs an existing index in a clean store without embedding anything",
              failures == [] and imported["toy"]["vectors"]["state"] == "imported" and spy.calls == 0)
        other = Fake(dimensions=3, revision="other-v1")
        refused, failures = prepare_ontologies.prepare_datasets(
            tmp / "other-store", manifest_path=manifest, import_index=tmp / "exported",
            embedder_factory=lambda: Embedder(other), opener=Opener({}))
        check("an index of another embedding space is refused (reported failure, nothing embedded)",
              refused["toy"]["state"] == "failed" and len(failures) == 1 and "not imported" in failures[0]
              and other.calls == 0)
        off, failures = prepare_ontologies.prepare_datasets(
            tmp / "off-store", manifest_path=manifest, embeddings="off", opener=Opener({}))
        check("--embeddings off prepares the ontology without vectors",
              failures == [] and off["toy"]["vectors"] == {"state": "disabled"})
        try:
            prepare_ontologies.prepare_datasets(tmp / "x", manifest_path=manifest, embeddings="off",
                                                import_index=tmp / "exported")
            combined = False
        except ValueError:
            combined = True
        check("--import-index cannot be combined with --embeddings off", combined)
        (root / "external/ontologies/toy/ontology.ttl").unlink()
        shutil.rmtree(root / "external/ontology_sources")
        altered = Opener({"https://example.invalid/toy.ttl": TOY.replace(b"Book", b"Novel")})
        broken, failures = prepare_ontologies.prepare_datasets(
            tmp / "broken-store", manifest_path=manifest, sources_dir=root / "external/ontology_sources",
            embeddings="off", opener=altered)
        check("a source whose bytes changed upstream fails closed: reported, no ontology file installed",
              broken["toy"]["state"] == "failed" and "Not used" in failures[0]
              and not (root / "external/ontologies/toy/ontology.ttl").exists())
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
        code = prepare_ontologies.main(["--only", "nope", "--embeddings", "off", "--store", str(tmp / "cli")])
    check("the command reports an unknown dataset as an error (exit 2)",
          code == 2 and "unknown datasets: nope" in stderr.getvalue())


def main():
    manifest_checks()
    with tempfile.TemporaryDirectory(prefix="t2s-ontology-sources-") as tmp:
        fetch_checks(Path(tmp))
        atomic_write_checks(Path(tmp))
        build_checks(Path(tmp))
        prepare_checks(Path(tmp))
    ok = all(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
