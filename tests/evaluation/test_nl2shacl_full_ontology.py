"""NL2SHACL-Bench with full ontologies (``benchmark.ontology_source: full``): configuration, ontology manifest,
blocked datasets, anti-contamination and the offline preparation of every case. No model is called.

    python tests/evaluation/test_nl2shacl_full_ontology.py

* The default configuration is the full-ontology one; the snippet fixture configuration keeps meaning snippet inputs.
* The manifest pins every ontology file by SHA-256; a changed or missing file, or a blocked dataset, stops the run.
* A full-ontology request carries the description and the dataset's canonical document, nothing from the snippet:
  replacing every snippet (per case, and in the dataset the runner loads) leaves every request byte-identical;
  during generation the snippet files are forbidden like the reference material.
* Offline dry run of every case: the 240 cases of the six datasets plan (no model call); the blocked mechanism is
  exercised with a manifest whose ChemROF entry is marked blocked (since manifest v2 no dataset is blocked);
  a second dry run with a fresh ontology store writes the same plan, byte for byte.
* Manifest v2: one definitive document per dataset (external/ontologies/<dataset>/ontology.ttl), imports
  incorporated when it was prepared and not followed at run time.
"""
from tests.support.paths import ROOT as TEST_ROOT

import dataclasses
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = TEST_ROOT

from evaluation.nl2shacl import barrier, full_ontology  # noqa: E402
from evaluation.nl2shacl.adapter import audit_record  # noqa: E402
from evaluation.nl2shacl.config import (  # noqa: E402
    DEFAULT_CONFIG,
    BenchmarkConfigError,
    load_benchmark_config,
)
from evaluation.nl2shacl.dataset import DEFAULT_DATASET_ROOT, load_dataset  # noqa: E402
from evaluation.nl2shacl.runner import (  # noqa: E402
    RunError,
    RunOptions,
    execute_run,
    prepare_run,
)

# The canonical profile is the full-ontology configuration; the snippet-mode profile is an offline test fixture
# (the historical profiles are archived outside the repository).
FULL_ONTOLOGY_CONFIG = REPO / "evaluation" / "nl2shacl" / "nl2shacl.yaml"
SNIPPET_CONFIG = REPO / "tests" / "fixtures" / "configurations" / "nl2shacl-snippet.yaml"

CHECKS = []
TMP = Path(tempfile.mkdtemp(prefix="text2shacl-nl2shacl-full-"))
USABLE = ("chemrof", "dbpedia", "dcat", "epo", "invoice", "snik")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(("ok   " if condition else "FAIL ") + name)


def raises(kind, function):
    try:
        function()
    except kind:
        return True
    except Exception as exc:  # the wrong kind
        print(f"     (raised {type(exc).__name__}: {exc})")
        return False
    return False


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_checks():
    full = load_benchmark_config()
    snippet = load_benchmark_config(SNIPPET_CONFIG)
    check("DEFAULT_CONFIG is the full-ontology configuration", DEFAULT_CONFIG == FULL_ONTOLOGY_CONFIG
          and full.ontology_source == "full" and full.input_protocol == "text2shacl-native"
          and full.ontology_manifest == REPO / "evaluation/nl2shacl/nl2shacl-ontologies.json")
    check("the frozen v1 configuration (no ontology_source key) still means snippet inputs, unchanged",
          snippet.ontology_source == "snippet" and snippet.ontology_manifest is None
          and "ontology_source" not in snippet.benchmark and snippet.input_protocol == "paper")
    # Retired: "the two configurations share the run section". The canonical profile is consolidated from the
    # last campaign's effective profile; the snippet fixture keeps the historical configuration section. What they must share is
    # the evaluation protocol of the metrics.
    check("the two configurations share the metric settings (structural normalization, ASER, LER)",
          all(full.benchmark[key] == snippet.benchmark[key] for key in ("structural", "aser", "ler")))
    text = FULL_ONTOLOGY_CONFIG.read_text(encoding="utf-8")

    def broken(edit):
        path = TMP / "c.yaml"
        path.write_text(edit(text), encoding="utf-8")
        return raises(BenchmarkConfigError, lambda: load_benchmark_config(path))

    check("full mode with the paper input protocol is refused",
          broken(lambda t: t.replace("input_protocol: text2shacl-native", "input_protocol: paper")))
    check("full mode without an ontology manifest is refused",
          broken(lambda t: t.replace("  ontology_manifest: evaluation/nl2shacl/nl2shacl-ontologies.json\n", "")))
    check("a missing ontology manifest file is refused",
          broken(lambda t: t.replace("nl2shacl-ontologies.json", "nope.json")))
    check("an unknown ontology source is refused",
          broken(lambda t: t.replace("ontology_source: full", "ontology_source: mixed")))
    check("an ontology manifest in snippet mode is refused",
          broken(lambda t: t.replace("ontology_source: full", "ontology_source: snippet")
                 .replace("input_protocol: text2shacl-native", "input_protocol: paper")))


def manifest_checks():
    manifest = full_ontology.load_ontology_manifest(REPO / "evaluation/nl2shacl/nl2shacl-ontologies.json", REPO)
    statuses = {d: e.status for d, e in manifest.datasets.items()}
    check(f"six datasets with explicit statuses ({statuses})",
          statuses == {"chemrof": "usable_with_limitations", "dbpedia": "verified", "dcat": "usable_with_limitations",
                       "epo": "usable_with_limitations", "invoice": "verified", "snik": "usable_with_limitations"})
    counts = {d: len(e.documents) for d, e in manifest.datasets.items()}
    check(f"one definitive file per dataset, external/ontologies/<dataset>/ontology.ttl, imports not followed ({counts})",
          counts == {d: 1 for d in USABLE}
          and all(e.documents[0]["path"] == f"external/ontologies/{d}/ontology.ttl" and e.imports == "none"
                  and not e.import_map for d, e in manifest.datasets.items()))
    ok = []
    for entry in manifest.datasets.values():
        full_ontology.verify_files(entry, REPO)
        ok.append(entry.dataset)
    check("every pinned file exists with its recorded SHA-256 (all six datasets)", len(ok) == 6)
    every_path = [d["path"] for e in manifest.datasets.values() for d in e.documents]
    check("no SHACL/gold or snippet file is an ontology document",
          not any("/shacl/" in p or p.endswith(".jsonl") or "/llm/" in p or p.endswith("dataset/dcat.ttl")
                  for p in every_path) and not any(p.endswith("/dct.ttl") for p in every_path))
    check("non-verified datasets state their limitations",
          all(e.limitations for e in manifest.datasets.values() if e.status != "verified"))
    raw = json.loads((REPO / "evaluation/nl2shacl/nl2shacl-ontologies.json").read_text(encoding="utf-8"))
    blocked = blocked_manifest(raw)
    check("a blocked dataset is refused before anything is loaded (no dataset is blocked in the real manifest)",
          raises(full_ontology.BlockedDatasetError, lambda: full_ontology.check_selection(
              full_ontology.load_ontology_manifest(blocked, REPO), ["chemrof"]))
          and full_ontology.check_selection(manifest, USABLE) is None)
    tampered = json.loads(json.dumps(raw))
    tampered["datasets"]["snik"]["documents"][0]["sha256"] = "0" * 64
    path = TMP / "tampered.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    entry = full_ontology.load_ontology_manifest(path, REPO).entry("snik")
    check("a file whose bytes differ from the manifest stops the run (never replaced silently)",
          raises(full_ontology.OntologyManifestError, lambda: full_ontology.verify_files(entry, REPO)))
    tampered = json.loads(json.dumps(raw))
    tampered["datasets"]["snik"]["documents"][0]["path"] = "external/nope/ontology.ttl"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    entry = full_ontology.load_ontology_manifest(path, REPO).entry("snik")
    check("a missing file stops the run",
          raises(full_ontology.OntologyManifestError, lambda: full_ontology.verify_files(entry, REPO)))
    tampered = json.loads(json.dumps(raw))
    tampered["datasets"]["snik"]["limitations"] = []
    path.write_text(json.dumps(tampered), encoding="utf-8")
    check("a usable_with_limitations dataset without limitations is refused",
          raises(full_ontology.OntologyManifestError, lambda: full_ontology.load_ontology_manifest(path, REPO)))
    # finding 4: every import-map target is pinned by SHA-256, like the documents.
    tampered = json.loads(json.dumps(raw))
    tampered["datasets"]["epo"]["imports"] = "local"
    tampered["datasets"]["epo"]["import_map"] = {"http://www.w3.org/2006/time": "external/ontologies/snik/ontology.ttl"}
    path.write_text(json.dumps(tampered), encoding="utf-8")
    check("an import-map target without a pinned SHA-256 is refused",
          raises(full_ontology.OntologyManifestError, lambda: full_ontology.load_ontology_manifest(path, REPO)))
    tampered = json.loads(json.dumps(raw))
    tampered["datasets"]["epo"]["imports"] = "local"
    tampered["datasets"]["epo"]["import_map"] = {"http://www.w3.org/2006/time": "external/ontologies/snik/ontology.ttl"}
    tampered["datasets"]["epo"]["import_files"] = [{"path": "external/ontologies/snik/ontology.ttl", "sha256": "0" * 64}]
    path.write_text(json.dumps(tampered), encoding="utf-8")
    entry = full_ontology.load_ontology_manifest(path, REPO).entry("epo")
    check("an import file whose bytes differ from the manifest stops the run",
          raises(full_ontology.OntologyManifestError, lambda: full_ontology.verify_files(entry, REPO)))
    return manifest


def preparation_checks(manifest):
    import text2shacl.ontology.parsing as parsing
    from text2shacl.ontology import shared_ontology_graph

    store = TMP / "store"
    start = time.monotonic()
    prepared = full_ontology.prepare_full_ontologies(manifest, USABLE, repo_root=REPO, store_root=store)
    cold = time.monotonic() - start
    check(f"the five usable ontologies prepared ({cold:.1f} s cold)",
          sorted(prepared) == sorted(USABLE) and all(p.document_text.strip() for p in prepared.values()))
    for name, item in sorted(prepared.items()):
        imports = item.loader_manifest.get("imports") or []
        print(f"     {name}: {item.identity[:16]} {len(item.document_text.encode()):>9} bytes, imports "
              f"{sorted({i.get('status') for i in imports})}")
    calls = []
    original = parsing.parse_ontology_graph
    parsing.parse_ontology_graph = lambda *a, **k: calls.append(a) or original(*a, **k)
    try:
        graphs = {n: shared_ontology_graph(p.document_text, full_ontology.INLINE_FILENAME,
                                           format_hint=full_ontology.INLINE_FORMAT) for n, p in prepared.items()}
    finally:
        parsing.parse_ontology_graph = original
    check("the shared parse of every inline document is pre-registered (no parse during the run)",
          not calls and all(len(g) > 100 for g in graphs.values()))
    start = time.monotonic()
    again = full_ontology.prepare_full_ontologies(manifest, USABLE, repo_root=REPO, store_root=store)
    warm = time.monotonic() - start
    check(f"a second preparation reuses the store ({warm:.1f} s warm) with the same identities and documents",
          all(again[n].reused and again[n].identity == prepared[n].identity
              and again[n].document_text == prepared[n].document_text for n in USABLE))
    return prepared


def anti_contamination_checks(prepared):
    dataset = load_dataset(DEFAULT_DATASET_ROOT, expected_commit=None)
    cases = [c for c in dataset.cases if c.subset in USABLE]
    adapted = [full_ontology.adapt_case_full(c, prepared[c.subset]) for c in cases]
    check(f"{len(cases)} cases of the usable datasets adapt (240 expected)", len(cases) == 240)
    check("each request: the description and the dataset's whole document, no snippet value, no prefix",
          all(a.request.constraint == c.description and a.request.ontology == prepared[c.subset].document_text
              and a.request.supplementary_values == () and dict(a.request.prefixes) == {}
              and a.request.ontology_filename == "ontology.ttl" and a.request.ontology_format is None
              for a, c in zip(adapted, cases)))
    junk = {"http://junk.example/x": {"types": ["owl:Class"], "label": "JUNK", "description": "JUNK"}}
    replaced = [full_ontology.adapt_case_full(dataclasses.replace(c, snippet=junk), prepared[c.subset])
                for c in cases]
    check("replacing every snippet (in memory) leaves every request identical",
          all(a.request == b.request for a, b in zip(adapted, replaced)))

    class Exploding(dict):
        def __getattribute__(self, name):
            raise AssertionError("the snippet was read")

        def __iter__(self):
            raise AssertionError("the snippet was read")

    exploding = [full_ontology.adapt_case_full(dataclasses.replace(c, snippet=Exploding()), prepared[c.subset])
                 for c in cases[:12]]
    check("adapt_case_full never touches the snippet (an exploding snippet object is never read)",
          len(exploding) == 12)
    leaked = [v for c in cases for k, v in c.snippet.items() if v == {"uri_only": True}
              and k in adapted[0].request.ontology]
    check(f"no snippet-only value IRI reaches the request ({len(leaked)} leaked)", not leaked)
    records = [audit_record(a) for a in adapted[:5]]
    check("the audit record says full, with identity and status, no snippet data",
          all(r["ontology_source"] == "full" and r["ontology_identity"] and r["supplementary_values"] == []
              and r["prefixes"] is None and "triples_emitted" not in r for r in records))

    roots = full_ontology.snippet_paths(DEFAULT_DATASET_ROOT, USABLE)
    with barrier.generation_phase(DEFAULT_DATASET_ROOT, extra_roots=roots):
        refused = [p.name for p in roots if raises(barrier.GoldAccessError, lambda p=p: open(p).close())]
        allowed = not raises(OSError, lambda: open(DEFAULT_DATASET_ROOT / "snik-dataset"
                                                   / "snik-descriptions.jsonl").close())
    check(f"during generation the snippet files are forbidden ({len(refused)}/6), the descriptions are not",
          len(refused) == 6 and allowed)


def dry_run_checks():
    store = TMP / "runs-store"
    check("selecting a blocked dataset refuses the whole run before anything is written",
          raises(full_ontology.BlockedDatasetError,
                 lambda: prepare_run(RunOptions(run_id="blocked", protocol="all", dry_run=True,
                                                config_path=blocked_config(), output_dir=TMP / "runs",
                                                ontology_store=store))))
    check("the paper input protocol is refused in full-ontology mode",
          raises(RunError, lambda: prepare_run(RunOptions(run_id="paper", protocol="all", input_protocol="paper",
                                                          subsets=("snik",), dry_run=True,
                                                          output_dir=TMP / "runs", ontology_store=store))))
    start = time.monotonic()
    prepared = prepare_run(RunOptions(run_id="full-all", protocol="all", subsets=USABLE, dry_run=True,
                                      output_dir=TMP / "runs", ontology_store=store))
    summary = execute_run(prepared)
    seconds = time.monotonic() - start
    run = TMP / "runs" / "full-all"
    plan = json.loads((run / "dry_run.json").read_text(encoding="utf-8"))
    errors = [c for c in plan["cases"] if c["preflight_error"]]
    check(f"offline dry run: 240 of the 240 cases planned, no model call ({seconds:.0f} s, "
          f"{len(errors)} preflight errors)", summary.status == "dry_run" and len(plan["cases"]) == 240)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    check("the run manifest records the ontology source, the manifest hash and each dataset's identity, status, "
          "files and limitations", manifest["ontology"]["source"] == "full"
          and [d["dataset"] for d in manifest["ontology"]["datasets"]] == sorted(USABLE)
          and all(d["identity"] and d["files"] and d["status"] for d in manifest["ontology"]["datasets"])
          and plan["identity"]["ontology_source"] == "full"
          and set(plan["identity"]["ontologies"]) == set(USABLE))
    check("the snippet files are listed among the barrier's forbidden paths",
          sum(p.endswith("-ontology_snippets.jsonl") for p in manifest["gold_barrier"]["forbidden_prefixes"]) == 6)
    shared = {s: run / "ontologies" / f"{s}.ttl" for s in USABLE}
    referenced = []
    for case in plan["cases"]:
        record = json.loads((run / "cases" / case["id"] / "request.json").read_text(encoding="utf-8"))
        request = record["request"]
        referenced.append(not (run / "cases" / case["id"] / "ontology.ttl").exists()
                          and run / request["ontology"]["ref"] == shared[case["subset"]]
                          and request["ontology"]["sha256"] == case["ontology_sha256"]
                          == hashlib.sha256(shared[case["subset"]].read_bytes()).hexdigest()
                          and request["supplementary_values"] == [] and request["prefixes"] == {})
    check("no case keeps an ontology copy; each request references the run's document by path and SHA-256",
          all(referenced) and len(referenced) == 240)

    import evaluation.nl2shacl.runner as runner_module
    original = runner_module.load_dataset
    junk = {"http://junk.example/y": {"types": ["owl:Class"], "label": "J", "description": "junk"}}

    def junk_snippets(*args, **kwargs):  # the pinned dataset, every snippet replaced
        loaded = original(*args, **kwargs)
        return dataclasses.replace(loaded, cases=tuple(dataclasses.replace(c, snippet=junk) for c in loaded.cases))

    runner_module.load_dataset = junk_snippets
    try:
        fresh = prepare_run(RunOptions(run_id="full-mutated", protocol="all", subsets=USABLE, dry_run=True,
                                       output_dir=TMP / "runs", ontology_store=TMP / "fresh-store"))
    finally:
        runner_module.load_dataset = original
    check("the dataset's snippets replaced", all(c.snippet == junk for c in fresh.dataset.cases))
    execute_run(fresh)
    other = json.loads((TMP / "runs" / "full-mutated" / "dry_run.json").read_text(encoding="utf-8"))
    check("snippets replaced + a fresh ontology store: the same plan, byte for byte (requests, identities, "
          "ontology hashes)", other == plan)
    try:
        shutil.rmtree(TMP)
    except OSError:
        pass


def blocked_manifest(raw=None):
    """A copy of the real manifest whose ChemROF entry is blocked (the mechanism's test input)."""
    raw = raw or json.loads((REPO / "evaluation/nl2shacl/nl2shacl-ontologies.json").read_text(encoding="utf-8"))
    tampered = json.loads(json.dumps(raw))
    tampered["datasets"]["chemrof"]["status"] = "blocked"
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / "blocked-manifest.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    return path


def blocked_config():
    """The default configuration pointed at ``blocked_manifest()``."""
    from evaluation.nl2shacl.config import DEFAULT_CONFIG
    text = Path(DEFAULT_CONFIG).read_text(encoding="utf-8")
    manifest = os.path.relpath(blocked_manifest(), REPO)  # the configuration takes a repository-relative path
    path = TMP / "blocked-config.yaml"
    path.write_text(text.replace("evaluation/nl2shacl/nl2shacl-ontologies.json", str(manifest)), encoding="utf-8")
    return path


def main():
    config_checks()
    manifest = manifest_checks()
    prepared = preparation_checks(manifest)
    anti_contamination_checks(prepared)
    dry_run_checks()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
