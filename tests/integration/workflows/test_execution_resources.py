"""An execution's injected resources — offline, deterministic fake embeddings, temporary
stores and caches only; no provider is reached.

    python tests/integration/workflows/test_execution_resources.py

Contract under test:
* ``ExecutionResources`` / ``OntologyStoreBinding``: validated (the limiter protocol, a binding type, a writable root
  that is not a shared store); None keeps every resource resolved as before.
* ``FullWorkflow.from_run_config(resources=)``: every role's model (on-demand roles included) is built with the
  execution's attempt limiter; none without it. A limiter that the system's models would bypass is refused.
* The Linker's vector channel uses ``resources.linker_embedder`` (an Embedder only) and the store binding reaches the
  runner; the Linker's embedder is given once.
* A checkpoint is bound to the injected embedding space: restoring it under another space is refused
  (configuration_mismatch) before anything is consumed; without an injected embedder the fingerprint is unchanged.
* Store binding: an entry registered from a shared read-only store is only opened — nothing is written there (byte,
  name and mtime snapshot), and a missing index for an embedding space is an explicit VectorIndexError; other
  content is prepared under the execution's private root; identical bytes in two private roots are two entries; an
  entry prepared under another (non-shared) root is never used.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
_SANDBOX = tempfile.TemporaryDirectory(prefix="text2shacl-resources-")
BASE = Path(_SANDBOX.name)
# Never the user's store or cache, also when run outside scripts/run_tests.py.
os.environ.setdefault("TEXT2SHACL_ONTOLOGY_STORE", str(BASE / "default-store"))
os.environ.setdefault("TEXT2SHACL_EMBEDDING_CACHE", str(BASE / "default-cache"))
os.environ["TEXT2SHACL_ONTOLOGY_EMBEDDINGS"] = "off"

import numpy as np  # noqa: E402

import tests.integration.workflows.test_cli_generate as cli  # noqa: E402
import tests.support.workflow as s  # noqa: E402
from text2shacl.config import RunConfigError, load_run_config  # noqa: E402
from text2shacl.ontology.embeddings.embeddings import (Embedder, EmbeddingCache, EmbeddingModelSpec,  # noqa: E402
                                                       ProviderBatch)
from text2shacl.ontology.embeddings.vector_index import VectorIndexError, ensure_vector_index  # noqa: E402
from text2shacl.ontology.embeddings.vector_resources import prepared_ontology, shared_vector_index  # noqa: E402
from text2shacl.ontology.loader import OntologyDocument, OntologySpec  # noqa: E402
from text2shacl.ontology.parsing import shared_ontology_graph  # noqa: E402
from text2shacl.ontology.store import OntologyStore  # noqa: E402
from text2shacl.runtime.execution import ExecutionResources, OntologyStoreBinding  # noqa: E402
from text2shacl.runtime.human_interaction import InteractionRefused  # noqa: E402
from text2shacl.runtime.run_control import RunControl, RunInterrupted  # noqa: E402
from text2shacl.runtime.run_state import _fingerprint, restore_suspended_state, suspended_state_record  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow, _linker_factory  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def raises(error, operation):
    try:
        operation()
    except error:
        return True
    except Exception as exc:  # noqa: BLE001 - another error is a failed check, shown
        print(f"     unexpected {type(exc).__name__}: {exc}")
    return False


class FakeProvider:
    """SHA256 bag-of-words unit vectors in a named fake space; records every call."""

    def __init__(self, endpoint="resources-fake", dimensions=64):
        self.spec = EmbeddingModelSpec("fake", endpoint, dimensions, "")
        self.batch_size = 8
        self.calls = []

    def embed(self, texts):
        self.calls.append(tuple(texts))
        rows = []
        for text in texts:
            row = np.zeros(self.spec.dimensions, dtype=np.float32)
            for word in re.findall(r"\w+", text.lower()) or [text]:
                row[int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % len(row)] += 1
            rows.append(row / np.linalg.norm(row))
        return ProviderBatch(np.array(rows), "fake-v1", len(texts))


def embedder(name, endpoint="resources-fake", dimensions=64):
    provider = FakeProvider(endpoint, dimensions)
    return Embedder(provider, EmbeddingCache(BASE / f"{name}.sqlite", provider.spec)), provider


class Limiter:
    def acquire(self, reservation, *, remaining, telemetry=None):
        return SimpleNamespace(settled=False)

    def settle(self, ticket, **outcome):
        ticket.settled = True

    def release(self, ticket, **kwargs):
        ticket.settled = True


def snapshot(root: Path):
    """Every file and directory under ``root``: name, size, content digest and mtime."""
    found = {}
    for path in sorted(root.rglob("*")):
        stat = path.stat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "dir"
        found[str(path.relative_to(root))] = (stat.st_size if path.is_file() else 0, digest, stat.st_mtime_ns)
    return found


TTL = """@prefix ex: <https://resources.invalid/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Book a owl:Class; rdfs:label "Book" .
ex:Person a owl:Class; rdfs:label "Person" .
ex:author a owl:ObjectProperty; rdfs:label "author"; rdfs:domain ex:Book; rdfs:range ex:Person .
"""
OTHER = TTL + 'ex:Journal a owl:Class; rdfs:label "Journal" .\n'
THIRD = TTL + 'ex:Shelf a owl:Class; rdfs:label "Shelf" .\n'


def validation_checks():
    check("ExecutionResources: every resource optional (None keeps the default behaviour)",
          ExecutionResources() == ExecutionResources(None, None, None))
    check("an attempt limiter without the limiter protocol is refused",
          raises(TypeError, lambda: ExecutionResources(attempt_limiter=object())))
    check("an ontology store that is not an OntologyStoreBinding is refused",
          raises(TypeError, lambda: ExecutionResources(ontology_store=str(BASE))))
    check("the writable root cannot also be a shared read-only store",
          raises(ValueError, lambda: OntologyStoreBinding(BASE / "x", (BASE / "x",))))
    # review finding 3: overlapping roots in either direction, aliases through a symbolic link included.
    check("the writable root cannot lie inside a shared read-only store",
          raises(ValueError, lambda: OntologyStoreBinding(BASE / "shared" / "private", (BASE / "shared",))))
    check("a shared read-only store cannot lie inside the writable root",
          raises(ValueError, lambda: OntologyStoreBinding(BASE / "own", (BASE / "own" / "shared",))))
    (BASE / "real_shared").mkdir(parents=True, exist_ok=True)
    alias = BASE / "alias_shared"
    if not alias.exists():
        alias.symlink_to(BASE / "real_shared", target_is_directory=True)
    check("nor through a symbolic link (an alias of the shared store)",
          raises(ValueError, lambda: OntologyStoreBinding(alias / "private", (BASE / "real_shared",))))
    check("disjoint siblings with a common prefix are not an overlap",
          OntologyStoreBinding(BASE / "store", (BASE / "store_shared",)).root == (BASE / "store").resolve())
    binding = OntologyStoreBinding(BASE / "private", (BASE / "shared",))
    check("a binding knows its shared stores and admits its own root",
          binding.is_shared(BASE / "shared" / "entries" / "e1") and not binding.is_shared(BASE / "private" / "e")
          and binding.admits(BASE / "private" / "e") and not binding.admits(BASE / "elsewhere"))


def workflow_checks():
    config = load_run_config(cli.config_file("resources-models"), overrides={"output.run_id": "resources-models"})
    request = s.Run(s.CORE).request
    limiter = Limiter()
    seen = []

    def build(**kwargs):
        seen.append(kwargs)
        return object()

    with patch("text2shacl.inference.models.build_chat_model", build):
        with_limiter = FullWorkflow.from_run_config(config, resources=ExecutionResources(attempt_limiter=limiter))
        with_limiter._model("grounder", request)
        on_demand = sorted(with_limiter.on_demand_settings)
        for role in on_demand:
            with_limiter._model(role, request)
        plain = FullWorkflow.from_run_config(config)
        plain._model("grounder", request)
    check(f"from_run_config(resources=): each role's model (on-demand ones included: {on_demand}) is built with the "
          f"execution's attempt limiter",
          len(seen) == 2 + len(on_demand) and all(k.get("attempt_limiter") is limiter for k in seen[:-1]))
    check("without resources the model builder is called exactly as before (no attempt_limiter keyword)",
          "attempt_limiter" not in seen[-1])
    check("a limiter the system's models would bypass (no run configuration, no models) is refused",
          raises(ValueError, lambda: FullWorkflow(resources=ExecutionResources(attempt_limiter=limiter))))

    space, provider = embedder("linker")
    store = OntologyStoreBinding(BASE / "wf-private")
    captured = []

    def runner(graph, **kwargs):
        captured.append(kwargs)
        return SimpleNamespace()

    settings = config.ontology_linker
    with patch("text2shacl.understanding.linking.factory.build_constraint_linking_runner", runner):
        factory = _linker_factory(settings, None, resources=ExecutionResources(linker_embedder=space,
                                                                               ontology_store=store))
        factory(request, "run-1", {"ontology_mention_extractor": None, "ontology_linker": None})
        default = _linker_factory(settings, None)
        default(request, "run-2", {"ontology_mention_extractor": None, "ontology_linker": None})
    check(f"the Linker's vector channel uses resources.linker_embedder and the runner gets the store binding "
          f"(channel {factory.semantic_channel!r})",
          factory.semantic_channel == "vector_index" and captured[0].get("vector_embedder") is space
          and captured[0].get("ontology_store") is store)
    check("without resources the Linker is built as before (no store keyword; the switch still applies)",
          "ontology_store" not in captured[1] and captured[1].get("vector_embedder") is None)
    check("a linker_embedder that is not an Embedder is refused (RunConfigError)",
          raises(RunConfigError, lambda: _linker_factory(settings, None,
                                                         resources=ExecutionResources(linker_embedder=object()))))
    check("the Linker's embedder is given once (ontology_linker_embeddings and resources.linker_embedder: refused)",
          raises(ValueError, lambda: FullWorkflow.from_run_config(
              config, models=s.Run(s.CORE).models, ontology_linker_embeddings=space,
              resources=ExecutionResources(linker_embedder=space))))
    check("nothing was embedded by building the Linker", provider.calls == [])


def fingerprint_checks():
    config = load_run_config(cli.config_file("resources-fingerprint"), overrides={"output.run_id": "resources-fp"})
    first, _ = embedder("fp-a", endpoint="space-a")
    same, _ = embedder("fp-a2", endpoint="space-a")
    other, _ = embedder("fp-b", endpoint="space-b")

    def system(resources=None):
        run = s.Run(s.CORE)
        return FullWorkflow.from_run_config(config, models=run.models, run_id_factory=lambda: "fp-run",
                                            **({"resources": resources} if resources is not None else {})), run

    plain, _ = system()
    limited, _ = system(ExecutionResources(attempt_limiter=Limiter()))
    check("without an injected embedder the checkpoint fingerprint is unchanged (earlier states keep their digest)",
          _fingerprint(plain) == _fingerprint(limited))
    bound, run = system(ExecutionResources(linker_embedder=first))
    control = RunControl()
    control.request_pause()  # stops before the first node: nothing embedded, nothing called
    try:
        bound.generate_with_state(run.request, control=control)
        stopped = None
    except RunInterrupted as exc:
        stopped = exc
    checkpoint = stopped.checkpoint if stopped is not None else None
    record = suspended_state_record(checkpoint["state"], system=bound,
                                    interruption={"reason": "manual_pause", "entry_node": checkpoint["entry_node"]})
    resumed_same, _ = system(ExecutionResources(linker_embedder=same))
    check("a checkpoint restores under the same embedding space", restore_suspended_state(record, system=resumed_same))
    for label, candidate in (("another embedding space", ExecutionResources(linker_embedder=other)),
                             ("no injected embedder", None)):
        target, _ = system(candidate)
        try:
            restore_suspended_state(record, system=target)
            code = None
        except InteractionRefused as exc:
            code = exc.code
        check(f"a checkpoint is refused under {label} before anything is consumed ({code})",
              code == "configuration_mismatch")


def store_checks():
    shared_root, private_one, private_two = BASE / "shared", BASE / "private-1", BASE / "private-2"
    admin, admin_provider = embedder("admin")
    # The administrator's preparation (never a run): the entry and its index in the embedding space, then registered.
    path = BASE / "preinstalled.ttl"
    path.write_text(TTL, encoding="utf-8")
    entry = OntologyStore(shared_root).prepare(OntologySpec("PRE", (OntologyDocument(str(path), "turtle"),),
                                                            str(BASE), imports="none"))
    ensure_vector_index(entry, admin, graph=entry.graph())
    entry.register_shared("preinstalled.ttl")
    before = snapshot(shared_root)
    graph = shared_ontology_graph(entry.document_text, "preinstalled.ttl", format_hint="turtle", read_only=True)

    reader, reader_provider = embedder("reader")
    binding = OntologyStoreBinding(private_one, (shared_root,))
    index = shared_vector_index(graph, reader, binding=binding)
    check("a shared entry is opened read-only: its index served with no document embedded and nothing written "
          "in the shared store (names, sizes, digests and mtimes unchanged)",
          index is not None and reader_provider.calls == [] and snapshot(shared_root) == before
          and not private_one.exists())

    elsewhere, elsewhere_provider = embedder("elsewhere", endpoint="another-space")
    try:
        shared_vector_index(graph, elsewhere, binding=binding)
        error = None
    except VectorIndexError as exc:
        error = str(exc)
    check(f"a shared entry without an index for this embedding space is an explicit VectorIndexError, never a build "
          f"into the shared store ({(error or '')[:60]}...)",
          error is not None and "not prepared" in error and elsewhere_provider.calls == []
          and snapshot(shared_root) == before)

    other_graph = shared_ontology_graph(OTHER, "other.ttl", format_hint="turtle", read_only=True)
    private_index = shared_vector_index(other_graph, reader, binding=binding)
    prepared_one = prepared_ontology(other_graph, binding=binding)
    check("content no shared store holds is prepared (and indexed) under the execution's private root",
          private_index is not None and private_one in Path(prepared_one.directory).resolve().parents
          and snapshot(shared_root) == before)
    first_private = snapshot(private_one)
    binding_two = OntologyStoreBinding(private_two, (shared_root,))
    prepared_two = prepared_ontology(other_graph, binding=binding_two)
    check("identical bytes in two private roots are two entries; preparing the second leaves the first untouched",
          prepared_two is not prepared_one and private_two in Path(prepared_two.directory).resolve().parents
          and snapshot(private_one) == first_private)

    third = BASE / "third.ttl"
    third.write_text(THIRD, encoding="utf-8")
    foreign = OntologyStore(BASE / "foreign").prepare(OntologySpec("FOREIGN", (OntologyDocument(str(third), "turtle"),),
                                                                   str(BASE), imports="none"))
    foreign.register_shared("third.ttl")
    third_graph = shared_ontology_graph(foreign.document_text, "third.ttl", format_hint="turtle", read_only=True)
    chosen = prepared_ontology(third_graph, binding=binding_two)
    check("an entry registered from a root that is not shared with this execution is never used: prepared under "
          "its own private root instead",
          chosen is not foreign and private_two in Path(chosen.directory).resolve().parents)
    check("without a binding the registered entry is used as before (the default resolution is unchanged)",
          prepared_ontology(third_graph) is foreign)
    check("store_root and binding together are refused",
          raises(ValueError, lambda: prepared_ontology(other_graph, BASE / "x", binding=binding)))
    _ = admin_provider


def main():
    saved = {key: os.environ.get(key) for key in cli.CREDENTIALS}
    os.environ.update({key: "" for key in saved})
    try:
        validation_checks()
        workflow_checks()
        fingerprint_checks()
        store_checks()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    good = bool(CHECKS) and all(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if good else 'FAILED'}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
