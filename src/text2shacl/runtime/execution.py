"""What one execution brings besides its run configuration: deployment wiring, never semantics.

A run configuration says *what* to translate and with which models; an ``ExecutionResources`` says *where* the
execution's shared resources come from and *who admits* its provider attempts — the HTTP service gives each job its
workspace's private ontology store and query-embedding cache, the shared read-only preinstalled stores, and its daily
budget limiter. Python and the CLI give none (``None``): every resource is then resolved exactly as before (default
store, default embedder, no execution limiter).

Resources are never written into ``run_config.json`` or a public record: the run records only identities (the
embedding space of its vector index, the ontology store entry identity), never a server path.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Tuple


@dataclass(frozen=True)
class OntologyStoreBinding:
    """Where an execution prepares and reads its ontologies.

    ``root``: the writable store of this execution's own ontologies (remote: its workspace's private store).
    ``shared_read_only``: preinstalled stores; an ontology whose content is a prepared entry registered from one of
    them is read from it and nothing is ever written there (no inline file, no index build, no lock file)."""

    root: Path
    shared_read_only: Tuple[Path, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root).resolve())
        object.__setattr__(self, "shared_read_only", tuple(Path(p).resolve() for p in self.shared_read_only))
        # Paths are resolved (symbolic links followed), so an alias is compared as what it names. A writable root
        # equal to, inside or containing a shared store would write into what is declared read-only (or read
        # this execution's own writes as preinstalled entries): refused in either direction.
        for shared in self.shared_read_only:
            if shared == self.root or shared in self.root.parents or self.root in shared.parents:
                raise ValueError(f"the writable store root and the shared read-only store {shared.name!r} overlap: "
                                 f"they must be disjoint directories")

    def is_shared(self, directory) -> bool:
        """Whether ``directory`` (a store entry) lies in one of the shared read-only stores."""
        path = Path(directory).resolve()
        return any(path == root or root in path.parents for root in self.shared_read_only)

    def admits(self, directory) -> bool:
        """Whether this execution may read the entry at ``directory``: its own root or a shared read-only store."""
        path = Path(directory).resolve()
        return self.is_shared(path) or path == self.root or self.root in path.parents


@dataclass(frozen=True)
class ExecutionResources:
    """An execution's injected resources (all optional; ``None`` keeps the default behaviour).

    ``attempt_limiter``: admits every physical provider attempt (chat and embeddings, retries included), chained
    before the provider's own rate limiter; a refusal raises ``RunInterrupted("budget")``.
    ``linker_embedder``: the Ontology Linker's vector-index channel (a
    ``text2shacl.ontology.embeddings.embeddings.Embedder``); its cache is where query embeddings go.
    ``ontology_store``: where ontologies are prepared and read (``OntologyStoreBinding``).
    ``trace_observer``: called with each canonical trace record as it is made (a detached JSON copy, with the
    run id, the trace segment and its sequence); it needs a trace (a level other than OFF). It only observes: its
    failure detaches it and never changes the run."""

    attempt_limiter: Optional[Any] = None
    linker_embedder: Optional[Any] = None
    ontology_store: Optional[OntologyStoreBinding] = None
    trace_observer: Optional[Callable[[Mapping[str, Any]], None]] = None

    def __post_init__(self):
        if self.ontology_store is not None and not isinstance(self.ontology_store, OntologyStoreBinding):
            raise TypeError("ontology_store must be an OntologyStoreBinding")
        if self.attempt_limiter is not None and not all(callable(getattr(self.attempt_limiter, name, None))
                                                        for name in ("acquire", "settle", "release")):
            raise TypeError("attempt_limiter must offer acquire, settle and release (the limiter protocol)")
        if self.trace_observer is not None and not callable(self.trace_observer):
            raise TypeError("trace_observer must be callable")


__all__ = ["ExecutionResources", "OntologyStoreBinding"]
