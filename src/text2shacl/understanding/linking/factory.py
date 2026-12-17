"""The productive Ontology Linker of a run configuration: the runner factory the system installs.

``from_run_config`` builds the factory once (``linker_runner_factory``); the system calls it lazily, on a run's
first linking, with the run's request, its run id and its two linker models (``ontology_mention_extractor``,
``ontology_linker``: built and traced per run like every agent's model). The factory then builds the run's
runner (``text2shacl.understanding.linking.runner``): catalog, indexes and semantic index of the request's ontology, the
run's id counters — nothing is shared between runs but the stateless embedding client.

The ontology graph is the request's, from the shared parse the rest of the run reads
(``shared_ontology_graph``, same content, file name and syntax: no second parse). Its reference is run-local:
``snapshot_id`` ``run-local:<run_id>`` — it names "this run's ontology", not an ontology identity (no canonical
RDF identity exists yet; persistence and caching will define one); ``filename`` and ``format`` are the request's
own. The execution id is the run id, unchanged.

Nothing here imports LangGraph or builds a provider: models and the embedder come in built.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

from text2shacl.workflows.base import GenerationRequest
from text2shacl.ontology import shared_ontology_graph
from text2shacl.ontology.retrieval.candidates import SemanticEmbedder
from text2shacl.understanding.context.registry import OperationRegistry
from text2shacl.understanding.linking.result import ConstraintLinkingRunner
from text2shacl.understanding.linking.runner import RetrievalPolicy, build_constraint_linking_runner

# The two model roles of the Ontology Linker (inference.agents.<role>).
MENTION_ROLE, LINKER_ROLE = "ontology_mention_extractor", "ontology_linker"
LINKER_MODEL_ROLES = (MENTION_ROLE, LINKER_ROLE)

LinkerRunnerFactory = Callable[[GenerationRequest, str, Mapping[str, Any]], ConstraintLinkingRunner]


def run_local_ontology_ref(request: GenerationRequest, run_id: str) -> dict:
    """The request's ontology reference for one run: a run-local snapshot id (never presented as an ontology
    identity or a content hash) and the request's own file name and syntax."""
    return {"snapshot_id": f"run-local:{run_id}", "filename": request.ontology_filename,
            "format": request.ontology_format}


def linker_runner_factory(retrieval: RetrievalPolicy, *, semantic_embedder: Optional[SemanticEmbedder] = None,
                          ontology_context: bool = True, context_evidence: bool = True,
                          registry: Optional[OperationRegistry] = None, vector_embedder: Optional[Any] = None,
                          hybrid: Optional[Any] = None, ontology_store: Optional[Any] = None) -> LinkerRunnerFactory:
    """The factory of a configured Linker: per run ``(request, run_id, models) -> runner``. Builds nothing
    now; each call builds one run's runner. ``vector_embedder``: the semantic channel from the
    ontology's persistent vector index, membership by ``hybrid`` RRF (the index is opened once per process and
    ontology, built on its first use); ``semantic_embedder``: the earlier in-run semantic index; neither: exact +
    lexical retrieval only. ``ontology_store``: an execution's ``OntologyStoreBinding``, where the
    vector index's entry is prepared or read; None: the default store."""
    if not isinstance(retrieval, RetrievalPolicy):
        raise TypeError("retrieval must be a RetrievalPolicy")

    def factory(request: GenerationRequest, run_id: str, models: Mapping[str, Any]) -> ConstraintLinkingRunner:
        graph = shared_ontology_graph(request.ontology, request.ontology_filename,
                                      format_hint=request.ontology_format, read_only=True)
        return build_constraint_linking_runner(
            graph, execution_id=run_id, ontology_ref=run_local_ontology_ref(request, run_id),
            mention_model=models[MENTION_ROLE], linker_model=models[LINKER_ROLE], retrieval=retrieval,
            semantic_embedder=semantic_embedder, ontology_context=ontology_context,
            context_evidence=context_evidence, registry=registry, vector_embedder=vector_embedder,
            hybrid=hybrid, **({"ontology_store": ontology_store} if ontology_store is not None else {}))

    return factory
