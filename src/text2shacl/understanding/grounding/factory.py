"""The grounding of one constraint with a run's real resources: context retrieval from the Ontology Linker's and
the configuration's seeds, and the Semantic Grounder (``text2shacl.understanding.grounding.grounder``) behind a per-run
runner.

    runner = semantic_grounder_runner_factory(request, run_id, models)    # one per run, its model the role "grounder"
    piece = ground_constraint_slice(constraint=constraint, linking_result=result, target_selection=selection,
                                    graph=state["ontology_graph"], terms=state["ontology_terms"], runner=runner)
    piece.context, piece.evidence, piece.grounding_input, piece.execution

The slice composes, never orchestrates: no routing, no retry of a constraint, no state, no expansion loop. A
RETRIEVE_MORE_CONTEXT outcome comes back as it is, its request intact, for the caller to execute (or not).

- Retrieval (``context_retrieval.retrieve_constraint_context``): the constraint's ``ConstraintContextSeed`` (its
  linked mentions) and its configured seeds (the target the selection keeps, when configured; the run's applicable
  property terms) give the retrieval anchors (``retrieval_anchors``), walked with typed provenance.
- Grounding (``ConstraintSemanticGrounderRunner``): per run, the role ``grounder``'s model (built and traced by the
  caller, as every agent's), the request's domain context and supplementary values, the shared constraint registry
  and the run's configured terms (``configured_terms``). Each call grounds one constraint's
  ``ConstraintGroundingInput`` over its evidence, with ``final_attempt`` given explicitly. Supplementary values are
  resolved by the request's own rules (``supplementary_values.read_selection``), adapted here — never in the core:
  what the resolver returns is a value of the meaning, never a term.

The graph's agents ``ontology_context`` (``agents.ontology_context``) and ``semantic_grounder``
(``agents.semantic_grounder``) are this composition, one constraint's view at a time.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Tuple

from text2shacl.shacl.constraint_registry import ConstraintRegistry, default_constraint_registry
from text2shacl.workflows.base import GenerationRequest
from text2shacl.understanding.configured_terms import configured_terms as run_terms
from text2shacl.understanding.context.initial_retrieval import (
    RetrievedContext,
    retrieve_constraint_context,
)
from text2shacl.understanding.grounding.supplementary_values import (
    combined_evidence,
    lexical_scope,
    ontology_term_evidence,
    read_selection,
    supplementary_ids,
)
from text2shacl.ontology import shared_ontology_graph
from text2shacl.understanding.context.retrieval import (
    ConfiguredContextSeed,
    configured_context_seeds,
    context_retrieval_anchors,
)
from text2shacl.understanding.context.seed import ConstraintContextSeed, build_constraint_context_seed
from text2shacl.understanding.grounding.grounding_input import ConstraintGroundingInput, build_constraint_grounding_input
from text2shacl.understanding.linking.contracts import ConfiguredTerm
from text2shacl.understanding.linking.result import ConstraintLinkingResult
from text2shacl.understanding.grounding.grounder import (
    GroundingEvidence,
    SemanticGroundingExecution,
    ground_constraint,
    grounding_evidence,
)
from text2shacl.understanding.target_selection.result import (
    ConstraintTargetSelection,
    validate_constraint_target_selection,
)
from text2shacl.config.request_sections import generation_options

# The model role the Semantic Grounder runs on (inference.agents.grounder).
GROUNDER_ROLE = "grounder"


# --- the runner ----------------------------------------------------------------------------------------------

class ConstraintSemanticGrounderRunner:
    """One run's grounding of a constraint: ``runner(grounding_input, evidence, final_attempt=...)`` ->
    ``SemanticGroundingExecution``. Closes over the run's model (role ``grounder``), domain context,
    supplementary values and their resolution rules, registry and configured terms; the graph its supplementary
    resolution reads (declared prefixes, known IRIs) is the request's shared parse, taken on first need."""

    def __init__(self, request: GenerationRequest, run_id: str, model, registry: ConstraintRegistry, context_port=None):
        self._request, self.run_id, self.model, self.registry = request, run_id, model, registry
        self.context_port = context_port
        self.domain_context = request.domain_context
        self.configured_terms: Tuple[ConfiguredTerm, ...] = run_terms(request, run_id)
        self._supplied = supplementary_ids(request.supplementary_values)
        self.supplementary_values = [{"value": v.value, "rdf_term_kind": v.rdf_term_kind, "datatype": v.datatype}
                                     for v in self._supplied.values()]
        self._scope: Optional[tuple] = None

    def _lexical_scope(self) -> tuple:
        if self._scope is None:
            request = self._request
            graph = shared_ontology_graph(request.ontology, request.ontology_filename,
                                          format_hint=request.ontology_format, read_only=True)
            self._scope = lexical_scope(graph, str(generation_options(request.options).get("prefixes") or ""))
        return self._scope

    def _resolver(self, grounding_input: ConstraintGroundingInput, evidence: GroundingEvidence):
        """The request's supplementary-value rules for one constraint: its evidence about the compared paths, its
        own wording (quotes), the run's declared prefixes and known IRIs."""
        constraint = grounding_input["constraint"]

        def resolve(selection, *, where, paths):
            known_iri, prefixes = self._lexical_scope()
            ontology = combined_evidence(ontology_term_evidence(evidence, path) for path in paths)
            return read_selection(selection, self._supplied, where, ontology=ontology,
                                  quoted_texts=(constraint["text"], constraint["source_requirement"]),
                                  known_iri=known_iri, prefixes=prefixes)

        return resolve

    def __call__(self, grounding_input: ConstraintGroundingInput, evidence: Optional[GroundingEvidence] = None, *,
                 final_attempt: bool = False, resolved_values=(), clarifications=()) -> SemanticGroundingExecution:
        evidence = evidence if evidence is not None else grounding_evidence(None)
        return ground_constraint(grounding_input, model=self.model, evidence=evidence,
                                 domain_context=self.domain_context, supplementary_values=self.supplementary_values,
                                 supplementary_resolver=self._resolver(grounding_input, evidence)
                                 if self.supplementary_values else None,
                                 final_attempt=final_attempt, registry=self.registry,
                                 context_port=self.context_port, resolved_values=resolved_values, clarifications=clarifications)


def semantic_grounder_runner_factory(request: GenerationRequest, run_id: str, models: Mapping[str, Any],
                                     context_port=None) -> ConstraintSemanticGrounderRunner:
    """One run's runner (the Linker's and the Target Selector's factory pattern): its model the role ``grounder``
    (as built and traced for the run), the shared registry. Builds nothing more and calls nothing."""
    return ConstraintSemanticGrounderRunner(request, run_id, models[GROUNDER_ROLE], default_constraint_registry(),
                                            context_port)


# --- one constraint, end to end ------------------------------------------------------------------------------

@dataclass(frozen=True)
class GroundingSlice:
    """One constraint's grounding, every piece of it kept: the context seed, the configured seeds, the
    retrieved context (anchors and record), its evidence, the grounding input and the execution."""

    context_seed: ConstraintContextSeed
    configured_seeds: List[ConfiguredContextSeed]
    retrieved: RetrievedContext
    evidence: GroundingEvidence
    grounding_input: ConstraintGroundingInput
    execution: SemanticGroundingExecution
    configured_terms: Tuple[ConfiguredTerm, ...] = field(default=())


def ground_constraint_slice(*, constraint: Mapping[str, Any], linking_result: ConstraintLinkingResult,
                            target_selection: ConstraintTargetSelection, graph, terms=None,
                            runner: ConstraintSemanticGrounderRunner, final_attempt: bool = False) -> GroundingSlice:
    """Linker result -> target selection -> context retrieval -> semantic grounding, for one constraint, from its
    records and the run's resources (``graph`` / ``terms``: ``ontology_graph`` / ``ontology_terms``) and
    configured terms (the runner's): composition only."""
    configured = list(runner.configured_terms)
    seed = build_constraint_context_seed(constraint=constraint, linking_result=linking_result)
    configured_seeds = configured_context_seeds(constraint_id=constraint["constraint_id"],
                                                target_selection=target_selection, configured_terms=configured)
    retrieved = retrieve_constraint_context(context_seed=seed, configured_seeds=configured_seeds, graph=graph,
                                            terms=terms, target_selection=target_selection,
                                            linking_result=linking_result)
    evidence = grounding_evidence(retrieved.context)
    grounding_input = build_constraint_grounding_input(constraint=constraint, linking_result=linking_result,
                                                       target_selection=target_selection,
                                                       configured_terms=configured)
    execution = runner(grounding_input, copy.deepcopy(evidence), final_attempt=final_attempt)
    return GroundingSlice(seed, configured_seeds, retrieved, evidence, grounding_input, execution, tuple(configured))


# --- what both agents read of one constraint's view ---------------------------------------------------------

def one_record(state, key) -> Optional[dict]:
    """The view's one record of ``key`` (None unless there is exactly one)."""
    items = state.get(key) or []
    return items[0] if len(items) == 1 else None


def retrieval_anchors(constraint, linking_result, target_selection, configured_terms):
    """The retrieval anchors a constraint's current linking result, target selection and the run's configured terms
    give (``context_retrieval_anchors``): what its Initial Context is retrieved from, and what the ground phase
    checks a context against. Raises ContextSeedError, ContextRetrievalError, TargetSelectionRecordError."""
    validate_constraint_target_selection(target_selection, linking_result=linking_result)
    seed = build_constraint_context_seed(constraint=constraint, linking_result=linking_result)
    configured = configured_context_seeds(constraint_id=constraint["constraint_id"],
                                          target_selection=target_selection, configured_terms=configured_terms)
    return seed, configured, context_retrieval_anchors(context_seed=seed, configured_seeds=configured,
                                                          target_selection=target_selection)
