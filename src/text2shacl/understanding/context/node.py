"""OntologyContextAgent: one constraint's Initial Context — the ontology evidence around its retrieval anchors,
gathered without any model.

The anchors are the URIs the Ontology Linker linked for the constraint, the configured target its
ConstraintTargetSelection keeps (when the target is configured) and the run's applicable configured properties
(``retrieval_anchors``); retrieval (``context_retrieval.retrieve_constraint_context``) walks the schema around
them with typed provenance and keeps the canonical anchors, which a context expansion continues from. Evidence
only: nothing it retrieves authorizes a term, links a mention or selects a target.
"""

from __future__ import annotations

from typing import Optional

from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.understanding.context.initial_retrieval import (
    CONTEXT_MAX_ENTITIES,
    CONTEXT_MAX_FACTS,
    CONTEXT_MAX_HOPS,
    retrieve_constraint_context,
)
from text2shacl.understanding.grounding.factory import one_record, retrieval_anchors
from text2shacl.workflows.state import WorkflowState
from text2shacl.understanding.context.retrieval import ContextRetrievalError
from text2shacl.understanding.context.seed import ContextSeedError
from text2shacl.understanding.target_selection.result import TargetSelectionRecordError


class OntologyContextAgent(Agent[WorkflowState]):
    """One constraint's view -> its Initial Context (``ontology_contexts``), or ``ontology_context_error``.
    Reads ``constraints``, ``ontology_linking_results``, ``ontology_target_selections``, ``ontology_graph`` and
    ``ontology_terms``; ``configured_terms``: the run's (``configured_terms.configured_terms``)."""

    name = "ontology_context"

    def __init__(self, configured_terms=(), max_hops: int = CONTEXT_MAX_HOPS,
                 max_entities: int = CONTEXT_MAX_ENTITIES, max_facts: int = CONTEXT_MAX_FACTS):
        self.configured_terms = tuple(configured_terms)
        self.max_hops, self.max_entities, self.max_facts = max_hops, max_entities, max_facts

    def __call__(self, state: WorkflowState) -> dict:
        constraint, linking, selection = (one_record(state, key) for key in (
            "constraints", "ontology_linking_results", "ontology_target_selections"))
        constraint_id = (constraint or {}).get("constraint_id")
        if constraint is None or linking is None or selection is None or state.get("ontology_graph") is None:
            return self._failed("missing_input", "the view lacks its one constraint, linking result, target "
                                                 "selection or the run's ontology graph", constraint_id)
        try:
            seed, configured, _ = retrieval_anchors(constraint, linking, selection, self.configured_terms)
        except (ContextSeedError, ContextRetrievalError, TargetSelectionRecordError) as exc:
            return self._failed("inconsistent_input", str(exc), constraint_id)
        try:
            retrieved = retrieve_constraint_context(context_seed=seed, configured_seeds=configured,
                                                    graph=state["ontology_graph"], terms=state.get("ontology_terms"),
                                                    max_hops=self.max_hops, max_entities=self.max_entities,
                                                    max_facts=self.max_facts, target_selection=selection,
                                                    linking_result=linking)
        except ContextRetrievalError as exc:
            return self._failed("inconsistent_input", str(exc), constraint_id)
        except Exception as exc:
            return self._failed("traversal", f"{type(exc).__name__}: {exc}", constraint_id)
        context = retrieved.context
        logger.info(f"[context] {constraint_id} {context['status']}: {len(context['entities'])} entities, "
                    f"{len(context['facts'])} facts, {len(retrieved.anchors)} anchors")
        return {"ontology_contexts": [context]}

    @staticmethod
    def _failed(error_type: str, message: str, constraint_id: Optional[str]) -> dict:
        logger.warn(f"[context] failed ({constraint_id or 'all constraints'}): {error_type}: {message}")
        return {"ontology_contexts": [], "ontology_context_error": {"type": error_type, "message": message,
                                                                    "constraint_id": constraint_id}}
