"""SemanticGrounderAgent: one constraint's decided meaning, by the Semantic Grounder
(``text2shacl.understanding.grounding.grounder``) over its grounding input and its context's evidence.

The ConstraintGroundingInput is built from the constraint's current linking result, target selection and the
run's configured terms right before the call (and validated against exactly them: never an earlier attempt's
snapshot); the context is checked against the retrieval anchors those give (a context retrieved for another
linking or selection is refused, never reused). The grounder interprets the condition over the authorized terms
and the decided focus: it never links a mention and never selects a target. ``no_target`` (the selection has no
target: no model call) and ``unauthorized_term`` (a meaning naming a URI the input does not authorize) are
grounding failures of the constraint. The agent answers with the input it built beside the grounding — also when
the grounding failed: the ground phase keeps the input of THE attempt (``constraint_grounding_inputs``).
the view may carry ``requirement_properties`` (the orchestrator's requirement-level property inventory:
sibling property identities on the same target, CLOSED evidence only), kept in the grounding input; a NO_CONSTRAINT
outcome (nothing to enforce) is a grounding like the others, with no meaning.
"""

from __future__ import annotations

from typing import Optional

from text2shacl.shacl.constraint_registry import ConstraintRegistry, default_constraint_registry
from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.understanding.grounding.factory import (
    ConstraintSemanticGrounderRunner,
    one_record,
    retrieval_anchors,
)
from text2shacl.understanding.context.expansion import context_use
from text2shacl.understanding.grounding.registry_classification import REGISTRY_TYPE_IDS, classify
from text2shacl.workflows.state import WorkflowState
from text2shacl.understanding.context.retrieval import ContextRetrievalError
from text2shacl.understanding.context.seed import ContextSeedError
from text2shacl.understanding.grounding.grounding_input import GroundingInputError, build_constraint_grounding_input
from text2shacl.understanding.grounding.grounder import SemanticGrounderInputError, grounding_evidence
from text2shacl.understanding.target_selection.result import TargetSelectionRecordError


class SemanticGrounderAgent(Agent[WorkflowState]):
    """One constraint's view -> its grounding (``semantic_groundings``) and the grounding input it was given
    (``constraint_grounding_inputs``), or ``semantic_grounding_error`` (with that input, when it was built).
    Reads ``constraints``, ``ontology_linking_results``, ``ontology_target_selections``, ``ontology_contexts`` and
    ``final_context_attempt``; ``runner``: the run's ``ConstraintSemanticGrounderRunner`` (its configured terms,
    model, domain context and supplementary values); ``registry``: the shared constraint registry."""

    name = "semantic_grounder"

    def __init__(self, runner: ConstraintSemanticGrounderRunner, registry: Optional[ConstraintRegistry] = None):
        self.runner = runner
        self.registry = registry if registry is not None else default_constraint_registry()
        self.registry.require_types(REGISTRY_TYPE_IDS)

    def __call__(self, state: WorkflowState) -> dict:
        constraint, linking, selection, context = (one_record(state, key) for key in (
            "constraints", "ontology_linking_results", "ontology_target_selections", "ontology_contexts"))
        constraint_id = (constraint or {}).get("constraint_id")
        if constraint is None or linking is None or selection is None or context is None:
            return self._failed("missing_input", "the view lacks its one constraint, linking result, target "
                                                 "selection or context", constraint_id)
        configured = list(self.runner.configured_terms)
        try:  # the snapshot of THIS attempt: the current records, validated against exactly them
            grounding_input = build_constraint_grounding_input(constraint=constraint, linking_result=linking,
                                                               target_selection=selection,
                                                               configured_terms=configured,
                                                               explicit_terms=(state.get("explicit_terms") or {}).get(constraint_id, []),
                                                               requirement_properties=state.get("requirement_properties"))
            _, _, anchors = retrieval_anchors(constraint, linking, selection, configured)
        except (GroundingInputError, ContextSeedError, ContextRetrievalError, TargetSelectionRecordError) as exc:
            return self._failed("inconsistent_state", f"no grounding input from the current linking result, "
                                                      f"target selection and configured terms: {exc}", constraint_id)
        if context.get("retrieval_anchors") != anchors:
            return self._failed("inconsistent_state", "the context was not retrieved from the current linking "
                                                      "result's and target selection's anchors", constraint_id)
        try:
            execution = self.runner(grounding_input, grounding_evidence(context),
                                    final_attempt=bool(state.get("final_context_attempt")),
                                    resolved_values=(state.get("resolved_values") or {}).get(constraint_id, []),
                                    clarifications=[c for c in state.get("semantic_clarifications") or []
                                                    if c.get("constraint_id") in (None, constraint_id) and
                                                    (next(iter(c["selector"].values())) in constraint["text"]
                                                     or "gap_id" in c["selector"])])
        except SemanticGrounderInputError as exc:
            return self._failed("inconsistent_state", str(exc), constraint_id, grounding_input)
        if execution.error:
            return self._failed(execution.error["type"], execution.error["message"], constraint_id, grounding_input)
        outcome = execution.outcome
        meaning = outcome["semantic_constraint"]
        grounding = {"constraint_id": constraint_id, "status": outcome["status"], "semantic_constraint": meaning,
                     "registry_classification": classify(meaning, self.registry) if meaning else None,
                     "retrieval_request": outcome["retrieval_request"], "reason": outcome["reason"],
                     **{key: outcome[key] for key in ("gaps", "immaterial_mentions") if key in outcome}}
        # which facts of the context's expansions the decision cites (only when it had expansions).
        use = context_use(grounding, context)
        if use is not None:
            grounding["context_use"] = use
        logger.info(f"[ground] {constraint_id} {grounding['status']}: " + (
            meaning["expression"]["kind"] if meaning else (grounding["retrieval_request"] or {}).get("reason_code", grounding["status"]))
            + f" ({execution.model_calls} call(s))")
        return {"semantic_groundings": [grounding], "constraint_grounding_inputs": [grounding_input]}

    @staticmethod
    def _failed(error_type: str, message: str, constraint_id: Optional[str], grounding_input=None) -> dict:
        logger.warn(f"[ground] failed ({constraint_id or 'all constraints'}): {error_type}: {message}")
        return {"semantic_groundings": [], "constraint_grounding_inputs": [grounding_input] if grounding_input else [],
                "semantic_grounding_error": {"type": error_type, "message": message, "constraint_id": constraint_id}}
