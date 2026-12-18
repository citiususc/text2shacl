"""Which final-state records belong to which phase file.

The workflow's final state holds every intermediate record under a stable key. ``phase_records`` projects it into the
three phase records persisted at the standard and full levels. Only plain records are kept: the ontology graph, its
term catalog and in-memory caches are inputs (persisted once per campaign by reference and hash), never phase output.
A key not listed here is not persisted as a phase record; ``UNPHASED_STATE_KEYS`` lists the deliberate exclusions so
that a new state key is a visible decision (tests/unit/runtime check every state key is in exactly one list).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

from text2shacl.runtime.tracing.serialization import json_safe

UNDERSTANDING_STATE_KEYS = (
    "constraints", "excluded_statements", "unresolved_candidates", "decomposition_error",
    "ontology_linking_results", "ontology_linking_errors", "requirement_linking_results", "requirement_linking_errors",
    "linker_degradations", "link_revision_log",
    "ontology_target_selections", "ontology_target_selection_errors", "target_strategies_tried",
    "constraint_grounding_inputs", "ontology_contexts", "ontology_context_error", "context_rounds",
    "semantic_groundings", "semantic_grounding_error", "semantic_gaps", "semantic_assumptions", "assumption_history",
    "assumption_counts", "assumption_materiality", "material_assumption_ids", "semantic_clarifications",
    "explicit_terms", "resolved_values", "completion_rounds", "semantic_reviews",
)
GENERATION_STATE_KEYS = (
    "constraint_plans", "constraint_planning_error", "route_history",
    "core_artifacts", "core_generation_error", "sparql_artifacts", "sparql_generation_error",
    "direct_sparql_synthesis_results", "direct_sparql_synthesis_error",
    # The ablation workflows' IR-free route (``text2shacl.generation.ir_free``); never in a full run's state.
    "ir_free_authorities", "ir_free_authority_error", "constraint_strategies", "constraint_strategy_error",
    "ir_free_generation_results", "ir_free_generation_error",
    "constraint_validations", "constraint_validation_error", "constraint_critiques", "constraint_critic_error",
    "constraint_corrections", "constraint_correction_error", "constraint_execution_failures",
    "recovery_attempts", "artifact_versions",
)
COMPOSITION_STATE_KEYS = (
    "integration_result", "integration_error", "serialization_result", "serialization_error",
    "final_document_validation", "final_document_validation_error",
    "document_recovery", "document_recovery_rounds", "composition_plans",
)
# Inputs, caches, bookkeeping persisted elsewhere (request.json, result.json, trace/, recovery state) or not at all,
# and state keys whose canonical persisted form is a ``details`` key (generation_guidance: its public record;
# implementation_fallbacks, document_profile_validation: the same record).
UNPHASED_STATE_KEYS = (
    "request", "generation_guidance", "implementation_fallbacks", "document_profile_validation",
    "ontology_graph", "ontology_terms", "final_context_attempt", "context_request_fingerprints",
    "context_final_attempts", "completion_fingerprints", "used_clarification_ids", "clarifications_applied",
    "run_id", "execution_trace", "budget_usage", "model_call_log", "model_call_refusals", "draft_decisions",
    "hitl_drafts", "domain_prefixes", "system_error", "interaction_mode", "pending_interaction",
    "interaction_history", "target_selection_history", "review_sensitivity", "uncertainty_decisions",
    "accepted_assumption_ids", "review_interaction_bindings", "review_resolutions", "semantic_interaction_bindings",
    "generation_result",
)


def phase_records(state: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{understanding, generation, composition} -> {state key: JSON-safe record}, present keys only."""
    def pick(keys):
        return {key: json_safe(state[key]) for key in keys if state.get(key) is not None}
    return {"understanding": pick(UNDERSTANDING_STATE_KEYS), "generation": pick(GENERATION_STATE_KEYS),
            "composition": pick(COMPOSITION_STATE_KEYS)}


__all__ = ["UNDERSTANDING_STATE_KEYS", "GENERATION_STATE_KEYS", "COMPOSITION_STATE_KEYS", "UNPHASED_STATE_KEYS",
           "phase_records"]
