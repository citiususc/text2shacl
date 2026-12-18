"""Bounded ontology-grounded generation with auditable semantic completion.

Semantic owners decide terms, targets and meanings. This module schedules their work, preserves lifetime budgets,
invalidates dependent records, suspends for typed clarifications and retains usable contributions after local failures.
R1 resolves semantic gaps, R3 synthesizes over real terms and R4 compiles a disclosed deterministic reading.
"""

from __future__ import annotations

import contextlib
import copy
from contextvars import ContextVar
import dataclasses
import hashlib
import functools
import inspect
import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from rdflib import Graph

from text2shacl.text.bounds import bounded_join, clip_prose
from text2shacl.shacl.constraint_registry import ConstraintRegistry, default_constraint_registry
from text2shacl.runtime.human_interaction import (
    AUTOMATIC,
    HITL,
    INTERACTION_MODES,
    SUSPENDED,
    InteractionRefused,
    RunSuspended,
    execution_phase,
    interaction_trace_event,
    next_interaction_sequence,
    open_interaction,
    pending_interaction,
    resolve_interaction,
    target_choice_interaction,
)
from text2shacl.inference.defaults import DEFAULT_TEMPERATURE
from text2shacl.shacl.contradictions import LIMITATION as CONTRADICTION_LIMITATION, POLICY as CONTRADICTION_POLICY, cardinality_contradictions
from text2shacl.runtime.log import logger
from text2shacl.runtime.run_control import RunInterrupted
from text2shacl.runtime import exact_reuse, progress
from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.workflows.base import (
    CombinedBatchCapable,
    GenerationRequest,
    GenerationResult,
    InvalidRequest,
    TranslationWorkflow,
    RequestedTarget,
)
from text2shacl.generation.critic.agent import ConstraintCriticAgent
from text2shacl.generation.planning.planner import ConstraintPlannerAgent
from text2shacl.generation.validation.validator import ConstraintValidatorAgent
from text2shacl.generation.core_generator import CoreGeneratorAgent
from text2shacl.generation.corrector import CorrectorAgent
from text2shacl.generation.direct_sparql.synthesizer import DirectSparqlSynthesizerAgent
from text2shacl.composition.final_document_validator import FinalDocumentValidatorAgent
from text2shacl.generation.hitl_draft_fallback import HitlDraftFallbackAgent
from text2shacl.composition.integrator import IntegratorAgent
from text2shacl.understanding.context.node import OntologyContextAgent
from text2shacl.understanding.linking.node import OntologyLinkerAgent
from text2shacl.understanding.target_selection.node import OntologyTargetSelectorAgent
from text2shacl.understanding.requirement_decomposer import RequirementDecomposerAgent
from text2shacl.understanding.grounding.node import SemanticGrounderAgent
from text2shacl.composition.serializer import SerializerAgent
from text2shacl.generation.sparql.generator import SparqlGeneratorAgent
from text2shacl.composition.review_agent import ReviewAgent
from text2shacl.generation.planning.guidance_resolver import (
    GUIDANCE_RESOLVER_ROLE,
    GenerationGuidanceResolverAgent,
)
from text2shacl.shacl import generation_guidance as guidance
from text2shacl.composition.document_composer import (
    DOCUMENT_COMPOSER_ROLE,
    DocumentComposerAgent,
)
from text2shacl.composition.document_composition import (
    COMPOSED,
    DEFERRED,
    FALLBACK,
    NOT_APPLIED,
    composition_record,
    contributions_of,
    internal_turtle,
    profiles_acceptance,
    rendered,
)
from text2shacl.generation.planning.planner import (
    LOWERING_UNAVAILABLE,
    PLANNER_ROLE,
    plan_route,
)
from text2shacl.generation.artifact_lineage import (
    admitted_direct_feature,
    artifact_digest,
    effective_artifact,
    correction_version,
    query_sha256,
)
from text2shacl.understanding.configured_terms import configured_terms
from text2shacl.understanding.grounding.factory import semantic_grounder_runner_factory
from text2shacl.generation.validation.validator import structurally_usable
from text2shacl.generation.hitl_draft_fallback import draft_admission, draft_records
from text2shacl.generation.validation.authority import InconsistentTarget, draft_evidence
from text2shacl.composition.integrator import (
    IntegrationFailure,
    generated_artifacts,
    owned_iris,
    standardize_apart,
)
from text2shacl.composition.review_records import (
    annotated_turtle,
    approved_ids,
    approved_in_force,
    block_comment,
    compose,
    composed_document_header,
    contributions,
    document_prefixes,
    document_sha256 as review_sha256,
    graph_digest as review_digest,
    header,
    inconsistency,
    iri_safe,
    public as review_public,
    reason_stage,
    review_reason,
    structurally_usable_document,
)
from text2shacl.review.feedback import decision_time, feedback_records
from text2shacl.review.semantic_reviews import accepted_assumptions, admit_reviews, assumption_materiality, build_reviews
from text2shacl.review.uncertainty_policy import (DEFAULT_REVIEW_SENSITIVITY, POLICY_VERSION, REVIEW, asks, prospective_issue,
                                      validate_review_sensitivity)
from text2shacl.shacl.profiles import (
    ShaclProfile,
    attribute,
    effective_profiles,
    profile_checked,
    profile_failure,
    profile_report,
    public,
    run_profiles,
    with_profile_report,
)
from text2shacl.understanding.context.expansion import (
    expand_context,
    retrieval_request_fingerprint,
)
from text2shacl.generation.critic.validation import (
    correction_eligibility,
    is_approved,
    reevaluate_critique,
)
from text2shacl.composition.final_validation import can_emit, document_provenance
from text2shacl.shacl.target_specs import (
    TargetConfigurationError,
    check_configured_property,
    check_configured_target,
)
from text2shacl.shacl.public_names import DEFAULT_SHAPE_NAMESPACE, DEFAULT_SHAPE_PREFIX
from text2shacl.runtime.persistence.phases import phase_records
from text2shacl.composition.serialization import (
    STANDARD_PREFIXES,
    is_prefix_name,
)
from text2shacl.workflows.state import (
    ConstraintExecutionFailure,
)
from text2shacl.runtime.tracing import capture as trace_capture
from text2shacl.workflows.full.system_state import CONTEXT_STAGES, FullWorkflowState
from text2shacl.runtime.tracing import (
    AgentSpec,
    AgentType,
    ExecutionKind,
    NodeSpec,
    TraceConfig,
    TraceRecorder,
    describe_graph,
    ontology_input,
)
from text2shacl.runtime.execution_budget import (
    BUDGET_EXHAUSTED,
    BudgetedModel,
    BudgetExhausted,
    BudgetLedger,
    BudgetLimits,
    BudgetMeter,
    budget_cause,
)
from text2shacl.ontology import ontology_entities, shared_ontology_graph
from text2shacl.understanding.context.consultation import ContextPort
from text2shacl.understanding.target_selection.result import (
    TargetSelectionRecordError,
    constraint_target_selection,
    validate_best_effort_authority,
    validate_constraint_target_selection,
)
from text2shacl.understanding.target_selection.selector import TargetSelectorInputError, human_target_selection
from text2shacl.understanding.linking.factory import (
    LINKER_MODEL_ROLES,
    LinkerRunnerFactory,
    run_local_ontology_ref,
)
from text2shacl.understanding.target_selection.factory import (
    TARGET_SELECTOR_MODEL_ROLES,
    TargetSelectorRunnerFactory,
    target_selection_runner_factory,
)
from text2shacl.config.request_sections import generation_options, inference_options

from text2shacl.understanding.grounding.semantic_completion import (
    IR_DATATYPES, MAX_COMPLETION_ROUNDS, MAX_TEXT, MAX_INTERACTIONS_PER_CONSTRAINT, assumption_id, clarification_id,
    assumption_created, assumption_identity, assumption_lifecycle, assumption_retired,
    OMITTED_SEMANTICS_ORIGINS, gap_id, gap_fingerprint, validate_semantic_assumption, validate_semantic_clarification,
    completion_audit, faithfulness_floor, unrecorded_material_decisions, unwritten_booleans,
    vacuous_target, check_clarification_term, meaning_sha256)
from text2shacl.understanding.linking.node import (best_effort_link, admit_human_term, degraded_linking_result, completion_candidates, LinkSelectionError)
from text2shacl.understanding.linking.node import (  # the requirement-level link's owner
    LinkingResultError,
    active_links,
    inheriting_constraints,
    requirement_ref,
    scope_link_applies,
    validate_requirement_linking_result,
)
from text2shacl.understanding.target_selection.selector import assumed_target_selection, chosen_by_person, supplied_target_selection
from text2shacl.understanding.linking.scope_links import scope_links as _scope_links_of
from text2shacl.understanding.grounding.grounding_input import requirement_inventory_gaps, requirement_property_evidence
from text2shacl.understanding.ontology_contracts import PROPERTY_ENTITY_TYPES
from text2shacl.understanding.grounding.grounder import (R4_UNSUPPORTED, chosen_alternative, direct_grounding_problem, r4_reading,
                                              reading_uses, resolve_gap_value, rests_on_requirement_inventory)
from text2shacl.runtime.human_interaction import REVIEW_CHECKPOINT_KINDS, review_checkpoint_interaction, semantic_gap_interaction

from text2shacl.understanding.linking.contracts import revision_request_id
from text2shacl.understanding.linking.runner import StaleLinkRevision

# Requests to the Linker per constraint, in its lifetime: a defensive bound beside the once-per-occurrence identity.
MAX_LINK_REVISIONS_PER_CONSTRAINT = 3

# The model each agent role uses (a test may give one per role, or a "default"): the pipeline's, then the
# Ontology Linker's and the Ontology Target Selector's.
PIPELINE_MODEL_ROLES = ("decomposer", "grounder", "direct_synthesizer", "critic_cases",
                        "critic_review", "corrector")
MODEL_ROLES = (*PIPELINE_MODEL_ROLES, *LINKER_MODEL_ROLES, *TARGET_SELECTOR_MODEL_ROLES)
# The HITL draft fallback's model: the direct synthesizer's settings (no configuration role of its own), traced
# under its own name; a ``models`` mapping may give it its own model under this name.
HITL_DRAFT_ROLE, HITL_DRAFT_SETTINGS_ROLE = "hitl_draft_fallback", "direct_synthesizer"
# The ReviewAgent's model: Text2SHACL's normal resolution of this role (its own model, else the default), built lazily at the
# first Review, never eagerly: a run with no Review builds and calls nothing.
REVIEW_AGENT_ROLE = "review_agent"
# GUIDANCE_RESOLVER_ROLE (imported): the guidance resolver's model, the same on-demand
# resolution, built only for a request that carries user guidance — once per request, before the pipeline starts.
# PLANNER_ROLE (imported): the Constraint Planner's model, built only when the request has planning guidance and a
# constraint admits more than one route (hybrid planning).
# DOCUMENT_COMPOSER_ROLE (imported): the Document Composer's model, built at the first delivered document to compose.
# Whose calls each model's are: the component a budget charges (``Agent.name``).
_MODEL_COMPONENTS = {"decomposer": "requirement_decomposer", "grounder": "semantic_grounder",
                     "direct_synthesizer": "direct_sparql_synthesizer",
                     "critic_cases": "constraint_critic", "critic_review": "constraint_critic", "corrector": "corrector",
                     **{role: "ontology_linker" for role in LINKER_MODEL_ROLES},
                     **{role: "ontology_target_selector" for role in TARGET_SELECTOR_MODEL_ROLES},
                     HITL_DRAFT_ROLE: "hitl_draft_fallback", REVIEW_AGENT_ROLE: "review_agent",
                     GUIDANCE_RESOLVER_ROLE: "generation_guidance_resolver", PLANNER_ROLE: "constraint_planner",
                     DOCUMENT_COMPOSER_ROLE: "document_composer"}
# A round limit beyond this is a configuration mistake, not a research setting.
MAX_CONTEXT_ROUNDS = 5

# Every list the agents key by constraint_id: what a one-constraint view filters.
_KEYED = ("constraints", "ontology_linking_results", "ontology_linking_errors", "ontology_target_selections",
          "ontology_target_selection_errors", "ontology_contexts", "constraint_grounding_inputs", "semantic_groundings", "constraint_plans",
          "core_artifacts", "sparql_artifacts", "direct_sparql_synthesis_results",
          "constraint_validations", "constraint_critiques", "constraint_corrections",
          "constraint_execution_failures", "implementation_fallbacks")
# The keyed lists of the ablation workflows' IR-free route (``text2shacl.generation.ir_free``): cut by a view like the
# others, but never created by full, whose state stays as it was.
_IR_FREE_KEYED = ("ir_free_authorities", "constraint_strategies", "ir_free_generation_results")
# Each per-constraint agent: the list it writes and the error field it fails with.
_OUTPUTS = {
    "ontology_context": ("ontology_contexts", "ontology_context_error"),
    "semantic_grounder": ("semantic_groundings", "semantic_grounding_error"),
    "constraint_planner": ("constraint_plans", "constraint_planning_error"),
    "core_generator": ("core_artifacts", "core_generation_error"),
    "sparql_generator": ("sparql_artifacts", "sparql_generation_error"),
    "direct_sparql_synthesizer": ("direct_sparql_synthesis_results", "direct_sparql_synthesis_error"),
    "constraint_validator": ("constraint_validations", "constraint_validation_error"),
    "constraint_critic": ("constraint_critiques", "constraint_critic_error"),
    "corrector": ("constraint_corrections", "constraint_correction_error"),
    # The ablation workflows' IR-free route only.
    "ir_free_authority": ("ir_free_authorities", "ir_free_authority_error"),
    "constraint_strategy_planner": ("constraint_strategies", "constraint_strategy_error"),
    "ir_free_generator": ("ir_free_generation_results", "ir_free_generation_error"),
}
# The agents from the Linker to the grounder (``_run_snapshot``): (the keyed list of its records, the keyed list of
# its errors when they are kept in the state, a keyed list it answers with beside its records — the grounding input
# of the attempt, replaced even when that attempt failed).
_SNAPSHOT_OUTPUTS = {"ontology_linker": ("ontology_linking_results", "ontology_linking_errors", None),
                     "ontology_target_selector": ("ontology_target_selections", "ontology_target_selection_errors",
                                                  None),
                     "ontology_context": ("ontology_contexts", None, None),
                     "semantic_grounder": ("semantic_groundings", None, "constraint_grounding_inputs")}
# Every keyed record, in pipeline order. A node from the Linker to the grounder that (re)runs a constraint replaces
# its own records and drops the constraint's records after them — and, from the context on, its context loop bookkeeping,
# and from the plans on, its artifact versions, recovery attempts and route history: no target selection of
# another linking, no grounding input built on earlier links, no grounding or context of an earlier selection
# survives a new attempt as if it were current.
_PIPELINE_RECORDS = ("ontology_linking_results", "ontology_linking_errors", "ontology_target_selections",
                     "ontology_target_selection_errors", "ontology_contexts", "constraint_grounding_inputs",
                     "ir_free_authorities", "semantic_groundings", "constraint_strategies", "constraint_plans",
                     "core_artifacts", "sparql_artifacts", "direct_sparql_synthesis_results",
                     "ir_free_generation_results", "constraint_validations",
                     "constraint_critiques", "constraint_corrections", "implementation_fallbacks")
_CONSTRAINT_HISTORIES = ("artifact_versions", "recovery_attempts", "route_history")
# Agent error types that stop one constraint: its model call failed, or the
# reply stayed unusable after the agent's own retry. Every other error type
# (missing_input, inconsistent_*, duplicate_*, internal_*, ontology, traversal,
# and all errors of the deterministic agents) stops the run.
CONSTRAINT_LOCAL_ERRORS = {
    # The runner raised (its model, its retrieval, an unavailable runner), or answered off-contract. Its
    # missing_input / inconsistent_input are broken invariants of the view: the run stops.
    "ontology_linker": frozenset({"runner_failure", "inconsistent_result", "budget_exhausted"}),
    "ontology_target_selector": frozenset({"runner_failure", "inconsistent_result", "budget_exhausted"}),
    # no_target: the selection has none; unauthorized_term: a meaning naming a URI its input does not authorize.
    "semantic_grounder": frozenset({"context_limit_exceeded", "invalid_context_request", "context_failure", "backend", "malformed_json", "invalid_schema", "invalid_reference",
                                    "invalid_fact_reference", "invalid_literal", "invalid_logical_structure",
                                    "invalid_supplementary_value", "configured_property_missing",
                                    "comparator_mismatch", "ungrounded_condition_term", "no_target",
                                    "unauthorized_term", "unstated_semantics", "invalid_path",
                                    "inadmissible_outcome", "budget_exhausted"}),
    # budget_exhausted: a call the constraint's or the run's budget does not allow; no call was made.
    # none of these is rerouted — a planning or generation stop never moves to the direct synthesizer.
    # inadmissible_direct — a Direct grounding the deterministic admission refuses: that constraint's stop.
    "constraint_planner": frozenset({"invalid_semantic_ir", "core_lowering_unavailable",
                                     "structured_lowering_unavailable", "compilation_error", "inadmissible_direct"}),
    "core_generator": frozenset({"compilation_error", "generation_error"}),
    "sparql_generator": frozenset({"compilation_error", "generation_error"}),
    "direct_sparql_synthesizer": frozenset({"backend", "budget_exhausted"}),
    "constraint_critic": frozenset({"backend", "budget_exhausted"}),
    "corrector": frozenset({"backend", "budget_exhausted"}),
}
# The same policy for the ablation workflows' IR-free model agents (their ``local_errors``; never full's).
IR_FREE_LOCAL_ERRORS = {"constraint_strategy_planner": frozenset({"backend", "budget_exhausted"}),
                        "ir_free_generator": frozenset({"backend", "budget_exhausted"})}
# The stage a local failure is recorded under, and its reason-code prefix.
_AGENT_STAGES = {"constraint_planner": "PLANNING", "core_generator": "GENERATION", "sparql_generator": "GENERATION", "ontology_linker": "LINKING",
                 "ontology_target_selector": "TARGET_SELECTION", "semantic_grounder": "GROUNDING",
                 "direct_sparql_synthesizer": "DIRECT_SYNTHESIS",
                 "constraint_critic": "CRITIC", "corrector": "CORRECTION",
                 "constraint_strategy_planner": "PLANNING", "ir_free_generator": "GENERATION"}
_STAGE_PREFIXES = {"PLANNING": "planning", "GENERATION": "generation", "LINKING": "linking",
                   "TARGET_SELECTION": "target_selection", "GROUNDING": "grounding",
                   "DIRECT_SYNTHESIS": "direct_synthesis", "CRITIC": "critic",
                   "CORRECTION": "corrector"}
# An operational failure's reason-code suffix by error type (any other: output_invalid).
_OPERATIONAL_SUFFIXES = {"backend": "backend_failure", "runner_failure": "runner_failure", "no_target": "no_target",
                         "unauthorized_term": "unauthorized_term", "budget_exhausted": "budget_exhausted",
                         # A compiler capability gap, by name — not an invalid output, not a semantic outcome.
                         "core_lowering_unavailable": "core_lowering_unavailable",
                         "structured_lowering_unavailable": "structured_lowering_unavailable",
                         # A defect of a route's own generator or synthesizer at run time — a declared
                         # capability that failed, never a capability gap.
                         "internal_generation_error": "internal_error",
                         "internal_synthesizer_error": "internal_error"}
_KIND_SUFFIXES = {"CONTEXT_ROUNDS_EXHAUSTED": "context_exhausted", "CONTEXT_REQUEST_REPEATED": "context_repeated"}
# The result list each context stage reads its RETRIEVE_MORE_CONTEXT requests from.
_CONTEXT_RESULTS = {"GROUNDING": "semantic_groundings",
                    "DIRECT_SYNTHESIS": "direct_sparql_synthesis_results", "CRITIC": "constraint_critiques"}
_LINKER_NODE, _TARGET_SELECTOR_NODE = "link_ontology", "select_ontology_target"
# The linear nodes, in order; each context stage adds an expansion node beside its stage node.
_LINEAR = ("decompose", _LINKER_NODE, _TARGET_SELECTOR_NODE, "initial_context", "ground", "resolve_semantic_gaps", "plan", "generate_core",
           "generate_compiled_sparql", "direct_synthesis", "validate", "criticise", "correct",
           "revalidate_corrected", "reevaluate_corrected_critiques", "validate_profiles", "fallback_routes",
           "integrate", "serialize", "validate_document", "validate_document_profiles",
           "hitl_draft_fallback", "finalize")
# The recovery loop: back to ``correct`` after the profile check while a constraint is repairable and has budget.
_RECOVERY_LOOP = ("correct", "revalidate_corrected", "reevaluate_corrected_critiques", "validate_profiles")
# The document stage, after integration; a document-level recovery round re-runs it.
_DOCUMENT_STAGE = ("integrate", "serialize", "validate_document", "validate_document_profiles")
_LOOPS = {"GROUNDING": ("ground", "expand_grounding_context", "resolve_semantic_gaps"),
          "DIRECT_SYNTHESIS": ("direct_synthesis", "expand_direct_context", "validate"),
          "CRITIC": ("criticise", "expand_critic_context", "correct")}


# How the graph is shown and traced: each technical node's agent and action. The
# topology is not here — describe_execution_graph reads it from the compiled graph.
AGENT_SPECS = (
    AgentSpec("requirement_decomposer", "Requirement Decomposer", AgentType.LLM, "RequirementDecomposerAgent"),
    AgentSpec("ontology_linker", "Ontology Linker", AgentType.HYBRID, "OntologyLinkerAgent"),
    AgentSpec("ontology_target_selector", "Ontology Target Selector", AgentType.HYBRID, "OntologyTargetSelectorAgent"),
    AgentSpec("ontology_context", "Ontology Context", AgentType.DETERMINISTIC, "OntologyContextAgent"),
    AgentSpec("semantic_grounder", "Semantic Grounder", AgentType.LLM, "SemanticGrounderAgent"),
    AgentSpec("constraint_planner", "Constraint Planner", AgentType.HYBRID, "ConstraintPlannerAgent"),
    AgentSpec("core_generator", "Core Generator", AgentType.DETERMINISTIC, "CoreGeneratorAgent"),
    AgentSpec("sparql_generator", "SPARQL Generator", AgentType.DETERMINISTIC, "SparqlGeneratorAgent"),
    AgentSpec("direct_sparql_synthesizer", "Direct SPARQL Synthesizer", AgentType.LLM, "DirectSparqlSynthesizerAgent"),
    AgentSpec("constraint_validator", "Constraint Validator", AgentType.DETERMINISTIC, "ConstraintValidatorAgent"),
    AgentSpec("constraint_critic", "Constraint Critic", AgentType.LLM, "ConstraintCriticAgent"),
    AgentSpec("corrector", "Corrector", AgentType.LLM, "CorrectorAgent"),
    AgentSpec("integrator", "Integrator", AgentType.DETERMINISTIC, "IntegratorAgent"),
    AgentSpec("serializer", "Serializer", AgentType.DETERMINISTIC, "SerializerAgent"),
    AgentSpec("final_document_validator", "Final Document Validator", AgentType.DETERMINISTIC,
              "FinalDocumentValidatorAgent"),
    AgentSpec("hitl_draft_fallback", "HITL Draft Fallback", AgentType.LLM, "HitlDraftFallbackAgent"),
    AgentSpec("review_agent", "Review Agent", AgentType.LLM, "ReviewAgent"),
    AgentSpec("generation_guidance_resolver", "Generation Guidance Resolver", AgentType.LLM,
              "GenerationGuidanceResolverAgent"),
    AgentSpec("document_composer", "Document Composer", AgentType.LLM, "DocumentComposerAgent"),
)
_CALL, _GLOBAL = ExecutionKind.AGENT_CALL, ExecutionKind.GLOBAL_AGENT_CALL
NODE_SPECS = {
    "decompose": NodeSpec("requirement_decomposer", "DECOMPOSE", _GLOBAL),
    _LINKER_NODE: NodeSpec("ontology_linker", "LINK_ONTOLOGY", _CALL),
    _TARGET_SELECTOR_NODE: NodeSpec("ontology_target_selector", "SELECT_ONTOLOGY_TARGET", _CALL),
    "initial_context": NodeSpec("ontology_context", "INITIAL_CONTEXT", _CALL),
    "ground": NodeSpec("semantic_grounder", "GROUND", _CALL),
    "resolve_semantic_gaps": NodeSpec(None, "RESOLVE_SEMANTIC_GAPS", ExecutionKind.SYSTEM),
    "plan": NodeSpec("constraint_planner", "PLAN", _CALL),
    "generate_core": NodeSpec("core_generator", "GENERATE_CORE", _CALL),
    "generate_compiled_sparql": NodeSpec("sparql_generator", "GENERATE_SPARQL", _CALL),
    "direct_synthesis": NodeSpec("direct_sparql_synthesizer", "SYNTHESIZE_FROM_REQUIREMENT", _CALL),
    "validate": NodeSpec("constraint_validator", "VALIDATE", _CALL),
    "criticise": NodeSpec("constraint_critic", "CRITIQUE", _CALL),
    "correct": NodeSpec("corrector", "CORRECT", _CALL),
    "revalidate_corrected": NodeSpec("constraint_validator", "REVALIDATE_CORRECTED", _CALL),
    # By code (a frozen critique re-decided, no model) unless a repair changed the interpretation: then the
    # critic reviews it with a model, and the step says so (SEMANTIC_REREVIEW, an agent call).
    "reevaluate_corrected_critiques": NodeSpec("constraint_critic", "FROZEN_REEVALUATION",
                                               ExecutionKind.DETERMINISTIC_REEVALUATION,
                                               variants=(("SEMANTIC_REREVIEW", ExecutionKind.AGENT_CALL),)),
    "integrate": NodeSpec("integrator", "INTEGRATE", _GLOBAL),
    "serialize": NodeSpec("serializer", "SERIALIZE", _GLOBAL),
    "validate_document": NodeSpec("final_document_validator", "VALIDATE_DOCUMENT", _GLOBAL),
    "fallback_routes": NodeSpec(None, "FALLBACK_ROUTES", ExecutionKind.SYSTEM, visual=False),
    # SHACL-for-SHACL profiles (configurable, validation only) on each approved artifact, on the Text2SHACL
    # Final document profile validation is a system step, without a model.
    "validate_profiles": NodeSpec(None, "VALIDATE_PROFILES", ExecutionKind.SYSTEM),
    "validate_document_profiles": NodeSpec(None, "VALIDATE_DOCUMENT_PROFILES", ExecutionKind.SYSTEM),
    # Outside the normal path: a best-effort draft for human review of a constraint left without any artifact.
    "hitl_draft_fallback": NodeSpec("hitl_draft_fallback", "HITL_DRAFT_FALLBACK", _CALL),
    "finalize": NodeSpec(None, "FINALIZE", ExecutionKind.SYSTEM, visual=False),
    # Not a graph node: the step finalize records when the ReviewAgent presents the run's admitted Reviews (on demand).
    "explain_reviews": NodeSpec("review_agent", "EXPLAIN_REVIEWS", _GLOBAL),
    # Not a graph node: the step the run records before the pipeline starts, when it resolves its one Effective SHACL
    # Generation Guidance (a model call only when the request carries user guidance).
    "resolve_generation_guidance": NodeSpec("generation_guidance_resolver", "RESOLVE_GENERATION_GUIDANCE", _GLOBAL),
    "compose_document": NodeSpec("document_composer", "COMPOSE_DOCUMENT", _GLOBAL),
    **{expand: NodeSpec("ontology_context", "EXPAND_CONTEXT", ExecutionKind.CONTEXT_EXPANSION)
       for _, expand, _ in _LOOPS.values()},
}


@dataclass(frozen=True)
class FullWorkflowConfig:
    """How the system runs; validated before any graph execution. There is no
    integration policy: a valid document always covers every constraint."""

    grounding_context_rounds: int = 2
    direct_context_rounds: int = 1
    critic_context_rounds: int = 1
    # Recovery attempts per constraint after its initial artifact (0: none):
    # every correction spends one. A constraint's route is never exchanged for
    # another: its corrections may spend the whole budget.
    recovery_max_retries: int = 5

    def rounds(self) -> Dict[str, int]:
        return {"GROUNDING": self.grounding_context_rounds,
                "DIRECT_SYNTHESIS": self.direct_context_rounds, "CRITIC": self.critic_context_rounds}

    def validate(self):
        for stage, rounds in self.rounds().items():
            if isinstance(rounds, bool) or not isinstance(rounds, int) or not 0 <= rounds <= MAX_CONTEXT_ROUNDS:
                raise ValueError(f"{stage} context rounds must be an integer from 0 to {MAX_CONTEXT_ROUNDS}")
        retries = self.recovery_max_retries
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("recovery_max_retries must be a non-negative integer")

    def as_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def graph_step_bound(config: FullWorkflowConfig) -> int:
    """The most node executions a run can take: every linear node once; per
    context stage its expansions (an expansion and a re-run each), then the
    final attempt (the expansion visit that grants it, the re-run, the visit
    that ends the loop); the recovery loop (correct, revalidate, re-evaluate,
    profiles) once more per unit of the recovery budget: every turn of it
    spends one unit of every constraint it corrects, so it turns no more than
    the budget; and at most ``budget`` document-level recovery rounds (a Text2SHACL
    document failing a profile through a constraint's own
    shapes), each the recovery loop, the end of the structured routes
    (``fallback_routes``) and the document stage again. No route is exchanged
    for another: there is no second pass."""
    loops = {stage: 2 * rounds + 3 for stage, rounds in config.rounds().items()}
    budget = config.recovery_max_retries
    turns = len(_RECOVERY_LOOP) * budget
    # A document-level recovery round (at most ``budget``): the recovery loop, fallback_routes, the document stage.
    document_round = len(_RECOVERY_LOOP) + turns + 1 + len(_DOCUMENT_STAGE)
    # R1: at most three productive rounds, each initial-context/ground/context-loop/resolver.
    completion = MAX_COMPLETION_ROUNDS * (3 + loops["GROUNDING"])
    return len(_LINEAR) + sum(loops.values()) + turns + budget * document_round + completion


def direct_route_admitted(grounding: Optional[dict], plan: Optional[dict], grounding_input: Optional[dict]) -> bool:
    """The one rule of the direct synthesizer (SYNTHESIZED_FROM_REQUIREMENT): a constraint reaches it
    only when the grounder decided its meaning is not representable as structured IR (DIRECT_SYNTHESIS_REQUIRED)
    and the planner skipped it as such (direct_synthesis_required). A GROUNDED meaning is decided as structured IR:
    no failure of its route — planning, a lowering gap, generation, validation, critique, correction — is a reason to
    reinterpret the requirement from its words, so it never does, whatever records claim a reroute; nor do
    NO_CONSTRAINT, SEMANTIC_GAP or RETRIEVE_MORE_CONTEXT. Direct admission: the raw status is not trusted either — the
    grounding must pass the deterministic Direct admission against its constraint's grounding input
    (``ontology_semantic_grounder.direct_grounding_problem``: a feature outside the IR stated by the constraint's
    own words, the target fixed and the focus its, every term authorized), the planner's own check repeated here so
    that no record kept, restored or altered after planning reaches the direct synthesizer."""
    return ((grounding or {}).get("status") == "DIRECT_SYNTHESIS_REQUIRED" and (plan or {}).get("status") == "SKIPPED"
            and plan.get("skip_reason") == "direct_synthesis_required"
            and direct_grounding_problem(grounding, grounding_input) is None)


# The stops that keep a planned structured route from running at all — infrastructure, never a failure of
# The route's implementation. Only these leave a GROUNDED constraint to the last-resort HITL draft (for
# operational recovery).
ROUTE_INDEPENDENT_STOPS = frozenset({"backend", "runner_failure", "budget_exhausted"})


def structured_route_final(grounding: Optional[dict], plan: Optional[dict], failure: Optional[dict]) -> bool:
    """Whether a constraint's outcome is final on its structured semantic route — a GROUNDED meaning with a
    planned route (Core, compiled or synthesized SPARQL) that ran and obtained no approved artifact: a validation,
    critique or synthesis failure, corrections exhausted (up to the recovery budget, on that route), a compiler
    error. The meaning is decided as structured IR: its route's failure
    is its diagnosis, never a reason to draft it again from the requirement's words (no Direct, no R3, no R4). An
    infrastructure stop (``ROUTE_INDEPENDENT_STOPS``) is not such a failure: the route did not run."""
    if (grounding or {}).get("status") != "GROUNDED" or (plan or {}).get("status") != "PLANNED":
        return False
    return failure is None or failure.get("error_type") not in ROUTE_INDEPENDENT_STOPS


# The agents that implement a planned structured route, and the generation mode each attempts.
_ROUTE_IMPLEMENTERS = {"core_generator": "COMPILED_CORE", "sparql_generator": "COMPILED_SPARQL"}


def _structured_route_failure(state, agent: str, cid: str, error: dict) -> Optional[ConstraintExecutionFailure]:
    """The route diagnosis of a run-stopping error raised while implementing ``cid``'s planned structured route
    : the constraint's failure as a ``ConstraintExecutionFailure`` — its stage, a precise reason, the plan's
    route (``plan_route``: semantic family, selection, route family, deterministic capability) and the generation
    mode the agent attempted. None for any other agent, or an error not about that constraint. A record only: the
    run still stops (system_error), and nothing reads it to choose a route."""
    plan = (_by_id(state, "constraint_plans").get(cid) or {}).get("plan")
    if agent not in _ROUTE_IMPLEMENTERS or error.get("constraint_id") != cid or not plan:
        return None
    stage = _AGENT_STAGES[agent]
    return {"constraint_id": cid, "stage": stage, "kind": "OPERATIONAL",
            "reason_code": execution_failure_reason(stage, "OPERATIONAL", error["type"]),
            "error_type": error["type"], "detail": error.get("message"), "route": plan_route(plan),
            "generation_mode": _ROUTE_IMPLEMENTERS[agent]}


def execution_failure_reason(stage: str, kind: str, error_type: Optional[str] = None) -> str:
    """The controlled reason code of an execution failure."""
    if kind == "OPERATIONAL":
        suffix = _OPERATIONAL_SUFFIXES.get(error_type, "output_invalid")
    else:
        suffix = _KIND_SUFFIXES[kind]
    return f"{_STAGE_PREFIXES[stage]}_{suffix}"


# -- small state helpers -----------------------------------------------------------------------------

def _order(state) -> List[str]:
    return [c["constraint_id"] for c in state.get("constraints") or []]


def _by_id(state, key) -> Dict[str, dict]:
    return {item["constraint_id"]: item for item in state.get(key) or []}


def _stopped(state) -> set:
    return {f["constraint_id"] for f in state.get("constraint_execution_failures") or []}


def _active(state) -> List[str]:
    stopped = _stopped(state)
    return [cid for cid in _order(state) if cid not in stopped]


def _view(state, cid: str) -> dict:
    """The state as one constraint's agent call sees it: every keyed list it holds cut to that constraint."""
    return {**state, **{key: [item for item in state.get(key) or [] if item["constraint_id"] == cid]
                        for key in (*_KEYED, *_IR_FREE_KEYED) if key in state}}


def _merged(current, replaced_ids, new_items, order) -> list:
    """``current`` with the entries of ``replaced_ids`` replaced by ``new_items``,
    in constraint order (never completion or insertion order)."""
    rank = {cid: n for n, cid in enumerate(order)}
    kept = [item for item in current or [] if item["constraint_id"] not in set(replaced_ids)]
    return sorted(kept + list(new_items), key=lambda item: rank.get(item["constraint_id"], len(rank)))


def _retrieving(state, stage) -> List[str]:
    """Active constraints whose latest result in ``stage`` asks for more context."""
    results = _by_id(state, _CONTEXT_RESULTS[stage])
    return [cid for cid in _active(state) if (results.get(cid) or {}).get("status") == "RETRIEVE_MORE_CONTEXT"]


def _fingerprint(request) -> str:
    return json.dumps(retrieval_request_fingerprint(request), sort_keys=True)


def domain_prefixes(graph: Graph, explicit_block: str, registry_namespaces: Mapping[str, str],
                    shape_namespace: str, shape_prefix: str) -> Dict[str, str]:
    """The domain prefixes the document may use: those the request declares in
    ``generation.prefixes`` (first) and those the ontology document declares,
    without the standard and registry vocabularies (the serializer binds those
    itself) and without the shape binding. Nothing is derived from an IRI."""
    explicit = {}
    if explicit_block.strip():
        block = Graph(bind_namespaces="none")
        block.parse(data=explicit_block, format="turtle")
        explicit = {str(p): str(n) for p, n in sorted(block.namespaces())}
    reserved_prefixes = set(STANDARD_PREFIXES) | set(registry_namespaces) | {shape_prefix}
    reserved_namespaces = set(STANDARD_PREFIXES.values()) | set(registry_namespaces.values()) | {shape_namespace}
    chosen: Dict[str, str] = {}
    for prefix, namespace in [*explicit.items(), *sorted((str(p), str(n)) for p, n in graph.namespaces())]:
        if not is_prefix_name(prefix) or prefix in reserved_prefixes or namespace in reserved_namespaces:
            continue
        if prefix in chosen or namespace in chosen.values():
            continue  # the explicit binding (or the first declared one) stays
        chosen[prefix] = namespace
    return dict(sorted(chosen.items()))


class _ConfigurationError(Exception):
    """A configuration the run cannot honor: ``field`` (the run configuration's name for it) and why."""

    def __init__(self, field: str, detail: str):
        super().__init__(f"{field}: {detail}")
        self.field, self.detail = field, detail


def _checked_target(graph: Graph, requested: RequestedTarget):
    """The request's configured target and property, checked against the
    ontology before any model is called (``_ConfigurationError`` otherwise),
    with the property type derived when not given, and the warnings."""
    try:
        warnings = check_configured_target(graph, requested.kind, requested.iri) if requested.iri else []
        property_type, type_source = (check_configured_property(graph, requested.property_iri,
                                                                requested.property_type)
                                      if requested.property_iri else (None, None))
    except TargetConfigurationError as exc:
        raise _ConfigurationError(exc.field, exc.detail)
    return dataclasses.replace(requested, property_type=property_type), type_source, warnings


def _explicit_prefixes(mapping: Mapping[str, str], block: str) -> Dict[str, str]:
    """The request's own prefixes: its mapping, then a Turtle @prefix block (the
    request API's form); a prefix bound twice keeps its first binding."""
    found = dict(mapping or {})
    if block.strip():
        parsed = Graph(bind_namespaces="none")
        parsed.parse(data=block, format="turtle")
        for prefix, namespace in sorted(parsed.namespaces()):
            found.setdefault(str(prefix), str(namespace))
    return found


def _shape_prefix(graph: Graph, explicit: Mapping[str, str], namespace: str):
    """(prefix, how): a prefix already bound to ``namespace`` — by the ontology
    or the request, ranked "shape", then ending in "-sh", then containing
    "shape", then shortest, then alphabetical — else "shape" if free, else
    shape2, shape3... (free: bound neither by the ontology nor the request)."""
    bound = [(str(p), str(n)) for p, n in graph.namespaces() if p] + list(explicit.items())
    candidates = sorted({p for p, n in bound if n == namespace and is_prefix_name(p)},
                        key=lambda p: (p != "shape", not p.endswith("-sh"), "shape" not in p, len(p), p))
    if candidates:
        return candidates[0], "declared_prefix"
    occupied = {p for p, _ in bound}
    if DEFAULT_SHAPE_PREFIX not in occupied:
        return DEFAULT_SHAPE_PREFIX, "default"
    index = 2
    while f"{DEFAULT_SHAPE_PREFIX}{index}" in occupied:
        index += 1
    return f"{DEFAULT_SHAPE_PREFIX}{index}", "default"


class _ModuleConstant:
    """A class attribute that reads this module's constant ``name`` when it is used (not when the class is made), so
    full's topology is always the module's own tables; a variant overrides the attribute with its own value."""

    def __init__(self, name: str):
        self.name = name

    def __get__(self, instance, owner=None):
        return globals()[self.name]


class FullWorkflow(TranslationWorkflow, CombinedBatchCapable):
    """Requirement -> constraints -> grounded meanings -> artifacts -> one checked
    SHACL document, orchestrated by LangGraph.

    ``models`` maps a role of ``MODEL_ROLES`` (or ``"default"``) to a chat model;
    ``model_settings`` maps every role to its effective inference settings
    (``text2shacl.config.ModelSettings``), from which each run builds the
    models explicitly; with neither, each run builds them from the request's
    inference options. ``ontology_linker_runner_factory`` and
    ``ontology_target_selector_runner_factory``: per run, (the request, the run
    id, its models) -> that run's linking / target selection runner, built
    lazily on the run's first linking / selection; by default the Ontology
    Linker's (``ontology_linker`` defaults) and the Target Selector's."""

    name = "full"
    # What a registered variant of this workflow may install instead (``text2shacl.workflows.ablations``,
    # ``text2shacl.workflows.few_shot``): its title, its graph (the linear nodes, in order — a context stage loops
    # only when its stage node is one of them), how its nodes and agents are shown, the interaction modes it supports
    # and whether a run configuration may give it demonstrations. Full's are the module constants, read when used.
    label = "Text2SHACL full workflow"
    linear_nodes = _ModuleConstant("_LINEAR")
    node_specs = _ModuleConstant("NODE_SPECS")
    agent_specs = _ModuleConstant("AGENT_SPECS")
    interaction_modes = INTERACTION_MODES
    accepts_demonstrations = False
    # Whether a constraint the normal path left without a usable artifact gets the HITL draft fallback (R3/R4).
    drafts_enabled = True
    # The agent errors that stop one constraint rather than the run.
    local_errors = _ModuleConstant("CONSTRAINT_LOCAL_ERRORS")

    def __init__(self, config: Optional[FullWorkflowConfig] = None, *,
                 models: Optional[Mapping[str, Any]] = None, registry: Optional[ConstraintRegistry] = None,
                 run_id_factory: Optional[Callable[[], str]] = None, trace_config: Optional[TraceConfig] = None,
                 model_settings: Optional[Mapping[str, Any]] = None,
                 on_demand_settings: Optional[Mapping[str, Any]] = None,
                 validation_profiles: Sequence[ShaclProfile] = (),
                 ontology_linker_runner_factory: Optional[LinkerRunnerFactory] = None,
                 ontology_target_selector_runner_factory: Optional[TargetSelectorRunnerFactory] = None,
                 context_consumers: bool = True, context_evidence: bool = True,
                 budgets: Optional[BudgetLimits] = None, interaction_mode: str = AUTOMATIC,
                 defer_composition: bool = False, default_guidance_file=None,
                 review_sensitivity: float = DEFAULT_REVIEW_SENSITIVITY,
                 review_presentation: str = "TEMPLATE_FIRST", resources: Any = None):
        if interaction_mode not in INTERACTION_MODES:
            raise ValueError(f"interaction_mode must be one of {', '.join(INTERACTION_MODES)}, not {interaction_mode!r}")
        if interaction_mode not in self.interaction_modes:
            raise ValueError(f"the {self.name} workflow supports interaction_mode "
                             f"{', '.join(self.interaction_modes)} only, not {interaction_mode!r}")
        self.interaction_mode = interaction_mode
        # how much admissible semantic uncertainty a run keeps as an
        # internal Assumption instead of a Review. Independent of the interaction mode.
        self.review_sensitivity = validate_review_sensitivity(review_sensitivity)
        # How admitted Reviews are worded: TEMPLATE_FIRST (the default: a template where it says everything, the
        # ReviewAgent for the rest) or MODEL (the ReviewAgent for every Review, as before; for evaluation and tests).
        if review_presentation not in ("TEMPLATE_FIRST", "MODEL"):
            raise ValueError(f"review_presentation must be TEMPLATE_FIRST or MODEL, not {review_presentation!r}")
        self.review_presentation = review_presentation
        self.config = config or FullWorkflowConfig()
        # Whether the agents after the Linker may consult Ontology Context on demand, and whether it records evidence.
        self.context_consumers, self.context_evidence = context_consumers, context_evidence
        self.budgets = budgets if budgets is not None else BudgetLimits()
        self.config.validate()
        self.models = dict(models) if models is not None else None
        # An execution's injected resources (text2shacl.runtime.execution.ExecutionResources);
        # None (Python/CLI): every resource resolved as before. Only the attempt limiter is read here (the models it
        # builds); the store and the Linker's embedder reach the Linker through its factory (from_run_config).
        self.resources = resources
        embedder = getattr(resources, "linker_embedder", None)
        spec = getattr(embedder, "spec", None)
        self.linker_embedding_space = spec.space_key() if spec is not None else None
        if model_settings is not None and set(model_settings) != set(MODEL_ROLES):
            raise ValueError(f"model_settings must name exactly the roles {', '.join(MODEL_ROLES)}")
        self.model_settings = dict(model_settings) if model_settings is not None else None
        if getattr(resources, "attempt_limiter", None) is not None and models is None and model_settings is None:
            # Never ignored: the request-options models (no run configuration) are not built through the limiter.
            raise ValueError("an attempt limiter needs a run configuration's model settings (or models already "
                             "built with it); this system would build models that bypass it")
        # A run configuration's on-demand roles (the ReviewAgent's), resolved like the others, built only when used.
        self.on_demand_settings = dict(on_demand_settings or {})
        # Effective SHACL-for-SHACL profiles; none means the internal invariants alone.
        self.validation_profiles = tuple(validation_profiles)
        # the Default SHACL Generation Guidance file (None: Text2SHACL's packaged one,
        # ``generation_guidance.DEFAULT_GUIDANCE_FILE``) and whether the document composition is the caller's (a
        # combined batch composes its one document, like its deferred merge).
        self.default_guidance_file = default_guidance_file
        self.defer_composition = defer_composition
        self.registry = registry or default_constraint_registry()
        self._run_id_factory = run_id_factory or (lambda: str(uuid.uuid4()))
        self.ontology_linker_runner_factory = ontology_linker_runner_factory or _linker_factory()
        self.ontology_target_selector_runner_factory = (ontology_target_selector_runner_factory
                                                        or target_selection_runner_factory)
        self.model_roles = MODEL_ROLES
        self.recursion_limit = graph_step_bound(self.config) + 2
        self._graph = self._build_graph().compile()
        # The same graph entered at the recovery loop (``recover_document``), and at the Target Selector
        # (``resume_with_interaction``), compiled when first needed.
        self._resume_graph = None
        self._interaction_graph = {}
        self._rejections = 0
        # Run id -> the interactions whose answer this system has started working on. No store: it spares a run the same
        # work twice from a state held here, and says nothing of a copy elsewhere or of another system's.
        self._consumed_interactions: Dict[str, set] = {}
        # Operational, never semantic: OFF (the default) writes nothing.
        self.trace_config = trace_config or TraceConfig()
        self._description = None

    @classmethod
    def from_run_config(cls, run_config, *, models: Optional[Mapping[str, Any]] = None,
                        registry: Optional[ConstraintRegistry] = None,
                        run_id_factory: Optional[Callable[[], str]] = None,
                        trace_config: Optional[TraceConfig] = None,
                        defer_composition: bool = False,
                        ontology_linker_embeddings: Any = None, resources: Any = None) -> "FullWorkflow":
        """The system a run configuration v1 describes: its system section,
        each agent's model resolved from its inference section (``models``
        replaces them, for tests), and the Ontology Linker of its
        ontology_linker section (its semantic channel's embeddings client
        built here, ``ontology_linker_embeddings`` replacing it; every per-run
        resource built later, lazily). ``resources`` (an ``ExecutionResources``): the execution's attempt limiter,
        Linker embedder and
        ontology store binding. What this system cannot honor is
        refused (``RunConfigError``), never ignored."""
        if resources is not None and resources.linker_embedder is not None and ontology_linker_embeddings is not None:
            raise ValueError("give the Linker's embedder once: ontology_linker_embeddings or resources.linker_embedder")
        system = run_config.system
        cls._check_run_config(system)
        rounds = system.context_rounds
        config = FullWorkflowConfig(
            grounding_context_rounds=rounds.grounding,
            direct_context_rounds=rounds.direct, critic_context_rounds=rounds.critic,
            recovery_max_retries=system.recovery_max_retries)
        validation = run_config.validation
        profiles = effective_profiles(validation.generic_shacl_for_shacl,
                                      [(p.path, p.content, p.sha256) for p in validation.custom_shacl_for_shacl])
        return cls(config, models=models, registry=registry, run_id_factory=run_id_factory, trace_config=trace_config,
                   model_settings=None if models is not None else dict(run_config.agent_models),
                   on_demand_settings=None if models is not None else dict(run_config.on_demand_models),
                   validation_profiles=profiles,
                   ontology_linker_runner_factory=_linker_factory(run_config.ontology_linker,
                                                                  ontology_linker_embeddings, resources=resources),
                   context_consumers=run_config.ontology_context.enabled,
                   context_evidence=run_config.ontology_context.record_evidence, budgets=run_config.budgets,
                   interaction_mode=system.interaction_mode, defer_composition=defer_composition,
                   review_sensitivity=system.review_sensitivity, resources=resources)

    @classmethod
    def _check_run_config(cls, system) -> None:
        """What this workflow refuses in a run configuration's system section, before anything is built: an
        interaction mode it does not support, and demonstrations unless it uses them (``RunConfigError``)."""
        from text2shacl.config import RunConfigError
        if system.interaction_mode not in cls.interaction_modes:
            raise RunConfigError("system.interaction_mode", f"the {cls.name} workflow supports "
                                                            f"{', '.join(cls.interaction_modes)} only, not "
                                                            f"{system.interaction_mode!r}")
        if getattr(system, "demonstrations", None) is not None and not cls.accepts_demonstrations:
            raise RunConfigError("system.demonstrations", f"the {cls.name} workflow uses no demonstrations: "
                                                          f"only few_shot does")

    def describe_execution_graph(self) -> dict:
        """The conceptual agent graph, derived from the compiled workflow itself
        (its nodes and edges, conditional ones included) and the ``NODE_SPECS`` of
        the nodes it installs."""
        if self._description is None:
            drawable = self._graph.get_graph()
            installed = {n: spec for n, spec in self.node_specs.items() if n in drawable.nodes}
            self._description = describe_graph(
                self.name, self.label, list(drawable.nodes),
                [(edge.source, edge.target, bool(edge.conditional)) for edge in drawable.edges],
                installed, self.agent_specs)
        return self._description

    # -- the public operation ------------------------------------------------------------------------

    def preflight(self, request: GenerationRequest) -> None:
        """What ``generate`` would refuse before any model: the ontology, the
        prefixes and naming, a configured target and property against the
        ontology (``_prepare``). Raises InvalidRequest."""
        try:
            self._prepare(request)
        except _ConfigurationError as exc:
            raise InvalidRequest(exc.field, exc.detail)

    def generate(self, request: GenerationRequest, *, control=None) -> GenerationResult:
        """The run's result. A run that suspended has none: ``RunSuspended``, with its state. ``control``
        (``text2shacl.runtime.run_control.RunControl``, optional) is asked before every node: a pause or cancel
        request, or a budget refusal inside a node, raises ``RunInterrupted`` with the checkpoint to resume from."""
        result, state = self.generate_with_state(request, control=control)
        if result is None:
            raise RunSuspended(state)
        return result

    def generate_with_state(self, request: GenerationRequest, *, control=None):
        """``generate``, and the run's final state (None when the run never
        started): what ``recover_document`` resumes from. A run that suspended:
        (None, its state), no verdict (``execution_phase``). Internal to Text2SHACL's
        own orchestration (a combined batch), never part of a public result."""
        run_id = self._run_id_factory()
        return self._traced(request, run_id, self.trace_config,
                            lambda recorder: self._generate(request, run_id, recorder, control))

    def _traced(self, request, run_id, trace_config, run, segment: str = "initial"):
        recorder = self._recorder(run_id, request, trace_config, segment) if trace_config.enabled else None
        try:
            # One run, one scope of exactly reusable deterministic results (``text2shacl.runtime.exact_reuse``): within it
            # a SPARQL inspection of the same exact text is computed once. It decides nothing and holds no model result.
            with exact_reuse.run_scope():
                result, final = run(recorder)
        except RunInterrupted as exc:  # a safe-point stop (pause, cancel, budget): not a failure of the run
            if recorder is not None:
                recorder.finish("interrupted", {"reason": exc.reason,
                                                "entry_node": (exc.checkpoint or {}).get("entry_node")})
                recorder.persist()
            raise
        except BaseException as exc:
            if recorder is not None:  # the steps until the failure stay readable; the exception is not hidden
                recorder.finish("exception", {"type": type(exc).__name__, "message": str(exc)})
                recorder.persist()
            raise
        if result is None:  # suspended: no result to report the trace in, and nothing failed
            if recorder is not None:
                recorder.finish("suspended")
                recorder.persist()
            return result, final
        if recorder is not None:
            error = result.details.get("system_error")
            recorder.finish("system_error" if error else "completed", error)
            recorder.persist()
            result.details["trace"] = recorder.metadata()
        return result, final

    def recover_document(self, state, findings: Mapping[str, List[dict]], graph: Graph, scope: str,
                         trace_config: Optional[TraceConfig] = None, *, control=None,
                         segment: str = "document-recovery"):
        """A document-level recovery round decided by the caller (a combined
        batch: its integrated document failed through shapes of this
        run's constraints). ``findings``: constraint id -> the violations it
        owns (``text2shacl.shacl.profiles`` results, on ``graph``). Their validation
        records receive them, and the run resumes at the recovery loop with the
        budget each constraint has left: corrections, full
        revalidation, the profiles, a new Text2SHACL document. Returns (result,
        state), or None when no constraint concerned can be recovered (no
        budget, nothing repairable): the caller's failure is then terminal.
        A state holding a field this system's state does not declare is
        incompatible (``IncompatibleRunState``): it is refused, never
        resumed as if current nor rebuilt. A suspended run is not recovered.
        ``segment``: this round's label for the trace observer, unique per round of the run: the caller's
        round trace directory label (a combined batch: ``recovery-<round>``)."""
        foreign = sorted(set(state) - set(FullWorkflowState.__annotations__))
        if foreign:
            raise IncompatibleRunState(f"the run state holds fields this system does not know: {', '.join(foreign)}")
        if execution_phase(state) == SUSPENDED:
            raise InteractionRefused("run_suspended", "state", "a suspended run waits for a person")
        validations, roots = _by_id(state, "constraint_validations"), state["integration_result"]["report"]["shape_iris"]
        cids = sorted(cid for cid in findings if cid in validations and cid in roots)
        marked = [with_profile_report(validations[cid], profile_report(
            graph, roots[cid], self.validation_profiles, scope, results=list(findings[cid]),
            implementation=validations[cid].get("implementation") or "SPARQL")) for cid in cids]
        resumed = {**state, "constraint_validations": _merged(state.get("constraint_validations"), cids, marked,
                                                              _order(state)),
                   "document_recovery": None, "generation_result": None}
        if not cids or len(cids) != len(findings) or not self._recoverable(resumed, cids):
            return None
        if self._resume_graph is None:
            self._resume_graph = self._build_graph(entry=_RECOVERY_LOOP[0]).compile()
        request = state["request"]

        def run(recorder):
            # The same run: it goes on from what it has consumed.
            meter = self._meter(state["run_id"], recorder, state.get("budget_usage"), state.get("model_call_log"),
                                state.get("model_call_refusals"))
            agents = self._agents(request, recorder, state["run_id"], meter)
            final = self._resume_graph.invoke(resumed, {"recursion_limit": self.recursion_limit, "configurable": {
                "agents": agents, "recorder": recorder, "budget": meter, "control": control}})
            return final["generation_result"], final

        return self._traced(request, state["run_id"], trace_config or self.trace_config, run, segment)

    def resume_with_interaction(self, state, response, trace_config: Optional[TraceConfig] = None, *, control=None):
        """A person's answer to the run ``state`` is suspended on, and the run going on: (result, state) like
        ``generate_with_state``, so (None, state) when it suspends again. ``state``: what ``generate_with_state`` or
        ``RunSuspended`` gave, in this process (the state holds the ontology graph); a system of the same configuration.
        Refused (``InteractionRefused``) before anything changes, and before any model or budget is touched; ``state``
        itself is never changed, and stays good for another answer. Once the work starts the answer is consumed, whatever
        comes of it: ``state`` is spent, and this system refuses it (``interaction_consumed``). A fatal exception is then
        the end of the run, as for ``generate`` (no state to go on from): it carries ``budget_usage``, the latest usage,
        and ``consumed_interaction``, what it spent. Trace files go to their own directory when ``trace_config`` names
        one: a run's first trace stays as it was."""
        trace_config = trace_config or self.trace_config
        try:
            answered, update = self._accepted(state, response)
        except InteractionRefused as exc:
            self._trace_rejection(state, trace_config, exc)
            raise
        request = state["pending_interaction"]["request"]

        def run(recorder):
            if recorder is not None:
                recorder.interaction_event(interaction_trace_event(
                    "interaction_answered", request, action=answered["action"], option_id=response["option_id"]))
            meter = self._meter(state["run_id"], recorder, state.get("budget_usage"), state.get("model_call_log"),
                                state.get("model_call_refusals"))
            agents = self._agents(state["request"], recorder, state["run_id"], meter)
            entry = _TARGET_SELECTOR_NODE if request["request_type"] == "choose_target" else _resume_entry(request, answered)
            if entry not in self._interaction_graph:
                self._interaction_graph[entry] = self._build_graph(entry=entry).compile()
            # Up to here nothing has been spent, and ``state`` can still be answered.
            self._consumed_interactions.setdefault(state["run_id"], set()).add(answered["interaction_id"])
            if recorder is not None:
                recorder.interaction_event(interaction_trace_event("interaction_resumed", request,
                                                                   action=answered["action"]))
            # The answer as a decision on the record — what it superseded, and every record of its constraint
            # it made stale (dropped, for its owner to decide again; never reused). Observational: the update is as before.
            resumed = {**state, **update}
            trace = _Trace(resumed)
            trace.add("resume_with_interaction", None, [answered["constraint_id"]], None, answered["action"], None, None,
                      provenance=trace_capture.decision_resume(
                          {**answered, "request_type": request["request_type"]}, state, resumed,
                          (*_PIPELINE_RECORDS, *_CONSTRAINT_HISTORIES)))
            resumed["execution_trace"] = trace.events
            progress.node_finished("resume_with_interaction", state, resumed)  # observes only
            try:
                final = self._interaction_graph[entry].invoke(resumed, {
                    "recursion_limit": self.recursion_limit,
                    "configurable": {"agents": agents, "recorder": recorder, "budget": meter, "control": control}})
            except BaseException as exc:
                exc.budget_usage = meter.snapshot()  # outside any node too: the meter is always the latest
                exc.consumed_interaction = {"run_id": state["run_id"], "interaction_id": answered["interaction_id"],
                                            "constraint_id": answered["constraint_id"], "action": answered["action"]}
                raise
            return (None if execution_phase(final) == SUSPENDED else final["generation_result"]), final

        label = f"interaction-{request['interaction_id'].rsplit(':', 1)[1]}"
        return self._traced(state["request"], state["run_id"], self._trace_of_interaction(trace_config, label), run,
                            label)

    def resume_interrupted(self, checkpoint, *, control=None, trace_config: Optional[TraceConfig] = None):
        """A run interrupted at a safe point (``RunInterrupted.checkpoint``: ``entry_node`` and the ``state`` at that
        node's boundary, with the latest consumption) going on from that node: (result, state) like
        ``generate_with_state`` — (None, state) when it suspends on a person. The interrupted node runs again (its
        calls before the stop stay in the call log and budget: nothing consumed is forgotten). Refused before anything
        runs when the state holds fields this system does not know, waits for a person (an interaction is resumed
        with its answer, never here), or names no node of this graph."""
        state, entry = checkpoint.get("state"), checkpoint.get("entry_node")
        if not isinstance(state, Mapping) or state.get("request") is None:
            raise IncompatibleRunState("the checkpoint holds no run state")
        foreign = sorted(set(state) - set(FullWorkflowState.__annotations__))
        if foreign:
            raise IncompatibleRunState(f"the run state holds fields this system does not know: {', '.join(foreign)}")
        if execution_phase(state) == SUSPENDED:
            raise InteractionRefused("run_suspended", "state", "a suspended run waits for a person's answer")
        if entry not in self._graph.get_graph().nodes or entry in ("__start__", "__end__"):
            raise IncompatibleRunState(f"the checkpoint's entry node is not a node of this workflow: {entry!r}")
        if entry not in self._interaction_graph:
            self._interaction_graph[entry] = self._build_graph(entry=entry).compile()

        def run(recorder):
            meter = self._meter(state["run_id"], recorder, state.get("budget_usage"), state.get("model_call_log"),
                                state.get("model_call_refusals"))
            agents = self._agents(state["request"], recorder, state["run_id"], meter)
            try:
                final = self._interaction_graph[entry].invoke(dict(state), {
                    "recursion_limit": self.recursion_limit,
                    "configurable": {"agents": agents, "recorder": recorder, "budget": meter, "control": control}})
            except BaseException as exc:
                exc.budget_usage = meter.snapshot()
                raise
            return (None if execution_phase(final) == SUSPENDED else final["generation_result"]), final

        label = self._fresh_label(trace_config or self.trace_config,
                                  f"resume-{entry}-{len(state.get('model_call_log') or [])}")
        return self._traced(state["request"], state["run_id"],
                            self._trace_of_interaction(trace_config or self.trace_config, label), run, label)

    def _accepted(self, state, response) -> tuple:
        """(the decision, the update it makes) of an answer to ``state``, or ``InteractionRefused``. Reads only: the
        response's shape, its interaction, action and option (``resolve_interaction``), the run's phase and mode, then the
        current records (``_target_choice``). Nothing is committed until all of it holds."""
        foreign = sorted(set(state) - set(FullWorkflowState.__annotations__))
        if foreign:
            raise IncompatibleRunState(f"the run state holds fields this system does not know: {', '.join(foreign)}")
        decision, closing = resolve_interaction(state, response)
        if execution_phase(state) != SUSPENDED:
            raise InteractionRefused("no_pending_interaction", "state", "the run is not suspended")
        if self.interaction_mode != HITL or state.get("interaction_mode") != HITL:
            raise InteractionRefused("interaction_mode_mismatch", "interaction_mode",
                                     "both the run and this system must be hitl")
        if float(state.get("review_sensitivity", DEFAULT_REVIEW_SENSITIVITY)) != self.review_sensitivity:
            raise InteractionRefused("review_sensitivity_mismatch", "review_sensitivity",
                                     "the run and this system must use the same review_sensitivity")
        if decision["interaction_id"] in self._consumed_interactions.get(state.get("run_id"), ()):
            raise InteractionRefused("interaction_consumed", "state", "this state's answer has already started: the state "
                                                                      "is spent, and its work is not repeated")
        if decision["request_type"] == "choose_target":
            applied = self._target_choice(state, decision)
        elif decision["request_type"] == "confirm_review":
            applied = self._review_answer(state, decision)
        else:
            applied = self._semantic_answer(state, decision)
        return decision, {**applied, **closing}

    def _target_choice(self, state, decision) -> dict:
        """What the decision does to the constraint's records, if they still support it. ``select``: the Target Selector's
        next revision replaces the selection (the earlier one kept in ``target_selection_history``), and what rested on
        it is dropped. ``decline``: nothing, and the constraint goes on with no target, as in ``automatic``."""
        cid, request = decision["constraint_id"], pending_interaction(state)["request"]
        linking, selection = _by_id(state, "ontology_linking_results").get(cid), \
            _by_id(state, "ontology_target_selections").get(cid)
        constraint = _by_id(state, "constraints").get(cid)
        decided = (selection or {}).get("selection") or {}
        if linking is None or constraint is None or cid in _stopped(state) or decided.get("target") is not None \
                or decided.get("none_reason") != request["reason_code"]:
            raise InteractionRefused("stale_interaction", "state", f"{cid}'s records no longer support this interaction")
        if decision["action"] == "decline":
            return {}
        if decision["action"] == "provide" or isinstance(decision.get("ref"), dict):
            try:
                answer = decision.get("supplied", {}).get("term")
                if answer:
                    if answer["role"] != "class":
                        raise ValueError("a target term must have role class")
                    answer = _canonical_term(state, answer)
                    _, explicit = admit_human_term(linking, scope_text=constraint["text"], graph=state["ontology_graph"],
                        iri=answer["iri"], role="class", phrase=constraint["text"], external=answer.get("external", False),
                        shape_namespace=generation_options(state["request"].options).get("shape_namespace"))
                    iri = answer["iri"]
                else:
                    iri = decision["ref"]["target"]["uri"]
                    preview, strategy, _, _ = assumed_target_selection(linking, scope_text=constraint["text"],
                                                                         graph=state["ontology_graph"],
                                                                         **_scope_evidence(state, constraint))
                    if strategy != "T2" or preview.selection["target"] != decision["ref"]["target"]:
                        raise InteractionRefused("stale_interaction", "state", "the offered domain target changed")
                    explicit = None
                revised = constraint_target_selection(cid, supplied_target_selection(linking, previous=decided, iri=iri,
                                                                                     interaction_id=decision["interaction_id"]))
            except ValueError as exc:
                raise InteractionRefused("invalid_response", "supplied", str(exc)) from exc
            update = _invalidated(state, [cid], _PIPELINE_RECORDS.index("ontology_target_selection_errors"))
            update["ontology_target_selections"] = _merged(state["ontology_target_selections"], [cid], [revised], _order(state))
            clarification = {"clarification_id": clarification_id(interaction_id=decision["interaction_id"]),
                "origin": "HITL", "constraint_id": cid, "kind": "TERM", "selector": {"phrase": constraint["text"]},
                "answer": answer or {"iri": iri, "role": "class"}}
            update["semantic_clarifications"] = [*(state.get("semantic_clarifications") or []), clarification]
            update["used_clarification_ids"] = [*(state.get("used_clarification_ids") or []), clarification["clarification_id"]]
            if explicit:
                update["explicit_terms"] = {**(state.get("explicit_terms") or {}), cid: [explicit]}
            return update
        if isinstance(decision.get("ref"), str) and decision["ref"].startswith("L:R."):
            # A requirement-owned link stands for this constraint only while it inherits that scope and the link is the
            # requirement's active one. Whether it can be a target is the Target Selector's (its candidates), below.
            try:
                applies = scope_link_applies(constraint, state.get("requirement_linking_results") or (), decision["ref"])
            except LinkingResultError:
                applies = False
            if not applies:
                raise InteractionRefused("stale_interaction", "state", f"{decision['ref']} is not an active scope link "
                                                                       f"of {cid}'s requirement that {cid} inherits")
        try:
            evidence = _scope_evidence(state, constraint)
            revised = constraint_target_selection(cid, human_target_selection(
                linking, scope_text=constraint["text"], previous=decided, link_id=decision["ref"],
                interaction_id=decision["interaction_id"], **evidence))
            validate_constraint_target_selection(revised, linking_result=linking, scope_links=evidence["scope_links"])
        except (TargetSelectorInputError, TargetSelectionRecordError) as exc:
            raise InteractionRefused("stale_interaction", "state", f"{cid}: the option no longer holds: {exc.field}") from exc
        replaced = {"constraint_id": cid, "interaction_id": decision["interaction_id"],
                    "replaced_by": revised["decision"]["decision_id"], "selection": selection}
        return {"ontology_target_selections": _merged(state["ontology_target_selections"], [cid], [revised], _order(state)),
                "target_selection_history": [*(state.get("target_selection_history") or []), replaced],
                **_invalidated(state, [cid], _PIPELINE_RECORDS.index("ontology_target_selection_errors"))}

    @staticmethod
    def _fresh_label(trace_config: TraceConfig, label: str) -> str:
        """``label``, or ``label-<n>`` (n = 2, 3, ...) when a trace directory of that name already exists: a
        resumption from the same node and call count as an earlier one (paused again before its entry node) keeps a
        trace directory and observer segment of its own instead of overwriting the earlier one's."""
        if not trace_config.enabled or not trace_config.run_directory:
            return label
        fresh, n = label, 1
        while os.path.exists(os.path.join(trace_config.run_directory, fresh)):
            n += 1
            fresh = f"{label}-{n}"
        return fresh

    def _trace_of_interaction(self, trace_config: TraceConfig, name: str) -> TraceConfig:
        """The trace of what follows a suspension. A fixed run directory gets a subdirectory: its files stay."""
        if not trace_config.enabled or not trace_config.run_directory:
            return trace_config
        return dataclasses.replace(trace_config, run_directory=os.path.join(trace_config.run_directory, name))

    def _trace_rejection(self, state, trace_config: TraceConfig, refused: InteractionRefused) -> None:
        """A refused answer, in a trace of its own: its code, and what the run asks. Never what the response said, and
        never in the way of the refusal: the trace only observes."""
        if not trace_config.enabled or not isinstance(state, Mapping) or state.get("request") is None:
            return
        try:
            self._rejections += 1
            recorder = self._recorder(state.get("run_id") or "unknown", state["request"], self._trace_of_interaction(
                trace_config, f"rejected-{self._rejections}"))
            try:
                pending = pending_interaction(state)
            except InteractionRefused:
                pending = None
            recorder.interaction_event(interaction_trace_event("interaction_rejected", (pending or {}).get("request"),
                                                               code=refused.code))
            recorder.finish("interaction_rejected")
            recorder.persist()
        except Exception as exc:
            logger.warn(f"[trace] a refused answer could not be traced: {type(exc).__name__}: {exc}")

    def document_roots(self, state) -> Mapping[str, str]:
        """Constraint id -> its root shape IRI in the run's integrated document."""
        report = ((state or {}).get("integration_result") or {}).get("report") or {}
        return dict(report.get("shape_iris") or {})

    def document_contributions(self, state):
        """For a combined batch, whose items leave the composition to it (``defer_composition``):
        (the run's composition guidance as ``CompositionGuidance``: its text and the user's original COMPOSITION
        instructions, or None for a state from before it; one dict per included contribution of
        the run's document, in its order: ``constraint_id``, ``root``, ``owned``, ``graph`` (as in the document,
        standardized apart), ``status``, ``review_reasons``, ``generation_mode``) — """
        items = _readable_contributions(state)
        compose(items)
        contributions = [{"constraint_id": item["constraint_id"], "root": item["artifact"]["root_shape_iri"],
                          "owned": frozenset(owned_iris(item["artifact"])),
                          "graph": standardize_apart(item["artifact"], item["constraint_id"]), "status": item["status"],
                          "review_reasons": list(item["review_reasons"]), "generation_mode": item.get("generation_mode")}
                         for item in items if item["included"]]
        return guidance.composition_input(state), contributions

    def compose_combined(self, contributions, composition: guidance.CompositionGuidance, shape_namespace: str,
                         turtle: str, request: GenerationRequest, run_id: str, profiles=()):
        """A combined batch's one document, composed by this system's Document Composer:
        (the accepted Composition or None, the composer's record with its own ``model_call_log``). Its calls go through
        a budget of their own for ``run_id``, with the run budget's limits, never an item's budget. ``profiles``: the
        batch's effective SHACL-for-SHACL profiles, part of the composition's acceptance."""
        meter = self._meter(run_id, None)

        def model():
            built = self._model(DOCUMENT_COMPOSER_ROLE, request)
            return BudgetedModel(built, meter, _MODEL_COMPONENTS[DOCUMENT_COMPOSER_ROLE], DOCUMENT_COMPOSER_ROLE) \
                if built is not None else None
        with call_provenance.orchestration(node="compose_document"):
            union = Graph()
            for contribution in contributions:
                union += contribution.graph
            composed, record = DocumentComposerAgent(model).compose(
                contributions, composition.text, shape_namespace, turtle,
                user_instructions=composition.user_instructions, accept=profiles_acceptance(union, profiles),
                ontology=_documentation_ontology(request))
        record["model_call_log"] = meter.call_log()
        return composed, record

    def shape_namespace(self, state) -> Optional[str]:
        """The namespace the run named its shapes in (explicit or derived from the ontology)."""
        request = (state or {}).get("request")
        return generation_options(request.options).get("shape_namespace") if request is not None else None

    def _recorder(self, run_id: str, request: GenerationRequest, trace_config: TraceConfig,
                  segment: Optional[str] = None) -> TraceRecorder:
        """A run's recorder. ``segment``: the part of the run it traces (``initial``, a resumption's label); only a
        segment of the run itself (never a refused answer's trace) carries the execution's trace observer."""
        ontology, files = ontology_input(request.ontology, request.ontology_filename, trace_config)
        observer = getattr(self.resources, "trace_observer", None) if segment is not None else None
        return TraceRecorder(
            trace_config, system_id=self.name, graph=self.describe_execution_graph(), node_specs=self.node_specs,
            run_id=run_id, configuration=self.config.as_dict(), counting_models=True, input_files=files,
            **({"observer": observer, "segment": segment} if observer is not None else {}),
            run_input={"requirement": request.constraint, "constraint_number": request.constraint_number,
                       "constraint_title": request.constraint_title, "domain_context": request.domain_context,
                       "ontology": ontology, **_supplementary_input(request, trace_config)})

    def _generate(self, request: GenerationRequest, run_id: str, recorder: Optional[TraceRecorder], control=None):
        self._consumed_interactions.pop(run_id, None)  # a new run under a fixed id owes nothing to the last one
        try:
            effective, prefixes, graph = self._prepare(request)
            meter = self._meter(run_id, recorder)
            agents = self._agents(effective, recorder, run_id, meter)
            default_guidance = guidance.load_default_guidance(self.default_guidance_file)
        except guidance.GuidanceConfigurationError as exc:
            error = {"node": "configure", "agent": None, "type": "invalid_configuration",
                     "message": f"shacl_generation_guidance: {exc}", "constraint_id": None}
            logger.warn(f"[system] {run_id}: invalid configuration: {exc}")
            if recorder is not None:
                recorder.add_step("configure", outcome="system_error", error_type="invalid_configuration",
                                  error_message=error["message"], error_scope="RUN", local=False,
                                  capture=lambda: {"output": {"system_error": error}})
            return self._result({"run_id": run_id, "system_error": error, "execution_trace": []}), None
        except _ConfigurationError as exc:
            error = {"node": "configure", "agent": None, "type": "invalid_configuration", "message": str(exc),
                     "constraint_id": None}
            logger.warn(f"[system] {run_id}: invalid configuration: {exc}")
            if recorder is not None:
                recorder.add_step("configure", outcome="system_error", error_type="invalid_configuration",
                                  error_message=str(exc), error_scope="RUN", local=False,
                                  capture=lambda: {"output": {"system_error": error}})
            return self._result({"run_id": run_id, "system_error": error, "execution_trace": []}), None
        record, error = self._resolve_guidance(effective, default_guidance, agents, recorder)
        if error is not None:
            return self._result({"run_id": run_id, "request": effective, "system_error": error, "execution_trace": [],
                                 "model_call_log": [dict(c) for c in meter.calls],
                                 "model_call_refusals": [dict(c) for c in meter.refusals],
                                 "budget_usage": meter.snapshot()}), None
        state: FullWorkflowState = {
            "request": effective, "run_id": run_id, "execution_trace": [], "domain_prefixes": prefixes,
            # the run's one Effective SHACL Generation Guidance, resolved above.
            guidance.STATE_KEY: record,
            # The run's ontology resources, owned by the run (never by an agent): the graph the preparation parsed
            # (the shared parse's private copy, ``shared_ontology_graph``) and its class/property catalog.
            "ontology_graph": graph, "ontology_terms": ontology_entities(graph),
            "constraint_execution_failures": [], "context_rounds": {s: {} for s in CONTEXT_STAGES},
            "context_request_fingerprints": {s: {} for s in CONTEXT_STAGES},
            "context_final_attempts": {s: [] for s in CONTEXT_STAGES}, "route_history": [], "system_error": None,
            "recovery_attempts": [], "document_recovery_rounds": 0, "budget_usage": meter.snapshot(),
            "semantic_clarifications": [{"clarification_id": clarification_id(n), "origin": "REQUEST",
                "constraint_id": c.constraint_id, "kind": c.kind, "selector": dict(c.selector), "answer": dict(c.answer)}
                for n, c in enumerate(effective.semantic_clarifications, 1)],
            **({"interaction_mode": HITL} if self.interaction_mode == HITL else {}),
            # Recorded only when not the default, so a default run's state is as before.
            **({"review_sensitivity": self.review_sensitivity}
               if self.review_sensitivity != DEFAULT_REVIEW_SENSITIVITY else {}),
            **{key: [] for key in _KEYED if key not in ("constraints", "constraint_execution_failures")}}
        final = self._graph.invoke(state, {"recursion_limit": self.recursion_limit, "configurable": {
            "agents": agents, "recorder": recorder, "budget": meter, "control": control}})
        return (None if execution_phase(final) == SUSPENDED else final["generation_result"]), final

    def _resolve_guidance(self, request: GenerationRequest, default, agents, recorder):
        """(the run's one Effective SHACL Generation Guidance record, None) or (None, the run's system error):

        - No user guidance gives status DEFAULT: the default, as it is, becomes the composition guidance. No model is
          called, and planning and generation receive nothing.
        - User guidance gives status RESOLVED: one call of the guidance resolver merges both sources, with the user's
          instructions first, and distributes the result to planning, generation and composition.
        - A failed resolution stops the run explicitly. It never falls back to the default, which would drop the
          user's instructions without anyone seeing it.
        - Runs once per request: a resumed or recovered run carries its record in the state."""
        started = time.monotonic()
        user = guidance.user_guidance_of(request)
        error = None
        if user is None:
            record = guidance.default_record(default)
        else:
            try:
                with call_provenance.orchestration(node="resolve_generation_guidance"):
                    record = agents["generation_guidance_resolver"].resolve(default, user)
            except guidance.GuidanceResolutionFailure as failure:
                record = None
                kind = {"BUDGET_EXHAUSTED": "budget_exhausted", "BACKEND_FAILURE": "backend"}.get(
                    failure.code, "guidance_resolution_failed")
                error = {"node": "resolve_generation_guidance", "agent": "generation_guidance_resolver",
                         "type": kind, "message": f"{failure.code}: {failure}", "constraint_id": None}
                logger.warn(f"[guidance] the user guidance could not be resolved ({failure.code}): {failure}")
        if record is not None:
            groups = [key for key, text in record["distribution"].items() if text]
            logger.info(f"[guidance] effective guidance {record['status']} (sha256 {record['effective_sha256']}), "
                        f"for {', '.join(groups)}")
        # Traced when there is an operation to trace (user guidance: the resolution, or its failure); the DEFAULT record
        # (no call, nothing decided) is in the result's details.generation_guidance.
        if recorder is not None and user is not None:
            outcome = "system_error" if error else f"guidance_{record['status'].lower()}"
            recorder.add_step("resolve_generation_guidance", outcome=outcome,
                              error_type=(error or {}).get("type"), error_message=(error or {}).get("message"),
                              error_scope="RUN" if error else None, local=False,
                              duration_ms=(time.monotonic() - started) * 1000.0,
                              capture=lambda: {"input": {"user_guidance": user, "default_guidance_sha256":
                                                         default.sha256},
                                               "output": {"generation_guidance": record, "system_error": error},
                                               "decision": {"type": "GENERATION_GUIDANCE",
                                                            "selected": (record or {}).get("status")}})
        return record, error

    def _prepare(self, request: GenerationRequest):
        """The request as the agents read it, the domain prefixes the
        serializer may bind, and the run's ontology graph (the shared parse's
        private copy: the run's own, its consumers' one source). The shape namespace: the request's, else
        ``DEFAULT_SHAPE_NAMESPACE``. The shape prefix:
        the request's, else a prefix already bound to that namespace (declared
        by the ontology or the request's prefixes), else ``shape`` if free,
        else ``shape2``, ``shape3``... A configured target and property are
        checked against the ontology here, before any model is built
        (``_checked_target``), the property's type derived when not given. The
        caller's GenerationRequest is unchanged; how each value was obtained
        is recorded in the prepared options."""
        generation = generation_options(request.options)
        try:
            # The run OWNS this graph (state["ontology_graph"]): a private mutable copy of the shared parse, never
            # the shared read-only view (test_ontology_run_resources; the read-only view is for pure readers only).
            graph = shared_ontology_graph(request.ontology, request.ontology_filename,
                                         format_hint=request.ontology_format)
        except ValueError as exc:
            raise _ConfigurationError("input.ontology", f"the ontology cannot be parsed: {exc}")
        target, property_type_source, warnings = request.target, None, []
        if target is not None:
            target, property_type_source, warnings = _checked_target(graph, target)
        try:
            explicit = _explicit_prefixes(request.prefixes, str(generation.get("prefixes") or ""))
        except Exception as exc:
            raise _ConfigurationError("generation.prefixes", f"not valid Turtle prefixes: {exc}")
        # The shapes' namespace is the request's, else Text2SHACL's own identifier space; it is never derived
        # from the ontology (generated shapes do not claim the domain's namespace).
        namespace = request.shape_namespace or generation.get("shape_namespace") or ""
        namespace_source = "explicit" if namespace else None
        if not namespace:
            namespace, namespace_source = DEFAULT_SHAPE_NAMESPACE, "default"
        prefix = request.shape_prefix or generation.get("shape_prefix") or ""
        prefix_source = "explicit" if prefix else None
        if not prefix:
            prefix, prefix_source = _shape_prefix(graph, explicit, namespace)
        if explicit.get(prefix, namespace) != namespace:
            raise _ConfigurationError("generation.shape_prefix",
                                      f"{prefix!r} is already bound to {explicit[prefix]} by the request's prefixes")
        clarifications = []
        for clarification in request.semantic_clarifications:
            answer = dict(clarification.answer)
            try:
                if clarification.kind == "TERM":
                    answer["iri"] = check_clarification_term(graph, answer["iri"], answer["role"], prefixes=explicit,
                                                             external=answer.get("external", False), shape_namespace=namespace)
                elif clarification.kind in ("VALUE", "DATATYPE"):
                    from text2shacl.workflows.base import LITERAL_DATATYPES
                    if answer["datatype"] not in LITERAL_DATATYPES:
                        datatype = check_clarification_term(graph, answer["datatype"], "datatype", prefixes=explicit,
                                                            shape_namespace=namespace)
                        answer["datatype"] = IR_DATATYPES.get(datatype, datatype)
            except ValueError as exc:
                raise _ConfigurationError("input.semantic_clarifications", str(exc)) from exc
            clarifications.append(dataclasses.replace(clarification, answer=answer))
        block = "".join(f"@prefix {p}: <{n}> .\n" for p, n in explicit.items())
        try:
            prefixes = domain_prefixes(graph, block, self.registry.namespaces, namespace, prefix)
        except Exception as exc:
            raise _ConfigurationError("generation.prefixes", f"not a Turtle prefix block: {exc}")
        options = {**dict(request.options), "generation": {
            **generation, "shape_namespace": namespace, "shape_prefix": prefix, "prefixes": block,
            "shape_namespace_source": namespace_source, "shape_prefix_source": prefix_source,
            **({"target_property_type": target.property_type, "target_property_type_source": property_type_source}
               if target is not None and target.property_iri else {}),
            **({"configuration_warnings": warnings} if warnings else {})}}
        return dataclasses.replace(request, options=options, target=target,
                                   semantic_clarifications=tuple(clarifications)), prefixes, graph

    def _attempt_limiter(self) -> dict:
        """The keyword that hands the execution's attempt limiter to a model builder; empty without one."""
        limiter = getattr(self.resources, "attempt_limiter", None)
        return {"attempt_limiter": limiter} if limiter is not None else {}

    def _model(self, role: str, request: GenerationRequest):
        if self.models is not None:
            model = self.models.get(role, self.models.get("default"))
            if model is None:
                raise _ConfigurationError(f"inference.agents.{role}", "no model for the role")
            return model
        if self.model_settings is not None:  # a run configuration: each role's own, explicit settings
            from text2shacl.inference.models import build_chat_model
            from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy
            from text2shacl.inference.rate_limit import RateLimitPolicy

            settings = self.model_settings.get(role) or self.on_demand_settings[role]
            try:
                return build_chat_model(backend=settings.backend, model=settings.model,
                                        temperature=settings.temperature, max_new_tokens=settings.max_new_tokens,
                                        retry=RetryPolicy(**dataclasses.asdict(settings.retries)),
                                        timeouts=TimeoutPolicy(**dataclasses.asdict(settings.timeouts)), role=role,
                                        rate_limit=RateLimitPolicy(**dataclasses.asdict(settings.rate_limit)),
                                        chat_template_profile=settings.chat_template_profile,
                                        **self._attempt_limiter())
            except Exception as exc:
                raise _ConfigurationError(f"inference.agents.{role}", f"no model for the role: {type(exc).__name__}: {exc}")
        from text2shacl.config.environment import DEFAULT_GENERATION_MODEL
        from text2shacl.inference.facade import DEFAULT_GEN_MAX_NEW_TOKENS, get_chat_llm
        from text2shacl.config.schema import ROLE_DEFAULT_MAX_NEW_TOKENS

        inference = inference_options(request.options)
        # As in a run configuration: an explicit max_new_tokens for every role, else the role's own default.
        max_new_tokens = inference.get("max_new_tokens")
        if max_new_tokens is None:
            max_new_tokens = ROLE_DEFAULT_MAX_NEW_TOKENS.get(role, DEFAULT_GEN_MAX_NEW_TOKENS)
        try:
            return get_chat_llm(inference.get("generation_model") or DEFAULT_GENERATION_MODEL, kind=role,
                                temperature=float(inference.get("temperature", DEFAULT_TEMPERATURE)),
                                max_new_tokens=int(max_new_tokens))
        except Exception as exc:
            raise _ConfigurationError(f"inference.agents.{role}", f"no model for the role: {type(exc).__name__}: {exc}")

    def _meter(self, run_id: str, recorder: Optional[TraceRecorder], usage: Optional[Mapping[str, Any]] = None,
               calls: Optional[List[Mapping[str, Any]]] = None,
               refusals: Optional[List[Mapping[str, Any]]] = None) -> BudgetMeter:
        """The run's one budget, from what it has already consumed when it goes on, and its call log from the
        calls already made, with the attempts the budget refused. The trace observes it; nothing in it depends
        on the trace."""
        return BudgetMeter(BudgetLedger(self.budgets, usage=usage), execution_id=run_id,
                           on_event=recorder.budget_event if recorder is not None else None, calls=calls,
                           refusals=refusals)

    def _workflow_details(self, state) -> dict:
        """What a registered variant adds to a result's details about itself (full: nothing; ``details.system`` names
        every workflow)."""
        return {}

    def _role_model(self, role: str, model, request: GenerationRequest):
        """The model a run gives ``role``, between its trace and its budget: full's, unchanged. A variant may wrap it
        (few_shot: its demonstrations, so the trace records what the model received)."""
        return model

    def _run_model(self, role: str, settings_role: str, request: GenerationRequest,
                   recorder: Optional[TraceRecorder], meter: BudgetMeter):
        """A model of this run for ``role``, a role with no configuration of its own: ``models[role]`` when given, else
        ``settings_role``'s settings (as the HITL draft fallback has the direct synthesizer's); traced under ``role``
        and charged to the run's budget like every other role."""
        built = self.models[role] if self.models is not None and role in self.models \
            else self._model(settings_role, request)
        if recorder is not None:
            built = recorder.wrap_model(built, role)
        return BudgetedModel(self._role_model(role, built, request), meter, _MODEL_COMPONENTS.get(role, role), role)

    def _agents(self, request: GenerationRequest, recorder: Optional[TraceRecorder] = None,
                run_id: Optional[str] = None, meter: Optional[BudgetMeter] = None) -> Dict[str, Any]:
        """This run's agents (a model belongs to an agent, never to the state).
        With tracing on, each model is wrapped so its calls reach the trace. The
        Ontology Linker's and the Target Selector's runners are built lazily, on
        the run's first linking / target selection: a path that never links nor
        selects (``recover_document``) never builds either. Every post-grounding
        consumer reads its authority from the grounding inputs
        (``constraint_authority``)."""
        model = {role: self._model(role, request) for role in MODEL_ROLES}
        # The HITL draft fallback: its own model when one is given, else the direct synthesizer's (never built twice).
        model[HITL_DRAFT_ROLE] = self.models[HITL_DRAFT_ROLE] if self.models is not None \
            and HITL_DRAFT_ROLE in self.models else model[HITL_DRAFT_SETTINGS_ROLE]
        if recorder is not None:
            model = {role: recorder.wrap_model(m, role) for role, m in model.items()}
        model = {role: self._role_model(role, m, request) if m is not None else None for role, m in model.items()}
        # Every call of every role goes through the run's budget, charged before it reaches even the trace.
        meter = meter if meter is not None else self._meter(run_id, None)
        model = {role: BudgetedModel(m, meter, _MODEL_COMPONENTS[role], role) if m is not None else None
                 for role, m in model.items()}
        port = None
        if self.context_consumers and run_id is not None:  # nothing is parsed or built until a model asks
            port = ContextPort(lambda: shared_ontology_graph(request.ontology, request.ontology_filename,
                                                             format_hint=request.ontology_format, read_only=True),
                               execution_id=run_id, ontology_ref=run_local_ontology_ref(request, run_id),
                               record_evidence=self.context_evidence)
        runner = semantic_grounder_runner_factory(request, run_id, {"grounder": model["grounder"]}, port)

        def on_demand_model(role):
            built = self._model(role, request)
            if built is None:
                return None
            if recorder is not None:
                built = recorder.wrap_model(built, role)
            return BudgetedModel(self._role_model(role, built, request), meter, _MODEL_COMPONENTS[role], role)
        return {
            "completion_linker_model": model["ontology_linker"],
            "decomposer": RequirementDecomposerAgent(model["decomposer"]),
            "ontology_linker": OntologyLinkerAgent(_LazyRunner(
                self.ontology_linker_runner_factory, request, run_id,
                {role: model[role] for role in LINKER_MODEL_ROLES})),
            "ontology_target_selector": OntologyTargetSelectorAgent(_LazyRunner(
                self.ontology_target_selector_runner_factory, request, run_id,
                {role: model[role] for role in TARGET_SELECTOR_MODEL_ROLES},
                unavailable=TargetSelectionRunnerUnavailable)),
            "ontology_context": OntologyContextAgent(configured_terms(request, run_id)),
            "semantic_grounder": SemanticGrounderAgent(runner, self.registry),
            "constraint_planner": ConstraintPlannerAgent(
                self.registry, {"implementation_preference": "AUTO"},
                direct_admission=direct_grounding_problem, model_factory=lambda: on_demand_model(PLANNER_ROLE)),
            "core_generator": CoreGeneratorAgent(),
            "sparql_generator": SparqlGeneratorAgent(),
            "direct_sparql_synthesizer": DirectSparqlSynthesizerAgent(model["direct_synthesizer"], self.registry,
                                                                      context_port=port),
            "constraint_validator": ConstraintValidatorAgent(),
            "constraint_critic": ConstraintCriticAgent(model["critic_cases"], model["critic_review"], self.registry,
                                                       context_port=port, direct_admission=direct_grounding_problem),
            "corrector": CorrectorAgent(model["corrector"], context_port=port),
            "hitl_draft_fallback": HitlDraftFallbackAgent(model[HITL_DRAFT_ROLE]),
            "review_agent": ReviewAgent(lambda: on_demand_model(REVIEW_AGENT_ROLE)),
            "generation_guidance_resolver": GenerationGuidanceResolverAgent(
                lambda: on_demand_model(GUIDANCE_RESOLVER_ROLE)),
            "document_composer": DocumentComposerAgent(lambda: on_demand_model(DOCUMENT_COMPOSER_ROLE)),
        }

    # -- the graph -----------------------------------------------------------------------------------

    def _graph_nodes(self) -> Dict[str, Callable]:
        """Every node this workflow can install, by name (``_build_graph`` installs those of ``linear_nodes`` and the
        expansion nodes of their context stages)."""
        return {
            "decompose": self._decompose, _LINKER_NODE: self._link_ontology,
            _TARGET_SELECTOR_NODE: self._select_ontology_target, "initial_context": self._initial_context, "ground": self._ground, "resolve_semantic_gaps": self._resolve_semantic_gaps, "plan": self._plan,
            "generate_core": self._generate_core, "generate_compiled_sparql": self._generate_compiled_sparql,
            "direct_synthesis": self._direct_synthesis,
            "validate": self._validate, "criticise": self._criticise, "correct": self._correct,
            "revalidate_corrected": self._revalidate_corrected,
            "reevaluate_corrected_critiques": self._reevaluate_corrected_critiques,
            "fallback_routes": self._fallback_routes, "validate_profiles": self._validate_profiles,
            "integrate": self._integrate, "serialize": self._serialize, "validate_document": self._validate_document,
            "validate_document_profiles": self._validate_document_profiles,
            "hitl_draft_fallback": self._hitl_draft_fallback, "finalize": self._finalize,
            **{expand: self._expansion_node(stage) for stage, (_, expand, _) in _LOOPS.items()},
        }

    def _build_graph(self, entry: str = "decompose") -> StateGraph:
        builder = StateGraph(FullWorkflowState)
        linear = tuple(self.linear_nodes)
        # A context stage loops only when its stage node is installed (full: every stage).
        loops = {stage: nodes for stage, nodes in _LOOPS.items() if nodes[0] in linear}
        available = self._graph_nodes()
        installed = {*linear, *(expand for _, expand, _ in loops.values())}
        missing = sorted(installed - set(available))
        if missing:
            raise ValueError(f"the {self.name} workflow names nodes it does not define: {', '.join(missing)}")
        for name, node in available.items():  # in the order the workflow defines them
            if name in installed:
                builder.add_node(name, _keeping_budget_usage(node, name))
        builder.add_edge(START, entry)

        def branch(source, router, targets):
            # Every router, so that no path outlives a suspension; automatic keeps its graph exactly.
            if self.interaction_mode == HITL:
                router, targets = _stopping_when_suspended(router), [*targets, END]
            builder.add_conditional_edges(source, router, targets)

        loop_nodes = {stage_node: stage for stage, (stage_node, _, _) in loops.items()}
        for current, following in zip(linear, linear[1:]):
            if current == "finalize":
                break
            if current in loop_nodes:
                # The loop ends at the node after its stage node (full: the stage's own ``_LOOPS`` successor).
                stage, after = loop_nodes[current], following
                expand = loops[stage][1]
                branch(current, _loop_router(stage, expand, after), [expand, after, "finalize"])
                branch(expand, _loop_router(stage, current, after), [current, after, "finalize"])
            elif current == "resolve_semantic_gaps":
                branch(current, self._completion_router, ["initial_context", "plan", "hitl_draft_fallback"])
            elif current == _RECOVERY_LOOP[-1]:
                branch(current, self._recovery_router, [_RECOVERY_LOOP[0], following, "finalize"])
            elif current == "validate_document_profiles" and _RECOVERY_LOOP[0] in linear:
                branch(current, _document_router(following), [_RECOVERY_LOOP[0], following, "finalize"])
            else:
                branch(current, _then(following), [following, "finalize"])
        builder.add_edge("finalize", END)
        return builder

    # -- per-constraint execution --------------------------------------------------------------------

    def _run_local(self, state, config, node: str, agent, cids: List[str], stage: Optional[str] = None,
                   extra_view: Optional[Callable[[dict, str], dict]] = None, variant: Optional[str] = None,
                   recovery: Optional[Dict[str, dict]] = None) -> dict:
        """``agent`` on each constraint of ``cids`` in turn, merged by constraint.
        A model failure stops that constraint; any other error stops the run.
        ``variant``: the node's declared variant its steps are traced as;
        ``recovery``: per constraint, the recovery attempt its step is."""
        recovery = recovery or {}
        result_key, error_key = _OUTPUTS[agent.name]
        order, trace = _order(state), _Trace(state, config)
        failures = list(state.get("constraint_execution_failures") or [])
        new_items, replaced, update = [], [], {}
        versions = list(state.get("artifact_versions") or [])
        rounds = (state.get("context_rounds") or {}).get(stage or "", {})
        for cid in cids:
            view = _view(state, cid)
            if extra_view:
                view = extra_view(view, cid)
            started, mark = time.perf_counter(), _call_mark(config)
            context_round = rounds.get(cid, 0) if stage else None
            stop = _no_model_left(config, agent.name, cid, view)
            if stop is not None:
                result = {error_key: stop}
            else:
                with _charging(config, cid), call_provenance.orchestration(
                        context_round=context_round, recovery_index=(recovery.get(cid) or {}).get("index")):
                    result = agent(view)
            elapsed = (time.perf_counter() - started) * 1000

            def decided(items, error=None, v=view, m=mark, r=context_round, c=cid):
                return trace_capture.decision_local(agent.name, v, items, error, _calls_since(config, m), context_round=r,
                                                 recovery=recovery.get(c))
            error = result.get(error_key)
            if not error and not result.get(result_key):
                error = {"type": "inconsistent_state", "message": "the agent answered neither a record nor an error",
                         "constraint_id": cid}
            if error:
                local = error["type"] in self.local_errors.get(agent.name, ())
                if local and error.get("constraint_id") in (cid, None):
                    failure_stage = _AGENT_STAGES[agent.name]
                    failure: ConstraintExecutionFailure = {
                        "constraint_id": cid, "stage": failure_stage, "kind": "OPERATIONAL",
                        "reason_code": execution_failure_reason(failure_stage, "OPERATIONAL", error["type"]),
                        "error_type": error["type"], "detail": error.get("message"),
                        **_budget_field(config, error), **({"route": error["route"]} if error.get("route") else {})}
                    failures.append(failure)
                    trace.add(node, stage, [cid], rounds.get(cid, 0) if stage else None, "operational_failure",
                              error["type"], elapsed, message=error.get("message"), scope="CONSTRAINT", variant=variant,
                              capture=lambda v=view, e=error: trace_capture.capture_local(agent, v, [], e),
                              recovery=recovery.get(cid), provenance=decided([], error))
                    logger.warn(f"[system] {cid} stopped at {node}: {error['type']}: {error.get('message')}")
                    continue
                # A planned structured route that fails at run time stops the run as before, and keeps
                # that constraint's route diagnosis (never a capability gap, never another route).
                route_failure = _structured_route_failure(state, agent.name, cid, error)
                run_error = {"node": node, "agent": agent.name, "type": error["type"],
                             "message": error.get("message") or "", "constraint_id": cid,
                             **({"constraint_failure": route_failure} if route_failure else {})}
                trace.add(node, stage, [cid], None, "system_error", error["type"], elapsed,
                          message=error.get("message"), scope="RUN", variant=variant,
                          capture=lambda v=view, e=run_error: trace_capture.capture_local(agent, v, [], e),
                          provenance=decided([], error))
                return {"system_error": run_error, "execution_trace": trace.events}
            items = result.get(result_key) or []
            if any(item["constraint_id"] != cid for item in items):
                trace.add(node, stage, [cid], None, "system_error", "inconsistent_state", elapsed, variant=variant)
                return {"system_error": {"node": node, "agent": agent.name, "type": "inconsistent_state",
                                         "message": "the agent answered for another constraint",
                                         "constraint_id": cid}, "execution_trace": trace.events}
            new_items += items
            replaced.append(cid)
            if result_key == "constraint_validations":
                versions += _versions(view, cid, items, versions)
            trace.add(node, stage, [cid], rounds.get(cid, 0) if stage else None,
                      _outcome(items), None, elapsed, variant=variant,
                      capture=lambda v=view, i=items: trace_capture.capture_local(agent, v, i),
                      recovery=recovery.get(cid), provenance=decided(items))
        if not cids:
            trace.add(node, stage, [], None, "no_constraints", None, None)
        update.update({result_key: _merged(state.get(result_key), replaced, new_items, order),
                       "constraint_execution_failures": _merged([], [], failures, order),
                       "execution_trace": trace.events})
        if result_key == "constraint_validations":
            update["artifact_versions"] = versions
        return update

    def _run_snapshot(self, state, config, node: str, agent, cids: List[str], stage: Optional[str] = None,
                      extra_view: Optional[Callable[[dict, str], dict]] = None,
                      stop_after: Optional[Callable[[str, dict], Optional[dict]]] = None) -> dict:
        """The agents from the Linker to the grounder (the Ontology Linker, the Target Selector, Initial Context,
        the Semantic Grounder) on each constraint of ``cids`` in turn, merged by constraint, under the system's
        failure policy: a failure of the constraint (``CONSTRAINT_LOCAL_ERRORS``) stops it — a
        ConstraintExecutionFailure of the agent's stage — and any other error stops the run. Every attempt is
        the constraint's snapshot: its record (``_SNAPSHOT_OUTPUTS``) is replaced by the attempt's, or dropped
        when the attempt failed (its error kept, when the agent's errors are); the grounding input the
        grounder answers with is the attempt's, also when it failed; and every record after them
        (``_PIPELINE_RECORDS``) is dropped (``_invalidated``). An agent that answers neither a record nor an
        error for an active constraint breaks the contract: the run stops. ``stop_after``: given each record, what
        to add to the update when no later constraint must run (None: go on)."""
        results_key, errors_key, attached_key = _SNAPSHOT_OUTPUTS[agent.name]
        error_field = _OUTPUTS.get(agent.name, (None, None))[1]
        order, trace = _order(state), _Trace(state, config)
        failures = list(state.get("constraint_execution_failures") or [])
        rounds = (state.get("context_rounds") or {}).get(stage or "", {})
        replaced, new_items, new_errors, attached, stopping = [], [], [], [], None
        for cid in cids:
            view = _view(state, cid)
            if extra_view:
                view = extra_view(view, cid)
            started, mark, recovered = time.perf_counter(), _call_mark(config), None
            context_round = rounds.get(cid, 0) if stage else None
            stop = _no_model_left(config, agent.name, cid, view)
            if stop is not None:
                result = {errors_key: [stop]} if errors_key else {error_field: stop}
            else:
                with _charging(config, cid), call_provenance.orchestration(context_round=context_round):
                    result = agent(view)
            if agent.name == "semantic_grounder" and (result.get(error_field) or {}).get("type") in (
                    "context_limit_exceeded", "invalid_context_request", "context_failure"):
                recovered = result[error_field]["type"]
                with _charging(config, cid), call_provenance.orchestration(context_round=context_round):
                    result = agent({**view, "final_context_attempt": True})
            elapsed = (time.perf_counter() - started) * 1000
            # What the decision that stands was given (the recovery's final attempt, when there was one).
            decided_view = {**view, "final_context_attempt": True} if recovered else view

            def decided(items, error=None, answered=(), v=decided_view, m=mark, r=context_round, rec=recovered):
                return trace_capture.decision_local(agent.name, v, items, error, _calls_since(config, m), context_round=r,
                                                 answered=answered, context_recovery=rec)
            error = (result.get(errors_key) or [None])[0] if errors_key else result.get(error_field)
            items, answered = result.get(results_key) or [], (result.get(attached_key) or []) if attached_key else []
            if any(item["constraint_id"] != cid for item in [*items, *answered]) or (not items and not error):
                trace.add(node, stage, [cid], None, "system_error", "inconsistent_state", elapsed)
                return {"system_error": {"node": node, "agent": agent.name, "type": "inconsistent_state",
                                         "message": "the agent answered for another constraint, or for none",
                                         "constraint_id": cid}, "execution_trace": trace.events}
            if error and not (error["type"] in self.local_errors.get(agent.name, ())
                              and error.get("constraint_id") in (cid, None)):
                trace.add(node, stage, [cid], None, "system_error", error["type"], elapsed,
                          message=error.get("message"), scope="RUN",
                          capture=lambda v=view, e=error: trace_capture.capture_local(agent, v, [], e),
                          provenance=decided([], error))
                return {"system_error": {"node": node, "agent": agent.name, "type": error["type"],
                                         "message": error.get("message") or "", "constraint_id": cid},
                        "execution_trace": trace.events}
            replaced.append(cid)
            attached += answered
            if error:
                failure_stage = _AGENT_STAGES[agent.name]
                failures.append({"constraint_id": cid, "stage": failure_stage, "kind": "OPERATIONAL",
                                 "reason_code": execution_failure_reason(failure_stage, "OPERATIONAL", error["type"]),
                                 "error_type": error["type"], "detail": error.get("message"),
                                 **_budget_field(config, error)})
                if errors_key:
                    new_errors.append({**error, "constraint_id": cid})
                # The Target Selector's message may hold a URI: only its type is traced.
                message = None if agent.name == "ontology_target_selector" else error.get("message")
                trace.add(node, stage, [cid], rounds.get(cid, 0) if stage else None, "operational_failure",
                          error["type"], elapsed, message=message, scope="CONSTRAINT",
                          capture=lambda v=view, e=error, a=answered: trace_capture.capture_local(agent, v, [], e, a),
                          provenance=decided([], error))
                logger.warn(f"[system] {cid} stopped at {node}: {error['type']}: {error.get('message')}")
                continue
            new_items += items
            trace.add(node, stage, [cid], rounds.get(cid, 0) if stage else None, _outcome(items), None, elapsed,
                      capture=lambda v=view, i=items, a=answered: trace_capture.capture_local(agent, v, i, None, a),
                      provenance=decided(items, answered=answered))
            stopping = stop_after(cid, items[0]) if stop_after is not None else None
            if stopping is not None:
                break
        if not cids:
            trace.add(node, stage, [], None, "no_constraints", None, None)
        update = {results_key: _merged(state.get(results_key), replaced, new_items, order),
                  "constraint_execution_failures": _merged([], [], failures, order), "execution_trace": trace.events}
        if errors_key:
            update[errors_key] = _merged(state.get(errors_key), replaced, new_errors, order)
        if attached_key:
            update[attached_key] = _merged(state.get(attached_key), replaced, attached, order)
        owned = [key for key in (results_key, errors_key, attached_key) if key]
        return {**update, **_invalidated(state, replaced, max(_PIPELINE_RECORDS.index(key) for key in owned)),
                **(stopping or {})}

    @staticmethod
    def _agents_of(config: RunnableConfig) -> Dict[str, Any]:
        return config["configurable"]["agents"]

    # -- nodes ---------------------------------------------------------------------------------------

    def _decompose(self, state, config: RunnableConfig) -> dict:
        trace, started, mark = _Trace(state, config), time.perf_counter(), _call_mark(config)
        result = self._agents_of(config)["decomposer"](state)
        elapsed = (time.perf_counter() - started) * 1000
        error = result.get("decomposition_error")
        calls = _calls_since(config, mark)
        if error:
            trace.add("decompose", None, [], None, "system_error", error["type"], elapsed,
                      message=error["message"], scope="RUN",
                      capture=lambda: trace_capture.capture_decomposition(state["request"], [], error),
                      provenance={"category": "FAILURE", "decision": "DECOMPOSITION", "error_type": error["type"],
                                  **{k: v for k, v in trace_capture.decision_decomposition([], calls).items()
                                     if k in ("model", "classification_model")}})
            return {"constraints": [], "execution_trace": trace.events,
                    "system_error": {"node": "decompose", "agent": "requirement_decomposer", "type": error["type"],
                                     "message": error["message"], "constraint_id": None,
                                     **_budget_field(config, error)}}
        trace.add("decompose", None, [c["constraint_id"] for c in result["constraints"]], None,
                  f"{len(result['constraints'])} constraints", None, elapsed,
                  capture=lambda: trace_capture.capture_decomposition(state["request"], result["constraints"]),
                  provenance=trace_capture.decision_decomposition(
                      result["constraints"], calls, excluded=len(result.get("excluded_statements") or []),
                      unresolved=len(result.get("unresolved_candidates") or []),
                      duplicates=result.get("duplicates_dropped") or ()))
        return {"constraints": result["constraints"], "excluded_statements": result.get("excluded_statements", []),
                "unresolved_candidates": result.get("unresolved_candidates", []), "execution_trace": trace.events}

    def _link_ontology(self, state, config: RunnableConfig) -> dict:
        agent = self._agents_of(config)["ontology_linker"]
        update = self._run_snapshot(state, config, _LINKER_NODE, agent, _active(state))
        if not update.get("system_error"):
            update.update(self._link_requirements(state, config, agent, update))
        current = {**state, **update}
        failed = _by_id(current, "constraint_execution_failures")
        if not current.get("system_error"):
            for cid in _order(state):
                if cid not in _by_id(current, "ontology_linking_results"):
                    linking = degraded_linking_result(_by_id(state, "constraints")[cid], graph=state["ontology_graph"])
                    current["ontology_linking_results"] = _merged(current.get("ontology_linking_results"), [cid], [linking], _order(state))
                    current["constraint_execution_failures"] = [f for f in current.get("constraint_execution_failures") or []
                                                                 if not (f["constraint_id"] == cid and f["stage"] == "LINKING")]
                    current["ontology_linking_errors"] = [e for e in current.get("ontology_linking_errors") or []
                                                           if e["constraint_id"] != cid]
                    # The Linker recovered from its own failure: every term it settled for is a recorded decision.
                    cause = (failed.get(cid) or {}).get("error_type") or "linker_failure"
                    for mention, link in zip(linking["mentions"], linking["links"]):
                        current.update(self._assume(current, cid, {"gap_id": gap_id(cid, "MISSING_TERM", mention_id=mention["mention_id"])},
                            "TERM", {"term": {"iri": link["uri"], "role": _link_role(link), "mention_id": mention["mention_id"]}},
                            "ONTOLOGY_SUPPORTED", origin="LINKER_DEGRADED_TERM", basis={"detail": f"the Linker failed ({cause}): an exact label match"},
                            config=config))
                    if not linking["links"]:
                        # An operational failure, not an Assumption (nothing was chosen): an operational
                        # reason keeps the result for review (_completion_reasons), never a semantic Review.
                        current["linker_degradations"] = [*(current.get("linker_degradations") or []),
                                                          {"constraint_id": cid, "cause": cause, "terms": 0}]
            current.update(self._request_clarifications(current, config))
        # Every key the node's own stage answered with stays in its update, current; and whatever completion added.
        return {**{k: current[k] for k in update}, **{k: v for k, v in current.items() if k not in state or v != state[k]}}

    def _link_requirements(self, state, config, agent, update) -> dict:
        """The requirement-level mentions (``R.M<k>``), linked once per requirement by the same Linker, charged to the
        run (no constraint): ``requirement_linking_results`` / ``requirement_linking_errors``, and one trace event per
        requirement linked now (no constraint id: the requirement's step; the inheriting constraints are captured as
        ``dependents``). Nothing when no
        constraint inherits a scope; a requirement already linked is kept, not linked again. An agent without the
        capability (an injected stand-in) leaves the state as it was."""
        link = getattr(agent, "link_requirements", None)
        if link is None:
            return {}
        constraints = state.get("constraints") or []
        if not any("inherited_scope" in c for c in constraints):
            return {}
        trace = _Trace({**state, **update}, config)
        held = {r["requirement_ref"]: r for r in state.get("requirement_linking_results") or []}
        started = time.perf_counter()
        try:
            with _charging(config, None):
                answer = link(state)
        except LinkingResultError as exc:  # siblings disagree on their scope: the Decomposer's invariant is broken
            trace.add(_LINKER_NODE, None, [], None, "system_error", "inconsistent_state", None, message=str(exc),
                      scope="RUN")
            return {"system_error": {"node": _LINKER_NODE, "agent": agent.name, "type": "inconsistent_state",
                                     "message": str(exc), "constraint_id": None}, "execution_trace": trace.events}
        elapsed = (time.perf_counter() - started) * 1000
        for item in [*answer["requirement_linking_results"], *answer["requirement_linking_errors"]]:
            ref = item["requirement_ref"]
            if held.get(ref) is item:
                continue
            cids = [c["constraint_id"] for c in constraints
                    if "inherited_scope" in c and requirement_ref(c["source_requirement"]) == ref]
            failed = "type" in item
            # The requirement's step, no constraint's: no constraint id (a trace consumer must never count it as one
            # constraint's linking); the inheriting constraints travel in the captured output as ``dependents``.
            trace.add(_LINKER_NODE, None, [], None,
                      "requirement_scope_failure" if failed else "requirement_scope", item["type"] if failed else None,
                      elapsed, message=item.get("message"), scope="REQUIREMENT" if failed else None,
                      capture=lambda i=item, c=cids: {"output": i, "decision": {"requirement_ref": i["requirement_ref"],
                                                                                 "dependents": c}})
        return {**answer, "execution_trace": trace.events}

    def _select_ontology_target(self, state, config: RunnableConfig) -> dict:
        current = dict(state)
        agent = self._agents_of(config)["ontology_target_selector"]
        for cid in _active(state):
            selected = _by_id(current, "ontology_target_selections").get(cid)
            if selected is None:
                update = self._run_snapshot(current, config, _TARGET_SELECTOR_NODE, agent, [cid])
                current.update(update)
                if current.get("system_error"):
                    break
                selected = _by_id(current, "ontology_target_selections").get(cid)
                if selected is None:
                    current["constraint_execution_failures"] = [f for f in current.get("constraint_execution_failures") or []
                        if not (f["constraint_id"] == cid and f["stage"] == "TARGET_SELECTION")]
            if selected and selected["selection"]["target"] is not None:
                continue
            asked = [h for h in current.get("interaction_history") or [] if h["constraint_id"] == cid and h["request_type"] == "choose_target"]
            spent = sum(h["constraint_id"] == cid for h in current.get("interaction_history") or [])
            if self.interaction_mode == HITL and selected and not asked and spent < MAX_INTERACTIONS_PER_CONSTRAINT:
                suspension = self._suspension(current, config, cid, selected)
                # asked only when the review sensitivity would not let the
                # automatic target stand without a person.
                if suspension and not asks(prospective_issue(
                        "choose_target", constraint_id=cid,
                        candidates=len(suspension["pending_interaction"]["request"]["options"])), self.review_sensitivity):
                    suspension = None
                if suspension:
                    current.update(suspension)
                    break
            current.update(self._automatic_target(current, cid, config))
        return {k: v for k, v in current.items() if k not in state or v != state[k]}

    def _suspension(self, state, config, cid: str, selection: dict) -> Optional[dict]:
        """What suspends the run on this selection (``pending_interaction``), or None when it offers no choice. A
        request that cannot be built, or a second pending one, is a broken invariant: the run stops, and nothing is
        overwritten. The trace only observes: the state alone says the run is suspended."""
        view = _view(state, cid)
        try:
            evidence = _scope_evidence(state, view["constraints"][0])
            pending = target_choice_interaction(state["run_id"], next_interaction_sequence(state),
                                                view["constraints"][0], view["ontology_linking_results"][0], selection,
                                                scope_links=evidence["scope_links"])
            if pending is None and selection["selection"]["none_reason"] == "no_linked_class_term":
                preview, strategy, source, tried = assumed_target_selection(view["ontology_linking_results"][0],
                    scope_text=view["constraints"][0]["text"], graph=state["ontology_graph"], **evidence)
                from text2shacl.runtime.human_interaction import interaction_id, validate_pending_interaction
                candidate = preview.selection["target"] if strategy == "T2" else None
                options = [{"option_id": "H1", "label": candidate["uri"], "description": "Declared domain"}] if candidate else []
                pending = validate_pending_interaction({"request": {
                    "interaction_id": interaction_id(state["run_id"], next_interaction_sequence(state)),
                    "run_id": state["run_id"], "constraint_id": cid, "stage": "TARGET_SELECTION",
                    "request_type": "choose_target", "reason_code": "no_linked_class_term",
                    "allowed_actions": (["select"] if options else []) + ["decline", "provide"],
                    "accepts": ["term"], "options": options,
                    "evidence": {"constraint_text": view["constraints"][0]["text"], "detail": None}},
                    "bindings": {"H1": {"target": candidate}} if candidate else {}})
            elif pending is not None:
                pending["request"]["accepts"] = ["term"]
                pending["request"]["allowed_actions"].append("provide")
            if pending is None:
                return None
            update = open_interaction(state, pending)
            update.update(_suspended_drafts(state, pending))
        except InteractionRefused as exc:
            return {"system_error": {"node": _TARGET_SELECTOR_NODE, "agent": "ontology_target_selector",
                                     "type": exc.code, "message": str(exc), "constraint_id": cid}}
        recorder = _recorder_of(config)
        if recorder is not None:
            recorder.interaction_event(interaction_trace_event("interaction_requested", pending["request"]))
        logger.info(f"[system] {cid} suspended the run: {pending['request']['interaction_id']}")
        return update

    def _initial_context(self, state, config: RunnableConfig) -> dict:
        """Each active constraint's Initial Context, from its linking result, target selection and the run's
        configured terms (``OntologyContextAgent``): every active constraint has its selection here, and one
        without stops the run."""
        return self._run_snapshot(state, config, "initial_context", self._agents_of(config)["ontology_context"],
                                  [cid for cid in _active(state) if cid not in _by_id(state, "ontology_contexts")])

    def _ground(self, state, config: RunnableConfig) -> dict:
        """Each active constraint with a context and no decided grounding yet (or one asking for more context),
        by the Semantic Grounder (``SemanticGrounderAgent``): its grounding input persisted beside it."""
        contexts, groundings = _by_id(state, "ontology_contexts"), _by_id(state, "semantic_groundings")
        cids = [cid for cid in _active(state) if cid in contexts
                and (cid not in groundings or groundings[cid]["status"] == "RETRIEVE_MORE_CONTEXT")]
        final = _final_view(state, "GROUNDING")
        return self._run_snapshot(state, config, "ground", self._agents_of(config)["semantic_grounder"], cids,
                                  "GROUNDING", extra_view=lambda view, cid: {
                                      **final(view, cid), "requirement_properties": _requirement_properties(state, cid)})

    def _assume(self, state, cid, gap, kind, decision, source, *, origin, basis=None, config=None, replace_kind=False,
                provenance=None):
        """Record one Assumption (a concrete semantic decision taken despite insufficient authority). One
        decision is one record: an active Assumption with the same identity (``assumption_identity``: the decision,
        never the attempt) is kept, not duplicated. ``replace_kind`` retires (REPLACED, on ``assumption_history``)
        the constraint's active Assumptions of this kind that record another decision."""
        probe = {"constraint_id": cid, "gap_id": gap["gap_id"], "kind": kind, "decision": decision,
                 "basis": {**(basis or {}), "origin": origin}}
        identity = assumption_identity(probe)
        active = list(state.get("semantic_assumptions") or [])
        if any(a["constraint_id"] == cid and assumption_identity(a) == identity for a in active):
            return {}
        update = {}
        if replace_kind:
            replaced = [a for a in active if a["constraint_id"] == cid and a["kind"] == kind]
            if replaced:
                update = _retiring(state, replaced, "REPLACED")
                state = {**state, **update}
        assumptions = list(state.get("semantic_assumptions") or [])
        number = max([int(a["assumption_id"].rsplit(":", 1)[1]) for a in state.get("semantic_assumptions") or []
                      if a["constraint_id"] == cid] + [(state.get("assumption_counts") or {}).get(cid, 0)]) + 1
        bindings = state.get("semantic_interaction_bindings") or {}
        declined = next((h["interaction_id"] for h in reversed(state.get("interaction_history") or [])
                         if h["constraint_id"] == cid and h.get("action") == "decline"
                         and (bindings.get(h["interaction_id"], {}).get("gap_id") == gap["gap_id"]
                              or (kind == "TARGET" and h.get("request_type") == "choose_target"))), None)
        basis = {**(basis or {}), "origin": origin}
        if declined:
            basis["declined_interaction"] = declined
        assumption = {"assumption_id": assumption_id(cid, number), "constraint_id": cid,
                      "gap_id": gap["gap_id"], "kind": kind, "decision": decision, "source": source, "basis": basis}
        validate_semantic_assumption(assumption)
        trace = _Trace(state, config)
        trace.add("resolve_semantic_gaps", "GROUNDING", [cid], None, "completion_assumption", None, None,
                  capture=lambda: {"output": assumption},
                  # The decision the assumption carries the uncertainty of (a best-effort target), if any.
                  provenance=provenance(assumption["assumption_id"]) if provenance is not None else None)
        return {**update, "semantic_assumptions": [*assumptions, assumption], "execution_trace": trace.events,
                "assumption_counts": {**(state.get("assumption_counts") or {}), cid: number},
                "assumption_history": [*(state.get("assumption_history") or []), assumption_created(assumption)]}

    def _automatic_target(self, state, cid, config=None):
        if ((_by_id(state, "ontology_target_selections").get(cid) or {}).get("selection") or {}).get("source") == "configured":
            return {}  # Configuration outranks best effort: no strategy replaces it.
        constraint = _by_id(state, "constraints")[cid]
        linking = _by_id(state, "ontology_linking_results")[cid]
        previous = (_by_id(state, "ontology_target_selections").get(cid) or {}).get("selection")
        result, strategy, source, tried = assumed_target_selection(
            linking, scope_text=constraint["text"], graph=state["ontology_graph"], previous=previous,
            strategies_tried=(state.get("target_strategies_tried") or {}).get(cid, []),
            **_scope_evidence(state, constraint))
        update = {"target_strategies_tried": {**(state.get("target_strategies_tried") or {}), cid: tried}}
        if result is None:
            return update
        record = constraint_target_selection(cid, result)
        try:  # defense in depth: a best-effort URI proves its authority (the link it reuses, or T2's stated derivation)
            validate_best_effort_authority(record, strategy=strategy, linking_result=linking,
                                           scope_links=_scope_evidence(state, constraint)["scope_links"],
                                           graph=state["ontology_graph"])
        except TargetSelectionRecordError as exc:
            logger.warn(f"[system] {cid}: best-effort target {strategy} refused: {exc}")
            return update
        update.update(_invalidated(state, [cid], _PIPELINE_RECORDS.index("ontology_target_selection_errors")))
        update["ontology_target_selections"] = _merged(state.get("ontology_target_selections"), [cid], [record], _order(state))
        gap = {"gap_id": gap_id(cid, "VACUOUS_TARGET", phrase=constraint["text"])}
        previous_record = _by_id(state, "ontology_target_selections").get(cid)
        update.update(self._assume(state, cid, gap, "TARGET",
                                  {"target": {"kind": result.selection["target"]["kind"],
                                              "iri": result.selection["target"]["uri"], "strategy": strategy}},
                                  source, origin="TARGET_BEST_EFFORT", config=config, replace_kind=True,
                                  provenance=lambda assumption_id: trace_capture.decision_best_effort_target(
                                      previous_record, record, strategy, assumption_id)))
        return update

    def _apply_term(self, state, cid, gap, answer):
        constraint, linking = _by_id(state, "constraints")[cid], _by_id(state, "ontology_linking_results")[cid]
        if answer["role"] != gap["role"]:
            raise ValueError("term role does not match the question")
        answer = _canonical_term(state, answer)
        revised, explicit = admit_human_term(linking, scope_text=constraint["text"], graph=state["ontology_graph"],
                                             mention_id=gap.get("mention_id"), phrase=gap.get("phrase"),
                                             shape_namespace=generation_options(state["request"].options).get("shape_namespace"),
                                             **answer)
        # The mention the person settled: a phrase gap names none, though its phrase may be an existing mention.
        mention_id = gap.get("mention_id")
        if revised is not linking:
            known = {link["link_id"] for link in linking["links"]}
            mention_id = next(link["mention_id"] for link in revised["links"] if link["link_id"] not in known)
        elif mention_id is None:
            mention, _ = _occurrence(linking, constraint["text"], gap)
            mention_id = mention["mention_id"] if mention else None
        assumptions = state.get("semantic_assumptions") or []
        # What the person settled: that mention's TERM assumptions. A phrase's best effort records no mention id, so "no
        # mention" never matches: it would retire every other phrase's assumption too.
        settled = [a for a in assumptions if mention_id is not None and a["constraint_id"] == cid
                   and a["kind"] == "TERM" and a["decision"].get("term", {}).get("mention_id") == mention_id]
        retired = [a["assumption_id"] for a in settled]
        # retired, not deleted — the person settled the decision; its record stays on the history.
        update = _retiring(state, settled, "RESOLVED_BY_PERSON")
        if revised is linking:  # An external term: no link changes, but the grounding input holds it.
            update.update(_invalidated(state, [cid], _PIPELINE_RECORDS.index("ontology_target_selection_errors")))
        else:
            update.update(self._link_changed({**state, **update}, cid, revised, source="human"))
            update["link_revision_log"][-1] = {**update["link_revision_log"][-1], "retired_assumptions": retired}
        if explicit:
            values = list((state.get("explicit_terms") or {}).get(cid, []))
            if explicit not in values:
                values.append(explicit)
            update["explicit_terms"] = {**(state.get("explicit_terms") or {}), cid: values}
        return update

    def _link_changed(self, state, cid, revised, *, source, request=None, nomination_driven=False, config=None,
                      eligibility=None) -> dict:
        """The one consequence of a Linker revision: What rests on the
        old link is dropped, for this constraint only, and the Selector, never this code, decides a dropped target again.
        No model and no budget: a person's answer comes through here while it is still being accepted."""
        before = _by_id(state, "ontology_linking_results")[cid]
        known = {link["link_id"] for link in before["links"]}
        new = next(link for link in revised["links"] if link["link_id"] not in known)
        index = next((i for i, link in enumerate(before["links"]) if link["mention_id"] == new["mention_id"]), None)
        previous = before["links"][index] if index is not None else None
        selection = _by_id(state, "ontology_target_selections").get(cid)
        same = previous is not None and (previous["outcome"], previous["uri"]) == (new["outcome"], new["uri"])
        reselect = selection is not None and not same and _selection_rests_on(selection, previous, new)
        if reselect:
            update = _invalidated(state, [cid], _PIPELINE_RECORDS.index("ontology_linking_errors"))
            update["target_selection_history"] = [*(state.get("target_selection_history") or []), {
                "constraint_id": cid, "interaction_id": None, "replaced_by": None, "selection": selection}]
            update["target_strategies_tried"] = {c: v for c, v in (state.get("target_strategies_tried") or {}).items() if c != cid}
        else:
            update = _invalidated(state, [cid], _PIPELINE_RECORDS.index("ontology_target_selection_errors"))
            if selection and previous and previous["link_id"] in selection["selection"]["link_ids"]:
                # The same URI under a new revision: the selection stands and follows it.
                selection = copy.deepcopy(selection)
                ids = [new["link_id"] if item == previous["link_id"] else item for item in selection["selection"]["link_ids"]]
                selection["selection"]["link_ids"] = ids
                selection["decision"]["from_link_ids"] = ids
                for entry in selection.get("candidates") or []:  # the ledger names the same candidate, now revised
                    if entry["link_id"] == previous["link_id"]:
                        entry["link_id"] = new["link_id"]
                update["ontology_target_selections"] = _merged(state.get("ontology_target_selections"), [cid], [selection], _order(state))
        update["ontology_linking_results"] = _merged(state.get("ontology_linking_results"), [cid], [revised], _order(state))
        # Another constraint's grounding resting on this constraint's links (a CLOSED shape whose requirement-property
        # inventory they built, or now build): stale, dropped from its grounding input on, grounded again from current
        # evidence.
        dependents = _link_dependents(state, {**state, **update}, cid)
        if dependents:
            update.update(_invalidated({**state, **update}, dependents, _PIPELINE_RECORDS.index("ontology_contexts")))
        retired = []
        # What the new link settles leaves the active view, on the history. An authoritative revision supersedes
        # every TERM decision of its mention; another best effort replaces only a decision of another term (the same term
        # again is the same decision: it stays one record).
        if source in ("link_revision", "best_effort") and new["outcome"] == "linked":
            stale = [a for a in state.get("semantic_assumptions") or [] if a["constraint_id"] == cid and a["kind"] == "TERM"
                     and a["decision"].get("term", {}).get("mention_id") == new["mention_id"]
                     and (source == "link_revision" or a["decision"]["term"]["iri"] != new["uri"])]
            retired = [a["assumption_id"] for a in stale]
            update.update(_retiring(state, stale, "SUPERSEDED_BY_LINK_REVISION" if source == "link_revision" else "REPLACED",
                                    f"LR:{len(state.get('link_revision_log') or [])}"))
        record = _revision_record(cid, source, "REVISED", request=request, mention_id=new["mention_id"],
            previous_link=previous, previous_decision=before["decisions"][index] if index is not None else None,
            new_link_id=new["link_id"], nomination_driven=nomination_driven,
            invalidated_from="TARGET_SELECTION" if reselect else "CONTEXT", retired_assumptions=retired,
            eligibility=eligibility)
        if dependents:
            record["dependents"] = dependents
        update["link_revision_log"] = [*(state.get("link_revision_log") or []), record]
        update["execution_trace"] = _revision_trace(state, cid, record, config)
        return update

    def _settle_targets(self, state, config) -> dict:
        """A constraint whose selection a revision dropped goes back to its owner, here and not through a new graph edge. A
        real selection replacing a best-effort one retires its TARGET assumption, on the record: nothing vanishes unseen."""
        lacking = [cid for cid in _active(state) if cid not in _by_id(state, "ontology_target_selections")]
        if not lacking:
            return {}
        update = dict(self._select_ontology_target(state, config))
        current = {**state, **update}
        if execution_phase(current) == SUSPENDED or current.get("system_error"):
            return update
        selections, log = _by_id(current, "ontology_target_selections"), [dict(r) for r in current.get("link_revision_log") or []]
        assumptions = list(current.get("semantic_assumptions") or [])
        for cid in lacking:
            record = selections.get(cid)
            if not record or record["selection"]["target"] is None or record["decision"]["decided_by"]["method"] == "automatic_best_effort":
                continue
            stale = [a for a in assumptions if a["constraint_id"] == cid and a["kind"] == "TARGET"]
            if not stale:
                continue
            retirement = _retiring({**current, **update}, stale, "SUPERSEDED_BY_TARGET_SELECTION",
                                   record["decision"].get("decision_id"))
            assumptions = retirement["semantic_assumptions"]
            record = next((r for r in reversed(log) if r["constraint_id"] == cid and r["invalidated_from"] == "TARGET_SELECTION"), None)
            if record is not None:
                record["retired_assumptions"] = [*record["retired_assumptions"], *(a["assumption_id"] for a in stale)]
            update.update({**retirement, "link_revision_log": log})
        return update

    def _term_in_force(self, state, cid, gap, clarification) -> bool:
        """Whether a supplied TERM clarification already decides the gap's mention: its catalog term is the mention's active
        link by a person's decision, or its external term is already one of the constraint's explicit terms."""
        try:
            answer = _canonical_term(state, clarification["answer"])
        except ValueError:
            return False
        if answer.get("external"):
            return any(t.get("iri") == answer["iri"] for t in (state.get("explicit_terms") or {}).get(cid, []))
        linking = _by_id(state, "ontology_linking_results").get(cid)
        constraint = _by_id(state, "constraints").get(cid) or {}
        mention = _occurrence(linking, constraint.get("text") or "", gap)[0] if linking else None
        if mention is None:
            return False
        index = linking["mentions"].index(mention)
        link, decision = linking["links"][index], linking["decisions"][index]
        return decision["decided_by"]["method"] == "human_clarification" and link["outcome"] == "linked" \
            and link["uri"] == answer["iri"]

    def _person_settled(self, state, cid, gap) -> bool:
        """A person, or the request, already decided this mention: no automatic path rebinds it."""
        linking = _by_id(state, "ontology_linking_results").get(cid) or {}
        constraint = _by_id(state, "constraints").get(cid) or {}
        found = _occurrence(linking, constraint.get("text") or "", gap)[0] if linking else None
        index = linking["mentions"].index(found) if found else None
        texts = {gap.get("phrase")}
        if index is not None:
            texts.add(linking["mentions"][index]["text"])
            if linking["decisions"][index]["decided_by"]["method"] == "human_clarification":
                return True
            selection = _by_id(state, "ontology_target_selections").get(cid)
            if selection and chosen_by_person(selection) and linking["links"][index]["link_id"] in selection["selection"]["link_ids"]:
                return True
        for clarification in state.get("semantic_clarifications") or []:
            selector = clarification["selector"]
            if clarification["kind"] == "TERM" and clarification.get("constraint_id") in (None, cid) \
                    and (selector.get("gap_id") == gap["gap_id"] or selector.get("mention_text") in texts - {None}
                         or selector.get("phrase") in texts - {None}):
                return True
        return False

    def _link_revision(self, state, constraint, gap, config) -> tuple:
        """The Linker asked again about one gap's term, before a person or an assumption: (what came of it, the update). The
        orchestrator gates and records; the decision is entirely the Linker's. Anything but a revision leaves every record
        as it was, so the ladder goes on."""
        cid, text = constraint["constraint_id"], constraint["text"]
        linking = _by_id(state, "ontology_linking_results")[cid]
        mention, identity = _occurrence(linking, text, gap)
        if identity is None:
            return "NOT_AVAILABLE", {}
        log = state.get("link_revision_log") or []
        link = next(l for l, m in zip(linking["links"], linking["mentions"]) if m is mention) if mention else None
        request = {"revision_request_id": identity, "requested_by": "semantic_grounder", "constraint_id": cid,
                   "kind": "incorrect_link" if link and link["outcome"] == "linked" else "missing_entity",
                   "link_id": link["link_id"] if link and link["outcome"] == "linked" else None,
                   "mention_id": mention["mention_id"] if mention else None, "needed_role": gap["role"], "evidence_ids": [],
                   "detail": gap["detail"], "phrase": None if mention else gap["phrase"], "nominated": list(gap["nominated"]),
                   "base_revision": link["revision"] if link else None}
        previous_decision = linking["decisions"][linking["links"].index(link)] if link else None
        def refused(reason, eligibility=None):
            record = _revision_record(cid, "link_revision", "REFUSED", reason_code=reason, request=request,
                                      mention_id=request["mention_id"], previous_link=link,
                                      previous_decision=previous_decision, eligibility=eligibility)
            return {"link_revision_log": [*log, record], "execution_trace": _revision_trace(state, cid, record, config)}
        # One question per occurrence and role, whatever came of it (section 13): the same question again, after any
        # outcome, adds nothing; a new role is a new question. A record with no request (a person's term) settles every role.
        if any(r["revision_request_id"] == identity and (r["request"] is None or r["request"]["needed_role"] == gap["role"])
               for r in log):
            return "ALREADY_REVISED", {}
        attempts = sum(r["constraint_id"] == cid and r["source"] == "link_revision" and r["status"] != "REFUSED" for r in log)
        agent = self._agents_of(config)["ontology_linker"]
        if not agent.can_revise():
            return "NOT_AVAILABLE", {}
        if attempts >= MAX_LINK_REVISIONS_PER_CONSTRAINT:
            return "REFUSED", refused("revision_limit")
        failure = None
        try:
            with _charging(config, cid):
                outcome = agent.revise(request, linking, scope_text=text, attempt=attempts + 1,
                                       shape_namespace=generation_options(state["request"].options).get("shape_namespace"))
        except StaleLinkRevision:
            return "REFUSED", refused("stale_request")
        except BudgetExhausted:
            failure = BUDGET_EXHAUSTED
        except Exception as exc:  # The owner failed: nothing changes, and the ladder still has its other steps.
            failure = "runner_failure"
            logger.info(f"[system] {cid}: link revision failed: {type(exc).__name__}: {exc}")
        eligibility = None if failure else copy.deepcopy(getattr(outcome, "eligibility", None))
        if failure is None and outcome.status == "NO_NEW_EVIDENCE":
            # The Linker's own gate: nothing it has not judged already. No model call, no attempt spent, no state change.
            return "REFUSED", refused("no_new_evidence", eligibility)
        if failure is None and outcome.status == "REVISED":
            update = self._link_changed(state, cid, outcome.result, source="link_revision", request=request,
                                        nomination_driven=outcome.nomination_driven, config=config, eligibility=eligibility)
            status = "REVISED"
            if outcome.nomination_driven:
                new = next(l for l in outcome.result["links"] if l["link_id"] == outcome.new_link_id)
                update.update(self._assume({**state, **update}, cid, gap, "TERM",
                    {"term": {"iri": new["uri"], "role": gap["role"], "mention_id": new["mention_id"]}}, "CONTEXT_SUPPORTED",
                    origin="NOMINATION_REVISION", basis={"detail": "The Linker chose a term only the Grounder's nomination offered."},
                    config=config))
        else:
            status = "FAILED" if failure else "UNCHANGED"
            record = _revision_record(cid, "link_revision", status, reason_code=failure, request=request,
                mention_id=request["mention_id"], previous_link=link, previous_decision=previous_decision,
                eligibility=eligibility)
            update = {"link_revision_log": [*log, record], "execution_trace": _revision_trace(state, cid, record, config)}
        return status, update

    def _request_clarifications(self, state, config):
        current = dict(state)
        used = list(current.get("used_clarification_ids") or [])
        applied = set(current.get("clarifications_applied") or ())
        for constraint in state.get("constraints") or []:
            cid = constraint["constraint_id"]
            for clarification in sorted(current.get("semantic_clarifications") or [],
                                        key=lambda c: c["origin"] == "REQUEST"):
                key = f'{clarification["clarification_id"]}|{cid}'
                if key in applied or clarification.get("constraint_id") not in (None, cid):
                    continue
                phrase = clarification["selector"].get("mention_text") or clarification["selector"].get("phrase")
                if not phrase or phrase not in constraint["text"]:
                    continue
                if clarification["kind"] == "TERM":
                    linking = _by_id(current, "ontology_linking_results").get(cid)
                    if not linking:
                        continue
                    mid = next((m["mention_id"] for m in linking["mentions"] if m["text"] == phrase), None)
                    gap = {"mention_id": mid, "phrase": phrase, "role": clarification["answer"]["role"]}
                    current.update(self._apply_term(current, cid, gap, clarification["answer"]))
                elif clarification["kind"] == "VALUE":
                    value, _, _ = resolve_gap_value({}, clarification=clarification)
                    current["resolved_values"] = {**(current.get("resolved_values") or {}),
                                                  cid: [*(current.get("resolved_values") or {}).get(cid, []), value]}
                # DATATYPE and DIRECTION are consumed and checked by the Reader.
                applied.add(key)
                if clarification["clarification_id"] not in used:
                    used.append(clarification["clarification_id"])
        current["used_clarification_ids"] = used
        current["clarifications_applied"] = sorted(applied)
        return {key: value for key, value in current.items() if key not in state or value != state[key]}

    def _semantic_answer(self, state, decision):
        cid = decision["constraint_id"]
        bound = (state.get("semantic_interaction_bindings") or {}).get(decision["interaction_id"])
        gap = next((g for g in state.get("semantic_gaps") or [] if bound and g["gap_id"] == bound["gap_id"]), None)
        if not gap or gap_fingerprint(gap) != bound["fingerprint"]:
            raise InteractionRefused("stale_interaction", "semantic_gaps", "the semantic question changed")
        if decision["action"] == "decline":
            return {}
        try:
            clarification = {"clarification_id": clarification_id(interaction_id=decision["interaction_id"]),
                "origin": "HITL", "constraint_id": cid, "selector": {"gap_id": gap["gap_id"]},
                "kind": {"MISSING_TERM": "TERM", "MISSING_VALUE": "VALUE",
                         "AMBIGUOUS_INTERPRETATION": "INTERPRETATION"}[gap["kind"]]}
            if gap["kind"] == "MISSING_TERM":
                answer = decision.get("supplied", {}).get("term") or {"iri": decision["ref"]["iri"], "role": gap["role"]}
                update = self._apply_term(state, cid, gap, answer)
                clarification["answer"] = dict(answer)
            elif gap["kind"] == "MISSING_VALUE":
                answer = decision["supplied"]["value"]
                clarification["answer"] = dict(answer)
                value, _, _ = resolve_gap_value(gap, clarification=clarification)
                update = {"resolved_values": {**(state.get("resolved_values") or {}),
                                               cid: [*(state.get("resolved_values") or {}).get(cid, []), value]},
                          "semantic_groundings": [g for g in state.get("semantic_groundings") or [] if g["constraint_id"] != cid]}
            else:
                alternative = next((a for a in gap["alternatives"] if a["alternative_id"] == decision["ref"]["alternative_id"]
                                    and a["expression_sha256"] == decision["ref"]["expression_sha256"]), None)
                if alternative is None:
                    raise ValueError("alternative no longer holds")
                source = _by_id(state, "constraint_grounding_inputs")[cid]
                outcome = chosen_alternative(source, alternative)
                update = {"semantic_groundings": _merged(state.get("semantic_groundings"), [cid],
                            [self._grounding_record(outcome)], _order(state))}
                clarification["answer"] = dict(decision["ref"])
            validate_semantic_clarification(clarification)
        except (ValueError, KeyError, TypeError) as exc:
            raise InteractionRefused("invalid_response", "supplied", str(exc)) from exc
        update["semantic_clarifications"] = [*(state.get("semantic_clarifications") or []), clarification]
        update["used_clarification_ids"] = [*(state.get("used_clarification_ids") or []), clarification["clarification_id"]]
        update["semantic_gaps"] = [g for g in state.get("semantic_gaps") or [] if g["gap_id"] != gap["gap_id"]]
        # A person's answer settles what was assumed about the same question (retired, on the history).
        settled = [a for a in ({**state, **update}.get("semantic_assumptions") or [])
                   if a["constraint_id"] == cid and a["gap_id"] == gap["gap_id"]]
        update.update(_retiring({**state, **update}, settled, "RESOLVED_BY_PERSON", decision.get("interaction_id")))
        trace = _Trace({**state, **update})
        trace.add("resolve_semantic_gaps", "GROUNDING", [cid], None, "completion_clarification", None, None)
        update["execution_trace"] = trace.events
        return update

    def _grounding_record(self, outcome):
        from text2shacl.understanding.grounding.registry_classification import classify
        meaning = outcome["semantic_constraint"]
        return {**outcome, "registry_classification": classify(meaning, self.registry) if meaning else None}

    def _resolve_semantic_gaps(self, state, config: RunnableConfig):
        current = dict(state)
        current.update(self._settle_targets(current, config))
        if execution_phase(current) == SUSPENDED or current.get("system_error"):
            return {k: v for k, v in current.items() if k not in state or v != state[k]}
        if any(cid not in _by_id(current, "semantic_groundings") for cid in _active(current)):
            # A resume finishes the clarified constraint before the next question, along the graph's route: that route
            # owns the context loop, which a reading asking for more context needs.
            trace = _Trace(current, config)
            trace.add("resolve_semantic_gaps", "GROUNDING", [], None, "completion_reground", None, None)
            current["execution_trace"] = trace.events
            return {k: v for k, v in current.items() if k not in state or v != state[k]}
        rounds = dict(current.get("completion_rounds") or {})
        fingerprints = {cid: list(v) for cid, v in (current.get("completion_fingerprints") or {}).items()}
        # Refresh from the Grounder's current outcomes; accepted alternatives have already replaced theirs.
        gaps = [g for result in current.get("semantic_groundings") or [] for g in result.get("gaps", [])
                if result["status"] == "SEMANTIC_GAP"]
        # A gap reported earlier and never answered does not disappear because a later reading stopped mentioning it.
        def gap_key(gap):  # the question, not its answer options: role and parameter are part of it
            return (gap["constraint_id"], gap["kind"], gap.get("mention_id"), gap.get("phrase"), gap.get("role"),
                    json.dumps(gap.get("parameter"), sort_keys=True))
        reported = {gap_key(g) for g in gaps}
        for gap in state.get("semantic_gaps") or []:
            cid = gap["constraint_id"]
            # Attempted is not settled: a gap still open here was answered by nobody, whatever the ladder tried.
            if gap["kind"] != "VACUOUS_TARGET" and gap_key(gap) not in reported and cid in _by_id(current, "semantic_groundings"):
                subject = gap.get("phrase") or gap.get("detail") or gap["kind"]
                current.update(self._assume(current, cid, gap, "INTERPRETATION",
                    {"detail": clip_prose(f"A later reading no longer reports this open {gap['kind']}, and nobody "
                                          f"settled it: {subject}", MAX_TEXT)},
                    "MODEL_INFERENCE", origin="UNSETTLED_GAP", config=config))
        current["semantic_gaps"] = gaps
        for constraint in state.get("constraints") or []:
            cid = constraint["constraint_id"]
            own = [g for g in gaps if g["constraint_id"] == cid]
            if not own:
                # A GROUNDED reply dismissing a no_suitable_candidate mention is an auditable interpretation.
                grounding = _by_id(current, "semantic_groundings").get(cid)
                linking = _by_id(current, "ontology_linking_results").get(cid)
                if grounding and grounding["status"] == "GROUNDED" and linking:
                    for mention, link, decision in zip(linking["mentions"], linking["links"], linking["decisions"]):
                        explicit = (current.get("explicit_terms") or {}).get(cid, [])
                        # A mention the reading names immaterial (the requirement means the same without it)
                        # is not left out by assumption.
                        if link["outcome"] == "no_link" and decision["no_link_reason"] == "no_suitable_candidate" and not explicit \
                                and mention["mention_id"] not in grounding.get("immaterial_mentions", ()):
                            gap = {"gap_id": gap_id(cid, "MISSING_TERM", mention_id=mention["mention_id"])}
                            current.update(self._assume(current, cid, gap, "INTERPRETATION",
                                {"detail": f'The reading leaves out the unresolved mention "{mention["text"]}".'},
                                "MODEL_INFERENCE", origin="DISMISSED_UNRESOLVED_MENTION", config=config))
                if grounding and grounding["status"] in ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED"):
                    meaning = grounding["semantic_constraint"]
                    for mention, link in zip(linking["mentions"], linking["links"]):
                        if link["outcome"] == "linked" and set(link["entity_types"]) & set(PROPERTY_ENTITY_TYPES) \
                                and mention["mention_id"] not in grounding.get("immaterial_mentions", ()) \
                                and not reading_uses(meaning, link["uri"], _by_id(current, "ontology_contexts").get(cid)):
                            gap = {"gap_id": gap_id(cid, "MISSING_TERM", mention_id=mention["mention_id"])}
                            current.update(self._assume(current, cid, gap, "INTERPRETATION",
                                {"detail": f'The reading does not use the linked mention "{mention["text"]}".'},
                                "MODEL_INFERENCE", origin="UNUSED_LINKED_PROPERTY", config=config))
                    for value in unwritten_booleans(meaning["expression"], constraint.get("source_requirement") or constraint["text"],
                                                    _accounted_booleans(current, cid)):
                        gap = {"gap_id": gap_id(cid, "MISSING_VALUE", phrase=constraint["text"])}
                        current.update(self._assume(current, cid, gap, "VALUE",
                            {"value": {"lexical_form": value, "datatype": "BOOLEAN"}}, "MODEL_INFERENCE", origin="UNWRITTEN_BOOLEAN",
                            config=config))
                    # A configured target that makes the reading vacuous is a configured decision, not an
                    # Assumption: _completion_reasons keeps the result for review and the Review is derived from the
                    # current grounding and selection (text2shacl.review.semantic_reviews).
                continue
            if rounds.get(cid, 0) >= MAX_COMPLETION_ROUNDS:
                continue
            for gap in own:
                fingerprint = gap_fingerprint(gap)
                if fingerprint in fingerprints.get(cid, []):
                    continue
                if gap["kind"] == "AMBIGUOUS_INTERPRETATION" and cid not in _by_id(current, "constraint_grounding_inputs"):
                    continue  # An earlier gap invalidated this reading: its alternatives wait for the next one.
                trace = _Trace(current, config)
                trace.add("resolve_semantic_gaps", "GROUNDING", [cid], rounds.get(cid, 0), "completion_gap", None, None,
                          capture=lambda g=gap: {"output": g})
                current["execution_trace"] = trace.events
                clarification_kind = {"MISSING_TERM": "TERM", "MISSING_VALUE": "VALUE"}.get(gap["kind"])
                supplied = next((c for c in sorted(current.get("semantic_clarifications") or [],
                                key=lambda c: c["origin"] == "REQUEST", reverse=True)
                                if c["kind"] == clarification_kind and c.get("constraint_id") in (None, cid)
                                and (c["selector"].get("gap_id") == gap["gap_id"]
                                     or next(iter(c["selector"].values())) == gap.get("phrase"))), None)
                history = [h for h in current.get("interaction_history") or [] if h["constraint_id"] == cid]
                answered = any((current.get("semantic_interaction_bindings") or {}).get(h["interaction_id"], {}).get(
                    "fingerprint") == fingerprint for h in history)
                if gap["kind"] == "MISSING_TERM" and supplied and self._term_in_force(current, cid, gap, supplied):
                    # A person's term already in force is never applied again: no second record and
                    # no new context. The reading is retried once over the same links, spending the round as before.
                    fingerprints.setdefault(cid, []).append(fingerprint)
                    rounds[cid] = rounds.get(cid, 0) + 1
                    current.update(_invalidated(current, [cid], _PIPELINE_RECORDS.index("ontology_contexts")))
                    current["semantic_gaps"] = [g for g in current["semantic_gaps"] if g["gap_id"] != gap["gap_id"]]
                    trace = _Trace(current, config)
                    trace.add("resolve_semantic_gaps", "GROUNDING", [cid], rounds[cid], "completion_term_in_force", None, None,
                              capture=lambda g=gap: {"output": g})
                    current["execution_trace"] = trace.events
                    break
                if gap["kind"] == "MISSING_TERM" and not supplied and self._person_settled(current, cid, gap):
                    # The person's term stands: this reading goes to R3/R4, never to a rebinding, asked again or not.
                    fingerprints.setdefault(cid, []).append(fingerprint)
                    current.update(_settled_record(current, cid, constraint, gap, config))
                    continue
                if gap["kind"] == "MISSING_TERM" and not supplied and not answered:
                    came_of_it, update = self._link_revision(current, constraint, gap, config)
                    current.update(update)
                    if came_of_it == "REVISED":
                        rounds[cid] = rounds.get(cid, 0) + 1
                        if next(l for l in current["link_revision_log"][-1:])["new_link_id"] and _linked(current, cid, current["link_revision_log"][-1]["new_link_id"]):
                            current["semantic_gaps"] = [g for g in current["semantic_gaps"] if g["gap_id"] != gap["gap_id"]]
                        break  # The rest of this reading is stale: its gaps stay open for the next one.
                pending = None
                if self.interaction_mode == HITL and gap["kind"] != "VACUOUS_TARGET" and not supplied and not answered and len(history) < MAX_INTERACTIONS_PER_CONSTRAINT:
                    candidates = completion_candidates(_by_id(current, "ontology_linking_results")[cid],
                        graph=current["ontology_graph"], role=gap["role"], mention_id=gap["mention_id"], phrase=gap["phrase"],
                        nominated=gap["nominated"]) if gap["kind"] == "MISSING_TERM" else []
                    pending = semantic_gap_interaction(current["run_id"], next_interaction_sequence(current),
                                                       constraint, gap, candidates)
                    # a question only for what the run's review
                    # sensitivity would not let Text2SHACL assume (the same policy as the final checkpoint).
                    request = pending["request"]
                    if not asks(prospective_issue(request["request_type"], constraint_id=cid,
                                                  candidates=len(request["options"]), role=gap.get("role")),
                                self.review_sensitivity):
                        pending = None
                if pending is not None:
                    identifier = pending["request"]["interaction_id"]
                    current["semantic_interaction_bindings"] = {**(current.get("semantic_interaction_bindings") or {}),
                        identifier: {"gap_id": gap["gap_id"], "fingerprint": fingerprint}}
                    current.update(open_interaction(current, pending))
                    current.update(_suspended_drafts(current, pending))
                    recorder = _recorder_of(config)
                    if recorder:
                        recorder.interaction_event(interaction_trace_event("interaction_requested", pending["request"]))
                    current["completion_rounds"], current["completion_fingerprints"] = rounds, fingerprints
                    return {k: v for k, v in current.items() if k not in state or v != state[k]}
                fingerprints.setdefault(cid, []).append(fingerprint)
                rounds[cid] = rounds.get(cid, 0) + 1
                if gap["kind"] == "VACUOUS_TARGET":
                    current.update(self._automatic_target(current, cid, config))
                elif gap["kind"] == "MISSING_TERM" and supplied:
                    current.update(self._apply_term(current, cid, gap, supplied["answer"]))
                elif gap["kind"] == "MISSING_TERM":
                    considered, search = [], {}
                    try:
                        with _charging(config, cid):
                            revised, uri, source = best_effort_link(
                                _by_id(current, "ontology_linking_results")[cid], scope_text=constraint["text"],
                                graph=current["ontology_graph"], role=gap["role"], mention_id=gap["mention_id"],
                                phrase=gap["phrase"],
                                nominated=_carried_nominations(current, cid, gap) if CARRY_NOMINATIONS else gap["nominated"],
                                target=((_by_id(current, "ontology_target_selections").get(cid) or {}).get("selection") or {}).get("target"),
                                model=self._agents_of(config).get("completion_linker_model"),
                                shape_namespace=generation_options(current["request"].options).get("shape_namespace"),
                                considered=considered, search=search, require_evidence=True)
                    except LinkSelectionError as exc:
                        # The ontology has no term of this role, or none with evidence of meaning (see
                        # ontology_linker.BEST_EFFORT_EVIDENCE): the gap stays open, so R3/R4 take this constraint.
                        trace = _Trace(current, config)
                        trace.add("resolve_semantic_gaps", "GROUNDING", [cid], rounds[cid], "completion_gap_unresolved",
                                  None, None, message=clip_prose(str(exc), 300), capture=lambda g=gap: {"output": g})
                        current["execution_trace"] = trace.events
                        continue
                    current.update(self._link_changed(current, cid, revised, source="best_effort", config=config))
                    # The mention the Linker bound, also when the gap named only its phrase: so a later gap or a person's
                    # answer about that mention finds this decision (one issue, one record).
                    bound = current["link_revision_log"][-1]["mention_id"] or gap["mention_id"]
                    current.update(self._assume(current, cid, gap, "TERM",
                        {"term": {"iri": uri, "role": gap["role"], "mention_id": bound}}, source,
                        origin="BEST_EFFORT_TERM", config=config,
                        basis={**({"alternatives": considered} if considered else {}),
                               # chosen from a bounded list: how many were offered of how many.
                               **({"candidate_bound": dict(search)} if search.get("total", 0) > search.get("offered", 0)
                                  else {})} or None))
                elif gap["kind"] == "MISSING_VALUE":
                    value, source, basis = resolve_gap_value(gap, clarification=supplied,
                                                             evidence=_by_id(current, "ontology_contexts").get(cid),
                                                             domain_context=current["request"].domain_context)
                    if value is None:
                        continue
                    current["resolved_values"] = {**(current.get("resolved_values") or {}),
                                                  cid: [*(current.get("resolved_values") or {}).get(cid, []), value]}
                    current["semantic_groundings"] = [g for g in current.get("semantic_groundings") or [] if g["constraint_id"] != cid]
                    if not supplied:
                        current.update(self._assume(current, cid, gap, "VALUE", {"value": value}, source, origin="RESOLVED_GAP_VALUE",
                                                    basis=basis, config=config))
                else:
                    alternative = gap["alternatives"][0]
                    outcome = chosen_alternative(_by_id(current, "constraint_grounding_inputs")[cid], alternative)
                    current["semantic_groundings"] = _merged(current.get("semantic_groundings"), [cid],
                                                             [self._grounding_record(outcome)], _order(current))
                    current.update(self._assume(current, cid, gap, "INTERPRETATION",
                        {k: alternative[k] for k in ("alternative_id", "expression_sha256")}, "MODEL_INFERENCE",
                        origin="AUTOMATIC_ALTERNATIVE",
                        basis={"meaning_sha256": meaning_sha256(outcome["semantic_constraint"]["expression"])}, config=config))
                current["semantic_gaps"] = [g for g in current["semantic_gaps"] if g["gap_id"] != gap["gap_id"]]
                if rounds[cid] >= MAX_COMPLETION_ROUNDS or cid not in _by_id(current, "ontology_target_selections"):
                    break
        current["completion_rounds"], current["completion_fingerprints"] = rounds, fingerprints
        current.update(self._settle_targets(current, config))
        current.update(_settled_liveness(current))  # no stale decision stays active
        if current.get("execution_trace") == state.get("execution_trace"):
            trace = _Trace(current, config)
            trace.add("resolve_semantic_gaps", "GROUNDING", [], None, "not_applicable", None, None)
            current["execution_trace"] = trace.events
        return {k: v for k, v in current.items() if k not in state or v != state[k]}

    def _completion_router(self, state):
        if state.get("system_error"):
            return "hitl_draft_fallback"
        groundings = _by_id(state, "semantic_groundings")
        # Every productive round consumes a lifetime counter. Repeated or spent gaps go to R3/R4.
        missing = [cid for cid in _active(state) if cid not in groundings]
        return "initial_context" if missing else "plan"

    def _plan(self, state, config: RunnableConfig) -> dict:
        # DIRECT_SYNTHESIS_REQUIRED goes to the planner too, which SKIPS it
        # without planning: the SKIPPED record is where the validator finds a
        # direct synthesis of its decided meaning.
        groundings, plans = _by_id(state, "semantic_groundings"), _by_id(state, "constraint_plans")
        cids = [cid for cid in _active(state) if cid not in plans
                and (groundings.get(cid) or {}).get("status") in ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED")]
        # A planning stop (core_lowering_unavailable, structured_lowering_unavailable, invalid_semantic_ir)
        # stays the constraint's explicit failure, with its route provenance: never a reroute to Direct.
        return self._run_local(state, config, "plan", self._agents_of(config)["constraint_planner"], cids)

    def _planned(self, state, accept) -> List[str]:
        plans = _by_id(state, "constraint_plans")
        return [cid for cid in _active(state) if (plans.get(cid) or {}).get("status") == "PLANNED"
                and accept(plans[cid]["plan"])]

    def _generate_core(self, state, config: RunnableConfig) -> dict:
        # A generator's local failure is a compiler failure: it stops the constraint, never a reroute to Direct.
        return self._run_local(state, config, "generate_core", self._agents_of(config)["core_generator"],
                               self._planned(state, lambda plan: plan["implementation"] == "CORE"))

    def _generate_compiled_sparql(self, state, config: RunnableConfig) -> dict:
        return self._run_local(state, config, "generate_compiled_sparql", self._agents_of(config)["sparql_generator"],
                               self._planned(state, lambda plan: plan["implementation"] == "SPARQL"))


    def _direct_synthesis(self, state, config: RunnableConfig) -> dict:
        # Only what the grounder routed here (DIRECT_SYNTHESIS_REQUIRED, ``direct_route_admitted``); a grounding
        # stopped while still asking for context is not known to need this route, so never here.
        groundings, plans = _by_id(state, "semantic_groundings"), _by_id(state, "constraint_plans")
        results, inputs = _by_id(state, "direct_sparql_synthesis_results"), _by_id(state, "constraint_grounding_inputs")
        cids = [cid for cid in _active(state) if direct_route_admitted(groundings.get(cid), plans.get(cid),
                                                                      inputs.get(cid))
                and (cid not in results or results[cid]["status"] == "RETRIEVE_MORE_CONTEXT")]
        return self._run_local(state, config, "direct_synthesis", self._agents_of(config)["direct_sparql_synthesizer"], cids,
                               "DIRECT_SYNTHESIS", extra_view=_final_view(state, "DIRECT_SYNTHESIS"))

    def _validate(self, state, config: RunnableConfig) -> dict:
        plans, validations = _by_id(state, "constraint_plans"), _by_id(state, "constraint_validations")
        generated = _by_id(state, "ir_free_generation_results")  # the ablations' IR-free route (none in full)
        cids = [cid for cid in _active(state) if (cid in plans or cid in generated) and cid not in validations]
        return self._run_local(state, config, "validate", self._agents_of(config)["constraint_validator"], cids)

    def _criticise(self, state, config: RunnableConfig) -> dict:
        # Every validation gets its critique record; the critic itself answers
        # NOT_APPLICABLE, without a model call, for all but a validated direct synthesis.
        validations, critiques = _by_id(state, "constraint_validations"), _by_id(state, "constraint_critiques")
        cids = [cid for cid in _active(state) if cid in validations
                and (cid not in critiques or critiques[cid]["status"] == "RETRIEVE_MORE_CONTEXT")]
        return self._run_local(state, config, "criticise", self._agents_of(config)["constraint_critic"], cids, "CRITIC",
                               extra_view=_final_view(state, "CRITIC"))

    # -- recovery: the one budget per constraint, spent here only ------------------------------------

    def _spent(self, state, cid: str) -> int:
        return sum(a["constraint_id"] == cid for a in state.get("recovery_attempts") or [])

    def _repairable(self, state) -> Dict[str, tuple]:
        """Each active constraint whose artifact in force a correction may repair
        and whose recovery budget allows one more: (route, reason). A
        constraint keeps its route (no route fallback), so its
        corrections may spend the whole budget."""
        validations, critiques = _by_id(state, "constraint_validations"), _by_id(state, "constraint_critiques")
        found = {}
        for cid in _active(state):
            if self._spent(state, cid) >= self.config.recovery_max_retries:
                continue
            correction = _by_id(state, "constraint_corrections").get(cid) or {}
            if correction.get("status") == "FAILED" and correction.get("reason_code") == "semantics_not_implementable":
                continue  # its implementer found no implementation of the same meaning: correcting again is futile
            if cid in validations:
                route, reason = correction_eligibility(validations[cid], critiques.get(cid))
                if route is not None:
                    found[cid] = (route, reason)
        return found

    def _attempt(self, state, cid: str, mechanism: str, reason: str) -> dict:
        """One recovery attempt about to be made, and the check whose failure it answers:
        SHACL_PROFILE, VALIDATOR, CRITIC or SYNTHESIS (ORACLE, the decided IR's semantic cases, is historical: the
        former witness validator was retired)."""
        validation = _by_id(state, "constraint_validations").get(cid) or {}
        critique = _by_id(state, "constraint_critiques").get(cid) or {}
        failed = {c["layer"] for c in validation.get("checks") or [] if c["status"] == "FAIL"}
        origin = ("SHACL_PROFILE" if profile_failure(validation) else "VALIDATOR" if failed
                  else "CRITIC" if critique.get("status") == "REJECTED" else "SYNTHESIS")
        attempt = {"constraint_id": cid, "index": self._spent(state, cid) + 1, "mechanism": mechanism,
                   "reason_code": reason, "originating_check": origin,
                   "from_generation_mode": validation.get("generation_mode"),
                   "from_query_sha256": validation.get("artifact_query_sha256"), "outcome": "PENDING"}
        if origin == "SHACL_PROFILE":
            report = validation["profile_validation"]
            attempt["profile"] = {"scope": report["scope"], "profile_ids": sorted({v["profile_id"]
                                                                                   for v in report["violations"]}),
                                  "focus_nodes": sorted({v["focus_node"] or "" for v in report["violations"]})}
        return attempt

    def _step_recovery(self, attempt: dict) -> dict:
        """What a trace step records of the recovery attempt it is (SUMMARY)."""
        step = {"index": attempt["index"], "max_retries": self.config.recovery_max_retries,
                "mechanism": attempt["mechanism"], "reason_code": attempt["reason_code"],
                "originating_check": attempt["originating_check"]}
        if "profile" in attempt:
            step["profile"] = attempt["profile"]
        return step

    def _recovery_router(self, state) -> str:
        """After a re-evaluation: correct again while a constraint is repairable
        and has budget (each turn spends it, so the loop ends); then on."""
        if state.get("system_error"):
            return "finalize"
        linear = tuple(self.linear_nodes)
        return _RECOVERY_LOOP[0] if self._repairable(state) else linear[linear.index(_RECOVERY_LOOP[-1]) + 1]

    def _correct(self, state, config: RunnableConfig) -> dict:
        """One correction of each repairable constraint with budget left — its
        artifact in force, the latest corrected one after a correction — each a
        recovery attempt, whatever comes of it."""
        repairable = self._repairable(state)
        attempts = {cid: self._attempt(state, cid, f"CORRECT_{route}", reason)
                    for cid, (route, reason) in repairable.items()}
        update = self._run_local(state, config, "correct", self._agents_of(config)["corrector"], list(repairable),
                                 recovery={cid: self._step_recovery(a) for cid, a in attempts.items()})
        if update.get("system_error"):
            return update
        corrections = _by_id({"constraint_corrections": update.get("constraint_corrections") or []},
                             "constraint_corrections")
        stopped = {f["constraint_id"] for f in update.get("constraint_execution_failures") or []}
        for cid, attempt in attempts.items():
            attempt["outcome"] = ("OPERATIONAL_FAILURE" if cid in stopped
                                  else (corrections.get(cid) or {}).get("status") or "NO_RESULT")
        return {**update, "recovery_attempts": list(state.get("recovery_attempts") or []) + list(attempts.values())}

    def _corrected(self, state, record: str) -> List[str]:
        """Each active constraint whose latest correction produced an artifact
        that ``record`` (its validation, or its critique) is not yet about:
        what this turn of the recovery loop corrected, never an earlier turn's."""
        corrections, records = _by_id(state, "constraint_corrections"), _by_id(state, record)

        def about(cid):
            item = records.get(cid) or {}
            return (item.get("correction_version") if record == "constraint_validations"
                    else (item.get("trace") or {}).get("reevaluated_correction_version"))

        # By the correction's version (artifact, interpretation, IRIs, facts), never by its query alone — a
        # correction of the interpretation that keeps the query is checked and reviewed again like any other.
        return [cid for cid in _active(state) if (corrections.get(cid) or {}).get("status") == "CORRECTED"
                and corrections[cid].get("artifact") is not None
                and about(cid) != correction_version(corrections[cid])]

    def _revalidate_corrected(self, state, config: RunnableConfig) -> dict:
        cids = self._corrected(state, "constraint_validations")
        # The validator answers for the constraint's planning result; its earlier
        # validation is replaced by the one of the corrected artifact.
        return self._run_local(state, config, "revalidate_corrected", self._agents_of(config)["constraint_validator"], cids,
                               extra_view=lambda view, cid: {**view, "constraint_validations": []})

    def _reevaluate_corrected_critiques(self, state, config: RunnableConfig) -> dict:
        """Critique each corrected Direct implementation against the same decided meaning."""
        trace, order = _Trace(state, config), _order(state)
        directs, critiques = _by_id(state, "direct_sparql_synthesis_results"), _by_id(state, "constraint_critiques")
        directs.update(_by_id(state, "ir_free_generation_results"))  # the ablations' IR-free route (none in full)
        corrections, validations = _by_id(state, "constraint_corrections"), _by_id(state, "constraint_validations")
        cids = [cid for cid in self._corrected(state, "constraint_critiques")
                if (directs.get(cid) or {}).get("status") == "GENERATED"]
        # (Deterministic steps below; the model re-reviews are traced as SEMANTIC_REREVIEW agent calls.)
        rereviewed = [cid for cid in cids if corrections[cid].get("interpretation") is not None]
        new = []
        for cid in (c for c in cids if c not in rereviewed):
            try:
                after = reevaluate_critique(critiques[cid], corrections[cid]["artifact"], validations[cid])
                after["trace"]["reevaluated_correction_version"] = correction_version(corrections[cid])
            except (KeyError, ValueError) as exc:
                trace.add("reevaluate_corrected_critiques", None, [cid], None, "system_error", "inconsistent_state",
                          None)
                return {"system_error": {"node": "reevaluate_corrected_critiques", "agent": None,
                                         "type": "inconsistent_state", "message": f"{type(exc).__name__}: {exc}",
                                         "constraint_id": cid}, "execution_trace": trace.events}
            new.append(after)
            trace.add("reevaluate_corrected_critiques", None, [cid], None, new[-1]["status"], None, None,
                      capture=lambda c=cid, after=new[-1]: trace_capture.capture_reevaluation(
                          critiques[c], corrections[c]["artifact"], validations[c], after))
        if not cids:
            trace.add("reevaluate_corrected_critiques", None, [], None, "no_constraints", None, None)
        update = {"constraint_critiques": _merged(state.get("constraint_critiques"), [n["constraint_id"] for n in new],
                                                  new, order),
                  "execution_trace": trace.events}
        if not rereviewed:
            return update
        # The model re-review, one constraint at a time like any agent call (a backend failure stops that one).
        return self._run_local({**state, **update}, config, "reevaluate_corrected_critiques",
                               _Rereview(self._agents_of(config)["constraint_critic"]), rereviewed,
                               variant="SEMANTIC_REREVIEW")

    def _expansion_node(self, stage: str):
        rounds_limit = self.config.rounds()[stage]
        node = _LOOPS[stage][1]

        def expand(state, config: RunnableConfig) -> dict:
            """Each pending request of ``stage``: expanded once; or, already
            expanded (repeated) or out of rounds (exhausted), granted one final
            attempt without more context — and only if that attempt still asks,
            the constraint stops. GROUNDING: an expansion that brings
            no new evidence also grants the final attempt."""
            trace, order = _Trace(state, config), _order(state)
            results = _by_id(state, _CONTEXT_RESULTS[stage])
            contexts = _by_id(state, "ontology_contexts")
            rounds = {**(state.get("context_rounds") or {}).get(stage, {})}
            seen = {cid: list(prints) for cid, prints in
                    (state.get("context_request_fingerprints") or {}).get(stage, {}).items()}
            failures = list(state.get("constraint_execution_failures") or [])
            finals = list((state.get("context_final_attempts") or {}).get(stage) or [])
            expanded = []
            for cid in _retrieving(state, stage):
                request = results[cid]["retrieval_request"]
                fingerprint, done = _fingerprint(request), rounds.get(cid, 0)
                kind = ("CONTEXT_REQUEST_REPEATED" if fingerprint in seen.get(cid, [])
                        else "CONTEXT_ROUNDS_EXHAUSTED" if done >= rounds_limit else None)
                if kind and cid not in finals:  # no more context: the agent decides with what it has
                    finals.append(cid)
                    trace.add(node, stage, [cid], done, "final_attempt", None, None, message=kind.lower(),
                              scope="CONSTRAINT",
                              capture=lambda c=cid, r=request, f=fingerprint, d=done:
                              trace_capture.capture_expansion(stage, c, r, f, d, rounds_limit, contexts.get(c), None,
                                                              "final_attempt"),
                              provenance=trace_capture.decision_expansion(stage, request, done, kind,
                                                                       final_attempt_granted=True))
                    continue
                if kind:
                    failures.append({"constraint_id": cid, "stage": stage, "kind": kind,
                                     "reason_code": execution_failure_reason(stage, kind), "error_type": None,
                                     "detail": f"after {done} expansion(s); limit {rounds_limit}"})
                    trace.add(node, stage, [cid], done, kind.lower(), None, None,
                              message=failures[-1]["reason_code"], scope="CONSTRAINT",
                              capture=lambda c=cid, r=request, f=fingerprint, d=done, k=kind:
                              trace_capture.capture_expansion(stage, c, r, f, d, rounds_limit, contexts.get(c), None,
                                                              k.lower()),
                              provenance={**trace_capture.decision_expansion(stage, request, done, kind),
                                          "category": "FAILURE"})
                    continue
                started = time.perf_counter()
                try:
                    context, _ = expand_context(state["ontology_graph"], contexts[cid], request, self.registry,
                                                round=done + 1)
                except (KeyError, ValueError) as exc:
                    trace.add(node, stage, [cid], done, "system_error", "inconsistent_state", None)
                    return {"system_error": {"node": node, "agent": None, "type": "inconsistent_state",
                                             "message": f"the context request cannot be expanded: {exc}",
                                             "constraint_id": cid}, "execution_trace": trace.events}
                expanded.append(context)
                rounds[cid] = done + 1
                seen[cid] = seen.get(cid, []) + [fingerprint]
                # An expansion that brought no new fact or entity (by canonical fact identity) ends the
                # grounder's expansion: the evidence cannot grow by asking again, so its next attempt is final.
                granted = False
                if stage == "GROUNDING" and context["expansions"][-1]["no_new_evidence"] and cid not in finals:
                    finals.append(cid)
                    granted = True
                trace.add(node, stage, [cid], done + 1, "expanded", None, (time.perf_counter() - started) * 1000,
                          capture=lambda c=cid, r=request, f=fingerprint, d=done, after=context:
                          trace_capture.capture_expansion(stage, c, r, f, d, rounds_limit, contexts.get(c), after,
                                                          "expanded"),
                          provenance=trace_capture.decision_expansion(stage, request, done, "expanded", context,
                                                                   final_attempt_granted=granted))
            return {
                "ontology_contexts": _merged(state.get("ontology_contexts"), [c["constraint_id"] for c in expanded],
                                             expanded, order),
                "context_rounds": {**(state.get("context_rounds") or {}), stage: rounds},
                "context_request_fingerprints": {**(state.get("context_request_fingerprints") or {}), stage: seen},
                "context_final_attempts": {**(state.get("context_final_attempts") or {}), stage: finals},
                "constraint_execution_failures": _merged([], [], failures, order),
                "execution_trace": trace.events}

        return expand

    def _fallback_routes(self, state, config: RunnableConfig) -> dict:
        """The end of the structured routes. Each active GROUNDED
        constraint whose planned route (Core, compiled or synthesized SPARQL)
        ended without an approved artifact — after validation, critique and
        correction — stays a failure of that route: its plan, artifact,
        validation, critique and correction records stay where they are, and
        it never moves to the direct synthesizer (``direct_route_admitted``):
        its meaning is decided as structured IR, and an implementation failure
        is no reason to reinterpret the requirement from its words. Traced
        here with why the route ended (``_route_failure``), or that its
        recovery budget is spent; the last-resort HITL draft fallback decides
        what remains (``_undrafted``). Nothing is rerouted: the run goes on to
        integration."""
        trace = _Trace(state, config)
        groundings, plans = _by_id(state, "semantic_groundings"), _by_id(state, "constraint_plans")
        validations, critiques = _by_id(state, "constraint_validations"), _by_id(state, "constraint_critiques")
        corrections = _by_id(state, "constraint_corrections")
        ended = []
        for cid in _active(state):
            plan, validation = plans.get(cid) or {}, validations.get(cid)
            if (groundings.get(cid) or {}).get("status") != "GROUNDED" or plan.get("status") != "PLANNED" \
                    or is_approved(validation, critiques.get(cid)):
                continue
            reason = _route_failure(validation, corrections.get(cid))
            spent = self._spent(state, cid) >= self.config.recovery_max_retries
            ended.append(cid)
            trace.add("fallback_routes", None, [cid], None,
                      "recovery_budget_exhausted" if spent else "structured_route_failed", None, None,
                      message=(f"{plan['plan']['selection']}: {reason}"
                               + (f"; recovery budget {self.config.recovery_max_retries} spent" if spent else "")),
                      scope="CONSTRAINT")
        if not ended:
            trace.add("fallback_routes", None, [], None, "no_constraints", None, None)
        return {"execution_trace": trace.events}

    # -- SHACL-for-SHACL profiles, the Text2SHACL document, the merge ----------------------------------------

    @staticmethod
    def _artifact_in_force(state, cid: str) -> Optional[dict]:
        """The constraint's artifact in force: its latest correction's, else the generated one."""
        generated = None
        for key in ("core_artifacts", "sparql_artifacts"):
            generated = generated or _by_id(state, key).get(cid)
        for key in ("direct_sparql_synthesis_results", "ir_free_generation_results"):
            generated = generated or (_by_id(state, key).get(cid) or {}).get("artifact")
        return effective_artifact(generated, _by_id(state, "constraint_corrections").get(cid))

    def _validate_profiles(self, state, config: RunnableConfig) -> dict:
        """The effective SHACL-for-SHACL profiles on each artifact the validator
        (or its critic) approved, once per artifact: its verdict joins
        the validation record (``with_profile_report``). A violation makes the
        record INVALID, and the recovery loop answers it like any other failure,
        from the same budget, with the same decided meaning."""
        trace, order = _Trace(state, config), _order(state)
        validations, critiques = _by_id(state, "constraint_validations"), _by_id(state, "constraint_critiques")
        cids = [cid for cid in _active(state) if is_approved(validations.get(cid), critiques.get(cid))
                and not profile_checked(validations.get(cid))]
        if not self.validation_profiles or not cids:
            trace.add("validate_profiles", None, [], None, "no_profiles" if not self.validation_profiles
                      else "no_constraints", None, None)
            return {"execution_trace": trace.events}
        new = []
        for cid in cids:
            artifact, started = self._artifact_in_force(state, cid), time.perf_counter()
            if artifact is None:
                trace.add("validate_profiles", None, [cid], None, "system_error", "inconsistent_state", None)
                return {"system_error": {"node": "validate_profiles", "agent": None, "type": "inconsistent_state",
                                         "message": "an approved constraint without an artifact in force",
                                         "constraint_id": cid}, "execution_trace": trace.events}
            report = profile_report(artifact["graph"], artifact["root_shape_iri"], self.validation_profiles,
                                    implementation=artifact["implementation"])
            new.append(with_profile_report(validations[cid], report))
            trace.add("validate_profiles", None, [cid], None, report["status"], None,
                      (time.perf_counter() - started) * 1000, scope="CONSTRAINT",
                      capture=lambda r=report: {"output": {"profile_validation": r}})
        return {"constraint_validations": _merged(state.get("constraint_validations"),
                                                  [n["constraint_id"] for n in new], new, order),
                "execution_trace": trace.events}

    def _document_ready(self, state) -> bool:
        """The Text2SHACL document is complete, serialized and passed the internal final validation."""
        return can_emit(state.get("integration_result"), state.get("serialization_result"),
                        state.get("final_document_validation"), system_error=state.get("system_error"),
                        execution_failures=state.get("constraint_execution_failures") or [])

    def _recoverable(self, state, cids) -> List[str]:
        """Of ``cids`` (whose records were just marked), those the recovery loop can still help: a correction
        with budget left."""
        repairable = self._repairable(state)
        return [cid for cid in cids if cid in repairable]

    def _document_failure(self, state, trace, node: str, scope: str, graph: Graph, owned: Dict[str, List[dict]],
                          terminal: List[str], report: dict) -> dict:
        """A document (Text2SHACL's, or the merged one) failed: the violations its constraints own go into their
        records (the same recovery as an artifact's); a document recovery round follows when every violation
        is owned, at least one owner can still be recovered, and the rounds (at most the budget) allow it."""
        order, validations = _order(state), _by_id(state, "constraint_validations")
        roots = (state["integration_result"]["report"] or {}).get("shape_iris") or {}
        marked = [with_profile_report(validations[cid], profile_report(
            graph, roots[cid], self.validation_profiles, scope, results=results,
            implementation=validations[cid].get("implementation") or "SPARQL"))
            for cid, results in sorted(owned.items())]
        update = {"constraint_validations": _merged(state.get("constraint_validations"),
                                                    [m["constraint_id"] for m in marked], marked, order)}
        rounds = state.get("document_recovery_rounds") or 0
        after = {**state, **update}
        pending = [] if terminal or rounds >= self.config.recovery_max_retries else self._recoverable(after,
                                                                                                    sorted(owned))
        outcome = "recovery_round" if pending else "terminal"
        trace.add(node, None, sorted(owned), None, outcome, None, None, scope="RUN",
                  message="; ".join(terminal) or None, capture=lambda: {"output": report})
        return {**update, "document_recovery": {"pending": pending, "scope": scope},
                "document_recovery_rounds": rounds + (1 if pending else 0), "execution_trace": trace.events}

    def _validate_document_profiles(self, state, config: RunnableConfig) -> dict:
        """The effective profiles on the whole Text2SHACL document (rules across shapes), once it is complete and
        valid. Each violation is attributed to the constraint whose shapes hold its focus node; one no
        constraint owns cannot be recovered."""
        trace = _Trace(state, config)
        if not self._document_ready(state) or not self.validation_profiles:
            trace.add("validate_document_profiles", None, [], None,
                      "not_applicable" if self.validation_profiles else "no_profiles", None, None)
            return {"document_profile_validation": None, "document_recovery": None, "execution_trace": trace.events}
        document = Graph().parse(data=state["serialization_result"]["turtle_bytes"].decode("utf-8"), format="turtle")
        results = run_profiles(document, self.validation_profiles)
        roots = state["integration_result"]["report"]["shape_iris"]
        owned, orphans = attribute(document, roots, results)
        report = {"scope": "DOCUMENT", "status": "FAIL" if owned or orphans else "PASS",
                  "profile_ids": [p.profile_id for p in self.validation_profiles],
                  "violations": [public(r) for r in results if r["severity"] == "Violation"],
                  "warnings": [public(r) for r in results if r["severity"] != "Violation"],
                  "owners": {cid: len(items) for cid, items in sorted(owned.items())},
                  "unowned": len(orphans)}
        if report["status"] == "PASS":
            trace.add("validate_document_profiles", None, [], None, "PASS", None, None, affected=_order(state))
            return {"document_profile_validation": report, "document_recovery": None, "execution_trace": trace.events}
        terminal = [f"{len(orphans)} violation(s) no constraint owns"] if orphans else []
        return {**self._document_failure(state, trace, "validate_document_profiles", "DOCUMENT", document, owned,
                                         terminal, report), "document_profile_validation": report}



    def _integrate(self, state, config: RunnableConfig) -> dict:
        trace = _Trace(state, config)
        pending = [(stage, cid) for stage in CONTEXT_STAGES for cid in _retrieving(state, stage)]
        if pending:  # every loop ends in a result or a recorded failure before integration
            trace.add("integrate", None, sorted({cid for _, cid in pending}), None, "system_error",
                      "pending_context_request", None)
            return {"system_error": {"node": "integrate", "agent": None, "type": "pending_context_request",
                                     "message": f"context requests still pending: {pending}",
                                     "constraint_id": pending[0][1]}, "execution_trace": trace.events}
        return self._global(state, config, "integrate", self._integrator(), "integration_result", "integration_error")

    def _integrator(self) -> IntegratorAgent:
        """The Integrator of this workflow: complete-only, approving by the Generation verdicts (``full``)."""
        return IntegratorAgent()

    def _serialize(self, state, config: RunnableConfig) -> dict:
        agent = SerializerAgent(self.registry, {"domain_prefixes": dict(state.get("domain_prefixes") or {})})
        return self._global(state, config, "serialize", agent, "serialization_result", "serialization_error")

    def _validate_document(self, state, config: RunnableConfig) -> dict:
        return self._global(state, config, "validate_document", FinalDocumentValidatorAgent(), "final_document_validation",
                            "final_document_validation_error")

    def _global(self, state, config, node, agent, result_key, error_key) -> dict:
        trace, started = _Trace(state, config), time.perf_counter()
        update = agent(state)
        elapsed = (time.perf_counter() - started) * 1000
        error = update.get(error_key)
        if error:
            trace.add(node, None, [], None, "system_error", error["type"], elapsed, message=error.get("message"),
                      scope="RUN", capture=lambda: trace_capture.capture_global(node, state, update))
            return {**update, "execution_trace": trace.events,
                    "system_error": {"node": node, "agent": agent.name, "type": error["type"],
                                     "message": error.get("message") or "",
                                     "constraint_id": error.get("constraint_id")}}
        trace.add(node, None, [], None, str(update[result_key]["status"]), None, elapsed, affected=_order(state),
                  capture=lambda: trace_capture.capture_global(node, state, update))
        return {**update, "execution_trace": trace.events}

    def _drafts_disabled(self, state, config: RunnableConfig) -> dict:
        """A workflow without the HITL draft fallback (``drafts_enabled`` False): no draft, no model call, no Understanding
        or IR step re-run. Each constraint the draft policy would have drafted keeps its normal-path outcome, recorded
        once (per outcome) as NOT_GENERATED ``DRAFT_FALLBACK_DISABLED``; the other decisions are the gate's own."""
        trace = _Trace(state, config)
        with _noting_drafts() as notes:
            needed = dict(_undrafted(state))
        last = {d["constraint_id"]: d for d in state.get("draft_decisions") or []}
        new = []
        for note in notes:
            cid = note["constraint_id"]
            if cid in needed:
                note = {**note, "decision": "NOT_GENERATED", "reason": "DRAFT_FALLBACK_DISABLED",
                        "normal_path_outcome": needed[cid]}
            prev = last.get(cid) or {}
            if (prev.get("decision"), prev.get("reason"), prev.get("normal_path_outcome")) == \
                    (note["decision"], note["reason"], note.get("normal_path_outcome")):
                continue
            new.append({**note, "stage": "hitl_draft_fallback"})
        trace.add("hitl_draft_fallback", None, sorted(needed), None,
                  "disabled_by_workflow" if needed else "no_constraints", None, None)
        update = {"execution_trace": trace.events}
        if new:
            update["draft_decisions"] = [*(state.get("draft_decisions") or []), *new]
        return update

    def _hitl_draft_fallback(self, state, config: RunnableConfig) -> dict:
        if not self.drafts_enabled:
            return self._drafts_disabled(state, config)
        from text2shacl.understanding.grounding.grounding_input import build_constraint_grounding_input, authorized_terms
        from text2shacl.understanding.grounding.semantic_completion import vacuous_target
        from text2shacl.generation.planning.planner import plan_constraint
        from text2shacl.generation.core_generator import generate_core_artifact
        from text2shacl.understanding.grounding.registry_classification import classify
        from text2shacl.inference.agent_io import requirement_key
        current, drafts = dict(state), list(state.get("hitl_drafts") or [])
        agent = self._agents_of(config)["hitl_draft_fallback"]
        with _noting_drafts() as notes:  # The branch the policy took for each constraint (observational)
            needed = _undrafted(state)
        empty = {"stage": "hitl_draft_fallback", "draft_status": None, "draft_path": None, "draft_reason_code": None,
                 "r4_outcome": None}
        decisions = {d["constraint_id"]: {**d, **empty} for d in notes}
        for cid, outcome in needed:  # what is drafted is ``_undrafted``'s answer, whatever was noted
            decisions[cid] = {**_generated_decision(cid, outcome), **empty}
        for cid, outcome in needed:
            mark = _call_mark(config)
            constraint = _by_id(current, "constraints")[cid]
            linking = _by_id(current, "ontology_linking_results").get(cid)
            if linking is None:
                linking = degraded_linking_result(constraint, graph=current["ontology_graph"])
                current["ontology_linking_results"] = _merged(current.get("ontology_linking_results"), [cid], [linking], _order(current))
            selection = _by_id(current, "ontology_target_selections").get(cid)
            if selection is None or selection["selection"]["target"] is None:
                current.update(self._automatic_target(current, cid, config))
            for mention, link, decision in zip(list(linking["mentions"]), list(linking["links"]), list(linking["decisions"])):
                if link["outcome"] != "no_link" or decision["no_link_reason"] != "no_suitable_candidate":
                    continue
                role = {"CLASS": "class", "INDIVIDUAL": "individual"}.get(mention["expected_kind"], "property")
                gap = {"gap_id": gap_id(cid, "MISSING_TERM", mention_id=mention["mention_id"]), "mention_id": mention["mention_id"],
                       "phrase": mention["text"]}
                matching_gap = next((g for g in current.get("semantic_gaps") or []
                    if g["constraint_id"] == cid and g["kind"] == "MISSING_TERM"
                    and g.get("mention_id") == mention["mention_id"] and g.get("role") == role), None)
                if self._person_settled(current, cid, gap):
                    continue
                try:
                    # The run's shape namespace is reserved here too (before, a draft could bind a shape IRI).
                    # R3 binds only a term with evidence of meaning, the
                    # same contract as R1 (the matching gap's nominations, or a term the mention names). Without it the
                    # mention stays no_link: a candidate is not a selected mapping (the gap Review shows suggestions).
                    linking, iri, source = best_effort_link(linking, scope_text=constraint["text"], graph=current["ontology_graph"],
                        role=role, mention_id=mention["mention_id"], phrase=mention["text"],
                        **({"nominated": (matching_gap or {}).get("nominated", []), "require_evidence": True}
                           if R3_REQUIRES_EVIDENCE else {}), model=None,
                        shape_namespace=generation_options(current["request"].options).get("shape_namespace"))
                except LinkSelectionError as exc:
                    if R3_REQUIRES_EVIDENCE:
                        trace = _Trace(current, config)
                        trace.add("hitl_draft_fallback", "GROUNDING", [cid], None, "completion_gap_unresolved",
                                  None, None, message=clip_prose(str(exc), 300),
                                  capture=lambda g=matching_gap or gap: {"output": g})
                        current["execution_trace"] = trace.events
                    continue
                current.update(_invalidated(current, [cid], _PIPELINE_RECORDS.index("ontology_target_selection_errors")))
                current.update(_fallback_revision(current, cid, mention["mention_id"], link, decision, linking, config))
                current["ontology_linking_results"] = _merged(current.get("ontology_linking_results"), [cid], [linking], _order(current))
                current.update(self._assume(current, cid, gap, "TERM",
                    {"term": {"iri": iri, "role": role, "mention_id": mention["mention_id"]}}, source, origin="FALLBACK_TERM",
                    config=config))
            selection = _by_id(current, "ontology_target_selections").get(cid)
            if selection is None or selection["selection"]["target"] is None:
                decisions[cid].update(decision="NOT_GENERATED", reason="NO_TARGET")
                continue
            terms = configured_terms(current["request"], current["run_id"])
            def source_input():
                return build_constraint_grounding_input(constraint=constraint, linking_result=linking,
                    target_selection=_by_id(current, "ontology_target_selections")[cid], configured_terms=terms,
                    explicit_terms=(current.get("explicit_terms") or {}).get(cid, []))
            source = source_input()
            # R3 drafts only from existing authority; a property ranked against the whole constraint text is no
            # evidence of meaning (R1 rejects "named elsewhere in the constraint"), so it no longer authorizes one. The
            # legacy ladder (FALLBACK_PROPERTY) runs only with R3_REQUIRES_EVIDENCE off (frozen comparisons).
            if not R3_REQUIRES_EVIDENCE and not any(set(t["entity_types"]) & set(PROPERTY_ENTITY_TYPES)
                                                    or t.get("role") == "property" for t in authorized_terms(source)):
                known = {l["link_id"] for l in linking["links"]}
                linking, iri, found = best_effort_link(linking, scope_text=constraint["text"], graph=current["ontology_graph"],
                                                       role="property", phrase=constraint["text"], model=None,
                                                       shape_namespace=generation_options(current["request"].options).get("shape_namespace"))
                added = next(l for l in linking["links"] if l["link_id"] not in known)
                current.update(_fallback_revision(current, cid, added["mention_id"], None, None, linking, config))
                current.update(_invalidated(current, [cid], _PIPELINE_RECORDS.index("ontology_target_selection_errors")))
                current["ontology_linking_results"] = _merged(current.get("ontology_linking_results"), [cid], [linking], _order(current))
                current.update(self._assume(current, cid, {"gap_id": gap_id(cid, "MISSING_TERM", phrase=constraint["text"])},
                    "TERM", {"term": {"iri": iri, "role": "property", "mention_id": None}}, found, origin="FALLBACK_PROPERTY",
                    config=config))
                source = source_input()
            # A fresh context must be produced by its owner when completion changed the authority.
            if cid not in _by_id(current, "ontology_contexts"):
                with _charging(config, cid):
                    answered = self._agents_of(config)["ontology_context"](_view(current, cid))
                if answered.get("ontology_contexts"):
                    current["ontology_contexts"] = _merged(current.get("ontology_contexts"), [cid], answered["ontology_contexts"], _order(current))
            current["constraint_grounding_inputs"] = _merged(current.get("constraint_grounding_inputs"), [cid], [source], _order(current))
            with _charging(config, cid):
                record = agent({**current, "hitl_draft_constraint_ids": [cid], "normal_path_outcomes": {cid: outcome}})["hitl_drafts"][0]
            if record["status"] == "DRAFTED" and not faithfulness_floor(record.get("artifact") or {}):
                record = {**record, "status": "FAILED", "artifact": None, "reason_code": "faithfulness_floor"}
            path, r4_outcome = "R3", None
            if record["status"] != "DRAFTED":
                # R4 reads only what its bounded domain covers (``r4_reading``): outside it, it abstains.
                meaning, unsupported = r4_reading(source)
                if meaning and vacuous_target(meaning):
                    current.update(self._automatic_target(current, cid, config))
                    source = source_input()
                    current["constraint_grounding_inputs"] = _merged(current.get("constraint_grounding_inputs"), [cid], [source], _order(current))
                    meaning, unsupported = r4_reading(source)
                r4_outcome = "ABSTAINED" if not meaning and not unsupported else None  # no reading in its domain
                if unsupported:
                    path, r4_outcome = "R4", "UNSUPPORTED"
                    refusal = [{"code": R4_UNSUPPORTED, "detail": clip_prose("R4 abstains: " + unsupported, 300)}]
                    record = {**record, "status": "FAILED", "reason_code": R4_UNSUPPORTED, "detail": refusal[0]["detail"],
                              "trace": {**record["trace"], "r3_outcome": record.get("reason_code"),
                                        "r4_admission_failures": refusal}}
                if meaning:
                    plan = plan_constraint(meaning, classify(meaning, self.registry), self.registry,
                                           {"implementation_preference": "AUTO"})
                    generation = generation_options(current["request"].options)
                    artifact = generate_core_artifact(plan, generation["shape_namespace"], requirement_key(current["request"]),
                                                      generation.get("shape_prefix"))
                    configured = _by_id(current, "ontology_target_selections")[cid]["selection"]["source"] == "configured"
                    # R4's draft has R3's admission: the authority of its own reading (the owner's check that its focus
                    # is the selection's target and its terms authorized), never its mere floor.
                    try:
                        target, _, authorized = draft_evidence(source, _by_id(current, "ontology_contexts").get(cid) or {},
                                                               {"semantic_constraint": meaning})
                    except InconsistentTarget as exc:
                        refused = [{"code": "target_mismatch", "detail": clip_prose(str(exc), 300)}]
                    else:
                        refused = draft_admission(artifact, text=constraint["text"], target=target, authorized=authorized,
                                                  allow_vacuous_target=configured)
                    path, r4_outcome = "R4", "REFUSED" if refused else "DRAFTED"
                    if refused:
                        record = {**record, "status": "FAILED", "reason_code": refused[0]["code"],
                                  "detail": clip_prose("R4 not admitted: " + "; ".join(f["detail"] for f in refused),
                                                       300),
                                  "trace": {**record["trace"], "r3_outcome": record.get("reason_code"),
                                            "r4_admission_failures": refused}}
                    else:
                        record = {**record, "status": "DRAFTED", "artifact": artifact, "artifact_valid": True,
                                  "trace": {**record["trace"], "r3_outcome": record.get("reason_code")}, "reason_code": None, "generation_mode": "HITL_DRAFT_FALLBACK",
                                  "summary": "Deterministic cardinality interpretation (R4)."}
                        # R4's own reading replaces the readings and values the normal path had assumed
                        # (retired, on the history). The R4 draft itself is a fallback draft, not an Assumption: its
                        # Review is the draft's (text2shacl.review.semantic_reviews).
                        current.update(_retiring(current, [a for a in current.get("semantic_assumptions") or []
                                                           if a["constraint_id"] == cid and a["kind"] in ("VALUE", "INTERPRETATION")],
                                                 "REPLACED_BY_DRAFT"))
            else:
                for value in record.get("assumed_values", []):
                    current.update(self._assume(current, cid,
                        {"gap_id": gap_id(cid, "MISSING_VALUE", phrase=constraint["text"])},
                        "VALUE", {"value": value}, "MODEL_INFERENCE", origin="DRAFT_VALUE", config=config))
                # The R3 draft itself is a fallback draft, not an Assumption (its Review is the draft's);
                # a value it assumed is one (DRAFT_VALUE, above).
            drafts = [d for d in drafts if d["constraint_id"] != cid] + [record]
            decisions[cid].update(draft_status=record["status"], draft_path=path, r4_outcome=r4_outcome,
                                  draft_reason_code=record.get("reason_code"))
            trace = _Trace(current, config)
            trace.add("hitl_draft_fallback", None, [cid], None, "completion_fallback", None, None,
                      message=record.get("reason_code"), scope="CONSTRAINT", capture=lambda r=record: {"output": draft_records([r])[0]},
                      provenance=trace_capture.decision_draft(decisions[cid], _calls_since(config, mark)))
            current["execution_trace"] = trace.events
        if not needed:
            trace = _Trace(current, config)
            trace.add("hitl_draft_fallback", None, [], None, "not_applicable", None, None)
            current["execution_trace"] = trace.events
        current["hitl_drafts"] = drafts
        current["draft_decisions"] = [*(state.get("draft_decisions") or []), *decisions.values()]
        return {k: v for k, v in current.items() if k not in state or v != state[k]}

    def _finalize(self, state, config: RunnableConfig) -> dict:
        recorder, error = _recorder_of(config), state.get("system_error")
        if recorder is not None and error:  # the last step of a stopped run says why it stopped
            recorder.add_step("finalize", outcome="system_error", error_type=error["type"],
                              error_message=error["message"], error_scope="RUN", local=False,
                              constraint_ids=[error["constraint_id"]] if error.get("constraint_id") else [],
                              capture=lambda: {"output": {"system_error": error}})
        update = self._hitl_draft_fallback(state, config) if _undrafted(state) else _gate_recorded(state)
        # The active Assumptions are those still in the current lineage; the others are retired, on the history.
        update.update(_settled_liveness({**state, **update}, final=True))
        # which active Assumptions are material to the final contributions (status and Reviews read the same).
        update.update(self._materiality({**state, **update}))
        current = {**state, **update}
        # the final review checkpoint (hitl). Before any result, the run
        # asks a person about the first actionable Review the policy left a REVIEW that nobody was asked about yet; the
        # answer goes back to the decision's owner, and the run finishes (or asks again) from there.
        # the question is asked over the composed document — the one the run would deliver were
        # it to finish now — and shows the decision's fragment of it; the run's accepted composition plans are kept, so
        # an identical composition request (contributions unchanged by the answer) is the same document, with no call.
        plans = None
        if self.interaction_mode == HITL and not current.get("system_error"):
            plans = dict(current.get("composition_plans") or {})
            checkpoint = self._review_checkpoint(current, config, artifact_of=lambda decision: self._checkpoint_artifact(
                current, config, plans, decision))
            if checkpoint:
                return {**update, **checkpoint, "composition_plans": plans}
        result = self._result(current, present=self._presenter(config), composer=self._composer(config, plans))
        meter = ((config or {}).get("configurable") or {}).get("budget")
        if meter is not None:  # every call of the run, finalize's own (a draft, a Review's wording) included
            result.details["model_call_log"] = meter.call_log()
            result.details["model_call_refusals"] = meter.refusal_log()
        reviews = (result.details or {}).get("reviews") or []
        if recorder is not None and "review_audit" in (result.details or {}):
            audit = result.details["review_audit"]
            shown = (result.details or {}).get("review_presentations") or []
            recorder.add_step("explain_reviews", outcome="reviews", local=False,
                              constraint_ids=sorted({r["constraint_id"] for r in reviews}),
                              capture=lambda: {"output": {"reviews": reviews, "review_audit": audit,
                                                          "review_presentations": shown}})
        final = {**update, "semantic_reviews": reviews, "generation_result": result}
        # The run's per-phase records (Understanding / Generation / Composition), projected from the final state
        # once, here; ``runtime.persistence`` writes each to its own file. Observational: no decision reads it.
        result.details["phase_records"] = phase_records({**current, **final})
        if plans is not None:
            final["composition_plans"] = plans
        return final

    def _checkpoint_artifact(self, state, config, plans, decision) -> dict:
        """The final checkpoint's view of the composed document for one decision: the document
        the run would deliver now, composed by the run's Document Composer (its plan kept in ``plans``), and the
        decision's fragments read from it exactly as delivered (text2shacl.review.presentation) — by code, no ReviewAgent
        call. A fragment that cannot be shown truthfully is not shown: the localization says why, and the question is
        still asked. Returns {"public": the ReviewArtifact a person reads, "binding": the digests the answer is checked
        against}."""
        from text2shacl.review.presentation import NotLocalized, StaleSource, delivered_view, fragment_candidates, review_source
        capture: Dict[str, Any] = {}
        result = self._result(state, present=None, composer=self._composer(config, plans), capture=capture)
        built, cid = capture["review"], decision["constraint_id"]
        composed = built.get("composition") is not None
        review = next((r for r in (result.details or {}).get("reviews") or ()
                       if r["issue_key"] == decision["issue_key"]), None)
        fragments, localization = [], "NO_ARTIFACT"
        if review is not None:
            try:
                source = review_source(review, built["items"], built["graphs"])
                view = delivered_view(built.get("composition"), cid)
                if view is not None:
                    source = {**source, "delivered": view}
                fragments = fragment_candidates(review, source, prefixes=built["prefixes"])
                localization = "LOCALIZED" if fragments else "NO_ARTIFACT"
            except NotLocalized:
                fragments, localization = [], "NOT_LOCALIZED"
            except (StaleSource, KeyError, TypeError, ValueError):
                fragments, localization = [], "STALE_SOURCE"
        document = review_sha256(result.shape) if result.shape else hashlib.sha256(b"").hexdigest()
        graph = built["graphs"].get(cid)
        public = {"document_sha256": document, "composition": "COMPOSED" if composed else "UNCOMPOSED",
                  "localization": localization,
                  "fragments": [{key: fragment.get(key) for key in ("fragment_id", "label", "shape_iri", "localization",
                                                                    "format", "text", "truncated")}
                                for fragment in fragments]}
        return {"public": public, "binding": {"document_sha256": document, "composition": public["composition"],
                                              "localization": localization,
                                              "fragment_ids": [f["fragment_id"] for f in fragments],
                                              "artifact_sha256": review_digest(graph) if graph is not None else None}}

    def _review_checkpoint(self, state, config, artifact_of=None) -> Optional[dict]:
        """The update suspending the run on the final review checkpoint's next question, or None. Asked: an admitted
        Review the uncertainty policy left a REVIEW, of a kind a person can confirm or correct
        (``REVIEW_CHECKPOINT_KINDS``), on Text2SHACL's own decision about an approved artifact (never a draft), whose issue was
        never asked, while its constraint has questions left (``MAX_INTERACTIONS_PER_CONSTRAINT``, shared with the
        decision points): bounded, and never twice about the same decision."""
        asked = {b["issue_key"] for b in (state.get("review_interaction_bindings") or {}).values()}
        constraints = _by_id(state, "constraints")
        history = state.get("interaction_history") or []
        gaps = {a["assumption_id"]: a["gap_id"] for a in state.get("semantic_assumptions") or []}
        for decision in state.get("uncertainty_decisions") or []:
            cid = decision["constraint_id"]
            if decision["outcome"] != REVIEW or decision["kind"] not in REVIEW_CHECKPOINT_KINDS \
                    or decision["source_kind"] != "ASSUMPTION" or decision.get("not_assumable") == "UNVERIFIED_DRAFT" \
                    or decision["issue_key"] in asked or cid not in constraints \
                    or sum(h["constraint_id"] == cid for h in history) >= MAX_INTERACTIONS_PER_CONSTRAINT:
                continue
            # the decision's part of the composed document, when the run composes one.
            artifact = artifact_of(decision) if artifact_of is not None else None
            pending = review_checkpoint_interaction(state["run_id"], next_interaction_sequence(state), constraints[cid],
                                                    decision, artifact["public"] if artifact else None)
            identifier = pending["request"]["interaction_id"]
            update = {"review_interaction_bindings": {**(state.get("review_interaction_bindings") or {}), identifier: {
                "issue_key": decision["issue_key"], "constraint_id": cid, "kind": decision["kind"],
                "assumption_ids": list(decision["assumption_ids"]),
                "gap_ids": [gaps[i] for i in decision["assumption_ids"] if i in gaps],
                "proposed": copy.deepcopy(decision["proposed"]),
                # the policy's assessment as the question is asked (decision-time
                # features: nothing the answer reveals can leak into a later calibration dataset).
                "decision_time": decision_time(decision),
                **({"presented": artifact["binding"]} if artifact else {})}}, **open_interaction(state, pending)}
            recorder = _recorder_of(config)
            if recorder:
                recorder.interaction_event(interaction_trace_event("interaction_requested", pending["request"]))
            return update
        return None

    def _review_answer(self, state, decision) -> dict:
        """What a person's answer at the final review checkpoint does.
        CONFIRM: the decision becomes the person's — its Assumptions retire (RESOLVED_BY_PERSON), nothing is regenerated.
        I DON'T KNOW (decline): the decision is delegated back to Text2SHACL — kept as an internal Assumption when the policy
        admits it (USER_DELEGATED), else it stays a Review; never asked again. CORRECT (select an alternative, or provide
        a term or a value): applied by the decision's owner (the Ontology Linker for a term, the Target Selector for a
        target, the Semantic Grounder for a value), which drops what rested on the old decision for that constraint
        only, so only it is regenerated and validated again. Every answer is recorded in ``review_resolutions``."""
        cid = decision["constraint_id"]
        bound = (state.get("review_interaction_bindings") or {}).get(decision["interaction_id"])
        active = {a["assumption_id"]: a for a in state.get("semantic_assumptions") or []}
        if not bound or not all(i in active for i in bound["assumption_ids"]):
            raise InteractionRefused("stale_interaction", "semantic_assumptions", "the reviewed decision changed")
        presented = bound.get("presented") or {}
        if presented.get("artifact_sha256") is not None:  # never an answer applied over SHACL other than what was shown
            graph = self._review(state, False, "", False)["graphs"].get(cid)
            if graph is None or review_digest(graph) != presented["artifact_sha256"]:
                raise InteractionRefused("stale_interaction", "artifact", "the reviewed artifact is no longer the one "
                                                                          "the question showed")
        settled = [active[i] for i in bound["assumption_ids"]]
        kind, proposed = bound["kind"], bound["proposed"]
        action = decision["action"]
        response = {"confirm": "CONFIRMED", "decline": "DELEGATED"}.get(action, "CORRECTED")
        resolution = {"interaction_id": decision["interaction_id"], "issue_key": bound["issue_key"], "constraint_id": cid,
                      "kind": kind, "response": response, "assumption_ids": list(bound["assumption_ids"])}
        if presented:  # which composed document the person answered over
            resolution["presented_document_sha256"] = presented["document_sha256"]
        update: Dict[str, Any] = {}
        if action == "confirm":
            update = _retiring(state, settled, "RESOLVED_BY_PERSON", decision["interaction_id"])
        elif action in ("select", "provide"):
            try:
                update, correction = self._review_correction(state, cid, kind, proposed, bound, decision)
            except (ValueError, KeyError, TypeError) as exc:
                raise InteractionRefused("invalid_response", "supplied", str(exc)) from exc
            resolution["correction"] = correction
            still = {a["assumption_id"] for a in ({**state, **update}.get("semantic_assumptions") or [])}
            update.update(_retiring({**state, **update}, [a for a in settled if a["assumption_id"] in still],
                                    "RESOLVED_BY_PERSON", decision["interaction_id"]))
        update["review_resolutions"] = [*(state.get("review_resolutions") or []), resolution]
        trace = _Trace({**state, **update})
        trace.add("finalize", "REVIEW", [cid], None, f"review_{response.lower()}", None, None)
        update["execution_trace"] = trace.events
        return update

    def _review_correction(self, state, cid, kind, proposed, bound, decision) -> tuple:
        """(the update, the correction as recorded) of a CORRECT answer, through the decision's owner. Raises ValueError
        for an answer the owner refuses."""
        supplied = (decision.get("supplied") or {})
        clarification = {"clarification_id": clarification_id(interaction_id=decision["interaction_id"]),
                         "origin": "HITL", "constraint_id": cid,
                         "selector": {"gap_id": bound["gap_ids"][0]} if bound["gap_ids"] else {"phrase": _by_id(
                             state, "constraints")[cid]["text"]}}
        if kind in ("TERM_MAPPING", "UNREPRESENTED_MENTION"):
            answer = supplied.get("term") or {"iri": decision["ref"]["iri"], "role": proposed.get("role", "property")}
            mention = (proposed.get("mention") or {}).get("mention_id")
            gap = {"gap_id": bound["gap_ids"][0] if bound["gap_ids"] else None, "kind": "MISSING_TERM",
                   "role": answer["role"] if kind == "UNREPRESENTED_MENTION" else proposed.get("role", answer["role"]),
                   "mention_id": mention, "phrase": None if mention else (proposed.get("mention") or {}).get("text")}
            update = self._apply_term(state, cid, gap, answer)
            update.update(_invalidated({**state, **update}, [cid], _PIPELINE_RECORDS.index("ontology_target_selection_errors")))
            clarification.update(kind="TERM", answer=dict(answer))
        elif kind == "TARGET_SELECTION":
            answer = supplied.get("term")
            if not answer or answer["role"] != "class":
                raise ValueError("a target correction is a class term")
            constraint = _by_id(state, "constraints")[cid]
            linking = _by_id(state, "ontology_linking_results")[cid]
            answer = _canonical_term(state, answer)
            _, explicit = admit_human_term(linking, scope_text=constraint["text"], graph=state["ontology_graph"],
                                           iri=answer["iri"], role="class", phrase=constraint["text"],
                                           external=answer.get("external", False),
                                           shape_namespace=generation_options(state["request"].options).get(
                                               "shape_namespace"))
            decided = (_by_id(state, "ontology_target_selections").get(cid) or {}).get("selection") or {}
            revised = constraint_target_selection(cid, supplied_target_selection(
                linking, previous=decided, iri=answer["iri"], interaction_id=decision["interaction_id"]))
            update = _invalidated(state, [cid], _PIPELINE_RECORDS.index("ontology_target_selection_errors"))
            update["ontology_target_selections"] = _merged(state["ontology_target_selections"], [cid], [revised],
                                                           _order(state))
            if explicit:
                update["explicit_terms"] = {**(state.get("explicit_terms") or {}), cid: [explicit]}
            clarification.update(kind="TERM", selector={"phrase": constraint["text"]}, answer=dict(answer))
        else:  # VALUE_ASSUMPTION, a value the constraint left open
            if proposed.get("value_basis") != "RESOLVED_GAP_VALUE":
                raise ValueError("only a value the constraint left open can be corrected")
            clarification.update(kind="VALUE", answer=dict(supplied["value"]))
            value, _, _ = resolve_gap_value({}, clarification=clarification)
            old = {"lexical_form": proposed["value"]["lexical_form"], "datatype": proposed["value"]["datatype"]}
            values = [value if {k: v.get(k) for k in old} == old else v
                      for v in (state.get("resolved_values") or {}).get(cid, [])]
            if value not in values:
                raise ValueError("the assumed value is no longer in force")
            update = _invalidated(state, [cid], _PIPELINE_RECORDS.index("constraint_grounding_inputs"))
            update["resolved_values"] = {**(state.get("resolved_values") or {}), cid: values}
        validate_semantic_clarification(clarification)
        update["semantic_clarifications"] = [*(state.get("semantic_clarifications") or []), clarification]
        update["used_clarification_ids"] = [*(state.get("used_clarification_ids") or []),
                                            clarification["clarification_id"]]
        return update, {"kind": clarification["kind"], "answer": clarification["answer"]}

    def _composer(self, config, plans=None):
        """The Document Composer of this run as ``compose(contributions, composition_guidance, namespace,
        internal_turtle)`` -> (Composition or None, the composer's record), traced as its own step; None when this run
        has no agent. ``composition_guidance``: a ``CompositionGuidance`` (text and the user's original COMPOSITION
        instructions)."""
        agent = (self._agents_of(config) or {}).get("document_composer") if config else None
        if agent is None:
            return None
        recorder = _recorder_of(config)

        def compose(contributions, composition_guidance, namespace, turtle, accept=None, ontology=None):
            started = time.monotonic()
            with call_provenance.orchestration(node="compose_document"):
                composition, record = agent.compose(contributions, composition_guidance.text, namespace, turtle,
                                                    user_instructions=composition_guidance.user_instructions,
                                                    accept=accept, ontology=ontology,
                                                    **({"plans": plans} if plans is not None else {}))
            if recorder is not None:
                error = record.get("error")
                recorder.add_step("compose_document", outcome="composed" if composition is not None else "not_composed",
                                  error_type=(error or {}).get("type"), error_message=(error or {}).get("message"),
                                  local=False, duration_ms=(time.monotonic() - started) * 1000.0,
                                  constraint_ids=[c.key for c in contributions],
                                  capture=lambda: {"input": {"composition_guidance": composition_guidance.text,
                                                             "user_composition_instructions": list(
                                                                 composition_guidance.user_instructions),
                                                             "contributions": [c.key for c in contributions]},
                                                   "output": {"composer": record, "iri_map": dict(
                                                       composition.iri_map) if composition is not None else None}})
            return composition, record
        return compose

    def _presenter(self, config):
        """The ReviewAgent's presentation of one admitted Review (``ask(contract)``), charged to that Review's
        constraint; None when this run has no agent."""
        agent = (self._agents_of(config) or {}).get("review_agent") if config else None
        if agent is None:
            return None

        def present(contract):
            with _charging(config, contract.constraint_id):
                return agent.present(contract)
        return present

    # -- the public result ---------------------------------------------------------------------------

    def _result(self, state, present=None, composer=None, capture=None) -> GenerationResult:
        """GenerationResult. ``valid`` is the automatic acceptance, unchanged
        (``can_emit``: complete, every constraint covered and approved, the
        document valid, its profiles and merge passed, no system error, no
        stopped constraint): status READY. Otherwise the result still carries
        the best structurally usable document for human review (``review``):
        REVIEW_REQUIRED, or FAILED when there is none. Everything else — partial
        results included, for diagnosis — as plain JSON in ``details``."""
        integration = state.get("integration_result")
        serialization = state.get("serialization_result")
        validation = state.get("final_document_validation")
        system_error = state.get("system_error")
        stopped = list(state.get("constraint_execution_failures") or [])
        text2shacl_valid = can_emit(integration, serialization, validation, system_error=system_error,
                               execution_failures=stopped, assumptions=_material_assumptions(state))
        text2shacl_valid = text2shacl_valid and not _completion_review_required(state)
        profiles = state.get("document_profile_validation")
        generated_valid = text2shacl_valid and (profiles is None or profiles["status"] == "PASS")
        emit = generated_valid
        generated_text = serialization["turtle_bytes"].decode("utf-8") if generated_valid else None
        report = (integration or {}).get("report")
        prepared = generation_options(state["request"].options) if state.get("request") is not None else {}
        details = {
            "system": self.name,
            "configuration": self.config.as_dict(),
            # Values the run derived from its inputs, and how (explicit, derived, fallback, ...).
            "derived": {key: {"value": prepared.get(key), "derivation": prepared.get(f"{key}_source")}
                        for key in ("shape_namespace", "shape_prefix", "target_property_type") if prepared.get(key)},
            # What the run accepted with a reservation (a configured target the ontology does not type, ...).
            "configuration_warnings": list(prepared.get("configuration_warnings") or []),
            "document_complete": bool((integration or {}).get("document_complete")),
            "integration_status": (integration or {}).get("status"),
            "integration_report": report,
            "coverage": dict(report["coverage"]) if report else None,
            "serialization": None if serialization is None else {
                key: serialization[key] for key in ("status", "byte_sha256", "graph_digest", "rdflib_version",
                                                    "prefix_map", "reason")},
            "final_validation": validation,
            # Demonstrable contradictions among the document's active constraints — a diagnostic only.
            "document_diagnostics": _document_diagnostics(serialization, report),
            "provenance": document_provenance(integration, serialization, validation, system_error=system_error,
                                              execution_failures=stopped) if integration else None,
            "failures": [{"constraint_id": e["constraint_id"], "status": e["status"], "reason_code": e["reason_code"],
                          "failure_category": e["failure_category"]}
                         for e in (report or {}).get("entries", []) if not e["approved"]],
            "implementation_fallbacks": list(state.get("implementation_fallbacks") or []),
            # The recovery budget per constraint, and every attempt that spent it.
            "recovery": {"max_retries": self.config.recovery_max_retries,
                         "attempts": list(state.get("recovery_attempts") or []),
                         "document_rounds": state.get("document_recovery_rounds") or 0},
            # SHACL-for-SHACL: the effective profiles and the Text2SHACL document's verdict (each artifact's is in its
            # validation record).
            "validation_profiles": [profile.identity() for profile in self.validation_profiles],
            "document_profile_validation": profiles,
            "operational_failures": stopped,
            "system_error": system_error,
            "execution_trace": {"run_id": state.get("run_id"), "events": list(state.get("execution_trace") or [])},
        }
        # What people decided in this run, only when they did.
        details.update({key: state[key] for key in ("interaction_history", "target_selection_history") if state.get(key)})
        details.update(self._workflow_details(state))
        accepted = generated_text if emit else ""
        review = self._review(state, emit, accepted, composer)
        if capture is not None:  # the final checkpoint reads the document's sources (_checkpoint_artifact)
            capture["review"] = review
        details.update({key: review[key] for key in ("status", "review_required", "artifact_valid",
                                                      "document_complete", "review_reasons")},
                       contributions=review["contributions"], hitl_drafts=draft_records(state.get("hitl_drafts")),
                       document_sha256=review_sha256(review["shape"]) if review["shape"] else None,
                       # the run's Effective SHACL Generation Guidance, and how the delivered
                       # document was organized from it (internal shape IRI -> public one, groups, merges).
                       generation_guidance=guidance.public_record(state.get(guidance.STATE_KEY)),
                       document_composition=review.get("document_composition"))
        # the policy's record of every admitted uncertainty (internal
        # provenance: never in the Turtle, never in a Review's text), and how many material decisions it accepted without
        # a person — READY then means no human Review is pending, not that each decision was verified.
        decisions = list(state.get("uncertainty_decisions") or [])
        if decisions:
            details["uncertainty_policy"] = {"policy_version": POLICY_VERSION,
                                             "review_sensitivity": state.get("review_sensitivity",
                                                                             DEFAULT_REVIEW_SENSITIVITY),
                                             "decisions": copy.deepcopy(decisions)}
        provisional = sorted(set(state.get("accepted_assumption_ids") or ()) & set(state.get("material_assumption_ids") or ())
                             & {a["assumption_id"] for a in state.get("semantic_assumptions") or []})
        if provisional:
            details["provisional_decisions"] = len(provisional)
        # each answer at the final review checkpoint as internal feedback (references
        # only; acceptance, correction and validation kept apart; correctness never derived).
        recorded = feedback_records(state, details)
        if recorded:
            details["review_feedback"] = recorded
        # Hybrid planning: only in a run with planning guidance, each planned constraint's
        # route preference (admissible routes, the one chosen, how; unsatisfied preferences said, never pretended).
        preferences = [{"constraint_id": r["constraint_id"], **copy.deepcopy(r["plan"]["route_preference"])}
                       for r in state.get("constraint_plans") or [] if (r.get("plan") or {}).get("route_preference")]
        if preferences:
            details["route_preferences"] = preferences
        # READY admits no Review by construction; a FAILED result can hold only the Review of an open gap that
        # left a constraint with no artifact (admission is text2shacl.review.semantic_reviews.admit_reviews).
        if review["status"] != "READY":
            self._semantic_reviews(state, review, details, present)
        audit_items = _readable_contributions(state)
        compose(audit_items)
        audit_failures = list(stopped)
        if system_error:
            for item in audit_items:
                if not item["included"]:
                    audit_failures.append({"constraint_id": item["constraint_id"], "class":
                        "RESOURCE_EXHAUSTED" if system_error["type"] == "budget_exhausted" else
                        "BACKEND_UNAVAILABLE" if system_error["type"] == "backend" else "SOFTWARE_FAILURE"})
        coverage = completion_audit({**state, "contributions": audit_items, "constraint_execution_failures": audit_failures})
        no_detected = not state.get("constraints")
        count = sum(c["status"] == "CONTRIBUTED" for c in coverage)
        # A NO_CONSTRAINT constraint is covered by decision; when every constraint is one, nothing is
        # expressible to enforce (as with a requirement whose statements were all excluded).
        inert = sum(c["status"] == "NO_CONSTRAINT" for c in coverage)
        # NO_CONSTRAINTS_TO_ENFORCE: every constraint was understood and states nothing to enforce — a success, unlike
        # NO_EXPRESSIBLE_CONSTRAINT (the Decomposer detected no constraint at all).
        outcome = ("NO_EXPRESSIBLE_CONSTRAINT" if no_detected and state.get("excluded_statements") else
                   "NO_CONSTRAINTS_TO_ENFORCE" if coverage and inert == len(coverage) and not system_error else
                   "OPERATIONAL_STOP" if no_detected and (system_error or {}).get("type") in ("budget_exhausted", "backend") else
                   "SOFTWARE_FAILURE" if system_error and not count else
                   "COMPLETE" if coverage and count and count + inert == len(coverage) else
                   "PARTIAL" if count else "OPERATIONAL_STOP")
        details["completion"] = {"outcome": outcome, "coverage": {c["constraint_id"]: c for c in coverage},
            # ``assumptions`` is the active view (the decisions still in the current lineage);
            # ``assumption_history`` every Assumption the run took, with its lifecycle (ACTIVE / RETIRED and why).
            "assumptions": state.get("semantic_assumptions") or [],
            "assumption_history": assumption_lifecycle(state.get("assumption_history"), state.get("semantic_assumptions")),
            # Each active Assumption's materiality (material True / False, or None with no contribution).
            "assumption_materiality": list(state.get("assumption_materiality") or []),
            "clarifications": state.get("semantic_clarifications") or [],
            "unused_clarifications": [c for c in state.get("semantic_clarifications") or []
                                     if c["clarification_id"] not in (state.get("used_clarification_ids") or [])],
            "excluded_statements": state.get("excluded_statements") or [],
            "unresolved_candidates": state.get("unresolved_candidates") or []}
        if state.get("link_revision_log"):
            details["completion"]["link_revisions"] = state["link_revision_log"]
        # The per-constraint finalization records (also when a run-level inconsistency left no contribution
        # list), the draft decisions, and the run's call log (completed by finalize with its own calls).
        details["constraint_outcomes"] = _constraint_outcomes(state, review["items"], review["status"])
        details["draft_decisions"] = [dict(d) for d in state.get("draft_decisions") or []]
        details["model_call_log"] = [dict(c) for c in state.get("model_call_log") or []]
        # The model attempts the budget refused (no call was made): observational, never a call.
        details["model_call_refusals"] = [dict(c) for c in state.get("model_call_refusals") or []]
        return GenerationResult(shape=review["shape"], valid=emit, details=details, status=review["status"],
                                review_required=review["review_required"], artifact_valid=review["artifact_valid"],
                                document_complete=review["document_complete"],
                                review_reasons=review["review_reasons"])

    def _document_reasons(self, state):
        """Collect final validation and document profile findings by constraint."""
        reasons, owners = [], {}

        def own(cid, reason):
            owners.setdefault(cid, []).append(reason)

        validation = state.get("final_document_validation") or {}
        if validation.get("status") == "INVALID":
            failing = [c["code"] for c in validation.get("checks") or () if c["status"] == "FAIL"]
            reasons.append(review_reason("FINAL_VALIDATION", failing[0] if failing else "document_invalid",
                                         bounded_join(failing, 5)))
        profiles = state.get("document_profile_validation") or {}
        if profiles.get("status") == "FAIL":
            for cid in profiles.get("owners") or {}:
                own(cid, review_reason("SHACL_PROFILE", "document_profile_violation"))
            if profiles.get("unowned"):
                reasons.append(review_reason("SHACL_PROFILE", "document_profile_violation",
                                             f"{profiles['unowned']} violation(s) no constraint owns"))
        unique = []
        for reason in reasons:
            if reason not in unique:
                unique.append(reason)
        return unique, owners

    def _review(self, state, emit: bool, accepted: str, composer=None) -> dict:
        """The human-in-the-loop result (``agents.utils.review``): READY with the accepted document, annotated;
        else the best structurally usable contributions as one annotated document, REVIEW_REQUIRED; FAILED
        when there is none, or the run stopped as a whole."""
        error = state.get("system_error")
        document_reasons, owners = ([], {}) if emit else self._document_reasons(state)
        if error:
            document_reasons.append(review_reason("SYSTEM", error["type"], error.get("message")))
        document_reasons += _completion_reasons(state)
        items = _readable_contributions(state, owners)
        graph = compose(items)
        for item in items:
            item["title"] = f"Constraint {item['constraint_id']}"
        generation = generation_options(state["request"].options) if state.get("request") is not None else {}
        try:
            prefixes = document_prefixes(state, self.registry.namespaces, generation.get("shape_namespace") or "",
                                         generation.get("shape_prefix") or DEFAULT_SHAPE_PREFIX)
        except Exception:  # an unusable prefix configuration: full IRIs, the standard prefixes only
            prefixes = dict(STANDARD_PREFIXES)
        included = [item for item in items if item["included"]]
        # The graphs the document is made of, once: the Reviews anchor on exactly these.
        graphs = {item["constraint_id"]: standardize_apart(item["artifact"], item["constraint_id"]) for item in included}
        internal = {"items": items, "graphs": graphs, "prefixes": prefixes}
        # the delivered document as the Document Composer organized it, under deterministic
        # acceptance. Text2SHACL's internal per-constraint graphs stay the reference every check and every Review anchor reads.
        # A READY document is composed only from exactly the accepted graph.
        exact = not emit or review_digest(_union(graphs.values())) == \
            review_digest(Graph().parse(data=accepted, format="turtle"))
        composition, internal["document_composition"] = self._composition(
            state, included, graphs, generation, prefixes, composer, exact=exact)
        if emit:
            status = "READY"
            head = header(status, items)
            shape = None
            if composition is not None:
                try:  # the composed document of exactly the accepted graph, or the uncomposed one below
                    shape = rendered(composition, included, composed_document_header(status, items), prefixes)
                except Exception as exc:
                    shape, internal["document_composition"] = None, self._composition_fallback(
                        internal["document_composition"], exc)
            if shape is None:
                try:
                    shape = annotated_turtle([(block_comment(item["title"], item), graphs[item["constraint_id"]])
                                              for item in included], head, prefixes)
                    if review_digest(Graph().parse(data=shape, format="turtle")) != \
                            review_digest(Graph().parse(data=accepted, format="turtle")):
                        raise ValueError("the annotated document is not the accepted graph")
                except Exception:  # never risk the accepted document: its bytes, under the header
                    shape = "\n".join(head) + "\n\n" + accepted
            return {"status": status, "shape": shape, "review_required": False, "artifact_valid": True,
                    "document_complete": True, "contributions": review_public(items), "review_reasons": [], **internal}
        if not included and items and not error and all(item["status"] == "NO_CONSTRAINT" for item in items):
            # Nothing to enforce, understood, with an independent reason to look (an assumption, a document check): the
            # intentionally empty document goes to review — never FAILED, which is for an inability to produce one.
            shape = annotated_turtle([], header("REVIEW_REQUIRED", items, document_reasons), prefixes)
            return {"status": "REVIEW_REQUIRED", "shape": shape, "review_required": True, "artifact_valid": True,
                    "document_complete": True, "contributions": review_public(items),
                    "review_reasons": document_reasons, **internal}
        if not included:
            return {"status": "FAILED", "shape": "", "review_required": False,
                    "artifact_valid": False if any(i["artifact_valid"] is False for i in items) else None,
                    "document_complete": False, "contributions": review_public(items),
                    "review_reasons": document_reasons, **internal}
        head = header("REVIEW_REQUIRED", items, document_reasons)
        shape = None
        if composition is not None:
            try:
                shape = rendered(composition, included, composed_document_header("REVIEW_REQUIRED", items), prefixes)
                # The Reviews' fragments are read from the document actually delivered (never from a composition
                # whose rendering fell back to the uncomposed document).
                internal["composition"] = composition
            except Exception as exc:
                shape, internal["document_composition"] = None, self._composition_fallback(
                    internal["document_composition"], exc)
        if shape is None:
            shape = annotated_turtle([(block_comment(item["title"], item), graphs[item["constraint_id"]])
                                      for item in included], head, prefixes)
        return {"status": "REVIEW_REQUIRED", "shape": shape, "review_required": True,
                "artifact_valid": structurally_usable_document(graph),
                "document_complete": len(included) == len([i for i in items if i["status"] != "NO_CONSTRAINT"]),
                "contributions": review_public(items),
                "review_reasons": document_reasons, **internal}

    def _composition(self, state, included, graphs, generation, prefixes, composer, exact: bool):
        """(the accepted Composition of the included contributions, or None; the result's ``document_composition``
        record),

        Not composed (NOT_APPLIED or DEFERRED):
        - a combined batch's item, because the batch composes its one document;
        - a state without composition guidance, which is an earlier run's;
        - nothing included;
        - no Document Composer, as for a result built outside finalize.

        If the composer cannot give an acceptable composition (no model, backend, budget, a plan still refused after
        its retry), the document stays uncomposed and the record says so (FALLBACK and why). The document is never
        changed or lost."""
        text = guidance.composition_input(state)
        if self.defer_composition:
            return None, composition_record(DEFERRED, reason="composed_by_the_batch")
        if text is None:
            return None, composition_record(NOT_APPLIED, reason="no_composition_guidance")
        if not included:
            return None, composition_record(NOT_APPLIED, reason="no_contribution")
        if composer is None:
            return None, composition_record(NOT_APPLIED, reason="no_document_composer")
        if not exact:
            return None, self._composition_fallback(None, ValueError("the contributions are not the accepted graph"))
        try:
            composition, record = composer(contributions_of(included, graphs), text,
                                            generation.get("shape_namespace") or "", internal_turtle(graphs, prefixes),
                                            accept=profiles_acceptance(_union(graphs.values()), self.validation_profiles),
                                            ontology=_documentation_ontology(state.get("request")))
        except Exception as exc:  # never the document's loss: the uncomposed one, and why
            return None, self._composition_fallback(None, exc)
        if composition is None:
            error = record.get("error") or {}
            logger.warn(f"[compose] the document is delivered uncomposed: {error.get('type')}: {error.get('message')}")
            return None, {**composition_record(FALLBACK, reason=f"{error.get('type')}: {error.get('message')}"),
                          "composer": record}
        logger.info(f"[compose] composed: {len(composition.groups)} NodeShape(s) from {len(included)} contribution(s), "
                    f"{record['attempts']} model call(s)")
        return composition, {**composition_record(COMPOSED, composition), "composer": record}

    @staticmethod
    def _composition_fallback(record, exc) -> dict:
        reason = f"{getattr(exc, 'code', None) or type(exc).__name__}: {exc}"
        logger.warn(f"[compose] the document is delivered uncomposed: {reason}")
        fallback = composition_record(FALLBACK, reason=reason)
        if record and record.get("composer"):
            fallback["composer"] = record["composer"]
        return fallback

    def _materiality(self, state) -> dict:
        """``assumption_materiality`` over the contributions as composed for the document (the same selection,
        composition and standardized graphs the Reviews anchor on) -> {assumption_materiality, material_assumption_ids}.
        A material record (True) or one with no included contribution (None: that constraint keeps the result from READY
        on its own) counts; False (included, decision absent) does not. Reads the state only."""
        cleared = {"uncertainty_decisions": [], "accepted_assumption_ids": []} if state.get("uncertainty_decisions") else {}
        if not state.get("semantic_assumptions"):
            return {"assumption_materiality": [], "material_assumption_ids": [], **cleared}
        try:
            items = _readable_contributions({**state, "material_assumption_ids": None})
        except IntegrationFailure:  # an inconsistent state: no composition to judge on; every active one counts
            return {"assumption_materiality": [], "material_assumption_ids": None, **cleared}
        compose(items)
        graphs = {item["constraint_id"]: standardize_apart(item["artifact"], item["constraint_id"])
                  for item in items if item["included"]}
        generation = generation_options(state["request"].options) if state.get("request") is not None else {}
        try:
            prefixes = document_prefixes(state, self.registry.namespaces, generation.get("shape_namespace") or "",
                                         generation.get("shape_prefix") or DEFAULT_SHAPE_PREFIX)
        except Exception:  # an unusable prefix configuration: full IRIs, the standard prefixes only
            prefixes = dict(STANDARD_PREFIXES)
        records = assumption_materiality(state, items, graphs=graphs, prefixes=prefixes)
        material = [r["assumption_id"] for r in records if r["material"] is not False]
        update = {"assumption_materiality": records, "material_assumption_ids": material}
        # the issues admission makes of those Assumptions, each assessed by
        # the uncertainty policy under the run's review sensitivity; the material Assumptions it accepts no longer keep
        # the result from READY (they stay active, internal and counted as provisional decisions).
        decisions = []
        if material:
            _, admission = admit_reviews({**state, **update}, items, graphs=graphs,
                                         in_force_sha=self._in_force_sha(state), prefixes=prefixes)
            decisions = admission["decisions"]
        if decisions or state.get("uncertainty_decisions"):
            update.update(uncertainty_decisions=decisions, accepted_assumption_ids=accepted_assumptions(decisions))
        return update

    def _in_force_sha(self, state) -> Dict[str, Optional[str]]:
        """Each constraint's artifact in force, by its query digest (admission's implementation candidates read it)."""
        try:
            generated = generated_artifacts(state)
        except IntegrationFailure:
            # A run the Integrator already stopped on an inconsistent state (its system error) has no artifact in
            # force to judge; admission suppresses every candidate of such a run (INTERNAL_FAILURE).
            if not state.get("system_error"):
                raise
            generated = {}
        corrections = {c["constraint_id"]: c for c in state.get("constraint_corrections") or []}
        return {cid: query_sha256(effective_artifact(generated.get(cid), c if (c or {}).get("artifact") else None))
                for cid in {c["constraint_id"] for c in state.get("constraints") or []}
                for c in [corrections.get(cid)]}

    def _semantic_reviews(self, state, review, details, present) -> None:
        """The Reviews of a REVIEW_REQUIRED result (text2shacl.review.semantic_reviews): computed on the very contributions and graphs
        the document was composed from; they add ``details.reviews``, ``details.review_audit`` and each contribution's
        ``review_ids``, only when not empty, and change nothing else."""
        in_force = self._in_force_sha(state)
        reviews, audit = build_reviews(state, review["items"], graphs=review["graphs"], in_force_sha=in_force,
                                       prefixes=review["prefixes"])
        if not audit["candidates"] and not audit["invalid"]:
            return
        if reviews:
            # (imported here: text2shacl.review.presentation reads the agents' artifact lineage, whose package imports this
            # module — the same lazy import as semantic_reviews' AnchorResolver)
            from text2shacl.review.presentation import TEMPLATE_KINDS, apply_presentation, present_reviews, presentation_audit
            # Each admitted Review presented on demand (fragment + comment), in admitted order, on its own
            # contribution exactly as composed; the presentation is a sidecar and only the Review's presentation-only
            # fields are projected from it (text2shacl.review.presentation).
            # template-first: the kinds a template fully expresses are
            # presented by code; the ReviewAgent words only the others.
            shown = present_reviews(reviews, review["items"], review["graphs"], present, state=state,
                                    prefixes=review["prefixes"],
                                    template_kinds=TEMPLATE_KINDS if self.review_presentation == "TEMPLATE_FIRST" else (),
                                    composition=review.get("composition"))
            reviews = [apply_presentation(r, p) for r, p in zip(reviews, shown)]
            audit.update(presentation_audit(shown))
            details["review_presentations"] = shown
        details["review_audit"] = audit
        if reviews:
            details["reviews"] = reviews
            # a Review anchors the selected artifact by its own identity (unchanged by the composition); where each
            # anchored shape is in the delivered document, by the composition's iri_map — presentation only, never part of an anchor's identity.
            iri_map = (details.get("document_composition") or {}).get("iri_map") or {}
            if iri_map:
                details["document_composition"]["review_anchor_shapes"] = {
                    review["review_id"]: {anchor["anchor_id"]: iri_map.get((anchor.get("shape") or {}).get("iri"),
                                                                           (anchor.get("shape") or {}).get("iri"))
                                          for anchor in review.get("anchors") or ()}
                    for review in reviews}
            for contribution in details["contributions"]:
                ids = [r["review_id"] for r in reviews if r["constraint_id"] == contribution["constraint_id"]]
                if ids:  # an open gap's Review belongs to a contribution that is not included
                    contribution["review_ids"] = ids


def _documentation_ontology(request) -> Optional[Graph]:
    """The run's ontology graph, the only source of the documentation the Document Composer may add
    (``text2shacl.shacl.documentation``): an empty graph when it cannot be read (no documentation is then offered), None
    without a request."""
    if request is None:
        return None
    try:
        return shared_ontology_graph(request.ontology, request.ontology_filename, format_hint=request.ontology_format, read_only=True)
    except Exception:
        return Graph()


def _union(graphs) -> Graph:
    union = Graph()
    for graph in graphs:
        union += graph
    return union


def _readable_contributions(state, owners=None) -> List[dict]:
    """``review.contributions``, or none when the run already stopped on a state the selection cannot read as one
    record per constraint (the Integrator refused it — e.g. ``duplicate_artifact`` — as the run's system
    error): nothing is selected from such a state, never one record by order, and the run still has its result
    (FAILED, the system error its reason) instead of an exception out of ``finalize``. Without a system error the
    inconsistency is unexplained and still raises."""
    try:
        return contributions(state, owners)
    except IntegrationFailure:
        if not state.get("system_error"):
            raise
        return []


def _constraint_outcomes(state, items: List[dict], status: Optional[str]) -> List[dict]:
    """One finalization record per constraint, in constraint order: what became of it — emitted or not and why,
    its approved / selected artifact (digest, mode, corrected, Direct feature), its route, its stop, its inconsistency,
    its draft decision. Read from the records as they are, one constraint at a time, so that a state the selection
    cannot read as a whole (a run-level inconsistency: ``items`` empty) still says what happened to each constraint;
    it never fabricates a contribution, and nothing reads it back."""
    by_item = {item["constraint_id"]: item for item in items or []}
    error = state.get("system_error") or {}
    entries = {e["constraint_id"]: e for e in ((state.get("integration_result") or {}).get("report") or {}).get("entries") or []}
    drafts = {}
    for record in state.get("draft_decisions") or []:
        drafts[record["constraint_id"]] = record
    found = []
    for constraint in state.get("constraints") or []:
        cid = constraint["constraint_id"]

        def mine(key):
            return [r for r in state.get(key) or [] if r.get("constraint_id") == cid]
        artifacts = [*mine("core_artifacts"), *mine("sparql_artifacts"),
                     *(r["artifact"] for r in mine("direct_sparql_synthesis_results") if r["status"] == "GENERATED"),
                     *(r["artifact"] for r in mine("ir_free_generation_results") if r["status"] == "GENERATED")]
        validations, critiques, corrections = mine("constraint_validations"), mine("constraint_critiques"), \
            mine("constraint_corrections")
        duplicated = len(artifacts) > 1 or any(len(r) > 1 for r in (validations, critiques, corrections))
        correction = corrections[0] if len(corrections) == 1 else None
        corrected = bool((correction or {}).get("artifact"))
        in_force = None if duplicated else effective_artifact(artifacts[0] if artifacts else None,
                                                              correction if corrected else None)
        approved = not duplicated and approved_in_force(entries.get(cid), in_force,
                                                        validations[0] if validations else None,
                                                        critiques[0] if critiques else None, corrected,
                                                        correction=correction)
        item, grounding = by_item.get(cid), (mine("semantic_groundings") or [None])[0]
        selection = (item or {}).get("selection") or {}
        plan, failure = (mine("constraint_plans") or [None])[0], (mine("constraint_execution_failures") or [None])[0]
        names_this = error.get("constraint_id") == cid
        inconsistency = selection.get("inconsistency") or (
            error.get("type") if names_this and error.get("node") == "integrate" else None) or (
            ("duplicate_artifact" if len(artifacts) > 1 else "duplicate_record") if duplicated else None)
        selected = item is not None and item.get("artifact") is not None and item.get("status") != "FAILED"
        mode = (item or {}).get("generation_mode") or (in_force or {}).get("generation_mode")
        emitted = bool(item and item.get("included")) and status in ("READY", "REVIEW_REQUIRED")
        no_reason = None
        if not emitted:
            no_reason = ("NO_CONSTRAINT" if (item or {}).get("status") == "NO_CONSTRAINT"
                         or (grounding or {}).get("status") == "NO_CONSTRAINT" and not artifacts else
                         "RUN_FAILED" if error and status == "FAILED" else
                         ((item or {}).get("review_reasons") or [{}])[0].get("code") or "NO_SELECTED_ARTIFACT")
        draft = drafts.get(cid) or {}
        found.append({
            "constraint_id": cid, "grounding_status": (grounding or {}).get("status"),
            "route": None if plan is None else {"status": plan["status"], "skip_reason": plan.get("skip_reason"),
                                                "implementation": (plan.get("plan") or {}).get("implementation"),
                                                "selection": (plan.get("plan") or {}).get("selection")},
            "generation_mode": mode, "approved": bool(approved),
            "artifact_digest": selection.get("artifact_digest") if selected else
            (artifact_digest(in_force) if approved else None),
            "corrected": corrected, "selection_source": selection.get("source") if selected else None,
            "selection_reason": selection.get("reason") if selected else (entries.get(cid) or {}).get("selection_reason"),
            "admitted_direct_feature": admitted_direct_feature(grounding)
            if mode == "SYNTHESIZED_FROM_REQUIREMENT" else None,
            "emitted": emitted, "contribution_status": (item or {}).get("status"), "no_contribution_reason": no_reason,
            "inconsistency": inconsistency, "run_error_constraint": names_this,
            "execution_failure": None if failure is None else {"stage": failure["stage"],
                                                               "reason_code": failure["reason_code"]},
            "draft": {key: draft.get(key) for key in ("decision", "reason", "draft_status", "draft_path")} if draft else None})
    return found


def _gate_recorded(state) -> dict:
    """The draft decision of each constraint finalize reaches, when the one in force does not already say it
    (none yet, a suspension's, or one the run has moved past — e.g. a resumed run that then stopped): the gate's, as it
    stands, appended; nothing is drafted here and no earlier record is rewritten. A GENERATED decision stays in force
    when the draft it produced is itself why the gate now drafts nothing."""
    current = {}
    for record in state.get("draft_decisions") or []:
        current[record["constraint_id"]] = record

    def stands(recorded, gate) -> bool:
        if recorded.get("stage") in (None, "suspension"):
            return False
        if recorded.get("decision") == "GENERATED" or recorded.get("reason") == "NO_TARGET":
            return gate["reason"] in ("ALREADY_DRAFTED_FOR_OUTCOME", "ADMITTED_DRAFT_EXISTS")
        return (recorded.get("decision"), recorded.get("reason")) == (gate["decision"], gate["reason"])
    missing = [d for d in _draft_gate(state) if not stands(current.get(d["constraint_id"]) or {}, d)]
    if not missing:
        return {}
    return {"draft_decisions": [*(state.get("draft_decisions") or []),
                                *({**d, "stage": "finalize"} for d in missing)]}


def _generated_decision(cid: str, outcome: dict) -> dict:
    """The record of a draft ``_undrafted`` decided is due: GENERATED, for the normal path's own reason."""
    return {"constraint_id": cid, "decision": "GENERATED", "reason": outcome["reason_code"], "normal_path_outcome": outcome}


def _resume_entry(request, answered) -> str:
    """Where a resumed run goes on, after anything but a target choice (the Target Selector's): finalize after a
    confirmation or a delegation at the final review checkpoint (nothing is regenerated); the Target Selector after a
    target correction; else the completion resolver, which routes the corrected constraint back through grounding,
    generation and validation."""
    if request["request_type"] == "confirm_review":
        if answered["action"] in ("confirm", "decline"):
            return "finalize"
        return _TARGET_SELECTOR_NODE if request["reason_code"] == "TARGET_SELECTION" else "resolve_semantic_gaps"
    return "resolve_semantic_gaps"


def _suspended_drafts(state, pending) -> dict:
    """A run that suspends decides no draft for any constraint until it goes on: one BLOCKED HITL_SUSPENDED
    record each, naming the interaction it waits on (a later fallback or finalize records the decision that replaces it)."""
    interaction = pending["request"]["interaction_id"]
    return {"draft_decisions": [*(state.get("draft_decisions") or []), *(
        {"constraint_id": c["constraint_id"], "decision": "BLOCKED", "reason": "HITL_SUSPENDED",
         "normal_path_outcome": None, "stage": "suspension", "interaction_id": interaction}
        for c in state.get("constraints") or [])]}


_DRAFT_NOTES: ContextVar[Optional[List[dict]]] = ContextVar("text2shacl_draft_notes", default=None)


@contextlib.contextmanager
def _noting_drafts():
    """while inside, ``_undrafted`` notes the branch it took for each constraint (observational only)."""
    notes: List[dict] = []
    token = _DRAFT_NOTES.set(notes)
    try:
        yield notes
    finally:
        _DRAFT_NOTES.reset(token)


def _draft_gate(state) -> List[dict]:
    """The draft decision ``_undrafted`` takes for every top-level constraint, in constraint order, each with
    the policy branch that took it: ``{constraint_id, decision, reason, normal_path_outcome}``, ``decision`` GENERATED
    (a draft is due: ``normal_path_outcome`` says why) or NOT_GENERATED / NOT_APPLICABLE / BLOCKED with ``reason``."""
    with _noting_drafts() as notes:
        _undrafted(state)
    return notes


def _undrafted(state) -> List[tuple]:
    """(constraint id, why the normal path stopped) for each top-level constraint the normal path left without a
    usable artifact, when the run did not stop as a whole: the one R3/R4 draft policy (provenance notes each branch it
    takes, ``_draft_gate``; the policy is unchanged).

    A constraint whose artifact in force is approved (``review.approved_ids``) is never one (a later draft
    cannot replace an earlier approved artifact merely because it is later), nor is a state the selection cannot read
    as one artifact per constraint (``review.inconsistency``: an integration inconsistency is no reason to draft). A
    generated artifact that is not approved is no contribution (``review.contributions``): its constraint is one, and
    the reason is the Integrator's (the rejecting stage and code), never "no artifact". Recovery runs once for one stop:
    a constraint whose draft (admitted or refused) answered this very outcome is not one again. A run-level stop other
    than budget exhaustion (a software failure) leaves nothing to recover: no draft hides it; nor does a compiler
    capability gap (``LOWERING_UNAVAILABLE``: a PLANNING stop of a valid structured meaning whose lowering does
    not exist yet), which stays the constraint's final diagnosis; nor does a GROUNDED meaning whose planned structured
    route ran and failed (``structured_route_final``) — R3 and R4 share this one gate."""
    notes = _DRAFT_NOTES.get()
    cids = [c["constraint_id"] for c in state.get("constraints") or []]

    def note(cid, decision, reason, outcome=None, **extra):
        if notes is not None:
            notes.append({"constraint_id": cid, "decision": decision, "reason": reason, "normal_path_outcome": outcome,
                          **extra})

    if state.get("system_error") and state["system_error"].get("type") != "budget_exhausted":
        for cid in cids:
            note(cid, "BLOCKED", "SYSTEM_ERROR", system_error_type=state["system_error"].get("type"))
        return []
    answered = {d["constraint_id"]: d.get("normal_path_outcome") for d in state.get("hitl_drafts") or []}
    # A NO_CONSTRAINT grounding has nothing to recover — no artifact was ever due.
    inert = {g["constraint_id"] for g in state.get("semantic_groundings") or [] if g["status"] == "NO_CONSTRAINT"}
    items = contributions(state)
    compose(items)
    by_item = {i["constraint_id"]: i for i in items}
    usable = {i["constraint_id"] for i in items if i["included"]}
    approved = approved_ids(state)
    entries = {e["constraint_id"]: e for e in ((state.get("integration_result") or {}).get("report") or {}).get("entries") or []}
    generated = generated_artifacts(state)
    failures = _by_id(state, "constraint_execution_failures")
    groundings, plans = _by_id(state, "semantic_groundings"), _by_id(state, "constraint_plans")
    results = _by_id(state, "direct_sparql_synthesis_results")
    found = []
    for cid in cids:
        if cid in usable:
            note(cid, "NOT_GENERATED", "APPROVED_ARTIFACT_EXISTS" if cid in approved else "ADMITTED_DRAFT_EXISTS")
            continue
        if cid in inert and cid not in failures:
            note(cid, "NOT_APPLICABLE", "NO_CONSTRAINT")
            continue
        failure, result = failures.get(cid), results.get(cid) or {}
        if failure is not None and failure["stage"] == "PLANNING" and failure.get("error_type") in LOWERING_UNAVAILABLE:
            # A structured meaning whose deterministic implementation does not exist yet (a compiler
            # capability gap) is the final diagnosis — never hidden by a draft read from the words (R3/R4).
            note(cid, "NOT_GENERATED", "STRUCTURED_LOWERING_UNAVAILABLE")
            continue
        if structured_route_final(groundings.get(cid), plans.get(cid), failure):
            # A GROUNDED meaning stays on its structured route; that route's failure is final
            note(cid, "NOT_GENERATED", "STRUCTURED_FAILURE_NO_NL_FALLBACK")
            continue
        if cid in approved:  # approval is monotonic
            note(cid, "NOT_GENERATED", "APPROVED_ARTIFACT_EXISTS")
            continue
        if cid in by_item and inconsistency(by_item[cid]):  # an inconsistent state is an integration failure, not a stop
            note(cid, "BLOCKED", "INCONSISTENT_STATE", inconsistency=inconsistency(by_item[cid]))
            continue
        if failure is not None:
            outcome = {"stage": failure["stage"], "reason_code": failure["reason_code"],
                       "detail": None if failure.get("error_type") in ("invalid_literal", "unauthorized_term", "invalid_reference")
                       else clip_prose(failure.get("detail") or "", 300) or None}
        elif result.get("status") == "FAILED":
            outcome = {"stage": "SYNTHESIS", "reason_code": result.get("reason_code") or "synthesis_failed",
                       "detail": clip_prose(result.get("detail") or "", 300) or None}
        elif cid in generated:
            # An artifact exists, but it did not satisfy its route's approval contract.
            code = (entries.get(cid) or {}).get("reason_code") or "not_approved"
            outcome = {"stage": reason_stage(code), "reason_code": code, "detail": None}
        else:
            outcome = {"stage": "GROUNDING" if cid not in groundings else "GENERATION", "reason_code": "no_artifact",
                       "detail": None}
        if cid in answered and answered[cid] == outcome:
            note(cid, "NOT_GENERATED", "ALREADY_DRAFTED_FOR_OUTCOME", outcome)
            continue
        note(cid, "GENERATED", outcome["reason_code"], outcome)
        found.append((cid, outcome))
    return found


def _versions(view, cid: str, validations, earlier) -> List[dict]:
    """The artifact versions ``validations`` (one constraint's new validation records) were about: the artifact
    in force when each was made, its validation status and structural usability. A version already recorded
    (the same query, the same validation status) is not recorded twice."""
    corrections = {r["constraint_id"]: r for r in view.get("constraint_corrections") or [] if r.get("artifact")}
    artifact = effective_artifact(generated_artifacts(view).get(cid), corrections.get(cid))
    if artifact is None:
        return []
    sha = query_sha256(artifact)
    count = sum(v["constraint_id"] == cid for v in earlier)
    found = []
    for validation in validations:
        if validation.get("artifact_query_sha256") not in (None, sha):
            continue
        if any(v["constraint_id"] == cid and v["query_sha256"] == sha and v["validation_status"]
               == validation.get("status") and v["generation_mode"] == artifact["generation_mode"] for v in earlier):
            continue
        count += 1
        found.append({"constraint_id": cid, "version": count, "artifact": artifact, "query_sha256": sha,
                      "generation_mode": artifact["generation_mode"], "corrected": cid in corrections,
                      "validation_status": validation.get("status"),
                      "structurally_usable": structurally_usable(validation),
                      "iri_safe": iri_safe(validation)})
    return found


def _supplementary_input(request: GenerationRequest, trace_config: TraceConfig) -> dict:
    """The request's supplementary values in the run input, only when it has
    any: the values at FULL, their number at SUMMARY."""
    values = request.supplementary_values
    if not values:
        return {}
    if not trace_config.full:
        return {"supplementary_value_count": len(values)}
    return {"supplementary_values": [dataclasses.asdict(value) for value in values]}


class _Rereview:
    """The critic's re-review of a corrected interpretation, as an agent call."""

    name = "constraint_critic"

    def __init__(self, critic):
        self.critic = critic

    def __call__(self, state) -> dict:
        return self.critic.rereview(state)


# -- routers: pure functions of the state -----------------------------------------------------------

class LinkingRunnerUnavailable(RuntimeError):
    """The run's linking runner could not be built: raised, without building it again, for every constraint
    linked after the first attempt failed."""


class TargetSelectionRunnerUnavailable(RuntimeError):
    """The run's target selection runner could not be built: raised, without building it again, for every
    constraint selected after the first attempt failed."""


class IncompatibleRunState(ValueError):
    """A run state this system cannot resume: it holds fields its state does not declare (another schema's)."""


class _LazyRunner:
    """A run's lazy runner (a ConstraintLinkingRunner, or a ConstraintTargetSelectionRunner), built by its
    factory when the run first calls it (once per run; never for a path that does not). A failed build is kept:
    the run's later constraints fail at once (``unavailable``) instead of building again. Its nodes run their
    constraints sequentially: no lock needed."""

    _WHAT = {LinkingRunnerUnavailable: "linking", TargetSelectionRunnerUnavailable: "target selection"}

    def __init__(self, factory: Callable[..., Callable], request, run_id, models,
                 unavailable: type = LinkingRunnerUnavailable):
        self._factory, self._request, self._run_id, self._models = factory, request, run_id, models
        self._unavailable = unavailable
        self._runner, self._failure = None, None

    def _built(self):
        if self._failure is not None:
            raise self._unavailable(f"the run's {self._WHAT[self._unavailable]} runner could not be built "
                                    f"({type(self._failure).__name__}: {self._failure})") from self._failure
        if self._runner is None:
            try:
                self._runner = self._factory(self._request, self._run_id, self._models)
            except Exception as exc:
                self._failure = exc
                raise
        return self._runner

    def __call__(self, runner_input):
        return self._built()(runner_input)

    def can_revise(self) -> bool:
        """Whether the runner can decide again. One that cannot be built can: asking it fails, and is recorded so."""
        try:
            return hasattr(self._built(), "revise")
        except Exception:
            return True

    def revise(self, *args, **kwargs):
        return self._built().revise(*args, **kwargs)

    def can_link_requirement(self) -> bool:
        """Whether the runner links requirement-level mentions. One that cannot be built can: asking it fails, recorded."""
        try:
            return hasattr(self._built(), "link_requirement")
        except Exception:
            return True

    def link_requirement(self, linking_input):
        return self._built().link_requirement(linking_input)


def _linker_factory(settings=None, embeddings=None, *, resources=None) -> LinkerRunnerFactory:
    """The Ontology Linker factory of an ``ontology_linker`` section (``OntologyLinkerSettings``; its defaults
    when None).

    Semantic channel: by default the ontology's persistent vector index, queried through ``embeddings``
    when it is a ``text2shacl.ontology.embeddings.embeddings.Embedder`` (tests inject a fake provider) or else the default Qwen3
    embedder (built now; nothing is embedded until a run links), with the hybrid RRF retention of the settings.
    ``TEXT2SHACL_ONTOLOGY_EMBEDDINGS=off`` turns that channel off explicitly (ablation, historical reproduction, the
    offline test harness): the factory says so in ``factory.semantic_channel``. ``source: in_run`` keeps the earlier
    in-run semantic index (``inference.models.build_embeddings`` or ``embeddings``, behind ``SemanticEmbedder``)."""
    from text2shacl.config import OntologyLinkerSettings, RunConfigError
    from text2shacl.config.schema import HybridRetrievalSettings

    settings = settings if settings is not None else OntologyLinkerSettings()
    from text2shacl.understanding.linking.factory import linker_runner_factory
    from text2shacl.ontology.retrieval.candidates import semantic_embedder
    from text2shacl.understanding.linking.runner import RetrievalPolicy

    semantic, embedder, vector_embedder, hybrid = settings.semantic, None, None, None
    in_run = semantic.in_run if semantic.enabled and semantic.source == "in_run" else None
    channel = "disabled_by_configuration"
    if semantic.enabled and not in_run:
        from text2shacl.ontology.embeddings.embeddings import Embedder
        from text2shacl.ontology.embeddings.vector_resources import EMBEDDINGS_SWITCH, default_embedder, embeddings_disabled
        from text2shacl.ontology.retrieval.hybrid import LinkerHybridPolicy
        injected = getattr(resources, "linker_embedder", None)  # The vector channel's only
        if isinstance(embeddings, Embedder):
            vector_embedder, channel = embeddings, "vector_index"
        elif injected is not None:
            if not isinstance(injected, Embedder):
                raise RunConfigError("ontology_linker.semantic", "resources.linker_embedder must be an "
                                                                 "text2shacl.ontology.embeddings.embeddings.Embedder")
            vector_embedder, channel = injected, "vector_index"
        elif embeddings is not None:
            raise RunConfigError("ontology_linker.semantic", "the vector-index channel takes an "
                                                             "text2shacl.ontology.embeddings.embeddings.Embedder")
        elif embeddings_disabled():
            channel = f"disabled_by_environment ({EMBEDDINGS_SWITCH})"
        else:
            limiter = getattr(resources, "attempt_limiter", None)
            vector_embedder, channel = default_embedder(**({"attempt_limiter": limiter} if limiter is not None
                                                           else {})), "vector_index"
        if vector_embedder is not None:
            fusion = settings.hybrid if settings.hybrid is not None else HybridRetrievalSettings()
            hybrid = LinkerHybridPolicy(candidate_limit=fusion.candidate_limit, depth=fusion.depth,
                                        rrf_k=fusion.rrf_k, vector_fusion=fusion.vector_fusion)
    if in_run:
        channel = "in_run"
        if embeddings is None:
            from text2shacl.inference.models import build_embeddings
            from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy

            try:
                embeddings = build_embeddings(
                    backend=in_run.backend, model=in_run.model,
                    retry=RetryPolicy(**dataclasses.asdict(in_run.retries)),
                    timeouts=TimeoutPolicy(connect_seconds=min(TimeoutPolicy().connect_seconds,
                                                               in_run.timeout_seconds),
                                           read_seconds=in_run.timeout_seconds,
                                           model_seconds=in_run.timeout_seconds),
                    **({"attempt_limiter": resources.attempt_limiter}
                       if getattr(resources, "attempt_limiter", None) is not None else {}))
            except Exception as exc:
                raise RunConfigError("ontology_linker.semantic", f"the embeddings cannot be built: "
                                                                 f"{type(exc).__name__}: {exc}")
        try:
            embedder = semantic_embedder(embeddings, embedding_model_id=f"{in_run.backend}:{in_run.model}")
        except (TypeError, ValueError) as exc:
            raise RunConfigError("ontology_linker.semantic", str(exc))
    lexical = settings.non_hybrid_lexical
    policy = RetrievalPolicy(lexical_limit=lexical.limit, lexical_min_score=lexical.min_score,
                             semantic_limit=in_run.limit if in_run else None,
                             semantic_min_score=in_run.min_score if in_run else None,
                             lexical_head_rescue=LEXICAL_HEAD_RESCUE)
    context = settings.ontology_context
    factory = linker_runner_factory(policy, semantic_embedder=embedder, ontology_context=context.enabled,
                                    context_evidence=context.record_evidence, vector_embedder=vector_embedder,
                                    hybrid=hybrid, **({"ontology_store": resources.ontology_store}
                                                      if getattr(resources, "ontology_store", None) is not None
                                                      else {}))
    factory.semantic_channel = channel
    return factory


def _document_diagnostics(serialization, report) -> Optional[dict]:
    """The demonstrated cardinality contradictions of the serialized (internal) document, attributed to the
    constraints whose root shapes hold them; None without a document. Non-destructive: nothing else reads it to decide
    (``text2shacl.shacl.contradictions.POLICY``). A failing check is said, never a silent empty list."""
    if not serialization or not serialization.get("turtle_bytes"):
        return None
    owners = {iri: cid for cid, iri in ((report or {}).get("shape_iris") or {}).items()}
    base = {"policy": CONTRADICTION_POLICY, "limitation": CONTRADICTION_LIMITATION}
    try:
        document = Graph().parse(data=serialization["turtle_bytes"].decode("utf-8"), format="turtle")
        findings = cardinality_contradictions(document, owners)
    except Exception as exc:
        logger.warn(f"[diagnostics] the contradiction check could not run: {type(exc).__name__}: {exc}")
        return {**base, "contradictions": None, "error": f"{type(exc).__name__}: {exc}"}
    for finding in findings:
        logger.warn(f"[diagnostics] cardinality contradiction on {finding['path']}: sh:minCount "
                    f"{finding['lower_bound']['value']} > sh:maxCount {finding['upper_bound']['value']} "
                    f"({', '.join(finding['constraint_ids']) or 'unattributed'})")
    return {**base, "contradictions": findings}


def _material_assumptions(state) -> List[dict]:
    """The active Assumptions that may drive REVIEW_REQUIRED — the material ones (``material_assumption_ids``,
    computed by ``assumption_materiality`` on the composed contributions). Before it is computed (an early or partial
    state), every active Assumption counts: conservative, never READY by omission. An immaterial one stays active."""
    active = list(state.get("semantic_assumptions") or [])
    material = state.get("material_assumption_ids")
    # one the uncertainty policy accepted is a provisional decision, not a
    # reason for review (never one it did not assess: before materiality, none is accepted).
    accepted = set(state.get("accepted_assumption_ids") or ())
    if material is None:
        return [a for a in active if a["assumption_id"] not in accepted]
    return [a for a in active if a["assumption_id"] in set(material) and a["assumption_id"] not in accepted]


def _confirmed_decisions(state) -> List[dict]:
    """The Assumption records a person confirmed at the final review checkpoint (CONFIRM): retired RESOLVED_BY_PERSON
    with the interaction of a CONFIRMED resolution. Still Text2SHACL's decision in force, now settled by that person."""
    refs = {r["interaction_id"] for r in state.get("review_resolutions") or () if r.get("response") == "CONFIRMED"}
    if not refs:
        return []
    return [r["assumption"] for r in assumption_lifecycle(state.get("assumption_history"), state.get("semantic_assumptions"))
            if r["status"] == "RETIRED" and r["retired"] and r["retired"]["reason"] == "RESOLVED_BY_PERSON"
            and r["retired"]["ref"] in refs]


def _retiring(state, retired, reason: str, ref: Optional[str] = None) -> dict:
    """The update retiring ``retired`` (Assumption records) from the active view ``semantic_assumptions``, each
    on the append-only ``assumption_history`` with its reason — a historical Assumption is never deleted."""
    ids = {a["assumption_id"] for a in retired}
    if not ids:
        return {}
    return {"semantic_assumptions": [a for a in state.get("semantic_assumptions") or [] if a["assumption_id"] not in ids],
            "assumption_history": [*(state.get("assumption_history") or []),
                                   *(assumption_retired(a, reason, ref) for a in retired)]}


def _stale_assumptions(state, *, final: bool = False) -> List[tuple]:
    """(Assumption, retirement reason) for each active Assumption whose decision is no longer in the current
    authoritative lineage — judged only where the current state can tell, never from text:

    - TERM: the mention's active link no longer has the term (a revision, a person, another best effort replaced it);
    - TARGET: the constraint's selection names another target, or was decided by its owner or a person, not by best effort;
    - AUTOMATIC_ALTERNATIVE: the constraint's grounding is no longer the reading it chose (its meaning hash);
    - UNUSED_LINKED_PROPERTY / DISMISSED_UNRESOLVED_MENTION / UNWRITTEN_BOOLEAN: the creating condition no longer holds
      on the current link and grounding;
    - RESOLVED_GAP_VALUE: the constraint's reading became NO_CONSTRAINT;
    - DRAFT_VALUE: (``final``) the constraint holds no drafted R3 draft.

    A constraint whose record is momentarily absent (a selection or grounding being decided again) is not judged."""
    linking, selections = _by_id(state, "ontology_linking_results"), _by_id(state, "ontology_target_selections")
    groundings, contexts, drafts = _by_id(state, "semantic_groundings"), _by_id(state, "ontology_contexts"), _by_id(state, "hitl_drafts")
    constraints = _by_id(state, "constraints")
    found = []
    for assumption in state.get("semantic_assumptions") or []:
        cid, kind, origin = assumption["constraint_id"], assumption["kind"], (assumption.get("basis") or {}).get("origin")
        decision, grounding = assumption["decision"], groundings.get(cid)
        meaning = (grounding or {}).get("semantic_constraint") if (grounding or {}).get("status") in (
            "GROUNDED", "DIRECT_SYNTHESIS_REQUIRED") else None
        mention_id = str(assumption["gap_id"]).split(":", 3)[3] if str(assumption["gap_id"]).count(":") >= 3 else None
        record = linking.get(cid)
        rows = list(zip(record["mentions"], record["links"], record["decisions"])) if record else []
        row = next(((m, l, d) for m, l, d in rows if m["mention_id"] == mention_id), None)
        reason = None
        if kind == "TERM" and record is not None:
            term = decision["term"]
            # Held while the mention's link in force is still this term AND still not an authoritative decision (a best
            # effort, or a revision); an authoritative Linker decision or a person's settles the uncertainty.
            def unsettled(d):
                return ((d or {}).get("decided_by") or {}).get("method") in ("automatic_best_effort", "linker_revision")
            if term.get("mention_id") is not None:
                current = next(((l, d) for m, l, d in rows if m["mention_id"] == term["mention_id"]), None)
                held = current is not None and current[0]["outcome"] == "linked" and current[0]["uri"] == term["iri"] \
                    and unsettled(current[1])
            else:
                current, held = None, any(l["outcome"] == "linked" and l["uri"] == term["iri"] and unsettled(d)
                                          for _, l, d in rows)
            if not held:
                method = ((current or (None, {}))[1].get("decided_by") or {}).get("method")
                reason = "RESOLVED_BY_PERSON" if method == "human_clarification" else "STALE_DECISION"
        elif kind == "TARGET" and cid in selections:
            selection = selections[cid]
            target = selection["selection"].get("target") or {}
            method = ((selection.get("decision") or {}).get("decided_by") or {}).get("method")
            if method != "automatic_best_effort" or target.get("uri") != decision["target"]["iri"] \
                    or target.get("kind") != decision["target"]["kind"]:
                # A person's decision (the Selector's human_* methods: a choice among its candidates, or a named target).
                reason = "RESOLVED_BY_PERSON" if str(method).startswith("human_") else \
                    "SUPERSEDED_BY_TARGET_SELECTION" if method != "automatic_best_effort" else "STALE_DECISION"
        elif origin == "AUTOMATIC_ALTERNATIVE" and grounding is not None:
            chosen = (assumption.get("basis") or {}).get("meaning_sha256")
            if meaning is None or meaning_sha256(meaning["expression"]) != chosen:
                reason = "STALE_READING"
        elif origin == "UNUSED_LINKED_PROPERTY" and grounding is not None:
            held = meaning is not None and row is not None and row[1]["outcome"] == "linked" \
                and set(row[1]["entity_types"]) & set(PROPERTY_ENTITY_TYPES) \
                and mention_id not in (grounding.get("immaterial_mentions") or ()) \
                and not reading_uses(meaning, row[1]["uri"], contexts.get(cid))
            reason = None if held else "STALE_READING"
        elif origin == "DISMISSED_UNRESOLVED_MENTION" and grounding is not None:
            held = grounding.get("status") == "GROUNDED" and row is not None and row[1]["outcome"] == "no_link" \
                and row[2].get("no_link_reason") == "no_suitable_candidate" \
                and mention_id not in (grounding.get("immaterial_mentions") or ())
            # (An explicit term the constraint gained later says nothing about this mention: never a reason to retire it.)
            reason = None if held else "STALE_READING"
        elif origin == "UNWRITTEN_BOOLEAN" and grounding is not None:
            constraint = constraints.get(cid) or {}
            held = meaning is not None and decision["value"]["lexical_form"] in unwritten_booleans(
                meaning["expression"], constraint.get("source_requirement") or constraint.get("text") or "",
                _accounted_booleans(state, cid))
            reason = None if held else "STALE_READING"
        elif origin == "RESOLVED_GAP_VALUE" and grounding is not None:
            # The value enters the reading through the grounding input; a reading that is NO_CONSTRAINT enforces nothing
            # with it. (A reading that exists keeps it: whether it uses the value is not decided from the text.)
            reason = "STALE_READING" if grounding.get("status") == "NO_CONSTRAINT" else None
        elif origin == "DRAFT_VALUE" and final:
            reason = None if (drafts.get(cid) or {}).get("status") == "DRAFTED" else "STALE_DECISION"
        if reason:
            found.append((assumption, reason))
    return found


def _settled_liveness(state, *, final: bool = False) -> dict:
    """The update retiring every stale Assumption (``_stale_assumptions``), grouped by reason, in state order."""
    update, current = {}, dict(state)
    stale = _stale_assumptions(state, final=final)
    for reason in dict.fromkeys(r for _, r in stale):
        step = _retiring(current, [a for a, r in stale if r == reason], reason)
        current.update(step)
        update.update(step)
    return update


def _invalidated(state, cids: List[str], last: int) -> dict:
    """The update dropping, for each constraint of ``cids``, every record after ``_PIPELINE_RECORDS[last]`` — and,
    when its context is replaced or among them, its context loop bookkeeping (rounds, requests, final attempts),
    and when its plan is among them, its artifact versions, recovery attempts and route history: what a new
    attempt of an earlier node makes stale. Only the lists the state holds are touched."""
    if not cids:
        return {}
    drop = set(cids)
    later = _PIPELINE_RECORDS[last + 1:]
    update = {key: [item for item in state[key] if item["constraint_id"] not in drop]
              for key in later if state.get(key) is not None}
    if _PIPELINE_RECORDS.index("ontology_contexts") >= last:
        update["context_rounds"] = {stage: {c: n for c, n in rounds.items() if c not in drop}
                                    for stage, rounds in (state.get("context_rounds") or {}).items()}
        update["context_request_fingerprints"] = {
            stage: {c: prints for c, prints in seen.items() if c not in drop}
            for stage, seen in (state.get("context_request_fingerprints") or {}).items()}
        update["context_final_attempts"] = {stage: [c for c in finals if c not in drop]
                                            for stage, finals in (state.get("context_final_attempts") or {}).items()}
    if "constraint_plans" in later:
        update.update({key: [item for item in state[key] if item["constraint_id"] not in drop]
                       for key in _CONSTRAINT_HISTORIES if state.get(key) is not None})
    return update


def _scope_link_update(state, revised, *, source: str = "link_revision") -> dict:
    """The one consequence of a new revision of a requirement-level link (``RequirementLinkingResult`` ``revised``, the
    Linker's: ``supersede_requirement_link``): the requirement's record is replaced — one record, so every constraint
    that inherits the scope reads the new decision (``scope_links``), and no per-constraint copy exists to go stale —;
    the constraints that inherit the scope and whose target selection the change can move lose that selection and what
    rests on it (the Selector, never this code, decides again): the Selector reads the scope link (a
    candidate, the inherited-scope rule), so a dependent is, as for a local link (``_selection_rests_on``), a selection
    that cites it, one with no target or a best-effort one, or one a class link could change — never a configured one,
    nor a person's choice that does not cite it. A selection citing a link revised to the same URI follows the new
    revision (its link ids and held copy), as a local one does. Every other record stands (no grounding input, context or
    local link holds a scope link). Each superseded link is logged (``link_revision_log``, ``constraint_id`` None: the
    requirement's, ``requirement_ref`` its owner). No model, no budget."""
    ref = revised["requirement_ref"]
    inheriting = inheriting_constraints(state.get("constraints") or [], ref)
    if not inheriting:
        raise LinkingResultError("requirement_ref", f"no constraint of the state inherits a scope of {ref}")
    validate_requirement_linking_result(revised, scope_text=inheriting[0]["source_requirement"])
    held = [r for r in state.get("requirement_linking_results") or [] if r["requirement_ref"] == ref]
    if len(held) != 1:
        raise LinkingResultError("requirement_linking_results", f"{ref} has {len(held)} records, not one")
    before = held[0]
    new_ids = {link["link_id"] for link in revised["links"]}
    superseded = [(n, link) for n, link in enumerate(before["links"]) if link["link_id"] not in new_ids]
    pairs = [(previous, next(l for l in revised["links"] if l["mention_id"] == previous["mention_id"]))
             for _, previous in superseded]
    selections = _by_id(state, "ontology_target_selections")
    dependents, followed = [], []
    for constraint in inheriting:
        cid = constraint["constraint_id"]
        selection = selections.get(cid)
        if selection is None:
            continue
        moved = [(old, new) for old, new in pairs if (old["outcome"], old["uri"]) != (new["outcome"], new["uri"])]
        same = [(old, new) for old, new in pairs if (old, new) not in moved
                and old["link_id"] in selection["selection"]["link_ids"]]
        if any(_selection_rests_on(selection, old, new) for old, new in moved):
            dependents.append(cid)
        elif same:
            followed.append(_followed_scope(selection, same, ref, revised))
    update = _invalidated(state, dependents, _PIPELINE_RECORDS.index("ontology_linking_errors"))
    if followed:
        # The selection stands under the new id, as a local one does (_link_changed): what was built from the old id —
        # its context anchors, its grounding input and after — is rebuilt from it.
        ids = [f["constraint_id"] for f in followed]
        update.update(_invalidated({**state, **update}, ids, _PIPELINE_RECORDS.index("ontology_target_selection_errors")))
        update["ontology_target_selections"] = _merged(update.get("ontology_target_selections",
                                                                  state.get("ontology_target_selections")),
                                                       ids, followed, _order(state))
    if dependents:
        update["target_selection_history"] = [*(state.get("target_selection_history") or []), *(
            {"constraint_id": cid, "interaction_id": None, "replaced_by": None, "selection": selections[cid]}
            for cid in dependents)]
    update["requirement_linking_results"] = [revised if r["requirement_ref"] == ref else r
                                             for r in state.get("requirement_linking_results") or []]
    log = list(state.get("link_revision_log") or [])
    for n, previous in superseded:
        new = next(l for l in revised["links"] if l["mention_id"] == previous["mention_id"])
        log.append({**_revision_record(None, source, "REVISED", mention_id=previous["mention_id"],
                                       previous_link=previous, previous_decision=before["decisions"][n],
                                       new_link_id=new["link_id"],
                                       invalidated_from="TARGET_SELECTION" if dependents else None),
                    "requirement_ref": ref, "dependents": dependents})
    update["link_revision_log"] = log
    return update


def _scope_evidence(state, constraint) -> dict:
    """The Target Selector's scope evidence of ``constraint`` in ``state``: its inherited scope and the links of that
    scope in force (``scope_links``; none when the requirement's record cannot be read)."""
    try:
        links = _scope_links_of(constraint, state.get("requirement_linking_results") or ())
    except LinkingResultError:
        links = ()
    return {"inherited_scope": constraint.get("inherited_scope") if links else None, "scope_links": links}


def _followed_scope(selection, same, ref, revised) -> dict:
    """A selection citing a scope link revised to the same URI, following the new revision: its link ids and its held
    copy of the link."""
    followed = copy.deepcopy(selection)
    renamed = {old["link_id"]: new for old, new in same}
    ids = [renamed[item]["link_id"] if item in renamed else item for item in followed["selection"]["link_ids"]]
    followed["selection"]["link_ids"] = ids
    followed["decision"]["from_link_ids"] = ids
    index = {link["link_id"]: (mention, link) for mention, link in zip(revised["mentions"], revised["links"])}
    followed["scope_links"] = [{"requirement_ref": ref, "mention": copy.deepcopy(index[i][0]), "link": copy.deepcopy(index[i][1])}
                               for i in ids if i in index]
    for entry in followed.get("candidates") or []:
        if entry["link_id"] in renamed:
            entry["link_id"] = renamed[entry["link_id"]]["link_id"]
    return followed


def _selection_rests_on(selection, previous, new) -> bool:
    """Whether a changed link can change this selection's answer. A configured target never moves; one citing the link
    cannot stand; the Selector's candidates and strategies read the linked classes and individuals, and a best-effort
    strategy reads every linked term; a property nobody cites changes neither. A person's choice stands unless it cites it."""
    decided = selection["selection"]
    if decided["source"] == "configured":
        return False
    if previous is not None and previous["link_id"] in decided["link_ids"]:
        return True
    if decided["source"] == "explicit" or chosen_by_person(selection):
        return False
    # By method: a best-effort target taken from a link has source "link".
    if decided["target"] is None or selection["decision"]["decided_by"]["method"] == "automatic_best_effort":
        return True
    types = {*((previous or {}).get("entity_types") or ()), *new["entity_types"]}
    return bool(types & {"class", "individual"})


def _carried_nominations(state, cid, gap) -> List[str]:
    """The best effort's nominations for ``gap`` — its own, then those
    the Grounder made for the same mention and role in an earlier round of this run (its link-revision requests), minus
    every term that mention was already linked to (one the Grounder then found wrong). A later round that leaves out a
    nomination is no evidence against it; a nomination is still evidence only, never a decision."""
    nominated = list(gap.get("nominated") or [])
    mention_id = gap.get("mention_id")
    if not mention_id:
        return nominated
    carried, linked_before = [], set()
    for record in state.get("link_revision_log") or ():
        if record.get("constraint_id") != cid:
            continue
        request = record.get("request") or {}
        if request.get("requested_by") == "semantic_grounder" and gap.get("role") == request.get("needed_role") \
                and mention_id in (record.get("mention_id"), request.get("mention_id")):
            carried += [uri for uri in request.get("nominated") or ()
                        if isinstance(uri, str) and uri not in nominated and uri not in carried]
        previous = record.get("previous_link") or {}
        if previous.get("mention_id") == mention_id and previous.get("uri"):
            linked_before.add(previous["uri"])
    return nominated + [uri for uri in carried if uri not in linked_before]


def _revision_record(cid, source, status, *, reason_code=None, request=None, identity=None, mention_id=None, previous_link=None,
                     previous_decision=None, new_link_id=None, nomination_driven=False, invalidated_from=None,
                     retired_assumptions=(), eligibility=None) -> dict:
    """One line of ``link_revision_log``, which outlives the snapshot: a linking result drops what a revision supersedes.
    ``eligibility``: the Linker's gate verdict (``revision_eligibility``) for a request that reached it, else None."""
    return {"revision_request_id": (request or {}).get("revision_request_id", identity), "constraint_id": cid, "source": source,
            "status": status, "reason_code": reason_code, "request": copy.deepcopy(request), "mention_id": mention_id,
            "previous_link": copy.deepcopy(previous_link), "previous_decision": copy.deepcopy(previous_decision),
            "new_link_id": new_link_id, "nomination_driven": nomination_driven, "invalidated_from": invalidated_from,
            "retired_assumptions": list(retired_assumptions), "eligibility": copy.deepcopy(eligibility)}


def _occurrence(linking, text, gap) -> tuple:
    """(the gap's mention or None, the request identity or None). A phrase over a mention's span is that mention."""
    mention = next((m for m in linking["mentions"] if m["mention_id"] == gap.get("mention_id")), None)
    if mention is not None:
        start, end = mention["span"]["start"], mention["span"]["end"]
    elif gap.get("phrase") and gap["phrase"] in text:
        start = text.index(gap["phrase"])
        end = start + len(gap["phrase"])
        mention = next((m for m in linking["mentions"] if (m["span"]["start"], m["span"]["end"]) == (start, end)), None)
    else:
        return None, None
    return mention, revision_request_id(linking["constraint_id"], start, end)


def _revision_trace(state, cid, record, config) -> list:
    trace = _Trace(state, config)
    trace.add("resolve_semantic_gaps", "GROUNDING", [cid], None, "link_revision", record["reason_code"], None,
              capture=lambda: {"output": record}, provenance=trace_capture.decision_link_revision(record))
    return trace.events


def _settled_record(state, cid, constraint, gap, config) -> dict:
    """The one refusal a settled mention leaves on the record; a repeat adds nothing."""
    linking = _by_id(state, "ontology_linking_results")[cid]
    mention, identity = _occurrence(linking, constraint["text"], gap)
    log = state.get("link_revision_log") or []
    if identity is None or any(r["revision_request_id"] == identity and r["reason_code"] == "human_settled" for r in log):
        return {}
    record = _revision_record(cid, "link_revision", "REFUSED", reason_code="human_settled", identity=identity,
                              mention_id=mention["mention_id"] if mention else None)
    return {"link_revision_log": [*log, record], "execution_trace": _revision_trace(state, cid, record, config)}


def _fallback_revision(state, cid, mention_id, previous_link, previous_decision, linking, config) -> dict:
    """R3/R4's link, on the record like any other. It cites no selection: it keeps the target, and rebuilds from the context on."""
    new = next(l["link_id"] for l in linking["links"] if l["mention_id"] == mention_id)
    record = _revision_record(cid, "best_effort", "REVISED", mention_id=mention_id, previous_link=previous_link,
                              previous_decision=previous_decision, new_link_id=new, invalidated_from="CONTEXT")
    return {"link_revision_log": [*(state.get("link_revision_log") or []), record],
            "execution_trace": _revision_trace(state, cid, record, config)}


def _linked(state, cid, link_id) -> bool:
    linking = _by_id(state, "ontology_linking_results")[cid]
    return any(l["link_id"] == link_id and l["outcome"] == "linked" for l in linking["links"])


def _then(following: str):
    def route(state) -> str:
        return "finalize" if state.get("system_error") else following
    return route


def _stopping_when_suspended(router):
    """``router``, except that a run with a pending interaction goes nowhere: not even to ``finalize``, which would give
    it a result."""
    def route(state) -> str:
        return END if state.get("pending_interaction") is not None else router(state)
    return route


def _document_router(following: str):
    """After a document check: back to the recovery loop when a document recovery round is due; on otherwise."""
    def route(state) -> str:
        if state.get("system_error"):
            return "finalize"
        return _RECOVERY_LOOP[0] if (state.get("document_recovery") or {}).get("pending") else following
    return route


def _link_dependents(before, after, cid: str) -> List[str]:
    """The other constraints whose grounding a change of ``cid``'s links (``before`` -> ``after``) makes stale: a
    grounding that rests on the requirement inventory (``rests_on_requirement_inventory``: a CLOSED shape) and whose
    inventory, rebuilt
    from ``after``, is not the one it was grounded with — a supporting link superseded (another URI, no_link, the same
    URI under a new revision), a property added, a sibling moved off or onto its target. A change no inventory sees
    (another requirement, another target) leaves it standing."""
    inputs, groundings = _by_id(before, "constraint_grounding_inputs"), _by_id(before, "semantic_groundings")
    return [other for other in _order(before) if other != cid and other in inputs
            and rests_on_requirement_inventory(groundings.get(other))
            and (inputs[other].get("requirement_properties") or []) != _requirement_properties(after, other)]


def closed_inventory_gaps(state) -> List[dict]:
    """For each constraint whose current grounding is a CLOSED shape resting on the requirement inventory
    (``rests_on_requirement_inventory``), what the records show that inventory may miss
    (``requirement_inventory_gaps``), each finding tagged with that constraint (``closed_constraint_id``)."""
    found = []
    for grounding in state.get("semantic_groundings") or []:
        cid = grounding["constraint_id"]
        if grounding.get("status") != "GROUNDED" or not rests_on_requirement_inventory(grounding):
            continue
        selection = _by_id(state, "ontology_target_selections").get(cid)
        target = ((selection or {}).get("selection") or {}).get("target")
        found += [{"closed_constraint_id": cid, **gap} for gap in requirement_inventory_gaps(
            cid, constraints=state.get("constraints") or [], linking_results=state.get("ontology_linking_results") or [],
            target_selections=state.get("ontology_target_selections") or [], target=target)]
    return found


# the HITL draft fallback (R3)
# binds a term only with evidence of meaning, and never authorizes a property ranked against the whole constraint text;
# R1 carries the Grounder's earlier nominations for the same mention and role. False restores the legacy behavior
# exactly, for comparisons with trees captured before it (tests/support/best_effort_neutral.py); production never sets it.
R3_REQUIRES_EVIDENCE = True
CARRY_NOMINATIONS = True


# Up to this many lexical candidates cut by the configured limit are kept when the mention's
# head noun names them (``ontology_candidate_retrieval.head_noun_rescue``); bounded, model-free, the Linker decides.
LEXICAL_HEAD_RESCUE = 3


def _requirement_properties(state, cid: str) -> list:
    """The requirement-level property inventory of one constraint (CLOSED evidence): its siblings' linked
    property identities on the same target, from the records only (``requirement_property_evidence``) — never a
    sibling's grounding or condition."""
    selection = _by_id(state, "ontology_target_selections").get(cid)
    target = ((selection or {}).get("selection") or {}).get("target")
    return requirement_property_evidence(cid, constraints=state.get("constraints") or [],
                                         linking_results=state.get("ontology_linking_results") or [],
                                         target_selections=state.get("ontology_target_selections") or [],
                                         target=target)


def _final_view(state, stage: str):
    """The view of a constraint granted its final attempt in ``stage``."""
    finals = set((state.get("context_final_attempts") or {}).get(stage) or [])
    return lambda view, cid: {**view, "final_context_attempt": True} if cid in finals else view


def _route_failure(validation, correction) -> str:
    """Why a planned route ended without an approved artifact."""
    if (correction or {}).get("artifact") is not None:
        return "correction_not_approved"
    if (correction or {}).get("status") == "FAILED":
        return correction.get("reason_code") or "correction_failed"
    status = (validation or {}).get("status")
    if status in (None, "NOT_APPLICABLE"):
        return "no_artifact"
    return "validation_failed" if status == "INVALID" else "not_semantically_verified"


def _loop_router(stage: str, pending_target: str, after: str):
    """To ``pending_target`` while an active constraint of ``stage`` still asks
    for context; on to ``after`` once none does."""
    def route(state) -> str:
        if state.get("system_error"):
            return "finalize"
        return pending_target if _retrieving(state, stage) else after
    return route


def _outcome(items) -> str:
    if not items:
        return "no_result"
    item = items[0]
    if "status" in item:
        return str(item["status"])
    if "selection" in item:  # a target selection: whether it chose a target (never which)
        return "selected" if item["selection"]["target"] else "no_target"
    if "summary" in item:  # an ontology linking comparison: its agreement, a diagnostic
        return str(item["summary"]["agreement"])
    return "artifact" if "graph" in item else "result"


class _Trace:
    """The run's trace so far plus this node's events (a new list: state is never mutated)."""

    def __init__(self, state, config=None):
        self.events = list(state.get("execution_trace") or [])
        self.recorder = _recorder_of(config)

    def add(self, node, stage, constraint_ids, round_, outcome, error_type, duration_ms, *, message=None,
            scope=None, capture=None, affected=None, variant=None, recovery=None, provenance=None):
        """One event of the light trace and, when a recorder runs, its trace step
        (``affected``: the constraints a global step concerns, for the trace only). ``provenance``: the step's
        decision provenance (``trace_capture.decision_*``), on the event itself, whatever the trace level."""
        event = {"seq": len(self.events) + 1, "node": node, "stage": stage,
                 "constraint_ids": list(constraint_ids), "round": round_, "outcome": outcome,
                 "error_type": error_type,
                 "duration_ms": round(duration_ms, 3) if duration_ms is not None else None}
        if provenance is not None:
            event["provenance"] = provenance
        self.events.append(event)
        if self.recorder is not None:  # the persistent trace: the same step, mapped to its agent and action
            self.recorder.add_step(node, outcome=outcome, constraint_ids=affected or constraint_ids, round_=round_,
                                   stage=stage,
                                   error_type=error_type, error_message=message, error_scope=scope,
                                   duration_ms=duration_ms, capture=capture if self.recorder.config.full else None,
                                   variant=variant, recovery=recovery, provenance=provenance)


# The agents that cannot do their work for a constraint without a model. Not the Critic, which answers without one for all
# but a direct synthesis, nor the Target Selector, with a configured target or no candidate: their own outcome must stand,
# and a call they do need is refused like any other.
_MODEL_DRIVEN = frozenset({"ontology_linker", "semantic_grounder", "direct_sparql_synthesizer", "ir_free_generator",
                           "constraint_strategy_planner",
                           "corrector"})


def _no_model_left(config, agent_name: str, constraint_id: str, view: Mapping[str, Any]) -> Optional[dict]:
    """The stop of a constraint whose agent needs a call its budget, or the run's, no longer allows: without asking, and
    so with no attempt to refuse. Every later route of that constraint ends here too, and no other is affected unless the
    budget is the run's. A Grounder with no target needs no model, and keeps its own outcome."""
    meter = ((config or {}).get("configurable") or {}).get("budget")
    if meter is None or agent_name not in _MODEL_DRIVEN:
        return None
    selection = (view.get("ontology_target_selections") or [{}])[0].get("selection") or {}
    if agent_name == "semantic_grounder" and selection and selection.get("target") is None:
        return None
    signal = meter.model_call_refused(agent_name, constraint_id)
    if signal is None:
        return None
    return {"type": BUDGET_EXHAUSTED, "message": str(BudgetExhausted(signal)), "constraint_id": constraint_id}


def _budget_field(config, error: Mapping[str, Any]) -> dict:
    """What a failure record, or a system error, says of a budget that stopped the work: the state needs no trace to know."""
    meter = ((config or {}).get("configurable") or {}).get("budget")
    if error.get("type") != BUDGET_EXHAUSTED or meter is None or meter.last_exhaustion is None:
        return {}
    return {"budget": budget_cause(meter.last_exhaustion)}


def _charging(config, constraint_id: str):
    """What the calls made inside charge: this constraint, in the run's budget."""
    meter = ((config or {}).get("configurable") or {}).get("budget")
    return meter.constraint(constraint_id) if meter is not None else contextlib.nullcontext()


def _keeping_budget_usage(node, name: Optional[str] = None):
    """A graph node whose update also says what the run has consumed so far, and every model call it has made (
    ``model_call_log``, each call under this node's ``name``): the state is always current, whichever node a run stops
    or resumes after. One place, so that no node can forget it, and no record of the pipeline holds it."""
    @functools.wraps(node)
    def run(state, config: RunnableConfig) -> dict:
        if state.get("pending_interaction") is not None:  # whatever routed here: a suspended run does no work
            raise InteractionRefused("run_suspended", getattr(node, "__name__", "node"), "the run waits for a person")
        meter = ((config or {}).get("configurable") or {}).get("budget")
        control = ((config or {}).get("configurable") or {}).get("control")
        try:
            if control is not None:  # a safe point: nothing of this node has run
                control.before_node(name or getattr(node, "__name__", "node"))
            with call_provenance.orchestration(node=name):
                update = node(state, config) if "config" in inspect.signature(node).parameters else node(state)
        except RunInterrupted as exc:
            # Before the node (a pause or cancel request) or inside it (a budget refusal before a provider attempt):
            # the checkpoint is this node's boundary, with what the run has consumed until now.
            if exc.checkpoint is None:
                exc.checkpoint = {"entry_node": name or getattr(node, "__name__", "node"), "state": {
                    **state, **({"budget_usage": meter.snapshot(), "model_call_log": meter.call_log(),
                                 "model_call_refusals": meter.refusal_log()} if meter is not None else {})}}
            if meter is not None:
                exc.budget_usage = meter.snapshot()
            raise
        except BudgetExhausted as exc:  # what no agent turned into its own outcome stops the run, under its own cause
            update = {"system_error": {"node": getattr(node, "__name__", "node"), "agent": exc.signal["component"],
                                       "type": BUDGET_EXHAUSTED, "message": str(exc),
                                       "constraint_id": exc.signal["constraint_id"],
                                       "budget": budget_cause(exc.signal)}}
        except BaseException as exc:
            # A fatal exception aborts the run by design, with no state to resume from: this snapshot, on the exception
            # itself, is the last usage to be had, in this process. Surviving a crash is persistence's, not this.
            if meter is not None:
                exc.budget_usage = meter.snapshot()
            raise
        progress.node_finished(name or getattr(node, "__name__", "node"), state, update)  # observes only
        return {**(update or {}), "budget_usage": meter.snapshot(), "model_call_log": meter.call_log(),
                "model_call_refusals": meter.refusal_log()} \
            if meter is not None else update
    return run


def _recorder_of(config) -> Optional[TraceRecorder]:
    return ((config or {}).get("configurable") or {}).get("recorder")


def _call_mark(config) -> int:
    """Where the run's call log stands now: what a step's calls are counted from."""
    meter = ((config or {}).get("configurable") or {}).get("budget")
    return len(meter.calls) if meter is not None else 0


def _calls_since(config, mark: int) -> List[dict]:
    """The calls made since ``mark`` (a step's own calls, in order)."""
    meter = ((config or {}).get("configurable") or {}).get("budget")
    return [dict(record) for record in meter.calls[mark:]] if meter is not None else []


def _canonical_term(state, answer) -> dict:
    """An explicit term with its one canonical IRI, resolved under the request's own prefixes."""
    request, generation = state["request"], generation_options(state["request"].options)
    return {**answer, "iri": check_clarification_term(
        state["ontology_graph"], answer["iri"], answer["role"], external=answer.get("external", False),
        prefixes=_explicit_prefixes(request.prefixes, str(generation.get("prefixes") or "")),
        shape_namespace=generation.get("shape_namespace"))}


def _link_role(link) -> str:
    """The role of a real link, from its entity types."""
    types = set(link["entity_types"])
    return "class" if "class" in types else "individual" if "individual" in types else "property"


def _accounted_booleans(state, cid):
    """Boolean values this constraint was given, not a model's choice: a clarification, a resolved value, or a
    supplementary value its meaning uses."""
    meaning = (_by_id(state, "semantic_groundings").get(cid) or {}).get("semantic_constraint") or {}
    return {v.get("lexical_form") for v in (state.get("resolved_values") or {}).get(cid, ())
            if str(v.get("datatype") or "").casefold().endswith("boolean")} | {
        use["value"] for use in (meaning.get("provenance") or {}).get("supplementary_values") or ()}


def vacuous_configured_targets(state) -> List[str]:
    """The constraints whose decided reading the configured target makes vacuous (``vacuous_target``), from the
    current grounding and selection: a configured decision, reviewed without an Assumption."""
    selections = _by_id(state, "ontology_target_selections")
    return [g["constraint_id"] for g in state.get("semantic_groundings") or []
            if g.get("status") in ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED")
            and ((selections.get(g["constraint_id"]) or {}).get("selection") or {}).get("source") == "configured"
            and vacuous_target(g["semantic_constraint"])]


def _completion_review_required(state):
    return bool(_completion_reasons(state))


def _completion_reasons(state):
    reasons = []
    links = [{**d, "constraint_id": r["constraint_id"]} for r in state.get("ontology_linking_results") or []
             for d in r["decisions"]]
    targets = state.get("ontology_target_selections") or []
    constraints = _by_id(state, "constraints")
    literals = [value for g in state.get("semantic_groundings") or [] if g["status"] in ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED")
                for value in unwritten_booleans(g["semantic_constraint"]["expression"],
                                                constraints[g["constraint_id"]].get("source_requirement")
                                                or constraints[g["constraint_id"]]["text"],
                                                _accounted_booleans(state, g["constraint_id"]))]
    # a decision a person confirmed at the final review checkpoint is
    # recorded too — retired from the active view by that person (RESOLVED_BY_PERSON, its interaction), on the history.
    recorded = [*(state.get("semantic_assumptions") or []), *_confirmed_decisions(state)]
    missing = unrecorded_material_decisions(links=links, targets=targets, literals=literals, assumptions=recorded)
    # Keyed by (owner, link id): a requirement's L:R.M1#1 is never another requirement's, nor overwritten by it.
    active = active_links(state.get("ontology_linking_results") or [], state.get("requirement_linking_results") or [])
    for record in state.get("link_revision_log") or []:
        link = active.get((record["constraint_id"], record["new_link_id"])) if record["nomination_driven"] else None
        # A person's confirmation records it too, as in the branch above (found on a real
        # HITL run, where a confirmed revised link was reported unrecorded).
        if link and not any(a["constraint_id"] == record["constraint_id"] and a["kind"] == "TERM"
                            and a["decision"].get("term", {}).get("iri") == link["uri"]
                            for a in recorded):
            missing.append({"kind": "TERM", "constraint_id": record["constraint_id"], "mention_id": record["mention_id"]})
    if missing:
        reasons.append(review_reason("COMPLETION", "unrecorded_material_decisions",
                                     bounded_join((json.dumps(m, sort_keys=True) for m in missing), 3, "; ")))
    # Only a material Assumption is a reason for review. an omitted mention is
    # missing semantics (unrepresented_mention), never reported as an uncertain decision (semantic_assumption).
    material = _material_assumptions(state)
    if [a for a in material if (a.get("basis") or {}).get("origin") not in OMITTED_SEMANTICS_ORIGINS]:
        reasons.append(review_reason("COMPLETION", "semantic_assumption"))
    if [a for a in material if (a.get("basis") or {}).get("origin") in OMITTED_SEMANTICS_ORIGINS]:
        reasons.append(review_reason("COMPLETION", "unrepresented_mention"))
    # two former Assumptions that are not one keep their result for review, as reasons: a configured target
    # that makes the decided reading vacuous (a Review without an Assumption), and a Linker failure with no exact match
    # (operational: never a semantic Review).
    if vacuous_configured_targets(state):
        reasons.append(review_reason("COMPLETION", "vacuous_configured_target"))
    # A CLOSED shape allows its requirement's inventory, a lower bound; what the records show it may miss keeps
    # the result for review (a warning, never a Review): never an overrestrictive closure in silence.
    incomplete = closed_inventory_gaps(state)
    if incomplete:
        reasons.append(review_reason("COMPLETION", "closed_inventory_incomplete",
                                     bounded_join((json.dumps(g, sort_keys=True) for g in incomplete), 3, "; ")))
    if any(not d["terms"] for d in state.get("linker_degradations") or []):
        reasons.append(review_reason("LINKING", "linker_degraded_no_term"))
    if any((state.get("explicit_terms") or {}).values()):
        reasons.append(review_reason("COMPLETION", "external_term_not_in_ontology"))
    if any(e["reason"] == "NOT_SHACL_EXPRESSIBLE" for e in state.get("excluded_statements") or []):
        reasons.append(review_reason("DECOMPOSITION", "NOT_SHACL_EXPRESSIBLE"))
    if state.get("unresolved_candidates"):
        reasons.append(review_reason("DECOMPOSITION", "unresolved_validation_candidate"))
    return reasons
