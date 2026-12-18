"""What the orchestrator keeps beside the agents' state.

The agents read and write ``WorkflowState``; this extends it with
execution telemetry and loop bookkeeping that only ``system.py`` writes. None
of it enters the Semantic IR, the RDF, a digest or the document provenance:
``run_id`` and ``duration_ms`` vary from run to run by design, everything else
here is deterministic. No LangGraph import: the state is plain data.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, NotRequired, Optional, TypedDict, get_args

from text2shacl.runtime.human_interaction import InteractionRecord, PendingInteraction
from text2shacl.workflows.state import ConstraintExecutionFailure, WorkflowState

# The four stages that may ask for more context, each with its own rounds and
# its own remembered requests: the same retrieval asked in two stages is not a repeat.
ContextStage = Literal["GROUNDING", "DIRECT_SYNTHESIS", "CRITIC"]
CONTEXT_STAGES = get_args(ContextStage)


class TraceEvent(TypedDict):
    """One step of a run. ``seq`` is the authoritative order (never a timestamp)."""

    seq: int
    node: str
    stage: Optional[str]
    constraint_ids: List[str]
    # The context round the step ran in (expansions so far), for loop stages.
    round: Optional[int]
    # The agent's status for the constraint, an expansion outcome, or what a
    # global node produced; operational_failure / system_error when it failed.
    outcome: str
    error_type: Optional[str]
    # Telemetry only: varies between identical runs.
    duration_ms: Optional[float]


class SystemRunError(TypedDict):
    """Why a run stopped as a whole: a request-level failure (decomposition, the
    configuration) or a broken invariant — never one constraint's model failure."""

    node: str
    agent: Optional[str]
    type: str
    message: str
    constraint_id: Optional[str]
    # When the stop is a run-time failure of a constraint's planned structured route (its generator or
    # synthesizer), that constraint's route diagnosis (``system._structured_route_failure``): stage, precise reason, the plan's
    # route and the generation mode attempted. A runtime defect, never a capability gap; it selects no other route.
    constraint_failure: NotRequired[ConstraintExecutionFailure]


# How one recovery attempt tried to obtain an approved artifact: a correction
# (by the route the failure allows), or — in an earlier run only — the move to
# The direct synthesizer (REROUTE_TO_DIRECT is no longer produced; kept
# so that earlier runs' records stay readable).
# CORRECT_WITHOUT_IR: the IR-free route of the ablation workflows only.
RecoveryMechanism = Literal["CORRECT_FROM_REQUIREMENT", "CORRECT_WITHOUT_IR"]


class RecoveryAttempt(TypedDict):
    """One unit of a constraint's recovery budget (``recovery_max_retries``),
    spent only by the orchestrator: every correction it asks for (an earlier
    run's implementation route fallback too), whatever came of it. A count of what was
    asked, not of what ran: a correction with no model call left is an attempt
    with outcome OPERATIONAL_FAILURE, and spends a unit of this and no model call."""

    constraint_id: str
    # 1, 2, ... within the constraint.
    index: int
    mechanism: RecoveryMechanism
    # Why: the eligibility reason of a correction, the route failure of a fallback.
    reason_code: str
    # The artifact the attempt started from: its generation mode and query (None: Core, or none).
    from_generation_mode: Optional[str]
    from_query_sha256: Optional[str]
    # CORRECTED / FAILED / NOT_APPLICABLE (the correction's status), REROUTED,
    # or OPERATIONAL_FAILURE (the corrector's model failed, or no budget allowed
    # its call: the constraint stopped).
    outcome: str


class FullWorkflowState(WorkflowState, total=False):
    # Telemetry identity of this run (uuid4 by default).
    run_id: str
    execution_trace: List[TraceEvent]
    # What the run has consumed (``BudgetLedger.snapshot``). Outside every pipeline record: running a node again spends
    # more, and dropping its records gives nothing back.
    budget_usage: Dict[str, Any]
    # Every call the run's models received, in order (``text2shacl.inference.calls.provenance.ModelCallRecord``): the
    # component, the constraint, the node, the prompt and its version, the attempt and why it was asked again. Like
    # ``budget_usage``, outside every pipeline record and written by every node; observational, read by nothing upstream.
    model_call_log: List[Dict[str, Any]]
    # Every model attempt the run's budget refused, in order (``model_call_provenance.refusal_record``): which
    # operation and attempt it would have been. No call was made: never a ``model_call_log`` record. Observational.
    model_call_refusals: List[Dict[str, Any]]
    # Each constraint's R3/R4 draft decision, appended in order (the last one per constraint is in force):
    # ``{constraint_id, decision (GENERATED, NOT_GENERATED, NOT_APPLICABLE, BLOCKED), reason, normal_path_outcome,
    # stage (hitl_draft_fallback, finalize, suspension), ...}``. The gate's own record; never read to decide a draft.
    draft_decisions: List[Dict[str, Any]]
    # Expansions done so far, per stage and constraint.
    context_rounds: Dict[str, Dict[str, int]]
    # The retrieval requests already expanded, per stage and constraint
    # (``retrieval_request_fingerprint`` as canonical JSON).
    context_request_fingerprints: Dict[str, Dict[str, List[str]]]
    # Per stage, the constraints given their final attempt: their budget was
    # spent (or their request repeated), so they decide without more context.
    context_final_attempts: Dict[str, List[str]]
    # The records of a planned route a constraint left for the direct
    # synthesizer (an earlier run's implementation route fallback), kept for
    # Diagnosis only. Always empty — no route is exchanged for another.
    route_history: List[Dict[str, Any]]
    # Every recovery attempt, in order: the budget each constraint has spent.
    recovery_attempts: List[RecoveryAttempt]
    # Document profile verdict and pending recovery, bounded by the recovery budget.
    document_profile_validation: Optional[Dict[str, Any]]
    document_recovery: Optional[Dict[str, Any]]
    document_recovery_rounds: int
    # The domain prefixes the Serializer may bind (from the request and the ontology).
    domain_prefixes: Dict[str, str]
    system_error: Optional[SystemRunError]
    # Every artifact version a validation was about, in order (constraint, version, artifact, its validation
    # status and structural usability): what the human-review document selects each constraint's best version
    # from. Diagnosis and selection only; never read by an agent.
    artifact_versions: List[Dict[str, Any]]
    # HITL_DRAFT_FALLBACK: per top-level constraint the normal path left without any artifact, the best-effort
    # proposal for human review (never fed back into the normal path, never approved).
    hitl_drafts: List[Dict[str, Any]]
    # A run that may suspend says so (absent: automatic). What it waits for a person on (at most one), and the interactions
    # it has closed (``text2shacl.runtime.human_interaction`` builds what is written). With one pending, nothing runs and no result exists.
    interaction_mode: str
    pending_interaction: Optional[PendingInteraction]
    interaction_history: List[InteractionRecord]
    # Each selection a person's choice replaced, as it was: {constraint_id, interaction_id, replaced_by, selection}.
    target_selection_history: List[Dict[str, Any]]
    # Written by the last node: the public result.
    semantic_gaps: List[Dict[str, Any]]
    # The active Assumptions (still in the current lineage); every one ever taken stays on the append-only
    # ``assumption_history`` (CREATED / RETIRED events, text2shacl.understanding.grounding.semantic_completion.assumption_lifecycle).
    semantic_assumptions: List[Dict[str, Any]]
    assumption_history: List[Dict[str, Any]]
    assumption_counts: Dict[str, int]
    # Each active Assumption's materiality to the final contributions, and the ids that may drive REVIEW_REQUIRED.
    assumption_materiality: List[Dict[str, Any]]
    material_assumption_ids: Optional[List[str]]
    # The run's review sensitivity (absent: the default, 1.0); each
    # admitted uncertainty's policy record (ASSUMPTION or REVIEW, risk, factors, why), written by finalize; the material
    # Assumptions the policy accepted (they no longer keep the result from READY: ``details.provisional_decisions``).
    review_sensitivity: float
    uncertainty_decisions: List[Dict[str, Any]]
    accepted_assumption_ids: List[str]
    # The final review checkpoint (hitl): what each review question stands for (interaction id -> the Review's issue,
    # constraint, kind, Assumptions, bindings), and every answer's resolution, append-only: CONFIRMED, CORRECTED or
    # DELEGATED ("I don't know"). A Review answered once is never asked again for the same issue.
    review_interaction_bindings: Dict[str, Any]
    review_resolutions: List[Dict[str, Any]]
    # (hitl only): the Document Composer's accepted plans by request digest, so the final
    # checkpoint's composition and an unchanged later one are the same document with no further call.
    composition_plans: Dict[str, Any]
    # A Linker failure recovered by exact labels: {constraint_id, cause, terms} (operational, never an Assumption).
    linker_degradations: List[Dict[str, Any]]
    semantic_clarifications: List[Dict[str, Any]]
    used_clarification_ids: List[str]
    # "<clarification id>|<constraint id>": a requirement-wide clarification applies to each constraint it matches, once.
    clarifications_applied: List[str]
    explicit_terms: Dict[str, List[dict]]
    resolved_values: Dict[str, List[dict]]
    completion_rounds: Dict[str, int]
    # Every revision of a link and every request to revise one: outside the pipeline's records, so invalidation cannot erase
    # what bounds a constraint's requests, or what a superseded link was.
    link_revision_log: List[Dict[str, Any]]
    completion_fingerprints: Dict[str, List[str]]
    target_strategies_tried: Dict[str, List[str]]
    semantic_interaction_bindings: Dict[str, Any]
    # The Reviews of the result (text2shacl.review.semantic_reviews), written by finalize; observational, read by nothing upstream.
    semantic_reviews: List[Dict[str, Any]]
    generation_result: Any
