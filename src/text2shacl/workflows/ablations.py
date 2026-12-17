"""The ablation workflows of Text2SHACL: each is ``full`` with one part of the method removed, registered under its own
name (``text2shacl.registry``), never a flag on ``full``.

    without_decomposer      the requirement as one unit (``WholeRequirementAgent``); everything else as full
    without_semantic_ir     Decomposer, Linker, Target Selector, Ontology Context kept; no Grounder, Semantic IR,
                            compilation or IR planning: an LLM strategy planner (CORE / SPARQL) and an LLM generator
                            (``text2shacl.generation.ir_free``), then the Generation validation and correction as full
    without_understanding   no Understanding at all: the whole requirement, a deterministic retrieval of the ontology
                            for it (``requirement_retrieval``), the LLM generator, then validation and correction
    without_correction      full without the Generation Validator, Critic, Corrector and their recovery loop: generated
                            artifacts are admitted by the cross-cutting safety checks alone (``safety_admission``)

Each class only says which graph and which agents it has; the components it adds are workflow-unaware. Every
ablation is automatic only (an interactive request is refused by the system's own ``interaction_mode`` contract), and
records its identity and what it removed in the result's ``details`` (``workflow``).
"""

from __future__ import annotations

import time
from typing import Any, Dict

from langchain_core.runnables import RunnableConfig

from text2shacl.composition.integrator import IntegratorAgent
from text2shacl.generation.ir_free import (
    ConstraintStrategyPlannerAgent,
    IrFreeAuthorityAgent,
    IrFreeCorrectorAgent,
    IrFreeGeneratorAgent,
    retrieval_authority,
)
from text2shacl.generation.planning.planner import PLANNER_ROLE
from text2shacl.generation.validation.validator import safety_admission
from text2shacl.runtime.human_interaction import AUTOMATIC
from text2shacl.runtime.tracing import AgentSpec, AgentType, ExecutionKind, NodeSpec
from text2shacl.understanding.configured_terms import configured_terms
from text2shacl.understanding.context.requirement_retrieval import (
    requirement_context,
    requirement_mention,
    requirement_runner,
)
from text2shacl.understanding.requirement_decomposer import WholeRequirementAgent
from text2shacl.workflows.full.workflow import (
    _LINEAR,
    _LINKER_NODE,
    _RECOVERY_LOOP,
    _TARGET_SELECTOR_NODE,
    AGENT_SPECS,
    CONSTRAINT_LOCAL_ERRORS,
    IR_FREE_LOCAL_ERRORS,
    LINKER_MODEL_ROLES,
    NODE_SPECS,
    FullWorkflow,
    _Trace,
    _active,
    _by_id,
    _merged,
    _order,
    execution_failure_reason,
)

_CALL = ExecutionKind.AGENT_CALL
# Generation validation and correction, as full runs them (the IR-free ablations keep them; without_correction not).
_VALIDATION_AND_CORRECTION = ("validate", "criticise", *_RECOVERY_LOOP)
_COMPOSITION = ("integrate", "serialize", "validate_document", "validate_document_profiles", "hitl_draft_fallback",
                "finalize")
# The roles of the IR-free route's models, and the existing role whose settings each uses (nearest responsibility).
IR_FREE_GENERATOR_ROLE, STRATEGY_PLANNER_ROLE = "ir_free_generator", "constraint_strategy_planner"
IR_FREE_MODEL_SETTINGS = {IR_FREE_GENERATOR_ROLE: "direct_synthesizer", STRATEGY_PLANNER_ROLE: PLANNER_ROLE}


def _replaced(specs, replacements: Dict[str, AgentSpec], added=()):
    """``specs`` with some agents' specs replaced (by id) and others added."""
    return (*(replacements.get(spec.agent_id, spec) for spec in specs), *added)


_WHOLE_REQUIREMENT_SPEC = AgentSpec("requirement_decomposer", "Whole Requirement Unit", AgentType.DETERMINISTIC,
                                    "WholeRequirementAgent")
_AUTHORITY_SPEC = AgentSpec("ir_free_authority", "IR-free Authority", AgentType.DETERMINISTIC, "IrFreeAuthorityAgent")
_STRATEGY_PLANNER_SPEC = AgentSpec("constraint_strategy_planner", "Constraint Strategy Planner", AgentType.LLM,
                                   "ConstraintStrategyPlannerAgent")
_GENERATOR_SPEC = AgentSpec("ir_free_generator", "IR-free Generator", AgentType.LLM, "IrFreeGeneratorAgent")
_RETRIEVAL_SPEC = AgentSpec("requirement_retrieval", "Requirement Retrieval", AgentType.DETERMINISTIC,
                            "requirement_context")
_IR_FREE_CORRECTOR_SPEC = AgentSpec("corrector", "IR-free Corrector", AgentType.LLM, "IrFreeCorrectorAgent")
_IR_FREE_NODE_SPECS = {
    "ir_free_authority": NodeSpec("ir_free_authority", "BUILD_IR_FREE_AUTHORITY", _CALL),
    "plan_strategy": NodeSpec("constraint_strategy_planner", "PLAN_IMPLEMENTATION_STRATEGY", _CALL),
    "generate_ir_free": NodeSpec("ir_free_generator", "GENERATE_WITHOUT_IR", _CALL),
    "retrieve_requirement_context": NodeSpec("requirement_retrieval", "RETRIEVE_REQUIREMENT_CONTEXT", _CALL),
}


class AblationWorkflow(FullWorkflow):
    """What every ablation shares: automatic only, and its identity in the result. ``removed``: the components it
    removes; ``replaced``: what stands in for one, for the record."""

    interaction_modes = (AUTOMATIC,)
    removed: tuple = ()
    replaced: Dict[str, str] = {}

    @property
    def disabled(self) -> tuple:
        """Nodes kept in the graph but switched off: the HITL draft fallback, which then only records, per constraint
        it would have drafted, NOT_GENERATED ``DRAFT_FALLBACK_DISABLED``."""
        return () if self.drafts_enabled else ("hitl_draft_fallback",)

    def _workflow_details(self, state) -> dict:
        return {"workflow": {"id": self.name, "label": self.label, "base": FullWorkflow.name,
                             "removed": list(self.removed), "replaced": dict(self.replaced),
                             "disabled": list(self.disabled), "interaction_mode": AUTOMATIC}}


class WithoutDecomposerWorkflow(AblationWorkflow):
    """The original requirement as one unit (``WholeRequirementAgent``), no decomposition call; everything else
    identical to full. A requirement of several targets stays one unit: the Target Selector, the gap and review
    mechanisms and the failure records of full decide what becomes of it (nothing is dropped or split here)."""

    name = "without_decomposer"
    label = "Text2SHACL w/o Decomposer"
    removed = ("requirement_decomposer",)
    replaced = {"requirement_decomposer": "WholeRequirementAgent (deterministic, one unit)"}
    agent_specs = _replaced(AGENT_SPECS, {"requirement_decomposer": _WHOLE_REQUIREMENT_SPEC})

    def _agents(self, request, recorder=None, run_id=None, meter=None) -> Dict[str, Any]:
        agents = super()._agents(request, recorder, run_id, meter)
        agents["decomposer"] = WholeRequirementAgent()
        return agents


class _IrFreeWorkflow(AblationWorkflow):
    """The IR-free route's shared nodes and agents (``without_semantic_ir``, ``without_understanding``). The HITL draft
    fallback is off: it rests on a constraint's grounding input and a decided target, which these workflows lack."""

    drafts_enabled = False
    node_specs = {**NODE_SPECS, **_IR_FREE_NODE_SPECS}
    local_errors = {**CONSTRAINT_LOCAL_ERRORS, **IR_FREE_LOCAL_ERRORS}
    requires_strategy = False

    def _graph_nodes(self):
        return {**super()._graph_nodes(), "ir_free_authority": self._ir_free_authority,
                "plan_strategy": self._plan_strategy, "generate_ir_free": self._generate_ir_free,
                "retrieve_requirement_context": self._retrieve_requirement_context}

    def _agents(self, request, recorder=None, run_id=None, meter=None) -> Dict[str, Any]:
        meter = meter if meter is not None else self._meter(run_id, None)
        agents = super()._agents(request, recorder, run_id, meter)
        agents.update({
            "ir_free_authority": IrFreeAuthorityAgent(configured_terms(request, run_id)),
            "ir_free_generator": IrFreeGeneratorAgent(
                self._run_model(IR_FREE_GENERATOR_ROLE, IR_FREE_MODEL_SETTINGS[IR_FREE_GENERATOR_ROLE], request,
                                recorder, meter), requires_strategy=self.requires_strategy),
            "corrector": IrFreeCorrectorAgent(agents["corrector"].model),
        })
        return agents

    def _ir_free_authority(self, state, config: RunnableConfig) -> dict:
        contexts, done = _by_id(state, "ontology_contexts"), _by_id(state, "ir_free_authorities")
        return self._run_local(state, config, "ir_free_authority", self._agents_of(config)["ir_free_authority"],
                               [cid for cid in _active(state) if cid in contexts and cid not in done])

    def _plan_strategy(self, state, config: RunnableConfig) -> dict:
        authorities, done = _by_id(state, "ir_free_authorities"), _by_id(state, "constraint_strategies")
        return self._run_local(state, config, "plan_strategy", self._agents_of(config)["constraint_strategy_planner"],
                               [cid for cid in _active(state) if cid in authorities and cid not in done])

    def _generate_ir_free(self, state, config: RunnableConfig) -> dict:
        authorities, done = _by_id(state, "ir_free_authorities"), _by_id(state, "ir_free_generation_results")
        strategies = _by_id(state, "constraint_strategies")
        return self._run_local(state, config, "generate_ir_free", self._agents_of(config)["ir_free_generator"],
                               [cid for cid in _active(state) if cid in authorities and cid not in done
                                and (cid in strategies or not self.requires_strategy)])

    def _retrieve_requirement_context(self, state, config: RunnableConfig) -> dict:
        """Each active constraint (the whole requirement, ``without_understanding``): its retrieved terms, their
        evidence (``ontology_contexts``) and its IR-free authority. A retrieval that fails stops that constraint, as a
        failed linking does (stage LINKING: it is the Linker's retrieval)."""
        trace, order = _Trace(state, config), _order(state)
        retriever = self._agents_of(config)["requirement_retrieval"]
        constraints, done = _by_id(state, "constraints"), _by_id(state, "ir_free_authorities")
        contexts, authorities, failures = [], [], list(state.get("constraint_execution_failures") or [])
        cids = [cid for cid in _active(state) if cid not in done]
        for cid in cids:
            started = time.perf_counter()
            try:
                found = retriever(constraints[cid], state["ontology_graph"])
            except Exception as exc:
                failures.append({"constraint_id": cid, "stage": "LINKING", "kind": "OPERATIONAL",
                                 "reason_code": execution_failure_reason("LINKING", "OPERATIONAL", "runner_failure"),
                                 "error_type": "runner_failure", "detail": f"{type(exc).__name__}: {exc}"})
                trace.add("retrieve_requirement_context", None, [cid], None, "operational_failure", "runner_failure",
                          (time.perf_counter() - started) * 1000, message=str(exc), scope="CONSTRAINT")
                continue
            contexts.append(found.context)
            authorities.append(retrieval_authority(cid, found, found.context))
            trace.add("retrieve_requirement_context", None, [cid], None, found.context["status"], None,
                      (time.perf_counter() - started) * 1000,
                      capture=lambda f=found: {"input": {"query": f.record["query"], "limits": f.record["limits"]},
                                               "output": f.record,
                                               "decision": {"type": "REQUIREMENT_RETRIEVAL",
                                                            "selected": len(f.terms),
                                                            "target_candidates": len(f.classes)}})
        if not cids:
            trace.add("retrieve_requirement_context", None, [], None, "no_constraints", None, None)
        ids = [c["constraint_id"] for c in contexts]
        return {"ontology_contexts": _merged(state.get("ontology_contexts"), ids, contexts, order),
                "ir_free_authorities": _merged(state.get("ir_free_authorities"), ids, authorities, order),
                "constraint_execution_failures": _merged([], [], failures, order), "execution_trace": trace.events}


class WithoutSemanticIrWorkflow(_IrFreeWorkflow):
    """Decomposer, Linker, Target Selector and Ontology Context as full; no Semantic Grounder, Semantic IR,
    IR compilation or IR-based planning. Each constraint's authority is what full's grounding input would authorize
    (``IrFreeAuthorityAgent``); an LLM planner chooses CORE or SPARQL (preferring Core) and an LLM generator writes the
    SHACL; the Validator (every IR-independent check, the strategy compliance included), the Critic and the Corrector
    then run as in full, with their recovery loop. This ablation measures the joint contribution of the IR approach
    (grounding, IR, compilation and planning together), not of the Grounder alone."""

    name = "without_semantic_ir"
    label = "Text2SHACL w/o Semantic IR"
    removed = ("semantic_grounder", "semantic_ir", "constraint_planner", "core_generator", "sparql_generator",
               "direct_sparql_synthesizer", "resolve_semantic_gaps", "fallback_routes")
    replaced = {"constraint_planner": "ConstraintStrategyPlannerAgent (LLM, CORE or SPARQL)",
                "core_generator / sparql_generator / direct_sparql_synthesizer": "IrFreeGeneratorAgent (LLM)",
                "corrector": "IrFreeCorrectorAgent (LLM, route WITHOUT_IR)"}
    requires_strategy = True
    linear_nodes = ("decompose", _LINKER_NODE, _TARGET_SELECTOR_NODE, "initial_context", "ir_free_authority",
                    "plan_strategy", "generate_ir_free", *_VALIDATION_AND_CORRECTION, *_COMPOSITION)
    agent_specs = _replaced(AGENT_SPECS, {"corrector": _IR_FREE_CORRECTOR_SPEC},
                            (_AUTHORITY_SPEC, _STRATEGY_PLANNER_SPEC, _GENERATOR_SPEC))

    def _agents(self, request, recorder=None, run_id=None, meter=None) -> Dict[str, Any]:
        meter = meter if meter is not None else self._meter(run_id, None)
        agents = super()._agents(request, recorder, run_id, meter)
        agents["constraint_strategy_planner"] = ConstraintStrategyPlannerAgent(
            self._run_model(STRATEGY_PLANNER_ROLE, IR_FREE_MODEL_SETTINGS[STRATEGY_PLANNER_ROLE], request, recorder,
                            meter))
        return agents


class _RequirementRetriever:
    """The run's requirement retrieval: the Linker's own retrieval (its factory's runner, built once, on first use, its
    channel limits set for a whole requirement: ``requirement_runner``), called with the whole requirement as one
    query — never its mention extractor or its linker model (each is given a model that refuses to be called)."""

    def __init__(self, factory, request, run_id):
        self._factory, self._request, self._run_id, self._runner, self._limits = factory, request, run_id, None, None

    def __call__(self, constraint, graph):
        if self._runner is None:
            self._runner = self._factory(self._request, self._run_id,
                                         {role: _NoModel(role) for role in LINKER_MODEL_ROLES})
            self._limits = requirement_runner(self._runner)
        text = constraint["text"]
        retrieval, order = self._runner.retrieve_with_order(requirement_mention(constraint["constraint_id"], text))
        return requirement_context(constraint["constraint_id"], retrieval, order, graph, query=text,
                                   channel_limits=self._limits)


class _NoModel:
    """A model the without_understanding workflow never calls (no mention extraction, no linking decision)."""

    def __init__(self, role):
        self.role = role

    def invoke(self, *_, **__):
        raise RuntimeError(f"the without_understanding workflow makes no {self.role} call")


class WithoutUnderstandingWorkflow(_IrFreeWorkflow):
    """No Understanding. The whole requirement is one unit (``WholeRequirementAgent``); a deterministic
    retrieval of the ontology for its whole text (the Linker's exact / lexical / semantic retrieval, explicit limits:
    ``requirement_retrieval``) gives its evidence and its authorized terms; the LLM generator writes the SHACL from the
    requirement and that evidence, choosing its target among the retrieved classes and its implementation; then the
    Validator, the Critic, the Corrector and Composition as in full. Not a single-call baseline."""

    name = "without_understanding"
    label = "Text2SHACL w/o Understanding"
    removed = ("requirement_decomposer", "ontology_mention_extractor", "ontology_linker", "ontology_target_selector",
               "semantic_grounder", "semantic_ir", "link_revision", "constraint_planner", "core_generator",
               "sparql_generator", "direct_sparql_synthesizer", "resolve_semantic_gaps", "fallback_routes")
    replaced = {"requirement_decomposer": "WholeRequirementAgent (deterministic, one unit)",
                "ontology_linker / ontology_target_selector / ontology_context": "requirement retrieval "
                                                                                 "(deterministic)",
                "core_generator / sparql_generator / direct_sparql_synthesizer": "IrFreeGeneratorAgent (LLM)",
                "corrector": "IrFreeCorrectorAgent (LLM, route WITHOUT_IR)"}
    linear_nodes = ("decompose", "retrieve_requirement_context", "generate_ir_free", *_VALIDATION_AND_CORRECTION,
                    *_COMPOSITION)
    agent_specs = _replaced(AGENT_SPECS, {"requirement_decomposer": _WHOLE_REQUIREMENT_SPEC,
                                          "corrector": _IR_FREE_CORRECTOR_SPEC},
                            (_GENERATOR_SPEC, _RETRIEVAL_SPEC))

    def _agents(self, request, recorder=None, run_id=None, meter=None) -> Dict[str, Any]:
        agents = super()._agents(request, recorder, run_id, meter)
        agents["decomposer"] = WholeRequirementAgent()
        agents["requirement_retrieval"] = _RequirementRetriever(self.ontology_linker_runner_factory, request, run_id)
        return agents


class WithoutCorrectionWorkflow(AblationWorkflow):
    """Full without its Generation validation and correction stage — the initial Validator included, which
    this ablation removes with the Critic, the Corrector, revalidation, re-evaluation, the profile recovery loop and
    every route that repairs semantics (the HITL draft fallback, which stands in for a repair, is off). Understanding,
    the Semantic IR, the planner, the deterministic compilers, the admitted Direct route, Composition (integration,
    serialization, the Document Composer's organization plan — it never writes or repairs a shape — and the final
    document validation) stay. Without verdicts, the Integrator admits a generated artifact by the cross-cutting
    safety checks alone (``safety_admission``: the IRI-safety layer and the SHACL-SPARQL forbidden forms)."""

    name = "without_correction"
    label = "Text2SHACL w/o Validator-Corrector Loop"
    removed = ("constraint_validator", "constraint_critic", "corrector", "revalidate_corrected",
               "reevaluate_corrected_critiques", "validate_profiles", "fallback_routes")
    replaced = {"approval by Generation verdicts": "admission by the cross-cutting safety checks"}
    drafts_enabled = False
    linear_nodes = tuple(node for node in _LINEAR
                         if node not in (*_VALIDATION_AND_CORRECTION, "validate_profiles", "fallback_routes"))

    def _integrator(self) -> IntegratorAgent:
        return IntegratorAgent(admission=safety_admission)

    def _document_failure(self, state, trace, node, scope, graph, owned, terminal, report) -> dict:
        """A failed document check (its SHACL-for-SHACL profiles, kept) is terminal here: full marks the owning
        constraints' Generation validation records and lets their correction answer, but this workflow has neither
        (Composition repairs no constraint). Traced as full traces a terminal failure, with its owners and
        report (the caller keeps the report in ``document_profile_validation``); no recovery round."""
        trace.add(node, None, sorted(owned), None, "terminal", None, None, scope="RUN",
                  message="; ".join(terminal) or "no Generation validation or correction in this workflow",
                  capture=lambda: {"output": report})
        return {"document_recovery": {"pending": [], "scope": scope}, "execution_trace": trace.events}


__all__ = ["AblationWorkflow", "WithoutDecomposerWorkflow", "WithoutSemanticIrWorkflow", "WithoutUnderstandingWorkflow",
           "WithoutCorrectionWorkflow", "IR_FREE_MODEL_SETTINGS"]
