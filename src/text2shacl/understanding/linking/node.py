"""OntologyLinkerAgent: one constraint's Ontology Linker result.

The node between the Decomposer and the Ontology Target Selector. On one constraint's view it adapts the
constraint (``constraint_linking_input``: its id and its exact text), hands it to the injected runner — which
does the linking itself (mention extraction, retrieval, the Linker, context; none of it here) — and checks
what comes back before it reaches the state: the result is for this constraint and valid against its text.

The requirement-level mentions (``R.M<k>``, the inherited scope) are the requirement's: ``link_requirements`` links them
once per requirement into ``requirement_linking_results``, never into a constraint's record.

The result is written to ``ontology_linking_results`` (the current, active snapshot per constraint, not a
revision history). A failure is reported as that constraint's error in ``ontology_linking_errors`` (never an
empty result, which would claim a constraint without mentions); the agent never raises. The Ontology Linker is
the only component that links a mention to an ontology term; the orchestrator stops a constraint it fails on
before the Target Selector.
"""

from __future__ import annotations

from typing import Optional

from text2shacl.runtime.execution_budget import BUDGET_EXHAUSTED, BudgetExhausted
from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.workflows.state import WorkflowState, OntologyLinkingError
from text2shacl.understanding.linking.result import (
    ConstraintLinkingRunner,
    LinkingResultError,
    active_links,
    constraint_linking_input,
    requirement_ref,
    validate_constraint_linking_result,
    validate_requirement_linking_result,
)
from text2shacl.understanding.linking.scope_links import inheriting_constraints, requirement_linking_inputs, scope_link_applies


from text2shacl.understanding.linking.decision import (LinkSelectionError, best_effort_link, admit_human_term, degraded_linking_result,
                                   completion_candidates, completion_candidate_set, MAX_COMPLETION_CANDIDATES)

class OntologyLinkerAgent(Agent[WorkflowState]):
    """Reads one constraint (its view's ``constraints``), writes its ``ontology_linking_results`` entry, or
    its ``ontology_linking_errors`` entry when it failed.
    ``runner``: the run's ConstraintLinkingRunner (``ConstraintLinkingInput -> ConstraintLinkingResult``)."""

    name = "ontology_linker"

    def __init__(self, runner: ConstraintLinkingRunner):
        self.runner = runner

    def __call__(self, state: WorkflowState) -> dict:
        constraints = state.get("constraints") or []
        if len(constraints) != 1:
            return self._failed("missing_input", f"expected one constraint in the view, found {len(constraints)}",
                                None)
        constraint_id = constraints[0].get("constraint_id")
        try:
            linking_input = constraint_linking_input(constraints[0])
        except LinkingResultError as exc:
            return self._failed("inconsistent_input", str(exc), constraint_id)
        try:
            result = self.runner(linking_input)
        except BudgetExhausted as exc:  # no link and no no_link: nothing was decided
            return self._failed(BUDGET_EXHAUSTED, str(exc), constraint_id)
        except Exception as exc:
            return self._failed("runner_failure", f"{type(exc).__name__}: {exc}", constraint_id)
        if not isinstance(result, dict) or result.get("constraint_id") != constraint_id:
            found = result.get("constraint_id") if isinstance(result, dict) else type(result).__name__
            return self._failed("inconsistent_result", f"the runner answered for {found!r}, not {constraint_id}",
                                constraint_id)
        try:
            validate_constraint_linking_result(result, scope_text=linking_input.scope_text)
        except LinkingResultError as exc:
            return self._failed("inconsistent_result", str(exc), constraint_id)
        except Exception as exc:  # a result too malformed for the validator to read
            return self._failed("inconsistent_result", f"{type(exc).__name__}: {exc}", constraint_id)
        logger.info(f"[ontology_linker] {constraint_id}: {len(result['mentions'])} mention(s), "
                    f"{sum(link['outcome'] == 'linked' for link in result['links'])} linked")
        return {"ontology_linking_results": [result]}

    def can_link_requirement(self) -> bool:
        """Whether this run's runner can link requirement-level mentions (an injected runner need not)."""
        check = getattr(self.runner, "can_link_requirement", None)
        return check() if check is not None else hasattr(self.runner, "link_requirement")

    def link_requirements(self, state: WorkflowState) -> dict:
        """The requirement-level mentions of the state's constraints (``R.M<k>``: their inherited scope), linked once
        per requirement (``requirement_linking_inputs``): a requirement whose record already holds exactly those
        mentions is kept as it is — its decision is the requirement's, not one per run of this node. Answers
        ``requirement_linking_results`` (kept and new, in input order) and ``requirement_linking_errors`` (one per
        requirement whose mentions nothing decided). Raises ``LinkingResultError`` only for constraints whose inherited
        scopes disagree (a broken Decomposer invariant). Never another constraint's record."""
        inputs = requirement_linking_inputs(state.get("constraints") or [])
        held = {r["requirement_ref"]: r for r in state.get("requirement_linking_results") or []}
        results, errors = [], []
        for linking_input in inputs:
            ref = linking_input.requirement_ref
            kept = held.get(ref)
            if kept is not None and kept["mentions"] == list(linking_input.mentions):
                results.append(kept)
                continue
            error = None
            if not self.can_link_requirement():
                error = ("runner_unavailable", "the run's linking runner does not link requirement-level mentions")
            else:
                try:
                    result = self.runner.link_requirement(linking_input)
                    validate_requirement_linking_result(result, scope_text=linking_input.scope_text)
                    if result["requirement_ref"] != ref:
                        raise LinkingResultError("requirement_ref", f"answered for {result['requirement_ref']}")
                except BudgetExhausted as exc:
                    error = (BUDGET_EXHAUSTED, str(exc))
                except LinkingResultError as exc:
                    error = ("inconsistent_result", str(exc))
                except Exception as exc:
                    error = ("runner_failure", f"{type(exc).__name__}: {exc}")
            if error is not None:
                errors.append({"requirement_ref": ref, "type": error[0], "message": error[1]})
                logger.warn(f"[ontology_linker] requirement {ref}: {error[0]}: {error[1]}")
                continue
            logger.info(f"[ontology_linker] requirement {ref}: {len(result['mentions'])} scope mention(s), "
                        f"{sum(link['outcome'] == 'linked' for link in result['links'])} linked")
            results.append(result)
        return {"requirement_linking_results": results, "requirement_linking_errors": errors}

    def can_revise(self) -> bool:
        """Whether this run's runner can decide a mention again (an injected runner need not)."""
        check = getattr(self.runner, "can_revise", None)
        return check() if check is not None else hasattr(self.runner, "revise")

    def revise(self, request, linking_result, *, scope_text: str, attempt: int, shape_namespace=None):
        """The Linker decides one mention again. Errors propagate: what a failed
        revision means is the orchestrator's, since the state does not change."""
        return self.runner.revise(request, linking_result, scope_text=scope_text, attempt=attempt, shape_namespace=shape_namespace)

    @staticmethod
    def _failed(error_type: str, message: str, constraint_id: Optional[str]) -> dict:
        error: OntologyLinkingError = {"type": error_type, "message": message, "constraint_id": constraint_id}
        return {"ontology_linking_results": [], "ontology_linking_errors": [error]}


# The owner's revision operations: the orchestrator reaches them through this agent module, never the core directly.
__all__ = ["OntologyLinkerAgent", "LinkSelectionError", "best_effort_link", "admit_human_term", "degraded_linking_result", "completion_candidates", "completion_candidate_set", "MAX_COMPLETION_CANDIDATES",
           # The requirement-level link's ownership, applicability and run-wide index (R.M<k>, the requirement's).
           "LinkingResultError", "active_links", "inheriting_constraints", "requirement_ref", "scope_link_applies",
           "validate_requirement_linking_result"]
