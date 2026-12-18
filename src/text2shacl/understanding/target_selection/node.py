"""OntologyTargetSelectorAgent: the target the Ontology Target Selector chooses for one constraint.

The node between the Ontology Linker and Initial Context.
On one constraint's view it takes the runner's input — the constraint's id, its canonical text (``text``, the
scope its linking result's spans are over; never the requirement or a normalised text), its
``ontology_linking_results`` entry and, apart from the text, its ``inherited_scope`` (the requirement's opening
frame, or None), that scope's requirement-level mention ``R.M1`` and its link as the requirement decided it once
(``requirement_linking_results``, read through ``scope_links``; ``constraint_target_selection_input``) —
hands it to the injected runner, which does the selection itself
(configured terms, the model, ``select_target``; none of it here: no retrieval, no URI, no Ontology Context,
no change to a link), and checks what comes back before it reaches the state: a valid record for this
constraint, whose links are this constraint's active links or the scope links it inherits now
(``validate_constraint_target_selection``).

Availability: a constraint the Linker failed on (its ``ontology_linking_errors`` entry) has nothing to select
from, so nothing is written — that error already says why. A missing linking result without a Linker error is
``missing_input``. A selection without a target (no linked class term, or the model's no target) is a result.

The record is written to ``ontology_target_selections``; a failure is the constraint's
``ontology_target_selection_errors`` entry, and the agent never raises. The selection is the one source of the
focus (Initial Context, the grounding input, the post-grounding consumers' authority); the orchestrator stops a
constraint the selection fails on, with no fallback.
"""

from __future__ import annotations

from typing import Optional

from text2shacl.runtime.execution_budget import BUDGET_EXHAUSTED, BudgetExhausted
from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.workflows.state import (
    WorkflowState,
    OntologyTargetSelectionError,
)
from text2shacl.understanding.target_selection.result import (
    ConstraintTargetSelectionRunner,
    TargetSelectionRecordError,
    constraint_target_selection,
    constraint_target_selection_input,
    validate_constraint_target_selection,
)


class OntologyTargetSelectorAgent(Agent[WorkflowState]):
    """Reads one constraint's view (``constraints``, ``ontology_linking_results``, ``ontology_linking_errors``),
    writes its ``ontology_target_selections`` entry, its ``ontology_target_selection_errors`` entry, or — its
    Linker failed — neither. ``runner``: ``ConstraintTargetSelectionInput -> TargetSelectionResult``."""

    name = "ontology_target_selector"

    def __init__(self, runner: ConstraintTargetSelectionRunner):
        self.runner = runner

    def __call__(self, state: WorkflowState) -> dict:
        constraints = state.get("constraints") or []
        if len(constraints) != 1:
            return self._failed("inconsistent_input", f"expected one constraint in the view, found "
                                                      f"{len(constraints)}", None)
        constraint = constraints[0]
        constraint_id = constraint.get("constraint_id")
        results = state.get("ontology_linking_results") or []
        linker_errors = state.get("ontology_linking_errors") or []
        if linker_errors and not results:  # nothing to select from: unavailable, not a selector failure
            return {"ontology_target_selections": [], "ontology_target_selection_errors": []}
        if not results:
            return self._failed("missing_input", "no Ontology Linker result and no Ontology Linker error",
                                constraint_id)
        if len(results) != 1 or linker_errors:
            return self._failed("inconsistent_input", f"{len(results)} linking result(s), {len(linker_errors)} "
                                                      f"linking error(s)", constraint_id)
        linking_result = results[0]
        try:
            selection_input = constraint_target_selection_input(constraint, linking_result,
                                                                state.get("requirement_linking_results") or ())
        except ValueError as exc:  # an inherited scope that is not its text in the requirement, or a stale scope record
            return self._failed("inconsistent_input", str(exc), constraint_id)
        try:
            result = self.runner(selection_input)
        except BudgetExhausted as exc:  # no target and no none_reason: nothing was decided
            return self._failed(BUDGET_EXHAUSTED, str(exc), constraint_id)
        except Exception as exc:
            return self._failed("runner_failure", f"{type(exc).__name__}: {exc}", constraint_id)
        try:
            record = constraint_target_selection(constraint_id, result)
            validate_constraint_target_selection(record, linking_result=linking_result,
                                                 scope_links=selection_input.scope_links)
        except TargetSelectionRecordError as exc:
            return self._failed("inconsistent_result", str(exc), constraint_id)
        except Exception as exc:  # a result too malformed for the validators to read
            return self._failed("inconsistent_result", f"{type(exc).__name__}: {exc}", constraint_id)
        selection = record["selection"]
        logger.info(f"[ontology_target_selector] {constraint_id}: "
                    + (f"selected (from {selection['source']})" if selection["target"] else "no target"))
        return {"ontology_target_selections": [record], "ontology_target_selection_errors": []}

    @staticmethod
    def _failed(error_type: str, message: str, constraint_id: Optional[str]) -> dict:
        error: OntologyTargetSelectionError = {"type": error_type, "message": message,
                                               "constraint_id": constraint_id}
        return {"ontology_target_selections": [], "ontology_target_selection_errors": [error]}
