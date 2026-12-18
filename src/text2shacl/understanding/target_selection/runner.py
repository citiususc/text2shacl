"""One run's Target Selector runner: ``ConstraintTargetSelectionInput -> TargetSelectionResult``.

    runner = build_constraint_target_selection_runner(model=chat_model, configured_terms=terms,
                                                      configured_target_kind="CLASS")
    result = runner(ConstraintTargetSelectionInput("C1", text, linking_result))

The runner closes over what a run fixes — the target-selector model, the run's ConfiguredTerms and the
configured target's kind — and hands each constraint's input (its text, linking result, inherited scope and scope
links) to ``select_target`` unchanged. The candidate
population, the reply parsing, the configured precedence, the no-target rule and the target references are all
``select_target``'s; nothing is re-implemented, filtered or added here. One runner per run: the same runner (the
same terms, the same model) serves each of the run's constraints, so a requirement-scoped term is cited by every
constraint under one id.

Pure: imports neither LangGraph, the multi-agent system, the run configuration nor the inference layer; the
model comes in built (``invoke(messages)``), and the configured terms come in projected.
"""

from __future__ import annotations

import copy
from typing import Optional, Sequence

from text2shacl.understanding.linking.contracts import ConfiguredTerm
from text2shacl.understanding.target_selection.result import ConstraintTargetSelectionInput, ConstraintTargetSelectionRunner
from text2shacl.understanding.target_selection.selector import TargetSelectionResult, TargetSelectorModel, select_target


def build_constraint_target_selection_runner(*, model: Optional[TargetSelectorModel],
                                             configured_terms: Sequence[ConfiguredTerm] = (),
                                             configured_target_kind: Optional[str] = None
                                             ) -> ConstraintTargetSelectionRunner:
    """The runner of one run. ``configured_terms`` are copied now: what the caller does with its own afterwards
    changes nothing. They and the kind are validated by ``select_target``, on each call, before any model
    call; ``model`` is called only for a constraint that needs a textual decision."""
    terms = tuple(copy.deepcopy(term) for term in configured_terms)

    def runner(selection_input: ConstraintTargetSelectionInput) -> TargetSelectionResult:
        return select_target(selection_input.linking_result, scope_text=selection_input.scope_text, model=model,
                             configured_terms=terms, configured_target_kind=configured_target_kind,
                             inherited_scope=selection_input.inherited_scope,
                             scope_links=selection_input.scope_links)

    return runner
