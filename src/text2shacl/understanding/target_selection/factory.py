"""The productive Target Selector: the runner factory the system installs.

The system calls ``target_selection_runner_factory`` lazily, on a run's first target selection, with the run's prepared request, its run id and its
model (``ontology_target_selector``: built and traced per run like every agent's). The factory builds that run's
runner (``text2shacl.understanding.target_selection.runner``) over the model and the request's configured target —
nothing is shared between runs.

The configured target is the prepared request's RequestedTarget, projected by ``configured_terms`` (the run's
configured terms, shared with the rest of the pipeline): the target term (role ``target``, scoped to the
requirement, ``request.target``, ``ev:<run_id>.configuration:1``) and the RequestedTarget's own kind — never a
pseudo-mention. The configured property fixes no target: it is
not handed to the selector (its own term, role ``property``, is the grounding input's). Without a requested
target IRI: no configured term and no kind — the selector chooses among the Linker's class links only.

Nothing here imports LangGraph or builds a provider: the model comes in built.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Tuple

from text2shacl.workflows.base import GenerationRequest
from text2shacl.understanding.configured_terms import (
    configured_target_kind,
    configured_terms,
)
from text2shacl.understanding.linking.contracts import ConfiguredTerm
from text2shacl.understanding.target_selection.result import ConstraintTargetSelectionRunner
from text2shacl.understanding.target_selection.runner import build_constraint_target_selection_runner

# The Target Selector's model role (inference.agents.<role>).
TARGET_SELECTOR_ROLE = "ontology_target_selector"
TARGET_SELECTOR_MODEL_ROLES = (TARGET_SELECTOR_ROLE,)

TargetSelectorRunnerFactory = Callable[[GenerationRequest, str, Mapping[str, Any]], ConstraintTargetSelectionRunner]


def configured_target_terms(request: GenerationRequest, run_id: str
                            ) -> Tuple[Tuple[ConfiguredTerm, ...], Optional[str]]:
    """(the Target Selector's configured terms, the configured target's kind): the run's target term — its
    property term left out — and its kind, or ((), None) without a target IRI."""
    return (tuple(term for term in configured_terms(request, run_id) if term["role"] == "target"),
            configured_target_kind(request))


def target_selection_runner_factory(request: GenerationRequest, run_id: str,
                                    models: Mapping[str, Any]) -> ConstraintTargetSelectionRunner:
    """A ``TargetSelectorRunnerFactory``: one run's runner, over its model and its request's configured target."""
    terms, kind = configured_target_terms(request, run_id)
    return build_constraint_target_selection_runner(model=models[TARGET_SELECTOR_ROLE], configured_terms=terms,
                                                    configured_target_kind=kind)
