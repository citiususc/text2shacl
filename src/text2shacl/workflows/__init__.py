"""Interchangeable SHACL-authoring systems, selected by name through the registry."""

from text2shacl.workflows.base import (
    Agent,
    AgentState,
    CombinedBatchCapable,
    GenerationRequest,
    GenerationResult,
    InvalidRequest,
    TranslationWorkflow,
    RESULT_STATUSES,
    RequestedTarget,
    SupplementaryValue,
    SemanticClarificationInput,
)
from text2shacl.workflows.registry import (
    UnknownSystemError,
    available_systems,
    create_system,
    default_system,
    register_system,
    resolve_system_name,
    supports_capability,
    unregister_system,
)



def __getattr__(name):
    # The concrete workflow is imported on first use only: a component importing the shared contracts
    # (``text2shacl.workflows.base`` / ``.state``) never loads a workflow.
    if name == "FullWorkflow":
        from text2shacl.workflows.full import FullWorkflow
        return FullWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "Agent",
    "AgentState",
    "CombinedBatchCapable",
    "GenerationRequest",
    "GenerationResult",
    "InvalidRequest",
    "TranslationWorkflow",
    "FullWorkflow",
    "RESULT_STATUSES",
    "RequestedTarget",
    "SupplementaryValue",
    "SemanticClarificationInput",
    "UnknownSystemError",
    "available_systems",
    "create_system",
    "default_system",
    "register_system",
    "resolve_system_name",
    "supports_capability",
    "unregister_system",
]
