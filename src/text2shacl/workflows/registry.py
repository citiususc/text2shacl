"""The workflows a caller can select, by name.

Callers (the HTTP API, the batch) never name a concrete class: they ask this
registry for a ``TranslationWorkflow`` by its identifier, or for the default one,
and work only through ``generate(GenerationRequest) -> GenerationResult``.
Implementations register themselves (``text2shacl.workflows`` registers
the systems it ships); this module imports none of them.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

from text2shacl.workflows.base import TranslationWorkflow

SystemFactory = Callable[[], TranslationWorkflow]

_FACTORIES: Dict[str, SystemFactory] = {}
# The workflows Text2SHACL ships, imported on first use ("module:attribute"); ``full`` is the default. Importing this
# registry (or the shared contracts) never loads a workflow.
_BUILTIN: Dict[str, str] = {
    "full": "text2shacl.workflows.full.workflow:FullWorkflow",
    # The ablation workflows and the few-shot workflow (each its own system, never a flag on full).
    "without_understanding": "text2shacl.workflows.ablations:WithoutUnderstandingWorkflow",
    "without_decomposer": "text2shacl.workflows.ablations:WithoutDecomposerWorkflow",
    "without_semantic_ir": "text2shacl.workflows.ablations:WithoutSemanticIrWorkflow",
    "without_correction": "text2shacl.workflows.ablations:WithoutCorrectionWorkflow",
    "few_shot": "text2shacl.workflows.few_shot:FewShotWorkflow",
}
_DEFAULT: Optional[str] = "full"


def _load_builtin(name: str) -> None:
    if name in _BUILTIN and name not in _FACTORIES:
        import importlib
        module, _, attribute = _BUILTIN.pop(name).partition(":")
        _FACTORIES[name] = getattr(importlib.import_module(module), attribute)


class UnknownSystemError(ValueError):
    """The requested identifier names no registered system."""

    def __init__(self, name: str):
        self.name = name
        super().__init__(f"Unknown multi-agent system {name!r}; "
                         f"available: {', '.join(available_systems()) or 'none'}.")


def register_system(name: str, factory: SystemFactory, *, default: bool = False) -> None:
    """Make ``factory`` selectable as ``name``; ``default`` also makes it the
    system used when a caller names none. A name is registered once."""
    global _DEFAULT
    if not name or not isinstance(name, str):
        raise ValueError("a system is registered under a non-empty name")
    if name in _FACTORIES or name in _BUILTIN:
        raise ValueError(f"a system named {name!r} is already registered")
    _FACTORIES[name] = factory
    if default:
        _DEFAULT = name


def unregister_system(name: str) -> None:
    """Remove ``name`` (the default included); unknown names are ignored."""
    global _DEFAULT
    _FACTORIES.pop(name, None)
    _BUILTIN.pop(name, None)
    if _DEFAULT == name:
        _DEFAULT = None


def available_systems() -> Tuple[str, ...]:
    return tuple(sorted({*_FACTORIES, *_BUILTIN}))


def default_system() -> Optional[str]:
    return _DEFAULT


def resolve_system_name(name: Optional[str] = None) -> str:
    """The registered identifier to use: ``name``, or the default when none is given."""
    selected = name or _DEFAULT
    if selected is None:
        raise LookupError("no default multi-agent system is registered")
    _load_builtin(selected)
    if selected not in _FACTORIES:
        raise UnknownSystemError(selected)
    return selected


def supports_capability(name: Optional[str], capability: type) -> bool:
    """Whether the system ``name`` (the default when ``None``) implements
    ``capability`` (an ABC of ``text2shacl.workflows.base``, such as
    ``CombinedBatchCapable``), decided from its registered class, never its name."""
    factory = _FACTORIES[resolve_system_name(name)]
    return isinstance(factory, type) and issubclass(factory, capability)


def create_system(name: Optional[str] = None, run_config=None, **build) -> TranslationWorkflow:
    """A new instance of the system ``name`` (the default when ``None``).
    With ``run_config`` (a ``text2shacl.config.RunConfig``), the system is built
    from it through its ``from_run_config`` (``build``: what the caller injects,
    e.g. models or a run id factory)."""
    factory = _FACTORIES[resolve_system_name(name)]
    if run_config is None:
        return factory(**build)
    from_run_config = getattr(factory, "from_run_config", None)
    if from_run_config is None:
        raise TypeError(f"the system {name!r} cannot be built from a run configuration")
    return from_run_config(run_config, **build)
