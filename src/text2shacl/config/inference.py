"""Inheritance of the inference configuration: global settings -> one agent.

Each agent's effective settings are resolved once, before the run, and every
model is then built from them explicitly — no global or contextual state.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Sequence

from text2shacl.config.schema import (
    AGENT_ROLES,
    ROLE_DEFAULT_MAX_NEW_TOKENS,
    AgentOverride,
    InferenceSettings,
    ModelSettings,
)


def resolve_agent_model(inference: InferenceSettings, role: str) -> ModelSettings:
    """The effective settings of ``role``: every field the agent sets
    overrides the global one; ``retries`` is merged field by field;
    ``model_timeout_seconds`` overrides only ``timeouts.model_seconds``.
    ``chat_template_profile``: the agent's own, else the global one (``auto`` is resolved later, for the agent's
    effective backend and model).
    ``max_new_tokens``: the agent's own, else the global one when set
    explicitly, else the agent's default (``ROLE_DEFAULT_MAX_NEW_TOKENS``),
    else the global default."""
    override = inference.agents.get(role) or AgentOverride()
    timeouts = inference.timeouts
    if override.model_timeout_seconds is not None:
        timeouts = replace(timeouts, model_seconds=override.model_timeout_seconds)
    return ModelSettings(
        role=role,
        backend=override.backend or inference.backend,
        model=override.model or inference.model,
        temperature=inference.temperature if override.temperature is None else override.temperature,
        max_new_tokens=_max_new_tokens(inference, override, role),
        timeouts=timeouts,
        retries=replace(inference.retries, **dict(override.retries)),
        rate_limit=inference.rate_limit,  # one quota: every agent shares the global setting
        chat_template_profile=override.chat_template_profile or inference.chat_template_profile,
    )


def _max_new_tokens(inference: InferenceSettings, override: AgentOverride, role: str) -> int:
    if override.max_new_tokens is not None:
        return override.max_new_tokens
    if inference.max_new_tokens_set:
        return inference.max_new_tokens
    return ROLE_DEFAULT_MAX_NEW_TOKENS.get(role, inference.max_new_tokens)


def resolve_agent_models(inference: InferenceSettings, roles: Sequence[str] = AGENT_ROLES) -> Dict[str, ModelSettings]:
    return {role: resolve_agent_model(inference, role) for role in roles}
