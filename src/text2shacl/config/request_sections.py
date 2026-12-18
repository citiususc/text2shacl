"""Shared readers for generation and inference option sections."""

from __future__ import annotations

from typing import Any, Dict, Mapping


def section(request: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """Return one request section as a dictionary, empty when it is absent."""
    reject_retired_options(request)
    value = request.get(name)
    return dict(value) if isinstance(value, Mapping) else {}






def inference_options(request: Mapping[str, Any]) -> Dict[str, Any]:
    return section(request, "inference")


def generation_options(request: Mapping[str, Any]) -> Dict[str, Any]:
    return section(request, "generation")




# The option sections a multi-agent system reads from ``GenerationRequest.options``.








def reject_retired_options(options):
    """Reject removed public options even when null or disabled."""
    retired = {"baseline", "baseline_file", "astrea"}
    for scope, values in (("options", options), ("options.generation", options.get("generation") or {})):
        if isinstance(values, Mapping):
            for key in retired & values.keys():
                raise ValueError(f"{scope}.{key}: retired option is not supported")
