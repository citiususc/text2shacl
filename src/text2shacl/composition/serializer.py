"""SerializerAgent: the integrated document as deterministic Turtle bytes.

A thin wrapper over ``serialization.serialize_document``: it reads the
IntegrationResult, the shape namespace and prefix the artifacts were generated
with (the request's generation options) and the registry's well-known
namespaces, and writes ``serialization_result``. An INCOMPLETE integration
is a NOT_APPLICABLE result, not an error. No model, no files, no
validity judgement.
"""

from __future__ import annotations

from typing import Optional

from text2shacl.shacl.constraint_registry import ConstraintRegistry, default_constraint_registry
from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.shacl.public_names import DEFAULT_SHAPE_PREFIX
from text2shacl.composition.serialization import (
    SERIALIZABLE,
    SerializationFailure,
    serialize_document,
)
from text2shacl.workflows.state import (
    WorkflowState,
    SerializationError,
    SerializationPreferences,
)
from text2shacl.config.request_sections import generation_options


class SerializerAgent(Agent[WorkflowState]):
    """State -> ``serialization_result``, or ``serialization_error`` for a
    configuration or state it cannot honour. ``preferences`` may carry the
    domain ontology's declared prefixes."""

    name = "serializer"

    def __init__(self, registry: Optional[ConstraintRegistry] = None,
                 preferences: Optional[SerializationPreferences] = None):
        self.registry = registry or default_constraint_registry()
        self.preferences = dict(preferences or {})

    def __call__(self, state: WorkflowState) -> dict:
        integration = state.get("integration_result")
        if integration is None:
            return self._failed("missing_input", "the state holds no integration result")
        generation = generation_options(state["request"].options) if state.get("request") is not None else {}
        namespace = generation.get("shape_namespace") or ""
        if integration["status"] in SERIALIZABLE and not namespace:
            return self._failed("missing_input", "the request's generation options carry no shape_namespace")
        try:
            result = serialize_document(integration, namespace, generation.get("shape_prefix") or DEFAULT_SHAPE_PREFIX,
                                        self.registry.namespaces, self.preferences.get("domain_prefixes"))
        except SerializationFailure as failure:
            return self._failed(failure.type, str(failure))
        except Exception as exc:
            return self._failed("internal_serializer_error", f"{type(exc).__name__}: {exc}")
        if result["status"] == "SERIALIZED":
            logger.info(f"[serialize] {len(result['turtle_bytes'])} bytes, sha256 {result['byte_sha256'][:12]}, "
                        f"rdflib {result['rdflib_version']}, prefixes {', '.join(result['prefix_map'])}")
        else:
            logger.info(f"[serialize] no document: {result['reason']}")
        return {"serialization_result": result}

    @staticmethod
    def _failed(error_type: str, message: str) -> dict:
        error: SerializationError = {"type": error_type, "message": message}
        logger.warn(f"[serialize] failed: {error_type}: {message}")
        return {"serialization_result": None, "serialization_error": error}
