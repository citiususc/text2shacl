"""FinalDocumentValidatorAgent: the verdict on the bytes that would be emitted.

A thin wrapper over ``final_validation.validate_document``: it reads the
SerializationResult and the IntegrationResult that produced it and writes
``final_document_validation``. An INVALID document is a result; only inputs
it cannot read (or its own failure) are an operational error. No model, no
files, no semantic revalidation.
"""

from __future__ import annotations

from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.composition.final_validation import (
    FinalValidationFailure,
    validate_document,
)
from text2shacl.workflows.state import FinalDocumentValidationError, WorkflowState


class FinalDocumentValidatorAgent(Agent[WorkflowState]):
    """State -> ``final_document_validation``, or ``final_document_validation_error``."""

    name = "final_document_validator"

    def __call__(self, state: WorkflowState) -> dict:
        serialization, integration = state.get("serialization_result"), state.get("integration_result")
        if serialization is None or integration is None:
            return self._failed("missing_input", "the state lacks the serialization or the integration result")
        try:
            result = validate_document(serialization, integration)
        except FinalValidationFailure as failure:
            return self._failed(failure.type, str(failure))
        except Exception as exc:
            return self._failed("internal_final_validator_error", f"{type(exc).__name__}: {exc}")
        failed = [c["code"] for c in result["checks"] if c["status"] == "FAIL"]
        logger.info(f"[final-validate] {result['status']}"
                    + (f" ({result['reason']})" if result["reason"] else "")
                    + (f": {', '.join(failed)}" if failed else "")
                    + f"; document_complete={result['document_complete']}")
        return {"final_document_validation": result}

    @staticmethod
    def _failed(error_type: str, message: str) -> dict:
        error: FinalDocumentValidationError = {"type": error_type, "message": message}
        logger.warn(f"[final-validate] failed: {error_type}: {message}")
        return {"final_document_validation": None, "final_document_validation_error": error}
