"""GenerationGuidanceResolverAgent: the default and the user's SHACL Generation Guidance as ONE Effective Guidance,
distributed by responsibility (planning, generation, composition).

This is a request-level LLM service, not a per-constraint stage.
- The orchestrator calls ``resolve`` once per request, before the pipeline starts, and only when the request carries user
  guidance. Without user guidance no model is built and no call is made.
- One call does both the merge and the distribution. It is one decision and one operation: the call and its one format
  retry (``ask_json``).
- The model comes from Text2SHACL's normal resolution of the role ``guidance_resolver`` (its own settings, else the
  default). It is built lazily and sits behind ``BudgetedModel``.
- ``text2shacl.shacl.generation_guidance.parse_resolution`` validates the reply. It checks, among other things, that the
  distribution agrees with the per-instruction assignments, and that the instructions' verbatim ``source`` excerpts
  account for the whole user text (``source_coverage``): a reply that drops an instruction is asked again once with the
  exact uncovered text (``incomplete_coverage``), then fails.
- A reply that cannot be used raises ``GuidanceResolutionFailure``, and the run stops explicitly: the user's
  instructions are never dropped in silence.
"""

from __future__ import annotations

import hashlib
import json
from typing import Callable, Optional

from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.runtime.execution_budget import BUDGET_EXHAUSTED
from text2shacl.shacl.generation_guidance import (
    DefaultGuidance,
    INCOMPLETE_COVERAGE,
    GuidanceResolutionFailure,
    parse_resolution,
    resolution_request,
    resolved_record,
)
from text2shacl.workflows.base import Agent
from text2shacl.inference.agent_io import FORMAT_ERRORS, PROMPTS_DIR, ask_json
from text2shacl.inference.prompts import load_prompt_from_json

GUIDANCE_RESOLVER_PROMPT_FILE = PROMPTS_DIR / "generation/generation_guidance_resolver.json"
# The prompt's identity (``model_call_provenance``); bump it whenever the file changes.
GUIDANCE_RESOLVER_PROMPT_VERSION = "generation-guidance-resolver-prompt/5"
GUIDANCE_RESOLVER_ROLE = "guidance_resolver"


class GenerationGuidanceResolverAgent(Agent):
    name = "generation_guidance_resolver"

    def __init__(self, model_factory: Callable[[], object]):
        self._factory, self._model = model_factory, None
        self._prompt = load_prompt_from_json(GUIDANCE_RESOLVER_PROMPT_FILE, "resolve")
        self._format_retry_prompt = load_prompt_from_json(GUIDANCE_RESOLVER_PROMPT_FILE, "format_retry")
        self.prompt_sha256 = hashlib.sha256(GUIDANCE_RESOLVER_PROMPT_FILE.read_bytes()).hexdigest()

    def __call__(self, state) -> dict:
        """No graph node runs this agent: the orchestrator resolves the guidance through ``resolve``."""
        return {}

    def _built(self) -> Optional[object]:
        if self._model is None:
            self._model = self._factory()
        return self._model

    def resolve(self, default: DefaultGuidance, user_guidance: str) -> dict:
        """The Effective Guidance record (status RESOLVED). Raises GuidanceResolutionFailure."""
        try:
            model = self._built()
        except Exception as exc:
            raise GuidanceResolutionFailure("NO_MODEL", f"no model for the role {GUIDANCE_RESOLVER_ROLE}: "
                                                        f"{type(exc).__name__}: {exc}") from exc
        if model is None:
            raise GuidanceResolutionFailure("NO_MODEL", f"no model for the role {GUIDANCE_RESOLVER_ROLE}")
        payload = json.dumps(resolution_request(default, user_guidance), ensure_ascii=False)
        messages = self._prompt.format_messages(payload=payload)
        replies, errors = [], []

        def parse(content):
            replies.append(1)
            value, error = parse_resolution(content, user_guidance)
            if error is not None:
                errors.append(error["type"])
            return value, error
        try:
            with call_provenance.prompt(GUIDANCE_RESOLVER_PROMPT_VERSION):
                value, error = ask_json(model, messages, parse, self._format_retry_prompt, self.name,
                                        retry_on=(*FORMAT_ERRORS, INCOMPLETE_COVERAGE))
        except Exception as exc:  # a reply that cannot even be decoded
            raise GuidanceResolutionFailure("INVALID_OUTPUT", f"{type(exc).__name__}: {exc}",
                                            max(len(replies), 1)) from exc
        attempts = len(replies) + (1 if error is not None and error["type"] == "backend" else 0)
        if error is not None:
            code = {BUDGET_EXHAUSTED: "BUDGET_EXHAUSTED", "backend": "BACKEND_FAILURE"}.get(error["type"],
                                                                                          "INVALID_OUTPUT")
            raise GuidanceResolutionFailure(code, error.get("message") or error["type"], attempts)
        resolution = {"component": self.name, "model_role": GUIDANCE_RESOLVER_ROLE,
                      "prompt_version": GUIDANCE_RESOLVER_PROMPT_VERSION, "prompt_sha256": self.prompt_sha256,
                      "attempts": attempts, "retry_reason": errors[0] if len(replies) > 1 and errors else None}
        return resolved_record(default, user_guidance, value, resolution)


__all__ = ["GenerationGuidanceResolverAgent", "GUIDANCE_RESOLVER_PROMPT_FILE", "GUIDANCE_RESOLVER_PROMPT_VERSION",
           "GUIDANCE_RESOLVER_ROLE"]
