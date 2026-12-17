"""ReviewAgent: presents ONE Review that Text2SHACL's deterministic admission already decided.

An on-demand LLM service, not a stage of the pipeline: it runs only for an admitted Review, once per Review, and decides
nothing. It answers two questions — where should the user look, and what should they confirm — by choosing among the
fragment candidates code built from the Review's anchors and writing a short comment. Its model comes from Text2SHACL's normal
resolution of the role ``review_agent`` (a dedicated model, else the default), built lazily at the first Review, behind
``BudgetedModel``. Its request and the validator of its reply are ``text2shacl.review.presentation.PresentationContract``;
an invalid reply gets the existing bounded format retry of ``ask_json`` and nothing else. It never raises for a model,
backend, budget or protocol failure: the presentation is then UNAVAILABLE, the Review unchanged. Nothing it returns
reaches a Review's semantics, an Assumption, the RDF, the document or the status.
"""

from __future__ import annotations

import hashlib
import json
from typing import Callable, Optional

from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.runtime.execution_budget import BUDGET_EXHAUSTED
from text2shacl.workflows.base import Agent
from text2shacl.inference.agent_io import PROMPTS_DIR, ask_json
from text2shacl.inference.prompts import load_prompt_from_json

REVIEW_AGENT_PROMPT_FILE = PROMPTS_DIR / "composition/review_agent.json"
# The prompt's identity (``model_call_provenance``); bump it whenever the file changes. /2 — the agent
# selects supplied fragment ids and writes a short comment ({review_id, fragment_ids, comment}), with a format retry.
REVIEW_AGENT_PROMPT_VERSION = "review-agent-prompt/3"


class ReviewAgent(Agent):
    name = "review_agent"

    def __init__(self, model_factory: Callable[[], object]):
        self._factory, self._model, self._unavailable = model_factory, None, False
        self._prompt = load_prompt_from_json(REVIEW_AGENT_PROMPT_FILE, "present")
        self._format_retry_prompt = load_prompt_from_json(REVIEW_AGENT_PROMPT_FILE, "format_retry")
        self.prompt_sha256 = hashlib.sha256(REVIEW_AGENT_PROMPT_FILE.read_bytes()).hexdigest()

    def __call__(self, state) -> dict:
        """No graph node runs this agent: finalize presents the admitted Reviews through ``present``."""
        return {}

    def _built(self) -> Optional[object]:
        if self._model is None and not self._unavailable:
            try:
                self._model = self._factory()
            except Exception:
                self._unavailable = True
            if self._model is None:
                self._unavailable = True
        return self._model

    def present(self, contract) -> dict:
        """One Review's presentation reply: ``{"value": validated reply}`` or ``{"failure": code}``, with ``attempts``
        (model calls made), ``retry_reason`` (why the second call was asked) and ``prompt_version``."""
        from text2shacl.review.presentation import COMMENT_ERROR, RETRYABLE  # its module imports the agents' package
        model = self._built()
        if model is None:
            return {"failure": "NO_MODEL", "attempts": 0}
        messages = self._prompt.format_messages(payload=json.dumps(contract.request, ensure_ascii=False))
        # Accounting without wrapping the model (the run's model is called through ask_json only): every reply ask_json
        # reads is one call made; a backend failure is one more call made; a budget refusal is none.
        replies, errors = [], []

        def parse(content):
            replies.append(1)
            value, error = contract.parse(content)
            if error is not None:
                errors.append(error["type"])
            return value, error
        common = {"prompt_version": REVIEW_AGENT_PROMPT_VERSION}
        try:
            # One Review, one operation (its subject the Review): two Reviews are never retries. Read without
            # failing: observation never decides whether the call is made.
            with call_provenance.prompt(REVIEW_AGENT_PROMPT_VERSION, subject=getattr(contract, "review_id", None)):
                value, error = ask_json(model, messages, parse, self._format_retry_prompt, self.name,
                                        retry_on=RETRYABLE)
        except Exception:  # a reply that cannot even be decoded (too deep, ...) is unusable, never a stopped run
            return {**common, "failure": "INVALID_OUTPUT", "attempts": max(len(replies), 1),
                    "retry_reason": errors[0] if len(replies) > 1 and errors else None}
        attempts = len(replies) + (1 if error is not None and error["type"] == "backend" else 0)
        # A second call was asked for (made, failed, or refused by the budget) after a first unusable reply: why is that
        # reply's error.
        asked_again = len(replies) > 1 or (len(replies) == 1 and error is not None
                                           and error["type"] in ("backend", BUDGET_EXHAUSTED))
        common.update(attempts=attempts, retry_reason=errors[0] if asked_again and errors else None)
        if error is None:
            return {**common, "value": value}
        if error["type"] == BUDGET_EXHAUSTED:
            return {**common, "failure": "BUDGET_EXHAUSTED"}
        if error["type"] == "backend":
            return {**common, "failure": "BACKEND_FAILURE"}
        return {**common, "failure": "VALIDATION_FAILED" if error["type"] == COMMENT_ERROR else "INVALID_OUTPUT"}


__all__ = ["ReviewAgent", "REVIEW_AGENT_PROMPT_FILE", "REVIEW_AGENT_PROMPT_VERSION"]
