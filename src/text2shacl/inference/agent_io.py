"""What more than one agent needs: where the prompts live, how a model reply is
read as JSON (with one format retry), how a context fact's entities are listed,
and the requirement's part of a generated shape's identity. The safety
inspection of a SHACL-SPARQL query is neutral ground in ``sparql_inspection``."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from langchain_core.messages import AIMessage

from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.runtime.execution_budget import BUDGET_EXHAUSTED, BudgetExhausted
from text2shacl.runtime.log import logger
from text2shacl.inference.calls.output import decode_model_json, reader_failure

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "resources" / "prompts"

# Extra calls allowed when the reply is not the JSON the prompt asks for. A
# failed call or a well-formed but empty answer is not a format problem.
FORMAT_RETRIES = 1
FORMAT_ERRORS = ("malformed_json", "invalid_schema")
# How far a RETRIEVE_MORE_CONTEXT may ask the context retrieval to walk.
MAX_REQUESTED_HOPS = 3


def json_reply(reply: Any) -> Tuple[Any, Optional[Dict[str, str]]]:
    """The model's reply as JSON, through the shared decoder (``text2shacl.inference.calls.output``). A markdown code fence around it
    is accepted; nothing else is extracted from free text. Never raises."""
    return decode_model_json(reply, allow_fence=True)


class CountedModel:
    """``model`` counting what it was asked: ``calls`` the calls made (answered or failed at the backend), ``refused``
    the calls the budget refused before any was made. A record's call count is then the calls made, never the replies
    read."""

    def __init__(self, model):
        self.model, self.calls, self.refused = model, 0, 0

    def invoke(self, messages):
        model = self.model
        try:
            reply = model.invoke(messages)
        except BudgetExhausted:
            self.refused += 1
            raise
        except Exception:
            self.calls += 1
            raise
        self.calls += 1
        return reply

    def __getattr__(self, name):
        return getattr(self.model, name)


def ask_json(model, messages, parse, format_retry_prompt, tag, retry_on=FORMAT_ERRORS, first_kind="INITIAL"):
    """Call ``model`` and read its reply with ``parse``; ask once more if the reply
    is not the JSON the prompt describes (an error whose type is in ``retry_on``).
    ``first_kind``: what the first call is in the decision's provenance (``CONSULTATION_FOLLOWUP`` after an
    Ontology Context answer), its retry always a ``FORMAT_RETRY``.

    Returns ``(value, error)``: ``error`` is ``{"type", "message"}`` — a
    ``backend`` failure of the call, or the error ``parse`` reported.
    """
    reason = None
    for attempt in range(1 + FORMAT_RETRIES):
        try:
            # which attempt this call is, and why it is asked again (observational: ``model_call_provenance``).
            with call_provenance.attempt(attempt + 1, "FORMAT_RETRY" if attempt else first_kind, reason):
                reply = model.invoke(messages)
        except BudgetExhausted as exc:  # no call was made: no backend failed, and asking again cannot help
            return None, {"type": BUDGET_EXHAUSTED, "message": str(exc)}
        except Exception as exc:
            return None, {"type": "backend", "message": f"{type(exc).__name__}: {exc}"}
        content = getattr(reply, "content", reply)
        try:  # the reader guard: a reader raises only for a reply it cannot read, and that is a rejected reply
            value, error = parse(content)
        except BudgetExhausted:
            raise
        except Exception as exc:
            logger.warn(f"[{tag}] reader exception on a model reply: {type(exc).__name__}: {exc}")
            value, error = None, reader_failure(exc)
        # The attempt's lifecycle, as this policy judged it (observational: ``model_call_provenance.settle``),
        # settled before anything else reads the reply.
        call_provenance.settle(error, value=value, retryable=error is not None and error["type"] in retry_on,
                               final=attempt == FORMAT_RETRIES)
        finish = (getattr(reply, "response_metadata", None) or {}).get("finish_reason")
        if error and error["type"] == "malformed_json" and finish == "length":  # the provider says so
            error = {**error, "message": "the reply was cut off at the output length limit (finish_reason: length) "
                                         "before its JSON was complete. Reply again with a shorter JSON object: "
                                         "only the required fields, no optional ones, compact values"}
        if error is None or error["type"] not in retry_on or attempt == FORMAT_RETRIES:
            return value, error
        logger.warn(f"[{tag}] unusable reply ({error['message']}); asking again.")
        reason = error["type"]
        messages = [
            *messages,
            AIMessage(content=str(content)),
            *format_retry_prompt.format_messages(problem=error["message"]),
        ]


def expression_parts(expression):
    """The expression, every expression nested in it and every IRI it names."""
    yield expression
    if isinstance(expression, dict):
        for part in (*expression.get("members", ()), expression.get("on_property"),
                     expression.get("value"), expression.get("qualified_on")):
            if part is not None:
                yield from expression_parts(part)


def fact_iris(fact) -> set:
    """Every named entity a fact mentions."""
    parts = expression_parts(fact["expression"]) if fact["expression"] else ()
    return {fact["subject"], *([fact["object"]] if fact["object"] else []),
            *(part for part in parts if isinstance(part, str))}


def requirement_key(request) -> str:
    """The requirement's part of every shape IRI: its number from the template,
    made IRI-safe; for a request without one, a digest of the requirement text
    (used for identity only, never read for meaning). Unique within a batch, not
    across batches sharing a namespace: that is for integration to ensure."""
    number = (request.constraint_number or "").strip()
    if not number:
        return "req-" + hashlib.sha256(request.constraint.encode("utf-8")).hexdigest()[:12]
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", number).strip("-") or "req"
    return safe if safe == number else f"{safe}-{hashlib.sha256(number.encode('utf-8')).hexdigest()[:6]}"
