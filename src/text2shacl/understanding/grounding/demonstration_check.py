"""The Semantic Grounder's few-shot demonstration contract (``text2shacl.workflows.few_shot``): a demonstration is
judged at load by the agent's own message builder and reader (``grounder._Reader``), on the input its call was given.

Kept out of ``grounder.py``, whose prompt-carrying code is pinned (the protected prompt modules): this module builds
no message of its own, it only compares the agent's own rendering with a stored demonstration and reads its reply."""
import copy
from typing import Any, Mapping, Optional

from text2shacl.shacl.constraint_registry import default_constraint_registry
from text2shacl.understanding.context.consultation import ContextPort
from text2shacl.understanding.grounding.grounder import _Invalid, _Reader, ground_constraint, validate_grounding_evidence
from text2shacl.understanding.grounding.grounding_input import GroundingInputError, validate_constraint_grounding_input


class _Sent(Exception):
    """The agent's first call was recorded and not made."""


class _Recorder:
    """Stands in for the Grounder's model: keeps the messages of the first call the agent makes, and makes none."""

    def __init__(self):
        self.sent = None

    def invoke(self, messages):
        if self.sent is None:
            self.sent = [dict(message) for message in messages]
        raise _Sent("a demonstration check never calls a model")


def _first_call(agent_input: Mapping[str, Any]) -> list:
    """The messages ``ground_constraint`` itself sends on the call ``agent_input`` describes, with an Ontology Context
    port as a run gives it (its offer is built from the operation registry and the agent's own notes; the port reads
    no ontology unless a request is executed, and none is). Outside a run no budget withholds the offer."""
    recorder = _Recorder()
    port = ContextPort(None, execution_id="demonstration-check", ontology_ref={})
    ground_constraint(copy.deepcopy(agent_input["grounding_input"]), model=recorder,
                      evidence=copy.deepcopy(agent_input["evidence"]), domain_context=agent_input["domain_context"],
                      final_attempt=agent_input["final_attempt"] is True, context_port=port)
    if recorder.sent is None:
        raise ValueError("the Semantic Grounder makes no call for this agent_input")
    return recorder.sent


def grounder_demonstration_check(user: str, assistant: str, agent_input: Optional[Mapping[str, Any]]) -> None:
    """A few-shot demonstration of the Semantic Grounder, judged at load by the agent's own reader; raises
    ``ValueError`` for one it would not accept.

    ``agent_input`` is what the demonstrated call was given, captured from the run that made it: ``grounding_input``,
    ``evidence``, ``domain_context`` and ``final_attempt`` (no supplementary values, resolved values or clarifications:
    a demonstration shows a first reading). Both are validated as ``ground_constraint`` validates them, and must render
    exactly the demonstration's INPUT, or that INPUT followed only by the Ontology Context offer the agent itself makes
    on that call (the messages ``ground_constraint`` sends, rebuilt by running it on ``agent_input`` without a model
    call; the user messages joined by a blank line, as a demonstration records them). Any other text after the INPUT,
    or an offer that is not the agent's own, is refused. The reply is then read by this agent's reader, as the run read
    it, and must be a decision (a demonstration never shows a request for more context)."""
    if not isinstance(agent_input, Mapping) or set(agent_input) != {"grounding_input", "evidence", "domain_context",
                                                                    "final_attempt"}:
        raise ValueError("a Semantic Grounder demonstration carries its call's grounding_input, evidence, "
                         "domain_context and final_attempt")
    grounding_input = copy.deepcopy(agent_input["grounding_input"])
    try:
        validate_constraint_grounding_input(grounding_input)
    except GroundingInputError as exc:
        raise ValueError(f"grounding_input.{exc.field}: {exc}") from exc
    evidence = validate_grounding_evidence(copy.deepcopy(agent_input["evidence"]))
    if grounding_input["target_selection"]["selection"]["target"] is None:
        raise ValueError("a constraint without a target is never sent to the Semantic Grounder")
    reader = _Reader(grounding_input, evidence, (), None, agent_input["final_attempt"] is True,
                     default_constraint_registry())
    rendered = reader.messages(agent_input["domain_context"])[-1]["content"]
    sent = [message["content"] for message in _first_call(agent_input) if message["role"] != "system"]
    if not sent or sent[0] != rendered:
        raise ValueError("the Semantic Grounder's call does not open with its own rendering of its agent_input")
    if user not in (rendered, "\n\n".join(sent)):
        raise ValueError("the user message is not the Semantic Grounder's own rendering of its agent_input (alone, "
                         "or followed only by the Ontology Context offer the agent makes on that call)")
    try:
        outcome = reader.parse(assistant)
    except _Invalid as exc:
        raise ValueError(f"the Semantic Grounder's reader refuses the reply ({exc.type}): {exc}") from exc
    if outcome["status"] == "RETRIEVE_MORE_CONTEXT":
        raise ValueError("a demonstration shows a decision, never a request for more context")


__all__ = ["grounder_demonstration_check"]
