"""The ``few_shot`` workflow: ``full``, with demonstrations (solved examples) given to the LLM agents that have a
demonstration contract, per evaluated ontology. ``full`` stays zero-shot and refuses demonstrations.

    system:
      name: few_shot
      demonstrations:
        file: configs/demonstrations.json
        set: dbpedia        # the evaluated ontology's set (the benchmark sets it per case)

A demonstration belongs to one agent and is exactly what that agent sends and receives — the user message its own
message builder renders for the example's input, and the reply its own reader accepts — so no agent, prompt or parser
changes. It is given to the agent's model as one earlier exchange (user, then assistant), after the agent's system
instructions and before the current input, under a header that says it is an example of another requirement, never
evidence or authorization (``text2shacl.inference.demonstrations``). Its terms authorize nothing: authority is
computed from the current run's records only, as in full. The chat template profile of the role still shapes the
messages (the wrapper sits above the provider's model), and the trace records them as sent.

An agent with no demonstration in the set runs zero-shot, with full's unchanged prompt, and the result says so and why
(``details["few_shot"]``); a set that is missing, a file that does not load or validate, a demonstration for an agent
without a demonstration contract or for another prompt version are configuration errors, never a silent zero-shot.
One-shot by construction (one demonstration per agent and purpose); no ranking, no gold-based selection.
"""

from __future__ import annotations

from typing import Dict, Optional

from text2shacl.config import RunConfigError
from text2shacl.inference import demonstrations as _demonstrations
from text2shacl.inference.demonstrations import (
    DEMONSTRATION_HEADER,
    DemonstratingModel,
    DemonstrationLog,
    DemonstrationSet,
    with_demonstration,
)
from text2shacl.composition.document_composer import (DOCUMENT_COMPOSER_PROMPT_VERSION, DOCUMENT_COMPOSER_ROLE,
                                                       composer_demonstration_check)
from text2shacl.inference.calls.output import decode_model_json
from text2shacl.inference.prompts import load_prompt_from_json
from text2shacl.runtime.human_interaction import AUTOMATIC
from text2shacl.understanding.grounding.demonstration_check import grounder_demonstration_check
from text2shacl.understanding.grounding.grounder import SEMANTIC_GROUNDER_PROMPT_VERSION
from text2shacl.understanding.linking.factory import LINKER_ROLE
from text2shacl.understanding.linking.runner import (EXTRACTOR_PROMPT_VERSION, LINKER_CONTEXT_PROMPT_VERSION,
                                                     linker_demonstration_check,
                                                     mention_extractor_demonstration_check)
from text2shacl.understanding.requirement_decomposer import (DECOMPOSER_PROMPT_FILE, DECOMPOSER_PROMPT_VERSION,
                                                             parse_decomposition)
from text2shacl.understanding.target_selection.selector import (TARGET_SELECTOR_PROMPT_VERSION, TargetCandidateView,
                                                                TargetSelectorRequest, parse_target_selector_response)
from text2shacl.workflows.full.workflow import _MODEL_COMPONENTS, FullWorkflow, _ConfigurationError


# -- each demonstrable agent's contract, applied to a demonstration (its own message builder and reader) ------------

def _input(user: str) -> dict:
    """The JSON a message carries after its ``INPUT`` line, read by the shared decoder."""
    value, error = decode_model_json(user[user.index("INPUT\n") + len("INPUT\n"):])
    if error is not None or not isinstance(value, dict):
        raise ValueError("the user message carries no JSON object")
    return value


def _decomposer(user: str, assistant: str) -> None:
    requirement = user.rsplit("Requirement:\n", 1)[1]
    rendered = load_prompt_from_json(DECOMPOSER_PROMPT_FILE, "decompose").format_messages(
        requirement=requirement, domain_context="(none)")[-1].content
    if rendered != user:
        raise ValueError("the user message is not the Decomposer's own rendering of its requirement")
    _, error = parse_decomposition(assistant, requirement=requirement)
    if error is not None:
        raise ValueError(f"the Decomposer's reader refuses the reply: {error}")


def _target_selector(user: str, assistant: str) -> None:
    payload = _input(user)
    request = TargetSelectorRequest(
        payload["constraint_id"], payload["scope_text"],
        tuple(TargetCandidateView(c["target_ref"], f"{c['mention_id']}:link", c["mention_id"], c["text"],
                                  c["span"]["start"], c["span"]["end"], c["expected_kind"], c["uri"],
                                  tuple(c["entity_types"]), c["origin"]) for c in payload["target_candidates"]),
        inherited_scope=(payload["inherited_scope"] or {}).get("text"))
    if request.messages()[-1]["content"] != user:
        raise ValueError("the user message is not the Target Selector's own rendering of its request")
    parse_target_selector_response(assistant, request)


# The agents with a demonstration contract: agent id -> (its model role, its prompt version, the call purpose the
# demonstration answers (None: the agent's main call), its contract check[, True: the check reads the demonstrated
# call's agent_input, which the agent's reader needs beside its message]). Each demonstration is one call of exactly
# this prompt; the agent's other purposes (a Linker revision or best-effort choice, a Grounder completeness follow-up,
# a Decomposer classification of an uncovered sentence) run zero-shot and are counted.
DEMONSTRABLE_AGENTS = {
    "requirement_decomposer": ("decomposer", DECOMPOSER_PROMPT_VERSION, "decompose", _decomposer),
    "ontology_mention_extractor": ("ontology_mention_extractor", EXTRACTOR_PROMPT_VERSION, None,
                                   mention_extractor_demonstration_check),
    "ontology_linker": (LINKER_ROLE, LINKER_CONTEXT_PROMPT_VERSION, None, linker_demonstration_check),
    "ontology_target_selector": ("ontology_target_selector", TARGET_SELECTOR_PROMPT_VERSION, None, _target_selector),
    "semantic_grounder": ("grounder", SEMANTIC_GROUNDER_PROMPT_VERSION, None, grounder_demonstration_check, True),
    "document_composer": (DOCUMENT_COMPOSER_ROLE, DOCUMENT_COMPOSER_PROMPT_VERSION, None, composer_demonstration_check),
}
# Why every other LLM role runs zero-shot: no legitimate demonstration exists for it in the six reserved cases.
_DIRECT = ("only on the direct-synthesis route (a DIRECT_SYNTHESIS_REQUIRED grounding): none of the six reserved "
           "requirements needs a feature outside the Semantic IR, so none gives it a legitimate input")
NOT_DEMONSTRABLE = {
    "direct_synthesizer": _DIRECT, "critic_cases": _DIRECT, "critic_review": _DIRECT,
    "corrector": ("only after a failed generation validation: the reserved cases' generated shapes validate, so none "
                  "gives it a legitimate failure to correct"),
    "hitl_draft_fallback": ("only when the normal path stops: in the reserved cases it stops only where offline "
                            "retrieval lacks the property the requirement needs (snik-8, chemrof-74), and then no "
                            "faithful draft can be written with the allowed IRIs"),
    "review_agent": ("only on a REVIEW_REQUIRED contribution: the reserved cases' correct path is READY, and the "
                     "review-required outcomes reachable offline come from the offline retrieval limit"),
    "guidance_resolver": "only with user generation guidance: the benchmark gives none",
    "planner": "only with planning guidance: the benchmark gives none",
}


def load_demonstrations(content: str, *, path: str, sha256: str, set_key: Optional[str]) -> DemonstrationSet:
    """One set of a demonstrations file, validated against the few_shot workflow's ``DEMONSTRABLE_AGENTS``."""
    return _demonstrations.load_demonstrations(content, path=path, sha256=sha256, set_key=set_key,
                                               contracts=DEMONSTRABLE_AGENTS)


class FewShotWorkflow(FullWorkflow):
    """``full`` with one demonstration set (``system.demonstrations``). Automatic only, like the ablations: the
    demonstrated prompts are those of the automatic path, and the experiments it serves are automatic."""

    name = "few_shot"
    label = "Text2SHACL few-shot"
    interaction_modes = (AUTOMATIC,)
    accepts_demonstrations = True
    demonstration_set: Optional[DemonstrationSet] = None

    @classmethod
    def from_run_config(cls, run_config, **kwargs) -> "FewShotWorkflow":
        settings = getattr(run_config.system, "demonstrations", None)
        if settings is None:
            raise RunConfigError("system.demonstrations", "the few_shot workflow needs a demonstrations file")
        demonstrations = load_demonstrations(settings.content, path=settings.path, sha256=settings.sha256,
                                             set_key=settings.set)
        system = super().from_run_config(run_config, **kwargs)
        system.use_demonstrations(demonstrations)
        return system

    def use_demonstrations(self, demonstrations: DemonstrationSet) -> None:
        """The set every later run of this system uses (a system built without a run configuration needs one)."""
        self.demonstration_set = demonstrations

    def _log(self, run_id) -> DemonstrationLog:
        if not hasattr(self, "_logs"):
            self._logs: Dict[Optional[str], DemonstrationLog] = {}
        return self._logs.setdefault(run_id, DemonstrationLog())

    def _agents(self, request, recorder=None, run_id=None, meter=None):
        if self.demonstration_set is None:  # refused as the run's configuration error, never a silent zero-shot
            raise _ConfigurationError("system.demonstrations", "the few_shot workflow has no demonstration set")
        # The run whose models are being built (one run at a time per system, as every caller builds them).
        self._current_run = run_id
        return super()._agents(request, recorder, run_id, meter)

    def _role_model(self, role, model, request):
        demonstrations = self.demonstration_set.for_role(role) if self.demonstration_set else []
        if not demonstrations:
            return model
        return DemonstratingModel(model, role, demonstrations, self._log(getattr(self, "_current_run", None)))

    def _workflow_details(self, state) -> dict:
        if self.demonstration_set is None:
            return {"few_shot": {"set": None, "status": "NO_DEMONSTRATION_SET"}}
        demonstrated = {DEMONSTRABLE_AGENTS[d["agent"]][0] for d in self.demonstration_set.demonstrations}
        log = getattr(self, "_logs", {}).get(state.get("run_id")) or DemonstrationLog()
        return {"few_shot": {
            **self.demonstration_set.record(),
            "agents": {d["agent"]: {"role": DEMONSTRABLE_AGENTS[d["agent"]][0], "demonstration": d["id"],
                                    "prompt_version": d["prompt_version"], "purpose": d["purpose"]}
                       for d in self.demonstration_set.demonstrations},
            "zero_shot": {**{role: NOT_DEMONSTRABLE[role] for role in sorted(_MODEL_COMPONENTS)
                             if role not in {c[0] for c in DEMONSTRABLE_AGENTS.values()}},
                          **{contract[0]: (self.demonstration_set.omitted or {}).get(agent,
                                                                                     "no demonstration in the set")
                             for agent, contract in DEMONSTRABLE_AGENTS.items() if contract[0] not in demonstrated}},
            "injections": log.injected, "zero_shot_calls_in_demonstrated_roles": log.zero_shot_calls}}


__all__ = ["DEMONSTRABLE_AGENTS", "DEMONSTRATION_HEADER", "NOT_DEMONSTRABLE", "FewShotWorkflow", "load_demonstrations",
           "with_demonstration"]
