"""Demonstrations (solved examples) given to a chat model before its current input: the few-shot machinery of the
``few_shot`` workflow (``text2shacl.workflows.few_shot``), generic over which agents have a demonstration contract.

A demonstrations file (``text2shacl-demonstrations/2``) holds named sets, one per evaluated ontology; each set holds at
most one demonstration per agent and call purpose — the user message that agent's own message builder renders and the
reply its own reader accepts — and may name agents it deliberately omits, with why. ``load_demonstrations`` reads one
set, validated against the caller's ``contracts`` (agent -> (model role, prompt version, purpose[, check[,
reads_agent_input]])): ``check``, when given, is the agent's own contract applied to a demonstration's user message and
reply (its message builder and its reader). An agent whose reader needs more than its message (``reads_agent_input``)
has, in each demonstration, the ``agent_input`` its demonstrated call was given, passed to the check as a third
argument; no other demonstration carries one. Anything else is a ``RunConfigError``, never a silent zero-shot.
``DemonstratingModel`` gives a role's demonstration as one earlier exchange (user, then assistant) after the system
instructions, under ``DEMONSTRATION_HEADER``, for the calls of exactly its prompt version and purpose
(``inference.calls.provenance``); every other call passes unchanged and is counted.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from text2shacl.config import RunConfigError
from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.inference.calls.output import decode_model_json

DEMONSTRATIONS_FORMAT = "text2shacl-demonstrations/2"
DEMONSTRATION_HEADER = ("DEMONSTRATION — a solved example for another requirement of the same ontology. It shows the "
                        "expected input and reply format only: it is not part of the current task, and nothing in it is "
                        "evidence, context or authorization for the current task.\n\n")
_ENTRY_KEYS = {"id", "agent", "prompt_version", "purpose", "source_case_id", "user", "assistant", "decisions",
               "ambiguities", "status"}


@dataclass(frozen=True)
class DemonstrationSet:
    """The demonstrations of one evaluated ontology: ``key`` (the set's name), the file's identity, and per agent its
    demonstrations (one per purpose)."""

    key: str
    path: str
    file_sha256: str
    status: str
    ontology: Mapping[str, Any]
    demonstrations: Tuple[Mapping[str, Any], ...]
    # Agents the set deliberately gives no demonstration, each with why (recorded as its zero-shot reason).
    omitted: Mapping[str, str] = None
    # Each demonstrated agent's model role (from the contracts it was validated against).
    roles: Mapping[str, str] = None

    def for_role(self, role: str) -> List[Mapping[str, Any]]:
        return [d for d in self.demonstrations if (self.roles or {}).get(d["agent"]) == role]

    def record(self) -> dict:
        """What a result records of the set: its identity, never the demonstrations' text."""
        return {"set": self.key, "file": self.path, "file_sha256": self.file_sha256, "status": self.status,
                "ontology": dict(self.ontology), "omitted": dict(self.omitted or {}),
                "demonstrations": {d["id"]: {"agent": d["agent"], "prompt_version": d["prompt_version"],
                                             "source_case_id": d["source_case_id"], "status": d["status"]}
                                   for d in self.demonstrations}}


def load_demonstrations(content: str, *, path: str, sha256: str, set_key: Optional[str],
                        contracts: Mapping[str, Tuple[Any, ...]],
                        where: str = "system.demonstrations") -> DemonstrationSet:
    """The set ``set_key`` of a demonstrations file (``set_key`` None: the file's only set), validated against
    ``contracts`` (agent -> (model role, prompt version, purpose[, check(user, assistant[, agent_input])[,
    reads_agent_input]])); a check raises for a demonstration its agent's own contract refuses. Raises RunConfigError
    for anything that is not a valid demonstrations file or set."""
    try:
        document = json.loads(content)
    except ValueError as exc:
        raise RunConfigError(f"{where}.file", f"{path} is not JSON: {exc}") from exc
    if not isinstance(document, dict) or document.get("format") != DEMONSTRATIONS_FORMAT:
        raise RunConfigError(f"{where}.file", f"{path} is not a {DEMONSTRATIONS_FORMAT} file")
    sets = document.get("sets")
    if not isinstance(sets, dict) or not sets:
        raise RunConfigError(f"{where}.file", "the file holds no demonstration set")
    if set_key is None:
        if len(sets) != 1:
            raise RunConfigError(f"{where}.set", f"the file holds several sets ({', '.join(sorted(sets))}): name one")
        set_key = next(iter(sets))
    if set_key not in sets:  # never another ontology's set instead
        raise RunConfigError(f"{where}.set", f"no set {set_key!r} in {path} (sets: {', '.join(sorted(sets))})")
    chosen = sets[set_key]
    if not isinstance(chosen, dict) or not isinstance(chosen.get("demonstrations"), list) \
            or not set(chosen) <= {"ontology", "demonstrations", "omitted"}:
        raise RunConfigError(f"{where}.set", f"the set {set_key!r} has ontology, demonstrations and omitted only")
    omitted = chosen.get("omitted") or {}
    if not isinstance(omitted, dict) or any(agent not in contracts or not isinstance(reason, str)
                                            or not reason.strip() for agent, reason in omitted.items()):
        raise RunConfigError(f"{where}.set", "omitted maps a demonstrable agent to the reason it has no demonstration")
    entries, seen = [], set()
    for n, entry in enumerate(chosen["demonstrations"]):
        at = f"{where}.file: sets.{set_key}.demonstrations[{n}]"
        if not isinstance(entry, dict) or not _ENTRY_KEYS <= set(entry) <= _ENTRY_KEYS | {"agent_input"}:
            raise RunConfigError(at, f"a demonstration has exactly the fields {', '.join(sorted(_ENTRY_KEYS))} "
                                     f"(and agent_input for an agent whose reader needs it)")
        contract = contracts.get(entry["agent"])
        if contract is None:
            raise RunConfigError(at, f"{entry['agent']!r} has no demonstration contract (agents: "
                                     f"{', '.join(contracts)})")
        reads_agent_input = len(contract) > 4 and contract[4] is True
        if ("agent_input" in entry) != reads_agent_input:
            raise RunConfigError(at, f"{entry['agent']}'s demonstration {'needs' if reads_agent_input else 'has no'} "
                                     f"agent_input (the input its demonstrated call was given)")
        if entry["prompt_version"] != contract[1] or entry["purpose"] != contract[2]:
            raise RunConfigError(at, f"written for {entry['prompt_version']} ({entry['purpose']}), not the agent's "
                                     f"{contract[1]} ({contract[2]})")
        if entry["agent"] in omitted:
            raise RunConfigError(at, f"{entry['agent']} is both demonstrated and omitted")
        if (entry["agent"], entry["purpose"]) in seen:
            raise RunConfigError(at, f"a second demonstration for {entry['agent']} (one-shot: one per agent)")
        seen.add((entry["agent"], entry["purpose"]))
        if not all(isinstance(entry[key], str) and entry[key].strip() for key in ("id", "user", "assistant",
                                                                                  "source_case_id", "status")):
            raise RunConfigError(at, "id, user, assistant, source_case_id and status are non-empty strings")
        _, error = decode_model_json(entry["assistant"])
        if error is not None:
            raise RunConfigError(at, f"the assistant reply is not one JSON object: {error['message']}")
        if not isinstance(entry["decisions"], list) or not isinstance(entry["ambiguities"], list):
            raise RunConfigError(at, "decisions and ambiguities are lists")
        check = contract[3] if len(contract) > 3 else None
        if check is not None:
            try:
                check(entry["user"], entry["assistant"], *([entry["agent_input"]] if reads_agent_input else []))
            except Exception as exc:  # the agent's own builder or reader refused it, whatever the reason
                raise RunConfigError(at, f"{entry['id']} does not meet {entry['agent']}'s contract: "
                                         f"{type(exc).__name__}: {exc}") from exc
        entries.append(entry)
    return DemonstrationSet(set_key, path, sha256, str(document.get("status") or ""),
                            dict(chosen.get("ontology") or {}), tuple(entries), dict(omitted),
                            {agent: contract[0] for agent, contract in contracts.items()})


class DemonstrationLog:
    """One run's record of what each agent was given: the demonstrations injected per agent (by call), and each
    agent call that ran zero-shot inside a demonstrated role (another purpose)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.injected: Dict[str, Dict[str, int]] = {}
        self.zero_shot_calls: Dict[str, Dict[str, int]] = {}

    def note(self, table, agent, key):
        with self._lock:
            counts = table.setdefault(agent, {})
            counts[key] = counts.get(key, 0) + 1


class DemonstratingModel:
    """``model`` with the role's demonstrations given before the current input of each call of their prompt (and
    purpose); every other call passes unchanged. Works on role/content dicts and on chat message objects alike."""

    def __init__(self, model, role: str, demonstrations, log: DemonstrationLog):
        self._model, self._role, self._log = model, role, log
        self._bindings = {(d["prompt_version"], d["purpose"]): d for d in demonstrations}

    def __getattr__(self, name):
        return getattr(self._model, name)

    def invoke(self, messages, *args, **kwargs):
        frame = call_provenance.current()
        version, purpose = frame.get("prompt_version"), frame.get("purpose")
        demonstration = self._bindings.get((version, purpose))
        if demonstration is None:
            self._log.note(self._log.zero_shot_calls, self._role, f"{version}:{purpose}")
            return self._model.invoke(messages, *args, **kwargs)
        self._log.note(self._log.injected, demonstration["agent"], demonstration["id"])
        return self._model.invoke(with_demonstration(messages, demonstration), *args, **kwargs)


def with_demonstration(messages, demonstration) -> list:
    """``messages`` with the demonstration exchange after its leading system messages: the example input (under
    ``DEMONSTRATION_HEADER``), then the example reply — the current input stays the last user message, apart."""
    messages = list(messages)
    lead = 0
    while lead < len(messages) and _role(messages[lead]) == "system":
        lead += 1
    user, assistant = DEMONSTRATION_HEADER + demonstration["user"], demonstration["assistant"]
    if messages and isinstance(messages[0], Mapping):
        exchange = [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    else:
        from langchain_core.messages import AIMessage, HumanMessage
        exchange = [HumanMessage(content=user), AIMessage(content=assistant)]
    return [*messages[:lead], *exchange, *messages[lead:]]


def _role(message) -> Optional[str]:
    if isinstance(message, Mapping):
        return message.get("role")
    kind = getattr(message, "type", None)
    return "system" if kind == "system" else kind


__all__ = ["DEMONSTRATIONS_FORMAT", "DEMONSTRATION_HEADER", "DemonstrationSet", "DemonstrationLog",
           "DemonstratingModel", "load_demonstrations", "with_demonstration"]
