"""SHACL Generation Guidance: the default, the user's, and the one Effective Guidance of a request, distributed by
responsibility.



Two sources:

* the **Default SHACL Generation Guidance**: English plain text in the packaged file ``DEFAULT_GUIDANCE_FILE``
  (``resources/guidance/default_shacl_generation_guidance.txt``, a typed default of this module; retired the former
  ``config/defaults.yaml`` that only named it). Its conventions concern
  the final document only: NodeShape grouping, PropertyShape declaration, naming and organization;
* the **user guidance**: ``GenerationRequest.shacl_generation_guidance``, which is free-form natural language about
  SHACL generation of any kind. It is set by the run configuration (``input.shacl_generation_guidance[_file]``), a batch
  item's own field, the API's ``generation.generation_guidance``, or the Python API's request options.

Each request has exactly one record, stored in the run state under ``generation_guidance`` before the pipeline starts
and read from there by every consumer. It is never resolved again: not on resumption, recovery or finalization, and not
during composition.

* **No user guidance** (None or blank) gives status DEFAULT. No model is called. Planning and generation receive
  nothing, so the Planner stays deterministic and every generator, the Critic and the Corrector behave exactly as
  without the feature. The default text is the composition guidance, which the LLM Document Composer reads directly.
* **User guidance** gives status RESOLVED. One call of the guidance resolver (``generation/agents/generation_guidance_resolver.py``)
  merges the default and the user's text, with the user winning every conflict, and distributes the instructions by
  responsibility:
  * PLANNING: route and representation preferences, read by the Planner, which consults its model only when
    this group is non-empty;
  * GENERATION: one shared block for every LLM SHACL generator, the Critic and the Corrector;
  * COMPOSITION: the final document's organization, naming and documentation, read by the Document Composer.

  A failed resolution is reported explicitly (``GuidanceResolutionFailure``). It never falls back to the default in
  silence, because that would drop the user's instructions without anyone seeing it.

  **Source coverage.** Every user instruction the resolver accounts for carries its ``source``: the exact excerpt of the
  user's own text it comes from. ``parse_resolution`` checks deterministically that each source is an excerpt of the
  user guidance, that no two overlap, and that no part of the user text with words in it is left unaccounted for. A
  reply that drops an instruction is asked again once with the exact uncovered text, then fails explicitly. This
  establishes structural coverage of the original text only: whether a restatement keeps an instruction's meaning is a
  model-quality matter that no deterministic check can prove.

  The Document Composer receives, besides the composition group, the user's original instructions assigned to
  COMPOSITION, verbatim (``composition_input``), so an instruction the rewritten group omits is not lost.

This module is pure apart from reading files: it validates replies and builds message blocks, and it calls no model.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Mapping, NamedTuple, Optional, Tuple


RESOURCES_DIR = Path(__file__).resolve().parents[1] / "resources"
# The Default SHACL Generation Guidance, packaged with Text2SHACL (a typed default here, the component responsible
# for it; no system configuration file). A run's own settings live in its run configuration.
DEFAULT_GUIDANCE_FILE = RESOURCES_DIR / "guidance" / "default_shacl_generation_guidance.txt"
# Where the default is declared, as recorded in each guidance record (``sources.default.config``).
DEFAULT_GUIDANCE_DECLARATION = "text2shacl.shacl.generation_guidance.DEFAULT_GUIDANCE_FILE"
# The state key under which the request's guidance record lives (one record per request).
STATE_KEY = "generation_guidance"
DEFAULT, RESOLVED = "DEFAULT", "RESOLVED"
# The three responsibilities the resolver distributes instructions to. The values are record keys, never agent names.
RESPONSIBILITIES = ("PLANNING", "GENERATION", "COMPOSITION")
DISTRIBUTION_KEYS = {"PLANNING": "planning", "GENERATION": "generation", "COMPOSITION": "composition"}
# A bound on a reply text, never a cut: a longer text is rejected (and asked for again), not truncated.
MAX_EFFECTIVE_GUIDANCE_CHARS = 20_000
# The keys a resolver reply must hold, and no others.
_REPLY_KEYS = {"effective_guidance", "planning_guidance", "generation_guidance", "composition_guidance",
               "user_instructions", "user_overrides"}
_INSTRUCTION_KEYS = {"instruction", "source", "responsibilities", "note"}
# A reply whose instruction sources do not account for the whole user text (asked again once, then a failure).
INCOMPLETE_COVERAGE = "incomplete_coverage"
# What a source may carry around its excerpt and still match it (whitespace, punctuation, quotes, bullets).
_SOURCE_EDGES = " \t\n.,;:!?¡¿\"'«»“”‘’()[]{}-–—•*"

# The one generation block every LLM generator, the Critic and the Corrector receive when the run has generation
# guidance. It is appended to the agent's own system prompt, which is otherwise unchanged; prompt provenance records it
# (``guided_prompt_version``).
GENERATION_BLOCK_VERSION = "generation-guidance-block/1"
GENERATION_BLOCK = (
    "## SHACL Generation Guidance for this run\n\n"
    "The user gave the following instructions about the SHACL of this run. Apply them to the SHACL you write or judge, "
    "wherever they apply to your task. They take priority over default style, representation and presentation "
    "preferences. They never take priority over the contract stated above: the decided meaning, the authorized IRIs, "
    "the validation contract and the reply format always prevail. When an instruction conflicts with that contract, "
    "follow the contract. Never change what a constraint means to satisfy an instruction.\n\n"
    "<shacl_generation_guidance>\n{instructions}\n</shacl_generation_guidance>")


class GuidanceConfigurationError(ValueError):
    """The default guidance file cannot be used. Raised before any model call."""


class GuidanceResolutionFailure(Exception):
    """The guidance resolver gave no usable record. ``code`` is one of NO_MODEL, BACKEND_FAILURE, BUDGET_EXHAUSTED or
    INVALID_OUTPUT."""

    def __init__(self, code: str, message: str, attempts: int = 0):
        super().__init__(message)
        self.code, self.attempts = code, attempts


@dataclass(frozen=True)
class DefaultGuidance:
    """The Default SHACL Generation Guidance: its text, its file and where that file is declared."""

    text: str
    path: str
    sha256: str
    config_path: str


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_default_guidance(guidance_file: Optional[Path] = None) -> DefaultGuidance:
    """The packaged Default SHACL Generation Guidance (``DEFAULT_GUIDANCE_FILE``). ``guidance_file`` selects another
    file (for tests). It must be a non-empty UTF-8 ``.txt`` file; anything else is a ``GuidanceConfigurationError``."""
    try:
        path = Path(guidance_file if guidance_file is not None else DEFAULT_GUIDANCE_FILE).resolve()
    except (OSError, ValueError, TypeError) as exc:
        raise GuidanceConfigurationError(f"unusable default guidance file {guidance_file!r}: "
                                         f"{type(exc).__name__}: {exc}") from exc
    if path.suffix != ".txt":
        raise GuidanceConfigurationError(f"the default guidance file must be a .txt file: {path}")
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError) as exc:  # ValueError: UnicodeDecodeError, an embedded NUL
        raise GuidanceConfigurationError(f"{path}: {type(exc).__name__}: {exc}") from exc
    if not text:
        raise GuidanceConfigurationError(f"{path}: the default guidance is empty")
    return DefaultGuidance(text=text, path=str(path), sha256=sha256_text(text),
                           config_path=DEFAULT_GUIDANCE_DECLARATION)


def user_guidance_of(request) -> Optional[str]:
    """The request's user guidance, or None when there is none (absent, empty or whitespace only)."""
    text = getattr(request, "shacl_generation_guidance", None)
    return text.strip() if isinstance(text, str) and text.strip() else None


def _sources(default: DefaultGuidance, user: Optional[str]) -> dict:
    return {"default": {"path": _display_path(default.path), "sha256": default.sha256,
                        "config": _display_path(default.config_path)},
            "user": None if user is None else {"sha256": sha256_text(user), "characters": len(user)}}


def _display_path(path: str) -> str:
    """A packaged resource as its path inside the package; any other file as given."""
    try:
        return str(Path(path).resolve().relative_to(RESOURCES_DIR.parent.parent))
    except ValueError:
        return path


def _distribution(planning: Optional[str], generation: Optional[str], composition: str) -> Tuple[dict, dict]:
    groups = {"planning": planning, "generation": generation, "composition": composition}
    return groups, {key: sha256_text(text) if text else None for key, text in groups.items()}


def default_record(default: DefaultGuidance) -> dict:
    """No user guidance. The default is the Effective Guidance and, unchanged, the composition guidance. Planning and
    generation receive nothing. No model is called."""
    distribution, digests = _distribution(None, None, default.text)
    return {"status": DEFAULT, "user_guidance_provided": False, "user_guidance": None,
            "effective_guidance": default.text, "effective_sha256": default.sha256,
            "distribution": distribution, "distribution_sha256": digests,
            "instruction_assignments": [], "unassigned_instructions": [], "user_overrides": [],
            "sources": _sources(default, None), "resolution": None}


def resolved_record(default: DefaultGuidance, user: str, reply: Mapping[str, Any], resolution: Mapping[str, Any]) -> dict:
    """The resolver's validated reply as the request's record. The user's original text is kept alongside the effective
    and the distributed texts."""
    distribution, digests = _distribution(reply["planning_guidance"], reply["generation_guidance"],
                                          reply["composition_guidance"])
    assignments = [dict(item) for item in reply["user_instructions"]]
    return {"status": RESOLVED, "user_guidance_provided": True, "user_guidance": user,
            "effective_guidance": reply["effective_guidance"],
            "effective_sha256": sha256_text(reply["effective_guidance"]),
            "distribution": distribution, "distribution_sha256": digests,
            "instruction_assignments": assignments,
            "unassigned_instructions": [item for item in assignments if not item["responsibilities"]],
            "user_overrides": list(reply["user_overrides"]), "sources": _sources(default, user),
            "resolution": dict(resolution)}


def resolution_request(default: DefaultGuidance, user: str) -> dict:
    """The resolver's input: one JSON object, data only."""
    return {"default_guidance": default.text, "user_guidance": user,
            "responsibilities": {
                "PLANNING": "decisions about how each constraint is implemented: the choice among the routes Text2SHACL "
                            "supports (SHACL Core components or a SHACL-SPARQL constraint) and representation "
                            "preferences that decide that choice",
                "GENERATION": "the SHACL each constraint is written as: constructs and representations, messages, "
                              "annotations, comments and other output preferences of the shapes themselves",
                "COMPOSITION": "the final document: grouping of NodeShapes, declaration and naming of shapes, "
                               "organization and order of the document, and documentation that can be added afterwards "
                               "without changing what is validated"}}


def _text(value, name: str, required: bool) -> Tuple[Optional[str], Optional[str]]:
    if not isinstance(value, str):
        return None, f"{name} must be a string"
    text = value.strip()
    if required and not text:
        return None, f"{name} must not be empty"
    if len(text) > MAX_EFFECTIVE_GUIDANCE_CHARS:
        return None, f"{name} is longer than {MAX_EFFECTIVE_GUIDANCE_CHARS} characters"
    return text or None, None


def _instructions(value) -> Tuple[Optional[List[dict]], Optional[str]]:
    if not isinstance(value, list) or not value:
        return None, "user_instructions must list every instruction of the user guidance (at least one)"
    items = []
    for n, item in enumerate(value, 1):
        if not isinstance(item, dict) or not set(item) <= _INSTRUCTION_KEYS \
                or not {"instruction", "source", "responsibilities"} <= set(item):
            return None, (f"user_instructions[{n}] must be an object with instruction, source, responsibilities and "
                          f"an optional note")
        text, error = _text(item["instruction"], f"user_instructions[{n}].instruction", True)
        if error:
            return None, error
        source, error = _text(item["source"], f"user_instructions[{n}].source", True)
        if error:
            return None, error
        groups = item["responsibilities"]
        if not isinstance(groups, list) or not all(g in RESPONSIBILITIES for g in groups) \
                or len(set(groups)) != len(groups):
            return None, (f"user_instructions[{n}].responsibilities must be a list of distinct values among "
                          f"{', '.join(RESPONSIBILITIES)}")
        note = item.get("note")
        if note is not None and not isinstance(note, str):
            return None, f"user_instructions[{n}].note must be a string"
        note = (note or "").strip() or None
        if not groups and not note:
            return None, (f"user_instructions[{n}] has no responsibility: say in its note why it applies to none "
                          f"(an instruction is never dropped in silence)")
        items.append({"instruction": text, "source": source,
                      "responsibilities": [g for g in RESPONSIBILITIES if g in groups], "note": note})
    return items, None


def _normal(text: str) -> str:
    """NFC, every whitespace run as one space, stripped: the form in which sources are located."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _folded(text: str) -> str:
    """Lower case, character by character, keeping every position (a character whose lower case is longer stays)."""
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


def source_coverage(user_guidance: str, items: List[Mapping[str, Any]]) -> Tuple[Optional[List[str]], Optional[str]]:
    """(each item's source as it stands in the user's text, in the items' order; None) when the sources account for
    the whole user guidance, else (None, the exact problem).

    Each source must be an excerpt of the user guidance (whitespace runs, case and surrounding punctuation aside); no
    two sources may overlap; and no part of the user text that contains a word (``\\w``) may be left outside every
    source. Connecting words, greetings and punctuation belong to a neighbouring instruction's source. This is a
    structural check: it proves that nothing was dropped, not that an instruction's meaning was kept."""
    text = _normal(user_guidance)
    folded = _folded(text)
    wanted = []
    for n, item in enumerate(items, 1):
        excerpt = _folded(_normal(item["source"]).strip(_SOURCE_EDGES))
        if not excerpt:
            return None, f"user_instructions[{n}].source must be a non-empty excerpt of the user guidance"
        if excerpt not in folded:
            return None, (f"user_instructions[{n}].source is not an exact excerpt of the user guidance (copy it "
                          f"character for character, in the user's language): {item['source']!r}")
        wanted.append((folded.find(excerpt), n, excerpt))
    taken: List[Tuple[int, int]] = []
    placed = {}
    for _, n, excerpt in sorted(wanted):
        start = folded.find(excerpt)
        while start != -1 and any(start < end and begin < start + len(excerpt) for begin, end in taken):
            start = folded.find(excerpt, start + 1)
        if start == -1:
            return None, (f"user_instructions[{n}].source overlaps the source of another entry: each part of the user "
                          f"guidance belongs to exactly one entry, and one entry may have several responsibilities: "
                          f"{items[n - 1]['source']!r}")
        taken.append((start, start + len(excerpt)))
        placed[n] = text[start:start + len(excerpt)]
    covered = [False] * len(text)
    for begin, end in taken:
        for position in range(begin, end):
            covered[position] = True
    gaps, run = [], []
    for position, character in enumerate(text):
        if covered[position]:
            if run:
                gaps.append("".join(run))
            run = []
        else:
            run.append(character)
    if run:
        gaps.append("".join(run))
    missing = [gap.strip(_SOURCE_EDGES) for gap in gaps if re.search(r"\w", gap)]
    if missing:
        return None, ("these parts of the user guidance are not accounted for by any user_instructions entry: "
                      + "; ".join(repr(gap) for gap in missing) + ". Add an entry for each instruction they contain "
                      "(with responsibilities [] and a note when it belongs to no group), or extend the source of the "
                      "neighbouring entry when they are only connecting words: no user instruction may be dropped")
    return [placed[n] for n in range(1, len(items) + 1)], None


def parse_resolution(content, user_guidance: str) -> Tuple[Optional[dict], Optional[dict]]:
    """A resolver reply -> (validated value, None), or (None, {"type", "message"}) with an error type asked again once
    (``malformed_json``, ``invalid_schema``, or ``incomplete_coverage`` when the instructions' sources do not account
    for the whole ``user_guidance``: ``source_coverage``). Never raises. Each validated instruction's ``source`` is
    replaced by the excerpt as it stands in the user's text.

    The distribution must agree with the instruction assignments. A non-empty planning or generation group needs at
    least one user instruction assigned to it, and each assigned group must be non-empty. The composition group is
    never empty: it keeps the default conventions the user did not override."""
    from text2shacl.inference.calls.output import decode_model_json
    value, error = decode_model_json(content, allow_fence=True)
    if error is not None:
        return None, error
    if not isinstance(value, dict):
        return None, {"type": "invalid_schema", "message": "the reply is not a JSON object"}
    if set(value) != _REPLY_KEYS:
        missing, unknown = sorted(_REPLY_KEYS - set(value)), sorted(set(value) - _REPLY_KEYS)
        return None, {"type": "invalid_schema", "message": "; ".join(
            part for part in (f"missing keys: {', '.join(missing)}" if missing else "",
                              f"unknown keys: {', '.join(unknown)}" if unknown else "") if part)}
    parsed = {}
    for key, required in (("effective_guidance", True), ("planning_guidance", False),
                          ("generation_guidance", False), ("composition_guidance", True)):
        parsed[key], problem = _text(value[key], key, required)
        if problem:
            return None, {"type": "invalid_schema", "message": problem}
    parsed["user_instructions"], problem = _instructions(value["user_instructions"])
    if problem:
        return None, {"type": "invalid_schema", "message": problem}
    sources, problem = source_coverage(user_guidance, parsed["user_instructions"])
    if problem:
        return None, {"type": INCOMPLETE_COVERAGE, "message": problem}
    for item, source in zip(parsed["user_instructions"], sources):
        item["source"] = source
    for group, key in (("PLANNING", "planning_guidance"), ("GENERATION", "generation_guidance")):
        assigned = any(group in item["responsibilities"] for item in parsed["user_instructions"])
        if assigned and not parsed[key]:
            return None, {"type": "invalid_schema",
                          "message": f"an instruction is assigned to {group} but {key} is empty"}
        if parsed[key] and not assigned:
            return None, {"type": "invalid_schema",
                          "message": f"{key} is not empty but no user instruction is assigned to {group}"}
    overrides = value["user_overrides"]
    if not isinstance(overrides, list) or not all(isinstance(o, str) and o.strip() for o in overrides):
        return None, {"type": "invalid_schema", "message": "user_overrides must be a list of non-empty strings"}
    parsed["user_overrides"] = [o.strip() for o in overrides]
    return parsed, None


# -- the consumers' reads (the state is the only source; a state from before this contract reads as None) ----------

def guidance_record(state) -> Optional[Mapping[str, Any]]:
    record = (state or {}).get(STATE_KEY)
    return record if isinstance(record, Mapping) and isinstance(record.get("distribution"), Mapping) else None


def effective_guidance(state) -> Optional[str]:
    """The request's complete Effective SHACL Generation Guidance text, for audit."""
    record = guidance_record(state)
    return record["effective_guidance"] if record else None


def planning_guidance(state) -> Optional[str]:
    """The Planner's instructions (None: plan deterministically)."""
    record = guidance_record(state)
    return record["distribution"]["planning"] if record else None


def generation_instructions(state) -> Optional[str]:
    """The one generation block's instructions (None: every generator, the Critic and the Corrector as without
    guidance)."""
    record = guidance_record(state)
    return record["distribution"]["generation"] if record else None


class CompositionGuidance(NamedTuple):
    """What the Document Composer reads: the composition guidance text and the user's original instructions assigned
    to COMPOSITION, verbatim (empty without user guidance)."""
    text: str
    user_instructions: Tuple[str, ...] = ()


def composition_instructions(state) -> Tuple[str, ...]:
    """The user's original instructions assigned to COMPOSITION (their ``source``), in the user's order and words. Empty
    without user guidance. An instruction assigned to several groups is here once; planning-only and generation-only
    ones are not."""
    record = guidance_record(state)
    found: List[str] = []
    for item in (record or {}).get("instruction_assignments") or []:
        source = item.get("source")
        if "COMPOSITION" in (item.get("responsibilities") or []) and source and source not in found:
            found.append(source)
    return tuple(found)


def composition_input(state) -> Optional[CompositionGuidance]:
    """The Document Composer's whole input guidance, or None for a state from before this contract."""
    text = composition_guidance(state)
    return None if text is None else CompositionGuidance(text, composition_instructions(state))


def composition_guidance(state) -> Optional[str]:
    """The Document Composer's instructions: the default text without user guidance, the resolved composition group
    otherwise. None only for a state from before this contract, which is then not composed."""
    record = guidance_record(state)
    return record["distribution"]["composition"] if record else None


def guided_prompt_version(version: str, instructions: Optional[str]) -> str:
    """The prompt version a call is recorded under: the agent's own, plus the generation block when the call carried
    it."""
    return f"{version}+{GENERATION_BLOCK_VERSION.replace('/', '-')}" if instructions else version


def guided_messages(messages, instructions: Optional[str]):
    """``messages`` with the generation block appended to the system prompt, or unchanged without instructions. The
    agent's own prompt is kept verbatim: the block only adds to it, and it is the same block for every agent."""
    if not instructions:
        return messages
    from langchain_core.messages import SystemMessage
    block = GENERATION_BLOCK.format(instructions=instructions)
    messages = list(messages)
    for n, message in enumerate(messages):
        if isinstance(message, SystemMessage):
            messages[n] = SystemMessage(content=f"{message.content}\n\n{block}")
            return messages
    return [SystemMessage(content=block), *messages]


def public_record(record: Optional[Mapping[str, Any]]) -> Optional[dict]:
    """The record as plain JSON for a result's details (a deep copy)."""
    return None if record is None else copy.deepcopy(dict(record))


def canonical_payload(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1)


__all__ = ["DEFAULT_GUIDANCE_FILE", "DEFAULT_GUIDANCE_DECLARATION", "STATE_KEY", "DEFAULT", "RESOLVED",
           "RESPONSIBILITIES", "DISTRIBUTION_KEYS",
           "GENERATION_BLOCK_VERSION", "GENERATION_BLOCK", "DefaultGuidance", "GuidanceConfigurationError",
           "GuidanceResolutionFailure", "load_default_guidance", "user_guidance_of", "default_record", "resolved_record",
           "resolution_request", "parse_resolution", "guidance_record", "effective_guidance", "planning_guidance",
           "generation_instructions", "composition_guidance", "composition_instructions", "composition_input",
           "CompositionGuidance", "INCOMPLETE_COVERAGE", "source_coverage", "guided_prompt_version",
           "guided_messages", "public_record", "sha256_text", "canonical_payload"]
