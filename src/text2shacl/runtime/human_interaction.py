"""Bounded semantic clarification on the run's suspend/resume infrastructure.

A person informs; the Linker admits terms, the Selector decides targets and the Grounder interprets values and readings.
Options bind runtime-owned identifiers. Typed supplied terms/values are validated before owner application; notes decide
nothing. Declining continues automatic completion. One pending interaction, no budget reset, no state patches.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, TypedDict, get_args

import hashlib

from text2shacl.text.bounds import clip_prose
from text2shacl.understanding.linking.contracts import parse_link_id
from text2shacl.understanding.ontology_contracts import ContractViolation
from text2shacl.understanding.target_selection.selector import NO_TARGET_REASONS, target_candidates

InteractionMode = Literal["automatic", "hitl"]
INTERACTION_MODES = get_args(InteractionMode)
AUTOMATIC, HITL = INTERACTION_MODES
DEFAULT_INTERACTION_MODE = AUTOMATIC

InteractionStage = Literal["TARGET_SELECTION", "GROUNDING", "REVIEW"]
INTERACTION_STAGES = get_args(InteractionStage)
InteractionRequestType = Literal["choose_target", "clarify_term", "provide_value", "choose_interpretation",
                                 "confirm_review"]
INTERACTION_REQUEST_TYPES = get_args(InteractionRequestType)
# The three human responses: CONFIRM (``confirm``: Text2SHACL's proposal,
# only where there is one: the final review checkpoint), CORRECT (``select`` an offered alternative, or ``provide`` a
# typed answer) and I DON'T KNOW (``decline``: the decision is delegated back to Text2SHACL).
InteractionAction = Literal["select", "decline", "provide", "confirm"]
INTERACTION_ACTIONS = get_args(InteractionAction)
SELECT, DECLINE, PROVIDE, CONFIRM = INTERACTION_ACTIONS
# The kinds of admitted Review the final review checkpoint asks about (``confirm_review``): the ones a person can
# confirm or correct through the component that owns the decision.
REVIEW_CHECKPOINT_KINDS = ("TERM_MAPPING", "TARGET_SELECTION", "VALUE_ASSUMPTION", "UNREPRESENTED_MENTION")
ExecutionPhase = Literal["RUNNING", "SUSPENDED", "FINISHED"]
RUNNING, SUSPENDED, FINISHED = get_args(ExecutionPhase)
InteractionStatus = Literal["ANSWERED", "INVALIDATED"]
ANSWERED, INVALIDATED = get_args(InteractionStatus)
InteractionEvent = Literal["interaction_requested", "interaction_answered", "interaction_resumed",
                           "interaction_rejected"]
INTERACTION_EVENTS = get_args(InteractionEvent)

MAX_NOTE_LENGTH = 2000
# How many candidates make each reason a choice. Ambiguity is between several. A candidate the Target Selector did not
# take is already a decision to make: select it, or decline.
_TARGET_CHOICE_MINIMUM = {"ambiguous_focus": 2, "not_mentioned": 1}
_TEXT_LIMIT = 500
_RUN_ID = r"[A-Za-z0-9][A-Za-z0-9._:-]*"
_INTERACTION_ID = re.compile(rf"HI:({_RUN_ID}):([1-9]\d*)")
_RUN_ID_ONLY = re.compile(_RUN_ID)
_CONSTRAINT_ID = re.compile(r"C[1-9]\d*")
_OPTION_ID = re.compile(r"H[1-9]\d*")
_REQUEST_KEYS = ("interaction_id", "run_id", "constraint_id", "stage", "request_type", "reason_code", "allowed_actions",
                 "options", "evidence")
_OPTION_KEYS = ("option_id", "label", "description")
_EVIDENCE_KEYS = ("constraint_text", "detail")
# the final review checkpoint is asked over the
# composed document, and its evidence may carry what of that document the decision is about (``artifact``).
_REVIEW_EVIDENCE_KEYS = ("constraint_text", "detail", "artifact")
_ARTIFACT_KEYS = ("document_sha256", "composition", "localization", "fragments")
_ARTIFACT_FRAGMENT_KEYS = ("fragment_id", "label", "shape_iri", "localization", "format", "text", "truncated")
ARTIFACT_COMPOSITIONS = ("COMPOSED", "UNCOMPOSED")
# LOCALIZED: every fragment is read from the delivered document; NO_ARTIFACT: the decision has no anchor in it (nothing
# to show); NOT_LOCALIZED / STALE_SOURCE: the fragment could not be shown truthfully, so none is.
ARTIFACT_LOCALIZATIONS = ("LOCALIZED", "NO_ARTIFACT", "NOT_LOCALIZED", "STALE_SOURCE")
_PENDING_KEYS = ("request", "bindings")
_RESPONSE_KEYS = ("interaction_id", "action", "option_id", "note")
_REASON_DETAILS = {"ambiguous_focus": "Several linked classes could be what this constraint applies to.",
                   "not_mentioned": "No linked class was accepted as what this constraint applies to."}


class InteractionRefused(ContractViolation):
    """A request, a pending record or a response this contract refuses. ``code``: invalid_request, invalid_response,
    no_pending_interaction, interaction_not_pending (it closed already), interaction_mismatch (another one is pending),
    action_not_allowed, unknown_option, interaction_already_pending, interaction_id_reused, run_suspended (pipeline work
    asked of a run waiting for a person), stale_interaction (the run's records no longer support what was offered),
    interaction_consumed (the work of an answer to this state has already started) or interaction_mode_mismatch (a run or
    a system that is not ``hitl``)."""

    def __init__(self, code: str, where: str, message: str):
        super().__init__(where, message)
        self.code = code


class RunSuspended(Exception):
    """What ``generate`` raises for a run that stopped for a person: there is no result to return, and no caller can
    mistake this for one. ``state``: the suspended state. ``request``: what to show a person (never the bindings)."""

    def __init__(self, state: Mapping[str, Any]):
        pending = pending_interaction(state)
        if pending is None:
            raise _invalid("pending_interaction", "a suspended run has a pending interaction")
        self.state = state
        self.request: HumanInteractionRequest = copy.deepcopy(pending["request"])
        super().__init__(f"run {self.request['run_id']} is suspended on {self.request['interaction_id']}")


class InteractionOption(TypedDict):
    """One choice as a person sees it. ``option_id`` is all a response can name."""

    option_id: str
    label: str
    description: Optional[str]


class ReviewArtifactFragment(TypedDict):
    """One fragment of the delivered document, exactly as delivered (text2shacl.review.presentation)."""

    fragment_id: str
    label: str
    shape_iri: Optional[str]
    localization: str
    format: str
    text: str
    truncated: bool


class ReviewArtifact(TypedDict):
    """What of the composed document a final-checkpoint decision is about: the document's digest (the bytes it would be
    delivered as, were the run to finish now), whether it was composed, and the decision's fragments in it."""

    document_sha256: str
    composition: str
    localization: str
    fragments: List[ReviewArtifactFragment]


class InteractionEvidence(TypedDict, total=False):
    """What a person reads to decide: no prompt, no model reasoning, no configuration. ``artifact``: only at the final
    review checkpoint, the decision's part of the composed document."""

    constraint_text: str
    detail: Optional[str]
    artifact: ReviewArtifact


class HumanInteractionRequest(TypedDict):
    """What a run asks: which run and constraint, at which stage, why (``reason_code``), what may be answered."""

    interaction_id: str
    run_id: str
    constraint_id: str
    stage: InteractionStage
    request_type: InteractionRequestType
    reason_code: str
    allowed_actions: List[InteractionAction]
    options: List[InteractionOption]
    evidence: InteractionEvidence


class PendingInteraction(TypedDict):
    """The request, and what each of its options stands for (option id -> link id), which only the run reads."""

    request: HumanInteractionRequest
    bindings: Dict[str, str]


class HumanInteractionResponse(TypedDict):
    """A person's answer. ``option_id``: with ``select``, and only then. ``note``: for people."""

    interaction_id: str
    action: InteractionAction
    option_id: Optional[str]
    note: Optional[str]


class InteractionDecision(TypedDict):
    """What an accepted response means to the run: its action and the option's binding. Never carries the note."""

    interaction_id: str
    constraint_id: str
    stage: InteractionStage
    request_type: InteractionRequestType
    action: InteractionAction
    ref: Optional[str]


class InteractionRecord(TypedDict):
    """A closed interaction. INVALIDATED: what it rested on was dropped, and no answer came (no action, option or note)."""

    interaction_id: str
    constraint_id: str
    stage: InteractionStage
    request_type: InteractionRequestType
    status: InteractionStatus
    action: Optional[InteractionAction]
    option_id: Optional[str]
    ref: Optional[str]
    note: Optional[str]


def _invalid(where: str, message: str, code: str = "invalid_request") -> InteractionRefused:
    return InteractionRefused(code, where, message)


def _exact(value: Any, keys: Tuple[str, ...], where: str, code: str = "invalid_request") -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != set(keys):
        found = sorted(str(k) for k in value) if isinstance(value, Mapping) else type(value).__name__
        raise _invalid(where, f"has {found}, not exactly {list(keys)}", code)
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(where, "must be a non-empty string")
    return value


def _optional_text(value: Any, where: str) -> Optional[str]:
    return None if value is None else _text(value, where)


def interaction_id(run_id: str, sequence: int) -> str:
    """``HI:<run_id>:<n>``: the run's n-th interaction, stable and different from every other."""
    if not isinstance(run_id, str) or not _RUN_ID_ONLY.fullmatch(run_id):
        raise _invalid("run_id", f"{run_id!r} is not a run id")
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 1:
        raise _invalid("sequence", f"{sequence!r} is not a positive integer")
    return f"HI:{run_id}:{sequence}"


def validate_interaction_request(value: Any, where: str = "request") -> HumanInteractionRequest:
    """Exactly the request's fields: ids that agree, a known stage and type, allowed actions from the contract, each
    once, and options ``H<n>``, each once, offered exactly when ``select`` is allowed. Returns ``value``."""
    if not isinstance(value, Mapping) or not set(_REQUEST_KEYS) <= set(value) <= set(_REQUEST_KEYS) | {"accepts"}:
        raise _invalid(where, "unexpected request keys")
    request = value
    identity = _INTERACTION_ID.fullmatch(request["interaction_id"]) if isinstance(request["interaction_id"], str) else None
    if identity is None:
        raise _invalid(f"{where}.interaction_id", f"{request['interaction_id']!r} is not an interaction id")
    if request["run_id"] != identity.group(1):
        raise _invalid(f"{where}.run_id", f"{request['run_id']!r} is not the run of {request['interaction_id']}")
    if not isinstance(request["constraint_id"], str) or not _CONSTRAINT_ID.fullmatch(request["constraint_id"]):
        raise _invalid(f"{where}.constraint_id", f"{request['constraint_id']!r} is not a constraint id")
    if request["stage"] not in INTERACTION_STAGES:
        raise _invalid(f"{where}.stage", f"{request['stage']!r} is not one of {', '.join(INTERACTION_STAGES)}")
    if request["request_type"] not in INTERACTION_REQUEST_TYPES:
        raise _invalid(f"{where}.request_type", f"{request['request_type']!r} is not one of "
                                                f"{', '.join(INTERACTION_REQUEST_TYPES)}")
    reasons = {"choose_target": (*NO_TARGET_REASONS, "no_linked_class_term"), "clarify_term": ("MISSING_TERM",),
               "provide_value": ("MISSING_VALUE",), "choose_interpretation": ("AMBIGUOUS_INTERPRETATION",),
               "confirm_review": REVIEW_CHECKPOINT_KINDS}
    stage = {"choose_target": "TARGET_SELECTION", "confirm_review": "REVIEW"}.get(request["request_type"], "GROUNDING")
    if request["stage"] != stage:
        raise _invalid(where, "stage does not match request type")
    if request["reason_code"] not in reasons[request["request_type"]]:
        raise _invalid(f"{where}.reason_code", f"{request['reason_code']!r} is not one of {', '.join(NO_TARGET_REASONS)}")
    actions = request["allowed_actions"]
    if not isinstance(actions, list) or not actions:
        raise _invalid(f"{where}.allowed_actions", "must be a non-empty list")
    if any(action not in INTERACTION_ACTIONS for action in actions) or len(set(map(str, actions))) != len(actions):
        raise _invalid(f"{where}.allowed_actions", f"{actions!r} are not distinct actions of "
                                                   f"{', '.join(INTERACTION_ACTIONS)}")
    accepts = request.get("accepts", [])
    if not isinstance(accepts, list) or len(set(map(str, accepts))) != len(accepts) or any(
            a not in ("term", "value") for a in accepts):
        raise _invalid(where, "accepts lists term or value")
    expected = {"choose_target": ["term"], "clarify_term": ["term"], "provide_value": ["value"],
                "choose_interpretation": [],
                "confirm_review": ["value"] if request["reason_code"] == "VALUE_ASSUMPTION" else ["term"]
                }[request["request_type"]]
    if accepts and accepts != expected or (PROVIDE in actions) != bool(accepts):
        raise _invalid(where, "provide and accepts must agree with the request type")
    options = request["options"]
    if not isinstance(options, list):
        raise _invalid(f"{where}.options", "must be a list")
    seen = set()
    for n, option in enumerate(options):
        _exact(option, _OPTION_KEYS, f"{where}.options[{n}]")
        option_id = option["option_id"]
        if not isinstance(option_id, str) or not _OPTION_ID.fullmatch(option_id):
            raise _invalid(f"{where}.options[{n}].option_id", f"{option_id!r} is not an option reference (H<n>)")
        if option_id in seen:
            raise _invalid(f"{where}.options[{n}].option_id", f"{option_id} is listed twice")
        seen.add(option_id)
        _text(option["label"], f"{where}.options[{n}].label")
        _optional_text(option["description"], f"{where}.options[{n}].description")
    if (SELECT in actions) != bool(options):
        raise _invalid(f"{where}.options", "options are offered exactly when select is allowed")
    if (CONFIRM in actions) != (request["request_type"] == "confirm_review"):
        raise _invalid(f"{where}.allowed_actions", "confirm is allowed exactly at the final review checkpoint")
    evidence = request["evidence"]
    with_artifact = request["request_type"] == "confirm_review" and isinstance(evidence, Mapping) and "artifact" in evidence
    evidence = _exact(evidence, _REVIEW_EVIDENCE_KEYS if with_artifact else _EVIDENCE_KEYS, f"{where}.evidence")
    _text(evidence["constraint_text"], f"{where}.evidence.constraint_text")
    _optional_text(evidence["detail"], f"{where}.evidence.detail")
    if with_artifact:
        _review_artifact(evidence["artifact"], f"{where}.evidence.artifact")
    return value


def _review_artifact(value: Any, where: str) -> ReviewArtifact:
    artifact = _exact(value, _ARTIFACT_KEYS, where)
    digest = artifact["document_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise _invalid(f"{where}.document_sha256", "must be a sha256 hex digest")
    if artifact["composition"] not in ARTIFACT_COMPOSITIONS:
        raise _invalid(f"{where}.composition", f"must be one of {', '.join(ARTIFACT_COMPOSITIONS)}")
    if artifact["localization"] not in ARTIFACT_LOCALIZATIONS:
        raise _invalid(f"{where}.localization", f"must be one of {', '.join(ARTIFACT_LOCALIZATIONS)}")
    fragments = artifact["fragments"]
    if not isinstance(fragments, list):
        raise _invalid(f"{where}.fragments", "must be a list")
    # Only a localized decision shows fragments, and a localized one shows at least one: never an untruthful fragment.
    if (artifact["localization"] == "LOCALIZED") != bool(fragments):
        raise _invalid(f"{where}.fragments", "fragments are shown exactly when the decision is LOCALIZED")
    for n, fragment in enumerate(fragments):
        _exact(fragment, _ARTIFACT_FRAGMENT_KEYS, f"{where}.fragments[{n}]")
        _text(fragment["text"], f"{where}.fragments[{n}].text")
        if not isinstance(fragment["truncated"], bool):
            raise _invalid(f"{where}.fragments[{n}].truncated", "must be a boolean")
    return artifact


def validate_pending_interaction(value: Any, where: str = "pending_interaction") -> PendingInteraction:
    """The request, and one binding per option: a link id of a mention of this constraint or of its requirement (``R.M<k>``,
    applicability checked against the state on resume), or a typed binding. Returns ``value``."""
    pending = _exact(value, _PENDING_KEYS, where)
    request = validate_interaction_request(pending["request"], f"{where}.request")
    bindings = pending["bindings"]
    options = {option["option_id"] for option in request["options"]}
    if not isinstance(bindings, Mapping) or set(bindings) != options:
        raise _invalid(f"{where}.bindings", f"must bind exactly the options {sorted(options)}")
    for option_id, ref in bindings.items():
        if isinstance(ref, dict):
            kind = request["request_type"]
            required = {"choose_target": {"target"}, "clarify_term": {"iri"}, "confirm_review": {"iri"},
                        "choose_interpretation": {"alternative_id", "expression_sha256"}}.get(kind)
            if required is None or set(ref) != required:
                raise _invalid(where, "invalid typed option binding")
            if kind == "choose_interpretation" and (not re.fullmatch(r"I[1-4]", ref["alternative_id"])
                    or not re.fullmatch(r"[a-f0-9]{64}", ref["expression_sha256"])):
                raise _invalid(where, "invalid alternative binding")
            if kind in ("clarify_term", "confirm_review"):
                from text2shacl.understanding.ontology_contracts import _iri
                _iri(ref["iri"], where)
            continue
        if request["request_type"] != "choose_target":
            raise _invalid(where, "only legacy target options bind links")
        try:
            mention_id, _ = parse_link_id(ref, f"{where}.bindings.{option_id}")
        except ContractViolation as exc:
            raise _invalid(exc.where, str(exc)) from exc
        # By ownership: a constraint mention's link belongs to that constraint; a requirement-level mention's link
        # (R.M<k>) to the requirement, so it may stand for any constraint of it — whether it applies to this one (the
        # constraint inherits that scope) is the state's to say, when the answer is applied (``scope_link_applies``).
        if not (mention_id.startswith(f"{request['constraint_id']}.") or mention_id.startswith("R.")):
            raise _invalid(f"{where}.bindings.{option_id}", f"{ref} is not a link of {request['constraint_id']} "
                                                            f"or of its requirement")
    if len(set(map(repr, bindings.values()))) != len(bindings):
        raise _invalid(f"{where}.bindings", "two options stand for one link")
    return value


def validate_interaction_response(value: Any, where: str = "response") -> HumanInteractionResponse:
    """The response's own shape, before any state is looked at: exactly its fields, so nothing else can come in; an
    action of the contract; an option that is a reference; a note that is text. Returns ``value``."""
    if not isinstance(value, Mapping) or not set(_RESPONSE_KEYS) <= set(value) <= set(_RESPONSE_KEYS) | {"supplied"}:
        raise _invalid(where, "unexpected response keys", "invalid_response")
    response = value
    supplied = response.get("supplied")
    if response.get("action") == PROVIDE:
        if not isinstance(supplied, Mapping) or len(supplied) != 1 or not set(supplied) <= {"term", "value"}:
            raise _invalid(where, "provide needs exactly one typed supplied answer", "invalid_response")
        key = next(iter(supplied))
        part = supplied[key]
        required = {"iri", "role"} if key == "term" else {"lexical_form", "datatype"}
        if not isinstance(part, Mapping) or not required <= set(part) <= required | ({"external"} if key == "term" else set()):
            raise _invalid(where, "unexpected supplied fields", "invalid_response")
        if any(not isinstance(part[k], str) or not part[k].strip() or len(part[k]) > 1000 for k in required):
            raise _invalid(where, "supplied fields must be bounded text", "invalid_response")
        if key == "term" and (part["role"] not in ("class", "property", "individual")
                or "external" in part and type(part["external"]) is not bool):
            raise _invalid(where, "invalid term role or external flag", "invalid_response")
        if key == "value":
            from text2shacl.text.literal_forms import lexically_valid
            if part["datatype"] not in ("STRING", "INTEGER", "DECIMAL", "BOOLEAN", "DATE", "DATETIME") or not lexically_valid(
                    part["lexical_form"], part["datatype"]):
                raise _invalid(where, "invalid typed value", "invalid_response")
    elif "supplied" in response:
        raise _invalid(where, "supplied comes only with provide", "invalid_response")
    if not isinstance(response["interaction_id"], str) or not _INTERACTION_ID.fullmatch(response["interaction_id"]):
        raise _invalid(f"{where}.interaction_id", "is not an interaction id", "invalid_response")
    if not isinstance(response["action"], str) or response["action"] not in INTERACTION_ACTIONS:
        raise _invalid(f"{where}.action", f"must be one of {', '.join(INTERACTION_ACTIONS)}", "invalid_response")
    option_id = response["option_id"]
    if option_id is not None and (not isinstance(option_id, str) or not _OPTION_ID.fullmatch(option_id)):
        raise _invalid(f"{where}.option_id", "is not an option reference (H<n>)", "invalid_response")
    if (response["action"] == SELECT) != (option_id is not None):
        raise _invalid(f"{where}.option_id", "comes with select, and only with select", "invalid_response")
    note = response["note"]
    if note is not None and (not isinstance(note, str) or len(note) > MAX_NOTE_LENGTH):
        raise _invalid(f"{where}.note", f"must be text of at most {MAX_NOTE_LENGTH} characters", "invalid_response")
    return value


# -- the state's two fields: ``pending_interaction`` and ``interaction_history`` -----------------------------------------

def pending_interaction(state: Mapping[str, Any]) -> Optional[PendingInteraction]:
    """The run's pending interaction, validated; None when there is none."""
    pending = state.get("pending_interaction")
    return None if pending is None else validate_pending_interaction(pending)


def _history(state: Mapping[str, Any]) -> List[InteractionRecord]:
    return list(state.get("interaction_history") or [])


def execution_phase(state: Mapping[str, Any]) -> ExecutionPhase:
    """SUSPENDED: an interaction is pending, and there is no result yet. FINISHED: a result, whichever its status, and
    nothing pending. RUNNING: neither. A state with both is refused: it could not say whether the run has ended. So is a
    pending interaction the history says has closed."""
    pending, result = pending_interaction(state), state.get("generation_result")
    if pending is not None and result is not None:
        raise _invalid("pending_interaction", "a run with a result has nothing pending")
    if pending is not None and any(record["interaction_id"] == pending["request"]["interaction_id"]
                                   for record in _history(state)):
        raise _invalid("pending_interaction", "an interaction that closed is not pending")
    return SUSPENDED if pending is not None else FINISHED if result is not None else RUNNING


def next_interaction_sequence(state: Mapping[str, Any]) -> int:
    """The sequence of the run's next interaction: never one it has used."""
    return len(_history(state)) + (1 if state.get("pending_interaction") is not None else 0) + 1


def open_interaction(state: Mapping[str, Any], pending: Any) -> Dict[str, Any]:
    """The update suspending the run on ``pending``. Refused while another is pending, or for an id already used."""
    validate_pending_interaction(pending)
    if pending_interaction(state) is not None:
        raise _invalid("pending_interaction", "another interaction is pending", "interaction_already_pending")
    identifier = pending["request"]["interaction_id"]
    if any(record["interaction_id"] == identifier for record in _history(state)):
        raise _invalid("interaction_id", f"{identifier} was used already", "interaction_id_reused")
    return {"pending_interaction": copy.deepcopy(pending)}


def check_interaction_response(state: Mapping[str, Any], response: Any) -> InteractionDecision:
    """What ``response`` means in ``state``, or ``InteractionRefused``; reads, changes nothing. In order: its shape; an
    interaction pending, the one it answers; an action that request allows; an option that request lists."""
    validate_interaction_response(response)
    pending, identifier = pending_interaction(state), response["interaction_id"]
    closed = any(record["interaction_id"] == identifier for record in _history(state))
    if pending is None or pending["request"]["interaction_id"] != identifier:
        if closed:
            raise _invalid("response.interaction_id", f"{identifier} is no longer pending", "interaction_not_pending")
        if pending is None:
            raise _invalid("response.interaction_id", "no interaction is pending", "no_pending_interaction")
        raise _invalid("response.interaction_id", f"{identifier} is not the pending interaction", "interaction_mismatch")
    request = pending["request"]
    if response["action"] not in request["allowed_actions"]:
        raise _invalid("response.action", f"{response['action']} is not allowed here: "
                                          f"{', '.join(request['allowed_actions'])}", "action_not_allowed")
    if response["action"] == PROVIDE and next(iter(response["supplied"])) not in request.get("accepts", []):
        raise _invalid("response.supplied", "answer type not accepted here", "invalid_response")
    option_id = response["option_id"]
    if option_id is not None and option_id not in pending["bindings"]:
        raise _invalid("response.option_id", f"{option_id} is not an option of {identifier}", "unknown_option")
    return {"interaction_id": identifier, "constraint_id": request["constraint_id"], "stage": request["stage"],
            "request_type": request["request_type"], "action": response["action"],
            "ref": None if option_id is None else pending["bindings"][option_id],
            **({"supplied": copy.deepcopy(response["supplied"])} if "supplied" in response else {})}


def resolve_interaction(state: Mapping[str, Any], response: Any) -> Tuple[InteractionDecision, Dict[str, Any]]:
    """(the decision, the update closing the interaction), or ``InteractionRefused``. ``state`` is not touched, and the
    note goes to the history only: the decision is the same with any note."""
    decision = check_interaction_response(state, response)
    record: InteractionRecord = {**decision, "status": ANSWERED, "option_id": response["option_id"],
                                 "note": response["note"]}
    return decision, {"pending_interaction": None, "interaction_history": copy.deepcopy(_history(state)) + [record]}


def invalidate_interactions(state: Mapping[str, Any], constraint_ids: Iterable[str]) -> Dict[str, Any]:
    """The update closing the pending interaction when it is about one of ``constraint_ids`` (their records are being
    dropped), so that no answer can reach it; empty otherwise."""
    pending = pending_interaction(state)
    if pending is None or pending["request"]["constraint_id"] not in set(constraint_ids):
        return {}
    request = pending["request"]
    record: InteractionRecord = {"interaction_id": request["interaction_id"], "constraint_id": request["constraint_id"],
                                 "stage": request["stage"], "request_type": request["request_type"],
                                 "status": INVALIDATED, "action": None, "option_id": None, "ref": None, "note": None}
    return {"pending_interaction": None, "interaction_history": copy.deepcopy(_history(state)) + [record]}


def interaction_trace_event(event: str, request: Optional[Mapping[str, Any]], *, action: Optional[str] = None,
                            option_id: Optional[str] = None, code: Optional[str] = None) -> Dict[str, Any]:
    """What a trace keeps of an interaction, as one event of the run's trace: ids, stage, type, reason, action and refusal
    code; asking, also which actions and option ids were offered; answered, the option. No labels, no evidence, no note.
    ``request``: the run's own, never a response's words (None: the run asks nothing). Pass ``action`` and ``option_id``
    from a checked response only; an action outside the contract is left out all the same."""
    if event not in INTERACTION_EVENTS:
        raise _invalid("event", f"{event!r} is not one of {', '.join(INTERACTION_EVENTS)}")
    request = request or {}
    offered = {"allowed_actions": list(request["allowed_actions"]),
               "option_ids": [option["option_id"] for option in request["options"]]} \
        if event == "interaction_requested" else {}
    chosen = {"option_id": option_id} if event == "interaction_answered" else {}
    return {"event": event, **{key: request.get(key) for key in ("interaction_id", "constraint_id", "stage", "request_type",
                                                                 "reason_code")},
            **offered, **chosen, "action": action if action in INTERACTION_ACTIONS else None, "code": code}


# -- the one point that can ask today -------------------------------------------------------------------------------------

def target_choice_interaction(run_id: str, sequence: int, constraint: Mapping[str, Any],
                              linking_result: Mapping[str, Any],
                              selection: Mapping[str, Any],
                              scope_links: Sequence[Mapping[str, Any]] = ()) -> Optional[PendingInteraction]:
    """``linking_result``: the constraint's ``ontology_linking_results`` record. ``selection``: its
    ``ontology_target_selections`` record. ``scope_links``: the constraint's inherited scope links in force
    (``ontology_scope_links.scope_links``).

    The interaction for a textual target left undecided among the Target Selector's own candidates, or None when
    there is no such choice: a target was selected or configured, or there are too few candidates for the reason
    (``_TARGET_CHOICE_MINIMUM``). The options are exactly the Selector's offered ``target_candidates`` — the
    constraint's linked classes and an offered scope class (bound to its ``L:R.M<k>#n``; an excluded one is never
    offered) —, so the population stays the one the Target Selector closed. Pure: it does not say whether a run
    asks, which is the mode's and the orchestrator's."""
    decided = selection["selection"]
    candidates = target_candidates(linking_result, scope_text=constraint["text"],
                                   inherited_scope=constraint.get("inherited_scope"), scope_links=scope_links)
    if decided["target"] is not None or decided["none_reason"] not in NO_TARGET_REASONS \
            or len(candidates) < _TARGET_CHOICE_MINIMUM[decided["none_reason"]]:
        return None
    options, bindings = [], {}
    for n, candidate in enumerate(candidates, 1):
        option_id = f"H{n}"
        options.append({"option_id": option_id, "label": target_choice_label(candidate.text, candidate.uri),
                        "description": ", ".join(candidate.entity_types)})
        bindings[option_id] = candidate.link_id
    reason = decided["none_reason"]
    return validate_pending_interaction({"request": {
        "interaction_id": interaction_id(run_id, sequence), "run_id": run_id, "constraint_id": constraint["constraint_id"],
        "stage": "TARGET_SELECTION", "request_type": "choose_target", "reason_code": reason,
        "allowed_actions": [SELECT, DECLINE], "options": options,
        "evidence": {"constraint_text": constraint["text"], "detail": _REASON_DETAILS[reason]}}, "bindings": bindings})


def _iri_text(iri) -> str:
    """An IRI in full, between angle brackets: two properties sharing a local name stay two."""
    return f"<{iri}>"


def _path(path) -> str:
    steps = (path or {}).get("steps") or []
    return "/".join(("^" if step.get("inverse") else "") + _iri_text(step.get("property_iri")) for step in steps) or "the focus"


def _value(value) -> str:
    if not isinstance(value, dict):
        return "?"
    if "iri" in value:
        return _iri_text(value["iri"])
    return f'"{value.get("lexical_form")}" ({value.get("datatype")})'


def describe_expression(node) -> str:
    """A Semantic IR expression in code's own words: its kind, paths (local names; ``^`` walks a property backwards),
    operators and values. Deterministic; no model prose."""
    if not isinstance(node, dict):
        return "?"
    kind, path = node.get("kind"), _path(node.get("path"))
    if kind == "CARDINALITY":
        low, high = node.get("min_count"), node.get("max_count")
        bound = (f"exactly {low}" if low is not None and low == high else
                 " and ".join(part for part in ((f"at least {low}" if low is not None else ""),
                                                (f"at most {high}" if high is not None else "")) if part))
        return f"CARDINALITY: {bound} value(s) of {path}"
    if kind == "VALUE_TYPE":
        what = _iri_text(node.get("class_iri")) if node.get("value_kind") == "CLASS" else f"datatype {node.get('datatype')}"
        return f"VALUE_TYPE: every value of {path} is {what}"
    if kind == "VALUE_IN":
        return f"VALUE_IN: every value of {path} is one of " + ", ".join(_value(v) for v in node.get("values") or [])
    if kind == "REQUIRED_VALUE":
        return f"REQUIRED_VALUE: {path} includes {_value(node.get('value'))}"
    if kind == "COMPARISON":
        right = _value(node["right_literal"]) if "right_literal" in node else _path(node.get("right_path"))
        return f"COMPARISON: every value of {path} {node.get('operator')} {right}"
    if kind == "STRING_FORM":
        parts = [f"pattern {node['pattern']}" if "pattern" in node else "",
                 f"length >= {node['min_length']}" if "min_length" in node else "",
                 f"length <= {node['max_length']}" if "max_length" in node else ""]
        return f"STRING_FORM: every value of {path} has " + ", ".join(p for p in parts if p)
    if kind == "LOGICAL":
        return f"{node.get('operator')}(" + "; ".join(describe_expression(o) for o in node.get("operands") or []) + ")"
    if kind == "IF_THEN":
        return f"IF ({describe_expression(node.get('condition'))}) THEN ({describe_expression(node.get('consequence'))})"
    if kind == "COMPLEX_CONDITION":
        terms = [*(node.get("mentioned_properties") or []), *(node.get("mentioned_entities") or [])]
        return "COMPLEX_CONDITION over " + (", ".join(_iri_text(t) for t in terms) or "no listed term")
    return str(kind)


def target_choice_label(text, uri) -> str:
    """An option label "text (IRI)" within _TEXT_LIMIT characters: the IRI — what tells two options apart —
    always whole, the text cut visibly (an ellipsis) when the whole label would not fit."""
    suffix = f" ({uri})"
    if len(suffix) + 16 <= _TEXT_LIMIT:
        return clip_prose(str(text), _TEXT_LIMIT - len(suffix)) + suffix
    # An IRI too long to show whole: cut visibly, and a digest of the whole IRI keeps the option distinct.
    digest = f" [{hashlib.sha256(str(uri).encode('utf-8')).hexdigest()[:12]}]"
    return clip_prose(f"{text} ({uri})", _TEXT_LIMIT - len(digest)) + digest


def semantic_gap_interaction(run_id, sequence, constraint, gap, candidates=()):
    """Build a typed question. The response never supplies or changes these option bindings."""
    kind = gap["kind"]
    request_type = {"MISSING_TERM": "clarify_term", "MISSING_VALUE": "provide_value",
                    "AMBIGUOUS_INTERPRETATION": "choose_interpretation"}[kind]
    options, bindings = [], {}
    for n, candidate in enumerate(gap.get("alternatives", []) if kind == "AMBIGUOUS_INTERPRETATION" else candidates, 1):
        oid = f"H{n}"
        description = None
        if kind == "AMBIGUOUS_INTERPRETATION":
            # What a person selects is code's description of the bound expression; the model's summary is only wording.
            label = describe_expression(candidate["expression"])
            summary = candidate.get("summary")
            description = clip_prose(f"Model wording: {summary}", _TEXT_LIMIT) \
                if isinstance(summary, str) and summary.strip() else None
            binding = {k: candidate[k] for k in ("alternative_id", "expression_sha256")}
        else:
            label, binding = target_choice_label(candidate["label"], candidate["uri"]), {"iri": candidate["uri"]}
        if kind == "AMBIGUOUS_INTERPRETATION" and len(label) > 500:  # cut, but never into two alike options
            label = f'{label[:480]}… [{candidate["expression_sha256"][:12]}]'
        options.append({"option_id": oid, "label": label[:500], "description": description})
        bindings[oid] = binding
    labels = [option["label"] for option in options]
    if kind == "AMBIGUOUS_INTERPRETATION" and len(set(labels)) != len(labels):  # distinct bindings, alike labels
        for option, candidate in zip(options, gap.get("alternatives", [])):
            option["label"] = f'{option["label"][:480]} [{candidate["expression_sha256"][:12]}]'
    actions = ([SELECT] if options else []) + [DECLINE]
    accepts = ["term"] if kind == "MISSING_TERM" else ["value"] if kind == "MISSING_VALUE" else []
    request = {"interaction_id": interaction_id(run_id, sequence), "run_id": run_id,
               "constraint_id": constraint["constraint_id"], "stage": "GROUNDING", "request_type": request_type,
               "reason_code": kind, "allowed_actions": actions + ([PROVIDE] if accepts else []), "options": options,
               "evidence": {"constraint_text": constraint["text"], "detail": gap.get("detail")}}
    if accepts:
        request["accepts"] = accepts
    return validate_pending_interaction({"request": request, "bindings": bindings})


def _named(term: Mapping[str, Any]) -> str:
    return target_choice_label(term.get("label") or term["iri"], term["iri"]) if term.get("label") else f"<{term['iri']}>"


def review_question(kind: str, params: Mapping[str, Any]) -> str:
    """The final review checkpoint's question, written by code from the Review's validated params only (never model
    text): what Text2SHACL decided, and what a person may answer."""
    tail = " Confirm it, correct it, or answer that you do not know (Text2SHACL then keeps its best-supported decision)."
    if kind == "TERM_MAPPING":
        mention = (params.get("mention") or {}).get("text")
        written = f' for "{mention}"' if mention else f" as the {params.get('role', 'term')} the shape checks"
        return clip_prose(f"Text2SHACL used {_named(params['selected_term'])}{written}.{tail}", _TEXT_LIMIT)
    if kind == "TARGET_SELECTION":
        return clip_prose(f"The shape applies to {params['target']['kind'].lower()} {_named(params['target'])}.{tail}",
                          _TEXT_LIMIT)
    if kind == "VALUE_ASSUMPTION":
        value = params["value"]
        return clip_prose(f"Text2SHACL assumed the value {value['lexical_form']} ({value['datatype']}), which the constraint "
                          f"does not write.{tail}", _TEXT_LIMIT)
    mention = (params.get("mention") or {}).get("text") or "part of the requirement"
    return clip_prose(f'The shape does not enforce "{mention}". Confirm that it may be left out, give the term it '
                      f"means, or answer that you do not know (it then stays for review).", _TEXT_LIMIT)


def review_checkpoint_interaction(run_id: str, sequence: int, constraint: Mapping[str, Any],
                                  decision: Mapping[str, Any], artifact: Optional[Mapping[str, Any]] = None
                                  ) -> PendingInteraction:
    """The final review checkpoint's question about one admitted Review the uncertainty policy left a REVIEW
    (``decision``: its policy record): CONFIRM Text2SHACL's decision, CORRECT it (an offered alternative term, or a typed
    term or value), or I DON'T KNOW (decline). Options bind only the alternatives the record lists. ``artifact``: the
    decision's part of the composed document (``ReviewArtifact``), when the question is asked over one."""
    kind, params = decision["kind"], decision["proposed"]
    if kind not in REVIEW_CHECKPOINT_KINDS:
        raise _invalid("decision.kind", f"{kind} is not asked at the review checkpoint")
    options, bindings = [], {}
    if kind == "TERM_MAPPING":
        for n, term in enumerate(params.get("alternatives") or (), 1):
            options.append({"option_id": f"H{n}", "label": target_choice_label(term.get("label") or term["iri"],
                                                                               term["iri"]), "description": None})
            bindings[f"H{n}"] = {"iri": term["iri"]}
    accepts = ["value"] if kind == "VALUE_ASSUMPTION" else ["term"]
    request = {"interaction_id": interaction_id(run_id, sequence), "run_id": run_id,
               "constraint_id": constraint["constraint_id"], "stage": "REVIEW", "request_type": "confirm_review",
               "reason_code": kind, "allowed_actions": [CONFIRM, *([SELECT] if options else []), PROVIDE, DECLINE],
               "options": options, "accepts": accepts,
               "evidence": {"constraint_text": constraint["text"], "detail": review_question(kind, params),
                            **({"artifact": copy.deepcopy(dict(artifact))} if artifact is not None else {})}}
    return validate_pending_interaction({"request": request, "bindings": bindings})
