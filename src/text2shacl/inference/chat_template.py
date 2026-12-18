"""Chat template compatibility profiles: how one agent's messages are shaped for its model's chat template.

The agents build their prompts with several consecutive system messages (one per instruction component), then
user messages and, after a correction, a consultation or a format retry, more messages. Some chat templates accept
only one system message, at the beginning (Qwen3.5-122B-A10B on Databricks AI Gateway: "System message must be at
the beginning"). ``inference.chat_template_profile`` (global, and per agent under ``inference.agents.<role>``) says
how the messages are submitted:

* ``multi_system``: exactly as built — no transformation (the behaviour before profiles existed);
* ``single_system``: the system messages at the start of the conversation are merged into one, their texts joined by
  ``SYSTEM_SEPARATOR`` in their order, unaltered; every other message is kept as it is. A system message after any
  other message is refused before the provider is contacted (never moved, never turned into a user message);
* ``auto`` (the default): the profile the registry below gives the agent's effective backend and model — the
  explicit profile first, then an exact model id, then a model family, else ``multi_system``.

One implementation serves both chat backends (Databricks and Hugging Face) and every inference path of their chat
runnables (``invoke``, and ``stream`` / ``batch`` through it); embeddings are never affected. Neutral ground: this
module imports no provider.

Adding a model: one line in ``_EXACT`` (a normalized id), or one ``FamilyRule`` in ``_FAMILIES`` (an anchored regular
expression over the normalized id, never a substring search), for the backend whose template was verified.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from text2shacl.inference.model_ids import normalize_databricks_model_id
from text2shacl.inference.policy import ProviderError

AUTO = "auto"
MULTI_SYSTEM = "multi_system"
SINGLE_SYSTEM = "single_system"
# The concrete profiles, and what a configuration may name (``auto`` resolves to a concrete one).
PROFILES = (MULTI_SYSTEM, SINGLE_SYSTEM)
CHAT_TEMPLATE_PROFILES = (AUTO, *PROFILES)
DEFAULT_CHAT_TEMPLATE_PROFILE = AUTO
# The fallback of ``auto`` for a model the registry does not know: the messages as built.
FALLBACK_PROFILE = MULTI_SYSTEM
SYSTEM_SEPARATOR = "\n\n"
BACKENDS = ("databricks", "hugging_face")

# How an effective profile was chosen (recorded with it).
SOURCE_EXPLICIT, SOURCE_EXACT, SOURCE_FAMILY, SOURCE_DEFAULT = "explicit", "exact", "family", "default"


class ChatTemplateCompatibilityError(ProviderError):
    """A request whose message structure the model's chat template does not accept: refused here before any
    provider call (``single_system`` and a system message after another message), or recognized in the provider's
    reply. Deterministic, so never transient: no provider retry is spent on it, and the profile is never changed
    automatically. ``status``: the provider's HTTP status, None when refused locally; ``body``: the provider's own
    text, kept whole (scrubbed of credentials like any provider error body, ``text2shacl.runtime.log``);
    ``chat_template_profile``: the request's profile record."""

    def __init__(self, message: str, *, status: Optional[int] = None, body: Optional[str] = None,
                 chat_template_profile: Optional[Mapping[str, Any]] = None):
        super().__init__(message, transient=False, status=status)
        self.body = body
        self.chat_template_profile = dict(chat_template_profile) if chat_template_profile is not None else None


# -- registry ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FamilyRule:
    """A model family on one backend: ``pattern`` must match the whole normalized (lower-case) model id."""

    backend: str
    name: str
    pattern: str
    profile: str

    def matches(self, normalized_id: str) -> bool:
        return re.fullmatch(self.pattern, normalized_id) is not None


@dataclass(frozen=True)
class Registry:
    """Verified profiles: ``exact`` maps (backend, normalized model id) to a profile; ``families`` are tried after
    it. A model in neither resolves to ``FALLBACK_PROFILE``."""

    exact: Mapping[Tuple[str, str], str] = field(default_factory=dict)
    families: Tuple[FamilyRule, ...] = ()


# Databricks AI Gateway, as verified (2026-12-11): Qwen3.5-122B-A10B's template refuses a second system message
# (HTTP 400 "System message must be at the beginning"); GPT-OSS and Llama 3.3 70B accept the messages as built (the
# verified evaluation campaign runs). Not every Qwen model is assumed to need single_system. Hugging Face: both
# profiles are supported, but no automatic entry is registered until one is verified.
_EXACT: Dict[Tuple[str, str], str] = {
    ("databricks", "system.ai.qwen35-122b-a10b"): SINGLE_SYSTEM,
    ("databricks", "system.ai.meta-llama-3-3-70b-instruct"): MULTI_SYSTEM,
}
_FAMILIES: Tuple[FamilyRule, ...] = (
    FamilyRule("databricks", "gpt-oss", r"system\.ai\.gpt-oss-[0-9]+b", MULTI_SYSTEM),
)
DEFAULT_REGISTRY = Registry(exact=_EXACT, families=_FAMILIES)


def normalized_model_id(backend: str, model: str) -> str:
    """The id the registry matches: the backend's own normalization (Databricks aliases ``qwen35-122b-a10b``,
    ``databricks-qwen35-122b-a10b`` and ``system.ai.qwen35-122b-a10b`` are one model), lower-cased."""
    model = str(model or "").strip()
    if backend == "databricks":
        model = normalize_databricks_model_id(model)
    return model.lower()


def check_profile(value: Any, *, allow_auto: bool = True) -> str:
    allowed = CHAT_TEMPLATE_PROFILES if allow_auto else PROFILES
    if value not in allowed:
        raise ValueError(f"unknown chat_template_profile {value!r}; expected one of {', '.join(allowed)}")
    return value


@dataclass(frozen=True)
class ChatTemplateSelection:
    """One model's profile: what was configured, what applies (``effective``, never ``auto``) and why
    (``source``: explicit / exact / family / default; ``match``: the registry entry, if any)."""

    configured: str
    effective: str
    source: str
    backend: str
    model: str
    match: Optional[str] = None

    def record(self) -> Dict[str, Any]:
        return {"configured": self.configured, "effective": self.effective, "source": self.source,
                **({"match": self.match} if self.match else {})}

    def apply(self, messages: Sequence[Mapping[str, Any]]) -> Tuple[List[Mapping[str, Any]], Dict[str, Any]]:
        """``(submitted, record)``: the messages to submit, and the request's profile record — this selection, whether
        they were transformed, both counts and, only when transformed, the submitted messages (what the provider
        received, for a FULL trace). Raises ``ChatTemplateCompatibilityError`` for a structure the profile refuses."""
        record = {**self.record(), "original_message_count": len(messages)}
        try:
            submitted = adapt_messages(messages, self.effective)
        except ChatTemplateCompatibilityError as exc:
            exc.chat_template_profile = {**record, "transformed": False, "submitted_message_count": 0}
            raise
        transformed = submitted is not messages
        record.update(transformed=transformed, submitted_message_count=len(submitted))
        if transformed:  # what the provider received; not repeated when it is the conversation itself
            record["submitted_messages"] = [dict(m) for m in submitted]
        return list(submitted), record


def resolve_chat_template_profile(configured: str, backend: str, model: str, *,
                                  registry: Registry = DEFAULT_REGISTRY) -> ChatTemplateSelection:
    """The effective profile of a model: the explicit one, else (``auto``) its exact id, else its family, else
    ``FALLBACK_PROFILE``. Deterministic: two families matching one id with different profiles is a registry error."""
    check_profile(configured)
    if configured != AUTO:
        return ChatTemplateSelection(configured, configured, SOURCE_EXPLICIT, backend, model)
    normalized = normalized_model_id(backend, model)
    exact = registry.exact.get((backend, normalized))
    if exact is not None:
        return ChatTemplateSelection(configured, check_profile(exact, allow_auto=False), SOURCE_EXACT, backend,
                                     model, normalized)
    matched = [rule for rule in registry.families if rule.backend == backend and rule.matches(normalized)]
    if len({rule.profile for rule in matched}) > 1:
        raise ValueError(f"ambiguous chat template registry: {normalized!r} on {backend} matches the families "
                         f"{', '.join(rule.name for rule in matched)} with different profiles")
    if matched:
        return ChatTemplateSelection(configured, check_profile(matched[0].profile, allow_auto=False), SOURCE_FAMILY,
                                     backend, model, matched[0].name)
    return ChatTemplateSelection(configured, FALLBACK_PROFILE, SOURCE_DEFAULT, backend, model)


def effective_chat_template_profile(configured: str, backend: str, model: str) -> str:
    return resolve_chat_template_profile(configured, backend, model).effective


# -- adaptation -------------------------------------------------------------------------------------------------

def _role(message: Mapping[str, Any]) -> Any:
    return message.get("role")


def adapt_messages(messages: Sequence[Mapping[str, Any]], profile: str) -> Sequence[Mapping[str, Any]]:
    """The role/content messages to submit under ``profile``. Returns ``messages`` itself when nothing changes
    (``multi_system``, no system message, a single leading one), else a new list; the input is never modified.
    ``single_system``: the leading run of system messages becomes one (``SYSTEM_SEPARATOR``-joined text, order kept);
    a system message after any other message, or a leading one whose content is not text (or that carries more than
    role and content), raises ``ChatTemplateCompatibilityError`` rather than being converted silently."""
    check_profile(profile, allow_auto=False)
    if profile == MULTI_SYSTEM:
        return messages
    leading = 0
    while leading < len(messages) and _role(messages[leading]) == "system":
        leading += 1
    for position in range(leading, len(messages)):
        if _role(messages[position]) == "system":
            previous = _role(messages[position - 1])
            raise ChatTemplateCompatibilityError(
                f"chat_template_profile single_system: message {position + 1} of {len(messages)} is a system message "
                f"after a {previous!r} message; single_system merges only the system messages at the beginning and "
                f"never moves or rewrites a later one. The request was not sent.")
    if leading < 2:
        return messages
    texts = []
    for position in range(leading):
        message = messages[position]
        content = message.get("content")
        if not isinstance(content, str) or set(message) - {"role", "content"}:
            raise ChatTemplateCompatibilityError(
                f"chat_template_profile single_system: system message {position + 1} cannot be merged without loss "
                f"(content of type {type(content).__name__}"
                f"{', fields ' + ', '.join(sorted(map(str, set(message) - {'role', 'content'}))) if set(message) - {'role', 'content'} else ''}"
                f"). The request was not sent.")
        texts.append(content)
    return [{"role": "system", "content": SYSTEM_SEPARATOR.join(texts)}, *messages[leading:]]


# -- provider diagnosis -----------------------------------------------------------------------------------------

# A chat-template rendering failure, as a provider reports it (Databricks AI Gateway / vLLM: "Failed to render the
# request with the model's chat template"; a Jinja template's raise_exception). Only these are diagnosed: any other
# 400 stays the provider error it is.
_TEMPLATE_FAILURE = re.compile(r"chat[ _-]?template", re.IGNORECASE)
_SYSTEM_POSITION = re.compile(
    r"system message[s]? (?:must|should|can only) (?:be )?(?:at the beginning|first|the first)"
    r"|only one system message|multiple system messages|system messages? (?:is|are) not supported (?:here|at this position)",
    re.IGNORECASE)
_TEMPLATE_STATUSES = (400, 422)


def describe_incompatibility(selection: ChatTemplateSelection, provider_message: str) -> str:
    """The diagnosis of a template failure, with the profile to configure when the provider names its cause."""
    where = f"{selection.backend} model {selection.model!r}"
    profile = (f"chat_template_profile: effective {selection.effective} (configured {selection.configured}, "
               f"{selection.source})")
    if _SYSTEM_POSITION.search(provider_message) and selection.effective == MULTI_SYSTEM:
        advice = ("The model does not support multiple system messages, or a system message after the first: "
                  "configure chat_template_profile: single_system for this model (globally or for the agent), or "
                  "register it in text2shacl.inference.chat_template once verified.")
    elif _SYSTEM_POSITION.search(provider_message):
        advice = ("The model refuses the system message structure even with single_system: inspect the provider "
                  "message and the request's messages (FULL trace).")
    else:
        advice = ("The model's chat template refused the request's message structure: inspect the provider message "
                  "and the request's messages (FULL trace) before choosing a chat_template_profile.")
    return f"Chat template incompatibility on {where} ({profile}): {advice} Provider: {provider_message}"


def diagnose_provider_error(status: Optional[int], body: str, selection: ChatTemplateSelection,
                            record: Optional[Mapping[str, Any]] = None) -> Optional[ChatTemplateCompatibilityError]:
    """A ``ChatTemplateCompatibilityError`` for a provider reply that reliably reports a chat template failure (HTTP
    400/422 naming the chat template), else None."""
    text = str(body or "")
    if status not in _TEMPLATE_STATUSES or not _TEMPLATE_FAILURE.search(text):
        return None
    return ChatTemplateCompatibilityError(describe_incompatibility(selection, text), status=status, body=text,
                                          chat_template_profile=record)


def diagnose_template_exception(exc: BaseException, selection: ChatTemplateSelection,
                                record: Optional[Mapping[str, Any]] = None
                                ) -> Optional[ChatTemplateCompatibilityError]:
    """The same diagnosis for a local chat template (Hugging Face ``apply_chat_template``): only a template error
    that names the system message position is recognized; anything else is not a diagnosed incompatibility."""
    text = f"{type(exc).__name__}: {exc}"
    if not _SYSTEM_POSITION.search(str(exc)):
        return None
    return ChatTemplateCompatibilityError(describe_incompatibility(selection, text), body=text,
                                          chat_template_profile=record)


def attach_record(exc: BaseException, record: Mapping[str, Any]) -> None:
    """The request's profile record on an exception raised while it was submitted (for the trace); best effort."""
    if getattr(exc, "chat_template_profile", None) is None:
        try:
            exc.chat_template_profile = dict(record)
        except Exception:  # noqa: BLE001 - an exception that takes no attribute is reported without it
            pass


def summary(record: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """A profile record without the submitted messages (what a SUMMARY trace may hold)."""
    if not isinstance(record, Mapping):
        return None
    return {key: value for key, value in record.items() if key != "submitted_messages"}
