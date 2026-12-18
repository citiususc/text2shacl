"""Request-scoped, secret-safe logging and credential redaction helpers."""

from __future__ import annotations

import copyreg
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterable, Iterator, List, Mapping, Optional


SECRET_FIELD_NAMES = {
    "api_key",
    "authorization",
    "databricks_token",
    "hf_token",
    "huggingface_token",
    "password",
    "secret",
    "token",
}


def collect_secrets(value: Any) -> list[str]:
    """Collect request secret values without retaining their field locations."""
    result: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).strip().lower() in SECRET_FIELD_NAMES:
                secret = str(child or "")
                if secret:
                    result.append(secret)
            else:
                result.extend(collect_secrets(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            result.extend(collect_secrets(child))
    return result


def redact_text(value: Any, secrets: Iterable[str] = ()) -> str:
    """Redact supplied secrets and common bearer-token forms from text."""
    text = str(value or "")
    for secret in sorted({item for item in secrets if item}, key=len, reverse=True):
        text = text.replace(secret, "[redacted]")
    text = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+",
        r"\1[redacted]",
        text,
    )
    text = re.sub(
        r"(?i)((?:api[_-]?key|token|password|secret)\s*[:=]\s*)[^\s,;]+",
        r"\1[redacted]",
        text,
    )
    return text


def redact_value(
    value: Any,
    secrets: Iterable[str],
    *,
    redact_secret_fields: bool = True,
) -> Any:
    """Redact runtime secret fields while allowing schema descriptions to retain their names."""
    if isinstance(value, Mapping):
        return {
            str(key): (
                "[redacted]"
                if redact_secret_fields and str(key).strip().lower() in SECRET_FIELD_NAMES
                else redact_value(
                    child,
                    secrets,
                    redact_secret_fields=redact_secret_fields,
                )
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [
            redact_value(child, secrets, redact_secret_fields=redact_secret_fields)
            for child in value
        ]
    if isinstance(value, str):
        return redact_text(value, secrets)
    return value



# Credentials this process has used (provider tokens): no text it emits carries them. The
# logger redacts them on every line, and ``scrub_exception`` removes them from a provider's exception where it is
# raised, before its text reaches a log, a persisted record or HTTP. Values shorter than MIN_CREDENTIAL_LENGTH are not
# credentials: an ordinary word is never redacted.
MIN_CREDENTIAL_LENGTH = 8
_CREDENTIALS: set = set()
_CREDENTIALS_LOCK = threading.Lock()


def register_credential(value: Any) -> None:
    """Remember a credential the process uses, from the moment it reads it."""
    text = str(value or "").strip()
    if len(text) >= MIN_CREDENTIAL_LENGTH:
        with _CREDENTIALS_LOCK:
            _CREDENTIALS.add(text)


def known_credentials() -> tuple:
    with _CREDENTIALS_LOCK:
        return tuple(_CREDENTIALS)


def _scrub(value: Any, credentials: tuple) -> Any:
    if isinstance(value, str):
        for credential in sorted(credentials, key=len, reverse=True):
            value = value.replace(credential, "[redacted]")
        return value
    if isinstance(value, Mapping):
        return {key: _scrub(child, credentials) for key, child in value.items()}
    if isinstance(value, list):
        return [_scrub(child, credentials) for child in value]
    if isinstance(value, tuple):
        return tuple(_scrub(child, credentials) for child in value)
    return value


# The attributes besides ``args`` an exception's text comes from: SDK errors keep ``message``/``body``; an OSError
# formats ``strerror`` and ``filename``/``filename2``, which setting its ``args`` does not change.
_EXCEPTION_TEXT = ("message", "body", "strerror", "filename", "filename2")


class CredentialWithheldError(RuntimeError):
    """What a provider boundary raises in place of an error whose text shows a credential and cannot be made safe
    (its class forbids the redacting subclass): the original's type name, nothing of its text."""


_REDACTING: dict = {}
_REDACTING_LOCK = threading.Lock()


def _restore_redacting(cls: type, build: Any, arguments: tuple) -> BaseException:
    """Unpickle an instance of ``_redacting_class(cls)``: built as ``cls`` pickles itself, then redacting again
    (a class's own pickling is honoured). Pickle then applies the state, as it would. What
    the reduction builds is made redacting whatever its type (a switch that fails makes the unpickling fail)."""
    restored = build(*arguments)
    if not getattr(type(restored), "_text2shacl_redacting", False):
        restored.__class__ = _redacting_class(type(restored))
    return restored


def _redacting_class(cls: type) -> type:
    """A subclass of ``cls`` with the same name, module and qualname whose ``str``/``repr`` are redacted: for an
    exception that formats its text itself (its own ``__str__`` over another attribute, a read-only property),
    which no attribute assignment can clean. ``isinstance`` and the name are kept; ``type(e) is cls`` is
    not. It pickles as ``cls`` does, to a redacting instance again (the pickled bytes hold what the instance holds:
    only renderings are redacted). Creating it may fail (a class that forbids subclasses): that raises here, and the
    caller withholds the error instead."""
    with _REDACTING_LOCK:
        if cls not in _REDACTING:
            # Plain characters, never a str subclass's own replace.
            def redacted_str(self):
                return _scrub(str.__str__(cls.__str__(self)), known_credentials())

            def redacted_repr(self):
                return _scrub(str.__str__(cls.__repr__(self)), known_credentials())

            def reduce_ex(self, protocol):
                # How the class pickles itself: a reducer registered with copyreg for it (pickle and copy look one
                # up by exact type, so they never find it for this subclass), else its own __reduce_ex__.
                reducer = copyreg.dispatch_table.get(cls)
                value = reducer(self) if reducer is not None else cls.__reduce_ex__(self, protocol)
                if isinstance(value, str):  # a global's name: pickled by reference, nothing to rebuild
                    return value
                # The reduction may name this subclass, which is not a global: as the builder or as a direct
                # argument (copyreg.__newobj__, or a builder that receives the class) it names the class instead.
                build = cls if value[0] is redacting else value[0]
                arguments = tuple(cls if argument is redacting else argument for argument in value[1])
                return (_restore_redacting, (cls, build, arguments)) + tuple(value[2:])
            redacting = type(cls.__name__, (cls,), {
                "__module__": cls.__module__, "__qualname__": cls.__qualname__, "__slots__": (),
                "__str__": redacted_str, "__repr__": redacted_repr, "__reduce_ex__": reduce_ex,
                "_text2shacl_redacting": True})
            _REDACTING[cls] = redacting
        return _REDACTING[cls]


_PLAIN = (str, int, float, bool, bytes, type(None))


def _renders_unstably(exc: BaseException) -> bool:
    """Whether ``exc``'s text is computed by code other than the interpreter's own rendering of plain values, so that
    a verdict on some renderings says nothing of the next one: a class of its MRO
    outside ``builtins`` defines ``__str__`` or ``__repr__``, or an argument or text attribute the native rendering
    formats is not a plain value (an object renders through its own ``__str__``/``__repr__``)."""
    for klass in type(exc).__mro__:
        if klass.__module__ != "builtins" and ("__str__" in vars(klass) or "__repr__" in vars(klass)):
            return True
    values = list(exc.args) + [getattr(exc, name, None) for name in ("strerror", "filename", "filename2")]
    return any(type(value) not in _PLAIN for value in values)


def _shows(exc: BaseException, credentials: tuple) -> bool:
    """Whether ``str(exc)`` or ``repr(exc)`` shows a credential: each rendering on its own (one that cannot be
    rendered shows nothing)."""
    for render in (str, repr):
        try:
            # The plain characters, never the rendering's own ``__contains__`` (a str subclass can deny a credential
            # it shows).
            text = str.__str__(render(exc))
        except Exception:  # noqa: BLE001
            continue
        if any(credential in text for credential in credentials):
            return True
    return False


def _notes_show(exc: BaseException, credentials: tuple) -> bool:
    """Whether the notes a traceback prints for ``exc`` show a credential — or, when ``__notes__`` cannot be read, the
    text of the error a traceback reports in their place."""
    try:
        notes = getattr(exc, "__notes__", None)
    except Exception as error:  # noqa: BLE001 - a traceback prints this error instead of the notes
        return _shows(error, credentials)
    if notes is None:
        return False
    # Only a plain list or tuple of plain str notes can be judged as a traceback prints it: any other value (a str,
    # another sequence, a subclass that iterates or renders as it pleases, a note that is not a str) counts as
    # showing one.
    if type(notes) not in (list, tuple):
        return True
    return any(type(note) is not str or any(credential in note for credential in credentials) for note in notes)


def _scrub_one(current: BaseException, credentials: tuple) -> bool:
    """Scrub one exception in place; whether its formatted text is safe afterwards."""
    try:
        current.args = tuple(_scrub(arg, credentials) for arg in current.args)
    except Exception:  # noqa: BLE001 - an exception whose args cannot be set keeps them
        pass
    for name in _EXCEPTION_TEXT:
        try:
            value = getattr(current, name, None)
        except Exception:  # noqa: BLE001 - an attribute that cannot be read is not text this process formats
            continue
        if isinstance(value, (str, Mapping, list, tuple)):
            scrubbed = _scrub(value, credentials)
            if scrubbed != value:
                try:
                    setattr(current, name, scrubbed)
                except Exception:  # noqa: BLE001
                    pass
    try:
        notes = getattr(current, "__notes__", None)  # add_note(): printed by every traceback
    except Exception:  # noqa: BLE001 - notes that cannot be read: judged by _notes_show
        notes = None
    # Only notes the verdict can judge are scrubbed: a plain list or tuple of plain str. Any other note is left as it
    # is, for the verdict to withhold, never normalised into one it would pass.
    if type(notes) in (list, tuple) and all(type(note) is str for note in notes):
        try:
            current.__notes__ = type(notes)(_scrub(note, credentials) for note in notes)
        except Exception:  # noqa: BLE001 - notes that cannot be reassigned: judged by _notes_show
            pass
    # A rendering that shows a credential switches the class to the redacting subclass; so does a clean one whose
    # text may change between calls: every later rendering is then redacted. The minimal, authorized
    # exception to "a clean error keeps its exact class": isinstance and the name are kept.
    unstable = False
    if not getattr(type(current), "_text2shacl_redacting", False):
        unstable = _renders_unstably(current)
        if unstable or _shows(current, credentials):
            try:
                current.__class__ = _redacting_class(type(current))
                unstable = False
            except Exception:  # noqa: BLE001 - a built-in type, or a class that forbids subclasses: withheld if unstable
                pass
    return not unstable and not _shows(current, credentials) and not _notes_show(current, credentials)


def scrub_exception(exc: BaseException) -> BaseException:
    """The exception a provider boundary raises for ``exc``: ``exc`` itself, with every known credential removed from
    it and from its chain (causes, contexts, the members of an exception group): its ``args``, the text attributes it
    keeps (``_EXCEPTION_TEXT``, set only when they held one), its notes (a plain list or tuple of str), and — when its
    formatted text still shows one — its class, switched to a redacting subclass of its own (``_redacting_class``).
    Types (``isinstance`` and name), statuses, errno and every other attribute are unchanged, so retries, telemetry
    and error codes read what they read before. Only when some exception of the chain still shows a credential — in a
    rendering or in the notes a traceback prints (its class forbids the switch, its notes cannot be reassigned or
    read, or are not a plain list or tuple of str) — or cannot be judged or walked, is a ``CredentialWithheldError``
    returned instead, to be raised ``from None``. The framework never rewrites data: credentials reach it only
    through providers' errors, scrubbed here."""
    credentials = known_credentials()
    if not credentials:
        return exc
    pending, seen, safe = [exc], set(), True
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        # The scrubber never raises: what it cannot scrub, judge or walk is withheld. Whatever an
        # inspection raises, a BaseException included, means the exception cannot be judged: the call fails with
        # the withheld error either way. Every check of a link runs inside the guard, its type read with
        # type(), which no attribute of the object can answer.
        try:
            if not issubclass(type(current), BaseException):  # a chain link a property made up: cannot be judged
                safe = False
                continue
            safe = _scrub_one(current, credentials) and safe
            pending += [current.__cause__, current.__context__]
            if issubclass(type(current), BaseExceptionGroup):
                pending += list(current.exceptions)
        except BaseException:  # noqa: BLE001
            safe = False
    if safe:
        return exc
    try:
        # A metaclass can make the name show the credential: plain characters, scrubbed.
        name = _scrub(str.__str__(str(type(exc).__name__)), credentials)
    except BaseException:  # noqa: BLE001 - a metaclass that cannot name its class
        name = "an error"
    return CredentialWithheldError(f"{name}: its text was withheld because it showed a credential")


def raise_scrubbed(exc: BaseException) -> None:
    """Raise what ``scrub_exception`` gives for ``exc``, the exception being handled: re-raised as it is (its own
    traceback), or replaced ``from None`` so that nothing of the unsafe original is chained."""
    safe = scrub_exception(exc)
    if safe is exc:
        raise exc
    raise safe from None


@contextmanager
def credentials_scrubbed() -> Iterator[None]:
    """A provider boundary: whatever leaves the block, it leaves without a known credential (``scrub_exception``)."""
    try:
        yield
    except BaseException as exc:
        raise_scrubbed(exc)


_REQUEST_ID: ContextVar[str] = ContextVar("text2shacl_request_id", default="")
_REQUEST_LOG_BUFFER: ContextVar[Optional[List[str]]] = ContextVar(
    "text2shacl_request_log_buffer",
    default=None,
)
_REQUEST_SECRETS: ContextVar[tuple[str, ...]] = ContextVar(
    "text2shacl_request_secrets", default=()
)
_VERBOSITY: ContextVar[int] = ContextVar("text2shacl_log_verbosity", default=2)


class Logger:
    """Request-scoped logger.

    Verbosity levels:
      0 -> only errors
      1 -> warnings
      2 -> info
      3 -> debug

    Verbosity is per request: one operation that raises it does not make every
    later request in the process verbose.
    """

    @property
    def verbosity(self) -> int:
        return _VERBOSITY.get()

    def get_verbosity(self) -> int:
        return _VERBOSITY.get()

    @contextmanager
    def at_verbosity(self, level: int) -> Iterator[None]:
        """Raise verbosity for the current request only."""
        token = _VERBOSITY.set(int(level))
        try:
            yield
        finally:
            _VERBOSITY.reset(token)

    @contextmanager
    def request_context(self, request_id: str) -> Iterator[List[str]]:
        """Attach a request id and per-request log buffer to the current context."""
        buffer: List[str] = []
        token_id = _REQUEST_ID.set(request_id)
        token_buffer = _REQUEST_LOG_BUFFER.set(buffer)
        try:
            yield buffer
        finally:
            _REQUEST_LOG_BUFFER.reset(token_buffer)
            _REQUEST_ID.reset(token_id)

    @contextmanager
    def secret_context(self, secrets) -> Iterator[None]:
        """Redact request credentials from console and captured log output."""
        token = _REQUEST_SECRETS.set(tuple(str(item) for item in secrets if item))
        try:
            yield
        finally:
            _REQUEST_SECRETS.reset(token)

    def _emit(self, level: str, msg: str) -> None:
        request_id = _REQUEST_ID.get()
        prefix = f"[{level}]"
        if request_id:
            prefix += f" [req:{request_id}]"
        line = f"{prefix} {redact_text(msg, _REQUEST_SECRETS.get() + known_credentials())}"
        print(line)
        buffer = _REQUEST_LOG_BUFFER.get()
        if buffer is not None:
            buffer.append(line)

    def error(self, msg: str) -> None:
        if self.verbosity >= 0:
            self._emit("ERROR", msg)

    def warn(self, msg: str) -> None:
        if self.verbosity >= 1:
            self._emit("WARN", msg)

    def info(self, msg: str) -> None:
        if self.verbosity >= 2:
            self._emit("INFO", msg)

    def debug(self, msg: str) -> None:
        if self.verbosity >= 3:
            self._emit("DEBUG", msg)


logger = Logger()
