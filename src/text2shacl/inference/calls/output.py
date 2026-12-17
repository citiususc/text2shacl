"""The one place where a model's reply text becomes JSON.

A model reply is untrusted input. ``decode_model_json`` turns it into a JSON value or into a ``malformed_json`` error
with a closed ``cause``; it never raises, whatever the reply. Every reader of a model reply decodes through it, and
``reader_failure`` is the shape a reader gives any exception it did not declare (the reader guard): both errors are of
the classes every existing retry list already retries once (``malformed_json``, ``invalid_schema``).

Accepted: one JSON value of at most ``MAX_MODEL_REPLY_CHARS`` characters and ``MAX_MODEL_JSON_DEPTH`` nested containers,
finite numbers, integers of at most ``MAX_MODEL_INT_DIGITS`` digits, strings that are valid Unicode (no lone surrogate),
objects without a repeated key. There is no limit on how many members a container has: the size limit bounds that.
No dependency on the rest of Text2SHACL, so any module may import it.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional, Tuple

MAX_MODEL_REPLY_CHARS = 262_144
MAX_MODEL_JSON_DEPTH = 64
# CPython's own limit for int(str) (sys.get_int_max_str_digits default); a longer integer is never a meaningful value.
MAX_MODEL_INT_DIGITS = 4300

MALFORMED_JSON = "malformed_json"
READER_SCHEMA_ERROR = "invalid_schema"
# Why a reply could not be decoded. Closed; code chooses it, never the model.
DECODE_CAUSES = ("NOT_TEXT", "TOO_LARGE", "TOO_DEEP", "SYNTAX", "TRUNCATED", "NUMBER", "UNICODE", "DUPLICATE_KEY",
                 "UNDECODABLE")
READER_EXCEPTION = "READER_EXCEPTION"


class _Rejected(Exception):
    def __init__(self, cause: str, message: str):
        super().__init__(message)
        self.cause = cause


def _error(cause: str, message: str) -> Dict[str, str]:
    return {"type": MALFORMED_JSON, "cause": cause, "message": message}


def json_depth_exceeds(text: str, limit: int = MAX_MODEL_JSON_DEPTH) -> bool:
    """Whether ``text`` opens more than ``limit`` nested containers: one linear pass, brackets inside strings ignored."""
    depth, in_string, escaped = 0, False, False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > limit:
                return True
        elif char in "]}":
            depth -= 1
    return False


def _int(text: str) -> int:
    if len(text.lstrip("-")) > MAX_MODEL_INT_DIGITS:
        raise _Rejected("NUMBER", f"an integer of {len(text.lstrip('-'))} digits (at most {MAX_MODEL_INT_DIGITS})")
    return int(text)


def _float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise _Rejected("NUMBER", f"{text[:40]} is not a finite number")
    return value


def _constant(name: str):
    raise _Rejected("NUMBER", f"{name} is not a JSON number")


def _pairs(pairs):
    seen = set()
    for key, _ in pairs:
        if key in seen:
            raise _Rejected("DUPLICATE_KEY", f"the key {key[:80]!r} is repeated")
        seen.add(key)
    return dict(pairs)


def _valid_unicode(value: Any, depth: int = 0) -> bool:
    # Bounded by MAX_MODEL_JSON_DEPTH: the value was decoded within it.
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return False
        return True
    if isinstance(value, dict):
        return all(_valid_unicode(k, depth + 1) and _valid_unicode(v, depth + 1) for k, v in value.items())
    if isinstance(value, list):
        return all(_valid_unicode(item, depth + 1) for item in value)
    return True


def _strip_fence(text: str) -> str:
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0].strip()
    return text


def decode_model_json(content: Any, *, allow_fence: bool = False) -> Tuple[Any, Optional[Dict[str, str]]]:
    """``(value, None)`` or ``(None, {"type": "malformed_json", "cause", "message"})``. Never raises.

    ``allow_fence``: a markdown code fence around the JSON is accepted (the agents' shared protocol); the strict
    readers (Linker, mention extractor, Target Selector, Grounder) refuse it. Surrounding whitespace is always accepted.
    """
    try:
        if not isinstance(content, str):
            return None, _error("NOT_TEXT", f"the reply is {type(content).__name__}, not text")
        if len(content) > MAX_MODEL_REPLY_CHARS:
            return None, _error("TOO_LARGE", f"the reply has {len(content)} characters (at most "
                                             f"{MAX_MODEL_REPLY_CHARS}): reply again with a shorter JSON object")
        text = content.strip()
        if allow_fence:
            text = _strip_fence(text)
        if json_depth_exceeds(text):
            return None, _error("TOO_DEEP", f"the reply nests more than {MAX_MODEL_JSON_DEPTH} levels of JSON")
        try:
            value = json.loads(text, parse_int=_int, parse_float=_float, parse_constant=_constant,
                               object_pairs_hook=_pairs)
        except _Rejected as exc:
            return None, _error(exc.cause, f"the reply is not valid JSON: {exc}")
        except json.JSONDecodeError as exc:
            if text and exc.pos >= len(text):  # the text stops before the JSON closes: nothing to repair, never guessed
                return None, _error("TRUNCATED", f"the reply stops before its JSON is complete ({exc}): it was most "
                                                 f"likely cut off at the output length limit. Reply again with a "
                                                 f"shorter JSON object: only the required fields, no optional ones, "
                                                 f"compact values")
            return None, _error("SYNTAX", f"the reply is not valid JSON ({exc})")
        if not _valid_unicode(value):
            return None, _error("UNICODE", "the reply contains a lone surrogate: not valid Unicode text")
        return value, None
    except Exception as exc:  # the last line of defence: no reply may escape as an exception
        return None, _error("UNDECODABLE", f"the reply could not be decoded ({type(exc).__name__})")


def reader_failure(exc: BaseException) -> Dict[str, str]:
    """The reader guard's rejection: an exception a reader did not declare, raised while reading a decoded reply."""
    return {"type": READER_SCHEMA_ERROR, "cause": READER_EXCEPTION,
            "message": f"the reply could not be read: a value has the wrong shape or type ({type(exc).__name__}). "
                       f"Reply with exactly the JSON the instructions describe"}


__all__ = ["DECODE_CAUSES", "MALFORMED_JSON", "MAX_MODEL_INT_DIGITS", "MAX_MODEL_JSON_DEPTH", "MAX_MODEL_REPLY_CHARS", "reader_guard",
           "READER_EXCEPTION", "decode_model_json", "json_depth_exceeds", "reader_failure"]


def reader_guard(declared, make_error):
    """A reader that raises its own ``declared`` error for a reply it rejects: any other exception it raises while
    reading becomes ``make_error(message)`` (the reader guard, for readers that report by raising)."""
    import functools

    def wrap(reader):
        @functools.wraps(reader)
        def guarded(*args, **kwargs):
            try:
                return reader(*args, **kwargs)
            except declared:
                raise
            except Exception as exc:
                raise make_error(reader_failure(exc)["message"]) from exc
        return guarded
    return wrap


def decode_model_mapping(content) -> Tuple[Any, Optional[Dict[str, str]]]:
    """A reply a structured adapter already parsed (a mapping), held to exactly the decoder's limits: it is serialized
    and decoded again, so size, depth, numbers, Unicode and keys are checked as for text. Never raises."""
    try:
        text = json.dumps(dict(content), ensure_ascii=False, allow_nan=True)
    except Exception as exc:  # not JSON data at all (an object, a cycle, an over-long integer)
        return None, _error("UNDECODABLE", f"the reply is not JSON data ({type(exc).__name__})")
    return decode_model_json(text)
