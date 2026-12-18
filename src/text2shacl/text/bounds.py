"""Explicit, marked bounds for PRESENTATION text.

The permanent rule: semantic information is never silently truncated. Text that is only shown — prose details, error
messages, labels, a fragment of an artifact offered as a view — may be bounded, and only through these helpers, so that
what was left out is always visible as left out and never looks complete:

- ``clip_prose``: prose cut to at most ``limit`` characters, ending with an ellipsis when cut;
- ``bounded_join``: the first ``limit`` items of a list, joined, with "(+N more)" when some are left out;
- ``bounded_fragment``: a Turtle / SPARQL view cut only at a safe boundary (a whole statement, else a whole line outside
  a long literal), never inside a token, literal or statement it shows, followed by an omission comment line, with its
  ``truncation`` metadata;
- ``line_window``: one long physical line shown as the window around a token (so the token is never cut away).

No helper here reads meaning, ranks, or decides anything: each is told what to bound and how much. The canonical state
never goes through them — only its presentation does. Units are characters (``str`` length), never bytes.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

ELLIPSIS = "…"
_IRI = re.compile(r"<[^<>\s\"{}|^`\\]*>")


def clip_prose(text: Optional[str], limit: int) -> Optional[str]:
    """``text`` when it fits ``limit`` characters, else its first ``limit - 1`` characters (trailing blanks dropped) and
    an ellipsis: never longer than ``limit``, never silently shorter. None stays None."""
    if text is None:
        return None
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:max(limit - 1, 0)].rstrip() + ELLIPSIS


def bounded_join(items: Iterable, limit: int, separator: str = ", ") -> str:
    """The first ``limit`` items (as given: the caller orders them) joined, and "(+N more)" when N items are left out."""
    items = [str(item) for item in items]
    shown = separator.join(items[:limit])
    return shown + (f" (+{len(items) - limit} more)" if len(items) > limit else "")


def _open_string(text: str) -> bool:
    """Whether ``text`` (Turtle or SPARQL) ends inside a string: a scan of its quotes (``\"\"\"``, ``'\'\'``, ``"``,
    ``'``) honouring backslash escapes, with ``#`` comments outside strings ignored to the end of their line."""
    i, n, inside = 0, len(text), None
    while i < n:
        char = text[i]
        if inside is None:
            if char == "#":
                newline = text.find("\n", i)
                i = n if newline < 0 else newline + 1
                continue
            if char in "\"'":
                inside = char * 3 if text.startswith(char * 3, i) else char
                i += len(inside)
                continue
            iri = _IRI.match(text, i) if char == "<" else None
            if iri:  # an IRI (never the SPARQL operator <): no quote inside it is a delimiter
                i = iri.end()
                continue
            i += 1
            continue
        if char == "\\":
            i += 2
            continue
        if text.startswith(inside, i):
            i += len(inside)
            inside = None
            continue
        if char == "\n" and len(inside) == 1:  # a short string never spans lines: the line is malformed, stop there
            inside = None
        i += 1
    return inside is not None


def _statement_end(line: str) -> bool:
    stripped = line.rstrip()
    return stripped.endswith(" .") or stripped == "."


def bounded_fragment(text: str, limit: int, *, syntax: str = "TURTLE") -> dict:
    """A view of ``text`` (Turtle or SPARQL) of at most ``limit`` characters.

    Fits: ``{"text": text, "truncated": False}``. Too long: whole lines only — for Turtle, ending at the last complete
    statement that fits (``" ."`` at a line end, outside any string), else nothing of it; for SPARQL, the last whole
    line that fits outside any string — and always a final comment line ``# [fragment truncated: ...]``. ``truncation``
    says how much was shown (``original_chars``, ``displayed_chars``, ``omitted_lines``) and at which ``boundary``
    (STATEMENT, LINE, NONE). A ``limit`` too small for the omission line is refused (ValueError), never exceeded."""
    if len(text) <= limit:
        return {"text": text, "truncated": False}
    lines = text.split("\n")

    def marker(omitted_lines: int) -> str:
        return f"# [fragment truncated: {omitted_lines} more line(s) of a {len(text)}-character view not shown]"

    if len(marker(len(lines))) > limit:
        raise ValueError(f"a fragment bound of {limit} characters cannot hold its omission line")
    room = limit - len(marker(len(lines))) - 1
    kept, size = [], 0
    for line in lines:
        if size + len(line) + (1 if kept else 0) > room:
            break
        kept.append(line)
        size += len(line) + (1 if len(kept) > 1 else 0)
    if syntax == "TURTLE":  # a complete statement or nothing
        ends = [n for n, line in enumerate(kept, 1) if _statement_end(line) and not _open_string("\n".join(kept[:n]))]
        kept, boundary = (kept[:ends[-1]], "STATEMENT") if ends else ([], "NONE")
    else:
        while kept and _open_string("\n".join(kept)):
            kept.pop()
        boundary = "LINE" if kept else "NONE"
    shown = "\n".join(kept + [marker(len(lines) - len(kept))])
    return {"text": shown, "truncated": True,
            "truncation": {"original_chars": len(text), "displayed_chars": len(shown),
                           "omitted_lines": len(lines) - len(kept), "boundary": boundary,
                           "reason": "PRESENTATION_TRUNCATED"}}


def line_window(line: str, start: int, end: int, limit: int) -> dict:
    """One physical line, or — longer than ``limit`` — the window of at most ``limit`` characters around the token at
    ``[start, end)`` of it, an ellipsis on each cut side, with ``truncated``. A token itself too long for the window is
    shown cut (``clip_prose``): never more than ``limit`` characters."""
    if len(line) <= limit:
        return {"text": line, "truncated": False}
    if end - start > limit - 2:
        return {"text": clip_prose(line[start:end], limit), "truncated": True}
    width = limit - 2  # room for the two ellipses
    begin = max(0, min(start - (width - (end - start)) // 2, len(line) - width))
    stop = min(len(line), begin + width)
    shown = (ELLIPSIS if begin > 0 else "") + line[begin:stop] + (ELLIPSIS if stop < len(line) else "")
    return {"text": shown, "truncated": True}


__all__ = ["ELLIPSIS", "bounded_fragment", "bounded_join", "clip_prose", "line_window"]
