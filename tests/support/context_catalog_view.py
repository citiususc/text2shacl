"""Test helper (CO-G): read a CONTEXT OPERATIONS offer as the capabilities object, whatever its form.

The Grounder's offer is the compact signature catalog (``catalog_signatures``) whose refs line points at INPUT; every
other requester's is the indented JSON catalog. ``offer_of(messages)`` returns the same dict in both cases (refs
resolved from the INPUT message for the pointer form); ``parse_catalog`` is the exact inverse of
``catalog_signatures`` (no production code needs it: it proves the catalog lossless and lets tests read it).
"""
import json
import re

from text2shacl.understanding.context.consultation import CATALOG_LEGEND

OFFER_MARK = "CONTEXT OPERATIONS\n"


def _parse_parameter(text):
    m = re.fullmatch(r"(\w+)([!?]): (.*)", text)
    name, mark, rest = m.group(1), m.group(2), m.group(3)
    spec = {"required": mark == "!"}
    km = re.fullmatch(r"(`[^`]*`|refs\[\d*\.\.\d*\]|\[\{[^}]*\}\]|\{[^}]*\}|int -?\d+\.\.-?\d+|\w+\{[^}]*\}|\w+)(=(.*))?",
                      rest)
    kind = km.group(1)
    if kind.startswith("refs["):
        low, high = kind[5:-1].split("..")
        spec.update(takes="refs", min_items=int(low) if low else None, max_items=int(high) if high else None)
    elif kind.startswith("[{"):
        spec.update(takes="enum_list", values=kind[2:-2].split("|"))
    elif kind.startswith("{"):
        spec.update(takes="enum", values=kind[1:-1].split("|"))
    elif kind.startswith("int "):
        low, high = kind[4:].split("..")
        spec.update(takes="integer", minimum=int(low), maximum=int(high))
    elif kind.startswith("`"):
        spec["takes"] = kind[1:-1]
    elif "{" in kind:
        takes, values = kind.split("{", 1)
        spec.update(takes=takes, values=values[:-1].split("|"))
    else:
        spec["takes"] = kind
    if km.group(2) is not None:
        spec["default"] = json.loads(km.group(3))
    return name, spec


def _split_parameters(signature):
    out, depth, current, quoted, i = [], 0, "", False, 0
    while i < len(signature):
        ch = signature[i]
        if ch == "`":
            quoted = not quoted
        if not quoted:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            if depth == 0 and signature.startswith(", ", i):
                out.append(current)
                current, i = "", i + 2
                continue
        current += ch
        i += 1
    if current:
        out.append(current)
    return out


def parse_catalog(text, refs=None):
    """The capabilities object a signature catalog states; ``refs``: the table its refs note stands for."""
    lines = text.split("\n")
    assert lines[0] == CATALOG_LEGEND, "not a signature catalog"
    capabilities = {"max_requests": int(lines[1].split(": ", 1)[1])}
    i = 2
    if lines[i].startswith("refs: "):
        body = lines[i][6:]
        capabilities["refs"] = json.loads(body) if body.startswith("{") else dict(refs or {})
        i += 1
    operations = []
    while i < len(lines):
        head, description = lines[i], lines[i + 1]
        assert description.startswith("  ")
        name, signature = head.split("(", 1)
        assert signature.endswith(")")
        parameters = dict(_parse_parameter(s) for s in _split_parameters(signature[:-1]))
        operations.append({"request_type": name, "description": description[2:], "parameters": parameters})
        i += 2
    capabilities["operations"] = operations
    return capabilities


def _text(message):
    if isinstance(message, dict):
        return message.get("content", "")
    return getattr(message, "content", message if isinstance(message, str) else "")


def input_refs(messages):
    """A<n>/X<n> -> IRI as the Grounder's INPUT states them (authorized_terms, evidence.entities)."""
    for message in messages:
        text = _text(message)
        if text.startswith("INPUT\n"):
            payload = json.loads(text[6:])
            refs = {t["ref"]: t["uri"] for t in payload.get("authorized_terms", [])}
            refs.update({e["ref"]: e["iri"] for e in (payload.get("evidence") or {}).get("entities", [])})
            return refs
    return {}


def offer_of(messages):
    """The offered capabilities (JSON or signature form), or None when nothing was offered."""
    for message in messages:
        text = _text(message)
        if OFFER_MARK in text:
            body = text.split(OFFER_MARK, 1)[1]
            if body.startswith("{"):
                return json.loads(body.split("\n\nINPUT\n", 1)[0])
            return parse_catalog(body, input_refs(messages))
    return None
