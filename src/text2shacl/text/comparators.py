"""Ordered comparisons with a number, read conservatively from text or from a decided meaning.

An ordered comparison with a threshold N (``>``, ``>=``, ``<``, ``<=``) splits
values in two, and N itself falls on exactly one side:

* ``>`` and ``<=`` leave N on the AT_MOST side ("older than 18": 18 is not
  older than 18; "at most 2": 2 is allowed, 3 is not);
* ``>=`` and ``<`` put N on the AT_LEAST side ("at least 18", "younger
  than 18": 18 is not younger than 18).

That side is what a decided meaning must keep from its constraint, and it does
not change under negation ("not older than 18" is ``<= 18``, AT_MOST like
"older than 18"), so it can be compared without parsing negation, scope or
direction. This module finds such comparisons in a sentence — a closed set of
phrases and symbols directly attached to a number (digits, or a number word up
to twenty) — and nothing else: no general parsing of language. A number the
scanner does not see, or sees with both sides, is simply not compared.

Each comparison carries what is counted or measured when the text says it
right after the number ("more than two authors": author), so that one number
used for two quantities ("more than one author ... at least one editor") is
never compared across them. Units of measure count as nothing.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Dict, Iterable, List, Optional, Tuple

from text2shacl.text.number_words import SMALL_NUMBER_WORDS

AT_MOST, AT_LEAST = "AT_MOST", "AT_LEAST"
SIDE = {">": AT_MOST, "<=": AT_MOST, ">=": AT_LEAST, "<": AT_LEAST}
ORDERED = tuple(SIDE)
_WORDS = SMALL_NUMBER_WORDS
NUMBER_WORDS = {word: n for n, word in enumerate(_WORDS)}
# A number: digits (a decimal point allowed), not part of a date, time or identifier; or a number word.
_NUMBER = (r"(?P<num>(?<![\w.:/-])\d+(?:\.\d+)?(?![\w]|[.:/-]\d)|\b(?:" + "|".join(_WORDS) + r")\b)")
_STRICT_ABOVE = r"(?:more|greater|larger|higher|older|bigger|longer|later|heavier|taller|above|over|exceed(?:s|ing|ed)?)"
_STRICT_BELOW = r"(?:less|fewer|smaller|lower|younger|shorter|earlier|lighter|below|under)"
_PATTERNS: Tuple[Tuple[str, "re.Pattern"], ...] = tuple((op, re.compile(pattern, re.IGNORECASE)) for op, pattern in (
    # Negated strict forms first: "no more than 3" is <= 3, "not less than 4" is >= 4.
    ("<=", r"\bno(?:t)?\s+" + _STRICT_ABOVE + r"(?:\s+than)?\s+" + _NUMBER),
    (">=", r"\bno(?:t)?\s+" + _STRICT_BELOW + r"(?:\s+than)?\s+" + _NUMBER),
    (">=", r"(?:\bat\s+least|\bminimum\s+of|>=|=>|≥)\s*" + _NUMBER),
    ("<=", r"(?:\bat\s+most|\bmaximum\s+of|\bup\s+to|<=|=<|≤)\s*" + _NUMBER),
    (">=", _NUMBER + r"\s+or\s+(?:more|older|greater|higher|above|later|longer|larger)\b"),
    ("<=", _NUMBER + r"\s+or\s+(?:less|fewer|younger|lower|below|earlier|shorter|smaller)\b"),
    (">", r"\b" + _STRICT_ABOVE + r"(?:\s+than)?\s+" + _NUMBER),
    ("<", r"\b" + _STRICT_BELOW + r"(?:\s+than)?\s+" + _NUMBER),
    (">", r"(?<![<>=])>(?!=)\s*" + _NUMBER),
    ("<", r"(?<![<>=])<(?![=>])\s*" + _NUMBER),
))
# Words after a number that name no counted thing.
_NOT_A_NOUN = set(("and or but then than is are was were be must should shall may can will not no nor the a an "
                   "at of for in on to with by from per each every its their his her this that these those "
                   "year years month months week weeks day days hour hours minute minutes second seconds percent "
                   "kg g km m cm mm").split())
_WORD_AFTER = re.compile(r"\s*([A-Za-z][A-Za-z-]*)")


def _number(text: str) -> Optional[Decimal]:
    word = NUMBER_WORDS.get(text.lower())
    if word is not None:
        return Decimal(word)
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _noun(text: str, end: int) -> Optional[str]:
    match = _WORD_AFTER.match(text, end)
    if not match:
        return None
    word = match.group(1).lower()
    if word in _NOT_A_NOUN:
        return None
    for suffix in ("ies", "es", "s"):  # a plural names the same thing as its singular
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def comparisons(text: str, spans: bool = False) -> List[dict]:
    """Every ordered comparison with a number the scanner sees in ``text``, in
    text order: {"operator", "value" (Decimal), "side", "noun", "phrase"}, and
    with ``spans`` its "start" and "end" in the text. A span is read once (the
    first pattern that covers it wins)."""
    found, taken = [], []
    for operator, pattern in _PATTERNS:
        for match in pattern.finditer(text or ""):
            start, end = match.span()
            if any(start < t_end and t_start < end for t_start, t_end in taken):
                continue
            value = _number(match.group("num"))
            if value is None:
                continue
            taken.append((start, end))
            found.append({"operator": operator, "value": value, "side": SIDE[operator],
                          "noun": _noun(text, match.end("num")), "phrase": match.group(0).strip(), "_at": start,
                          "_end": end})
    found.sort(key=lambda c: c["_at"])
    if spans:
        return [{**{k: v for k, v in c.items() if k not in ("_at", "_end")}, "start": c["_at"], "end": c["_end"]}
                for c in found]
    return [{k: v for k, v in c.items() if k not in ("_at", "_end")} for c in found]


_EXACT = re.compile(r"\b(?:exactly|precisely)\s+" + _NUMBER, re.IGNORECASE)


def exact_numbers(text: str) -> List[dict]:
    """Every "exactly N" / "precisely N" the scanner sees in ``text``, in text order: {"operator": "=", "value"
    (Decimal), "phrase"}. An equality is no ordered comparison: ``comparisons`` never returns it."""
    found = []
    for match in _EXACT.finditer(text or ""):
        value = _number(match.group("num"))
        if value is not None:
            found.append({"operator": "=", "value": value, "phrase": match.group(0).strip(), "start": match.start()})
    return found


_RANGE = re.compile(r"\bbetween\s+" + _NUMBER.replace("?P<num>", "?P<low>") + r"\s+and\s+"
                    + _NUMBER.replace("?P<num>", "?P<high>"), re.IGNORECASE)


def ranges(text: str) -> List[dict]:
    """Every "between A and B" the scanner sees in ``text``, as its two bounds, in text order: {"operator" (">=" for
    A, "<=" for B), "value", "phrase", "loose": True}. "Between" does not say whether A and B themselves are in the
    range: ``loose`` bounds keep their side, either strictness."""
    found = []
    for match in _RANGE.finditer(text or ""):
        low, high = _number(match.group("low")), _number(match.group("high"))
        if low is not None and high is not None:
            phrase = match.group(0).strip()
            found += [{"operator": ">=", "value": low, "phrase": phrase, "loose": True, "start": match.start()},
                      {"operator": "<=", "value": high, "phrase": phrase, "loose": True, "start": match.start()}]
    return found


def _key(comparison: dict) -> Tuple[Decimal, Optional[str]]:
    return comparison["value"], comparison["noun"]


def side_conflicts(requirement: Iterable[dict], meaning: Iterable[dict]) -> List[dict]:
    """The thresholds a meaning places on the other side than its requirement,
    unambiguously: every requirement comparison of that number (and counted
    thing) agrees on one side, and every meaning comparison of it on the other.
    A number used with both sides on either part is never a conflict."""
    by_key: Dict[tuple, Dict[str, list]] = {}
    for part, items in (("requirement", requirement), ("meaning", meaning)):
        for comparison in items:
            by_key.setdefault(_key(comparison), {"requirement": [], "meaning": []})[part].append(comparison)
    conflicts = []
    for (value, noun), parts in by_key.items():
        required = {c["side"] for c in parts["requirement"]}
        decided = {c["side"] for c in parts["meaning"]}
        if len(required) == 1 and len(decided) == 1 and required != decided:
            conflicts.append({"value": value, "noun": noun, "requirement": parts["requirement"][0],
                              "meaning": parts["meaning"][0]})
    return sorted(conflicts, key=lambda c: (c["value"], c["noun"] or ""))


def side_sentence(comparison: dict) -> str:
    value = comparison["value"]
    return (f"{value} itself does not satisfy it" if comparison["operator"] in (">", "<")
            else f"{value} itself satisfies it")


# -- a decided meaning's own ordered comparisons -------------------------------------------------------------

_NUMERIC_DATATYPES = ("INTEGER", "DECIMAL")


def _ir_nodes(expression) -> Iterable[dict]:
    if not isinstance(expression, dict):
        return
    yield expression
    for key in ("condition", "consequence"):
        yield from _ir_nodes(expression.get(key))
    for operand in expression.get("operands") or ():
        yield from _ir_nodes(operand)


def meaning_comparisons(expression) -> List[dict]:
    """The ordered comparisons a decided meaning makes with a number, in the
    scanner's form. A COMPARISON with a numeric literal, a CARDINALITY bound of
    2 or more (counts above 1 are written in the constraint; 1 and 0 are often
    implied by "must have" / "must not have"), and the comparisons the text of
    a COMPLEX_CONDITION states. A structured comparison does not know what the
    requirement says right after its number ("300 pages", "2 authors"):
    ``noun`` "*" compares it with every mention of that number."""
    found = []
    for node in _ir_nodes(expression):
        kind = node.get("kind")
        if kind == "COMPARISON" and node.get("operator") in ORDERED and isinstance(node.get("right_literal"), dict):
            literal = node["right_literal"]
            value = _number(str(literal.get("lexical_form", ""))) if literal.get("datatype") in _NUMERIC_DATATYPES \
                else None
            if value is not None:
                found.append({"operator": node["operator"], "value": value, "side": SIDE[node["operator"]],
                              "noun": "*", "phrase": f"{node['operator']} {literal['lexical_form']}"})
        elif kind == "CARDINALITY":
            for key, operator in (("min_count", ">="), ("max_count", "<=")):
                count = node.get(key)
                if isinstance(count, int) and not isinstance(count, bool) and count >= 2:
                    found.append({"operator": operator, "value": Decimal(count), "side": SIDE[operator],
                                  "noun": "*", "phrase": f"{key} {count}"})
        elif kind == "COMPLEX_CONDITION":
            found += comparisons(node.get("condition_text") or node.get("condition") or "")
    return found


def comparator_conflicts(requirement_text: str, expression) -> List[dict]:
    """Where a decided meaning contradicts its constraint's text on which side of
    a threshold the threshold itself falls. A structured comparison ("*") is
    compared with every mention of its number in the requirement."""
    required = comparisons(requirement_text)
    decided = []
    for comparison in meaning_comparisons(expression):
        if comparison["noun"] == "*":
            nouns = {c["noun"] for c in required if c["value"] == comparison["value"]}
            decided += [{**comparison, "noun": noun} for noun in sorted(nouns, key=lambda n: n or "")]
        else:
            decided.append(comparison)
    return side_conflicts(required, decided)


# -- boundary obligations: what a behavioural test must probe at each threshold --------------------------------------

VALUE, COUNT, EITHER = "VALUE", "COUNT", "EITHER"
# Comparatives that only ever compare a value (an age, a date, a length), never a number of things.
_VALUE_WORDS = re.compile(r"^(?:not?\s+)?(?:older|younger|earlier|later|taller|shorter|heavier|lighter|longer)\b",
                          re.IGNORECASE)
# "fewer" is said of countable things.
_COUNT_WORDS = re.compile(r"\bfewer\b", re.IGNORECASE)
# Phrases that make what follows a number of things.
_COUNT_CUES = re.compile(r"\b(?:number|count|amount|quantity)\s+of\b|\bhow\s+many\b", re.IGNORECASE)


def _value_anchors(text: str, value_properties: Iterable[str]) -> List[Tuple[int, str]]:
    """Where the text names a datatype property of the meaning (its local name, as a word)."""
    anchors = []
    for iri in value_properties:
        local = re.split(r"[#/:]", iri.rstrip("#/"))[-1]
        if local:
            anchors += [(m.end(), VALUE) for m in re.finditer(rf"(?<![\w]){re.escape(local)}(?![\w])", text,
                                                              re.IGNORECASE)]
    return anchors


def _text_obligations(text: str, value_properties: Iterable[str]) -> List[dict]:
    """The ordered comparisons of a condition text, each with what its threshold
    measures: VALUE (a value is compared: "age ... less than 18", "older than
    18"), COUNT (a number of things: "at most two authors", "the count of ...
    must be at most 2", "fewer than 3") or EITHER (the text does not say).

    Deterministic and deliberately simple: an inherently value comparative
    (older, younger, ...) is a VALUE; "fewer" or a counted noun after the number
    is a COUNT; otherwise the nearest preceding cue not already taken by an
    earlier comparison decides — a datatype property of the meaning (VALUE) or
    "number of" / "count of" / "how many" (COUNT); none: EITHER."""
    anchors = sorted([(m.end(), COUNT) for m in _COUNT_CUES.finditer(text)] + _value_anchors(text, value_properties))
    taken, found = set(), []
    for comparison in comparisons(text, spans=True):
        kind = None
        if _VALUE_WORDS.match(comparison["phrase"]):
            kind = VALUE
        elif _COUNT_WORDS.search(comparison["phrase"]) or comparison["noun"]:
            kind = COUNT
        if kind is None:
            before = [(at, k) for at, k in anchors if at <= comparison["start"] and (at, k) not in taken]
            if before:
                anchor = max(before)
                taken.add(anchor)
                kind = anchor[1]
            else:
                kind = EITHER
        found.append({"kind": kind, "threshold": comparison["value"], "operator": comparison["operator"],
                      "phrase": comparison["phrase"], "position": comparison["start"]})
    return found


def boundary_obligations(expression, value_properties: Iterable[str] = ()) -> List[dict]:
    """What the behavioural cases of a decided meaning must probe at each
    threshold: one obligation per distinct (kind, threshold, operator), in the
    meaning's order. ``value_properties``: the meaning's datatype properties (to
    read a COMPLEX_CONDITION's text). A COMPARISON with a numeric literal is a
    VALUE obligation; a CARDINALITY bound of 2 or more a COUNT one."""
    found = []
    for node in _ir_nodes(expression):
        kind = node.get("kind")
        if kind == "COMPLEX_CONDITION":
            found += _text_obligations(node.get("condition_text") or node.get("condition") or "", value_properties)
        else:
            for comparison in meaning_comparisons({k: v for k, v in node.items()
                                                   if k not in ("condition", "consequence", "operands")}):
                found.append({"kind": COUNT if kind == "CARDINALITY" else VALUE, "threshold": comparison["value"],
                              "operator": comparison["operator"], "phrase": comparison["phrase"],
                              "position": len(found)})
    unique, seen = [], set()
    for obligation in found:
        key = (obligation["kind"], obligation["threshold"], obligation["operator"])
        if key not in seen:
            seen.add(key)
            unique.append({k: v for k, v in obligation.items() if k != "position"})
    return unique


def obligation_text(obligation: dict) -> str:
    """One obligation as the repair message states it."""
    n, op = obligation["threshold"], obligation["operator"]
    strict = op in (">", "<")
    if obligation["kind"] == VALUE:
        return (f"\"{obligation['phrase']}\" (a value compared with {op} {n}): a BOUNDARY case holding a value exactly "
                f"{n} — {n} itself {'does not satisfy' if strict else 'satisfies'} it")
    if obligation["kind"] == COUNT:
        return (f"\"{obligation['phrase']}\" (a count compared with {op} {n}): a BOUNDARY case with exactly {n} of the "
                f"counted values or entities — exactly {n} {'is not' if strict else 'is'} enough")
    return (f"\"{obligation['phrase']}\" ({op} {n}): a BOUNDARY case exactly at {n} (a value equal to {n}, or exactly "
            f"{n} counted values)")
