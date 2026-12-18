"""Whether a whole number is written in a sentence, as digits or as an English number word.

One check of support — "did the requirement write this number?" — and nothing
else: it never reads what the number means, which side of a comparison it
falls on (``semantic_comparators``), or a number the sentence does not write ("several"
is no number). The words are a closed set: zero to nineteen, the tens twenty to
ninety, and their compounds twenty-one to ninety-nine (hyphen or space). No
hundreds, fractions, ordinals, dates or ranges.

A compound is read whole, so "twenty-one" writes 21, not 20 nor 1; digits are
read as a whole number, so "12" does not write 2, nor "2.5" write 2.
"""

from __future__ import annotations

import re
from typing import Dict, Set

UNIT_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
              "sixteen seventeen eighteen nineteen").split()
TENS_WORDS = ("twenty thirty forty fifty sixty seventy eighty ninety").split()
# The single words for 0..20, the ones ``comparators`` reads beside a comparison.
SMALL_NUMBER_WORDS = (*UNIT_WORDS, "twenty")
_VALUES: Dict[str, int] = {**{word: n for n, word in enumerate(UNIT_WORDS)},
                           **{word: 20 + 10 * n for n, word in enumerate(TENS_WORDS)}}
_WORD_NUMBER_BODY = (r"(?P<tens>" + "|".join(TENS_WORDS) + r")(?:(?:-|\s+)(?P<unit>" + "|".join(UNIT_WORDS[1:10])
                     + r"))?|(?P<word>" + "|".join(UNIT_WORDS) + r")")
_WORD_NUMBER = re.compile(r"\b(?:" + _WORD_NUMBER_BODY + r")\b", re.IGNORECASE)
MAX_WORD_NUMBER = 99


def word_numbers(text: str) -> Set[int]:
    """The whole numbers ``text`` writes as number words (0..99)."""
    found = set()
    for match in _WORD_NUMBER.finditer(text or ""):
        if match.group("word"):
            found.add(_VALUES[match.group("word").lower()])
        else:
            found.add(_VALUES[match.group("tens").lower()]
                      + (_VALUES[match.group("unit").lower()] if match.group("unit") else 0))
    return found


# A sign word before a number word ("negative one", "minus two") writes a negative number.
_SIGNED_WORD_NUMBER = re.compile(r"\b(?:negative|minus)\s+(?P<number>(?:"
                                 + _WORD_NUMBER_BODY.replace("?P<tens>", "?:").replace("?P<unit>", "?:")
                                 .replace("?P<word>", "?:") + r"))\b", re.IGNORECASE)


def signed_word_numbers(text: str) -> Set[int]:
    """The whole numbers ``text`` writes as number words, with their sign: a number word right after "negative" or
    "minus" is read negative (and only negative); every other number word as ``word_numbers`` reads it."""
    text = text or ""
    found, signed_spans = set(), []
    for match in _SIGNED_WORD_NUMBER.finditer(text):
        found |= {-n for n in word_numbers(match.group("number"))}
        signed_spans.append(match.span("number"))
    for match in _WORD_NUMBER.finditer(text):
        if not any(start <= match.start() < end for start, end in signed_spans):
            found |= word_numbers(match.group(0))
    return found


def number_written(value: int, text: str) -> bool:
    """True when the non-negative integer ``value`` is written in ``text``:
    as its digits, standing alone (not part of another number or word), or as
    a number word up to 99."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return False
    if re.search(rf"(?<![\w.]){value}(?!\w|\.\d)", text or ""):
        return True
    return value <= MAX_WORD_NUMBER and value in word_numbers(text)


# A date or dateTime is one token of its own: none of its parts is a number ("2026-10-03" holds no 10).
_DATE_LIKE = re.compile(r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?")
# A number standing alone: optional sign (only after a non-word character, so "10-20" holds 10 and 20), digits with
# optional comma thousands groups ("1,000" is 1000, never 1), optional fraction and exponent; nothing glued to it on
# either side ("10x", "a10", "1,2" are no numbers).
_NUMBER_TOKEN = re.compile(r"(?<![\w.,])(?:(?<=[^\w])[+-]|^[+-])?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
                           r"(?![\w]|[.,]\d)")


def numeric_tokens(text: str) -> list:
    """Every number standing alone in ``text``, as a Decimal, in order. Signs, thousands groups, fractions and exponents
    are read whole; dates, identifiers and digit fragments are not numbers. Never raises."""
    from decimal import Decimal, InvalidOperation

    masked = _DATE_LIKE.sub(lambda m: " " * len(m.group(0)), text or "")
    values = []
    for match in _NUMBER_TOKEN.finditer(masked):
        token = match.group(0).replace(",", "")
        if len(token) > 4300:
            continue
        try:
            values.append(Decimal(token))
        except InvalidOperation:
            continue
    return values
