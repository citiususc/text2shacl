"""Modal expressions of a requirement's text: the one shared recognizer (whole words, case-insensitive).

A modal ("must", "shall", "should", "may", "has to", ...) marks where the subject position of a constraint ends. The
recognizer matches complete words and multi-word expressions only, so a word that merely contains a modal ("mustard",
"shallow") is never one. Quoted literals are not read: a modal inside a quoted value is part of the value.
"""

from __future__ import annotations

import re
from typing import Optional

# The modal list shared by the Requirement Decomposer and the Target Selector.
MODAL = re.compile(r"\b(?:must|shall|should|may|might|can|cannot|could|will|would|needs?\s+to|has\s+to|have\s+to)\b",
                   re.IGNORECASE)
# A quoted literal: straight or typographic double / single quotes.
QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'|“[^”]*”|‘[^’]*’")


def blank_quoted(text: str) -> str:
    """The text with its quoted literals blanked, offsets kept."""
    return QUOTED.sub(lambda match: " " * len(match.group()), text)


def first_modal(text: str) -> Optional[re.Match]:
    """The first modal expression outside quoted literals, or None."""
    return MODAL.search(blank_quoted(text))


def subject_before_modal(text: str) -> str:
    """The text before its first modal expression (outside quoted literals); the whole text when it has none."""
    match = first_modal(text)
    return text[:match.start()] if match else text
