"""Neutral lexical matching between text and ontology terms.

Text normalisation, tokens and the aliases a catalog term can be mentioned by
(its label, its split local name, and a relation name without its leading
verb). No scoring, thresholds or resolution policy: callers decide what a match
is worth.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "each", "every",
    "for", "from", "have", "has", "in", "is", "it", "its", "must", "of",
    "on", "one", "or", "shall", "the", "to", "with",
}


_LEADING_RELATION_WORDS = {
    "has", "have", "is", "are", "was", "were", "requires", "require",
    "required", "produces", "produce", "assigned", "assigns", "assign",
    "inspects", "inspect", "inspected", "located", "locates", "links", "link",
    "linked",
}


def split_camel(value: str) -> str:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value or "")
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", value)
    return value


def normalise_text(value: str) -> str:
    value = split_camel(str(value or ""))
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def stem(token: str) -> str:
    token = token.lower()
    irregular = {
        "located": "locate",
        "locates": "locate",
        "linked": "link",
        "links": "link",
        "inspected": "inspect",
        "inspects": "inspect",
        "assigned": "assign",
        "assigns": "assign",
        "produces": "produce",
        "required": "require",
        "requires": "require",
    }
    if token in irregular:
        return irregular[token]
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokens(value: str, *, keep_stopwords: bool = False) -> List[str]:
    stems = [stem(t) for t in normalise_text(value).split()]
    if keep_stopwords:
        return [t for t in stems if t]
    return [t for t in stems if t and t not in _STOPWORDS]


def contains_phrase(normalised_text: str, alias: str) -> bool:
    alias = normalise_text(alias)
    if not alias:
        return False
    return f" {alias} " in f" {normalised_text} "


def local_name(term: Dict[str, Any]) -> str:
    iri = str(term.get("iri") or term.get("full_iri") or "")
    if iri.startswith("<") and iri.endswith(">"):
        iri = iri[1:-1]
    local = iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    if ":" in local:
        local = local.split(":", 1)[1]
    return local


def term_aliases(term: Dict[str, Any]) -> List[tuple[str, str]]:
    aliases: List[tuple[str, str]] = []
    label = str(term.get("label") or "").strip()
    local = local_name(term)
    if label:
        aliases.append((label, "label"))
    if local and normalise_text(local) != normalise_text(label):
        aliases.append((split_camel(local), "local-name"))

    # For relation-like property names such as hasLifecycleStatus, keep a
    # second alias without the leading verb. This is domain-agnostic and useful
    # when rules say "lifecycle status" rather than "has lifecycle status".
    for alias, source in list(aliases):
        parts = tokens(alias, keep_stopwords=True)
        remainder = parts[1:] if len(parts) > 1 and parts[0] in _LEADING_RELATION_WORDS else []
        if len(remainder) >= 2:
            aliases.append((" ".join(remainder), f"{source}-without-leading-relation"))
    return aliases
