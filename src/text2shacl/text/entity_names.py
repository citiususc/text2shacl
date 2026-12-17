"""Which ontology entities a piece of text names, read conservatively — whole words only.

An entity is written with its IRI, its prefixed name, its local name (and that name's words) and its labels; a
text names it when one of those names occurs as a whole word (a plural "s"/"es" allowed), the longest name winning
where names overlap, and a name two entities share naming neither. Nothing else is read: no fuzzy match, no stem,
no translation. Used to check that a stated condition does not lean on a term it does not declare.
"""

from __future__ import annotations

import re
from typing import Dict, List


def _entity_names(entity) -> set:
    """The names a context entity is written with: its IRI, qname, local name
    (and the local name's words) and labels, case folded; none shorter than 3."""
    local = re.split(r"[#/:]", entity["iri"].rstrip("#/"))[-1]
    names = {entity["iri"], entity.get("qname") or "", local,
             " ".join(re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", local)),
             *(label["value"] for label in entity.get("labels") or ())}
    return {name.casefold() for name in names if len(name) >= 3}


def named_entities(text: str, entities) -> List[tuple]:
    """The entities ``text`` names unambiguously, as (start, end, iri) in text
    order: a whole-word name (a plural "s"/"es" allowed), the longest name
    winning where names overlap ("catalogue title" over "title"), and a name
    two entities share naming neither. No other reading of the text."""
    owners: Dict[str, set] = {}
    for entity in entities:
        for name in _entity_names(entity):
            owners.setdefault(name, set()).add(entity["iri"])
    folded, spans = (text or "").casefold(), []
    for name in owners:
        for match in re.finditer(rf"(?<![\w-]){re.escape(name)}(?:e?s)?(?![\w-])", folded):
            spans.append((match.start(), match.end(), name))
    taken, found = [], []
    for start, end, name in sorted(spans, key=lambda s: (s[0] - s[1], s[0])):
        if any(start < t_end and t_start < end for t_start, t_end in taken):
            continue
        taken.append((start, end))
        if len(owners[name]) == 1:
            found.append((start, end, next(iter(owners[name]))))
    return sorted(found)
