"""Where an authoritative target comes from, and what each origin must carry: the one vocabulary and rule the
grounding authority, the Critic and the Constraint Validator read.

Origins, each produced today (``focus_provenance``):

* ``CONFIGURED`` — the run's configured target: a ``configured_term``, never a mention;
* ``EXPLICIT_MENTION`` — a linked term of the constraint the Target Selector chose: the ``mention_id`` it names;
* ``INHERITED_SCOPE`` — the class linked to the requirement's opening scope the constraint inherits: no mention of
  the constraint (the selection cites and holds the scope's link);
* ``AUTOMATIC_BEST_EFFORT`` — completed by the automatic best-effort owner decision: no mention;
* ``EXPLICIT`` — completed by a person's explicit choice (target selection): no mention.

A recognized origin is provenance, not authorization: that the target is the selection's target, and that the
selection itself was admissible, is checked where it is decided (``grounding_authority``: InconsistentTarget). A
best-effort origin approves nothing by itself.
"""
from typing import Mapping, Optional

TARGET_ORIGINS = ("CONFIGURED", "EXPLICIT_MENTION", "INHERITED_SCOPE", "AUTOMATIC_BEST_EFFORT", "EXPLICIT")
# A target selection's ``source`` that fixes the origin by itself (a ``link`` source is a mention or the scope).
ORIGIN_OF_SOURCE = {"configured": "CONFIGURED", "automatic_best_effort": "AUTOMATIC_BEST_EFFORT", "explicit": "EXPLICIT"}
# The origins decided by an owner after the Selector (no mention): the Critic presents them as such.
OWNER_COMPLETED_ORIGINS = ("AUTOMATIC_BEST_EFFORT", "EXPLICIT")


def provenance_problem(target: Optional[Mapping]) -> Optional[str]:
    """None when ``target`` carries exactly the provenance its origin requires, else why not."""
    if not target:
        return "no target"
    origin, mention = target.get("origin"), target.get("mention_id")
    if origin not in TARGET_ORIGINS:
        return f"unknown target origin {origin!r}"
    if origin == "CONFIGURED":
        if not target.get("configured_term"):
            return "a configured target without its configured term"
        return "a configured target with a mention" if mention else None
    if origin == "EXPLICIT_MENTION":
        return None if mention else "a mentioned target without its mention"
    return f"a {origin} target with a mention of the constraint" if mention else None


def provenance_summary(target: Mapping) -> str:
    """One line: where the (consistent) target comes from."""
    origin = target["origin"]
    if origin == "CONFIGURED":
        return f"the target is configured term {target.get('configured_term')}"
    if origin == "EXPLICIT_MENTION":
        return f"the target is mention {target.get('mention_id')}"
    return {"INHERITED_SCOPE": "the target is the inherited scope's link",
            "AUTOMATIC_BEST_EFFORT": "the target was completed by the automatic best-effort decision",
            "EXPLICIT": "the target was chosen explicitly by a person"}[origin]
