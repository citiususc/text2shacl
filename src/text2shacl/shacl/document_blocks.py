"""The delivered document's composition, as a document: partitions, annotated blocks, the record
. Pure, system-agnostic (a single run and a combined batch use it alike); the composition
itself is ``text2shacl.shacl.composition``.

Contributions consolidate only with contributions of the same standing: READY ones together; REVIEW_REQUIRED
normal-path ones apart (partition ``Review``); HITL drafts apart (partition ``Draft``) — a contribution to review never
alters a READY shape, and a draft never merges into an approved one.
"""

from __future__ import annotations

from typing import List, Mapping, Optional, Sequence, Tuple

from rdflib import Graph

from text2shacl.shacl.annotation import status_line
from text2shacl.shacl.composition import Composition

READY, REVIEW_REQUIRED = "READY", "REVIEW_REQUIRED"
DRAFT_MODE = "HITL_DRAFT_FALLBACK"
COMPOSED, NOT_APPLIED, DEFERRED, FALLBACK = "COMPOSED", "NOT_APPLIED", "DEFERRED", "FALLBACK"


def partition(item: Mapping) -> str:
    """The standing a contribution consolidates within (its ``status`` and ``generation_mode``)."""
    if item.get("generation_mode") == DRAFT_MODE:
        return "Draft"
    return "" if item["status"] == READY else "Review"


def composed_blocks(composition: Composition, items: Sequence[dict]) -> List[Tuple[List[str], Graph]]:
    """One block per public NodeShape, in the plan's sections and order. A section's title and comment open its first
    block; a section without NodeShapes is not rendered. A READY NodeShape has no status comment; any other has one
    short line (its status and the stage/code of its first reasons). Which constraints a NodeShape holds, every review
    reason, the Reviews and the provenance are in the result's records (``document_composition.groups``, the
    contributions, ``reviews``), never repeated in the Turtle. The graph is the union of those constraints'
    contributions as composed."""
    by_key = {item["constraint_id"]: item for item in items}
    blocks = []
    by_iri = {g['node_shape']: g for g in composition.groups}
    for section in composition.sections:
        ordered_groups = [by_iri[iri] for iri in section['node_shapes']]
        lines = [f'# {line}' for field in ('title', 'comment') if section[field] is not None
                 for line in section[field].splitlines()]
        for n, group in enumerate(ordered_groups):
            members = [by_key[key] for key in group["contributions"]]
            graph = composition.group_graph(group["node_shape"])
            status = REVIEW_REQUIRED if any(m["status"] != READY for m in members) else READY
            reasons = [reason for member in members for reason in member["review_reasons"]]
            draft = any(m.get("generation_mode") == DRAFT_MODE for m in members)
            blocks.append(((lines if n == 0 else []) + status_line(status, reasons, draft), graph))
    return blocks


def composition_record(status: str, composition: Optional[Composition] = None,
                       reason: Optional[str] = None) -> dict:
    """Record the delivered composition and its outcome."""
    record = {"status": status, "reason": reason}
    if composition is not None:
        record.update(composition.report())
    return record


__all__ = ["COMPOSED", "NOT_APPLIED", "DEFERRED", "FALLBACK", "partition", "composed_blocks", "composition_record"]
