"""Contract-valid fixtures shared by the linking tests: a ``ConstraintLinkingResult`` (``new_result``, from
``mention`` specs, checked by its own validator). Plain builders: no system, no model.
"""

from text2shacl.understanding.linking.result import validate_constraint_linking_result


def mention(text, kind, uri=None, candidates=None, occurrence=0):
    """A new mention: its ``occurrence``-th occurrence of ``text``; linked to ``uri`` (None: no_link)."""
    return {"text": text, "kind": kind, "uri": uri, "occurrence": occurrence,
            "candidates": candidates if candidates is not None else ([uri] if uri else [])}


def new_result(scope, *mentions, cid="C1"):
    """A ConstraintLinkingResult to the contract (span order, one decision and one active link per mention)."""
    placed = []
    for item in mentions:
        start = -1
        for _ in range(item["occurrence"] + 1):
            start = scope.index(item["text"], start + 1)
        placed.append((start, start + len(item["text"]), item))
    placed.sort(key=lambda p: (p[0], p[1]))
    result = {"constraint_id": cid, "mentions": [], "decisions": [], "links": [], "evidence": []}
    for k, (start, end, item) in enumerate(placed, start=1):
        mid, linked = f"{cid}.M{k}", item["uri"] is not None
        result["mentions"].append({"mention_id": mid, "text": item["text"], "expected_kind": item["kind"],
                                   "text_scope": "constraint", "scope_ref": cid, "span": {"start": start, "end": end}})
        result["decisions"].append({
            "decision_id": f"D:link:{mid}#1", "decision_type": "link", "status": "accepted",
            "decided_by": {"component": "ontology_linker", "method": "model_selection", "model_call_ref": None},
            "evidence_ids": [], "policy_checks": [], "rationale": "the model's text", "mention_id": mid,
            "outcome": "linked" if linked else "no_link", "uri": item["uri"], "candidate_uris": item["candidates"],
            "no_link_reason": None if linked else "no_suitable_candidate"})
        result["links"].append({"link_id": f"L:{mid}#1", "mention_id": mid, "revision": 1,
                                "outcome": "linked" if linked else "no_link", "uri": item["uri"],
                                "entity_types": ["class"] if linked else [], "decision_id": f"D:link:{mid}#1",
                                "status": "active", "supersedes": None})
    return validate_constraint_linking_result(result, scope_text=scope)
