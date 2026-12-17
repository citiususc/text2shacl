"""Minimal offline selection projection rescued under.

Only current production routes; no gold or historical campaign loader.
"""
from text2shacl.composition import review_records as review

def replay(cid, entry, in_force, grounding, draft, *, validation, critique=None, predecessor=None):
    """The production selection on the minimal state of one approved constraint. A corrected entry: ``predecessor``
    is the generated artifact and ``in_force`` the correction that superseded it (a correction record)."""
    # Current approval requires the recorded validation/critique as well as the integration entry.
    mode = in_force["generation_mode"]
    generated = predecessor if predecessor is not None else in_force
    state = {"constraints": [{"constraint_id": cid, "text": "", "source_requirement": ""}],
             "integration_result": {"status": "INCOMPLETE", "report": {"entries": [entry]}},
             "constraint_validations": [validation],
             "constraint_critiques": [critique] if critique is not None else [],
             "semantic_groundings": [{"constraint_id": cid, "status": grounding}] if grounding else [],
             "hitl_drafts": [{**draft, "artifact": None}] if draft else []}
    if mode in ("COMPILED_CORE", "COMPILED_SPARQL"):
        state["core_artifacts" if mode == "COMPILED_CORE" else "sparql_artifacts"] = [generated]
    else:
        state["direct_sparql_synthesis_results"] = [{"constraint_id": cid, "status": "GENERATED", "artifact": generated}]
    if predecessor is not None:
        state["constraint_corrections"] = [{"constraint_id": cid, "status": "CORRECTED", "artifact": in_force}]
    item = review.contributions(state)[0]
    return item
