"""The reader of a persisted run's canonical records for per-constraint fidelity (evaluation-only, no model call).

Kept from earlier campaign drivers that are no longer part of the repository: only the functions that read one persisted
case, for any run. Campaign enumeration, the historical alignment tables and every report writer are retired.

* ``step_constraint``: the constraint a trace step belongs to; a requirement-level step (``constraint_ids == []``) or
  a step naming several constraints belongs to none, so no consumer counts it as one constraint's work;
* ``last_generation``: a constraint's latest structured generator step, by sequence (chronology, not action priority);
* ``composed_contributions``: a contribution's delivered artifact in a COMPOSED ``shapes.ttl``, found without guessing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from rdflib import Graph

from text2shacl.runtime.persistence.records import load_case_details

# Step outcomes that record that a stage had nothing to do; they are no constraint's work.
QUIET = {"no_constraints", "not_configured", "not_applicable", "NOT_APPLICABLE"}
# SYNTHESIZE_FROM_IR is kept so that runs persisted while the IR synthesizer still existed read correctly.
GENERATORS = ("GENERATE_CORE", "GENERATE_SPARQL", "SYNTHESIZE_FROM_IR")


def step_constraint(step: Mapping[str, Any]) -> Optional[str]:
    """The constraint a trace step is about: its own ``constraint_id``, else its output's, else the only one of its
    ``constraint_ids``; ``None`` for a requirement-level step or one about several constraints."""
    if step.get("constraint_id"):
        return step["constraint_id"]
    output = step.get("output")
    if isinstance(output, Mapping) and isinstance(output.get("constraint_id"), str):
        return output["constraint_id"]
    ids = step.get("constraint_ids") or []
    return ids[0] if len(ids) == 1 else None


def _jsonl(path: Path) -> List[dict]:
    """Every record of a JSONL file, strictly (the retired drivers' reader, unchanged): any malformed line, an
    interrupted last append included, raises, so that a truncated trace is never read as a shorter complete one
    (a newer step lost to the truncation would otherwise make ``last_generation`` pick an older generator)."""
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def steps(case_dir: Path) -> List[dict]:
    """The step records of a persisted case's trace, in sequence order."""
    events = _jsonl(Path(case_dir) / "trace" / "events.jsonl")
    return sorted((e for e in events if e.get("record") == "step"), key=lambda e: e.get("seq") or 0)


def _last(steps_, action, cid):
    own = [s for s in steps_ if s.get("action") == action and step_constraint(s) == cid
           and s.get("outcome") not in QUIET and s.get("outcome") != "skipped"]
    return own[-1] if own else None


def last_generation(steps_, cid):
    """The latest structured generator step of a constraint, by sequence across the generators."""
    found = [s for action in GENERATORS for s in [_last(steps_, action, cid)] if s is not None]
    return max(found, key=lambda s: s.get("seq") or 0) if found else None


def _load_graph(path: Path):
    if not path.is_file():
        return None
    try:
        return Graph().parse(data=path.read_text(encoding="utf-8"), format="turtle")
    except Exception:  # noqa: BLE001
        return None


def composed_contributions(case_dir: Path, shape) -> Optional[Dict[str, dict]]:
    """Composition-aware delivered contributions, or None when the Document Composer did not compose ``shapes.ttl``.

    A COMPOSED document is the union of each contribution's graph renamed by ``document_composition.iri_map``
    (``shacl.composition.compose_document``, verified equivalent at run time), so a contribution's pre-composition root
    is absent from it and a consolidated NodeShape or merged PropertyShape also carries other constraints' triples.
    Per constraint with a delivered root, from persisted records only and never by guessing:

    * ``DIGEST_MATCHED``: a persisted trace artifact whose ``graph_digest`` equals the selection's ``artifact_digest``
      -- exactly the contribution that was composed; its composed root must exist in ``shapes.ttl``;
    * ``COMPOSED_ROOT``: otherwise, the renamed root when it is in a NodeShape of its own and none of its
      PropertyShapes was merged with another contribution's -- its closure is then that contribution alone;
    * else UNASSESSABLE with a reason (``CONTRIBUTION_NOT_PERSISTED_AND_CONSOLIDATED``, ``COMPOSED_ROOT_ABSENT``).
    """
    case_dir = Path(case_dir)
    details_path = case_dir / "result.json"
    if not details_path.is_file():
        return None
    details = load_case_details(case_dir)
    composition = details.get("document_composition") or {}
    if composition.get("status") != "COMPOSED":
        return None
    from rdflib import URIRef
    from text2shacl.generation.artifact_lineage import graph_digest
    iri_map = composition.get("iri_map") or {}
    group_of = {c: g for g in composition.get("groups") or [] for c in g["contributions"]}
    merged = {c for p in composition.get("property_shapes") or [] if len(p["contributions"]) > 1
              for c in p["contributions"]}
    persisted = {}
    for path in sorted((case_dir / "trace" / "artifacts").glob("*.ttl")):
        graph = _load_graph(path)
        if graph is not None:
            persisted.setdefault(graph_digest(graph), graph)
    out = {}
    for item in details.get("contributions") or []:
        cid, root = item.get("constraint_id"), item.get("root_shape_iri")
        if not root:
            continue
        composed_root = iri_map.get(root, root)
        if shape is None or (URIRef(composed_root), None, None) not in shape:
            out[cid] = {"graph": None, "root": None, "source": None, "reason": "COMPOSED_ROOT_ABSENT"}
            continue
        digest = (item.get("selection") or {}).get("artifact_digest")
        group = group_of.get(cid) or {}
        if digest in persisted and (URIRef(root), None, None) in persisted[digest]:
            out[cid] = {"graph": persisted[digest], "root": root, "source": "DIGEST_MATCHED", "reason": None}
        elif group and not group.get("consolidated") and cid not in merged:
            out[cid] = {"graph": shape, "root": composed_root, "source": "COMPOSED_ROOT", "reason": None}
        else:
            out[cid] = {"graph": None, "root": None, "source": None,
                        "reason": "CONTRIBUTION_NOT_PERSISTED_AND_CONSOLIDATED"}
    return out
