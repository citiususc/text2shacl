"""Which artifact is in force for a constraint, and how artifacts are told apart.

Neutral ground shared by the validator and the integrator, so the two can never
disagree on which artifact a constraint stands for: a correction holding an
artifact supersedes the generated artifact it corrects (also when a later
corrector run only carried it forward); otherwise the generated artifact is in
force. Nothing here mutates either one — the original stays in the state.

It also holds the identities the document stages share: an artifact's exact
identity (``artifact_digest``: rdflib's canonical graph digest — independent of
triple order, blank-node labels and prefix bindings, changed by any triple,
literal lexical form, datatype or language tag), the binding of an approval to it
(``approval_binding``), which IRIs an
artifact generated (``text2shacl.shacl.profiles.generated_iris``, read by the integrator and re-read by
the final document validator) and a graph's semantic digest (``graph_digest``).
"""

from __future__ import annotations

import hashlib
import json
from typing import Optional

from rdflib import Graph, URIRef
from rdflib.compare import to_isomorphic

from text2shacl.generation.sparql.compiler import artifact_query
from text2shacl.workflows.state import ConstraintArtifact

_RESULT_FIELDS = ("artifact", "used_iris", "supporting_fact_ids")


def query_sha256(artifact: Optional[ConstraintArtifact]) -> Optional[str]:
    """SHA-256 of a SHACL-SPARQL artifact's query; None for a Core artifact or none."""
    query = artifact_query(artifact) if artifact else None
    return hashlib.sha256(query.encode("utf-8")).hexdigest() if query is not None else None


def correction_version(correction) -> Optional[str]:
    """The identity of a correction's implementation, the one that decides what must be checked again: its
    artifact's exact RDF content (the query included: ``artifact_digest``), the interpretation it declares and the IRIs
    and facts it rests on. Any change — another query, or the same query with another interpretation — is another
    version; None without a corrected artifact. A validation (``correction_version``) and a critique
    (``trace.reevaluated_correction_version``) record the version they are about; an approval stands only for it."""
    if correction is None or correction.get("artifact") is None:
        return None
    material = {"artifact_digest": artifact_digest(correction["artifact"]),
                "interpretation": correction.get("interpretation"),
                "used_iris": correction.get("used_iris"), "supporting_fact_ids": correction.get("supporting_fact_ids")}
    return hashlib.sha256(json.dumps(material, sort_keys=True, ensure_ascii=False, default=str)
                          .encode("utf-8")).hexdigest()


def effective_artifact(generated: Optional[ConstraintArtifact], correction=None) -> Optional[ConstraintArtifact]:
    """The artifact in force: the correction's when it holds one, else the generated one."""
    if correction is not None and correction.get("artifact") is not None:
        return correction["artifact"]
    return generated


def artifact_problem(artifact: Optional[ConstraintArtifact], constraint_id: str, *, rooted: bool = False) -> Optional[str]:
    """Why ``artifact`` cannot stand for ``constraint_id``, or None: ``artifact_constraint_mismatch`` — it is
    another constraint's; ``invalid_artifact_graph`` — it has no RDF graph or (``rooted``: the artifact selected for the
    document) its graph does not hold its root shape. None for no artifact at all (absence is not an inconsistency)."""
    if artifact is None:
        return None
    if artifact.get("constraint_id") != constraint_id:
        return "artifact_constraint_mismatch"
    graph, root = artifact.get("graph"), artifact.get("root_shape_iri")
    if not isinstance(graph, Graph) or not root:
        return "invalid_artifact_graph"
    if rooted and (URIRef(root), None, None) not in graph:
        return "invalid_artifact_graph"
    return None


def artifact_digest(artifact: Optional[ConstraintArtifact]) -> Optional[str]:
    """The identity of an artifact's RDF content (``graph_digest``), for provenance; None for none."""
    graph = (artifact or {}).get("graph")
    return graph_digest(graph) if isinstance(graph, Graph) else None


def admitted_direct_feature(grounding) -> Optional[str]:
    """The Direct feature a DIRECT_SYNTHESIS_REQUIRED grounding was admitted for (its reason's ``feature``), the
    one definition every provenance record carries; None for any other grounding. Read for provenance only."""
    if (grounding or {}).get("status") != "DIRECT_SYNTHESIS_REQUIRED":
        return None
    return ((grounding or {}).get("reason") or {}).get("feature")


# An approval is bound to the exact artifact it approved (its ``artifact_digest``, recorded by the Validator).
APPROVAL_NOT_BOUND, ARTIFACT_IDENTITY_MISMATCH = "approval_not_bound", "artifact_identity_mismatch"


def approval_binding(digest: Optional[str], artifact: Optional[ConstraintArtifact], *, corrected: bool = False) -> Optional[str]:
    """Whether a record's ``artifact_digest`` (a validation's, made when the Validator judged the artifact; or an
    integration entry's, the Integrator having verified that one) binds it to exactly ``artifact``: None when it does;
    ``approval_not_bound`` when the record carries no digest (a legacy state: mode, lineage and input never
    stand in for the exact artifact); ``artifact_identity_mismatch`` when it names another graph. The same rule for every
    generation mode, corrected or not (``corrected`` only says which artifact of the lineage this is)."""
    if digest is None:
        return APPROVAL_NOT_BOUND
    return None if digest == artifact_digest(artifact) else ARTIFACT_IDENTITY_MISMATCH


def effective_result(result, correction=None):
    """A synthesis result as later stages see it: when a correction holds an
    artifact, that artifact and the IRIs and facts the correction declared —
    and the interpretation it declares, when it repaired one."""
    if correction is None or correction.get("artifact") is None or result["status"] != "GENERATED":
        return result
    effective = {**result, **{key: correction[key] for key in _RESULT_FIELDS}}
    if correction.get("interpretation") is not None:
        effective["interpretation"] = correction["interpretation"]
    return effective


def graph_digest(graph: Graph) -> str:
    """A digest of a graph's RDF content, independent of blank node labels and
    triple order. rdflib's canonical isomorphic hash is a sum of per-triple
    SHA-256 values and may exceed 256 bits, so its decimal form is hashed once
    more to a fixed 64 hex digits. The empty graph's digest is all zeros."""
    canonical = to_isomorphic(graph).graph_digest()
    return hashlib.sha256(str(canonical).encode("ascii")).hexdigest() if canonical else "0" * 64
