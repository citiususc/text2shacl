"""IntegratorAgent: a requirement's approved artifacts as one RDF graph, and its report.

The first stage that looks at the document rather than one constraint. Pure and
deterministic, no model: for each AtomicConstraint, in the decomposer's order,
it resolves the artifact in force (``artifact_lineage.effective_artifact``,
shared with the validator), checks that the latest validation and critique are
about that very artifact, asks ``critic_validation.is_approved`` whether it may
enter, checks that no two artifacts own the same generated IRI, and merges the
approved ones — blank nodes standardized apart per artifact.

Complete-only. The reference is ``state.constraints``, every AtomicConstraint
the decomposer produced, not the artifacts that happen to reach this stage — but
a constraint the Semantic Grounder decided NO_CONSTRAINT (a valid
statement with nothing to enforce) is expected to have no artifact: its entry is
NO_CONSTRAINT, never a failure; when every constraint is one, the document is
COMPLETE and empty. The document is COMPLETE, and emitted, only when
every other one has an approved artifact and the merged graph holds each one's
root shape (coverage by
constraint id and provenance, never by a count of RDF nodes: one structure may
serve several constraints). Otherwise it is INCOMPLETE and nothing is emitted:
an approved artifact of an incomplete document is reported, never emitted.

It never generates, corrects, revalidates, reinterprets, chooses prefixes,
serializes or writes files. Integration scope is one request: a shape IRI owned
twice is a hard failure, never renamed (identities across requests are not
guaranteed yet).

Integration may assemble approved semantics; it may not choose new
semantics. Each constraint resolves to at most one selected artifact, the one in
force when its route approved it (a correction supersedes its predecessor only
through its recorded lineage and its own approval); chronology never decides.
A state that contradicts itself — another constraint's artifact, an artifact
without a graph or (selected) without its root, a correction of a compiled
artifact or one that changes the root or generation mode, two records for one
constraint — is an explicit IntegrationFailure, never a selection and never a
reason to reroute. The union is lossless: blank nodes are standardized apart per
artifact, generated IRIs are owned once, and no shape triple is shared by two
artifacts (``assembly_not_lossless`` otherwise; an identical vocabulary triple
is kept once, RDF set semantics, and counted in ``shared_triples``).
Every entry records why its artifact was selected (``selection_reason``) and
which artifact it is (``artifact_digest``); the report's ``assembly`` is the
manifest of the union. An approval is bound to the exact artifact: the
validation's ``artifact_digest`` (recorded by the Validator on the artifact it
judged) must be the digest of the artifact in force — another graph with the same
mode and lineage is ``artifact_identity_mismatch``; a validation without one (a
legacy state without a digest) approves nothing (``approval_not_bound``).
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Set

from rdflib import BNode, Graph, URIRef

from text2shacl.text.bounds import bounded_join
from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.generation.artifact_lineage import (
    APPROVAL_NOT_BOUND,
    ARTIFACT_IDENTITY_MISMATCH,
    admitted_direct_feature,
    approval_binding,
    artifact_digest,
    artifact_problem,
    effective_artifact,
    graph_digest,
    correction_version,
    query_sha256,
)
from text2shacl.generation.critic.validation import CRITIC_REVIEWED_MODES, is_approved
from text2shacl.shacl.target_specs import root_target
from text2shacl.workflows.state import (
    ALL_GENERATION_MODES,
    IR_FREE_MODE,
    ConstraintIntegrationEntry,
    IntegrationError,
    IntegrationResult,
    WorkflowState,
    TargetSpec,
)
from text2shacl.shacl.profiles import generated_iris

_VALID = ("VALID", "VALID_WITH_WARNINGS")
# Compiled artifacts are never corrected: a correction of one is an inconsistent lineage.
COMPILED_MODES = ("COMPILED_CORE", "COMPILED_SPARQL")
# Why the selected artifact of a constraint is the one it is. Per generation mode, never a global ranking:
# the route is fixed upstream; the reason only names which approved artifact of that route is in force.
_SELECTION_REASONS = {"COMPILED_CORE": "approved_compiled_core", "COMPILED_SPARQL": "approved_compiled_sparql",
                      "SYNTHESIZED_FROM_REQUIREMENT": "approved_direct"}
_CORRECTED_SELECTION_REASONS = {"SYNTHESIZED_FROM_REQUIREMENT": "approved_corrected_direct"}
# The selection reason of an artifact admitted by an admission policy instead of a Generation verdict (a workflow
# without Generation validation, ``without_correction``): admitted by the cross-cutting safety checks only.
ADMITTED_WITHOUT_VALIDATION = "admitted_without_generation_validation"


def selection_reason(artifact, corrected: bool) -> str:
    """The selection reason of an approved artifact in force: its generation mode, corrected or not."""
    mode = artifact["generation_mode"]
    table = _CORRECTED_SELECTION_REASONS if corrected else _SELECTION_REASONS
    return table.get(mode) or f"approved_{'corrected_' if corrected else ''}{str(mode).lower()}"


class IntegrationFailure(Exception):
    def __init__(self, error_type: str, message: str, constraint_id: Optional[str] = None):
        super().__init__(message)
        self.type, self.constraint_id = error_type, constraint_id


def _index(items, what: str) -> Dict[str, dict]:
    indexed: Dict[str, dict] = {}
    for item in items or []:
        if item["constraint_id"] in indexed:
            raise IntegrationFailure("duplicate_artifact" if what == "artifact" else "duplicate_constraint_id",
                                     f"two {what}s for one constraint", item["constraint_id"])
        indexed[item["constraint_id"]] = item
    return indexed


def generated_artifacts(state) -> Dict[str, dict]:
    """The generated artifact of each constraint, whichever route made it (one at most)."""
    found = [*(state.get("core_artifacts") or []), *(state.get("sparql_artifacts") or []),
             *(r["artifact"] for r in state.get("direct_sparql_synthesis_results") or [] if r["status"] == "GENERATED"),
             *(r["artifact"] for r in state.get("ir_free_generation_results") or [] if r["status"] == "GENERATED")]
    return _index(found, "artifact")


def owned_iris(artifact) -> Set[str]:
    """The IRIs an artifact generated (``text2shacl.shacl.profiles.generated_iris``) and the
    shapes its shape map names. Domain IRIs are never owned."""
    return generated_iris(artifact["graph"], artifact["root_shape_iri"]) | {
        node["shape_iri"] for node in artifact["shape_nodes"]}


def standardize_apart(artifact, constraint_id: str) -> Graph:
    """The artifact's triples with each blank node renamed from (constraint, root,
    label): stable, order-independent, never shared with another artifact.
    IRIs and literals are untouched, so the result is isomorphic to the artifact."""
    scope = f"{constraint_id}\n{artifact['root_shape_iri']}\n"

    def term(value):
        if isinstance(value, BNode):
            return BNode("b" + hashlib.sha256((scope + str(value)).encode("utf-8")).hexdigest()[:32])
        return value

    graph = Graph()
    for triple in artifact["graph"]:
        graph.add(tuple(term(value) for value in triple))
    return graph


def _check_collisions(artifacts: Dict[str, dict]):
    """No artifact may own, or even name, an IRI another artifact generated."""
    owned = {cid: owned_iris(artifact) for cid, artifact in artifacts.items()}
    named = {cid: {str(t) for triple in artifact["graph"] for t in triple if isinstance(t, URIRef)}
             for cid, artifact in artifacts.items()}
    order = list(artifacts)
    for i, first in enumerate(order):
        for second in order[i + 1:]:
            shared = sorted((owned[first] & (owned[second] | named[second])) | (owned[second] & named[first]))
            if shared:
                raise IntegrationFailure("shape_iri_collision",
                                         f"{first} and {second} both use generated IRIs: {bounded_join(shared, 3)}",
                                         second)


def _target(artifact) -> Optional[TargetSpec]:
    return root_target(artifact["graph"], URIRef(artifact["root_shape_iri"]))


class _Constraint:
    """What the state says about one constraint, checked for consistency."""

    def __init__(self, constraint_id, generated, correction, validation, critique, direct, plan,
                 grounding, failure=None, admission=None):
        self.id = constraint_id
        self.generated, self.correction, self.validation, self.critique = generated, correction, validation, critique
        self.direct, self.plan, self.grounding = direct, plan, grounding
        # Where the orchestrator stopped this constraint (a model failure, or context it never got).
        self.failure = failure
        self.corrected = bool(correction and correction.get("artifact") is not None)
        if self.corrected and generated is None:
            raise IntegrationFailure("inconsistent_correction_lineage", "a correction of no generated artifact",
                                     constraint_id)
        # Every artifact the state holds for this constraint is this constraint's, with a graph.
        for candidate in (generated, correction.get("artifact") if self.corrected else None):
            problem = artifact_problem(candidate, constraint_id)
            if problem:
                raise IntegrationFailure(problem, f"the {'corrected' if candidate is not generated else 'generated'} "
                                                  f"artifact cannot stand for this constraint", constraint_id)
        if self.corrected:
            successor = correction["artifact"]
            if generated["generation_mode"] in COMPILED_MODES:
                raise IntegrationFailure("inconsistent_correction_lineage", "a compiled artifact is never corrected",
                                         constraint_id)
            if (successor["generation_mode"], successor["root_shape_iri"]) != (generated["generation_mode"],
                                                                               generated["root_shape_iri"]):
                raise IntegrationFailure("inconsistent_correction_lineage", "a correction keeps its predecessor's "
                                         "generation mode and root shape", constraint_id)
        self.artifact = effective_artifact(generated, correction)
        self.original_sha, self.effective_sha = query_sha256(generated), query_sha256(self.artifact)
        lineage = (correction.get("trace") or {}).get("lineage") or [] if self.corrected else []
        self.correction_count = len(lineage) - 1 if self.corrected else 0
        if self.corrected and (len(lineage) < 2 or lineage[0] != self.original_sha
                               or lineage[-1] != self.effective_sha):
            raise IntegrationFailure("inconsistent_correction_lineage",
                                     "the correction's lineage does not lead from the generated query to the one "
                                     "in force", constraint_id)
        validated = validation is not None and validation.get("status") != "NOT_APPLICABLE"
        # The version of the correction in force (None: not corrected); a verdict about another is stale.
        self.version = correction_version(correction) if self.corrected else None
        if validated and (self.artifact is None or validation.get("generation_mode") != self.artifact["generation_mode"]
                          or validation.get("artifact_query_sha256") != self.effective_sha
                          or (self.corrected and validation.get("correction_version") != self.version)):
            raise IntegrationFailure("validation_artifact_mismatch",
                                     "the latest validation is not about the artifact in force", constraint_id)
        # The approval rests on the validation of the EXACT artifact in force (its artifact_digest, recorded by
        # the Validator when it judged it). Integration verifies the binding; it never creates one.
        binding = approval_binding(validation.get("artifact_digest"), self.artifact, corrected=self.corrected) \
            if validated else None
        if binding == ARTIFACT_IDENTITY_MISMATCH:
            raise IntegrationFailure("artifact_identity_mismatch", "the latest validation was made on another graph "
                                     "of this artifact (same mode and lineage, another digest)", constraint_id)
        # An admission policy (``integrate(admission=...)``) stands where the Generation verdicts would: none exist.
        self.admission = None
        if admission is not None:
            if validated or critique is not None or self.corrected:
                raise IntegrationFailure("inconsistent_state", "a Generation verdict or correction in a workflow "
                                                               "without Generation validation", constraint_id)
            self.admission = admission(constraint_id, self.artifact) if self.artifact is not None else None
        self.unbound = admission is None and binding == APPROVAL_NOT_BOUND and is_approved(validation, critique)
        self.approved = self.artifact is not None and (bool(self.admission and self.admission["safe"])
                                                       if admission is not None
                                                       else is_approved(validation, critique) and binding is None)
        if self.approved and artifact_problem(self.artifact, constraint_id, rooted=True):
            raise IntegrationFailure("invalid_artifact_graph", "the approved artifact's graph does not hold its root "
                                     "shape", constraint_id)
        if self.approved and admission is None and self.artifact["generation_mode"] in CRITIC_REVIEWED_MODES:
            reevaluated = (critique.get("trace") or {}).get("reevaluated_query_sha256")
            if (self.corrected and (reevaluated != self.effective_sha or (critique.get("trace") or {}).get(
                    "reevaluated_correction_version") != self.version)) or \
                    (not self.corrected and reevaluated not in (None, self.effective_sha)):
                raise IntegrationFailure("critique_artifact_mismatch",
                                         "the approving critique is not about the artifact in force", constraint_id)
        self.target = _target(self.artifact) if self.artifact else None
        if self.approved:
            expected = plan.get("target") if plan else (direct or {}).get("target")
            if self.target is None or self.target != expected:
                raise IntegrationFailure("validation_artifact_mismatch",
                                         f"the artifact's target {self.target} is not the verified target "
                                         f"{expected}", constraint_id)
        terminal_failure = any((r or {}).get("status") == "FAILED" for r in (direct,))
        self.attempted = self.generated is not None or terminal_failure or failure is not None
        self.selection_reason = (ADMITTED_WITHOUT_VALIDATION if admission is not None else
                                 selection_reason(self.artifact, self.corrected)) if self.approved else None
        self.digest = artifact_digest(self.artifact)

    def outcome(self):
        """(entry status, reason) when not approved: the most downstream reason the state has;
        an execution failure first (it is why the later records are missing). A NO_CONSTRAINT grounding: nothing
        to enforce, by decision."""
        if (self.grounding or {}).get("status") == "NO_CONSTRAINT" and self.generated is None \
                and self.failure is None:
            return "NO_CONSTRAINT", "no_enforceable_constraint"
        if self.failure is not None:
            return ("NOT_APPROVED" if self.generated is not None else "FAILED"), self.failure["reason_code"]
        if self.generated is not None:
            return "NOT_APPROVED", self._not_approved_reason()
        if self.attempted:
            failed = next(r for r in (self.direct,) if (r or {}).get("status") == "FAILED")
            return "FAILED", failed.get("reason_code") or "generation_failed"
        pending = any((r or {}).get("status") == "RETRIEVE_MORE_CONTEXT" for r in (self.direct,
                                                                                    self.grounding))
        if pending:
            return "NO_ARTIFACT", "pending_context"
        if (self.grounding or {}).get("status") == "DIRECT_SYNTHESIS_REQUIRED":
            return "NO_ARTIFACT", (self.grounding.get("reason") or {}).get("reason_code") or "direct_synthesis_required"
        if self.plan is not None:
            return "NO_ARTIFACT", "generation_failed"
        return "NO_ARTIFACT", "not_processed"

    def _not_approved_reason(self) -> str:
        if self.admission is not None:
            return "admission_safety_failed"
        if self.unbound:
            return APPROVAL_NOT_BOUND  # An approving verdict not bound to an exact artifact (a legacy state)
        if self.corrected:
            return "correction_exhausted"
        if (self.correction or {}).get("status") == "FAILED":
            return self.correction.get("reason_code") or "correction_failed"
        critique = self.critique or {}
        if critique.get("status") == "REJECTED":
            return (critique.get("category") or "rejected").lower()
        if critique.get("status") == "RETRIEVE_MORE_CONTEXT":
            return "critique_requires_context"
        validation = self.validation or {}
        if validation.get("status") is None:
            return "not_validated"
        if validation["status"] not in _VALID:
            return "validation_failed"
        if self.artifact["generation_mode"] in CRITIC_REVIEWED_MODES:
            return "not_criticised"
        return "not_semantically_verified"


def integrate(state, admission=None) -> IntegrationResult:
    """The integration of a state: COMPLETE (every AtomicConstraint approved,
    the document emitted) or INCOMPLETE (nothing emitted). Raises IntegrationFailure.

    ``admission`` (None in ``full``): for a workflow with no Generation validation (``without_correction``), what admits
    an artifact instead of the Generation verdicts — ``admission(state, constraint_id, artifact)`` -> ``{"safe",
    "checks", "failed"}`` (the cross-cutting safety checks, ``validator.safety_checks``). Its record joins the entry;
    an admitted artifact is selected as ADMITTED_WITHOUT_VALIDATION. Nothing else changes: complete-only, lossless."""
    constraints, validations = state.get("constraints"), state.get("constraint_validations")
    if constraints is None or validations is None:
        raise IntegrationFailure("missing_input", "the state lacks constraints or validation results")
    order = [c["constraint_id"] for c in constraints]
    if len(set(order)) != len(order):
        raise IntegrationFailure("duplicate_constraint_id", "a constraint id occurs twice",
                                 next(i for i in order if order.count(i) > 1))
    generated = generated_artifacts(state)
    indexes = [_index(state.get(key), what) for key, what in (
        ("constraint_corrections", "correction"), ("constraint_validations", "validation"),
        ("constraint_critiques", "critique"),
        ("direct_sparql_synthesis_results", "direct synthesis result"), ("semantic_groundings", "grounding"),
        ("constraint_execution_failures", "execution failure"))]
    corrections, by_validation, critiques, directs, groundings, failures = indexes
    # An IR-free generation result (ablation workflows) stands where a direct synthesis result would: the record of a
    # generated artifact with no plan, its target and its failure. A constraint never has both.
    ir_free = _index(state.get("ir_free_generation_results"), "IR-free generation result")
    both = sorted(set(ir_free) & set(directs))
    if both:
        raise IntegrationFailure("inconsistent_state", "a constraint with both a direct synthesis and an IR-free "
                                                       "generation", both[0])
    directs = {**directs, **ir_free}
    plans = {r["constraint_id"]: r["plan"] for r in state.get("constraint_plans") or [] if r["status"] == "PLANNED"}
    strays = sorted(set(generated) - set(order))
    if strays:
        raise IntegrationFailure("missing_input", "an artifact of no known constraint", strays[0])
    admit = (lambda cid, artifact: admission(state, cid, artifact)) if admission is not None else None
    items = [_Constraint(cid, generated.get(cid), corrections.get(cid), by_validation.get(cid), critiques.get(cid),
                         directs.get(cid), plans.get(cid), groundings.get(cid),
                         failures.get(cid), admit) for cid in order]

    approved = [item for item in items if item.approved]
    _check_collisions({item.id: item.artifact for item in approved})
    # A NO_CONSTRAINT constraint is expected to contribute nothing.
    inert = [item.id for item in items if item.outcome()[0] == "NO_CONSTRAINT" and not item.approved]
    expected, approved_ids = [cid for cid in order if cid not in inert], [item.id for item in approved]
    # Every expected constraint approved — and, when every constraint is NO_CONSTRAINT, nothing expected at all: a
    # complete, empty document (the requirement states nothing to enforce), never a failure.
    status = "COMPLETE" if (expected and approved_ids == expected) or (not expected and inert) else "INCOMPLETE"
    emit = status == "COMPLETE"
    graph = Graph()
    assembly = {"emitted": emit, "selected_artifacts": 0, "triples_before": 0, "triples_after": 0,
                "shared_triples": 0, "blank_nodes_remapped": 0}
    if emit:
        blank, seen, shape_overlap = set(), set(), []
        owned = set().union(*(owned_iris(item.artifact) for item in approved)) if approved else set()
        for item in approved:
            part = standardize_apart(item.artifact, item.id)
            blank |= {t for triple in part for t in triple if isinstance(t, BNode)}
            assembly["triples_before"] += len(item.artifact["graph"])
            shape_overlap += [s for s, _, _ in (set(part) & seen) if isinstance(s, BNode) or str(s) in owned]
            seen |= set(part)
            graph += part
        assembly.update(selected_artifacts=len(approved), triples_after=len(graph), blank_nodes_remapped=len(blank),
                        shared_triples=assembly["triples_before"] - len(graph))
        # Coverage by provenance: the document holds every constraint's own root shape.
        roots = {URIRef(item.artifact["root_shape_iri"]) for item in approved}
        uncovered = [item.id for item in approved if (URIRef(item.artifact["root_shape_iri"]), None, None) not in graph]
        if len(roots) != len(approved) or uncovered:
            raise IntegrationFailure("coverage_mismatch", "the document does not hold one root shape per constraint",
                                     (uncovered or [None])[0])
        # Lossless: every selected artifact's triples are in the document. An identical vocabulary triple asserted by
        # two artifacts is kept once (RDF set semantics, ``shared_triples``); shape content (a triple about a blank node
        # or a generated IRI) shared by two artifacts would be a merge of their shapes — refused.
        if shape_overlap:
            raise IntegrationFailure("assembly_not_lossless", f"{len(shape_overlap)} shape triple(s) shared by two "
                                     f"selected artifacts")

    entries: List[ConstraintIntegrationEntry] = []
    for item in items:
        if item.approved:
            entry_status, reason = ("INCLUDED", None) if emit else ("APPROVED_NOT_EMITTED", None)
        else:
            entry_status, reason = item.outcome()
        validation, critique = item.validation or {}, item.critique or {}
        entries.append({
            "constraint_id": item.id, "status": entry_status, "approved": item.approved,
            "included": entry_status == "INCLUDED", "attempted": item.attempted,
            "generation_mode": item.artifact["generation_mode"] if item.artifact else None,
            "implementation": item.artifact["implementation"] if item.artifact else None,
            "corrected": item.corrected, "validation_status": validation.get("status"),
            "assurance": validation.get("assurance"), "critique_status": critique.get("status"),
            "failure_category": critique.get("category") if critique.get("status") == "REJECTED" else None,
            "reason_code": reason, "execution_failure": dict(item.failure) if item.failure else None,
            "root_shape_iri": item.artifact["root_shape_iri"] if item.artifact else None,
            "target": item.target,
            "lineage": {"corrected": item.corrected, "original_query_sha256": item.original_sha,
                        "corrected_query_sha256": item.effective_sha if item.corrected else None,
                        "correction_count": item.correction_count},
            # Why this artifact is the constraint's selection (None when not approved), and which one it is.
            "selection_reason": item.selection_reason, "artifact_digest": item.digest,
            # The Direct feature a SYNTHESIZED_FROM_REQUIREMENT artifact was admitted for (the grounding's,
            # carried, never re-decided); None for every other route — never authority for a structured one.
            "admitted_direct_feature": admitted_direct_feature(item.grounding)
            if (item.artifact or {}).get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT" else None,
            # Only under an admission policy: the safety checks that admitted (or refused) the artifact.
            **({"admission": item.admission} if admission is not None else {})})

    total = len(items)

    def share(count):
        return count / total if total else 0.0

    included = [e for e in entries if e["included"]]
    counts = {"attempted_constraints": sum(i.attempted for i in items),
              "generated_artifacts": sum(i.generated is not None for i in items),
              "validated_artifacts": sum((i.validation or {}).get("status") in _VALID for i in items),
              "approved_constraints": len(approved), "integrated_constraints": len(included)}
    report = {
        "total_constraints": total, **counts,
        "corrected_constraints": sum(i.corrected for i in items),
        "corrections_approved": sum(i.corrected and i.approved for i in items),
        "corrections_not_approved": sum(i.corrected and not i.approved for i in items),
        "coverage": {"attempt": share(counts["attempted_constraints"]),
                     "artifact": share(counts["generated_artifacts"]),
                     "validated": share(counts["validated_artifacts"]),
                     "approved": share(counts["approved_constraints"]),
                     "integrated": share(counts["integrated_constraints"])},
        "by_generation_mode": {mode: {"generated": sum(i.generated is not None and i.artifact["generation_mode"] == mode
                                                       for i in items),
                                      "approved": sum(i.approved and i.artifact["generation_mode"] == mode for i in items),
                                      "integrated": sum(e["generation_mode"] == mode for e in included)}
                               for mode in ALL_GENERATION_MODES
                               # the ablations' mode only where it occurs: full's report is unchanged
                               if mode != IR_FREE_MODE or any(i.generated is not None
                                                              and i.artifact["generation_mode"] == mode
                                                              for i in items)},
        "document_complete": status == "COMPLETE",
        "expected_constraint_ids": expected,
        "no_constraint_ids": inert,
        "approved_constraint_ids": approved_ids,
        "missing_constraint_ids": [cid for cid in expected if cid not in approved_ids],
        "approved_but_not_emitted_ids": [e["constraint_id"] for e in entries if e["status"] == "APPROVED_NOT_EMITTED"],
        "shape_iris": {e["constraint_id"]: e["root_shape_iri"] for e in included},
        "targets": {e["constraint_id"]: e["target"] for e in included},
        "assembly": assembly,
        "entries": entries,
    }
    return {"status": status, "graph": graph, "graph_digest": graph_digest(graph),
            "document_complete": status == "COMPLETE", "report": report}


class IntegratorAgent(Agent[WorkflowState]):
    """State -> ``integration_result`` (the graph and its report), or
    ``integration_error`` for a state that cannot be assembled. An INCOMPLETE
    document is a result, not an error. There is no policy: integration is
    always complete-only. ``admission``: see ``integrate`` (None: the Generation verdicts approve, as ever)."""

    name = "integrator"

    def __init__(self, *, admission=None):
        self.admission = admission

    def __call__(self, state: WorkflowState) -> dict:
        try:
            result = integrate(state, self.admission)
        except IntegrationFailure as failure:
            return self._failed(failure.type, str(failure), failure.constraint_id)
        except Exception as exc:
            return self._failed("internal_integration_error", f"{type(exc).__name__}: {exc}", None)
        report = result["report"]
        logger.info(f"[integrate] {result['status']}: {report['integrated_constraints']} of "
                    f"{report['total_constraints']} constraints, digest {result['graph_digest'][:12]}")
        return {"integration_result": result}

    @staticmethod
    def _failed(error_type: str, message: str, constraint_id: Optional[str]) -> dict:
        error: IntegrationError = {"type": error_type, "message": message, "constraint_id": constraint_id}
        logger.warn(f"[integrate] failed ({constraint_id or 'all constraints'}): {error_type}: {message}")
        return {"integration_result": None, "integration_error": error}
