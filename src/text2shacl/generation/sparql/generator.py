"""SparqlGeneratorAgent: a SPARQL plan, compiled to a SHACL-SPARQL constraint (COMPILED_SPARQL).

Deterministic, no model. The plan keeps the grounded meaning itself (the Core
branch gets a lowered plan instead: there IF_THEN is already OR(NOT c, d), here
it is still IF_THEN), and ``compile_violation`` (``sparql_compilation``) turns
it into the violation pattern V(e). The constraint is then
``SELECT DISTINCT $this WHERE { V(root) }``: one result per violating focus
node, checked here against the shared safety inspection before it is wrapped.

it compiles the plans of a structured non-Core meaning the compiler declares compiled (REQUIRES_SPARQL),
and a Core meaning by preference (SPARQL_BY_PREFERENCE: the request's planning guidance chose it, or a test). A failure here is
the compiled route's own stop: the planner chose this route from the compiler's declaration, so a declared construct
it cannot compile is a defect, never a reason to synthesize and stops the compiled route.
"""

from __future__ import annotations

from typing import Optional, Set

from rdflib import RDF, RDFS

from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.inference.agent_io import requirement_key
from text2shacl.generation.sparql.compiler import (
    CompilationFailure,
    build_sparql_artifact,
    compile_violation,
    indent_lines,
)
from text2shacl.generation.sparql.inspection import (
    inspect_sparql_query,
    sparql_parse_error,
)
from text2shacl.shacl.target_specs import is_target_spec
from text2shacl.workflows.state import (
    VALUE_DATATYPE_IRIS,
    ArtifactGenerationError,
    ConstraintArtifact,
    WorkflowState,
)
from text2shacl.config.request_sections import generation_options

def _allowed_iris(constraint) -> Set[str]:
    """Every IRI a query for this constraint may contain."""
    allowed = {str(RDF.type), str(RDFS.subClassOf), *VALUE_DATATYPE_IRIS.values()}

    def visit(node):
        if isinstance(node, dict):
            if "property_iri" in node:
                allowed.add(node["property_iri"])
            if "class_iri" in node:
                allowed.add(node["class_iri"])
            if "iri" in node:  # a SemanticIriValue (REQUIRED_VALUE, VALUE_IN)
                allowed.add(node["iri"])
            for key in ("declared_properties", "ignored_properties"):  # CLOSED: the properties it allows
                allowed.update(node.get(key) or ())
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(constraint["expression"])
    return allowed


def compile_query(constraint) -> str:
    """The SHACL-SPARQL SELECT for a grounded constraint, checked: parseable,
    a plain SELECT of $this, no forbidden form, only the constraint's IRIs."""
    lines = ["SELECT DISTINCT $this", "WHERE {", *indent_lines(compile_violation(constraint["expression"])), "}"]
    query = "\n".join(lines) + "\n"
    inspection = inspect_sparql_query(query)
    if inspection["forbidden"] or not query.startswith("SELECT DISTINCT $this\n"):
        raise CompilationFailure("query_compilation_error",
                                 f"the query uses forbidden forms: {inspection['forbidden']}")
    strangers = sorted(set(inspection["iris"]) - _allowed_iris(constraint))
    if strangers:
        raise CompilationFailure("query_compilation_error", f"the query names IRIs outside the constraint: {strangers}")
    error = sparql_parse_error(query)
    if error:
        raise CompilationFailure("query_parse_error", error)
    return query


def generate_sparql_artifact(plan, shape_namespace: str, requirement: str,
                             shape_prefix: Optional[str] = None) -> ConstraintArtifact:
    """One SPARQL ``ConstraintPlan`` as a ``ConstraintArtifact``. Raises CompilationFailure."""
    sparql_plan = plan.get("sparql_plan") if plan.get("implementation") == "SPARQL" else None
    constraint = (sparql_plan or {}).get("semantic_constraint")
    target = (sparql_plan or {}).get("target") or {}
    if not isinstance(constraint, dict) or not isinstance(constraint.get("expression"), dict):
        raise CompilationFailure("invalid_sparql_plan", "not a SPARQL plan with a semantic constraint")
    if not is_target_spec(target) or target != plan.get("target"):
        raise CompilationFailure("invalid_sparql_plan", f"unsupported or inconsistent target {target!r}")
    return build_sparql_artifact(plan["constraint_id"], target, compile_query(constraint),
                                 "COMPILED_SPARQL", plan["planning_reasons"], shape_namespace, requirement,
                                 shape_prefix)


class SparqlGeneratorAgent(Agent[WorkflowState]):
    """SPARQL plans -> SHACL-SPARQL artifacts (COMPILED_SPARQL), deterministically. CORE,
    SKIPPED plans are left alone. Reads ``constraint_plans`` and,
    from the request, only the shape namespace, prefix and requirement identity."""

    name = "sparql_generator"

    def __call__(self, state: WorkflowState) -> dict:
        results, request = state.get("constraint_plans"), state.get("request")
        if results is None or request is None:
            return self._failed("missing_input", "the state lacks constraint plans or the request", None)
        plans = [r["plan"] for r in results if r["status"] == "PLANNED" and r["plan"]["implementation"] == "SPARQL"]
        if not plans:
            return {"sparql_artifacts": []}
        generation = generation_options(request.options)
        namespace = generation.get("shape_namespace") or ""
        if not namespace:
            return self._failed("missing_shape_namespace",
                                "the request's generation options carry no shape_namespace", None)
        artifacts = []
        for plan in plans:
            try:
                artifacts.append(generate_sparql_artifact(plan, namespace, requirement_key(request),
                                                          generation.get("shape_prefix") or None))
            except CompilationFailure as failure:
                return self._failed(failure.type, str(failure), plan.get("constraint_id"))
            except Exception as exc:
                return self._failed("internal_generation_error", f"{type(exc).__name__}: {exc}",
                                    plan.get("constraint_id"))
            logger.info(f"[sparql] {plan['constraint_id']}: {len(artifacts[-1]['graph'])} triples")
        return {"sparql_artifacts": artifacts}

    @staticmethod
    def _failed(error_type: str, message: str, constraint_id: Optional[str]) -> dict:
        error: ArtifactGenerationError = {"type": error_type, "message": message, "constraint_id": constraint_id}
        logger.warn(f"[sparql] failed ({constraint_id or 'all constraints'}): {error_type}: {message}")
        return {"sparql_artifacts": [], "sparql_generation_error": error}
