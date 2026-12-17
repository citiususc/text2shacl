"""Structural and origin validation of generated artifacts."""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Set

from pyshacl.entrypoints import meta_validate
from rdflib import RDF, RDFS, SH, XSD, BNode, Graph, Literal, URIRef
from rdflib.compare import isomorphic

from text2shacl.understanding.target_provenance import provenance_problem, provenance_summary
from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.inference.agent_io import requirement_key
from text2shacl.generation.direct_sparql.synthesis import (
    InconsistentTarget,
    authorized_term_iris,
    cited_aliases,
    decided_term_gaps,
)
from text2shacl.generation.validation.authority import (
    AUTHORITY_FIELD,
    grounding_authority,
)
from text2shacl.generation.core_generator import generate_core_artifact
from text2shacl.generation.sparql.generator import generate_sparql_artifact
from text2shacl.generation.artifact_lineage import (
    artifact_digest,
    correction_version,
    effective_result,
    query_sha256,
)
from text2shacl.shacl.target_specs import (
    TARGET_DECLARATIONS,
    declared_targets,
    describe_target,
    is_target_spec,
    root_target,
    target_predicate_name,
    target_spec,
)
from text2shacl.generation.sparql.inspection import (
    inspect_sparql_query,
    sparql_parse_error,
)
from text2shacl.workflows.state import (
    IR_FREE_MODE,
    TARGET_KINDS,
    VALUE_DATATYPE_IRIS,
    ConstraintArtifact,
    ConstraintValidationError,
    ConstraintValidationResult,
    WorkflowState,
    SemanticConstraint,
)
from text2shacl.config.request_sections import generation_options

_VOCABULARIES = (str(RDF), str(RDFS), str(SH), str(XSD))
# Which implementation each generation mode may produce.
_MODE_IMPLEMENTATIONS = {"COMPILED_CORE": "CORE", "COMPILED_SPARQL": "SPARQL",
                         "SYNTHESIZED_FROM_REQUIREMENT": "SPARQL"}
# An IR-free artifact (ablation workflows only) may be either; its result says which.
_IR_FREE_IMPLEMENTATIONS = ("CORE", "SPARQL")
# The plan selections each generation mode may come from; a direct synthesis has no plan.
MODE_SELECTIONS = {"COMPILED_CORE": ("CORE",), "COMPILED_SPARQL": ("REQUIRES_SPARQL", "SPARQL_BY_PREFERENCE")}
_REGENERATORS = {"COMPILED_CORE": generate_core_artifact, "COMPILED_SPARQL": generate_sparql_artifact}
_SHAPE_ROLES = ("ROOT", "PROPERTY", "NODE", "LOGICAL", "DECLARED_PROPERTY")
# The generation modes whose artifact is a deterministic compilation of the grounded IR (exact regeneration).
COMPILED_MODES = tuple(_REGENERATORS)


class _Report:
    """The checks of one artifact, and an issue for each WARNING or FAIL."""

    def __init__(self, generation_mode):
        self.checks: List[dict] = []
        self.issues: List[dict] = []
        self.compiled = str(generation_mode).startswith("COMPILED_")

    def add(self, layer, code, status, detail, category=None, expression_path=None, shape_iri=None):
        self.checks.append({"layer": layer, "code": code, "status": status, "detail": detail})
        if status == "FAIL":
            category = category or ("IMPLEMENTATION_BUG" if self.compiled else "SYNTHESIS_ERROR")
        if status in ("FAIL", "WARNING"):
            self.issues.append({"layer": layer, "code": code, "severity": "ERROR" if status == "FAIL" else "WARNING",
                                "category": category, "expression_path": expression_path, "shape_iri": shape_iri,
                                "detail": detail})

    def expect(self, layer, code, ok, detail_ok, detail_fail, category=None):
        self.add(layer, code, "PASS" if ok else "FAIL", detail_ok if ok else detail_fail, category)

    def failed(self, *layers) -> bool:
        return any(c["status"] == "FAIL" and c["layer"] in layers for c in self.checks)


def _short(items: Iterable, limit: int = 5) -> str:
    items = sorted(str(i) for i in items)
    return ", ".join(items[:limit]) + (f" (+{len(items) - limit})" if len(items) > limit else "")


# -- the IR's and the plan's own terms -----------------------------------------------------

def _expression_paths(node, at: str = "$") -> Set[str]:
    paths = {at}
    for n, operand in enumerate(node.get("operands") or []):
        paths |= _expression_paths(operand, f"{at}.operands[{n}]")
    for part in ("condition", "consequence"):
        if isinstance(node.get(part), dict):
            paths |= _expression_paths(node[part], f"{at}.{part}")
    return paths


def _walk(value):
    """Every dict nested in a plan or an expression."""
    if isinstance(value, dict):
        yield value
        for nested in value.values():
            yield from _walk(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _walk(nested)


def formal_iris(plan, semantic: Optional[SemanticConstraint]) -> Set[str]:
    """The IRIs the constraint itself names: its target, the properties and
    classes of its Semantic IR and Core plan, their IRI values (SemanticIriValue,
    CoreIriValue: an ``iri`` key), the properties a CLOSED declares or ignores and
    the datatypes of their literals."""
    found = {(plan.get("target") or {}).get("iri"), *VALUE_DATATYPE_IRIS.values()}
    for node in [*_walk(plan.get("core_plan")), *_walk((semantic or {}).get("expression"))]:
        found |= {node.get(key) for key in ("property_iri", "class_iri", "iri", "datatype_iri")}
        found |= {iri for key in ("declared_properties", "ignored_properties") for iri in node.get(key) or ()}
    return {iri for iri in found if isinstance(iri, str)}


def _vocabulary(iri: str) -> bool:
    return iri.startswith(_VOCABULARIES)


# -- layers --------------------------------------------------------------------------------

def _reachable(graph: Graph, root: URIRef) -> Set:
    reached, queue = {root}, deque([root])
    while queue:
        for value in graph.objects(queue.popleft(), None):
            if isinstance(value, (URIRef, BNode)) and value not in reached:
                reached.add(value)
                queue.append(value)
    return reached


def _path_blank_nodes(graph: Graph):
    """The blank nodes that build a property path (sh:inversePath nodes and
    sequence list cells, as SHACL requires), and what else was found.

    A node reached again while it is still being walked (an ``rdf:rest`` chain returning to one of its own cells,
    or an ``rdf:first`` element containing its own list) is a cyclic path: reported as a problem and not followed, so
    the walk always terminates. A node already accepted by an earlier, finished walk (a list or a tail shared by two
    paths) is legitimate reuse, not a cycle; there is no length limit."""
    allowed, problems = set(), []
    active = set()  # the nodes of the walk in progress

    def visit(node):
        if not isinstance(node, BNode):
            return
        if node in active:
            problems.append(f"a cyclic path structure at {node}")
            return
        if node in allowed:
            return
        predicates = set(graph.predicates(node))
        if predicates == {SH.inversePath} and isinstance(graph.value(node, SH.inversePath), URIRef):
            allowed.add(node)
        elif predicates == {RDF.first, RDF.rest}:
            cell, walked = node, []
            while isinstance(cell, BNode) and set(graph.predicates(cell)) == {RDF.first, RDF.rest}:
                if cell in active:
                    problems.append(f"a cyclic path list at {cell}")
                    break
                active.add(cell)
                walked.append(cell)
                allowed.add(cell)
                visit(graph.value(cell, RDF.first))
                cell = graph.value(cell, RDF.rest)
            else:
                if cell != RDF.nil:
                    problems.append(f"a path list ending in {cell}")
            active.difference_update(walked)
        else:
            problems.append(f"a path node with {_short(predicates)}")

    for path in graph.objects(None, SH.path):
        visit(path)
    return allowed, problems


def _structure(report: _Report, artifact: ConstraintArtifact) -> bool:
    """Layer 1. False when the graph is too broken for the other layers."""
    layer, graph, root = "RDF_STRUCTURE", artifact.get("graph"), artifact.get("root_shape_iri")
    if not isinstance(graph, Graph) or not len(graph):
        report.add(layer, "non_empty_graph", "FAIL", "the artifact has no RDF graph, or an empty one")
        return False
    report.add(layer, "non_empty_graph", "PASS", f"{len(graph)} triples")
    root = URIRef(root) if isinstance(root, str) else None
    if root is None or (root, None, None) not in graph:
        report.add(layer, "root_in_graph", "FAIL", f"the root shape {root} has no triples in the graph")
        return False
    report.add(layer, "root_in_graph", "PASS", str(root))
    report.expect(layer, "root_is_node_shape", (root, RDF.type, SH.NodeShape) in graph,
                  "the root is a sh:NodeShape", "the root is not typed sh:NodeShape")
    targets = [(s, p, o) for p in TARGET_DECLARATIONS for s, o in graph.subject_objects(p)]
    declared = root_target(graph, root) if len(targets) == 1 and targets[0][0] == root else None
    report.expect(layer, "single_target", declared is not None,
                  f"one {target_predicate_name(declared['kind'])}, on the root" if declared else "",
                  f"expected one target IRI ({', '.join(target_predicate_name(k) for k in TARGET_KINDS)}) on the "
                  f"root, found {_short(f'{s} {p} {o}' for s, p, o in targets)}")
    allowed, problems = _path_blank_nodes(graph)
    strays = {t for triple in graph for t in triple if isinstance(t, BNode)} - allowed
    report.expect(layer, "blank_nodes_in_paths", not strays and not problems,
                  f"{len(allowed)} blank nodes, all building property paths",
                  f"blank nodes outside a property path: {_short(problems + [str(b) for b in strays])}")
    unreachable = set(graph.subjects()) - _reachable(graph, root)
    report.expect(layer, "subjects_reachable", not unreachable, "every subject is reachable from the root",
                  f"subjects unreachable from the root: {_short(unreachable)}")
    if any(problem.startswith("a cyclic path") for problem in problems):
        # Rdflib's Turtle serializer does not terminate on a list whose rdf:rest chain loops, and pySHACL refuses
        # it: the graph is too broken for the round trip and the later layers.
        report.add(layer, "turtle_roundtrip", "FAIL", "not attempted: the graph holds a cyclic property path list")
        return False
    try:
        same = isomorphic(graph, Graph().parse(data=graph.serialize(format="turtle"), format="turtle"))
        failure = "the Turtle round trip changes the graph"
    except Exception as exc:
        same, failure = False, f"no Turtle round trip: {type(exc).__name__}: {exc}"
    report.expect(layer, "turtle_roundtrip", same, "serialised as Turtle and parsed back unchanged", failure)
    return True


def _copy(graph: Graph) -> Graph:
    """What pySHACL is given: it adds triples to the graphs it reads (e.g. OWL
    terms during the SHACL-SHACL run), and an artifact must stay untouched."""
    copy = Graph()
    copy += graph
    return copy


def _selects(graph: Graph) -> List:
    return list(graph.objects(None, SH.select))


def _meta(report: _Report, artifact: ConstraintArtifact):
    """Layer 2."""
    layer, graph, root = "SHACL_META", artifact["graph"], URIRef(artifact["root_shape_iri"])
    try:
        conforms, results, _ = meta_validate(_copy(graph))
        violations = [f"{results.value(r, SH.focusNode)} {results.value(r, SH.resultPath)}: "
                      f"{results.value(r, SH.resultMessage)}" for r in results.subjects(RDF.type, SH.ValidationResult)]
        report.expect(layer, "meta_shacl", conforms, "the shapes graph conforms to SHACL-SHACL",
                      f"SHACL-SHACL violations: {_short(violations, 3)}")
    except Exception as exc:
        report.add(layer, "meta_shacl", "FAIL", f"pySHACL cannot read the shapes graph: {type(exc).__name__}: {exc}")
    sparql_triples = list(graph.triples((None, SH.sparql, None))) + list(graph.subjects(RDF.type, SH.SPARQLConstraint))
    if artifact.get("implementation") != "SPARQL":
        report.expect(layer, "no_sparql_constraint", not sparql_triples and not _selects(graph),
                      "a Core artifact without SHACL-SPARQL", "a Core artifact holding a SHACL-SPARQL constraint")
        return
    nodes = list(graph.objects(root, SH.sparql))
    node = nodes[0] if len(nodes) == 1 else None
    selects = _selects(graph)
    form = node is not None and (node, RDF.type, SH.SPARQLConstraint) in graph and len(selects) == 1 \
        and (node, SH.select, selects[0]) in graph and isinstance(selects[0], Literal) \
        and selects[0].datatype in (None, XSD.string) and len(list(graph.subjects(SH.sparql, None))) == 1
    report.expect(layer, "sparql_constraint_form", form,
                  "the root holds one sh:SPARQLConstraint with one sh:select string",
                  "expected one sh:sparql from the root to a sh:SPARQLConstraint with exactly one sh:select string")
    for select in selects:
        query = str(select)
        inspection = inspect_sparql_query(query)
        report.expect(layer, "sparql_select_form", inspection["selects_this"], "a SELECT projecting $this",
                      "the query is not a SELECT projecting $this")
        report.expect(layer, "sparql_forbidden_forms", not inspection["forbidden"], "no forbidden form",
                      f"forbidden forms in the query: {_short(inspection['forbidden'])}", "SAFETY_VIOLATION")
        error = sparql_parse_error(query)
        report.expect(layer, "sparql_parse", error is None, "rdflib parses and prepares the query", str(error))


# The layers that say whether an artifact is structurally usable SHACL — never whether it means the right thing.
STRUCTURAL_LAYERS = ("RDF_STRUCTURE", "SHACL_META")


def structural_validation(artifact: ConstraintArtifact) -> dict:
    """Whether ``artifact`` is structurally usable SHACL: exactly the
    validator's RDF_STRUCTURE and SHACL_META layers (RDF, the root shape and
    its target, reachability, the Turtle round trip, SHACL-SHACL, the
    SHACL-SPARQL form, SELECT form, forbidden forms, parse), nothing semantic —
    no decided terms, cases, critique or profile. ``{"usable", "checks",
    "failed"}``; pure."""
    report = _Report(artifact.get("generation_mode"))
    if _structure(report, artifact):
        _meta(report, artifact)
    failed = [c["code"] for c in report.checks if c["status"] == "FAIL"]
    return {"usable": not failed, "checks": report.checks, "failed": failed}


def structurally_usable(validation) -> Optional[bool]:
    """The structural verdict a full validation record already holds (its
    STRUCTURAL_LAYERS), or None without one."""
    checks = [c for c in (validation or {}).get("checks") or () if c["layer"] in STRUCTURAL_LAYERS]
    if not checks:
        return None
    return not any(c["status"] == "FAIL" for c in checks)


def _direct_origin(report: _Report, artifact: ConstraintArtifact, plan, direct):
    """Layer 3 for SYNTHESIZED_FROM_REQUIREMENT: no plan to compare or recompile;
    the artifact must be its direct synthesis result's, aimed at the settled target."""
    layer, graph, root = "PLAN_CONSISTENCY", artifact["graph"], URIRef(artifact["root_shape_iri"])
    result = (direct or {}).get("result") or {}
    report.expect(layer, "origin_consistent", plan is None and result.get("status") == "GENERATED",
                  "a direct synthesis: a GENERATED result and no ConstraintPlan",
                  "a SYNTHESIZED_FROM_REQUIREMENT artifact needs its GENERATED direct synthesis result and no plan")
    implementation = artifact.get("implementation")
    report.expect(layer, "generation_mode_consistent", implementation == "SPARQL",
                  "SYNTHESIZED_FROM_REQUIREMENT produces SPARQL",
                  f"generation mode SYNTHESIZED_FROM_REQUIREMENT cannot produce {implementation}")
    target = (direct or {}).get("target") or {}
    expected = target_spec(target["kind"], target["iri"]) if is_target_spec(target) else None
    origin = target.get("origin")
    targets = [o for _, o in declared_targets(graph, root)]
    report.expect(layer, "target_matches_origin",
                  expected is not None and root_target(graph, root) == expected and result.get("target") == expected
                  and result.get("target_origin") == origin,
                  f"{describe_target(expected) if expected else None}, the authoritative target ({origin})",
                  f"the root targets {_short(targets)} ({result.get('target_origin')}); the authoritative target "
                  f"is {target.get('iri')} ({origin})")
    linked = result.get("constraint_id") == artifact.get("constraint_id") and result.get("artifact") is not None \
        and [str(q) for q in _selects(result["artifact"]["graph"])] == [str(q) for q in _selects(graph)]
    report.expect(layer, "artifact_result_linkage", linked, "the artifact is its direct synthesis result's",
                  "the artifact is not the one its direct synthesis result holds")
    report.add(layer, "plan_comparison", "NOT_APPLICABLE", "no ConstraintPlan by design")
    report.add(layer, "exact_regeneration", "NOT_APPLICABLE", "SYNTHESIZED_FROM_REQUIREMENT: nothing to regenerate")
    _decided_terms(report, artifact, direct)


def _ir_free_origin(report: _Report, artifact: ConstraintArtifact, plan, ir_free):
    """Layer 3 for GENERATED_WITHOUT_IR (ablation workflows): no plan, no Semantic IR, nothing to regenerate. The
    artifact must be its GENERATED result's, of the implementation the result (and its planned strategy, when one was
    planned) names, aimed at the result's target — the authority's fixed target, or one of its target candidates."""
    layer, graph, root = "PLAN_CONSISTENCY", artifact["graph"], URIRef(artifact["root_shape_iri"])
    result, authority = (ir_free or {}).get("result") or {}, (ir_free or {}).get("authority") or {}
    report.expect(layer, "origin_consistent", plan is None and result.get("status") == "GENERATED" and bool(authority),
                  "an IR-free generation: a GENERATED result, its authority and no ConstraintPlan",
                  "a GENERATED_WITHOUT_IR artifact needs its GENERATED result, its authority and no plan")
    implementation = artifact.get("implementation")
    report.expect(layer, "generation_mode_consistent",
                  implementation in _IR_FREE_IMPLEMENTATIONS and implementation == result.get("implementation"),
                  f"GENERATED_WITHOUT_IR produces {implementation}, as its result says",
                  f"artifact {implementation} for a result of implementation {result.get('implementation')}")
    if result.get("strategy") is not None:
        report.expect(layer, "implementation_matches_strategy", implementation == result["strategy"],
                      f"{implementation}, the planned strategy",
                      f"artifact {implementation} for a planned {result['strategy']} strategy")
    else:
        report.add(layer, "implementation_matches_strategy", "NOT_APPLICABLE", "no strategy was planned")
    fixed = authority.get("target")
    expected = result.get("target") if is_target_spec(result.get("target")) else None
    allowed = ({(fixed["kind"], fixed["iri"])} if fixed else
               {("CLASS", iri) for iri in authority.get("target_candidates") or ()})
    targets = [o for _, o in declared_targets(graph, root)]
    report.expect(layer, "target_matches_origin",
                  expected is not None and root_target(graph, root) == expected
                  and (expected["kind"], expected["iri"]) in allowed,
                  f"{describe_target(expected) if expected else None}, an authorized target",
                  f"the root targets {_short(targets)}; the authorized targets are "
                  f"{_short(iri for _, iri in sorted(allowed)) or 'none'}")
    linked = result.get("constraint_id") == artifact.get("constraint_id") and result.get("artifact") is not None \
        and isomorphic(result["artifact"]["graph"], graph)
    report.expect(layer, "artifact_result_linkage", linked, "the artifact is its IR-free generation result's",
                  "the artifact is not the one its IR-free generation result holds")
    report.add(layer, "plan_comparison", "NOT_APPLICABLE", "no ConstraintPlan by design")
    report.add(layer, "exact_regeneration", "NOT_APPLICABLE", "GENERATED_WITHOUT_IR: nothing to regenerate")


def _ir_free_provenance(report: _Report, artifact: ConstraintArtifact, ir_free):
    """Layer 6 for an IR-free generation: its declared IRIs and facts are what the artifact and the context hold, and
    its interpretation names only authorized terms."""
    layer, result = "PROVENANCE", ir_free["result"]
    actual = sorted(domain_iris(artifact))
    report.expect(layer, "used_iris_consistent", sorted(result.get("used_iris") or []) == actual,
                  f"used_iris are exactly the artifact's {len(actual)} domain IRIs",
                  "used_iris differ from the artifact's domain IRIs", "PROVENANCE_ERROR")
    facts = {fact["fact_id"] for fact in ((ir_free.get("context") or {}).get("facts") or ())}
    unknown = [f for f in result.get("supporting_fact_ids") or [] if f not in facts]
    report.expect(layer, "supporting_facts_exist", not unknown, "every supporting fact is in the context",
                  f"supporting facts not in the context: {_short(unknown)}", "PROVENANCE_ERROR")
    interpretation = result.get("interpretation") or {}
    named = {step.get("property_iri") for binding in interpretation.get("path_bindings") or []
             for step in binding.get("path") or []} | {interpretation.get("target_iri")}
    allowed = ir_free_allowed(ir_free)
    report.expect(layer, "interpretation_iris_allowed", bool(interpretation) and named <= allowed,
                  "the interpretation names only the target and authorized terms",
                  f"the interpretation names other IRIs: {_short(i for i in named - allowed if i)}", "PROVENANCE_ERROR")


def ir_free_allowed(ir_free) -> Set[str]:
    """The IRIs an IR-free artifact may name: its authority's (its terms and the standard query vocabulary), its
    result's target and the IR's datatypes — nothing the model or the context adds."""
    authority, result = ir_free.get("authority") or {}, ir_free.get("result") or {}
    target = (result.get("target") or {}).get("iri")
    return set(authority.get("ontology_iris") or ()) | set(VALUE_DATATYPE_IRIS.values()) | ({target} if target else set())


def domain_iris(artifact: ConstraintArtifact) -> Set[str]:
    """The IRIs an artifact names that are neither its own shapes (named from its root) nor RDF/RDFS/SHACL/XSD: the
    domain terms it uses, in its triples and in its SHACL-SPARQL queries."""
    graph, root = artifact["graph"], str(artifact["root_shape_iri"])
    names = {str(t) for triple in graph for t in triple if isinstance(t, URIRef)} | \
            {str(t.datatype) for triple in graph for t in triple if isinstance(t, Literal) and t.datatype}
    for select in _selects(graph):
        names |= set(inspect_sparql_query(str(select))["iris"])
    return {iri for iri in names if not iri.startswith(root) and not _vocabulary(iri)}


def safety_checks(artifact: ConstraintArtifact, allowed: Set[str], *, shape_namespace: str, requirement: str) -> dict:
    """The cross-cutting safety guarantees alone — the validator's IRI_SAFETY layer (the root in the shape namespace, no
    IRI outside ``allowed``, the artifact's own shapes and RDF/RDFS/SHACL/XSD) and the SHACL-SPARQL forbidden forms —
    with none of its other checks: what a workflow without Generation validation (``without_correction``) still
    enforces before an artifact enters the document. ``{"safe", "checks", "failed"}``; pure."""
    report = _Report(artifact.get("generation_mode"))
    graph = artifact.get("graph")
    if not isinstance(graph, Graph) or not artifact.get("root_shape_iri"):
        report.add("IRI_SAFETY", "artifact_readable", "FAIL", "the artifact has no RDF graph or root shape")
    else:
        _iri_safety(report, artifact, allowed, shape_namespace, requirement)
        for select in _selects(graph):
            inspection = inspect_sparql_query(str(select))
            report.expect("SHACL_META", "sparql_forbidden_forms", not inspection["forbidden"], "no forbidden form",
                          f"forbidden forms in the query: {_short(inspection['forbidden'])}", "SAFETY_VIOLATION")
    failed = [c["code"] for c in report.checks if c["status"] == "FAIL"]
    return {"safe": not failed, "checks": report.checks, "failed": failed}


def safety_admission(state, constraint_id: str, artifact: ConstraintArtifact) -> dict:
    """``safety_checks`` on one constraint's generated artifact, with the IRIs its own route authorizes — a compiled
    artifact: its plan and Semantic IR (``formal_iris``); a direct synthesis: its grounding authority and the terms its
    preflight admitted, as the validator reads them. The admission policy of a workflow without Generation validation
    (``without_correction``, ``IntegratorAgent(admission=safety_admission)``); never used by ``full``."""
    request = state.get("request")
    generation = generation_options(request.options) if request is not None else {}
    namespace, requirement = generation.get("shape_namespace") or "", requirement_key(request) if request else ""
    mode = artifact.get("generation_mode")

    def find(key):
        return next((item for item in state.get(key) or [] if item["constraint_id"] == constraint_id), None)
    if mode in COMPILED_MODES:
        plan = (find("constraint_plans") or {}).get("plan")
        semantic = (find("semantic_groundings") or {}).get("semantic_constraint")
        allowed = formal_iris(plan, semantic) if plan else set()
    elif mode == "SYNTHESIZED_FROM_REQUIREMENT":
        direct = find("direct_sparql_synthesis_results")
        origin = ConstraintValidatorAgent()._direct_origin(state, direct) if direct else None
        allowed = (set(origin["authorized_iris"]) | set(VALUE_DATATYPE_IRIS.values())
                   | authorized_term_iris(direct)) if origin else set()
    else:  # no other route exists without Generation validation: nothing is authorized
        allowed = set()
    return safety_checks(artifact, allowed, shape_namespace=namespace, requirement=requirement)


def _decided_terms(report: _Report, artifact: ConstraintArtifact, direct):
    """The artifact against its decided meaning, term by term (deterministic):
    every property, entity and IRI value the meaning involves is in the query
    (coverage: nothing left out), and the query names no domain term outside
    the meaning and its target (nothing substituted or invented). A term may
    stand for a decided one only through a verified fact the result cites
    (its inverse, an equivalent property or class)."""
    layer = "PLAN_CONSISTENCY"
    meaning = (direct or {}).get("meaning")
    if not meaning:
        report.add(layer, "decided_meaning_present", "FAIL",
                   "a direct synthesis implements a decided meaning; there is none", "SEMANTIC_MISMATCH")
        return
    report.add(layer, "decided_meaning_present", "PASS",
               f"the decided meaning is a {meaning['expression']['kind']} on {meaning['focus']['entity_iri']}")
    # An admitted Direct contract's meaning is a COMPLEX_CONDITION. A specific Semantic
    # IR as a direct artifact's meaning is the retired implementation route fallback, formerly held to
    # the former witness validator's cases; with no oracle it is never approved nor corrected as a Direct contract.
    report.expect(layer, "direct_meaning_admitted", meaning["expression"].get("kind") == "COMPLEX_CONDITION",
                  "the decided meaning is a COMPLEX_CONDITION (an admitted Direct contract)",
                  f"a direct artifact of a specific Semantic IR ({meaning['expression'].get('kind')}): the retired "
                  f"implementation route fallback, not an admitted Direct contract", "SEMANTIC_MISMATCH")
    target = (direct.get("target") or {}).get("iri")
    named = set().union(*(inspect_sparql_query(str(q))["iris"] for q in _selects(artifact["graph"]))) \
        if _selects(artifact["graph"]) else set()
    aliases = cited_aliases(((direct.get("context") or {}).get("facts")),
                            ((direct.get("result") or {}).get("supporting_fact_ids")))
    required, missing, foreign = decided_term_gaps(named, meaning, target, authorized_term_iris(direct.get("result")),
                                                   aliases)
    report.expect(layer, "decided_terms_covered", not missing,
                  f"the query uses the {len(required)} terms the decided meaning involves",
                  f"the query leaves out terms of the decided meaning: {_short(missing)}", "SEMANTIC_MISMATCH")
    report.expect(layer, "decided_terms_only", not foreign,
                  "the query names only the decided meaning's terms, its target and standard vocabulary",
                  f"the query names terms outside the decided meaning: {_short(foreign)}", "SEMANTIC_MISMATCH")


def _plan_consistency(report: _Report, artifact: ConstraintArtifact, plan, semantic, direct, namespace, requirement,
                      prefix, ir_free=None):
    """Layer 3."""
    layer, graph, root = "PLAN_CONSISTENCY", artifact["graph"], URIRef(artifact["root_shape_iri"])
    implementation, mode = artifact.get("implementation"), artifact.get("generation_mode")
    if mode == "SYNTHESIZED_FROM_REQUIREMENT":
        _direct_origin(report, artifact, plan, direct)
        return
    if mode == IR_FREE_MODE:
        _ir_free_origin(report, artifact, plan, ir_free)
        return
    if plan is None or semantic is None or direct is not None:
        report.add(layer, "origin_consistent", "FAIL",
                   f"a {mode} artifact needs its ConstraintPlan and SemanticConstraint, and no direct synthesis")
        return
    report.add(layer, "origin_consistent", "PASS", f"{mode}: a plan and its SemanticConstraint")
    report.expect(layer, "plan_selection_matches_mode", plan.get("selection") in MODE_SELECTIONS.get(mode, ()),
                  f"selection {plan.get('selection')} produces {mode}",
                  f"a {mode} artifact for a plan selected {plan.get('selection')}")
    report.expect(layer, "implementation_matches_plan", implementation == plan.get("implementation"),
                  f"{implementation}, as planned", f"artifact {implementation} for a {plan.get('implementation')} plan")
    report.expect(layer, "generation_mode_consistent", _MODE_IMPLEMENTATIONS.get(mode) == implementation,
                  f"{mode} produces {implementation}", f"generation mode {mode!r} cannot produce {implementation}")
    expected = plan.get("target") if is_target_spec(plan.get("target")) else None
    targets = [o for _, o in declared_targets(graph, root)]
    report.expect(layer, "target_matches_plan", expected is not None and root_target(graph, root) == expected,
                  describe_target(expected) if expected else "",
                  f"the root targets {_short(targets)}, the plan {(plan.get('target') or {}).get('iri')}")
    if plan.get("implementation") == "SPARQL" and semantic is None:
        report.add(layer, "semantic_constraint_matches_grounding", "NOT_APPLICABLE", "no grounded IR to compare")
    elif plan.get("implementation") == "SPARQL":
        planned = (plan.get("sparql_plan") or {}).get("semantic_constraint")
        report.expect(layer, "semantic_constraint_matches_grounding", planned == semantic,
                      "the SPARQL plan carries the grounded constraint unchanged",
                      "the SPARQL plan's semantic constraint differs from the grounding")
    regenerate = _REGENERATORS.get(mode)
    if regenerate is None:
        report.add(layer, "exact_regeneration", "NOT_APPLICABLE", f"{mode}: not compiled, nothing to regenerate")
        return
    try:
        expected_artifact = regenerate(plan, namespace, requirement, prefix)
    except Exception as exc:
        report.add(layer, "compiled_artifact_mismatch", "FAIL",
                   f"the plan does not compile again ({type(exc).__name__}: {exc})")
        return
    differences = [field for field in ("constraint_id", "implementation", "generation_mode", "root_shape_iri",
                                       "shape_nodes", "planning_reasons") if artifact.get(field) != expected_artifact[field]]
    if not isomorphic(graph, expected_artifact["graph"]):
        differences.append("graph")
    if mode == "COMPILED_SPARQL" and [str(q) for q in _selects(graph)] != [str(q) for q in
                                                                          _selects(expected_artifact["graph"])]:
        differences.append("query")
    if differences:
        report.add(layer, "compiled_artifact_mismatch", "FAIL",
                   f"recompiling the plan gives a different {', '.join(differences)}")
    else:
        report.add(layer, "exact_regeneration", "PASS", "recompiling the plan gives the same artifact")


def _iri_safety(report: _Report, artifact: ConstraintArtifact, allowed: Set[str], namespace, requirement):
    """Layer 4."""
    layer, graph, root = "IRI_SAFETY", artifact["graph"], URIRef(artifact["root_shape_iri"])
    # The artifact's own nodes: named from its root, reachable from it, and
    # defined in it (a subject) — a name that only looks like one is not.
    subjects = set(graph.subjects())
    own = {str(n) for n in _reachable(graph, root)
           if isinstance(n, URIRef) and str(n).startswith(str(root)) and n in subjects}
    report.expect(layer, "root_in_shape_namespace", str(root).startswith(f"{namespace}{requirement}-"),
                  f"the root is in {namespace}{requirement}-*", f"the root {root} is outside the shape namespace",
                  "SAFETY_VIOLATION")
    names = {str(t) for triple in graph for t in triple if isinstance(t, URIRef)} | \
            {str(t.datatype) for triple in graph for t in triple if isinstance(t, Literal) and t.datatype}
    strangers = {iri for iri in names if iri not in allowed and iri not in own and not _vocabulary(iri)}
    report.expect(layer, "unauthorized_iri", not strangers,
                  f"{len(names)} IRIs: the constraint's, the artifact's own shapes, RDF/RDFS/SHACL/XSD",
                  f"IRIs outside the constraint and the artifact: {_short(strangers)}", "SAFETY_VIOLATION")
    for select in _selects(graph):
        named = set(inspect_sparql_query(str(select))["iris"])
        strangers = {iri for iri in named if iri not in allowed and not _vocabulary(iri)}
        report.expect(layer, "unauthorized_query_iri", not strangers, f"the query names {len(named)} allowed IRIs",
                      f"the query names IRIs outside the constraint: {_short(strangers)}", "SAFETY_VIOLATION")


def _direct_provenance(report: _Report, artifact: ConstraintArtifact, direct):
    """Layer 6 for a direct synthesis: its declared IRIs and facts are what the query and the context hold."""
    layer, result, context = "PROVENANCE", direct["result"], direct["context"]
    target = direct.get("target") or {}
    facts = {fact["fact_id"] for fact in context["facts"]}
    # The one rule of ``target_provenance`` — every origin the authority produces, each with what it must carry.
    problem = provenance_problem(target)
    report.expect(layer, "target_provenance_consistent", problem is None,
                  provenance_summary(target) if problem is None else "",
                  f"the target has no consistent provenance: {problem}", "PROVENANCE_ERROR")
    queries = [str(q) for q in _selects(artifact["graph"])]
    actual = sorted(set().union(*(inspect_sparql_query(q)["iris"] for q in queries))) if queries else []
    report.expect(layer, "used_iris_consistent", result.get("used_iris") == actual,
                  f"used_iris are exactly the query's {len(actual)} IRIs",
                  "used_iris differ from the query's IRIs", "PROVENANCE_ERROR")
    unknown = [f for f in result.get("supporting_fact_ids") or [] if f not in facts]
    report.expect(layer, "supporting_facts_exist", not unknown, "every supporting fact is in the context",
                  f"supporting facts not in the context: {_short(unknown)}", "PROVENANCE_ERROR")
    interpretation = result.get("interpretation") or {}
    named = {step.get("property_iri") for binding in interpretation.get("path_bindings") or []
             for step in binding.get("path") or []} | {interpretation.get("target_iri")}
    allowed = set(direct["authorized_iris"])
    report.expect(layer, "interpretation_iris_allowed", bool(interpretation) and named <= allowed,
                  "the interpretation names only the target and authorized terms",
                  f"the interpretation names other IRIs: {_short(i for i in named - allowed if i)}", "PROVENANCE_ERROR")


def _provenance(report: _Report, artifact: ConstraintArtifact, plan, semantic, direct, ir_free=None):
    """Layer 6."""
    layer, graph, root = "PROVENANCE", artifact["graph"], URIRef(artifact["root_shape_iri"])
    ids = {artifact.get("constraint_id"), *([plan.get("constraint_id")] if plan else []),
           *([semantic["constraint_id"]] if semantic else []),
           *([direct["result"].get("constraint_id")] if direct else []),
           *([ir_free["result"].get("constraint_id")] if ir_free else [])}
    report.expect(layer, "constraint_id_consistent", len(ids) == 1, f"one constraint id {_short(ids)}",
                  f"artifact, plan, grounding or synthesis disagree on the constraint id: {_short(ids)}",
                  "PROVENANCE_ERROR")
    if direct and artifact.get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT":
        _direct_provenance(report, artifact, direct)
    if ir_free and artifact.get("generation_mode") == IR_FREE_MODE:
        _ir_free_provenance(report, artifact, ir_free)
    # Without a Semantic IR, "$" names the root constraint as a whole.
    known = _expression_paths(semantic["expression"]) if semantic else {"$"}
    known |= {node["expression_path"] for node in _walk((plan or {}).get("core_plan")) if "expression_path" in node}
    nodes = artifact.get("shape_nodes") or []
    bad = [n for n in nodes if n.get("expression_path") not in known or n.get("role") not in _SHAPE_ROLES
           or (URIRef(n.get("shape_iri", "")), None, None) not in graph]
    roots = [n for n in nodes if n.get("role") == "ROOT"]
    ok = not bad and len(roots) == 1 and roots[0]["shape_iri"] == str(root) and roots[0]["expression_path"] == "$"
    report.expect(layer, "shape_nodes_resolve", ok, f"{len(nodes)} shape nodes, each an IR node and a shape here",
                  f"shape nodes that do not resolve: {_short(n.get('shape_iri') for n in bad) or 'the ROOT entry'}",
                  "PROVENANCE_ERROR")
    paths: Dict[str, Set[str]] = {}
    for n in nodes:
        paths.setdefault(n.get("shape_iri"), set()).add(n.get("expression_path"))
    conflicting = [iri for iri, p in paths.items() if len(p) > 1]
    report.expect(layer, "shape_iri_paths_consistent", not conflicting, "each shape implements one IR node",
                  f"shapes mapped to several IR nodes: {_short(conflicting)}", "PROVENANCE_ERROR")
    shapes = {str(s) for kind in (SH.NodeShape, SH.PropertyShape) for s in graph.subjects(RDF.type, kind)}
    if artifact.get("implementation") == "SPARQL":
        report.expect(layer, "shapes_mapped", set(paths) == {str(root)} and shapes == {str(root)},
                      "one shape, the root, for the whole IR", "a SPARQL artifact maps shapes other than its root",
                      "PROVENANCE_ERROR")
    else:
        report.expect(layer, "shapes_mapped", shapes <= set(paths), "every shape is mapped to an IR node",
                      f"shapes without an IR node: {_short(shapes - set(paths))}", "PROVENANCE_ERROR")


def validate_artifact(artifact: ConstraintArtifact, plan, semantic: Optional[SemanticConstraint], *,
                      shape_namespace: str, requirement: str, shape_prefix: Optional[str] = None,
                      direct: Optional[dict] = None, ir_free: Optional[dict] = None) -> ConstraintValidationResult:
    """The five layers on one artifact. Pure: nothing it is given is modified.

    ``direct`` is given for a SYNTHESIZED_FROM_REQUIREMENT
    artifact only (``plan`` and ``semantic`` are then None): ``result`` (its
    DirectSparqlSynthesisResult), ``target`` (the authoritative target:
    iri, origin, mention_id or configured term), ``authorized_iris`` (target,
    linked terms, configured terms, standard vocabulary),
    ``context`` and ``meaning`` (the decided meaning). A direct artifact is
    checked against its decided meaning term by term; it is
    STRUCTURALLY_VERIFIED at most, and the critic reviews it against the
    decided meaning. A compiled artifact passing every layer (exact
    regeneration included) is COMPILED_retired repair.

    ``ir_free`` is given for a GENERATED_WITHOUT_IR artifact only (ablation workflows; ``plan`` and ``semantic`` None):
    ``result`` (its IrFreeGenerationResult, a correction's in force), ``authority`` (its IrFreeAuthority) and
    ``context``. It is STRUCTURALLY_VERIFIED at most; the critic reviews it against the constraint's text."""
    mode = artifact.get("generation_mode")
    report = _Report(mode)
    if direct is not None:
        allowed = set(direct["authorized_iris"]) | set(VALUE_DATATYPE_IRIS.values()) | authorized_term_iris(direct["result"])
    elif ir_free is not None:
        allowed = ir_free_allowed(ir_free)
    else:
        allowed = formal_iris(plan, semantic) if plan else set()
    if _structure(report, artifact):
        _meta(report, artifact)
        _plan_consistency(report, artifact, plan, semantic, direct, shape_namespace, requirement, shape_prefix,
                          ir_free)
        _iri_safety(report, artifact, allowed, shape_namespace, requirement)
        _provenance(report, artifact, plan, semantic, direct, ir_free)
    else:
        for layer in ("SHACL_META", "PLAN_CONSISTENCY", "IRI_SAFETY", "PROVENANCE"):
            report.add(layer, "not_run", "NOT_APPLICABLE", "the RDF structure is unusable")
    statuses = {c["status"] for c in report.checks}
    status = "INVALID" if "FAIL" in statuses else "VALID_WITH_WARNINGS" if "WARNING" in statuses else "VALID"
    # The deterministic compilation of the grounded IR, regenerated exactly: no behavioural claim.
    compiled = mode in COMPILED_MODES and any(c["layer"] == "PLAN_CONSISTENCY" and c["code"] == "exact_regeneration"
                                              and c["status"] == "PASS" for c in report.checks)
    assurance = None if status == "INVALID" else "COMPILED_FROM_IR" if compiled else "STRUCTURALLY_VERIFIED"
    return {"constraint_id": artifact.get("constraint_id"), "status": status, "assurance": assurance,
            "implementation": artifact.get("implementation"), "generation_mode": mode, "reason": None,
            "checks": report.checks, "issues": report.issues,
            "artifact_query_sha256": query_sha256(artifact) if isinstance(artifact.get("graph"), Graph) else None,
            # The verdict is bound to the exact artifact judged here (any approval rests on this record).
            "artifact_digest": artifact_digest(artifact)}


class ConstraintValidatorAgent(Agent[WorkflowState]):
    """Every planning result -> one validation result, in plan order. Reads
    ``constraint_plans``, ``semantic_groundings``, ``core_artifacts``,
    ``sparql_artifacts``, 
    ``direct_sparql_synthesis_results`` (with ``constraint_grounding_inputs`` —
    each constraint's authority — and ``ontology_contexts`` for those) and, from the
    request, the shape namespace and prefix and the requirement's identity.
    Writes nothing else.

    A SKIPPED plan is where a direct synthesis belongs: the grounder routed the
    constraint to it (DIRECT_SYNTHESIS_REQUIRED), or the orchestrator moved a
    GROUNDED constraint whose planned route failed (an implementation route
    fallback)."""

    name = "constraint_validator"

    def __call__(self, state: WorkflowState) -> dict:
        results, groundings, request = state.get("constraint_plans"), state.get("semantic_groundings"), \
            state.get("request")
        if state.get("ir_free_generation_results") is not None and request is not None:
            if results or groundings:
                return self._failed("inconsistent_state", "IR-free generations beside plans or groundings", None)
            return self._validate_ir_free(state, request)
        if results is None or groundings is None or request is None:
            return self._failed("missing_input", "the state lacks constraint plans, groundings or the request", None)
        artifacts: Dict[str, ConstraintArtifact] = {}
        # A correction holding an artifact supersedes the synthesized artifact it
        # corrects, with its own declared IRIs and facts; the original is untouched.
        corrections = {r["constraint_id"]: r for r in state.get("constraint_corrections") or [] if r.get("artifact")}
        for artifact in [*(state.get("core_artifacts") or []), *(state.get("sparql_artifacts") or [])]:
            constraint_id = artifact.get("constraint_id")
            if constraint_id in artifacts:
                return self._failed("duplicate_artifact", "two artifacts for one constraint", constraint_id)
            artifacts[constraint_id] = artifact
        planned = {r["constraint_id"]: r["plan"] for r in results if r["status"] == "PLANNED"}
        strays = sorted(set(artifacts) - set(planned), key=str)
        if strays:
            return self._failed("inconsistent_state", "an artifact without a PLANNED plan", strays[0])
        directs = {r["constraint_id"]: effective_result(r, corrections.get(r["constraint_id"]))
                   for r in state.get("direct_sparql_synthesis_results") or []}
        unknown = sorted(set(corrections) - {cid for cid, r in directs.items()
                                             if r["status"] == "GENERATED"}, key=str)
        if unknown:
            return self._failed("inconsistent_state", "a correction for no synthesized artifact", unknown[0])
        both = sorted(set(directs) & set(planned), key=str)
        if both:
            return self._failed("inconsistent_state", "a constraint with both a plan and a direct synthesis", both[0])
        semantics = {g["constraint_id"]: g.get("semantic_constraint") for g in groundings if g["status"] == "GROUNDED"}
        generation = generation_options(request.options)
        namespace = generation.get("shape_namespace") or ""
        if (planned or directs) and not namespace:
            return self._failed("missing_input", "the request's generation options carry no shape_namespace", None)
        validations: List[ConstraintValidationResult] = []
        for result in results:
            constraint_id = result["constraint_id"]
            if result["status"] != "PLANNED":
                direct = directs.get(constraint_id)
                if direct is None or direct["status"] != "GENERATED":
                    reason = f"direct_synthesis_{direct['status'].lower()}" if direct else "upstream_skipped"
                    validations.append({"constraint_id": constraint_id, "status": "NOT_APPLICABLE",
                                        "assurance": None, "implementation": "SPARQL" if direct else None,
                                        "generation_mode": None, "reason": reason, "checks": [], "issues": [],
                                        "artifact_query_sha256": None,
                                        "artifact_digest": None})
                    continue
                origin = self._direct_origin(state, direct)
                if origin is None:
                    return self._failed("inconsistent_state", "a direct synthesis without its grounding input, "
                                                              "context or grounding, or with contradicting targets",
                                        constraint_id)
                try:
                    validations.append(validate_artifact(
                        direct["artifact"], None, None, shape_namespace=namespace,
                        requirement=requirement_key(request), shape_prefix=generation.get("shape_prefix") or None,
                        direct=origin))
                except Exception as exc:
                    return self._failed("internal_validator_error", f"{type(exc).__name__}: {exc}", constraint_id)
                continue
            if constraint_id not in artifacts:
                upstream = state.get("core_generation_error") or state.get("sparql_generation_error")
                return self._failed("inconsistent_state", "a PLANNED constraint without its artifact"
                                    + (f" (generation failed: {upstream['type']})" if upstream else ""), constraint_id)
            if semantics.get(constraint_id) is None:
                return self._failed("inconsistent_state", "a PLANNED constraint without its grounding", constraint_id)
            try:
                validations.append(validate_artifact(
                    artifacts[constraint_id], planned[constraint_id], semantics[constraint_id],
                    shape_namespace=namespace, requirement=requirement_key(request),
                    shape_prefix=generation.get("shape_prefix") or None))
            except Exception as exc:
                return self._failed("internal_validator_error", f"{type(exc).__name__}: {exc}", constraint_id)
            logger.info(f"[validator] {constraint_id}: {validations[-1]['status']} ({validations[-1]['assurance']})")
        for validation in validations:  # which corrected version each verdict is about (None: not corrected)
            validation["correction_version"] = correction_version(corrections.get(validation["constraint_id"]))
        return {"constraint_validations": validations}

    def _validate_ir_free(self, state, request) -> dict:
        """One validation per IR-free generation result (ablation workflows), in result order: its artifact in force
        (a correction's, else the generated one) against its result, its authority and its context."""
        corrections = {r["constraint_id"]: r for r in state.get("constraint_corrections") or [] if r.get("artifact")}
        generated = state.get("ir_free_generation_results") or []
        ids = [r["constraint_id"] for r in generated]
        duplicate = next((cid for cid in ids if ids.count(cid) > 1), None)
        if duplicate:
            return self._failed("duplicate_artifact", "two IR-free generations for one constraint", duplicate)
        results = {r["constraint_id"]: effective_result(r, corrections.get(r["constraint_id"])) for r in generated}
        unknown = sorted(set(corrections) - {cid for cid, r in results.items() if r["status"] == "GENERATED"}, key=str)
        if unknown:
            return self._failed("inconsistent_state", "a correction for no generated artifact", unknown[0])
        authorities = {a["constraint_id"]: a for a in state.get("ir_free_authorities") or []}
        contexts = {c["constraint_id"]: c for c in state.get("ontology_contexts") or []}
        generation = generation_options(request.options)
        namespace = generation.get("shape_namespace") or ""
        if results and not namespace:
            return self._failed("missing_input", "the request's generation options carry no shape_namespace", None)
        validations: List[ConstraintValidationResult] = []
        for constraint_id in ids:
            result = results[constraint_id]
            if result["status"] != "GENERATED":
                validations.append({"constraint_id": constraint_id, "status": "NOT_APPLICABLE", "assurance": None,
                                    "implementation": result.get("implementation"), "generation_mode": None,
                                    "reason": f"ir_free_generation_{result['status'].lower()}", "checks": [],
                                    "issues": [], "artifact_query_sha256": None, "artifact_digest": None})
                continue
            if constraint_id not in authorities:
                return self._failed("inconsistent_state", "an IR-free generation without its authority", constraint_id)
            try:
                validations.append(validate_artifact(
                    result["artifact"], None, None, shape_namespace=namespace, requirement=requirement_key(request),
                    shape_prefix=generation.get("shape_prefix") or None,
                    ir_free={"result": result, "authority": authorities[constraint_id],
                             "context": contexts.get(constraint_id)}))
            except Exception as exc:
                return self._failed("internal_validator_error", f"{type(exc).__name__}: {exc}", constraint_id)
            logger.info(f"[validator] {constraint_id}: {validations[-1]['status']} ({validations[-1]['assurance']})")
        for validation in validations:
            validation["correction_version"] = correction_version(corrections.get(validation["constraint_id"]))
        return {"constraint_validations": validations}

    def _direct_origin(self, state, direct) -> Optional[dict]:
        """What a direct synthesis is checked against: the authoritative target
        and allowed terms (the constraint's authority, never the model's word)
        and the decided meaning (the grounding's)."""
        constraint_id = direct["constraint_id"]
        record = next((i for i in state.get(AUTHORITY_FIELD) or [] if i["constraint_id"] == constraint_id), None)
        context = next((c for c in state.get("ontology_contexts") or [] if c["constraint_id"] == constraint_id), None)
        grounding = next((g for g in state.get("semantic_groundings") or [] if g["constraint_id"] == constraint_id),
                         None)
        if record is None or context is None or grounding is None:
            return None
        try:
            authority = grounding_authority(record, context, grounding)
        except InconsistentTarget:
            return None
        return {"result": direct, "target": authority.target, "authorized_iris": authority.split()[0],
                "context": context, "meaning": grounding.get("semantic_constraint")}

    @staticmethod
    def _failed(error_type: str, message: str, constraint_id: Optional[str]) -> dict:
        error: ConstraintValidationError = {"type": error_type, "message": message, "constraint_id": constraint_id}
        logger.warn(f"[validator] failed ({constraint_id or 'all constraints'}): {error_type}: {message}")
        return {"constraint_validations": [], "constraint_validation_error": error}
