"""Core-first route selection.

The route of a meaning follows its structured semantics, never the current compiler's coverage, the
constraint's words or a benchmark. Three answers are kept apart:

* the semantic route family of a valid Semantic IR (``constraint_planner.semantic_route_family``):
  SHACL_CORE or STRUCTURED_NON_CORE, from the IR's shape alone;
* the Core lowering's capability (``constraint_planner.core_lowering_gap``): what it implements today;
* the route the planner selects, and — when the family's lowering is unavailable — an explicit stop
  (core_lowering_unavailable / structured_lowering_unavailable) with its route provenance, never Direct.

Direct synthesis (SYNTHESIZED_FROM_REQUIREMENT) is reached only from the grounder's own
DIRECT_SYNTHESIS_REQUIRED (``system.direct_route_admitted``, ``direct_sparql_synthesizer.routed_to_direct``): a
GROUNDED meaning is decided as structured IR, and no later failure of its route sends it there. A deterministic
compiler capability gap (core_lowering_unavailable / structured_lowering_unavailable) is an explicit stop: no Direct,
no HITL draft (R3/R4), no semantic review. No model is called: system runs are scripted.

implemented the Core lowering of CLOSED, NODE_KIND, EVERY_VALUE and the datatypes
(``tests/unit/generation/test_core_lowering.py`` owns it). The stop policy for a Core construct the lowering lacks is still in
force for any future gap, so the checks below that need such a gap get it from ``core_lowering_gaps``: a seam restoring the
Core lowering's capability declaration exactly (same constructs, same gap strings). Without the seam those
same meanings plan CORE (A11); the capability matrix (I) is the current one.

moved the structured non-Core side onto the SPARQL
compiler's own capability declaration: a structured meaning holding CLOSED, NODE_KIND or EVERY_VALUE compiles to SPARQL
as a whole (D4, D5, I), a declared SPARQL gap is synthesized from the IR, and structured_lowering_unavailable is no
longer planned; J9 keeps the system's handling of that recorded stop checked through ``legacy_structured_stop``.

Groups: A Core-first planner, B no Direct leakage, C true Direct, D structured non-Core, E invalid IR,
F semantic family apart from compiler capability, G route provenance, H the planner reads the IR only,
I capability matrix, J closure (GROUNDED never Direct; capability gaps stop), M mutations (each must be caught by
the checks above).
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import os
import re
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.workflow as s  # noqa: E402
import tests.unit.semantic_ir.test_semantic_ir_representability as ir  # noqa: E402
from text2shacl.workflows import state as state_module# noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.planning import planner# noqa: E402
from text2shacl.understanding.grounding import registry_classification# noqa: E402
from text2shacl.generation.direct_sparql import synthesizer as direct_module# noqa: E402

CHECKS = []
REGISTRY = ir.REGISTRY
AUTO = {"implementation_preference": "AUTO"}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def guarded(name, probe):
    """A check whose probe may crash: a crash fails it (the original code may not have the API at all)."""
    try:
        condition = probe()
    except Exception as exc:  # noqa: BLE001 - a crash is a failed check, reported
        condition = False
        name = f"{name} [crash: {type(exc).__name__}: {exc}]"
    check(name, condition)


# -- probes -----------------------------------------------------------------------------------------------------

def _unlowered_with_core_gaps(node, at):
    """The Core lowering's capability declaration as left it (before implemented these)."""
    kind = node["kind"]
    if kind in ("EVERY_VALUE", "CLOSED"):
        return f"{at}: {kind}"
    if kind == "VALUE_TYPE" and node["value_kind"] == "NODE_KIND":
        return f"{at}: VALUE_TYPE NODE_KIND"
    if kind == "VALUE_TYPE" and node["value_kind"] == "DATATYPE" and node["datatype"] not in state_module.DATATYPE_IRIS:
        return f"{at}: VALUE_TYPE DATATYPE {node['datatype']}"
    return None


@contextlib.contextmanager
def core_lowering_gaps():
    """A seam: the Core lowering lacks again what it lacked at, so the stop policy
    for a Core construct without lowering is exercised on the very meanings stopped."""
    original = planner._unlowered
    planner._unlowered = _unlowered_with_core_gaps
    try:
        yield
    finally:
        planner._unlowered = original


def family(expression):
    return planner.semantic_route_family(ir.meaning(expression))


def gap(expression):
    return planner.core_lowering_gap(ir.meaning(expression))


def plan_of(expression, preference="AUTO"):
    """("PLANNED", selection, plan) / ("FAILURE", type, failure) — the planner's answer for a GROUNDED meaning."""
    meaning = ir.meaning(expression)
    try:
        classification = registry_classification.classify(meaning, REGISTRY)
    except Exception:  # noqa: BLE001 - an unreadable IR still reaches the planner, which refuses it itself
        classification = {"constraint_id": "C1", "type_uses": [], "context_profiles": []}
    try:
        plan = planner.plan_constraint(meaning, classification, REGISTRY, {"implementation_preference": preference})
    except planner.PlanningFailure as failure:
        return ("FAILURE", failure.type, failure)
    return ("PLANNED", plan["selection"], plan)


def agent_answer(groundings):
    """The planner agent on a state holding ``groundings``: its update."""
    return planner.ConstraintPlannerAgent(REGISTRY)({"semantic_groundings": groundings})


def admitted(grounding_, plan, grounding_input=None):
    """``system.direct_route_admitted(grounding, plan, grounding_input)`` (the grounding is admitted against
    its constraint's grounding input; the closure already dropped the fallback record from its inputs)."""
    return bool(system_module.direct_route_admitted(grounding_, plan, grounding_input))


# A genuine DIRECT_SYNTHESIS_REQUIRED record and its grounding input (tests/unit/generation/test_direct_admission.py
# owns their semantics): the admission table is read over a record the Direct admission accepts.
FORGED_FALLBACK = {"constraint_id": "C1", "from_selection": "CORE", "from_generation_mode": "COMPILED_CORE",
                   "reason_code": "validation_failed"}


def genuine_direct():
    import tests.unit.generation.test_direct_admission as admission_cases
    return admission_cases.genuine_record()


def grounding(expression, status="GROUNDED", cid="C1"):
    meaning = ir.meaning(expression, cid)
    return {"constraint_id": cid, "status": status, "semantic_constraint": meaning,
            "registry_classification": registry_classification.classify(meaning, REGISTRY),
            "retrieval_request": None, "reason": None}


# The IR fixtures (the Grounder's materialised form).
MAX1 = ir.card(None, 1)
INT_RANGE = ir.logical("AND", ir.datatype("INTEGER", ir.path("age")), ir.compare(">=", ir.literal("0")))
NOT_CARD = ir.logical("NOT", ir.card(1))
CLOSED = ir.closed([ir.EX + "name"])
NODE_KIND = ir.node_kind("IRI")
EVERY_VALUE = ir.every_value(ir.path("author"), ir.klass())
FLOAT = ir.datatype("FLOAT")
MIXED_CORE = ir.logical("AND", ir.card(1), ir.node_kind("LITERAL", ir.path("name")))
NESTED_CLOSED = ir.logical("NOT", ir.closed())
PATH_EQUALITY = ir.compare("=", ir.path("other"))
COMPLEX_RHS = ir.node("COMPARISON", path=ir.path("age"), operator="<", right_path=ir.path("copy", "limit"))
NON_CORE_WITH_CLOSED = ir.logical("OR", PATH_EQUALITY, ir.closed())
EVERY_NON_CORE = ir.every_value(ir.path("author"), ir.compare("=", ir.path("other")))
UNLOWERED = {"A4 CLOSED": CLOSED, "A5 NODE_KIND": NODE_KIND, "A6 EVERY_VALUE": EVERY_VALUE,
             "datatype FLOAT": FLOAT, "Core AND holding NODE_KIND": MIXED_CORE, "NOT(CLOSED)": NESTED_CLOSED}


# -- A: Core-first ---------------------------------------------------------------------------------------------

def core_first_checks():
    for name, expression in (("A1 maxCount 1", MAX1), ("A2 datatype integer + range", INT_RANGE),
                             ("A3 NOT(...)", NOT_CARD)):
        guarded(f"{name}: GROUNDED Core IR -> SHACL_CORE, lowering available, COMPILED_CORE (selection CORE)",
                lambda e=expression: family(e) == "SHACL_CORE" and gap(e) is None
                and plan_of(e)[:2] == ("PLANNED", "CORE")
                and planner.plan_route(plan_of(e)[2])["route_family"] == "COMPILED_CORE")
    with core_lowering_gaps():
        unlowered_checks()
    for name, expression in UNLOWERED.items():
        guarded(f'A11 {name} (no seam): the same SHACL_CORE family, no lowering gap, planned CORE',
                lambda e=expression: family(e) == "SHACL_CORE" and gap(e) is None
                and plan_of(e)[:2] == ("PLANNED", "CORE"))
    guarded("A9 every node kind is SHACL Core (sh:nodeKind)",
            lambda: all(family(ir.node_kind(k)) == "SHACL_CORE" for k in state_module.NODE_KINDS))


def unlowered_checks():
    """A4-A10 under ``core_lowering_gaps``: a Core construct the lowering lacks stops explicitly."""
    for name, expression in UNLOWERED.items():
        guarded(f"{name}: SHACL_CORE semantic family although the lowering is unavailable (seam) -> explicit "
                f"core_lowering_unavailable stop, route family COMPILED_CORE",
                lambda e=expression: family(e) == "SHACL_CORE" and gap(e) is not None
                and plan_of(e)[:2] == ("FAILURE", "core_lowering_unavailable")
                and plan_of(e)[2].route["semantic_family"] == "SHACL_CORE"
                and plan_of(e)[2].route["route_family"] == "COMPILED_CORE"
                and plan_of(e)[2].route["core_lowering"] == "UNAVAILABLE")
    guarded("A7 the gap names the first construct the lowering lacks, by expression path",
            lambda: gap(MIXED_CORE) == "$.operands[1]: VALUE_TYPE NODE_KIND" and gap(NESTED_CLOSED) ==
            "$.operands[0]: CLOSED" and gap(EVERY_VALUE) == "$: EVERY_VALUE" and gap(FLOAT) ==
            "$: VALUE_TYPE DATATYPE FLOAT")
    guarded("A8 every IR datatype is SHACL Core (sh:datatype takes any datatype IRI); the six lowered ones plan CORE, "
            "the four ones stop as core_lowering_unavailable",
            lambda: all(family(ir.datatype(d)) == "SHACL_CORE" for d in state_module.VALUE_DATATYPE_NAMES)
            and {d for d in state_module.VALUE_DATATYPE_NAMES if plan_of(ir.datatype(d))[1] == "CORE"}
            == set(state_module.DATATYPE_IRIS)
            and {d for d in state_module.VALUE_DATATYPE_NAMES if plan_of(ir.datatype(d))[1] == "core_lowering_unavailable"}
            == set(state_module.VALUE_DATATYPE_NAMES) - set(state_module.DATATYPE_IRIS))
    guarded("A10 PREFER_SPARQL never moves a Core meaning without lowering away from Core: the stop stays "
            "core_lowering_unavailable",
            lambda: plan_of(CLOSED, "PREFER_SPARQL")[:2] == ("FAILURE", "core_lowering_unavailable"))


# -- B: no Direct leakage --------------------------------------------------------------------------------------

NODE_KIND_TEXT = "Every author of a Book must be an IRI."
NODE_KIND_KIT = {"text": NODE_KIND_TEXT, "links": (("Book", "CLASS", s.BOOK, s.CLASS),
                                                   ("author", "PROPERTY", s.AUTHOR, s.OBJECT)),
                 "ground": s.grounded(lambda m: {"kind": "VALUE_TYPE", "path": [s.step(m, "author")],
                                                 "node_kind": "IRI"})}


def node_kind_run():
    """GROUNDED NODE_KIND with the Core lowering's gap restored (``core_lowering_gaps``)."""
    run = s.Run(NODE_KIND_KIT)
    with core_lowering_gaps():
        result = run.go()
    return run, result


def no_direct_checks():
    with core_lowering_gaps():
        answer = agent_answer([grounding(CLOSED)])
    error = answer.get("constraint_planning_error") or {}
    guarded("B1 valid Core IR whose lowering is unavailable: the planner answers no plan and no direct skip — an "
            "explicit core_lowering_unavailable error for that constraint, with its route",
            lambda: answer["constraint_plans"] == [] and error["type"] == "core_lowering_unavailable"
            and error["constraint_id"] == "C1" and error["route"]["route_family"] == "COMPILED_CORE"
            and error["route"]["lowering_gap"] == "$: CLOSED"
            and error["route"]["registry_type_ids"] == ["closed-shape"])
    guarded("B1b core_lowering_unavailable and structured_lowering_unavailable are constraint-local planner errors "
            "and declared planner error types; unsupported_semantics is gone",
            lambda: {"core_lowering_unavailable", "structured_lowering_unavailable"}
            <= system_module.CONSTRAINT_LOCAL_ERRORS["constraint_planner"]
            and "unsupported_semantics" not in system_module.CONSTRAINT_LOCAL_ERRORS["constraint_planner"]
            and {"core_lowering_unavailable", "structured_lowering_unavailable"}
            <= set(ir.typing.get_args(ir._hints(state_module.ConstraintPlanningError)["type"])))

    def lowering_raises():
        original = planner._unlowered
        planner._unlowered = lambda node, at: f"{at}: {node['kind']} (seam)" if node["kind"] == "CARDINALITY" else None
        try:
            first = plan_of(MAX1)
            try:
                planner.lower_to_core(ir.meaning(MAX1))
                raised = None
            except planner.CoreLoweringUnavailable as exc:
                raised = exc.gap
        finally:
            planner._unlowered = original
        return first, raised
    guarded("B2 the Core lowering itself raises CoreLoweringUnavailable for a construct it lacks; the planner turns "
            "it into a structured Core failure (SHACL_CORE / COMPILED_CORE / UNAVAILABLE), never another route",
            lambda: (lambda first, raised: raised == "$: CARDINALITY (seam)"
                     and first[:2] == ("FAILURE", "core_lowering_unavailable")
                     and first[2].route["semantic_family"] == "SHACL_CORE"
                     and first[2].route["core_lowering"] == "UNAVAILABLE")(*lowering_raises()))

    run, result = node_kind_run()
    failures = {f["constraint_id"]: f for f in run.state.get("constraint_execution_failures") or []}
    failure = failures.get("C1") or {}
    attempts = run.state.get("recovery_attempts") or []
    check(f"B3 system run, GROUNDED NODE_KIND (Core semantics, lowering): stopped at PLANNING with planning_core_lowering_unavailable and its route; never the direct synthesizer, never REROUTE_TO_DIRECT, no implementation fallback:{failure.get('reason_code')}, direct calls{run.calls('direct_synthesizer')}",
          failure.get("stage") == "PLANNING" and failure.get("reason_code") == "planning_core_lowering_unavailable"
          and failure.get("error_type") == "core_lowering_unavailable"
          and (failure.get("route") or {}).get("semantic_family") == "SHACL_CORE"
          and (failure.get("route") or {}).get("route_family") == "COMPILED_CORE"
          and run.calls("direct_synthesizer") == 0
          and not run.state.get("implementation_fallbacks")
          and not any(a["mechanism"] == "REROUTE_TO_DIRECT" for a in attempts)
          and not run.state.get("direct_sparql_synthesis_results")
          and run.calls(system_module.HITL_DRAFT_ROLE) == 0 and not run.state.get("hitl_drafts"))
    check("B3b the run itself does not stop: a planning stop is the constraint's, explicit, never READY",
          not run.state.get("system_error") and result.details["status"] != "READY")

    plans = {"PLANNED": {"constraint_id": "C1", "status": "PLANNED", "plan": {}, "skip_reason": None}}
    fallback_none = {"constraint_id": "C1", "from_selection": None, "from_generation_mode": None, "reason_code": "x"}
    skipped = {"constraint_id": "C1", "status": "SKIPPED", "plan": None, "skip_reason": "implementation_route_fallback"}
    guarded("B4 a GROUNDED meaning never reaches Direct: planned, skipped for a fallback with or without the route it "
            "fell from, or with no plan at all, it is not admitted",
            lambda: not admitted({"status": "GROUNDED"}, plans["PLANNED"])
            and not admitted({"status": "GROUNDED"}, skipped, fallback_none)
            and not admitted({"status": "GROUNDED"}, skipped, {**fallback_none, "from_selection": "CORE"})
            and not admitted({"status": "GROUNDED"}, None))
    guarded("B5 SEMANTIC_GAP, NO_CONSTRAINT and RETRIEVE_MORE_CONTEXT never reach Direct, whatever records exist",
            lambda: not any(admitted({"status": status}, skipped, {**fallback_none, "from_selection": "CORE"})
                            for status in ("SEMANTIC_GAP", "NO_CONSTRAINT", "RETRIEVE_MORE_CONTEXT")))
    for status in ("SEMANTIC_GAP", "NO_CONSTRAINT"):
        answer = agent_answer([grounding(MAX1, status)])
        guarded(f"B6 {status} handed to the planner gets no plan and no direct skip",
                lambda a=answer: a["constraint_plans"] == [] and a["constraint_planning_error"]["type"]
                != "core_lowering_unavailable")
    guarded("B7 the orchestrator never sends NO_CONSTRAINT or SEMANTIC_GAP to the planner (only GROUNDED and "
            "DIRECT_SYNTHESIS_REQUIRED)",
            lambda: '("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED")' in inspect.getsource(
                system_module.FullWorkflow._plan))
    guarded("B8 the planning/generation reroute to Direct is gone from the orchestrator",
            lambda: not hasattr(system_module.FullWorkflow, "_reroute_local_implementation"))


# -- C: true Direct --------------------------------------------------------------------------------------------

def true_direct_checks():
    guarded("C1 DIRECT_SYNTHESIS_REQUIRED (the grounder's own decision, admitted by against its "
            "grounding input) skipped by the planner is admitted to Direct",
            lambda: admitted(
                *[genuine_direct()[0]],
                {"constraint_id": "C1", "status": "SKIPPED", "plan": None, "skip_reason": "direct_synthesis_required"},
                genuine_direct()[1]))
    run = s.Run(s.DIRECT).script("direct_synthesizer", s.direct(s.EXISTS_QUERY, "C1")) \
        .script("critic_cases", s.cases("C1")).script("critic_review", s.review("C1"))
    result = run.go()
    check("C2 system run: a DIRECT_SYNTHESIS_REQUIRED (QUALIFIED_VALUE_COUNT) is planned SKIPPED "
          "direct_synthesis_required and implemented by the direct synthesizer (SYNTHESIZED_FROM_REQUIREMENT)",
          run.calls("direct_synthesizer") == 1
          and [p["skip_reason"] for p in run.state["constraint_plans"]] == ["direct_synthesis_required"]
          and run.entry("C1")["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
          and not run.state.get("implementation_fallbacks") and result.details is not None)


# -- D: structured non-Core ------------------------------------------------------------------------------------

def structured_non_core_checks():
    for name, expression in (("D1 path = path (every pair equal; sh:equals compares sets)", PATH_EQUALITY),
                             ("D2 a comparison whose compared side is two steps", COMPLEX_RHS)):
        guarded(f"{name}: STRUCTURED_NON_CORE -> compiled SPARQL (REQUIRES_SPARQL), never Direct",
                lambda e=expression: family(e) == "STRUCTURED_NON_CORE" and plan_of(e)[:2]
                == ("PLANNED", "REQUIRES_SPARQL")
                and planner.plan_route(plan_of(e)[2])["route_family"] == "COMPILED_SPARQL")
    guarded("D3 EVERY_VALUE over a non-Core condition is STRUCTURED_NON_CORE (the family follows the condition)",
            lambda: family(EVERY_NON_CORE) == "STRUCTURED_NON_CORE")
    # the SPARQL compiler now compiles CLOSED, NODE_KIND and EVERY_VALUE
    # inside a structured non-Core meaning, so these compile as a whole instead of stopping
    # (tests/unit/generation/test_structured_sparql_routes.py owns their semantics).
    for name, expression in (("D4 OR(path = path, CLOSED)", NON_CORE_WITH_CLOSED),
                             ("D5 EVERY_VALUE over path = path", EVERY_NON_CORE)):
        guarded(f'{name}: structured non-Core holding a Core construct -> the whole IR compiled SPARQL (REQUIRES_SPARQL, COMPILED_SPARQL), never Direct, never a crash',
                lambda e=expression: plan_of(e)[:2] == ("PLANNED", "REQUIRES_SPARQL")
                and planner.plan_route(plan_of(e)[2])["semantic_family"] == "STRUCTURED_NON_CORE"
                and planner.plan_route(plan_of(e)[2])["route_family"] == "COMPILED_SPARQL")
    with s.forced_synthesis("C1"):
        forced = plan_of(PATH_EQUALITY)
    guarded("D6 structured compilation gap fails safely", lambda: forced[:2] == ("FAILURE", "structured_lowering_unavailable"))


# -- E: invalid IR ---------------------------------------------------------------------------------------------

def invalid_ir_checks():
    invalid = [ir.logical("OR", ir.datatype("STRING")), ir.card(-1), ir.node("SOMETHING", path=ir.path("a"))]
    guarded("E1 structurally invalid IR gets no route: invalid_semantic_ir, no plan, no route provenance",
            lambda: all(plan_of(e)[:2] == ("FAILURE", "invalid_semantic_ir") and plan_of(e)[2].route is None
                        for e in invalid))
    answer = agent_answer([{**grounding(MAX1), "semantic_constraint": ir.meaning(ir.card(-1))}])
    guarded("E2 the planner agent: invalid IR is a constraint error, never a skip toward Direct",
            lambda: answer["constraint_plans"] == [] and answer["constraint_planning_error"]["type"]
            == "invalid_semantic_ir")


# -- F: family apart from compiler capability ------------------------------------------------------------------

@contextlib.contextmanager
def lowering_lacks_everything():
    original = planner._unlowered
    planner._unlowered = lambda node, at: f"{at}: {node['kind']} (seam)"
    try:
        yield
    finally:
        planner._unlowered = original


@contextlib.contextmanager
def legacy_structured_stop():
    """A seam: the planner as it was before for a structured non-Core meaning — the explicit
    structured_lowering_unavailable stop, with its route provenance — so the system's handling of that recorded stop
    (final, never drafted, never Direct) stays checked."""
    original = planner.plan_constraint

    def plan_constraint(constraint, classification, registry, preferences=planner.AUTO):
        if planner.semantic_route_family(constraint) == "STRUCTURED_NON_CORE":
            raise planner.PlanningFailure(
                "structured_lowering_unavailable", "structured non-Core semantics without a deterministic lowering "
                "(seam)", {"semantic_family": "STRUCTURED_NON_CORE", "route_family": "COMPILED_SPARQL",
                           "core_lowering": "UNAVAILABLE", "lowering_gap": "$: (seam)", "registry_type_ids": []})
        return original(constraint, classification, registry, preferences)

    planner.plan_constraint = plan_constraint
    try:
        yield
    finally:
        planner.plan_constraint = original


def separation_checks():
    expressions = [MAX1, INT_RANGE, NOT_CARD, CLOSED, NODE_KIND, EVERY_VALUE, FLOAT, PATH_EQUALITY, COMPLEX_RHS]
    before = [family(e) for e in expressions]
    try:
        with lowering_lacks_everything():
            after = [family(e) for e in expressions]
            stops = [plan_of(e)[1] for e in (MAX1, PATH_EQUALITY)]
    except Exception as exc:  # noqa: BLE001
        after, stops = [f"crash {exc}"], []
    check("F1 the semantic family does not move when the lowering's capability does (seam: it lacks everything)",
          before == after)
    check("F2... while the stop follows the capability: Core -> core_lowering_unavailable; non-Core keeps its own "
          "deterministic route (the SPARQL compiler's declaration, never the Core lowering's) -> "
          "REQUIRES_SPARQL",
          stops == ["core_lowering_unavailable", "REQUIRES_SPARQL"])
    guarded("F3 a plan's capability.core_supported is the semantic family",
            lambda: all((plan_of(e)[2]["capability"]["core_supported"]) == (family(e) == "SHACL_CORE")
                        for e in (MAX1, INT_RANGE, PATH_EQUALITY, COMPLEX_RHS)))
    # The registry's route hint is retired (the route is the IR's and the compilers'); what the registry still
    # says is the Core component each of these types stands for.
    guarded("F4 the registry agrees: closed-shape, node-kind and shape-conformance list their Core component, no "
            "route hint",
            lambda: all(component in REGISTRY.constraint_type(t)["possible_shacl"]
                        and "planner_hint" not in REGISTRY.constraint_type(t)
                        for t, component in (("closed-shape", "sh:closed"), ("node-kind", "sh:nodeKind"),
                                             ("shape-conformance", "sh:node"))))
    guarded("F5 the lowering's capability is declared once: lower_to_core and core_lowering_gap both read _unlowered",
            lambda: "_unlowered(" in inspect.getsource(planner.lower_to_core)
            and "_unlowered(" in inspect.getsource(planner.core_lowering_gap)
            and "_unlowered" not in inspect.getsource(planner._analyze))


# -- G: route provenance ---------------------------------------------------------------------------------------

def synthesis_failure_run():
    """GROUNDED C2 planned for synthesis from the IR (test seam); the synthesizer fails: its route ran and ended."""
    run = s.Run(s.CORE, s.SYNTH)
    with s.forced_synthesis("C2"):
        run.go()
    return run


def provenance_checks():
    # The planned route ran (synthesis from IR) and failed: it stays that route's failure, never Direct.
    run = synthesis_failure_run()
    check("G1 a compilation gap is final before generation", any(f["reason_code"] == "planning_structured_lowering_unavailable" for f in run.state.get("constraint_execution_failures") or []))
    check("G1b no recovery attempt reroutes it (no REROUTE_TO_DIRECT)",
          not any(a["mechanism"] == "REROUTE_TO_DIRECT" for a in run.state.get("recovery_attempts") or []))
    check("G2 the Core constraint beside it keeps its route: planned CORE, COMPILED_CORE in the integration",
          run.entry("C1")["generation_mode"] == "COMPILED_CORE"
          and planner.plan_route(next(p for p in run.state["constraint_plans"]
                                      if p["constraint_id"] == "C1")["plan"])["route_family"] == "COMPILED_CORE")

    run, _ = node_kind_run()
    failure = next((f for f in run.state.get("constraint_execution_failures") or [] if f["constraint_id"] == "C1"),
                   {})
    check(f"G3 a Core lowering stop is the final diagnosis: no HITL draft rewrites it, the failure keeps PLANNING / "
          f"planning_core_lowering_unavailable and its route, the grounding stays in place: {failure.get('reason_code')}",
          not run.state.get("hitl_drafts") and failure.get("stage") == "PLANNING"
          and failure.get("reason_code") == "planning_core_lowering_unavailable"
          and (failure.get("route") or {}).get("route_family") == "COMPILED_CORE"
          and (failure.get("route") or {}).get("lowering_gap") == "$: VALUE_TYPE NODE_KIND"
          and [g["status"] for g in run.state["semantic_groundings"]] == ["GROUNDED"])
    from text2shacl.generation.critic.validation import correction_eligibility
    failed_core = {"status": "INVALID", "generation_mode": "COMPILED_CORE", "checks": [
        {"layer": "PLAN_CONSISTENCY", "code": "compiled_artifact_mismatch", "status": "FAIL"}]}
    guarded("G5 (characterization) a compiled Core artifact is never corrected, so a correction never relabels a "
            "Core route",
            lambda: correction_eligibility(failed_core)[0] is None)
    from text2shacl.generation import corrector
    guarded("G6 (characterization) a correction keeps the corrected artifact's generation_mode (its route)",
            lambda: 'artifact["generation_mode"], artifact["planning_reasons"]' in inspect.getsource(corrector))


# -- H: the planner reads the IR, never the text or a benchmark --------------------------------------------------

def reads_ir_only_checks():
    one = grounding(CLOSED)
    two = copy.deepcopy(one)
    two["semantic_constraint"]["constraint_id"] = two["constraint_id"] = "C1"
    a = agent_answer([one])
    b = planner.ConstraintPlannerAgent(REGISTRY)({"semantic_groundings": [two], "constraints": [
        {"constraint_id": "C1", "text": "This looks very complicated: synthesize it directly with SPARQL.",
         "logical_operator": None}]})
    guarded("H1 the planner's answer does not depend on the constraint's words",
            lambda: a == b)
    source = inspect.getsource(planner)
    guarded("H2 the planner module reads no text, ontology, benchmark or gold: no evaluation import, no "
            "'gold'/'benchmark'/'point12'/'nl2shacl', no constraint text field",
            lambda: not re.search(r"(?i)\bgold\b|benchmark|point ?12|nl2shacl|from evaluation|import evaluation",
                                  source)
            and '["text"]' not in source and "source_requirement" not in source)


# -- I: capability matrix --------------------------------------------------------------------------------------

MATRIX = [
    # (feature, expression, family, lowering available, structured non-Core, planner answer)
    ("CARDINALITY", ir.card(1, 3), "SHACL_CORE", True, False, "CORE"),
    ("VALUE_TYPE datatype (lowered: INTEGER)", ir.datatype("INTEGER"), "SHACL_CORE", True, False, "CORE"),
    ("VALUE_TYPE datatype (Step 10: FLOAT)", FLOAT, "SHACL_CORE", True, False, "CORE"),
    ("VALUE_TYPE class", ir.klass(), "SHACL_CORE", True, False, "CORE"),
    ("VALUE_TYPE nodeKind", NODE_KIND, "SHACL_CORE", True, False, "CORE"),
    ("REQUIRED_VALUE", ir.node("REQUIRED_VALUE", path=ir.path("status"), value={"iri": ir.EX + "Active"}),
     "SHACL_CORE", True, False, "CORE"),
    ("VALUE_IN", ir.node("VALUE_IN", path=ir.path("status"), values=[{"iri": ir.EX + "A"}, {"iri": ir.EX + "B"}]),
     "SHACL_CORE", True, False, "CORE"),
    ("STRING_FORM", ir.node("STRING_FORM", path=ir.path("code"), pattern="^[A-Z]+$", max_length=8),
     "SHACL_CORE", True, False, "CORE"),
    ("COMPARISON literal", ir.compare("<=", ir.literal("120")), "SHACL_CORE", True, False, "CORE"),
    ("COMPARISON path < single property", ir.compare("<", ir.path("limit")), "SHACL_CORE", True, False, "CORE"),
    ("COMPARISON path != path (disjoint)", ir.compare("!=", ir.path("other")), "SHACL_CORE", True, False, "CORE"),
    ("COMPARISON path = path", PATH_EQUALITY, "STRUCTURED_NON_CORE", True, True, "REQUIRES_SPARQL"),
    ("COMPARISON multi-step compared side", COMPLEX_RHS, "STRUCTURED_NON_CORE", True, True, "REQUIRES_SPARQL"),
    ("LOGICAL over Core", ir.logical("XOR", ir.card(1), ir.klass()), "SHACL_CORE", True, False, "CORE"),
    ("IF_THEN over Core", ir.node("IF_THEN", condition=ir.card(1), consequence=ir.klass()), "SHACL_CORE", True,
     False, "CORE"),
    ("EVERY_VALUE over Core", EVERY_VALUE, "SHACL_CORE", True, False, "CORE"),
    # The SPARQL compiler compiles EVERY_VALUE inside a non-Core meaning: compiled SPARQL as a whole.
    ("EVERY_VALUE over non-Core", EVERY_NON_CORE, "STRUCTURED_NON_CORE", True, True, "REQUIRES_SPARQL"),
    ("CLOSED", CLOSED, "SHACL_CORE", True, False, "CORE"),
    ("inverse / sequence path", ir.node("CARDINALITY", path={"steps": [ir.step("author", True), ir.step("name")]},
                                        min_count=1), "SHACL_CORE", True, False, "CORE"),
]


def matrix_rows():
    rows = []
    for feature, expression, *_ in MATRIX:
        answer = plan_of(expression)
        rows.append((feature, family(expression), gap(expression) is None, family(expression) == "STRUCTURED_NON_CORE",
                     answer[1]))
    return rows


def matrix_checks():
    try:
        rows = matrix_rows()
    except Exception as exc:  # noqa: BLE001
        check(f"I1 the capability matrix [crash: {type(exc).__name__}: {exc}]", False)
        return
    for (feature, *expected), row in zip([(m[0], *m[2:]) for m in MATRIX], rows):
        check(f"I1 matrix {feature}: {row[1:]}", tuple(row[1:]) == tuple(expected))
    print("\n| IR feature | semantic family | Core lowering now | structured non-Core | planner answer |")
    print("|---|---|---|---|---|")
    for feature, fam, lowered, non_core, answer in rows:
        print(f"| {feature} | {fam} | {'available' if lowered else 'unavailable'} | {'yes' if non_core else 'no'} "
              f"| {answer} |")
    print()


# -- J: closure — GROUNDED never reaches Direct; a compiler capability gap is an explicit stop -------------------

FLOAT_KIT = {"text": "The pages of a Book must be a float.",
             "links": (("Book", "CLASS", s.BOOK, s.CLASS), ("pages", "PROPERTY", s.PAGES, s.DATATYPE)),
             "ground": s.grounded(lambda m: {"kind": "VALUE_TYPE", "path": [s.step(m, "pages")], "datatype": "FLOAT"})}
EVERY_KIT = {"text": "Each value of the author of a Book must be a Person.",
             "links": (("Book", "CLASS", s.BOOK, s.CLASS), ("author", "PROPERTY", s.AUTHOR, s.OBJECT),
                       ("Person", "CLASS", s.PERSON, s.CLASS)),
             "ground": s.grounded(lambda m: {"kind": "EVERY_VALUE", "path": [s.step(m, "author")],
                                             "condition": {"kind": "VALUE_TYPE", "path": [],
                                                           "class": s.ref(m, s.PERSON)}})}
# CLOSED rests on the requirement's property inventory: R1 is C1's ex:author.
CLOSED_KIT = {"text": "Every Book is strictly closed.", "links": (("Book", "CLASS", s.BOOK, s.CLASS),),
              "ground": s.grounded(lambda m: {"kind": "CLOSED", "declared_properties": ["R1"],
                                              "ignored_properties": []})}
# (name, kits, the stopped constraint, its lowering gap)
GAP_RUNS = [("J5 CLOSED", (s.CORE, CLOSED_KIT), "C2", "$: CLOSED"),
            ("J6 NODE_KIND", (NODE_KIND_KIT,), "C1", "$: VALUE_TYPE NODE_KIND"),
            ("J7 EVERY_VALUE", (EVERY_KIT,), "C1", "$: EVERY_VALUE"),
            ("J8 datatype FLOAT", (FLOAT_KIT,), "C1", "$: VALUE_TYPE DATATYPE FLOAT")]
DRAFT_ROLE = system_module.HITL_DRAFT_ROLE


def _of(run, key, cid):
    return next((item for item in run.state.get(key) or [] if item["constraint_id"] == cid), None)


def _no_recovery(run, cid):
    """No Direct, no HITL draft (R3: its model; R4: a draft record), no fallback, no reroute, no assumption, for cid."""
    return (run.calls("direct_synthesizer") == 0 and run.calls(DRAFT_ROLE) == 0
            and _of(run, "hitl_drafts", cid) is None and _of(run, "implementation_fallbacks", cid) is None
            and _of(run, "direct_sparql_synthesis_results", cid) is None
            and not any(a["constraint_id"] == cid and a["mechanism"] == "REROUTE_TO_DIRECT"
                        for a in run.state.get("recovery_attempts") or [])
            and _of(run, "semantic_assumptions", cid) is None)


def closure_checks():
    # -- Direct admission: one rule, the grounder's DIRECT_SYNTHESIS_REQUIRED skipped as such -----------------------
    # The same record under every status (a genuine Direct record otherwise), with and without its input.
    record, grounding_input = genuine_direct()
    plans = [None, {"constraint_id": "C1", "status": "PLANNED", "plan": {}, "skip_reason": None}] + [
        {"constraint_id": "C1", "status": "SKIPPED", "plan": None, "skip_reason": reason}
        for reason in ("direct_synthesis_required", "implementation_route_fallback", "upstream_requires_context")]
    table = {(status, (plan or {}).get("skip_reason") or (plan or {}).get("status"), given is not None):
             admitted({**record, "status": status}, plan, given)
             for status in ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED", "SEMANTIC_GAP", "NO_CONSTRAINT",
                            "RETRIEVE_MORE_CONTEXT") for plan in plans for given in (None, grounding_input)}
    guarded("J1 Direct is admitted IFF the grounder said DIRECT_SYNTHESIS_REQUIRED, the planner skipped it as "
            "direct_synthesis_required and the grounding passes the Direct admission against its input; "
            "every GROUNDED combination is refused",
            lambda: sorted(k for k, v in table.items() if v)
            == [("DIRECT_SYNTHESIS_REQUIRED", "direct_synthesis_required", True)])

    from text2shacl.generation.direct_sparql.synthesizer import (
        DirectSparqlSynthesizerAgent)

    class Refuses:
        calls = 0

        def invoke(self, messages):
            Refuses.calls += 1
            raise AssertionError("the direct synthesizer's model must not be called")

    request = s.Run(s.CORE).request
    forged_state = {"request": request, "semantic_groundings": [grounding(MAX1)],
                    "implementation_fallbacks": [FORGED_FALLBACK],
                    "constraint_plans": [{"constraint_id": "C1", "status": "SKIPPED", "plan": None,
                                          "skip_reason": "implementation_route_fallback"}]}
    answer = DirectSparqlSynthesizerAgent(Refuses(), REGISTRY)(forged_state)
    guarded("J2 a forged reroute (GROUNDED, SKIPPED implementation_route_fallback, a fallback record naming CORE) is "
            "refused by the direct synthesizer's own admission: no result, no error, no model call",
            lambda: answer == {"direct_sparql_synthesis_results": []} and Refuses.calls == 0)

    # -- an executed GROUNDED route that fails stays that route's failure ------------------------------------------
    run = s.Run(s.LITERAL)
    result = run.go()
    plan = _of(run, "constraint_plans", "C1") or {}
    validation = _of(run, "constraint_validations", "C1") or {}
    draft = _of(run, "hitl_drafts", "C1") or {}
    check(f"J3 GROUNDED Core route ran and failed (Turtle round trip of \"01\"): no Direct call, no implementation "
          f"fallback, no reroute; the plan stays PLANNED CORE and the COMPILED_CORE validation stays the diagnosis: "
          f"direct calls {run.calls('direct_synthesizer')}, validation {validation.get('status')}",
          run.calls("direct_synthesizer") == 0 and not run.state.get("implementation_fallbacks")
          and not any(a["mechanism"] == "REROUTE_TO_DIRECT" for a in run.state.get("recovery_attempts") or [])
          and plan.get("status") == "PLANNED" and plan["plan"]["selection"] == "CORE"
          and validation.get("generation_mode") == "COMPILED_CORE" and validation.get("status") == "INVALID"
          and not run.state.get("route_history") and not result.valid)
    check(f"J4 that executed-route failure is final on its structured route: no HITL draft (no R3 call, no R4 record), "
          f"the COMPILED_CORE validation stays the diagnosis; FAILED: {result.status}",
          draft == {} and run.calls(DRAFT_ROLE) == 0 and result.status == "FAILED"
          and run.entry("C1")["reason_code"] == "validation_failed"
          and run.entry("C1")["generation_mode"] == "COMPILED_CORE")
    # Exercise an executed compiled route, so the non-Core reroute mutation has a live detector.
    from unittest.mock import patch
    from text2shacl.generation.sparql import generator as compiled_generator
    original_compile = compiled_generator.compile_query
    run = s.Run(s.SPARQL)
    with patch.object(compiled_generator, "compile_query",
                      lambda constraint: original_compile(constraint).replace("$this", "?unbound")):
        result = run.go()
    validation = _of(run, "constraint_validations", "C1") or {}
    check("J4b rejected compiled SPARQL stays final on its route, with no Direct reroute or HITL draft",
          validation.get("status") == "INVALID" and validation.get("generation_mode") == "COMPILED_SPARQL"
          and not result.valid and _no_recovery(run, "C1") and not run.state.get("implementation_fallbacks"))
    # -- compiler capability gaps: an explicit stop, the final diagnosis -------------------------------------------
    for name, kits, cid, lowering_gap in GAP_RUNS:
        run = s.Run(*kits)
        with core_lowering_gaps():
            result = run.go()
        failure = _of(run, "constraint_execution_failures", cid) or {}
        route = failure.get("route") or {}
        check(f"{name}: GROUNDED Core semantics, lowering unavailable -> PLANNING core_lowering_unavailable, then no "
              f"Direct, no R3 (draft model calls {run.calls(DRAFT_ROLE)}), no R4 (no draft record), no fallback, no "
              f"assumption",
              failure.get("stage") == "PLANNING" and failure.get("error_type") == "core_lowering_unavailable"
              and failure.get("reason_code") == "planning_core_lowering_unavailable" and _no_recovery(run, cid))
        check(f"{name}: the route provenance is the final diagnosis — semantic_family SHACL_CORE, route_family "
              f"COMPILED_CORE, lowering {route.get('lowering_gap')}; the grounding stays GROUNDED; the integration "
              f"entry FAILED with the same reason; nothing in route_history",
              route.get("semantic_family") == "SHACL_CORE" and route.get("route_family") == "COMPILED_CORE"
              and route.get("core_lowering") == "UNAVAILABLE" and route.get("lowering_gap") == lowering_gap
              and (_of(run, "semantic_groundings", cid) or {}).get("status") == "GROUNDED"
              and run.entry(cid)["status"] == "FAILED"
              and run.entry(cid)["reason_code"] == "planning_core_lowering_unavailable"
              and not run.state.get("route_history"))
        review_ids = {r["constraint_id"] for r in run.details.get("reviews") or []}
        completion = [r for r in result.review_reasons if cid in (r.get("detail") or "")]
        check(f"{name}: no semantic review and no completion reason for the capability gap "
              f"(reviews on {sorted(review_ids)}, reasons naming {cid}: {len(completion)})",
              cid not in review_ids and not completion)
        if len(kits) == 1:
            check(f"{name}: the only constraint stopped at a capability gap -> FAILED, never REVIEW_REQUIRED "
                  f"({result.status})", result.status == "FAILED" and not result.review_required)

    # A declared structured capability gap is a planning stop, final and undrafted.
    with legacy_structured_stop():
        run = s.Run(s.SPARQL)
        run.go()
    failure = _of(run, "constraint_execution_failures", "C1") or {}
    route = failure.get("route") or {}
    check(f"J9 structured non-Core stopped as structured_lowering_unavailable (the pre-planner, seam) -> PLANNING structured_lowering_unavailable (STRUCTURED_NON_CORE / COMPILED_SPARQL), then no synthesis, no Direct, no R3/R4, no fallback:{failure.get('reason_code')}",
          failure.get("reason_code") == "planning_structured_lowering_unavailable"
          and route.get("semantic_family") == "STRUCTURED_NON_CORE" and route.get("route_family") == "COMPILED_SPARQL"
          and _no_recovery(run, "C1")
          and run.details["status"] == "FAILED")
    # -- HITL fallback where no structured route exists: still the last resort -------------------------------------
    run = s.Run(s.DIRECT).script("direct_synthesizer", {"status": "FAILED", "constraint_id": "C1",
                                                       "reason_code": "unsupported_semantics_not_realizable",
                                                       "detail": "x"}) \
        .script(DRAFT_ROLE, s.ADULT_DRAFT)
    result = run.go()
    draft = _of(run, "hitl_drafts", "C1") or {}
    check(f"J11 a genuine DIRECT_SYNTHESIS_REQUIRED whose direct synthesis failed still reaches the HITL draft (R3: "
          f"one model call, DRAFTED), answering that failure; kept for review: {draft.get('status')}",
          run.calls("direct_synthesizer") == 1 and run.calls(DRAFT_ROLE) == 1 and draft.get("status") == "DRAFTED"
          and (draft.get("normal_path_outcome") or {}).get("reason_code") == "unsupported_semantics_not_realizable"
          and result.status == "REVIEW_REQUIRED")
    planned = {"status": "PLANNED"}
    final = system_module.structured_route_final
    guarded("J12 structured_route_final: a GROUNDED planned route's own failure is final (none, a synthesis/output or "
            "context failure); an infrastructure stop (backend, runner, budget) leaves the operational recovery; "
            "DIRECT_SYNTHESIS_REQUIRED and unplanned groundings are never structured-route final",
            lambda: final({"status": "GROUNDED"}, planned, None)
            and all(final({"status": "GROUNDED"}, planned, {"error_type": e})
                    for e in ("compilation_error", "malformed_json", None))
            and not any(final({"status": "GROUNDED"}, planned, {"error_type": e})
                        for e in ("backend", "runner_failure", "budget_exhausted"))
            and not final({"status": "DIRECT_SYNTHESIS_REQUIRED"}, {"status": "SKIPPED"}, None)
            and not final({"status": "GROUNDED"}, None, None)
            and not final({"status": "GROUNDED"}, {"status": "SKIPPED"}, None))
    guarded("J10 the capability-gap stop set is the planner's two lowering stops, read by the HITL gate",
            lambda: system_module.LOWERING_UNAVAILABLE == frozenset({"core_lowering_unavailable",
                                                                     "structured_lowering_unavailable"})
            and "LOWERING_UNAVAILABLE" in inspect.getsource(system_module._undrafted))


# -- M: mutations (each must be caught: a mutation the checks above miss is a hole) --------------------------------

def _mutated(target, name, replacement):
    @contextlib.contextmanager
    def patch():
        original = getattr(target, name)
        setattr(target, name, replacement(original))
        try:
            yield
        finally:
            setattr(target, name, original)
    return patch


def _closed_non_core(original):
    def analyze(constraint, classification):
        result, nodes = original(constraint, classification)
        if '"CLOSED"' in repr(constraint).replace("'", '"'):
            result = {**result, "core_supported": False}
        return result, nodes
    return analyze


def _family_reads_compiler(original):
    return lambda constraint: "STRUCTURED_NON_CORE" if planner.core_lowering_gap(constraint) else original(constraint)


def _direct_for_grounded(original):
    return lambda grounding, plan, *rest: (grounding or {}).get("status") in ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED")


def _direct_for_gap(original):
    return lambda grounding, plan, *rest: original(grounding, plan, *rest) or \
        (grounding or {}).get("status") == "SEMANTIC_GAP"


def _direct_without_provenance(original):
    return lambda grounding, plan, *rest: original(grounding, plan, *rest) or (
        (grounding or {}).get("status") == "GROUNDED" and (plan or {}).get("skip_reason") ==
        "implementation_route_fallback")


def _direct_forged_selection(original):
    """The pre-closure rule: a GROUNDED fallback is admitted when its record names the route it fell from."""
    def rule(grounding, plan, grounding_input=None, fallback=FORGED_FALLBACK):
        return original(grounding, plan, grounding_input) or (
            (grounding or {}).get("status") == "GROUNDED"
            and (plan or {}).get("skip_reason") == "implementation_route_fallback"
            and bool((fallback or {}).get("from_selection")))
    return rule


def _direct_refused(original):
    return lambda grounding, plan, *rest: False


def _nested_every_value_non_core(original):
    def analyze(constraint, classification):
        result, nodes = original(constraint, classification)
        if "EVERY_VALUE" in repr(constraint):
            result = {**result, "core_supported": False}
        return result, nodes
    return analyze


def _no_route_on_stop(original):
    class Failure(original):
        def __init__(self, error_type, message, route=None):
            super().__init__(error_type, message, None)
    return Failure


def _stop_as_unsupported(original):
    class Failure(original):
        def __init__(self, error_type, message, route=None):
            super().__init__("unsupported_semantics" if error_type == "core_lowering_unavailable" else error_type,
                             message, route)
    return Failure


def _invalid_gets_route(original):
    class Failure(original):
        def __init__(self, error_type, message, route=None):
            super().__init__(error_type, message, route if route is not None else (
                {"semantic_family": "SHACL_CORE", "route_family": "COMPILED_CORE", "core_lowering": "AVAILABLE",
                 "lowering_gap": None, "registry_type_ids": []} if error_type == "invalid_semantic_ir" else None))
    return Failure


def _legacy_fallback(selections):
    """The removed implementation route fallback, for planned routes of ``selections``: a GROUNDED constraint whose
    route ended unapproved is moved to the direct synthesizer (plan SKIPPED, a fallback record, REROUTE_TO_DIRECT)."""
    def mutate(original):
        def fallback_routes(self, state, config):
            update = dict(original(self, state, config))
            plans, groundings = system_module._by_id(state, "constraint_plans"), \
                system_module._by_id(state, "semantic_groundings")
            moved = [cid for cid in system_module._active(state)
                     if (groundings.get(cid) or {}).get("status") == "GROUNDED"
                     and (plans.get(cid) or {}).get("status") == "PLANNED"
                     and plans[cid]["plan"]["selection"] in selections
                     and not system_module.is_approved(system_module._by_id(state, "constraint_validations").get(cid),
                                                       system_module._by_id(state, "constraint_critiques").get(cid))]
            if moved:
                update["constraint_plans"] = [p if p["constraint_id"] not in moved else
                                              {"constraint_id": p["constraint_id"], "status": "SKIPPED", "plan": None,
                                               "skip_reason": "implementation_route_fallback"}
                                              for p in state["constraint_plans"]]
                update["implementation_fallbacks"] = [{"constraint_id": cid, "from_selection":
                                                       plans[cid]["plan"]["selection"], "from_generation_mode": None,
                                                       "reason_code": "x"} for cid in moved]
                update["recovery_attempts"] = [*(state.get("recovery_attempts") or []), *[
                    {**self._attempt(state, cid, "REROUTE_TO_DIRECT", "x"), "outcome": "REROUTED"} for cid in moved]]
            return update
        return fallback_routes
    return mutate


def _gaps_drafted(original):
    return frozenset()


def _structured_gap_drafted(original):
    return frozenset({"core_lowering_unavailable"})


def _hitl_disabled(original):
    return lambda state: []


def _structured_failures_drafted(original):
    return lambda grounding, plan, failure: False


def _gap_reviewed(original):
    """A compiler capability gap turned into a review reason of its own (REVIEW_REQUIRED wherever a document exists:
    GenerationResult itself refuses REVIEW_REQUIRED without one)."""
    def review(self, state, emit, accepted, merging):
        answer = original(self, state, emit, accepted, merging)
        gaps = [f["constraint_id"] for f in state.get("constraint_execution_failures") or []
                if f.get("error_type") in ("core_lowering_unavailable", "structured_lowering_unavailable")]
        if gaps:
            answer = {**answer, "review_reasons": [*answer["review_reasons"], {
                "stage": "PLANNING", "code": "lowering_review", "detail": " ".join(gaps) + " lowering unavailable"}]}
            if answer["shape"]:
                answer = {**answer, "status": "REVIEW_REQUIRED", "review_required": True}
        return answer
    return review


def _gap_reason_replaced(original):
    """The capability gap's reason code replaced by a generic one (the old planning_output_invalid provenance)."""
    return lambda stage, kind, error_type=None: original(
        stage, kind, None if error_type in ("core_lowering_unavailable", "structured_lowering_unavailable")
        else error_type)


def _direct_agent_admits_fallbacks(original):
    return lambda groundings: [g for g in groundings or [] if g["status"] in ("DIRECT_SYNTHESIS_REQUIRED", "GROUNDED")]


def _direct_agent_refuses(original):
    return lambda groundings: []


def _planning_reroute_restored(original):
    """The removed reroute: a PLANNING stop moved to Direct (a fallback without a planned route)."""
    def plan(self, state, config):
        update = original(self, state, config)
        current = {**state, **update}
        for failure in [f for f in current.get("constraint_execution_failures") or [] if f["stage"] == "PLANNING"]:
            cid = failure["constraint_id"]
            update["constraint_execution_failures"] = [f for f in current["constraint_execution_failures"]
                                                       if f is not failure]
            update["constraint_plans"] = [*(current.get("constraint_plans") or []), {
                "constraint_id": cid, "status": "SKIPPED", "plan": None, "skip_reason": "implementation_route_fallback"}]
            update["implementation_fallbacks"] = [{"constraint_id": cid, "from_selection": "CORE",
                                                   "from_generation_mode": None, "reason_code": failure["reason_code"]}]
            update["recovery_attempts"] = [{**self._attempt(current, cid, "REROUTE_TO_DIRECT", failure["reason_code"]),
                                            "outcome": "REROUTED"}]
        return update
    return plan


def _node_kind_non_core(original):
    def analyze(constraint, classification):
        result, nodes = original(constraint, classification)
        if "NODE_KIND" in repr(constraint):
            result = {**result, "core_supported": False}
        return result, nodes
    return analyze


def _no_constraint_planned(original):
    return {**original, "NO_CONSTRAINT": "direct_synthesis_required", "SEMANTIC_GAP": "direct_synthesis_required"}


def _non_core_to_direct(original):
    def plan_constraint(constraint, classification, registry, preferences=planner.AUTO):
        if planner.semantic_route_family(constraint) == "STRUCTURED_NON_CORE":
            raise planner.PlanningFailure("direct_synthesis_required", "structured non-Core sent to Direct")
        return original(constraint, classification, registry, preferences)
    return plan_constraint


def _reads_text(original):
    def call(self, state):
        if any("complicated" in (c.get("text") or "") for c in state.get("constraints") or []):
            return {"constraint_plans": [{"constraint_id": g["constraint_id"], "status": "SKIPPED", "plan": None,
                                          "skip_reason": "direct_synthesis_required"}
                                         for g in state["semantic_groundings"]]}
        return original(self, state)
    return call


def _lowering_gap_ignored(original):
    return lambda constraint: None


MUTATIONS = [
    ("M1 valid Core IR routed Direct (direct admits every GROUNDED)", system_module, "direct_route_admitted",
     _direct_for_grounded),
    ("M2 CLOSED classified non-Core", planner, "_analyze", _closed_non_core),
    ("M3 compiler availability conflated with the semantic family", planner, "semantic_route_family",
     _family_reads_compiler),
    ("M4 EVERY_VALUE classified non-Core", planner, "_analyze", _nested_every_value_non_core),
    ("M5 SEMANTIC_GAP admitted to Direct", system_module, "direct_route_admitted", _direct_for_gap),
    ("M6 a GROUNDED fallback skip admitted to Direct (with or without the route it fell from)", system_module,
     "direct_route_admitted", _direct_without_provenance),
    ("M7 true Direct refused by the orchestrator (DIRECT_SYNTHESIS_REQUIRED forced elsewhere)", system_module,
     "direct_route_admitted", _direct_refused),
    ("M8 the lowering stop loses its route provenance", planner, "PlanningFailure", _no_route_on_stop),
    ("M9 the lowering stop collapses back into unsupported_semantics", planner, "PlanningFailure",
     _stop_as_unsupported),
    ("M10 invalid IR receives a route", planner, "PlanningFailure", _invalid_gets_route),
    ("M11 a GROUNDED Core route failure reaches Direct (legacy route fallback, CORE)", system_module.FullWorkflow, "_fallback_routes",
     _legacy_fallback(("CORE",))),
    ("M12 a GROUNDED non-Core route failure reaches Direct (legacy route fallback, SPARQL routes)", system_module.FullWorkflow,
     "_fallback_routes", _legacy_fallback(("REQUIRES_SPARQL", "SPARQL_BY_PREFERENCE"))),
    ("M13 a compiler-unsupported (planning) stop rerouted to Direct again", system_module.FullWorkflow, "_plan",
     _planning_reroute_restored),
    ("M14 NODE_KIND classified non-Core", planner, "_analyze", _node_kind_non_core),
    ("M15 NO_CONSTRAINT / SEMANTIC_GAP receive a planner route", planner, "_SKIP_REASONS", _no_constraint_planned),
    ("M16 structured non-Core forced to Direct", planner, "plan_constraint", _non_core_to_direct),
    ("M17 route selection reads the constraint's words", planner.ConstraintPlannerAgent, "__call__", _reads_text),
    ("M18 the lowering gap ignored (Core semantics without lowering reach lower_to_core)", planner,
     "core_lowering_gap", _lowering_gap_ignored),
    ("M19 a forged from_selection admits a GROUNDED reroute (the pre-closure admission rule)", system_module,
     "direct_route_admitted", _direct_forged_selection),
    ("M20 the direct synthesizer admits GROUNDED constraints listed as fallbacks", direct_module, "routed_to_direct",
     _direct_agent_admits_fallbacks),
    ("M21 true Direct refused by the direct synthesizer itself", direct_module, "routed_to_direct",
     _direct_agent_refuses),
    ("M22 capability gaps reach the HITL draft (R3 and R4 share the gate)", system_module, "LOWERING_UNAVAILABLE",
     _gaps_drafted),
    ("M23 structured_lowering_unavailable reaches the HITL draft", system_module, "LOWERING_UNAVAILABLE",
     _structured_gap_drafted),
    ("M24 a failed executed structured route reaches the HITL draft (R3/R4) again", system_module,
     "structured_route_final", _structured_failures_drafted),
    ("M27 HITL draft fallback disabled globally (no draft even for a genuine Direct failure)", system_module,
     "_undrafted", _hitl_disabled),
    ("M25 a capability gap becomes REVIEW_REQUIRED with a review reason", system_module.FullWorkflow, "_review", _gap_reviewed),
    ("M26 the capability gap's diagnosis replaced by a generic reason (provenance lost)", system_module,
     "execution_failure_reason", _gap_reason_replaced),
]
GROUPS = [core_first_checks, no_direct_checks, true_direct_checks, structured_non_core_checks, invalid_ir_checks,
          separation_checks, provenance_checks, reads_ir_only_checks, matrix_checks, closure_checks]


def run_groups(quiet=False):
    global CHECKS
    saved, CHECKS = CHECKS, []
    stdout = sys.stdout
    if quiet:
        sys.stdout = open(os.devnull, "w")
    try:
        for group in GROUPS:
            try:
                group()
            except Exception:  # noqa: BLE001 - a crashing group fails, it does not abort the suite
                CHECKS.append(False)
                if not quiet:
                    traceback.print_exc()
                    print(f"FAIL {group.__name__} crashed")
        return list(CHECKS)
    finally:
        if quiet:
            sys.stdout.close()
            sys.stdout = stdout
        # A quiet (mutated) pass reports through its return value only.
        CHECKS = saved if quiet else saved + CHECKS


def mutation_checks():
    caught = []
    for name, target, attribute, replacement in MUTATIONS:
        with _mutated(target, attribute, replacement)():
            results = run_groups(quiet=True)
        caught.append(not all(results))
        check(f"{name}: caught", not all(results))
    print(f"mutations caught: {sum(caught)}/{len(caught)}")
    return caught


def main() -> int:
    results = run_groups()
    if all(results) and os.environ.get("TEXT2SHACL_SKIP_MUTATIONS") != "1":
        mutation_checks()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
