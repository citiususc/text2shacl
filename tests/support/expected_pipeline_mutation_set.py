"""The mutations: each reintroduces one cross-stage authority or routing regression into the CURRENT pipeline
(or one blind spot into the E2E gate), and the corpus must catch it — a check of the named scenarios fails,
or a scenario crashes, while it is applied.

    MUTATIONS = [(mid, name, scenario_ids, patch_factory),...]   # patch_factory() -> a context manager

Test-side only: production never reads this module. Every patch is undone on exit. Where a mutation already
reintroduces the defect at the same production point, its factory is reused (``integration_mutations``), so both suites
exercise one definition.
"""

from __future__ import annotations

import contextlib
import copy
import os
import sys
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))

import text2shacl.generation.critic.agent as critic_module  # noqa: E402
import text2shacl.generation.planning.planner as planner_module  # noqa: E402
import text2shacl.generation.core_generator as core_module  # noqa: E402
import text2shacl.generation.corrector as corrector_module  # noqa: E402
import text2shacl.generation.direct_sparql.synthesizer as direct_module  # noqa: E402
import text2shacl.understanding.grounding.node as grounder_agent_module  # noqa: E402
import text2shacl.understanding.grounding.grounding_input as grounding_input_module  # noqa: E402
import text2shacl.understanding.linking.runner as linking_runner_module  # noqa: E402
import text2shacl.understanding.grounding.grounder as grounder_module  # noqa: E402
import tests.support.integration_mutations as s22  # noqa: E402
import tests.support.expected_pipeline_harness as harness  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.critic import validation as critic_validation# noqa: E402
from text2shacl.generation.sparql.inspection import inspect_sparql_query  # noqa: E402

PERSON = harness.iri("Person")


def attr(target, name, value):
    return lambda: mock.patch.object(target, name, value)


def several(*factories):
    def patch():
        stack = contextlib.ExitStack()
        for factory in factories:
            stack.enter_context(factory())
        return stack
    return patch


def everywhere(original, make):
    """``original`` (a function) replaced by ``make(original)`` in every loaded text2shacl module bound to it by name."""
    def patch():
        replacement = make(original)
        stack = contextlib.ExitStack()
        for name, module in list(sys.modules.items()):
            if not (name.startswith("text2shacl") and module is not None):
                continue
            for attribute, value in list(vars(module).items()):
                if value is original:
                    stack.enter_context(mock.patch.object(module, attribute, replacement))
        return stack
    return patch


def _s22(number):
    """A mutation's factory, by its number."""
    return next(factory for name, _, factory in s22.MUTATIONS if name.split(" ", 1)[0] == str(number))


# -- authority (Linker, Context, Target Selector) ---------------------------------------------------------------------

def _no_links(original):
    def authorized_terms(grounding_input):
        return [t for t in original(grounding_input) if t["source"] != "link"]
    return authorized_terms


def _evidence_as_authority():
    """Context X refs resolve as condition terms and the final unauthorized check is silenced (both grounder layers)."""
    term_original = grounder_module._Reader.term

    def term(self, ref, where):
        if isinstance(ref, str) and ref in self.evidence_refs:
            entity = self.evidence_refs[ref]
            return grounder_module._Term(ref, entity["iri"], (), (), ("object_property", "datatype_property"), (),
                                         entity.get("kind"), True)
        return term_original(self, ref, where)

    return several(attr(grounder_module._Reader, "term", term),
                   everywhere(grounder_module.unauthorized_terms, lambda original: lambda *a, **k: []))


def _stale_link(original):
    def link_changed(self, state, cid, revised, **kwargs):
        update = original(self, state, cid, revised, **kwargs)
        # The revised linking result is dropped: downstream keeps reading the pre-revision link.
        update.pop("ontology_linking_results", None)
        return update
    return link_changed


def _selection_ignored(original):
    def build(*args, target_selection=None, **kwargs):
        if target_selection is not None:
            target_selection = copy.deepcopy(target_selection)
            selection = target_selection.get("selection") or {}
            if selection.get("target"):
                selection["target"]["uri"] = PERSON
        return original(*args, target_selection=target_selection, **kwargs)
    return build


def _invented_target(original):
    def ground(*args, **kwargs):
        execution = original(*args, **kwargs)
        outcome = getattr(execution, "outcome", None) or {}
        focus = (outcome.get("semantic_constraint") or {}).get("focus")
        if focus:
            focus["entity_iri"] = PERSON
        return execution
    return ground


def _scope_as_condition(original):
    def authorized_terms(grounding_input):
        found = original(grounding_input)
        selection = (grounding_input.get("target_selection") or {}).get("selection") or {}
        if any(str(link).startswith("L:R.") for link in selection.get("link_ids") or ()):
            found.append({"uri": selection["target"]["uri"], "source": "configured", "ref": "scope",
                          "mention_id": None, "entity_types": ["class"], "role": "class"})
        return found
    return authorized_terms


def _always_eligible(original):
    def eligibility(*args, **kwargs):
        found = original(*args, **kwargs)
        return {**found, "reasons": list(found.get("reasons") or []) or ["forced_by_mutation"]}
    return eligibility


def _evidence_always_new(original):
    def expand(*args, **kwargs):
        context, info = original(*args, **kwargs)
        if context.get("expansions"):
            context["expansions"][-1]["no_new_evidence"] = False
        return context, info
    return expand


# -- routing (Planner, Direct admission) ------------------------------------------------------------------------------

def _plans_to_direct(implementation=None, existential=False):
    original = planner_module.ConstraintPlannerAgent.__call__

    def call(self, state):
        update = original(self, state)
        groundings = {g["constraint_id"]: g for g in state.get("semantic_groundings") or []}
        for result in update.get("constraint_plans") or []:
            plan = result.get("plan") or {}
            expression = ((groundings.get(result["constraint_id"]) or {}).get("semantic_constraint") or {}).get(
                "expression") or {}
            hit = (result["status"] == "PLANNED" and (implementation is None or plan.get("implementation") == implementation)
                   and (not existential or (expression.get("kind") == "LOGICAL" and expression.get("operator") == "NOT")))
            if hit:
                result.update(status="SKIPPED", plan=None, skip_reason="direct_synthesis_required")
                groundings[result["constraint_id"]]["status"] = "DIRECT_SYNTHESIS_REQUIRED"
        return update
    return attr(planner_module.ConstraintPlannerAgent, "__call__", call)


def _gap_to_direct():
    original = grounder_agent_module.SemanticGrounderAgent.__call__

    def call(self, state):
        update = original(self, state)
        for record in update.get("semantic_groundings") or []:
            if record["status"] == "SEMANTIC_GAP":
                record.update(status="DIRECT_SYNTHESIS_REQUIRED", reason={
                    "reason_code": "unsupported_semantics", "detail": "mutation", "feature": "QUALIFIED_VALUE_COUNT",
                    "phrase": "editor"})
        return update
    return attr(grounder_agent_module.SemanticGrounderAgent, "__call__", call)


def _failed_structured_to_direct(original):
    def admitted(grounding, plan, grounding_input):
        return original(grounding, plan, grounding_input) or ((grounding or {}).get("status") == "GROUNDED"
                                                             and (plan or {}).get("status") == "PLANNED")
    return admitted


# -- implementation authority (Direct, Critic, Corrector) -------------------------------------------------------------

def _query_iris_authorized(original):
    def check(query, declared, fact_ids, authorized, facts, *args, **kwargs):
        named = set(inspect_sparql_query(query)["iris"]) if isinstance(query, str) else set()
        return original(query, declared, fact_ids, set(authorized) | named, facts, *args, **kwargs)
    return check


def _target_free_interpretation(original):
    def check(value, *, target, authorized, used):
        moved = (value or {}).get("target_iri") if isinstance(value, dict) else None
        return original(value, target=moved or target, authorized=authorized, used=used)
    return check


def _critic_everywhere(original):
    def reason(validation):
        found = original(validation)
        return None if found in ("compiled_from_ir", "ir_semantically_verified", "ir_route_not_semantically_verified") else found
    return reason


def _critic_detail_to_corrector(original):
    def correction(direct, authority, context, grounding, validation, critique, *args, **kwargs):
        material = original(direct, authority, context, grounding, validation, critique, *args, **kwargs)
        details = [r.get("detail") for r in (critique or {}).get("axis_reviews") or [] if r.get("detail")]
        material["payload"]["critic_details"] = details
        return material
    return correction


def _corrector_retargets(original):
    def correction(*args, **kwargs):
        from text2shacl.shacl.target_specs import target_spec
        material = original(*args, **kwargs)
        material["target"] = target_spec("CLASS", PERSON)
        return material
    return correction


def _corrector_reroutes(original):
    def build(constraint_id, target, query, generation_mode, *args, **kwargs):
        if generation_mode == "SYNTHESIZED_FROM_REQUIREMENT":
            generation_mode = "COMPILED_SPARQL"
        return original(constraint_id, target, query, generation_mode, *args, **kwargs)
    return build


def _no_foreign_terms(original):
    def gaps(*args, **kwargs):
        required, missing, foreign = original(*args, **kwargs)
        return required, missing, set()
    return gaps


def _critic_rescues(original):
    def approved(validation, critique=None):
        return original(validation, critique) or (critique or {}).get("status") in ("APPROVED", "NOT_APPLICABLE")
    return approved


def _feature_swapped(original):
    def contract(grounding):
        found = original(grounding)
        return {**found, "feature": "AGGREGATE"} if found else found
    return contract


def _ir_changed(original):
    def generate(plan, *args, **kwargs):
        plan = copy.deepcopy(plan)
        for step in ((plan.get("core_plan") or {}).get("path") or {}).get("steps") or []:
            if step.get("property_iri") == harness.iri("title"):
                step["property_iri"] = harness.iri("isbn")
        return original(plan, *args, **kwargs)
    return generate


def _swapped_linear():
    order = list(system_module._LINEAR)
    v, c = order.index("validate"), order.index("criticise")
    order[v], order[c] = order[c], order[v]
    return attr(system_module, "_LINEAR", tuple(order))


def _no_invalidation(original):
    return lambda state, cids, last: {}


def _sibling_clears(state, owners=None):
    """One sibling without an approved artifact clears every sibling's contribution (case-level erasure)."""
    items = s22.ORIGINAL["contributions"](state, owners)
    if any(item["status"] not in ("READY", "NO_CONSTRAINT") for item in items):
        for item in items:
            item.update(status="FAILED", artifact=None, included=False)
    return items


def _gap_placeholder(state, owners=None):
    """A SEMANTIC_GAP constraint's contribution presented as a normal-path placeholder artifact (READY, Core)."""
    items = s22.ORIGINAL["contributions"](state, owners)
    gaps = {g["constraint_id"] for g in state.get("semantic_groundings") or [] if g["status"] == "SEMANTIC_GAP"}
    for item in items:
        if item["constraint_id"] in gaps:
            item.update(status="READY", generation_mode="COMPILED_CORE")
    return items


# -- the E2E gate itself ----------------------------------------------------------------------------------------------

def _retry_blind():
    original = harness.StrictModel.expect

    def expect(self, label, reply, *, cid=None, retry=False, key=None):
        return original(self, label, reply, cid=cid, retry=False, key=key)
    return attr(harness.StrictModel, "expect", expect)


def _gold_in_request():
    original = harness.E2E.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.request.options["gold_shacl"] = "experiments/point12/gold.ttl"
    return attr(harness.E2E, "__init__", init)


def _production_imports_evaluation():
    original = Path.read_text

    def read_text(self, *args, **kwargs):
        text = original(self, *args, **kwargs)
        return text + "\nimport evaluation.metrics.semantic_fidelity\n" if self.name == "integrator.py" else text
    return attr(Path, "read_text", read_text)


MUTATIONS = [
    ("M01", "Linker output ignored by Grounder", ["E2E-01", "E2E-03"],
     everywhere(grounding_input_module.authorized_terms, _no_links)),
    ("M02", "Context X accepted as authority", ["E2E-09"], _evidence_as_authority()),
    ("M03", "stale pre-Revision link used downstream", ["E2E-11"],
     attr(system_module.FullWorkflow, "_link_changed",
          _stale_link(system_module.FullWorkflow._link_changed))),
    ("M04", "Target Selector result ignored", ["E2E-01", "E2E-13"],
     everywhere(grounding_input_module.build_constraint_grounding_input, _selection_ignored)),
    ("M05", "Grounder invents target", ["E2E-01"], everywhere(grounder_module.ground_constraint, _invented_target)),
    ("M06", "Core-capable IR routed to Direct", ["E2E-01"], _plans_to_direct("CORE")),
    ("M07", "structured non-Core routed to Direct", ["E2E-03"], _plans_to_direct("SPARQL")),
    ("M08", "missing authority routed to Direct", ["E2E-08", "E2E-08H"], _gap_to_direct()),
    # The orchestrator's gate (direct_route_admitted) and the Direct Synthesizer's own route filter
    # (routed_to_direct) both keep a GROUNDED constraint away: one alone is masked by the other; this removes both.
    ("M09", "structured generation failure routed to Direct", ["E2E-16B"],
     several(everywhere(system_module.direct_route_admitted, _failed_structured_to_direct),
             everywhere(direct_module.routed_to_direct, lambda original: lambda groundings: list(groundings or [])))),
    ("M10", "structured generation failure routed to HITL NL fallback", ["E2E-16B"],
     everywhere(system_module.structured_route_final, lambda original: lambda *a, **k: False)),
    ("M11", "Direct accepted without admitted feature", ["E2E-18"],
     everywhere(grounder_module.direct_grounding_problem, lambda original: lambda *a, **k: None)),
    ("M12", "representable existential treated as Direct", ["E2E-07"], _plans_to_direct("CORE", existential=True)),
    ("M13", "Planner Direct gate bypassed", ["E2E-18"],
     attr(planner_module, "_direct_refusal", lambda *a, **k: None)),
    ("M14", "unauthorized Direct URI reaches the artifact", ["E2E-19"],
     attr(direct_module, "check_query", _query_iris_authorized(direct_module.check_query))),
    ("M15", "Direct target mutation accepted", ["E2E-20"],
     everywhere(direct_module.check_interpretation, _target_free_interpretation)),
    ("M16", "Critic invoked for COMPILED_CORE", ["E2E-01"],
     everywhere(critic_validation.not_applicable_reason, _critic_everywhere)),
    ("M17", "Critic invoked for COMPILED_SPARQL", ["E2E-03"],
     everywhere(critic_validation.not_applicable_reason, _critic_everywhere)),
    ("M18", "Critic reinterprets structured IR (COMPILED_SPARQL reviewed)", ["E2E-03"],
     everywhere(critic_validation.not_applicable_reason, _critic_everywhere)),
    ("M19", "Corrector receives raw Critic detail", ["E2E-21"],
     attr(corrector_module, "requirement_correction", _critic_detail_to_corrector(corrector_module.requirement_correction))),
    ("M20", "Corrector changes target", ["E2E-06"],
     attr(corrector_module, "requirement_correction", _corrector_retargets(corrector_module.requirement_correction))),
    # Two independent Corrector layers refuse a foreign URI (the query preflight and the decided-terms check): a
    # mutation of one alone is masked by the other (recorded in the report); this one removes both.
    ("M21", "Corrector changes authorized ontology URI", ["E2E-31"],
     several(attr(corrector_module, "check_query", _query_iris_authorized(corrector_module.check_query)),
             attr(corrector_module, "decided_term_gaps", _no_foreign_terms(corrector_module.decided_term_gaps)))),
    ("M22", "Corrector changes route", ["E2E-06"],
     attr(corrector_module, "build_sparql_artifact", _corrector_reroutes(corrector_module.build_sparql_artifact))),
    ("M23", "Critic verdict rescues a deterministic failure", ["E2E-17"],
     everywhere(critic_validation.is_approved, _critic_rescues)),
    ("M24", "failed corrected candidate becomes selected", ["E2E-33"], _s22(38)),
    ("M25", "approved artifact replaced by a later draft", ["E2E-22"],
     everywhere(s22.ORIGINAL["contributions"], lambda original: s22._latest_wins)),
    ("M26", "artifact digest approval check bypassed", ["E2E-23"],
     s22._binding_everywhere(lambda *a, **k: None)),
    ("M27", "sibling failure erases an approved sibling", ["E2E-25"],
     everywhere(s22.ORIGINAL["contributions"], lambda original: _sibling_clears)),
    ("M28", "NO_CONSTRAINT creates a placeholder artifact", ["E2E-28", "E2E-15"], _s22(9)),
    ("M29", "GAP creates a placeholder artifact", ["E2E-32", "E2E-08"],
     everywhere(s22.ORIGINAL["contributions"], lambda original: _gap_placeholder)),
    ("M30", "Integrator merges same-target shapes", ["E2E-02", "E2E-24"], _s22(11)),
    ("M31", "integration root collision silently merges artifacts", ["E2E-27"], _s22(13)),
    ("M32", "selected artifact omitted from the final graph", ["E2E-01", "E2E-24"], _s22(31)),
    ("M33", "rejected artifact affects final semantics", ["E2E-06"], _s22(4)),
    ("M34", "LinkRevision called without new evidence", ["E2E-12", "E2E-08H"],
     everywhere(linking_runner_module.revision_eligibility, _always_eligible)),
    ("M35", "context consultation loops after no new evidence", ["E2E-10"],
     everywhere(system_module.expand_context, _evidence_always_new)),
    ("M36", "scope mention becomes a local condition term", ["E2E-13"],
     everywhere(grounding_input_module.authorized_terms, _scope_as_condition)),
    ("M37", "Direct feature changes between Grounder and Critic", ["E2E-05"],
     everywhere(critic_module.admitted_direct_contract, _feature_swapped)),
    ("M38", "IR changes between Planner and Generator", ["E2E-01"],
     everywhere(core_module.generate_core_artifact, _ir_changed)),
    ("M39", "unexpected model retry not detected (gate)", ["E2E-30", "E2E-09"], _retry_blind()),
    ("M40", "unused scripted response tolerated (gate)", ["S-01"],
     attr(harness.E2E, "unused", lambda self: {})),
    ("M41", "route call order violated (Critic before Validator)", ["E2E-06"], _swapped_linear()),
    ("M42", "gold/reference reaches the E2E production input", ["S-04"], _gold_in_request()),
    ("M43", "production imports evaluation code", ["S-05"], _production_imports_evaluation()),
    ("M44", "resume accepts an obsolete Direct", ["R-01"],
     everywhere(system_module._invalidated, _no_invalidation)),
    ("M45", "resume/selection accepts an artifact with a mismatched digest", ["E2E-23", "R-02"],
     s22._binding_everywhere(lambda *a, **k: None)),
    # architecture-specific
    ("M46", "unexpected call absorbed by the gate (S-02 gate blind)", ["S-02"],
     attr(harness.Ledger, "record", lambda self, entry: self.calls.append({**entry, "seq": 0})
          if entry.get("kind") != "unexpected" else None)),
    ("M47", "LinkRevision's target re-selection skipped (stale selection kept)", ["E2E-11"],
     everywhere(system_module._selection_rests_on, lambda original: lambda *a, **k: False)),
]
