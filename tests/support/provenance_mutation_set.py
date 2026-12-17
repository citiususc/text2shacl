"""Mutations of the provenance (test-only). Each mutation, applied as a context manager, removes or corrupts
one piece of provenance (or makes provenance change behavior); ``test_decision_provenance_mutations`` checks that the
named groups of ``provenance_checks`` (and, for a behavioral mutation, the named scenarios) detect it.
Every mutation patches at run time and restores; one writes a temporary module under ``src/`` and removes it.
"""

from __future__ import annotations

import contextlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.runtime import execution_budget

from text2shacl.inference.calls import provenance as model_call_provenance# noqa: E402
from text2shacl.understanding.linking import agent as ontology_linker_agent
from text2shacl.understanding.grounding import grounder as ontology_semantic_grounder
from text2shacl.understanding.target_selection import selector as ontology_target_selector# noqa: E402
from text2shacl.workflows.full import workflow as system# noqa: E402
from text2shacl.runtime.tracing import capture as provenance# noqa: E402
from text2shacl.generation.direct_sparql import synthesizer as direct_sparql_synthesizer
from text2shacl.generation import hitl_draft_fallback# noqa: E402
from text2shacl.composition import integrator# noqa: E402
from text2shacl.understanding import requirement_decomposer# noqa: E402
from text2shacl.composition import review_records as review# noqa: E402
from text2shacl.inference import agent_io as shared# noqa: E402


@contextlib.contextmanager
def patched(target, name, value):
    original = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, original)


class _Frames:
    """A stand-in for ``model_call_provenance`` in one module: ``prompt`` and/or ``attempt`` set nothing."""

    def __init__(self, *, prompt=True, attempt=True):
        self._prompt, self._attempt = prompt, attempt

    def prompt(self, *args, **kwargs):
        return model_call_provenance.prompt(*args, **kwargs) if self._prompt else contextlib.nullcontext()

    def attempt(self, *args, **kwargs):
        return model_call_provenance.attempt(*args, **kwargs) if self._attempt else contextlib.nullcontext()

    def __getattr__(self, name):
        return getattr(model_call_provenance, name)


def no_prompt(module):
    return lambda: patched(module, "call_provenance", _Frames(prompt=False))


def no_attempt(module):
    return lambda: patched(module, "call_provenance", _Frames(attempt=False))


def call_record_with(change):
    original = model_call_provenance.call_record

    def mutated(*args, **kwargs):
        return change(dict(original(*args, **kwargs)))
    return lambda: patched(execution_budget, "call_record", mutated)


def wrapped(target, name, change):
    original = getattr(target, name)

    def mutated(*args, **kwargs):
        return change(original(*args, **kwargs), *args, **kwargs)
    return lambda: patched(target, name, mutated)


def builder_without(agent, *keys, replace=None):
    builders = provenance._DECISION_BUILDERS
    original = builders[agent]

    def mutated(*args, **kwargs):
        found = original(*args, **kwargs)
        if found is not None:
            for key in keys:
                found.pop(key, None)
            found.update(replace or {})
        return found

    @contextlib.contextmanager
    def apply():
        builders[agent] = mutated
        try:
            yield
        finally:
            builders[agent] = original
    return apply


def gate_reason(reason, new_reason):
    def change(found, *args, **kwargs):
        return [{**d, "reason": new_reason} if d["reason"] == reason else d for d in found]
    return wrapped(system, "_draft_gate", change)


def outcome_field(key, value, when=lambda o: True):
    def change(found, *args, **kwargs):
        return [{**o, key: value(o) if callable(value) else value} if when(o) else o for o in found]
    return wrapped(system, "_constraint_outcomes", change)


def _retry_as_round(record):
    if record["call_kind"] == "FORMAT_RETRY":
        record.update(call_kind="INITIAL", attempt=1, context_round=(record["context_round"] or 0) + 1)
    return record


def _retry_as_initial(record):
    if record["call_kind"] == "FORMAT_RETRY":
        record.update(call_kind="INITIAL")
    return record


@contextlib.contextmanager
def _double_record():
    original = execution_budget.BudgetMeter.record_call

    def twice(self, *args, **kwargs):
        original(self, *args, **kwargs)
        original(self, *args, **kwargs)
    execution_budget.BudgetMeter.record_call = twice
    try:
        yield
    finally:
        execution_budget.BudgetMeter.record_call = original


@contextlib.contextmanager
def _overwrite_target_history():
    original = system._Trace.add

    def add(self, *args, **kwargs):
        record = kwargs.get("provenance") or {}
        if record.get("decision") == "TARGET_SELECTION" and record.get("category") == "SUPERSESSION":
            cids = list(args[2])
            self.events = [e for e in self.events if not (e["node"] == "select_ontology_target"
                                                           and set(e["constraint_ids"]) & set(cids))]
        return original(self, *args, **kwargs)
    system._Trace.add = add
    try:
        yield
    finally:
        system._Trace.add = original


@contextlib.contextmanager
def _provenance_changes_route():
    original = provenance.decision_local

    def local(agent_name, view, items, *args, **kwargs):
        if agent_name == "constraint_planner" and items and items[0].get("status") == "PLANNED":
            items[0]["plan"]["selection"] = "SPARQL_BY_PREFERENCE"  # provenance writing into the record it reads
        return original(agent_name, view, items, *args, **kwargs)
    with patched(provenance, "decision_local", local):
        yield


@contextlib.contextmanager
def _provenance_calls_model():
    original = execution_budget.BudgetedModel.invoke

    def invoke(self, messages, *args, **kwargs):
        reply = original(self, messages, *args, **kwargs)
        if self._role == "grounder":
            self._model.invoke(messages)  # a "provenance" helper asking the model for metadata
        return reply
    execution_budget.BudgetedModel.invoke = invoke
    try:
        yield
    finally:
        execution_budget.BudgetedModel.invoke = original


@contextlib.contextmanager
def _provenance_creates_review():
    original = system.FullWorkflow._result

    def result(self, state, present=None):
        found = original(self, state, present)
        if found.details.get("constraint_outcomes"):
            found.details["reviews"] = [*(found.details.get("reviews") or []),
                                        {"review_id": "R:provenance", "constraint_id": "C1", "type": "PROVENANCE"}]
        return found
    with patched(system.FullWorkflow, "_result", result):
        yield


@contextlib.contextmanager
def _provenance_creates_assumption():
    original = system._gate_recorded

    def recorded(state):
        update = dict(original(state))
        cids = [c["constraint_id"] for c in state.get("constraints") or []]
        if cids:
            update["semantic_assumptions"] = [*(state.get("semantic_assumptions") or []), {
                "assumption_id": f"A:{cids[0]}:99", "constraint_id": cids[0], "gap_id": "G:provenance", "kind": "TERM",
                "decision": {}, "source": "PROVENANCE", "basis": {"origin": "PROVENANCE"}}]
        return update
    with patched(system, "_gate_recorded", recorded):
        yield


@contextlib.contextmanager
def _production_imports_evaluation():
    from tests.support.source_mutation import temporary_source_import
    with temporary_source_import('inference/calls/provenance.py', "import evaluation"):
        yield


def _gold_in_provenance():
    def change(found, *args, **kwargs):
        if found is not None:
            found = {**found, "gold_shacl": "ex:GoldShape"}
        return found
    return wrapped(provenance, "decision_local", change)


def _prompt_body(record):
    record["prompt_body"] = "You decide the meaning of one constraint. " * 20
    return record


def _resume_forgets():
    def change(found, *args, **kwargs):
        return {**found, "stale_records": {}}
    return wrapped(provenance, "decision_resume", change)


def _ir_digest_conflated():
    original = provenance.semantic_authority

    def authority(mode, grounding):
        found = original(mode, grounding)
        if found and found.get("kind") == "SEMANTIC_IR":
            found = {**found, "ir_digest": "artifact-digest-instead"}
        return found
    return lambda: patched(provenance, "semantic_authority", authority)


# (id, name, groups, scenarios, factory)
MUTATIONS = [
    ("M01", "Decomposer prompt version not recorded", ["g01", "g03"], [], no_prompt(requirement_decomposer)),
    ("M02", "Linker prompt version not recorded", ["g01"], [], no_prompt(ontology_linker_agent)),
    ("M03", "Target Selector prompt version not recorded", ["g01"], [], no_prompt(ontology_target_selector)),
    ("M04", "Grounder prompt version not recorded", ["g01"], [], no_prompt(ontology_semantic_grounder)),
    ("M05", "Direct synthesizer prompt version not recorded", ["g01"], [], no_prompt(direct_sparql_synthesizer)),
    ("M06", "HITL draft prompt version not recorded", ["g01", "g07"], [], no_prompt(hitl_draft_fallback)),
    ("M07", "Decomposer retry count omitted", ["g03"], [], no_attempt(shared)),
    ("M08", "Grounder retry count omitted", ["g04"], [], no_attempt(ontology_semantic_grounder)),
    ("M09", "retry reason omitted", ["g03", "g04"], [], call_record_with(lambda r: {**r, "retry_reason": None})),
    ("M10", "retry counted as a semantic round", ["g04", "g18"], [], call_record_with(_retry_as_round)),
    ("M11", "Direct feature dropped before Integration", ["g05"], [],
     lambda: patched(integrator, "admitted_direct_feature", lambda grounding: None)),
    ("M12", "Direct feature changes in the final contribution", ["g05"], [],
     lambda: patched(review, "admitted_direct_feature", lambda grounding: "COUNT_BETWEEN_PATHS")),
    ("M13", "target strategy omitted", ["g12"], [],
     wrapped(provenance, "decision_best_effort_target", lambda found, *a, **k: {**found, "strategy": None})),
    ("M14", "best-effort target indistinguishable from an authoritative one", ["g12"], [],
     wrapped(provenance, "decision_best_effort_target", lambda found, *a, **k: {**found, "authority": "MODEL",
                                                                         "category": "DECISION"})),
    ("M15", "LinkRevision no-new-evidence skip not recorded", ["g11"], [],
     wrapped(provenance, "decision_link_revision", lambda found, *a, **k: None if found.get("status") == "REFUSED" else found)),
    ("M16", "consultation stop reason omitted", ["g13"], [],
     wrapped(provenance, "decision_expansion", lambda found, *a, **k: {**found, "stop_reason": None})),
    ("M17", "Planner route reason omitted", ["g15"], [], builder_without("constraint_planner", "reasons", "route")),
    ("M18", "artifact approval digest omitted from provenance", ["g16"], [],
     builder_without("constraint_validator", "artifact_digest")),
    ("M19", "selected artifact reason omitted", ["g19"], [], outcome_field("selection_reason", None)),
    ("M20", "R3 generated reason omitted", ["g07"], [],
     wrapped(system, "_generated_decision", lambda found, *a, **k: {**found, "reason": None})),
    ("M21", "R3 skipped reason omitted", ["g08"], [], gate_reason("APPROVED_ARTIFACT_EXISTS", None)),
    ("M22", "structured-failure no-draft reason omitted", ["g08"], [],
     gate_reason("STRUCTURED_FAILURE_NO_NL_FALLBACK", "NO_ARTIFACT")),
    ("M23", "HITL-suspension no-draft reason omitted", ["g09"], [],
     lambda: patched(system, "_suspended_drafts", lambda state, pending: {})),
    ("M24", "failed run loses its per-constraint finalization outcomes", ["g10"], [],
     wrapped(system, "_constraint_outcomes", lambda found, state, *a, **k: [] if state.get("system_error") else found)),
    ("M25", "duplicate-artifact failure names no offending constraint", ["g10"], [],
     outcome_field("run_error_constraint", False)),
    ("M26", "production model-call count cannot be reconstructed", ["g02", "g18"], [],
     lambda: patched(execution_budget.BudgetMeter, "record_call", lambda self, *a, **k: None)),
    ("M27", "retry count disagrees with the actual model calls", ["g18"], [], call_record_with(_retry_as_initial)),
    ("M27b", "one call recorded twice", ["g02", "g18"], [], _double_record),
    ("M28", "final contribution points to the wrong selection", ["g05", "g19"], [],
     outcome_field("artifact_digest", lambda o: (o.get("artifact_digest") or "")[::-1] or None)),
    ("M29", "final contribution loses the corrected flag", ["g05"], [], outcome_field("corrected", False)),
    ("M30", "final contribution loses the generation mode", ["g05", "g19"], [], outcome_field("generation_mode", None)),
    ("M31", "final contribution loses the artifact digest", ["g05", "g10", "g19"], [],
     outcome_field("artifact_digest", None)),
    ("M32", "resume stale-state rejection not recorded", ["g20"], [], _resume_forgets()),
    ("M33", "provenance overwrites the earlier target decision instead of appending", ["g12"], [],
     _overwrite_target_history),
    ("M34", "provenance changes the final route", [], ["E2E-01"], _provenance_changes_route),
    ("M35", "provenance changes the model-call count", [], ["E2E-01"], _provenance_calls_model),
    ("M36", "provenance creates a Review", [], ["E2E-01"], _provenance_creates_review),
    ("M37", "provenance creates an assumption", [], ["E2E-01"], _provenance_creates_assumption),
    ("M38", "production imports evaluation code", ["g21"], [], _production_imports_evaluation),
    ("M39", "gold/reference data in production provenance", ["g21"], [], _gold_in_provenance()),
    ("M40", "provenance stores full prompt bodies", ["g02"], [], call_record_with(_prompt_body)),
    ("M41", "Critic skip on a structured route recorded as a decision", ["g17"], [],
     builder_without("constraint_critic", replace={"category": "DECISION"})),
    ("M42", "IR identity conflated with another digest", ["g16"], [], _ir_digest_conflated()),
]
