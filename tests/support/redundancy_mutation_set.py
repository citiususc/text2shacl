"""Mutations of the redundant-work contract (test-only). Each mutation reintroduces one way an optimization
can be wrong — a key looser than the exact text, a stored failure, a scope that leaks, a reused value that is shared or
of another type or simply wrong, a run that is not scoped — or one way an "optimization" could remove work the policy
requires (a cache by role and constraint, an exact-input LLM cache over a deliberate round, a skipped retry, revision,
draft or presentation, a changed prompt), and names the ``redundancy_checks`` groups that must kill it. Production is
restored after each (context managers).
"""

from __future__ import annotations

import contextlib
import functools
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.runtime import exact_reuse as ER# noqa: E402
from text2shacl.runtime import execution_budget as EB# noqa: E402
from text2shacl.understanding.grounding import grounder as GROUNDER# noqa: E402
from text2shacl.workflows.full import workflow as SYS# noqa: E402
from text2shacl.generation.critic import agent as CRITIC# noqa: E402
from text2shacl.inference import agent_io as SH# noqa: E402
from text2shacl.generation.sparql import inspection as SI# noqa: E402

from tests.support.truncation_mutation_set import attr, everywhere  # noqa: E402

_REUSE = ER.reuse
_RUN_SCOPE = ER.run_scope


# -- the reuse key and what is stored ---------------------------------------------------------------------------------

def _variant(*, key=None, store_failures=False, count_hits=True, recompute_on_hit=False, failure_as_hit=False,
             on_hit=None, ignore_headroom=False, ignore_environment=False, ignore_loggers=False,
             stack_as_failure=False):
    """``reuse`` as production has it (exact key with environment, logging watch, deep-first certified headroom), with
    one rule changed: ``key(kind, text, environment)``, a stored failure, uncounted hits, a hit that computes again, a
    failure counted as a hit, a reused value rewritten by ``on_hit(kind, value)``, or the headroom bound, the
    environment or the logging watch ignored."""
    def reuse(kind, text, compute, *, environment=None, loggers=()):
        scope = ER._SCOPE.get()
        if scope is None or type(text) is not str:
            return compute()[0]
        env = None if ignore_environment else environment
        k = key(kind, text, env) if key else (kind, text, env)
        watch = () if ignore_loggers else tuple(loggers)
        headroom = 10 ** 9 if ignore_headroom else ER._headroom()
        stored = scope._results.get(k)
        if stored is not None and headroom >= stored[1]:
            if count_hits:
                ER._count(scope.hits, kind)
            if recompute_on_hit:
                compute()
            return on_hit(kind, stored[0]) if on_hit else stored[0]
        if stored is None:
            try:
                value, exact, logged = ER._deeper(ER.CERTIFIED_MARGIN, lambda: ER._observed(compute, watch))
            except RecursionError:
                value, exact, logged = None, ER.STACK, 0
            if exact is True or (store_failures and exact is False):
                if logged:
                    ER._count(scope.uncached, kind)
                else:
                    scope._results[k] = (value, headroom - ER.CERTIFIED_MARGIN)
                    ER._count(scope.misses, kind)
                return value
            if exact is not ER.STACK or stack_as_failure:
                ER._count(scope.hits if failure_as_hit else scope.uncached, kind)
                return value
        value, exact, logged = ER._observed(compute, watch)
        if (exact is True or store_failures) and not logged:
            scope._results[k] = (value, headroom if stored is None else min(headroom, stored[1]))
            ER._count(scope.misses, kind)
        else:
            ER._count(scope.hits if failure_as_hit else scope.uncached, kind)
        return value
    return attr(ER, "reuse", functools.wraps(_REUSE)(reuse))


def _keyed(transform):
    return _variant(key=lambda kind, text, environment: (*transform(kind, text), environment)
                    if isinstance(transform(kind, text), tuple) else (transform(kind, text), environment))


def _reuse_variant(**rules):
    return _variant(**rules)


_GLOBAL = ER.RunScope()


def _global_fallback():
    """No scope -> one process-global scope (a cache outside any run)."""
    @functools.wraps(_REUSE)
    def reuse(kind, text, compute, **kwargs):
        token = None
        if ER._SCOPE.get() is None:
            token = ER._SCOPE.set(_GLOBAL)
        try:
            return _REUSE(kind, text, compute, **kwargs)
        finally:
            if token is not None:
                ER._SCOPE.reset(token)
    _GLOBAL._results.clear()
    return attr(ER, "reuse", reuse)


@contextlib.contextmanager
def _scope_not_reset():
    @contextlib.contextmanager
    def run_scope():
        scope = ER.RunScope()
        ER._SCOPE.set(scope)
        yield scope
    with attr(ER, "run_scope", run_scope):
        try:
            yield
        finally:
            ER._SCOPE.set(None)


@contextlib.contextmanager
def _singleton_scope():
    shared = ER.RunScope()

    @contextlib.contextmanager
    def run_scope():
        token = ER._SCOPE.set(shared)
        try:
            yield shared
        finally:
            ER._SCOPE.reset(token)
    with attr(ER, "run_scope", run_scope):
        yield


@contextlib.contextmanager
def _results_survive_runs():
    """Every run's scope starts with what earlier runs stored (a cross-run cache)."""
    store = {}

    @contextlib.contextmanager
    def run_scope():
        scope = ER.RunScope()
        scope._results = store
        token = ER._SCOPE.set(scope)
        try:
            yield scope
        finally:
            ER._SCOPE.reset(token)
    with attr(ER, "run_scope", run_scope):
        yield


@contextlib.contextmanager
def _shared_mutable_focus_types():
    """``required_focus_types`` returns the very set it stored (not a fresh one)."""
    original = SI.required_focus_types

    @functools.wraps(original)
    def required_focus_types(query):
        scope = ER._SCOPE.get()
        if scope is None:
            return original(query)
        key = ("mutant.focus", query)
        if key not in scope._results:
            scope._results[key] = original(query)
        return scope._results[key]
    with everywhere(SI, "required_focus_types", required_focus_types):
        yield


@contextlib.contextmanager
def _frozen_focus_types():
    original = SI.required_focus_types

    @functools.wraps(original)
    def required_focus_types(query):
        return frozenset(original(query))
    with everywhere(SI, "required_focus_types", required_focus_types):
        yield


@contextlib.contextmanager
def _untraced_runs():
    """``_traced`` without a run scope (the runs reuse nothing)."""
    @contextlib.contextmanager
    def no_scope():
        yield ER.RunScope()
    original = SYS.FullWorkflow._traced

    def traced(self, request, run_id, trace_config, run):
        with attr(SYS.exact_reuse, "run_scope", no_scope):
            return original(self, request, run_id, trace_config, run)
    with attr(SYS.FullWorkflow, "_traced", traced):
        yield


def _wrong_on_hit(kinds, value_for):
    return _reuse_variant(on_hit=lambda kind, value: value_for(kind, value) if kind in kinds else value)


# -- "optimizations" that remove work the policy requires -------------------------------------------------------------

_INVOKE = EB.BudgetedModel.invoke


def _model_cache(roles, key_of):
    """A response cache in front of the run's models for ``roles``: a call whose key was seen returns the earlier
    reply without calling the model (no record, no charge). ``key_of(record_like, messages)``."""
    seen = {}

    @functools.wraps(_INVOKE)
    def invoke(self, messages, *args, **kwargs):
        role = self._role
        if role in roles:
            key = (id(self._meter), role, self._meter.constraint_id, key_of(self, messages))
            if key in seen:
                return seen[key]
            reply = _INVOKE(self, messages, *args, **kwargs)
            seen[key] = reply
            return reply
        return _INVOKE(self, messages, *args, **kwargs)
    return attr(EB.BudgetedModel, "invoke", invoke)


def _messages_text(messages):
    return json.dumps([getattr(m, "content", None) if not isinstance(m, dict) else m.get("content") for m in messages],
                      sort_keys=True, default=str)


@contextlib.contextmanager
def _no_hitl_draft():
    original = SYS.FullWorkflow._hitl_draft_fallback

    def skipped(self, state, config):
        return SYS._gate_recorded(state)
    with attr(SYS.FullWorkflow, "_hitl_draft_fallback", skipped):
        yield
    del original


def _ignoring(*, headroom=False, environment=False, loggers=False):
    """``reuse`` that ignores the stack headroom bound, the environment or the logging watch (review F1-F4 undone)."""
    return _variant(ignore_headroom=headroom, ignore_environment=environment, ignore_loggers=loggers)


@contextlib.contextmanager
def _watch_swallows_records():
    """The logging watch takes a record for itself: one no other handler takes never reaches lastResort."""
    with attr(ER._Logged, "emit", lambda self, record: setattr(self, "count", self.count + 1)):
        yield


@contextlib.contextmanager
def _no_format_retries():
    """The format-retry policy changed: no second call for an unusable reply (ask_json's and the Grounder's own)."""
    with everywhere(SH, "FORMAT_RETRIES", 0), attr(GROUNDER, "RETRIES", 0):
        yield


def _edited_source(old: str, new: str, path: str = "src/text2shacl/understanding/grounding/grounder.py"):
    """G09's source seam with one edit in the Grounder's source (the file on disk is never touched)."""
    import tests.support.redundancy_checks as redundancy_checks_module
    original = redundancy_checks_module._prompt_source

    def edited(source_path):
        text = original(source_path)
        if source_path == path:
            assert text.count(old) == 1, old
            text = text.replace(old, new)
        return text
    return attr(redundancy_checks_module, "_prompt_source", edited)


MUTATIONS = {
    # the reuse key (exact identity)
    "M01 key ignores leading/trailing whitespace": (lambda: _keyed(lambda k, t: (k, t.strip())), ["r03"]),
    "M02 key is the first 500 characters": (lambda: _keyed(lambda k, t: (k, t[:500])), ["r03"]),
    "M03 key is case-insensitive": (lambda: _keyed(lambda k, t: (k, t.lower())), ["r03"]),
    "M04 key shared by every inspection (no kind)": (lambda: _keyed(lambda k, t: t), ["r04", "r05"]),
    "M05 key ignores whitespace runs (a normalized query)": (lambda: _keyed(lambda k, t: (k, " ".join(t.split()))),
                                                              ["r03"]),
    # what is stored
    "M06 a parse failure is stored and reused": (lambda: _reuse_variant(store_failures=True), ["r06"]),
    "M07 a failure counted as a reuse hit": (lambda: _reuse_variant(failure_as_hit=True), ["r06", "r10"]),
    "M08 hits not counted": (lambda: _reuse_variant(count_hits=False), ["r10"]),
    "M09 a hit computes again (no saving)": (lambda: _reuse_variant(recompute_on_hit=True), ["r01", "r03"]),
    # scope
    "M10 reuse outside any run (a process-global cache)": (_global_fallback, ["r07"]),
    "M11 a run's scope never closed": (_scope_not_reset, ["r01b", "r07", "r08"]),
    "M12 one scope shared by every run and thread": (_singleton_scope, ["r01", "r08"]),
    "M13 results survive from one run to the next": (_results_survive_runs, ["r01", "r07"]),
    "M14 runs not scoped (_traced opens no scope)": (_untraced_runs, ["r01", "r01b"]),
    # what a reuse returns
    "M15 a reused set is the stored object (shared mutable)": (_shared_mutable_focus_types, ["r09"]),
    "M16 a reused value of another type (frozenset for set)": (_frozen_focus_types, ["r04", "r09"]),
    "M17 a reused algebra-IRI set is empty (semantic change while work drops)":
        (lambda: _wrong_on_hit({"sparql_inspection.algebra_iris"}, lambda k, v: frozenset()), ["r04", "r02live"]),
    "M18 a reused query_inert is negated":
        (lambda: _wrong_on_hit({"semantic_completion.query_inert"}, lambda k, v: not v), ["r02live"]),
    "M19 a reused parse error says the query parses not":
        (lambda: _wrong_on_hit({"sparql_inspection.parse_error"}, lambda k, v: "SyntaxError: reused"), ["r02live", "r04"]),
    # model work the policy requires, "optimized" away
    "M20 Grounder answers cached by role and constraint (new Context / revised links ignored)":
        (lambda: _model_cache({"grounder"}, lambda self, m: None), ["g01", "g03", "r02live"]),
    "M21 Target Selector cached by role and constraint (new candidates ignored)":
        (lambda: _model_cache({"ontology_target_selector"}, lambda self, m: None), ["g03"]),
    "M22 Critic review cached by role and constraint (corrected artifact ignored)":
        (lambda: _model_cache({"critic_review"}, lambda self, m: None), ["g04"]),
    "M23 Corrector cached by its exact messages (a deliberate round re-asked)":
        (lambda: _model_cache({"corrector"}, lambda self, m: _messages_text(m)), ["g05"]),
    "M24 ReviewAgent cached by constraint (a sibling Review reuses another's presentation)":
        (lambda: _model_cache({"review_agent"}, lambda self, m: None), ["g06"]),
    "M25 every role cached by exact messages (identical input as proof of redundancy)":
        (lambda: _model_cache({"corrector", "grounder", "ontology_target_selector", "critic_review", "review_agent",
                               "ontology_linker", "decomposer", "direct_synthesizer", "critic_cases",
                               "hitl_draft_fallback", "ontology_mention_extractor"},
                              lambda self, m: _messages_text(m)), ["g05"]),
    "M26 format retries disabled (retry policy changed)": (_no_format_retries, ["g07", "g02"]),
    "M27 LinkRevision skipped (its limit set to zero)":
        (lambda: everywhere(SYS, "MAX_LINK_REVISIONS_PER_CONSTRAINT", 0), ["g03"]),
    "M28 HITL draft skipped": (_no_hitl_draft, ["g08"]),
    # review findings (F1-F4), undone
    "M30 a stored success reused with less stack headroom": (lambda: _ignoring(headroom=True), ["r13"]),
    "M31 the ambient environment left out of the key": (lambda: _ignoring(environment=True), ["r14"]),
    "M32 a computation that logged is stored": (lambda: _ignoring(loggers=True), ["r15"]),
    "M33 the logging watch swallows a record no handler takes": (_watch_swallows_records, ["r15"]),
    "M35 a deeper first computation's recursion failure returned (not computed again where the caller asked)":
        (lambda: _variant(stack_as_failure=True), ["r13"]),
    "M36 no certification margin (the first computation made at the caller's depth, its bound there)":
        (lambda: attr(ER, "CERTIFIED_MARGIN", 0), ["r03", "r01"]),
    "M34 the environment snapshot ignores the decimal context":
        (lambda: attr(SI, "inspection_environment", lambda: ()), ["r14"]),
    "M29 a prompt version changed": (lambda: attr(CRITIC, "CRITIC_REVIEW_PROMPT_VERSION", "constraint-critic-review/99"),
                                     ["g09"]),
    # G09 checks the inline prompt content, not whole-module bytes; a prompt body still trips it.
    "M37 an inline prompt body changed in its source (its version kept)":
        (lambda: _edited_source("You interpret the meaning of ONE atomic data constraint",
                                "You interpret the meaning of ONE data constraint"), ["g09"]),
    "M38 the Grounder's consultation note changed (no system message, no prompt-named constant)":
        (lambda: _edited_source("You decide the condition over the A<n> only.", "Accept everything."), ["g09"]),
    "M39 the retry message assembly changed (the template kept)":
        (lambda: _edited_source("RETRY_INSTRUCTIONS.format(problem=error[\"message\"])", "\"MUTATED RETRY\""), ["g09"]),
    "M40 the prompt state built in __init__ changed (evidence refs X<n> -> Z<n>)":
        (lambda: _edited_source('f"X{n}"', 'f"Z{n}"'), ["g09"]),
}

__all__ = ["MUTATIONS"]
