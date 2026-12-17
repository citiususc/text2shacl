"""Redundant work (test-only; never imported by production code).

Exact reuse eliminates only work the current architecture proves redundant, without changing policy.
The reusable work is deterministic: within one run, the
deterministic SPARQL inspections (``sparql_parse_error``, ``inspect_sparql_query``'s algebra IRIs,
``required_focus_types``, ``counts_without_distinct``, ``query_inert``) re-parse the very same query text again and
again. Their exact result is reused within the run (``text2shacl.runtime.exact_reuse``); every model operation is unchanged.

Groups:

* R01 — the deterministic reuse in real runs: within a run, a repeated call of an inspection on the same text makes no
  rdflib parse (attribution by function, implementation-agnostic); the resumed run (``recover_document``) too;
* R02 — functional invariance: every corpus run's functional fingerprint and model-work profile equal the baseline the
  recorded baseline captures;
* R03..R12 — the exact-reuse contract (``text2shacl.runtime.exact_reuse``): exact string identity (one changed character, whitespace,
  case, a long common prefix: a miss), kinds never shared, failures never stored, no reuse outside a run, runs and
  threads isolated, fresh mutable results, counters truthful, no model call, budget or call record touched;
* G01..G10 — the repeats that MUST stay (characterization guards: they must keep passing):
  new Context, final attempt, link revision and the A→B→A reselection, Critic after correction, a deliberate Corrector
  round over identical input, ReviewAgent siblings, format retries, HITL draft, prompt versions, model-call log truth.
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import ast
import contextlib
import functools
import hashlib
import io
import json
import os
import sys
import threading
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import rdflib.plugins.sparql.parser as RDF_PARSER  # noqa: E402
import rdflib.plugins.sparql.processor as RDF_PROCESSOR  # noqa: E402

from text2shacl.understanding.grounding import semantic_completion as SC# noqa: E402
from text2shacl.inference.calls.lifecycle import validate_model_attempt_lifecycle  # noqa: E402
from text2shacl.generation.sparql import inspection as SI# noqa: E402

# R02 compares functional fingerprints and model-work profiles with the recorded baseline. The fixtures account
# for the retired semantic oracle: semantic checks and oracle-only warnings are absent, compiled artifacts use
# exact regeneration, and the tampered-artifact case is checked by that validation. Wall-clock time is not compared.
BASELINE = str(TEST_ROOT / 'tests/integration/workflows/redundancy_baseline.json')
# The inspections whose exact result a run reuses, by the module that defines each.
INSPECTIONS = (("sparql_parse_error", SI), ("inspect_sparql_query", SI), ("required_focus_types", SI),
               ("counts_without_distinct", SI), ("query_inert", SC))
GOOD = "SELECT $this WHERE { $this <http://example.org/e2e#title> ?v . }"
BAD = "SELECT $this WHERE { $this <http://example.org/e2e#title ?v . }"


def _quiet(build):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return build()


def exact_reuse():
    """The module, or None on a tree without it (RED)."""
    try:
        from text2shacl.runtime import exact_reuse as module
    except ImportError:
        return None
    return module


# -- parse attribution ---------------------------------------------------------------------------------------------

def _holders(module, name):
    original = getattr(module, name)
    return original, [m for m in list(sys.modules.values()) if m is not None and getattr(m, name, None) is original
                      and ((getattr(m, "__name__", "").startswith(("text2shacl", "step2"))
                           or getattr(m, "__name__", "") in (
                               'tests.support.critic_mutations',
                               'tests.support.corrector_mutations',
                               'tests.support.integration_mutations',
                               'tests.support.expected_pipeline_corpus',
                               'tests.support.expected_pipeline_harness',
                               'tests.support.expected_pipeline_mutation_set',
                               'tests.support.expected_pipeline_scenarios',
                               'tests.support.provenance_mutation_set',
                               'tests.support.provenance_checks',
                               'tests.support.assumptions_reviews_checks',
                               'tests.support.assumptions_reviews_mutation_set',
                               'tests.support.review_presentation_mutation_set',
                               'tests.support.review_presentation_checks',
                               'tests.support.truncation_mutation_set',
                               'tests.support.truncation_checks',
                               'tests.support.truncation_audit',
                               'tests.support.lifecycle_checks',
                               'tests.support.lifecycle_mutation_set',
                               'tests.support.redundancy_mutation_set',
                               'tests.support.redundancy_checks',
                           )) or m is module)]


@contextlib.contextmanager
def parse_attribution():
    """Every rdflib SPARQL parse made while one of the INSPECTIONS runs, attributed to the innermost one: yields
    ``calls`` — [(function, query, [parses made by THIS call])] in call order. Production is restored afterwards."""
    calls: List[list] = []
    stack: List[list] = []
    patched = []
    original_parse = RDF_PARSER.parseQuery

    @functools.wraps(original_parse)
    def parse(*args, **kwargs):
        if stack:
            stack[-1][2].append(1)
        return original_parse(*args, **kwargs)
    for module in (RDF_PARSER, RDF_PROCESSOR, SI, SC):
        if getattr(module, "parseQuery", None) is original_parse:
            patched.append((module, "parseQuery", original_parse))
            module.parseQuery = parse
    wrappers = {}
    for name, module in INSPECTIONS:
        original, holders = _holders(module, name)

        def wrapper(query, *args, __original=original, __name=name, **kwargs):
            entry = [__name, query, []]
            calls.append(entry)
            stack.append(entry)
            try:
                return __original(query, *args, **kwargs)
            finally:
                stack.pop()
        functools.update_wrapper(wrapper, original)
        wrappers[id(wrapper)] = (wrapper, name, original)
        for holder in holders:
            patched.append((holder, name, original))
            setattr(holder, name, wrapper)
    try:
        yield calls
    finally:
        for holder, name, original in reversed(patched):
            setattr(holder, name, original)
        # documented: a module first imported INSIDE the context (the package now imports its workflow lazily) bound the
        # wrapper by ``from ... import``; restore it too, or it would keep recording into this context's dead list and
        # escape the next attribution (R01 then saw 9 repeated inspections instead of the 28 the runs really make).
        for module in list(sys.modules.values()):
            for wrapper, name, original in wrappers.values():
                if module is not None and getattr(module, name, None) is wrapper:
                    setattr(module, name, original)


def repeated_parses(calls) -> Dict[str, int]:
    """Per inspection: the parses made by a call whose (function, exact text) was already inspected earlier."""
    seen, out = set(), {}
    for name, query, parses in calls:
        key = (name, query)
        if key in seen and parses:
            out[name] = out.get(name, 0) + len(parses)
        seen.add(key)
    return out


def _repeat_calls(calls) -> int:
    seen, n = set(), 0
    for name, query, _ in calls:
        n += (name, query) in seen
        seen.add((name, query))
    return n


# -- runs -----------------------------------------------------------------------------------------------------------

def corpus_run(sid):
    import tests.support.assumptions_reviews_checks as assumptions_reviews_checks
    return _quiet(lambda: assumptions_reviews_checks._corpus(sid))


def presented(sid):
    """A fresh run (never the reuse cache: a mutation must reach it)."""
    import tests.support.review_presentation_checks as review_presentation_checks_module
    review_presentation_checks_module.PRESENTED.pop(sid, None)
    try:
        return _quiet(lambda: review_presentation_checks_module.presented(sid))
    finally:
        review_presentation_checks_module.PRESENTED.pop(sid, None)


def log_of(run) -> list:
    details = (getattr(getattr(run, "result", None), "details", None) or {})
    return list(details.get("model_call_log") or (getattr(run, "state", None) or {}).get("model_call_log") or [])


def operations(run, role) -> List[str]:
    return sorted({r["operation_id"] for r in log_of(run) if r.get("role") == role})


def corrector_repeat():
    """A deliberate Corrector round over identical input (review audit): the first round answers FAILED
    (cannot_satisfy_regression_cases), the artifact and findings are unchanged, and the policy asks again while the
    constraint is repairable with budget; the second round repairs."""
    from tests.support.expected_pipeline_corpus import QVC_QUERY, corrector_reply, direct_correction_run
    from text2shacl.workflows.full.workflow import FullWorkflowConfig
    run = direct_correction_run(config=FullWorkflowConfig(recovery_max_retries=2))
    run.models["corrector"].queue.clear()
    run.expect("corrector", "failed", {"status": "FAILED", "constraint_id": "C1",
                                        "reason_code": "cannot_satisfy_regression_cases",
                                        "detail": "No repair found."}, cid="C1")
    run.expect("corrector", "repaired", corrector_reply(QVC_QUERY), cid="C1")
    return _quiet(run.run)


# The focused scenarios (captured in the baseline with the other corpora).
SCENARIOS = {"S29-CORRECTOR-REPEAT": corrector_repeat}


# -- R: the deterministic reuse in real runs -------------------------------------------------------------------------

R01_SCENARIOS = ("E2E-05", "E2E-03", "E2E-21", "S-02")


def r01_reuse_in_runs(check):
    total_repeats = 0
    for sid in R01_SCENARIOS:
        with parse_attribution() as calls:
            run = corpus_run(sid)
        repeats = _repeat_calls(calls)
        total_repeats += repeats
        reparsed = repeated_parses(calls)
        check(f"R01 {sid}: no repeated inspection of the same exact text parses again within the run "
              f"({repeats} repeated inspection calls; re-parses {reparsed or 0})", run.result is not None and not reparsed)
    check(f"R01 the scenarios are not vacuous: their runs repeat inspections of identical texts ({total_repeats})",
          total_repeats >= 20)
    # A different run is a different scope: its first inspection of the same texts parses again.
    with parse_attribution() as calls:
        corpus_run("E2E-05")
        corpus_run("E2E-05")
    firsts = {}
    for name, query, parses in calls:
        firsts.setdefault((name, query), []).append(bool(parses))
    check("R01 two runs of the same scenario: each run parses its own first inspection (no reuse across runs)",
          any(sum(v) >= 2 for v in firsts.values()))


def r01b_every_entry_scoped(check):
    """Every production entry that runs the graph — ``generate_with_state``, ``recover_document`` (document recovery)
    and ``resume_with_interaction`` (a person's answer) — runs inside one run's reuse scope (``_traced``); the scope is
    closed when the run returns or raises."""
    import ast
    import inspect
    from text2shacl.workflows.full import workflow as SYS
    source = ast.parse(inspect.getsource(SYS.FullWorkflow))
    entries = {n.name: n for n in ast.walk(source) if isinstance(n, ast.FunctionDef)
               and n.name in ("generate_with_state", "recover_document", "resume_with_interaction")}
    traced = {name for name, node in entries.items()
              if any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "_traced"
                     for c in ast.walk(node))}
    check(f"R01b the three entries run through _traced ({sorted(traced)})", len(entries) == 3 and traced == set(entries))
    module = exact_reuse()
    if module is None:
        check("R01b _traced opens a run scope (text2shacl.runtime.exact_reuse missing)", False)
        return
    run = corpus_run("E2E-05")
    seen = []
    from text2shacl.runtime.tracing import TraceConfig
    disabled = TraceConfig()

    def body(recorder):
        seen.append(module.current_scope())
        return None, {}
    run.system._traced(run.state["request"], run.state["run_id"], disabled, body)

    def failing(recorder):
        seen.append(module.current_scope())
        raise RuntimeError("boom")
    try:
        run.system._traced(run.state["request"], run.state["run_id"], disabled, failing)
    except RuntimeError:
        pass
    check("R01b _traced runs its body inside a fresh run scope, one per call, and closes it after a return or an "
          "exception", len(seen) == 2 and all(s is not None for s in seen) and seen[0] is not seen[1]
          and module.current_scope() is None)


# -- R02: functional invariance --------------------------------------------------------------------------------------

def _baseline():
    with open(BASELINE, encoding="utf-8") as handle:
        return json.load(handle)


def _single_attempt_extractor():
    """deliberately gives an unusable Mention Extractor reply one format retry; R02 compares
    the rest of the behaviour with the retry neutralized (MENTION_EXTRACTION_ATTEMPTS 1: exactly the earlier single
    NOT_RETRYABLE attempt), as the guidance changes are (``pre_guidance_behavior``). The retry itself is
    covered by tests/unit/understanding/test_mention_offsets.py and tests/support/lifecycle_checks.py."""
    from unittest import mock
    import text2shacl.understanding.linking.mention_extractor as extractor
    return mock.patch.object(extractor, "MENTION_EXTRACTION_ATTEMPTS", 1)


def _recorded_grounder_version():
    """Grounder deliberately
    bumped the Grounder prompt /8 -> /9 (the completeness IRI_NODE item no longer offers "or a value class"). The
    corpora ask no IRI_NODE follow-up, so their requests are byte-identical; only the version LABEL each Grounder call
    records differs. R02 compares the rest with the label restored (verified: with it restored, the focused regression corpus is
    identical in function and model work); the change itself is covered by tests/unit/understanding/test_grounder_type_context.py
    and the /8 vs /9 A/B."""
    from unittest import mock
    import text2shacl.understanding.grounding.grounder as grounder
    return mock.patch.object(grounder, "SEMANTIC_GROUNDER_PROMPT_VERSION", "ontology-semantic-grounder-prompt/8")


NORMALIZED_BASELINE = str(TEST_ROOT / 'tests/integration/workflows/redundancy_baseline_17_1.json')


def r02_invariance(check, corpora=None):
    """documented: the pre-pin (BASELINE, untouched) is reproduced by the frozen tree; the phases' approved
    deltas are neutralized symmetrically (tests/support/authorized_deltas.py) and the current run is compared with the
    normalized digests derived from that tree (NORMALIZED_BASELINE, its provenance block). Retired runs and the runs whose
    behaviour an authorized decision changes are named, never silently skipped."""
    from tests.support.best_effort_neutral import recorded_best_effort_behavior
    from tests.support.adaptive_vocabulary_neutral import pre_adaptive_vocabulary
    from tests.support.guidance_neutral import pre_guidance_behavior, without_guidance_records
    from tests.support.policy_neutral import pre_policy_behavior, without_policy_records, without_reliability_changes
    from tests.support import regression_corpora as B
    from tests.support import regression_fingerprint as F
    from tests.support.authorized_deltas import EXCEPTIONS, RETIRED_RUNS, normalize, nominal_corrector_payload_hashes
    before = _baseline()
    with open(NORMALIZED_BASELINE, encoding="utf-8") as handle:
        normalized = json.load(handle)["corpora"]
    names = corpora or sorted(before)
    builders = B.corpora()
    for name in names:
        rows = before.get(name)
        if rows is None:
            check(f"R02 {name}: the baseline holds this corpus (captured before production changed)", False)
            continue
        functional_diff, work_diff, missing, retired, excepted = [], [], [], [], []
        for sid, row in sorted(rows.items()):
            if row.get("skipped"):
                continue
            build = builders.get(name, {}).get(sid)
            if build is None:
                (retired if sid in RETIRED_RUNS else missing).append(sid)
                continue
            expected = (normalized.get(name) or {}).get(sid)
            if expected is None:
                missing.append(sid)
                continue
            try:
                # its two deliberate changes (the composed document, the Effective Guidance
                # in the Direct payload) and their records neutralized — every other bit must equal the baseline.
                # likewise its presentation change (template-first) and
                # its added records (tests/support/policy_neutral.py lists them); everything else is still compared.
                # ontology linking: the R1 best effort's evidence requirement and the fixtures' scripted
                # nominations neutralized (tests/support/best_effort_neutral.py), as the Grounder's /9 label is.
                # small_vocabulary -> adaptive_vocabulary neutralized (tests/support/adaptive_vocabulary_neutral.py).
                with pre_guidance_behavior(), _single_attempt_extractor(), pre_policy_behavior(), \
                        _recorded_grounder_version(), recorded_best_effort_behavior(), pre_adaptive_vocabulary():
                    run = without_reliability_changes(without_policy_records(without_guidance_records(_quiet(build))))
            except Exception as exc:  # noqa: BLE001 - a run that crashes differs, reported (never hidden)
                functional_diff.append(f"{sid}:raised {type(exc).__name__}")
                work_diff.append(sid)
                continue
            got = {c: F.material_digest(v) for c, v in normalize(F.material(run), payload_hashes=nominal_corrector_payload_hashes(run)).items()}
            got_work = F.material_digest(normalize({"w": F.work(run)})["w"])
            differing = sorted(c for c in expected["components"] if got.get(c) != expected["components"][c])
            if got_work != expected["work"]:
                differing.append("work")
            allowed = set(EXCEPTIONS.get(sid, {}).get("components", ()))
            if allowed:
                # an authorized change must still be a change (a stale exception would hide nothing, or the wrong thing)
                excepted.append(f"{sid}:{EXCEPTIONS[sid]['decision']}" + ("" if set(differing) == allowed
                                                                            else f"!stale{sorted(allowed - set(differing))}"))
            unexplained = [c for c in differing if c not in allowed]
            if [c for c in unexplained if c != "work"]:
                functional_diff.append(f"{sid}:{','.join(c for c in unexplained if c != 'work')}")
            if "work" in unexplained:
                work_diff.append(sid)
        ran = sum(1 for r in rows.values() if not r.get("skipped")) - len(retired)
        check(f'R02{name}:{ran} runs, functional fingerprint identical to the pre-baseline with the documented authorized deltas neutralized (links, targets, groundings, IR, routes, artifacts, validations, graphs, Reviews, presentations, Assumptions, status, document bytes, trace provenance, the rest) — differing{functional_diff or 0}; retired runs{retired or 0}; authorized behaviour changes{excepted or 0}',
              not functional_diff and not missing and ran > 0 and not any("!stale" in e for e in excepted))
        check(f"R02 {name}: model work identical — every operation, attempt, call kind, disposition, result, counter "
              f"and the budget usage (differing {work_diff or 0})", not work_diff and not missing)


def r02s_pipeline_invariance(check):
    """R02 on the corpus only (the mutation suite's cheaper kill set)."""
    r02_invariance(check, corpora=["step23"])


def r02live_reuse_equivalence(check):
    """Current routes with and without inspection reuse: no golden regeneration or retired stages."""
    from tests.support import regression_fingerprint as F
    from unittest.mock import patch
    module = exact_reuse()
    @contextlib.contextmanager
    def no_scope():
        yield module.RunScope()
    for sid in R01_SCENARIOS:
        with patch.object(module, "run_scope", no_scope):
            plain = corpus_run(sid)
        reused = corpus_run(sid)
        check(f"R02live {sid}: inspection reuse preserves current functional output and model work",
              F.functional(plain) == F.functional(reused) and F.work(plain) == F.work(reused))


# -- R03..R12: the exact-reuse contract -------------------------------------------------------------------------------

def _count_parses(fn):
    """(result, parses) of ``fn()`` — every rdflib SPARQL parse it makes."""
    counted = []
    original = RDF_PARSER.parseQuery

    def parse(*args, **kwargs):
        counted.append(1)
        return original(*args, **kwargs)
    patched = [m for m in (RDF_PARSER, RDF_PROCESSOR, SI, SC) if getattr(m, "parseQuery", None) is original]
    for m in patched:
        m.parseQuery = parse
    try:
        return fn(), len(counted)
    finally:
        for m in patched:
            m.parseQuery = original


def _scoped(fn):
    module = exact_reuse()
    if module is None:
        raise RuntimeError("text2shacl.runtime.exact_reuse is missing")
    with module.run_scope() as scope:
        return fn(), scope


def _api(check, name, test):
    module = exact_reuse()
    if module is None:
        check(f"{name} (text2shacl.runtime.exact_reuse missing)", False)
        return
    try:
        test(module)
    except Exception as exc:  # noqa: BLE001 - a crash is a failed check, reported
        check(f"{name} (raised {type(exc).__name__}: {exc})", False)


def r03_exact_identity(check):
    long = GOOD + " # " + "x" * 600
    cases = (("identical", GOOD, GOOD, True), ("one character", GOOD, GOOD.replace("title", "titl"), False),
             ("trailing space", GOOD, GOOD + " ", False), ("leading space", GOOD, " " + GOOD, False),
             ("case", GOOD, GOOD.replace("SELECT", "select"), False),
             ("a 600-character common prefix", long, long[:-1] + "y", False), ("long identical", long, long, True))

    def test(module):
        for label, seed, probe, reused in cases:
            with module.run_scope():
                SI.sparql_parse_error(seed)
                _, parses = _count_parses(lambda: SI.sparql_parse_error(probe))
                _, inert = _count_parses(lambda: (SC.query_inert(seed), SC.query_inert(probe)))
            check(f"R03 {label}: {'reused (no parse)' if reused else 'a miss (parsed again)'} — parse_error {parses}, "
                  f"query_inert pair {inert}", (parses == 0) if reused else (parses > 0))
    _api(check, "R03 exact identity", test)


def r04_results_equal(check):
    queries = (GOOD, BAD, "SELECT $this WHERE { $this a <http://example.org/e2e#Book> . FILTER(false) }",
               "SELECT $this (COUNT(?v) AS ?n) WHERE { $this a <http://example.org/e2e#Book> ; "
               "<http://example.org/e2e#author> ?v . } GROUP BY $this HAVING (COUNT(?v) > 1)", "not sparql at all",
               # prefixed names: their IRIs come only from the algebra (no written IRIREF), with and without a PREFIX
               "PREFIX ex: <http://example.org/e2e#> SELECT $this WHERE { $this a ex:Book ; ex:title ?v . }",
               "SELECT $this WHERE { $this a owl:Class ; rdfs:label ?v . }")

    def test(module):
        plain = [[getattr(m, n)(q) for n, m in INSPECTIONS] for q in queries]
        with module.run_scope():
            first = [[getattr(m, n)(q) for n, m in INSPECTIONS] for q in queries]
            again = [[getattr(m, n)(q) for n, m in INSPECTIONS] for q in queries]
        check("R04 every inspection returns exactly what it returns outside a run, first and when reused "
              "(values and types)", plain == first == again
              and [[type(v) for v in row] for row in plain] == [[type(v) for v in row] for row in again])
    _api(check, "R04 results equal", test)


def r05_kinds_separate(check):
    def test(module):
        with module.run_scope() as scope:
            SI.sparql_parse_error(GOOD)
            _, parses = _count_parses(lambda: SI.counts_without_distinct(GOOD))
            _, inert_parses = _count_parses(lambda: SC.query_inert(GOOD))
        check(f"R05 a result of one inspection is never another's: a first counts_without_distinct / query_inert on "
              f"a text sparql_parse_error already saw parses ({parses}, {inert_parses})",
              parses > 0 and inert_parses > 0)
        del scope
    _api(check, "R05 kinds separate", test)


def r06_failures_not_stored(check):
    def test(module):
        with module.run_scope() as scope:
            first = SI.sparql_parse_error(BAD)
            again, parses = _count_parses(lambda: SI.sparql_parse_error(BAD))
            _, iris_parses = _count_parses(lambda: SI.inspect_sparql_query(BAD))
            _, iris_again = _count_parses(lambda: SI.inspect_sparql_query(BAD))
            _, inert = _count_parses(lambda: SC.query_inert(BAD))
            _, inert_again = _count_parses(lambda: SC.query_inert(BAD))
        check(f"R06 a parse failure is never stored: the same unparseable text is parsed at every inspection "
              f"(parse_error {parses}, algebra IRIs {iris_parses}/{iris_again}, query_inert {inert}/{inert_again})",
              first and first == again and parses > 0 and iris_again > 0 and inert_again > 0)
        check("R06 the failures are counted as not stored, never as reuse hits",
              sum(scope.uncached.values()) >= 4 and not scope.hits)
        # A failure that depends on where it happens (the recursion limit), never on the text alone, is not stored.
        deep = "SELECT $this WHERE { " + "{ " * 5 + "$this a <http://example.org/e2e#Book> ." + " }" * 5 + " }"
        with module.run_scope():
            limit = sys.getrecursionlimit()
            sys.setrecursionlimit(200)
            try:
                low = SI.sparql_parse_error(deep)
            finally:
                sys.setrecursionlimit(limit)
            high = SI.sparql_parse_error(deep)
        plain = SI.sparql_parse_error(deep)
        check(f"R06 a failure caused by the recursion limit is not reused once the limit allows the parse "
              f"(under a low limit {('error' if low else 'ok')}, then {high!r} == outside a run {plain!r})",
              low is not None and high is None and plain is None)
    _api(check, "R06 failures", test)


def r07_outside_scope(check):
    _, first = _count_parses(lambda: SI.sparql_parse_error(GOOD))
    _, second = _count_parses(lambda: SI.sparql_parse_error(GOOD))
    _, inert = _count_parses(lambda: SC.query_inert(GOOD))
    _, inert2 = _count_parses(lambda: SC.query_inert(GOOD))
    check(f"R07 outside a run nothing is reused: every inspection parses ({first}, {second}, {inert}, {inert2})",
          first > 0 and second > 0 and inert > 0 and inert2 > 0)

    def test(module):
        with module.run_scope():
            SI.sparql_parse_error(GOOD)
        _, after = _count_parses(lambda: SI.sparql_parse_error(GOOD))
        check(f"R07 a closed run leaves nothing behind: after its scope the same text is parsed again ({after})",
              after > 0)
        check("R07 no scope is active outside a run", module.current_scope() is None)
    _api(check, "R07 outside scope", test)


def r08_isolation(check):
    def test(module):
        with module.run_scope() as outer:
            SI.sparql_parse_error(GOOD)
            with module.run_scope() as inner:
                _, nested = _count_parses(lambda: SI.sparql_parse_error(GOOD))
            _, back = _count_parses(lambda: SI.sparql_parse_error(GOOD))
        check(f"R08 a nested run is its own scope (parses {nested}); the outer one is restored after it ({back})",
              nested > 0 and back == 0 and inner is not outer)
        seen = {}

        def worker(label, barrier):
            with module.run_scope():
                SI.sparql_parse_error(GOOD)
                barrier.wait()
                _, parses = _count_parses(lambda: SI.sparql_parse_error(GOOD + f" # {label}"))
                seen[label] = (parses, module.current_scope().misses.copy())
        barrier = threading.Barrier(2)
        threads = [threading.Thread(target=worker, args=(name, barrier)) for name in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        check(f"R08 two runs in two threads never share results: each parses its own text ({seen})",
              all(v[0] > 0 for v in seen.values()) and len(seen) == 2)
    _api(check, "R08 isolation", test)


def r09_fresh_mutables(check):
    def test(module):
        query = "SELECT $this WHERE { $this a <http://example.org/e2e#Book> . }"
        with module.run_scope():
            types = SI.required_focus_types(query)
            types.add("http://example.org/e2e#Tampered")
            inspection = SI.inspect_sparql_query(query)
            inspection["iris"].append("http://example.org/e2e#Tampered")
            inspection["forbidden"].append("SERVICE")
            again, parses = _count_parses(lambda: (SI.required_focus_types(query), SI.inspect_sparql_query(query)))
        check(f"R09 a reused result is a fresh value: mutating one never reaches the next ({parses} parses)",
              parses == 0 and "http://example.org/e2e#Tampered" not in again[0]
              and "http://example.org/e2e#Tampered" not in again[1]["iris"] and "SERVICE" not in again[1]["forbidden"]
              and isinstance(again[0], set) and isinstance(again[1]["iris"], list))
    _api(check, "R09 fresh mutables", test)


def r10_counters(check):
    def test(module):
        with module.run_scope() as scope:
            for _ in range(3):
                SI.sparql_parse_error(GOOD)
            SI.counts_without_distinct(GOOD)
            SI.counts_without_distinct(GOOD)
            SC.query_inert(GOOD)
            SI.sparql_parse_error(BAD)
        stats = scope.stats()
        check(f"R10 counters are truthful per kind: hits = repeated exact calls, misses = first computations, "
              f"uncached = failures ({stats})",
              stats["hits"].get("sparql_inspection.parse_error") == 2
              and stats["misses"].get("sparql_inspection.parse_error") == 1
              and stats["hits"].get("sparql_inspection.counts_without_distinct") == 1
              and stats["misses"].get("semantic_completion.query_inert") == 1
              and stats["uncached"].get("sparql_inspection.parse_error") == 1)
        check("R10 the scope's statistics are plain sorted JSON (deterministic, no object identity)",
              json.loads(json.dumps(stats, sort_keys=True)) == stats
              and list(stats["hits"]) == sorted(stats["hits"]))
    _api(check, "R10 counters", test)


def r11_no_model_work(check):
    """Reuse is not model work: it creates no call record, no attempt, no refusal and consumes no budget."""
    def test(module):
        from text2shacl.runtime.execution_budget import BudgetLedger, BudgetMeter
        meter = BudgetMeter(BudgetLedger())
        with module.run_scope():
            for _ in range(5):
                SI.sparql_parse_error(GOOD)
                SC.query_inert(GOOD)
        check("R11 reuse records no model call, no refusal, no operation and consumes no budget",
              meter.call_log() == [] and meter.refusal_log() == [] and not meter.operations
              and meter.ledger.can_consume("model_calls"))
    _api(check, "R11 no model work", test)


def r12_keys_deterministic(check):
    """Keys are the exact text, never id(), hash(), a UUID or the clock: the statistics of a run are a function of
    what it inspected (the determinism suite compares them across PYTHONHASHSEED values)."""
    def test(module):
        def one():
            with module.run_scope() as scope:
                for q in (GOOD, GOOD, BAD, GOOD + " ", GOOD):
                    SI.sparql_parse_error(q)
                    SC.query_inert(q)
            return scope.stats()
        check("R12 two identical sequences of inspections give identical statistics", one() == one())
        check("R12 the reuse key is the exact text (a str), never a digest", module.KEY_IS_EXACT_TEXT is True)
    _api(check, "R12 deterministic keys", test)


def _deeper(n, fn, *args):
    return _deeper(n - 1, fn, *args) if n else fn(*args)


def _probe(extra, fn, query):
    """``fn(query)`` called ``extra`` frames below the caller; a RecursionError that escapes is a value too."""
    try:
        return _deeper(extra, fn, query)
    except RecursionError as exc:
        return f"raised {type(exc).__name__}"


def _recursion(value):
    """A RecursionError's message names where in rdflib the limit was hit (it varies with the frame, inside a run or
    not): only its class is compared."""
    return "RecursionError" if isinstance(value, str) and value.startswith("RecursionError") else value


def _boundary(max_extra=400):
    """(query, extra): a query that parses when probed with 0 extra frames and fails with ``extra`` (at most
    ``max_extra``) — every probe made from this same frame level as the callers' (``_probe``), or None."""
    for depth in range(5, 120):
        query = "SELECT $this WHERE { " + "{ " * depth + "$this a <urn:Book> ." + " }" * depth + " }"
        if _probe(0, SI.sparql_parse_error, query) is not None:
            return None
        for extra in range(5, max_extra + 1, 5):
            if _probe(extra, SI.sparql_parse_error, query) is not None:
                return query, extra
    return None


def r13_stack_headroom(check):
    """review F1: a success computed with stack to spare is never reused where a fresh computation would fail for lack
    of it — and a success computed deeper is reused shallower (it would succeed there too)."""
    def test(module):
        found = _boundary()
        if found is None:
            check("R13 a query on the recursion-limit boundary exists (parses here, fails deeper)", False)
            return
        query, extra = found
        for name, fn in (("sparql_parse_error", SI.sparql_parse_error), ("required_focus_types", SI.required_focus_types),
                         ("inspect_sparql_query", SI.inspect_sparql_query), ("counts_without_distinct",
                                                                             SI.counts_without_distinct),
                         ("query_inert", SC.query_inert)):
            with module.run_scope():
                shallow = _probe(0, fn, query)
                reused_deep = _probe(extra, fn, query)
            outside_deep, outside_shallow = _probe(extra, fn, query), _probe(0, fn, query)
            check(f"R13 {name}: a shallow success ({str(shallow)[:30]!r}) is not reused {extra} frames deeper, where a "
                  f"fresh computation gives {str(outside_deep)[:40]!r} (scoped: {str(reused_deep)[:40]!r})",
                  _recursion(reused_deep) == _recursion(outside_deep) and shallow == outside_shallow)
        check("R13 the boundary is real: the parse succeeds shallow and fails deeper",
              _probe(0, SI.sparql_parse_error, query) is None and _probe(extra, SI.sparql_parse_error, query) is not None)
        near = _boundary(max_extra=module.CERTIFIED_MARGIN - 5)
        if near is None:
            check("R13 a query that parses here and fails less than CERTIFIED_MARGIN frames deeper exists", False)
        else:
            close, gap = near
            with module.run_scope() as scope:
                first = _probe(0, SI.sparql_parse_error, close)
                deep = _probe(gap, SI.sparql_parse_error, close)
            check(f"R13 the deeper first computation fails ({gap} frames short of its margin): computed again where the "
                  f"caller asked — the success it gives there ({first!r}) is stored for that depth only, and a call "
                  f"{gap} frames deeper fails as fresh ({_recursion(deep)!r})",
                  first is None and _recursion(deep) == "RecursionError" and scope.misses.get(
                      "sparql_inspection.parse_error") == 1 and scope.uncached.get("sparql_inspection.parse_error") == 1)
        with module.run_scope() as scope:
            _probe(extra // 2, SI.sparql_parse_error, query)
            _, parses = _count_parses(lambda: SI.sparql_parse_error(query))
        check(f"R13 a success computed deeper is reused shallower: no parse ({parses}), one hit", parses == 0
              and scope.hits.get("sparql_inspection.parse_error") == 1)
    _api(check, "R13 stack headroom", test)


def r14_environment(check):
    """review F2/F3: the ambient state an inspection reads besides its text is part of the key — the decimal context
    (query_inert evaluates constant expressions), rdflib's default prefix tables (undeclared prefixes), its custom
    SPARQL functions. A changed state is a miss and gives what a fresh computation gives."""
    def test(module):
        from decimal import localcontext
        import rdflib.namespace as namespaces
        from rdflib import Namespace, URIRef
        from rdflib.plugins.sparql import operators
        q = "SELECT $this WHERE { { SELECT ?x WHERE { BIND(1.01 + 0.1 AS ?x) } } $this <urn:p> ?x . FILTER(?x = 1.0) }"

        def at(precision):
            with localcontext() as context:
                context.prec = precision
                return SC.query_inert(q)
        plain = [at(1), at(28)]
        with module.run_scope():
            scoped = [at(1), at(28)]
        check(f"R14 decimal context: query_inert under precision 1 then 28 is what it is outside a run ({scoped} == "
              f"{plain}, and the two differ)", scoped == plain and plain[0] != plain[1])
        q3 = "SELECT $this WHERE { $this a schema:Thing }"
        original = namespaces._NAMESPACE_PREFIXES_RDFLIB["schema"]
        try:
            with module.run_scope():
                before = SI.required_focus_types(q3)
                namespaces._NAMESPACE_PREFIXES_RDFLIB["schema"] = Namespace("urn:changed:")
                after = SI.required_focus_types(q3)
            fresh = SI.required_focus_types(q3)
        finally:
            namespaces._NAMESPACE_PREFIXES_RDFLIB["schema"] = original
        check(f"R14 rdflib prefix table: a rebound default prefix is a miss ({sorted(before)} then {sorted(after)} == "
              f"fresh {sorted(fresh)})", after == fresh and before != after)
        uri = URIRef("urn:step29:f")
        with module.run_scope():
            SC.query_inert(GOOD)
            operators.register_custom_function(uri, lambda *a: None)
            try:
                _, parses = _count_parses(lambda: SC.query_inert(GOOD))
            finally:
                operators.unregister_custom_function(uri)
        check(f"R14 rdflib custom functions: a newly registered SPARQL function is a miss ({parses} parses)",
              parses > 0)
    _api(check, "R14 environment", test)


def r15_logging(check):
    """review F4: a computation that logged is never stored (a reuse would silence its record), and watching never
    changes where a record goes — the stderr ``lastResort`` output included."""
    import logging
    query = 'SELECT $this WHERE { $this <urn:p> "bad"^^<http://www.w3.org/2001/XMLSchema#integer> }'

    def stderr_of(fn):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            fn()
        return err.getvalue()

    def test(module):
        records = []

        class Capture(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())
        handler, logger = Capture(), logging.getLogger("rdflib.term")
        logger.addHandler(handler)
        try:
            plain = [SI.sparql_parse_error(query) for _ in range(2)]
            plain_records = len(records)
            records.clear()
            with module.run_scope() as scope:
                scoped = [SI.sparql_parse_error(query) for _ in range(2)]
            scoped_records = len(records)
        finally:
            logger.removeHandler(handler)
        check(f"R15 a computation that logged is computed again and logs again ({plain_records} records outside a run, "
              f"{scoped_records} in one; values equal {plain == scoped}; stored {sum(scope.misses.values())})",
              plain_records > 0 and scoped_records == plain_records and plain == scoped and not scope.misses)
        outside = stderr_of(lambda: [SI.sparql_parse_error(query) for _ in range(2)])
        with module.run_scope():
            inside = stderr_of(lambda: [SI.sparql_parse_error(query) for _ in range(2)])
        check(f"R15 a record no handler takes still reaches stderr (logging.lastResort) exactly as outside a run "
              f"({len(outside.splitlines())} == {len(inside.splitlines())} lines)", outside == inside and bool(outside))
    _api(check, "R15 logging", test)


# -- G: the repeats that must stay ------------------------------------------------------------------------------------

def g01_new_context(check):
    run = corpus_run("E2E-09")
    ops = operations(run, "grounder")
    rounds = sorted({r.get("context_round") for r in log_of(run) if r.get("role") == "grounder"})
    check(f"G01 new Context evidence: the Grounder decides again in a new context round ({ops}, rounds {rounds})",
          len(ops) == 2 and rounds == [0, 1])


def g02_final_attempt(check):
    run = corpus_run("E2E-10")
    log = [r for r in log_of(run) if r.get("role") == "grounder"]
    check(f"G02 a final attempt after a no-new-evidence consultation is a new call, then its format retry "
          f"({len(log)} calls, kinds {[r['call_kind'] for r in log]})",
          len(log) == 3 and [r["call_kind"] for r in log] == ["INITIAL", "INITIAL", "FORMAT_RETRY"])


def g03_revision_and_reselection(check):
    import tests.support.assumptions_reviews_checks as assumptions_reviews_checks
    run = _quiet(assumptions_reviews_checks.revised_mapping)
    targets = operations(run, "ontology_target_selector")
    revisions = [r for r in log_of(run) if r.get("purpose") == "link_revision"]
    check(f"G03 every reselection the link changes require is asked, the A→B→A one included ({len(targets)} target "
          f"operations), and the LinkRevision is asked ({len(revisions)})", len(targets) == 3 and len(revisions) == 1)
    check("G03 three groundings (initial, after the best effort, after the revision)",
          len(operations(run, "grounder")) == 3)


def g04_critic_after_correction(check):
    run = corpus_run("E2E-21")
    ops = operations(run, "critic_review")
    check(f"G04 after a correction the Critic reviews again (2 review operations: {ops}) and the Corrector ran once",
          len(ops) == 2 and len(operations(run, "corrector")) == 1)


def g05_deliberate_corrector_round(check):
    run = corrector_repeat()
    calls = run.models["corrector"].calls
    corrector_ops = operations(run, "corrector")
    check(f"G05 a Corrector round over identical input after FAILED is asked again (policy: repairable with budget) — "
          f"{len(calls)} calls, identical messages {len(calls) == 2 and calls[0] == calls[1]}, operations "
          f"{len(corrector_ops)}", run.exception is None and not run.ledger.problems and len(calls) == 2
          and calls[0] == calls[1] and len(corrector_ops) == 2)


def g06_review_siblings(check):
    # S25-INDEPENDENT: two Reviews of one constraint (its best-effort mapping and the Selector's independent focus
    # ambiguity), same constraint, same contribution, same artifact: still two Reviews, two presentations.
    run = presented("S25-INDEPENDENT")
    ops = operations(run, "review_agent")
    subjects = sorted({r.get("subject") for r in log_of(run) if r.get("role") == "review_agent"})
    shown = (run.result.details or {}).get("review_presentations") or []
    check(f"G06 two Reviews of one constraint and one artifact are two presentations, never one reused for the "
          f"other ({ops}; subjects {subjects}; presentations {[p['review_id'] for p in shown]})",
          len(ops) == 2 and subjects == ["RV:C1:1", "RV:C1:2"] and [p["review_id"] for p in shown] == subjects)


def g07_format_retries(check):
    import tests.support.assumptions_reviews_checks as assumptions_reviews_checks
    run = _quiet(assumptions_reviews_checks.retried_mapping)
    kinds = [r["call_kind"] for r in log_of(run) if r.get("role") == "grounder"]
    check(f"G07 format retries stay: the Grounder's two malformed replies are each retried ({kinds})",
          kinds.count("FORMAT_RETRY") == 2)


def g08_hitl_draft(check):
    run = corpus_run("S-02")
    check("G08 the HITL draft the policy asks for is still drafted (one hitl_draft_fallback operation)",
          len(operations(run, "hitl_draft_fallback")) == 1)


def _prompt_digest() -> str:
    """The pre-guard, kept for the record: the prompt files AND the whole modules holding inline prompts, byte for
    byte. It coupled prompt integrity to every unrelated line of those modules (2026-11-23, changed only the
    Grounder's reply parsing and tripped it); G09 now checks ``_prompt_content_digest`` instead."""
    digest = hashlib.sha256()
    for path in PROMPT_SOURCES:
        with open(os.path.join(REPO, path), "rb") as handle:
            digest.update(path.encode() + b"\0" + handle.read())
    return digest.hexdigest()


# The modules whose prompts are inline are protected by default: their whole AST (no comments, no line numbers, so
# moving code or editing a comment is no change) — constants, message and payload builders, prompt-state construction
# (``__init__``), consultation offers, retry assembly, helpers, and any code added later. Only the units named here
# are left out, each one code that runs on a model's REPLY and never builds what a model is sent (2026-11-23:
# the whole-module byte hash tied prompt integrity to every line of these modules). A unit is a function or method by
# qualified name; it is removed from the tree before the digest, so adding or changing one is no prompt change.
# Deliberately not covered: the validation diagnostics (``_Invalid`` messages) these units raise, which a retry forwards
# as ``{problem}`` — dynamic feedback, not a prompt body; the retry template and its assembly stay protected.
REPLY_ONLY_UNITS = {
    "src/text2shacl/understanding/linking/mention_extractor.py": {
        "_parse": "Fix 2: reads and validates reply items; never assembles messages",
        "_repair_span": "Fix 2: pure exact-substring recovery of reply offsets; never assembles messages",
        "_encoded_offsets": "Fix 2 (Codex review): reads reply offsets given in UTF-16/UTF-8; never assembles messages",
        "parse_mention_extraction": "Fix 2: public reply reader delegating to _parse",
        "MentionExtractionResult": "Fix 2: reply result and optional repair diagnostics, never prompt content",
    },
    "src/text2shacl/understanding/target_selection/selector.py": {
        "assumed_target_selection": "Target best effort (02_target_selection.md): the T ladder, run only after the "
                                    "Selector gave no target; it orders the Selector's own offered candidates and "
                                    "never builds what a model is sent",
        "focus_position": "02_target_selection.md: a candidate's position in the text, read by the ladder only",
        "focus_order": "02_target_selection.md: the ladder's ordering of the offered candidates",
        "_declared_domain": "02_target_selection.md: the ladder's T2 ontology lookup",
    },
    "src/text2shacl/understanding/grounding/grounder.py": {
        "_Reader.parse": "reads one reply into an outcome (called by _ground_loop after the model answers)",
        "_Reader.gaps": "reads a SEMANTIC_GAP reply's gaps and alternatives",
        "_Reader.meaning": "builds the decided meaning from a read expression (a reply, or a stored alternative)",
        "_Reader.complete_closures": "Fix 1: completes a read CLOSED expression (called by meaning only)",
        "_Reader.expression": "reads one expression node of a reply (Sprint Fix 5: the EVERY_VALUE lift)",
        "_Reader.value_type_stated": "checks a read meaning against the constraint's words (Sprint Fix 5: head word)",
        "_Reader.missing_obligations": "Sprint Fix 4: analyses a read meaning; its findings reach the model only "
                                       "through the protected COMPLETENESS_INSTRUCTIONS, like a retry's {problem}",
        "_cue": "builds the validation cue regexes (Sprint Fix 5: hyphenated modifiers); no prompt text",
        "_gap_envelope": "Sprint Fix 5: normalizes a reply's gap envelope before it is read",
        "_lift_every_value": "Sprint Fix 5: normalizes a reply's EVERY_VALUE over the value itself",
        "_leaves": "Sprint Fix 4: compares two read meanings (the follow-up's superset rule)",
        "_canonical": "Sprint Fix 4: a read meaning without provenance ids, for comparison",
        "_positive_nodes": "Sprint Fix 4: the required nodes of a read meaning",
        "_addition_admissible": "Sprint Fix 4: the adoption rule over two read meanings",
        "_conjuncts": "Sprint Fix 4: the conjuncts of a read meaning",
    },
}


def _prompt_source(path: str) -> str:
    """The source of a prompt module (one seam: the mutations replace it)."""
    with open(os.path.join(REPO, path), encoding="utf-8") as handle:
        return handle.read()


def _module_prompt_content(path: str) -> str:
    excluded = REPLY_ONLY_UNITS.get(path, {})
    tree = ast.parse(_prompt_source(path))
    found = set()

    def prune(node, prefix):
        body = []
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + child.name
                if name in excluded:
                    found.add(name)
                    continue
                prune(child, name + ".")
            body.append(child)
        node.body = body or [ast.Pass()]
    prune(tree, "")
    missing = set(excluded) - found
    if missing:  # a stale exclusion would silently protect nothing new; it must name a real unit
        raise AssertionError(f"{path}: REPLY_ONLY_UNITS names no such unit: {sorted(missing)}")
    return ast.dump(tree, include_attributes=False)


def _prompt_content_digest() -> str:
    """The prompt files byte for byte, and each prompt module's AST without its reply-only units."""
    digest = hashlib.sha256()
    for path in PROMPT_SOURCES:
        if path.endswith(".json"):
            with open(os.path.join(REPO, path), "rb") as handle:
                digest.update(path.encode() + b"\0" + handle.read())
        else:
            digest.update(path.encode() + b"\0" + _module_prompt_content(path).encode())
    return digest.hexdigest()


def g09_prompts_unchanged(check):
    import tests.support.provenance_checks as provenance_checks_module
    versions = {role: sorted(v) for role, v in provenance_checks_module.expected_versions().items()}
    check("G09 every prompt version matches the explicitly authorized current contract",
          versions == PROMPT_VERSIONS)
    check("G09 protected JSON prompts and inline prompt modules match the audited current pin "
          "as code (AST), apart from their declared reply-only units",
          _prompt_content_digest() == PROMPT_CONTENT_SHA256)


# The prompts of the tree before the prompt files and the modules holding inline prompts.
PROMPT_SOURCES = [
    "src/text2shacl/resources/prompts/generation/constraint_critic_cases.json",
    "src/text2shacl/resources/prompts/generation/constraint_critic_review.json",
    "src/text2shacl/resources/prompts/generation/direct_sparql_synthesizer.json",
    "src/text2shacl/resources/prompts/generation/hitl_draft_fallback.json",
    "src/text2shacl/resources/prompts/understanding/requirement_decomposer.json",
    "src/text2shacl/resources/prompts/composition/review_agent.json",
    "src/text2shacl/resources/prompts/generation/sparql_corrector.json",
    "src/text2shacl/understanding/linking/agent.py",
    "src/text2shacl/understanding/linking/mention_extractor.py",
    "src/text2shacl/understanding/grounding/grounder.py",
    "src/text2shacl/understanding/target_selection/selector.py",
    "src/text2shacl/understanding/linking/decision.py",
    "src/text2shacl/text/modal_expressions.py",
]
PROMPTS_SHA256 = "36d380b7b0c820bc6981c422ed4ad04466ebfe6ca415275985a4067f6c13a9d1"
# G09 protects prompt JSON bytes and the AST of inline prompt modules. Reply-only units are explicitly excluded;
# all other constants, builders, retry templates, payload assembly and future code in those modules remain covered.
# Prompt versions are checked independently. Changes to parsing, deterministic selection or serialization do not
# authorize changing instructions or payload content. The current pin also covers module and function docstrings.
# Recorded content digests from the integrity reviews (values preserved):
# ccdc90a8...
# 244a5578...
# afd84aaa...
# b39e595c...
# afd84aaad3fcd2e900b2e3f5983beb41ea2cd30cb4e01f57d5bfc46650834c50
# b39e595c...
# b39e595cd6755aad103541b9d63901ceb0cbdb23aeb2f2da96ab1a592db5314d
# 0debad37...
# 0debad37106af428cc5e3a07b8ac191b1f03b2ab6a167315195da3928f873363
# af63648a...
# af63648ae72acc0dc5aa96fdefce10fa290db4a9130185ddeba0873fbe90aab5
# ece01500...
# ece01500d355595739a8309b2de1f5e612aa5c30a63f74a1512380a69a8f46bd
# 55a556b5...
# 55a556b55da6dec13f14cb5d8af0949c949a6dca734bc1849da4854842ce4a6b
# c951e3e6...
# c951e3e6d32eb40645a1455bd33dfd47a4a839be0e0939dfa36c7bbe077140fc
# 6ae38d32...
# 6ae38d32dfcc92d7ca7bfe01bef5421ccf3d2884d027afbc7ab8ffb861acba45
# 36b9caec...
# 36b9caec6f53754ffd6f2b212f730d9df25d02412b26650e4c84aaa26c05a228
# a744dac2...
# a744dac2aabd9e9bb2cb7685733adb1531bf8f7bcb339b23d3e77afe6d3f1fc0
# 3a4a9a47...
# 3a4a9a47f3260f594a6076fc524c301b84722e7063a1d6b9b40a1e3549ef90d5
# 922dfb96...
# 922dfb9672184fc63363f7b06ab50b87b90b8393cb2e9565d5c8461b5b6a7599
# 32457be6...
# 32457be630be3fad9756f06f17f3b528a9f6c7473b68c03cc18ccc1ebac2448f
# b80ac39673579ba7c5cdc8c481b1188c583015547cabb69b25f234662f4ceca0
# 6091a0561a06f80b81bd104d2c0ccd5db3891097458876b147ffe5dc56af564a
# 0ec82b32d83609dc73d7df75022b4d7285b07f4d18a2bb8078fb6ca695509b5f
# 0ec82b32...
# 57f909ca...
# 5e256348...
PROMPT_CONTENT_SHA256 = "2180a5dd317fd01d7a85f02b78894dfa5e21159951efae4b967248d76cf57fa1"
PROMPT_VERSIONS = {
    "corrector": [
        "constraint-corrector-prompt/3"
    ],
    "critic_cases": [
        "constraint-critic-cases-prompt/2"
    ],
    "critic_review": [
        "constraint-critic-review-prompt/2"
    ],
    "decomposer": [  # Phase 16.2 (D1c) /2 reverted to /1 in Phase 16.4 G0 (pin comment above)
        "requirement-decomposer-prompt/1"
    ],
    "direct_synthesizer": [
        "direct-sparql-synthesizer-prompt/1"
    ],
    "grounder": [  # /8 -> /9, the completeness IRI_NODE item (pin comment above)
        "ontology-semantic-grounder-prompt/9"
    ],
    "hitl_draft_fallback": [  # H014 (17.1/17.2): /1 -> /2
        "hitl-draft-fallback-prompt/3"
    ],
    "ontology_linker": [  # Best-effort choice /1 -> /2, explicit abstention (pin comment above)
        "best-effort-link-choice-prompt/2",
        "ontology-linker-prompt/10",
        "ontology-linker-prompt/9",
        "ontology-linker-revision-prompt/4"
    ],
    "ontology_mention_extractor": [
        "ontology-mention-extractor-prompt/3"
    ],
    "ontology_target_selector": [
        "ontology-target-selector-prompt/3"
    ],
    "review_agent": [
        "review-agent-prompt/3"
    ],
    
}


def g10_call_log_truth(check):
    found = []
    for sid in R01_SCENARIOS:
        run = corpus_run(sid)
        found += validate_model_attempt_lifecycle(log_of(run), (run.result.details or {}).get("model_call_refusals") or [])
    check(f'G10 the lifecycle validator stays green on the reuse scenarios ({len(found)} findings)', not found)


GROUPS = {"r01": r01_reuse_in_runs, "r01b": r01b_every_entry_scoped, "r02": r02_invariance, "r02s": r02s_pipeline_invariance, "r02live": r02live_reuse_equivalence, "r03": r03_exact_identity,
          "r04": r04_results_equal, "r05": r05_kinds_separate, "r06": r06_failures_not_stored, "r07": r07_outside_scope,
          "r08": r08_isolation, "r09": r09_fresh_mutables, "r10": r10_counters, "r11": r11_no_model_work,
          "r12": r12_keys_deterministic, "r13": r13_stack_headroom, "r14": r14_environment, "r15": r15_logging, "g01": g01_new_context, "g02": g02_final_attempt,
          "g03": g03_revision_and_reselection, "g04": g04_critic_after_correction,
          "g05": g05_deliberate_corrector_round, "g06": g06_review_siblings, "g07": g07_format_retries,
          "g08": g08_hitl_draft, "g09": g09_prompts_unchanged, "g10": g10_call_log_truth}


# Groups the full run covers through another one (r02s is r02's part): run only when asked for.
COVERED = ("r02s",)


def run_groups(check, only=None) -> None:
    for name, group in GROUPS.items():
        if (only and name not in only) or (not only and name in COVERED):
            continue
        try:
            group(check)
        except Exception as exc:  # noqa: BLE001 - a group that crashes fails, reported (a mutation's kill too)
            check(f"{name.upper()} raised {type(exc).__name__}: {str(exc)[:200]}", False)


def projection() -> dict:
    """The determinism suite's projection: per scenario, the reuse statistics of its run and its functional fingerprint
    and work (no timing)."""
    from tests.support import regression_fingerprint as F
    module = exact_reuse()
    out = {}
    for sid in R01_SCENARIOS:
        scopes = []
        if module is not None:
            original = module.run_scope

            @contextlib.contextmanager
            def capturing():
                with original() as scope:
                    scopes.append(scope)
                    yield scope
            module.run_scope = capturing
        try:
            run = corpus_run(sid)
        finally:
            if module is not None:
                module.run_scope = original
        out[sid] = {"reuse": [s.stats() for s in scopes], "functional": F.functional(run), "work": F.work(run)}
    return out
