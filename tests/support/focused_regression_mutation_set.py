"""Mutations of the cross-component seams (test-only). Each mutation reintroduces one way a seam of Steps
14–29 can break while every component still looks individually correct, and names the groups that must kill it:
``fNN`` (``focused_regression_checks``) or, where an existing suite already owns the seam and adds no duplicate
scenario, that suite's group (``S23:E2E-16B``, ``S25:g23``, ``S26:g09``, ``S27:g10``, ``S28:l13``, ``S29:r06``).
Factories are reused from the /23/25/26/28/29 mutation catalogs wherever one already expresses the break; the
specific ones are defined here. Production is restored after each (context managers).
"""

from __future__ import annotations

import contextlib
import hashlib
import copy
import io
import os
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))

with contextlib.redirect_stdout(io.StringIO()):
    import tests.support.integration_mutations as M22  # noqa: E402
    import tests.support.expected_pipeline_mutation_set as M23  # noqa: E402
    import tests.support.assumptions_reviews_mutation_set as M25  # noqa: E402
    import tests.support.review_presentation_mutation_set as M26  # noqa: E402
    import tests.support.truncation_mutation_set as M27  # noqa: E402
    import tests.support.lifecycle_mutation_set as M28  # noqa: E402
    import tests.support.redundancy_mutation_set as M29  # noqa: E402

from text2shacl.understanding.linking import decision as LINKER# noqa: E402
from text2shacl.review import presentation as RP# noqa: E402
from text2shacl.review import semantic_reviews as SR# noqa: E402
from text2shacl.workflows.full import workflow as SYS# noqa: E402

from tests.support.expected_pipeline_mutation_set import everywhere  # noqa: E402


# -- reused factories ---------------------------------------------------------------------------------------------------

def s22(prefix):
    return next(factory for name, _, factory in M22.MUTATIONS if name.startswith(prefix + " "))


def s23(mid):
    return next(factory for found, _, _, factory in M23.MUTATIONS if found == mid)


def named(module, prefix):
    return next(factory for name, (factory, _) in module.MUTATIONS.items() if name.startswith(prefix))


# -- specific factories -------------------------------------------------------------------------------------------

def complete_dropped():
    """The Linker is told its bounded lexical list is complete (``candidate_search.complete`` lost)."""
    return everywhere(LINKER.candidate_search,
                      lambda original: lambda candidate_set: [{**e, "complete": True} for e in original(candidate_set)])()


@contextlib.contextmanager
def grounder_skipped_after_context():
    """After a Context expansion the run moves on without asking the Grounder again (the new evidence is never read)."""
    original = SYS._loop_router

    def router(stage, pending_target, after):
        route = original(stage, pending_target, after)
        if pending_target in ("ground",):
            return lambda state: "finalize" if state.get("system_error") else after
        return route
    with mock.patch.object(SYS, "_loop_router", router):
        yield


@contextlib.contextmanager
def failure_suppresses_siblings():
    """One UNAVAILABLE presentation makes every later Review UNAVAILABLE too (no isolation between presentations)."""
    original = RP.present_reviews

    def present(*args, **kwargs):
        shown = original(*args, **kwargs)
        out, failed = [], False
        for item in shown:
            if failed and item.get("status") == "PRESENTED":
                item = {**copy.deepcopy(item), "status": "UNAVAILABLE", "failure_reason": "INVALID_RESPONSE",
                        "fragment_ids": [], "fragments": [], "comment": None}
            failed = failed or item.get("status") == "UNAVAILABLE"
            out.append(item)
        return out
    with mock.patch.object(RP, "present_reviews", present):
        yield


@contextlib.contextmanager
def recovery_loses_untouched_review():
    """After a document recovery only the recovered constraints keep their Reviews (an untouched sibling's is lost)."""
    original = SR.build_reviews

    def build(state, *args, **kwargs):
        reviews, audit = original(state, *args, **kwargs)
        recovered = {a["constraint_id"] for a in state.get("recovery_attempts") or ()
                     if a.get("originating_check") == "SHACL_PROFILE"}
        if recovered:
            reviews = [r for r in reviews if r["constraint_id"] in recovered]
        return reviews, audit
    with mock.patch.object(SYS, "build_reviews", build), mock.patch.object(SR, "build_reviews", build):
        yield


@contextlib.contextmanager
def recovery_binds_sibling():
    """A recovered constraint's new artifact is presented for an unchanged sibling's Review too (identity by order)."""
    original = RP.present_reviews

    def present(reviews, items, graphs, *args, **kwargs):
        state = kwargs.get("state") or {}
        recovered = {a["constraint_id"] for a in state.get("recovery_attempts") or ()
                     if a.get("originating_check") == "SHACL_PROFILE"}
        shown = original(reviews, items, graphs, *args, **kwargs)
        if recovered:
            donor = next((p for p in shown if p["constraint_id"] in recovered), None)
            if donor is not None:
                shown = [{**p, "source": copy.deepcopy(donor["source"])} if p["constraint_id"] not in recovered
                         else p for p in shown]
        return shown
    with mock.patch.object(RP, "present_reviews", present):
        yield


@contextlib.contextmanager
def fingerprint_blind_to_document():
    """The functional fingerprint (evaluation machinery) ignores the document: a changed graph reports equal."""
    from tests.support import regression_fingerprint as FP
    original = FP.functional

    def functional(run):
        out = original(run)
        out = {k: v for k, v in out.items() if k not in ("document", "functional_fingerprint")}
        out["document"] = "-"
        out["functional_fingerprint"] = FP.digest({k: v for k, v in out.items()
                                                   if k not in ("document", "integration", "serialization", "rest")})
        return out
    with mock.patch.object(FP, "functional", functional):
        yield


def report_points_to_predecessor():
    """The earlier mutation 39 (the report names the pre-correction artifact while the corrected one is delivered),
    applied wherever ``contributions`` is bound by name: ``system.py`` imports it, so patching only its module would
    leave the E2E path untouched (a no-op mutation)."""
    original = M22.ORIGINAL["contributions"]
    return everywhere(original, lambda fn: lambda state, document_owners=None: M22._pointer_to_predecessor(
        state, document_owners))()


def sibling_stop_clears():
    """The earlier mutation 7 (a sibling's failure clears an approved sibling), applied wherever ``contributions`` is
    bound by name (patching only its module is a no-op on the E2E path)."""
    original = M22.ORIGINAL["contributions"]
    return everywhere(original, lambda fn: lambda state, document_owners=None: M22._sibling_clears(
        state, document_owners))()


def sibling_artifacts_swapped():
    """Selection by target instead of by constraint: the last two approved siblings (the same target in every scenario
    that names this mutation) receive each other's artifact; each record still names its own constraint."""
    original = M22.ORIGINAL["contributions"]

    def contributions(state, document_owners=None):
        items = original(state, document_owners)
        approved = [i for i in items if i.get("artifact") is not None
                    and str((i.get("selection") or {}).get("reason") or "").startswith("approved")]
        if len(approved) >= 2:  # the scenarios' last two approved siblings share their target (ex:Book)
            first, second = approved[-2], approved[-1]
            first["artifact"], second["artifact"] = second["artifact"], first["artifact"]
        return items
    return everywhere(original, lambda fn: contributions)()


# -- S30-Q1: process-independent blank-node names in SHACL-profile findings ------------------------------------------------

from text2shacl.shacl import profiles as PROFILES# noqa: E402
from text2shacl.generation import corrector as CORRECTOR# noqa: E402

_CANONICAL = PROFILES.canonical_blank_label
_TERM = PROFILES._term


def _profiles_patch(name, value):
    return lambda: mock.patch.object(PROFILES, name, value)


def _raw_term(node, *graphs):
    """The pre-fix representation: rdflib's process-local label."""
    if node is None:
        return None
    return node.n3() if isinstance(node, PROFILES.BNode) else str(node)


def _by_order(graph, node):
    """A name from the node's position in the graph's iteration order (traversal-order dependent)."""
    order = [n for n in dict.fromkeys(s for s, _, _ in graph) if isinstance(n, PROFILES.BNode)]
    return "_:c%064x" % (order.index(node) if node in order else 99)


def _by_python_hash(graph, node):
    """A name from Python's hash() of the closure rows (PYTHONHASHSEED dependent)."""
    rows = tuple(sorted(f"{p.n3()} {o.n3() if not isinstance(o, PROFILES.BNode) else '_'}"
                        for p, o in graph.predicate_objects(node)))
    return "_:c%064x" % (hash(rows) & (2 ** 64 - 1))


_PROCESS_SALT = os.urandom(8).hex()


def _per_process(graph, node):
    """The canonical name salted per process (identical within a process, different across processes)."""
    return "_:c" + hashlib.sha256((_CANONICAL(graph, node) + _PROCESS_SALT).encode()).hexdigest()


def _without_literals(graph, node):
    """A name of the closure without its literal values: different structures collapse."""
    from rdflib import Literal
    trimmed = PROFILES.Graph()
    for t in graph:
        trimmed.add(t if not isinstance(t[2], Literal) else (t[0], t[1], Literal("x")))
    return _CANONICAL(trimmed, node)


def _mutating(graph, node):
    """Naming that changes the graph (a marker triple added)."""
    from rdflib import Literal, URIRef
    graph.add((node, URIRef("urn:text2shacl:named"), Literal(True)))
    return _CANONICAL(graph, node)


def _skolemizing(graph, node):
    """Naming that skolemizes the node in place (the artifact's content, hence its digest, changes)."""
    from rdflib import URIRef
    name = _CANONICAL(graph, node)
    iri = URIRef("urn:skolem:" + name[3:])
    for p, o in list(graph.predicate_objects(node)):
        graph.remove((node, p, o))
        graph.add((iri, p, o))
    for s_, p in list(graph.subject_predicates(node)):
        graph.remove((s_, p, node))
        graph.add((s_, p, iri))
    return name


@contextlib.contextmanager
def corrector_request_unstable():
    original = CORRECTOR._profile_findings

    def findings(validation):
        out = original(validation)
        if out:
            out["shacl_profile_findings"] = {**out["shacl_profile_findings"], "request_nonce": os.urandom(6).hex()}
        return out
    with mock.patch.object(CORRECTOR, "_profile_findings", findings):
        yield


@contextlib.contextmanager
def input_digest_unstable():
    original = CORRECTOR.sha256_text
    salt = os.urandom(6).hex()
    with mock.patch.object(CORRECTOR, "sha256_text", lambda text: original(text + salt)):
        yield


@contextlib.contextmanager
def verdict_changed():
    """Naming that changes the verdict: a violation on a blank node becomes a Warning."""
    original = PROFILES._results

    def results(report, data, profile_id):
        out = original(report, data, profile_id)
        return [{**r, "severity": "Warning"} if isinstance(r.get("_focus"), PROFILES.BNode) else r for r in out]
    with mock.patch.object(PROFILES, "_results", results):
        yield


def issue_code_changed():
    original = PROFILES.with_profile_report

    def with_report(validation, report):
        out = original(validation, report)
        for item in (*out.get("checks", ()), *out.get("issues", ())):
            if item.get("code") == PROFILES.PROFILE_VIOLATION:
                item["code"] = "profile_violation_canonical"
        return out
    return everywhere(original, lambda fn: with_report)()


# -- the catalog: (factory, groups that must kill it) ---------------------------------------------------------------------

MUTATIONS = {
    "M01 stale target kept after LinkRevision": (s23("M47"), ("f01",)),
    "M02 Context evidence becomes authority": (s23("M02"), ("f04", "S23:E2E-09")),
    "M03 NO_LINK read as an invalid model response": (named(M28, "M01_"), ("f03",)),
    "M04 candidate_search.complete dropped (bounded list reported complete)": (complete_dropped, ("f03",)),
    "M05 the Grounder is skipped after new Context": (grounder_skipped_after_context, ("f04",)),
    "M06 the Grounder reused despite changed Context": (named(M29, "M20 "), ("f04", "f01")),
    "M07 structured failure rerouted to Direct": (s23("M09"), ("S23:E2E-16B",)),
    "M08 NO_CONSTRAINT emits an artifact": (s22("9"), ("f11",)),
    "M09 a GAP creates an Assumption (VACUOUS_TARGET / refused gap)": (named(M25, "M11 "), ("f09", "f11", "f05")),
    "M10 an active immaterial Assumption forces REVIEW_REQUIRED": (named(M25, "M52 "), ("S25:g23",)),
    "M11 a stale Review admitted (superseded mapping stays live)": (named(M25, "M06 "), ("f02",)),
    "M12 an unbound approval digest accepted": (s22("43"), ("f10",)),
    "M13 the predecessor selected instead of the corrected artifact": (s22("4"), ("f06", "f11", "f13", "f17")),
    "M14 a sibling's artifact satisfies another constraint": (sibling_artifacts_swapped, ("f11", "f13", "f15")),
    "M15 Critic REJECTED looks like an invalid output": (named(M28, "M04_"), ("f06",)),
    "M16 a Corrector downstream failure rewrites its attempt's acceptance": (named(M28, "M06_"), ("f07",)),
    "M17 CALL_LIMIT fabricates a model call": (named(M28, "M18_"), ("f12",)),
    "M18 a budget refusal fabricates a model call": (named(M28, "M17_"), ("f12",)),
    "M19 the ReviewAgent mutates the semantic Review": (named(M26, "M04 "), ("f11",)),
    "M20 the ReviewAgent uses a sibling's artifact": (named(M26, "M14 "), ("f11", "f13", "f15")),
    "M21 the ReviewAgent uses the pre-correction artifact": (named(M26, "M12 "), ("f13",)),
    "M22 SHACL fabricated for a NO_ARTIFACT Review": (named(M26, "M20 "), ("f09", "f11")),
    "M23 a Review fragment silently truncated": (named(M27, "M28_fragment_raw_clipped"), ("S27:g10",)),
    "M24 RDF-list IRI cells lost in presentation": (named(M26, "M32 "), ("S26:g09",)),
    "M25 one ReviewAgent failure suppresses a sibling's presentation": (failure_suppresses_siblings, ("f14",)),
    "M26 recover_document binds an unchanged Review to the changed constraint": (recovery_binds_sibling, ("f13", "f14")),
    "M27 recover_document loses the untouched Review": (recovery_loses_untouched_review, ("f13", "f14")),
    "M28 resume duplicates a model attempt": (named(M28, "M42_"), ("f15",)),
    "M29 resume reuses another run's Step 29 inspection scope": (named(M29, "M12 "), ("f16",)),
    "M30 a Step 29 inspection failure cached": (named(M29, "M06 "), ("S29:r06",)),
    "M31 Step 29 reuse across a changed decimal / prefix environment": (named(M29, "M31 "), ("S29:r14",)),
    "M32 an observability helper changes the status": (named(M28, "M49_"), ("f08",)),
    "M33 an optimization helper changes the route (a reused parse error inverted)": (named(M29, "M19 "), ("f16", "f11")),
    "M34 the Integrator creates an approval (selection ignores approval)": (s22("5"), ("f07", "f10")),
    # M35 removed because _merge_baseline no longer exists.
    "M36 a GAP without Assumption loses its actionable Review": (named(M25, "M24 "), ("f09", "f11")),
    "M37 a mixed run leaks state between siblings (one sibling's stop clears an approved sibling)": (
        sibling_stop_clears, ("f11",)),
    "M38 an operational failure creates a semantic Assumption": (named(M25, "M12 "), ("f12", "f08")),
    "M39 the final report points to a non-selected artifact": (report_points_to_predecessor, ("f06", "f11", "f13")),
    "M40 the document changes while the fingerprint reports equal": (fingerprint_blind_to_document, ("f16",)),
    # S30-Q1
    "Q1-M01 the raw rdflib blank-node label leaks again": (_profiles_patch("_term", _raw_term), ("f18",)),
    "Q1-M02 every blank node collapses to one placeholder": (
        _profiles_patch("canonical_blank_label", lambda graph, node: "_:c" + "0" * 64), ("f18",)),
    "Q1-M03 the name depends on traversal order": (_profiles_patch("canonical_blank_label", _by_order), ("f18",)),
    "Q1-M04 the name depends on the Python hash seed": (_profiles_patch("canonical_blank_label", _by_python_hash),
                                                        ("f18",)),
    "Q1-M05 the name changes across processes": (_profiles_patch("canonical_blank_label", _per_process), ("f18",)),
    "Q1-M06 two structurally different blank nodes collapse": (
        _profiles_patch("canonical_blank_label", _without_literals), ("f18",)),
    "Q1-M07 the graph is mutated during naming": (_profiles_patch("canonical_blank_label", _mutating), ("f18",)),
    "Q1-M08 the Corrector request remains unstable": (corrector_request_unstable, ("f18",)),
    "Q1-M09 input_sha256 remains unstable": (input_digest_unstable, ("f18",)),
    "Q1-M10 the SHACL verdict changes": (verdict_changed, ("f18",)),
    "Q1-M11 the profile issue code changes": (issue_code_changed, ("f13", "f18")),
    "Q1-M12 the artifact digest changes (naming skolemizes in place)": (
        _profiles_patch("canonical_blank_label", _skolemizing), ("f18",)),
}
