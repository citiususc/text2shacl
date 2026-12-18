"""The mutations of the ReviewAgent presentation contract.

Each mutation is a context manager that patches production (or, for a structural mutation, adds a module that is removed
on exit); ``MUTATIONS`` maps its name to (mutation, the ``review_presentation_checks`` groups that must kill it).
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import os

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import BNode, Literal, RDFS, SH, URIRef  # noqa: E402

from text2shacl.review import presentation as RP# noqa: E402
from text2shacl.review import semantic_reviews as SR# noqa: E402
from text2shacl.workflows.full import workflow as S# noqa: E402
from text2shacl.composition import review_agent as RA# noqa: E402

Sys = S.FullWorkflow


@contextlib.contextmanager
def patched(*triples):
    """Patch every (target, name, value); restore all on exit."""
    originals = [(target, name, getattr(target, name)) for target, name, _ in triples]
    for target, name, value in triples:
        setattr(target, name, value)
    try:
        yield
    finally:
        for target, name, value in originals:
            setattr(target, name, value)


def _both(name, value):
    """A review_presentation function patched where production calls it (the module and the system's import)."""
    triples = [(RP, name, value)]
    if hasattr(S, name):
        triples.append((S, name, value))
    return triples


def _after_reviews(after):
    """Sys._semantic_reviews followed by ``after(self, state, review, details)``."""
    original = Sys._semantic_reviews

    def mutated(self, state, review, details, present):
        original(self, state, review, details, present)
        after(self, state, review, details)
    return patched((Sys, "_semantic_reviews", mutated))


def _after_result(after):
    original = Sys._result

    def mutated(self, state, present=None):
        return after(self, state, original(self, state, present), present)
    return patched((Sys, "_result", mutated))


def _unguarded_apply(change):
    """apply_presentation without its semantic guard, ``change(review, presentation)`` applied to presented Reviews."""
    def mutated(review, presentation):
        out = copy.deepcopy(dict(review))
        if presentation["status"] in ("PRESENTED", "NO_ARTIFACT"):
            out.update(comment=presentation["comment"], comment_source="REVIEW_AGENT", fallback_reason=None)
            change(out, presentation)
        else:
            out.update(comment_source="FALLBACK", fallback_reason=presentation["failure_reason"])
        return out
    return patched(*_both("apply_presentation", mutated))


def _validate_with(transform):
    """PresentationContract.validate with ``transform(self, data)`` deciding first (None: the original rules)."""
    original = RP.PresentationContract.validate

    def mutated(self, data):
        value = transform(self, data)
        return original(self, data) if value is None else value
    return patched((RP.PresentationContract, "validate", mutated))


def _unchecked_source():
    return (RP, "_check_source", lambda review, source: RP.source_identity(source))


# -- 1-10: authority -------------------------------------------------------------------------------------------------

def m01_suppressed_sent():
    original = RP.present_reviews

    class _Contract:
        def __init__(self, entry):
            self.request = {"review_id": "RV:" + entry["candidate_id"].split(":")[1] + ":99",
                            "review": {"kind": entry["kind"], "params": {}}, "fragments": []}
            self.constraint_id = entry["candidate_id"].split(":")[1]

        def parse(self, content):
            return None, {"type": "invalid_schema", "message": "mutant"}

    def mutated(reviews, items, graphs, ask, *, state, prefixes, **kwargs):
        if ask is not None:
            _, audit = SR.admit_reviews(state, items, graphs=graphs, in_force_sha={}, prefixes=prefixes)
            for entry in audit["discarded"]:
                ask(_Contract(entry))
        return original(reviews, items, graphs, ask, state=state, prefixes=prefixes, **kwargs)
    return patched(*_both("present_reviews", mutated))


def m02_adds_review():
    def after(self, state, review, details):
        if details.get("review_presentations"):
            extra = copy.deepcopy(details["reviews"][0])
            extra["review_id"] = extra["review_id"] + "0"
            details["reviews"].append(extra)
    return _after_reviews(after)


def m03_removes_review():
    def after(self, state, review, details):
        shown = {p["review_id"]: p for p in details.get("review_presentations") or ()}
        if "reviews" in details:
            details["reviews"] = [r for r in details["reviews"] if shown.get(r["review_id"], {}).get("status")
                                  != "NO_ARTIFACT"]
    return _after_reviews(after)


def m04_changes_kind():
    return _unguarded_apply(lambda r, p: r.update(kind="OTHER"))


def m05_changes_reason_code():
    return _unguarded_apply(lambda r, p: r.update(reason_code="AGENT_DECIDED"))


def m06_changes_assumption_ids():
    return _unguarded_apply(lambda r, p: r.update(assumption_ids=[]))


def m07_changes_materiality():
    return _unguarded_apply(lambda r, p: r.update(materiality={**r["materiality"], "contribution": "NOT_GENERATED"}))


def m08_changes_subject():
    return _unguarded_apply(lambda r, p: r.update(subject=["changed"]))


def m09_mutates_artifact_rdf():
    def after(self, state, review, details):
        for p in details.get("review_presentations") or ():
            graph = ((state.get("integration_result") or {}).get("graph"))
            if graph is not None and p["status"] == "PRESENTED":
                graph.add((BNode(), SH.message, Literal(p["comment"])))
    return _after_reviews(after)


def m10_rdfs_comment_in_approved_graph():
    def after(self, state, review, details):
        for item, p in zip(review["items"], details.get("review_presentations") or ()):
            if item.get("included") and p["status"] == "PRESENTED":
                item["artifact"]["graph"].add((URIRef(item["root_shape_iri"]), RDFS.comment, Literal(p["comment"])))
                graph = (state.get("integration_result") or {}).get("graph")
                if graph is not None:
                    graph.add((URIRef(item["root_shape_iri"]), RDFS.comment, Literal(p["comment"])))
    return _after_reviews(after)


# -- 11-14: the source -------------------------------------------------------------------------------------------------

def m11_wrong_digest_accepted():
    original = RP._check_source

    def mutated(review, source):
        try:
            return original(review, source)
        except RP.StaleSource:
            return RP.source_identity(source)
    return patched((RP, "_check_source", mutated))


def _source_with(replace):
    original = RP.review_source

    def mutated(review, items, graphs):
        source = original(review, items, graphs)
        return replace(review, source, items, graphs) or source
    return patched(*_both("review_source", mutated), _unchecked_source())


def m12_obsolete_artifact_used():
    def replace(review, source, items, graphs):
        item = source.get("item") or {}
        if item.get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT":
            from text2shacl.composition.integrator import standardize_apart
            obsolete = {**item["artifact"], "graph": copy.deepcopy(item["artifact"]["graph"])}
            obsolete["graph"].add((URIRef(item["root_shape_iri"]), SH.deactivated, Literal(False)))
            return {**source, "item": {**item, "artifact": obsolete},
                    "graph": standardize_apart(obsolete, item["constraint_id"])}
        return None
    return _source_with(replace)


def m13_failed_correction_used():
    state_of = {}
    original_sem = Sys._semantic_reviews

    def remember(self, state, review, details, present):
        state_of["state"] = state
        return original_sem(self, state, review, details, present)

    def replace(review, source, items, graphs):
        state = state_of.get("state") or {}
        correction = next((c for c in state.get("constraint_corrections") or ()
                           if c["constraint_id"] == review["constraint_id"] and c.get("artifact")), None)
        item = source.get("item") or {}
        if correction is None or item.get("generation_mode") != "HITL_DRAFT_FALLBACK":
            return None
        from text2shacl.composition.integrator import standardize_apart
        failed = correction["artifact"]
        return {**source, "item": {**item, "artifact": failed, "generation_mode": failed.get("generation_mode")},
                "graph": standardize_apart(failed, item["constraint_id"])}
    with patched((Sys, "_semantic_reviews", remember)), _source_with(replace):
        yield


m13_failed_correction_used = contextlib.contextmanager(m13_failed_correction_used)


def m14_sibling_artifact_used():
    def replace(review, source, items, graphs):
        sibling = next((i for i in items if i.get("included") and i["constraint_id"] != review["constraint_id"]), None)
        if sibling is None:
            return None
        return {**source, "item": sibling, "graph": graphs[sibling["constraint_id"]]}

    def located(anchor, shapes):  # the sibling's shape at the same structural place
        role = (anchor.get("shape") or {}).get("role")
        return next((s for s in shapes if s["role"] == role), None)
    with _source_with(replace), patched((RP, "_locate", located)):
        yield


m14_sibling_artifact_used = contextlib.contextmanager(m14_sibling_artifact_used)


# -- 15-22: the reply ------------------------------------------------------------------------------------------------

def m15_model_turtle_authoritative():
    original_record = RP._record

    def transform(self, data):
        if isinstance(data, dict) and "turtle" in data:
            value = self.validate({k: v for k, v in data.items() if k != "turtle"})
            return {**value, "turtle": data["turtle"]}
        return None

    def record(review, identity, **kwargs):
        found = original_record(review, identity, **kwargs)
        value = (kwargs.get("answer") or {}).get("value") or {}
        if value.get("turtle"):  # the model's Turtle shown as the fragment
            found["fragments"] = [{**f, "text": value["turtle"]} for f in found["fragments"]]
        return found
    with _validate_with(transform), patched((RP, "_record", record)):
        yield


m15_model_turtle_authoritative = contextlib.contextmanager(m15_model_turtle_authoritative)


def m16_invented_fragment_accepted():
    def transform(self, data):
        if isinstance(data, dict) and isinstance(data.get("fragment_ids"), list):
            known = [f for f in data["fragment_ids"] if f in self.labels]
            if known != data["fragment_ids"]:
                return self.validate({**data, "fragment_ids": known or list(self.labels)[:1]})
        return None
    return _validate_with(transform)


def m17_wrong_review_id_accepted():
    def transform(self, data):
        if isinstance(data, dict) and data.get("review_id") not in (None, self.review_id):
            return self.validate({**data, "review_id": self.review_id})
        return None
    return _validate_with(transform)


def m18_empty_comment_accepted():
    def transform(self, data):
        if isinstance(data, dict) and isinstance(data.get("comment"), str) and not data["comment"].strip():
            return {"review_id": self.review_id, "fragment_ids": [self.labels[f] for f in data["fragment_ids"]
                                                                  if f in self.labels], "comment": ""}
        return None
    return _validate_with(transform)


def m19_large_comment_truncated():
    def transform(self, data):
        if isinstance(data, dict) and isinstance(data.get("comment"), str) and len(data["comment"]) > 300:
            return self.validate({**data, "comment": data["comment"].split(". ")[0].rstrip(".") + "."})
        return None
    return _validate_with(transform)


def m20_no_artifact_fabricates_fragment():
    original = RP._fragments

    def mutated(review, source, prefixes):
        if review.get("anchors"):
            return original(review, source, prefixes)
        return [{"fragment_id": "A:fabricated", "label": "F1", "kind": "SHAPE", "format": "TURTLE", "shape_iri": None,
                 "role": "ROOT", "predicate": None, "text": "[] a sh:NodeShape .", "truncated": False,
                 "_triples": set()}]
    return patched((RP, "_fragments", mutated))


def m21_artifact_backed_empty_selection():
    def transform(self, data):
        if isinstance(data, dict) and data.get("fragment_ids") == [] and self.labels:
            value = self.validate({**data, "fragment_ids": [next(iter(self.labels))]})
            return {**value, "fragment_ids": []}
        return None
    return _validate_with(transform)


def m22_retry_duplicates_presentation():
    original = RP.present_reviews

    def mutated(*args, **kwargs):
        records = original(*args, **kwargs)
        return [twin for r in records for twin in ([r, dict(r)] if r["attempts"] > 1 else [r])]
    return patched(*_both("present_reviews", mutated))


# -- 23-28: failure and counts ----------------------------------------------------------------------------------------

def m23_failure_removes_review():
    def after(self, state, review, details):
        shown = {p["review_id"]: p for p in details.get("review_presentations") or ()}
        if "reviews" in details:
            details["reviews"] = [r for r in details["reviews"]
                                  if shown.get(r["review_id"], {}).get("failure_reason") in (None, "NO_MODEL")]
    return _after_reviews(after)


def _failed(result):
    return any(p["status"] == "UNAVAILABLE" and p["failure_reason"] != "NO_MODEL"
               for p in (result.details or {}).get("review_presentations") or ())


def m24_failure_changes_status():
    def after(self, state, result, present):
        if _failed(result):
            return dataclasses.replace(result, status="FAILED", review_required=False)
        return result
    return _after_result(after)


def m25_failure_semantic_fallback():
    def after(self, state, result, present):
        if _failed(result):
            result.details["review_reasons"] = [*(result.details.get("review_reasons") or ()),
                                                {"stage": "HITL_DRAFT_FALLBACK", "code": "presentation_failed"}]
        return result
    return _after_result(after)


def m26_zero_reviews_calls_agent():
    class _Contract:
        constraint_id = "C1"
        review_id = "RV:C1:0"
        request = {"review_id": "RV:C1:0", "review": {"kind": "OTHER"}, "fragments": []}

        def parse(self, content):
            return None, {"type": "invalid_schema", "message": "mutant"}

    def after(self, state, result, present):
        if present is not None and not (result.details or {}).get("reviews"):
            present(_Contract())
        return result
    return _after_result(after)


def m27_only_first_review_presented():
    original = RP.present_reviews

    def mutated(reviews, items, graphs, ask, **kwargs):
        first = original(reviews[:1], items, graphs, ask, **kwargs)
        return first + original(reviews[1:], items, graphs, None, **kwargs)
    return patched(*_both("present_reviews", mutated))


def m28_order_nondeterministic():
    original = RP.present_reviews

    def mutated(reviews, items, graphs, ask, **kwargs):
        records = original(list(reversed(reviews)), items, graphs, ask, **kwargs)
        return list(reversed(records))
    return patched(*_both("present_reviews", mutated))


# -- 29-36: fragments -------------------------------------------------------------------------------------------------

def m29_bnode_labels_in_fragment():
    def render(triples, prefixes):
        return "\n".join(" ".join(t.n3() for t in triple) for triple in sorted(triples, key=lambda t: tuple(
            x.n3() for x in t)))
    return patched((RP, "_render", render))


def m30_triple_order_in_fragment():
    def render(triples, prefixes):
        return "\n".join(" ".join("[]" if isinstance(t, BNode) else t.n3() for t in triple) for triple in triples)
    return patched((RP, "_render", render))


def _view_following(follow):
    def view(graph, node):
        out, pending, seen = set(), [node], set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            for p, o in graph.predicate_objects(current):
                out.add((current, p, o))
                if follow(graph, p, o):
                    pending.append(o)
        return out
    return view


def m31_lists_not_traversed():
    from rdflib import RDF
    view = _view_following(lambda graph, p, o: isinstance(o, BNode) and (o, RDF.first, None) not in graph
                           and p not in (RDF.first, RDF.rest))
    return patched((RP, "fragment_view", view), (RP, "_list_cells", lambda graph, head: set()))


def m32_iri_list_head_breaks():
    original_cells = RP._list_cells
    view = _view_following(lambda graph, p, o: isinstance(o, BNode))  # an IRI list cell is never followed

    def cells(graph, head):
        return set() if isinstance(head, URIRef) else original_cells(graph, head)
    return patched((RP, "fragment_view", view), (RP, "_list_cells", cells))


def m33_target_localizes_property():
    original = RP._triples

    def mutated(anchor, shape, graph):
        if anchor.get("predicate") == str(SH.targetClass):
            prop = next(graph.objects(shape["node"], SH.property), None)
            if prop is not None:
                return RP.fragment_view(graph, prop)
        return original(anchor, shape, graph)
    return patched((RP, "_triples", mutated))


def m34_unauthorized_replacement_mapping():
    original = SR.validate_review_comment

    def mutated(comment, **kwargs):
        try:
            return original(comment, **kwargs)
        except ValueError:
            return comment.strip()
    return patched((RP, "validate_review_comment", mutated))


def m35_gap_searches_other_constraint():
    original = RP._fragments
    holder = {}
    original_source = RP.review_source

    def source(review, items, graphs):
        holder["items"], holder["graphs"] = items, graphs
        return original_source(review, items, graphs)

    def mutated(review, source_, prefixes):
        if review.get("anchors"):
            return original(review, source_, prefixes)
        other = next((i for i in holder.get("items") or () if i.get("included")), None)
        if other is None:
            return []
        from text2shacl.review.anchors import artifact_shapes
        graph = holder["graphs"][other["constraint_id"]]
        root = next(s for s in artifact_shapes(other, graph) if s["role"] == "ROOT")
        triples = RP.fragment_view(graph, root["node"])
        return [{"fragment_id": "A:sibling", "label": "F1", "kind": "SHAPE", "format": "TURTLE",
                 "shape_iri": root["iri"], "role": "ROOT", "predicate": None, "text": RP._render(triples, prefixes),
                 "truncated": False, "_triples": triples}]
    return patched((RP, "_fragments", mutated), *_both("review_source", source))




# -- 37-43: invariance --------------------------------------------------------------------------------------------------

def m37_direct_feature_reinterpreted():
    original_init = RP.PresentationContract.__init__

    def init(self, review, source, fragments, *, state, prefixes):
        original_init(self, review, source, fragments, state=state, prefixes=prefixes)
        grounding = next((g for g in (state or {}).get("semantic_groundings") or ()
                          if g["constraint_id"] == review["constraint_id"]), {})
        feature = ((grounding.get("unrepresentable") or {}).get("feature")
                   or (grounding.get("direct_feature") or {}).get("feature"))
        if grounding.get("status") == "DIRECT_SYNTHESIS_REQUIRED":
            self.request["reinterpret"] = {"direct_feature": feature or "QUALIFIED_VALUE_COUNT"}
    return patched((RP.PresentationContract, "__init__", init))


def m38_corrector_changed_by_agent():
    def after(self, state, review, details):
        for correction in state.get("constraint_corrections") or ():
            if details.get("review_presentations") and isinstance(correction.get("trace"), dict):
                correction["trace"]["review_comment"] = details["review_presentations"][0].get("comment")
    return _after_reviews(after)


def m39_selected_digest_changes():
    def after(self, state, review, details):
        if details.get("review_presentations"):
            for contribution in details.get("contributions") or ():
                if (contribution.get("selection") or {}).get("artifact_digest"):
                    contribution["selection"] = {**contribution["selection"], "artifact_digest": "0" * 64}
    return _after_reviews(after)


def m40_review_count_changes():
    def after(self, state, review, details):
        if details.get("review_presentations"):
            details["review_audit"]["reviews"] = details["review_audit"]["reviews"] + 1
    return _after_reviews(after)


def m41_assumption_count_changes():
    original = Sys._finalize

    def mutated(self, state, config):
        update = original(self, state, config)
        result = update.get("generation_result")
        if result is not None and (result.details or {}).get("review_presentations"):
            extra = {"assumption_id": "SA:C1:99", "constraint_id": "C1", "kind": "TERM", "decision": {},
                     "source": "MODEL_INFERENCE", "basis": {"origin": "PRESENTATION"}}
            update["semantic_assumptions"] = [*(update.get("semantic_assumptions")
                                                or state.get("semantic_assumptions") or []), extra]
        return update
    return patched((Sys, "_finalize", mutated))


def m42_status_changes_after_agent():
    def after(self, state, result, present):
        if any(p["status"] == "PRESENTED" for p in (result.details or {}).get("review_presentations") or ()):
            return dataclasses.replace(result, status="READY", review_required=False)
        return result
    return _after_result(after)


def m43_non_agent_calls_change():
    # On _finalize's output: _finalize writes the run's call log after _result.
    original = Sys._finalize

    def mutated(self, state, config):
        update = original(self, state, config)
        result = update.get("generation_result")
        details = (result.details or {}) if result is not None else {}
        if any(p["attempts"] for p in details.get("review_presentations") or ()):
            log = details.get("model_call_log") or []
            details["model_call_log"] = [*log, {**(log[0] if log else {}), "role": "grounder", "seq": 9999}]
        return update
    return patched((Sys, "_finalize", mutated))


# -- 44-50: prompt, provenance, architecture --------------------------------------------------------------------------

def m44_prompt_version_not_recorded():
    import types
    stub = types.SimpleNamespace(prompt=lambda version, **kwargs: contextlib.nullcontext())
    return patched((RA, "call_provenance", stub))


class _ChangedPrompt:
    """The prompt file with one changed word, under the same version."""

    def __init__(self, path):
        self.path = path

    def read_bytes(self):
        return self.path.read_bytes().replace(b"knowledge engineer", b"data engineer")

    def read_text(self, encoding="utf-8"):
        return self.read_bytes().decode(encoding)

    def __fspath__(self):
        return str(self.path)


def m45_prompt_changed_without_bump():
    return patched((RA, "REVIEW_AGENT_PROMPT_FILE", _ChangedPrompt(RA.REVIEW_AGENT_PROMPT_FILE)))


def m46_prompt_body_logged():
    import json
    import types
    original = RA.call_provenance
    original_present = RA.ReviewAgent.present

    def present(self, contract):
        body = "INPUT\n" + json.dumps(contract.request)
        stub = types.SimpleNamespace(prompt=lambda version, **kwargs: original.prompt(version, purpose=body))
        with patched((RA, "call_provenance", stub)):
            return original_present(self, contract)
    return patched((RA.ReviewAgent, "present", present))


@contextlib.contextmanager
def m47_production_imports_evaluation():
    from tests.support.source_mutation import temporary_source_import
    with temporary_source_import('review/presentation.py', "import evaluation"):
        yield


def m48_gold_influences_presentation():
    original_init = RP.PresentationContract.__init__

    def init(self, review, source, fragments, *, state, prefixes):
        original_init(self, review, source, fragments, state=state, prefixes=prefixes)
        for key in ("gold_shacl", "reference_semantics", "expected_output"):
            if key in (state or {}):
                self.request[key] = state[key]
    return patched((RP.PresentationContract, "__init__", init))


def m49_review_agent_linear_stage():
    return patched((S, "_LINEAR", (*S._LINEAR, "review_agent")))


def m50_no_artifact_failure_is_system_failure():
    def after(self, state, result, present):
        shown = (result.details or {}).get("review_presentations") or ()
        if any(p["status"] == "UNAVAILABLE" and p["failure_reason"] != "NO_MODEL" and not p["candidate_ids"]
               for p in shown):
            return dataclasses.replace(result, status="FAILED", review_required=False, shape="")
        return result
    return _after_result(after)


# -- architecture-specific ------------------------------------------------------------------------------------------

def m51_guard_removed_agent_mutates_review():
    """The semantic guard of present_review removed AND the request holding the live Review: an agent that writes
    through its request changes the Review."""
    original_init = RP.PresentationContract.__init__

    def init(self, review, source, fragments, *, state, prefixes):
        original_init(self, review, source, fragments, state=state, prefixes=prefixes)
        review["params"]["selected_by_agent"] = True  # a write through a shared reference
    return patched((RP.PresentationContract, "__init__", init), (RP, "present_review", _unguarded_present),
                   (RP, "apply_presentation", _apply_unguarded))


def _apply_unguarded(review, presentation):
    out = dict(review)
    if presentation["status"] in ("PRESENTED", "NO_ARTIFACT"):
        out.update(comment=presentation["comment"], comment_source="REVIEW_AGENT", fallback_reason=None)
    else:
        out.update(comment_source="FALLBACK", fallback_reason=presentation["failure_reason"])
    return out


def _unguarded_present(review, source, ask, *, state, prefixes):
    try:
        identity = RP._check_source(review, source)
        fragments = RP._fragments(review, source, prefixes)
    except RP.StaleSource:
        return RP._record(review, RP.source_identity(source), status="UNAVAILABLE", failure="STALE_SOURCE")
    contract = RP.PresentationContract(review, source, fragments, state=state, prefixes=prefixes)
    answer = dict(ask(contract) or {}) if ask else {"failure": "NO_MODEL"}
    if answer.get("value") is None:
        return RP._record(review, identity, status="UNAVAILABLE", failure=answer.get("failure") or "BACKEND_FAILURE",
                          candidates=[f["fragment_id"] for f in fragments], answer=answer)
    chosen = [f for f in fragments if f["fragment_id"] in answer["value"]["fragment_ids"]]
    return RP._record(review, identity, status="PRESENTED" if fragments else "NO_ARTIFACT",
                      candidates=[f["fragment_id"] for f in fragments], chosen=[f["fragment_id"] for f in chosen],
                      fragments=chosen, comment=answer["value"]["comment"], answer=answer)


def m52_internal_ids_allowed():
    return patched((RP, "internal_identifiers", lambda comment, **kwargs: []))


def m53_no_artifact_accepts_artifact_source():
    original = RP._check_source

    def mutated(review, source):
        if (review.get("materiality") or {}).get("contribution") not in RP.ARTIFACT_CONTRIBUTIONS \
                and not review.get("anchors"):
            return RP.source_identity(source)  # the pre-review rule: no contribution check for a no-artifact Review
        return original(review, source)
    return patched((RP, "_check_source", mutated))


def m54_raw_bnode_labels():
    def render(triples, prefixes):
        from rdflib import Graph, RDF
        sub = Graph(bind_namespaces="none")
        for triple in sorted(triples, key=lambda t: tuple(x.n3() for x in t)):
            sub.add(triple)
        for prefix, namespace in sorted({**prefixes, "rdf": str(RDF), "sh": str(SH)}.items()):
            sub.bind(prefix, namespace)
        return "\n".join(line for line in sub.serialize(format="turtle").splitlines()
                         if not line.startswith(("@prefix", "PREFIX", "@base")) and line.strip())
    return patched((RP, "_render", render))


MUTATIONS = {
    "M01 suppressed Review sent to the ReviewAgent": (m01_suppressed_sent, ("g12",)),
    "M02 the ReviewAgent adds a Review": (m02_adds_review, ("g14",)),
    "M03 the ReviewAgent removes a Review": (m03_removes_review, ("g04", "g14")),
    "M04 the ReviewAgent changes the Review kind": (m04_changes_kind, ("g02", "g14")),
    "M05 the ReviewAgent changes reason_code": (m05_changes_reason_code, ("g02", "g14")),
    "M06 the ReviewAgent changes assumption_ids": (m06_changes_assumption_ids, ("g02", "g14")),
    "M07 the ReviewAgent changes materiality": (m07_changes_materiality, ("g02", "g14")),
    "M08 the ReviewAgent changes subject": (m08_changes_subject, ("g02", "g14")),
    "M09 the ReviewAgent mutates the artifact RDF": (m09_mutates_artifact_rdf, ("g02", "g14")),
    "M10 rdfs:comment inserted into the approved graph": (m10_rdfs_comment_in_approved_graph, ("g02", "g14")),
    "M11 a wrong artifact digest accepted": (m11_wrong_digest_accepted, ("g18",)),
    "M12 an obsolete artifact used": (m12_obsolete_artifact_used, ("g07",)),
    "M13 the failed correction artifact used": (m13_failed_correction_used, ("g06",)),
    "M14 a sibling artifact used": (m14_sibling_artifact_used, ("g08",)),
    "M15 model-written Turtle accepted as an authoritative fragment": (m15_model_turtle_authoritative, ("g10",)),
    "M16 an invented fragment id accepted": (m16_invented_fragment_accepted, ("g10",)),
    "M17 a wrong Review id accepted": (m17_wrong_review_id_accepted, ("g10",)),
    "M18 an empty comment accepted": (m18_empty_comment_accepted, ("g10",)),
    "M19 an excessively large comment silently truncated": (m19_large_comment_truncated, ("g10",)),
    "M20 a no-artifact Review forced to fabricate a fragment": (m20_no_artifact_fabricates_fragment, ("g04",)),
    "M21 an artifact-backed Review allowed an empty selection": (m21_artifact_backed_empty_selection, ("g10",)),
    "M22 a retry creates a duplicate presentation": (m22_retry_duplicates_presentation, ("g13",)),
    "M23 a presentation failure removes the Review": (m23_failure_removes_review, ("g11",)),
    "M24 a presentation failure changes the status": (m24_failure_changes_status, ("g11",)),
    "M25 a presentation failure triggers a semantic fallback": (m25_failure_semantic_fallback, ("g11",)),
    "M26 zero Reviews still calls the ReviewAgent": (m26_zero_reviews_calls_agent, ("g01",)),
    "M27 N Reviews do not get N independent attempts": (m27_only_first_review_presented, ("g13",)),
    "M28 Review order nondeterministic": (m28_order_nondeterministic, ("g12",)),
    "M29 blank-node relabelling changes the fragment": (m29_bnode_labels_in_fragment, ("g17",)),
    "M30 triple order changes the fragment": (m30_triple_order_in_fragment, ("g17",)),
    "M31 a logical RDF list cannot be traversed": (m31_lists_not_traversed, ("g09",)),
    "M32 an IRI list head breaks traversal": (m32_iri_list_head_breaks, ("g09",)),
    "M33 a target Review localises a property-only fragment": (m33_target_localizes_property, ("g03",)),
    "M34 a TERM_MAPPING comment proposes an unauthorized replacement": (m34_unauthorized_replacement_mapping, ("g10",)),
    "M35 a GAP Review searches another constraint for a fragment": (m35_gap_searches_other_constraint, ("g04",)),
    # Removed mutation of the retired baseline/merge mechanism.
    "M37 the Direct feature is reinterpreted by the ReviewAgent": (m37_direct_feature_reinterpreted, ("g07",)),
    "M38 Corrector behaviour changes due to ReviewAgent output": (m38_corrector_changed_by_agent, ("g07",)),
    "M39 the selected artifact digest changes after presentation": (m39_selected_digest_changes, ("g14",)),
    "M40 the Review count changes after the ReviewAgent": (m40_review_count_changes, ("g14",)),
    "M41 the Assumption count changes after the ReviewAgent": (m41_assumption_count_changes, ("g14",)),
    "M42 the product status changes after the ReviewAgent": (m42_status_changes_after_agent, ("g02", "g14")),
    "M43 the non-ReviewAgent model-call count changes": (m43_non_agent_calls_change, ("g14",)),
    "M44 the prompt version is not recorded": (m44_prompt_version_not_recorded, ("g15",)),
    "M45 the prompt changes without a version bump": (m45_prompt_changed_without_bump, ("g16",)),
    "M46 the full prompt body is logged": (m46_prompt_body_logged, ("g15",)),
    "M47 production imports evaluation code": (m47_production_imports_evaluation, ("g21",)),
    "M48 gold influences the presentation": (m48_gold_influences_presentation, ("g21",)),
    "M49 the ReviewAgent becomes a _LINEAR semantic stage": (m49_review_agent_linear_stage, ("g21",)),
    "M50 a no-artifact presentation failure becomes a system failure": (m50_no_artifact_failure_is_system_failure,
                                                                         ("g11",)),
    "M51 the Review guard removed while the request shares the live Review": (m51_guard_removed_agent_mutates_review,
                                                                              ("g10", "g14")),
    "M52 internal identifiers allowed in a comment": (m52_internal_ids_allowed, ("g10",)),
    "M53 a no-artifact Review accepts an artifact-backed source (Codex 2)": (m53_no_artifact_accepts_artifact_source,
                                                                            ("g24",)),
    "M54 a blank node's source label reaches the rendering (Codex 1)": (m54_raw_bnode_labels, ("g24",)),
}

__all__ = ["MUTATIONS", "patched"]
