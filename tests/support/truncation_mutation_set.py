"""The mutations of the no-silent-truncation contract.

Each mutation is a context manager that reintroduces one silent loss in production; ``MUTATIONS`` maps its name to
(mutation, the ``truncation_checks`` groups that must kill it — at least one of their checks must fail).
"""

from __future__ import annotations

import contextlib
import copy
import functools
import random
import sys

import os

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.inference.calls import output as MO# noqa: E402
from text2shacl.understanding.linking import decision as L# noqa: E402
from text2shacl.understanding.grounding import grounder as G# noqa: E402
from text2shacl.review import anchors as RA# noqa: E402
from text2shacl.review import presentation as RP# noqa: E402
from text2shacl.understanding.grounding import semantic_completion as SC# noqa: E402
from text2shacl.review import semantic_reviews as SR# noqa: E402
from text2shacl.text import bounds as TB# noqa: E402
from text2shacl.understanding.context import retrieval as OCR# noqa: E402
from text2shacl.runtime import human_interaction as HI# noqa: E402
from text2shacl.understanding.linking import agent as LA# noqa: E402
from text2shacl.understanding.target_selection import selector as TS# noqa: E402
from text2shacl.shacl import profiles as PR# noqa: E402
from text2shacl.runtime.tracing import capture as TC# noqa: E402
from text2shacl.generation import corrector as K# noqa: E402
from text2shacl.generation.direct_sparql import synthesizer as D# noqa: E402
from text2shacl.composition import integrator as I# noqa: E402
from text2shacl.understanding import requirement_decomposer as RD# noqa: E402
from text2shacl.composition import serializer as SE# noqa: E402
from text2shacl.understanding.context import initial_retrieval as CR# noqa: E402
from text2shacl.composition import review_records as RV# noqa: E402
from text2shacl.semantic_ir import semantics as V# noqa: E402
from text2shacl.inference import agent_io as SH_# noqa: E402
from text2shacl.generation.direct_sparql import synthesis as SY# noqa: E402

import tests.support.truncation_audit as AUDIT  # noqa: E402


@contextlib.contextmanager
def everywhere(module, name, value):
    """``module.name`` replaced by ``value`` in its module and in every loaded module that imported the same object."""
    original = getattr(module, name)
    holders = [m for m in list(sys.modules.values()) if m is not None and getattr(m, name, None) is original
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
    for holder in holders:
        setattr(holder, name, value)
    try:
        yield
    finally:
        for holder in holders:
            setattr(holder, name, original)


@contextlib.contextmanager
def attr(target, name, value):
    original = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, original)


def wrap(module, name, after=None, before=None):
    """``module.name`` wrapped: ``before(args, kwargs) -> (args, kwargs)``, ``after(result, args, kwargs) -> result``."""
    original = getattr(module, name)

    @functools.wraps(original)
    def mutated(*args, **kwargs):
        if before:
            args, kwargs = before(args, kwargs)
        result = original(*args, **kwargs)
        return after(result, args, kwargs) if after else result
    return everywhere(module, name, mutated)


def method(cls, name, after=None, before=None):
    original = getattr(cls, name)

    @functools.wraps(original)
    def mutated(self, *args, **kwargs):
        if before:
            args, kwargs = before(self, args, kwargs)
        result = original(self, *args, **kwargs)
        return after(self, result, args, kwargs) if after else result
    return attr(cls, name, mutated)


# -- payload clippers -------------------------------------------------------------------------------------------------

def _grounder_payload(change):
    def after(self, payload, args, kwargs):
        payload = copy.deepcopy(payload)
        change(payload)
        return payload
    return method(G._Reader, "payload", after=after)


def _clip_constraint(n):
    def change(p):
        p["constraint"]["text"] = p["constraint"]["text"][:n]
        p["constraint"]["source_requirement"] = p["constraint"]["source_requirement"][:n]
    return _grounder_payload(change)


def _clip_before(marker):
    def change(p):
        text = p["constraint"]["text"]
        if marker in text:
            p["constraint"]["text"] = text[:text.rindex(marker)]
    return _grounder_payload(change)


def m_requirement_clipped():
    def before(self, args, kwargs):
        state = dict(args[0])
        request = state["request"]
        import dataclasses
        state["request"] = dataclasses.replace(request, constraint=request.constraint[:1000])
        return (state, *args[1:]), kwargs
    return method(RD.RequirementDecomposerAgent, "__call__", before=before)


def m_mentions_clipped():
    import text2shacl.understanding.linking.mention_extractor as ME
    return wrap(ME, "_parse", after=lambda result, a, k: (tuple(result[0])[:20], *result[1:]))


def m_authorized_terms_clipped():
    return _grounder_payload(lambda p: p.__setitem__("authorized_terms", p["authorized_terms"][:20]))


def m_last_authorized_lost():
    return _grounder_payload(lambda p: p.__setitem__("authorized_terms", p["authorized_terms"][:-1]))


def m_target_candidates_clipped():
    return wrap(TS, "target_candidate_ledger", after=lambda result, a, k: (tuple(result[0])[:3], *result[1:]))


def m_context_facts_unmarked():
    def after(result, args, kwargs):
        entities, facts, truncation = result
        return entities, facts[:10], truncation
    return wrap(CR, "retrieve_context", after=after)


def m_incompleteness_dropped():
    return everywhere(OCR, "evidence_incompleteness", lambda context: None)


def m_grounder_evidence_unmarked():
    return _grounder_payload(lambda p: p["evidence"].pop("incomplete", None))


def m_synthesis_context_unmarked():
    return wrap(SY, "context_payload", after=lambda result, a, k: {key: v for key, v in result.items()
                                                                   if key != "incomplete"})


def m_search_limit_as_no_evidence():
    def after(result, args, kwargs):
        if result.get("stop_reason") == "SEARCH_LIMIT_REACHED":
            result = {**result, "stop_reason": "NO_NEW_EVIDENCE"}
        return result
    return wrap(TC, "decision_expansion", after=after)


def m_deep_expression_silent():
    original = CR.class_expression

    def mutated(graph, node, _depth=0, *, features=CR.INITIAL_EXPRESSION_FEATURES, problems=None):
        return original(graph, node, _depth, features=features, problems=None)
    return everywhere(CR, "class_expression", mutated)


def m_ir_children_clipped():
    def after(self, result, args, kwargs):
        if isinstance(result, dict) and result.get("kind") == "LOGICAL":
            result = {**result, "operands": result["operands"][:20]}
        return result
    return method(G._Reader, "expression", after=after)


def m_value_in_clipped():
    def after(self, result, args, kwargs):
        if isinstance(result, dict) and result.get("kind") == "VALUE_IN":
            result = {**result, "values": result["values"][:100]}
        return result
    return method(G._Reader, "expression", after=after)


def m_closed_declared_clipped():
    # a clip inside ``_Reader.expression`` is now healed by the CLOSED floor (``meaning`` declares
    # every inventory property again), an equivalent mutant for inventory-sourced properties. The clip is applied to
    # the reader's final output instead: the decided meaning's CLOSED keeps its first 20 declared properties.
    def after(self, result, args, kwargs):
        expression = (result or {}).get("expression") if isinstance(result, dict) else None
        if isinstance(expression, dict) and expression.get("kind") == "CLOSED":
            result = {**result, "expression": {**expression,
                                               "declared_properties": expression["declared_properties"][:20]}}
        return result
    return method(G._Reader, "meaning", after=after)


def m_sequence_path_clipped():
    def after(self, result, args, kwargs):
        def cut(node):
            if isinstance(node, dict):
                node = {k: cut(v) for k, v in node.items()}
                if isinstance(node.get("steps"), list) and len(node["steps"]) > 4:
                    node["steps"] = node["steps"][:4]
            return node
        return cut(result)
    return method(G._Reader, "expression", after=after)




def m_direct_requirement_clipped():
    def after(result, args, kwargs):
        result = copy.deepcopy(result)

        def cut(node):
            if isinstance(node, dict):
                return {k: (v[:1000] if isinstance(v, str) and len(v) > 1000 else cut(v)) for k, v in node.items()}
            if isinstance(node, list):
                return [cut(v) for v in node]
            return node
        return cut(result)
    return wrap(D, "build_payload", after=after)


def m_direct_allowed_clipped():
    def after(result, args, kwargs):
        text = __import__("json").dumps(result)
        for uri in ("http://example.org/e2e#age",):
            text = text.replace(uri, "http://example.org/e2e#x")
        return __import__("json").loads(text)
    return wrap(D, "build_payload", after=after)


def m_critic_query_clipped():
    import text2shacl.generation.critic.validation as CV
    name = "execute_critic_cases"

    def before(args, kwargs):
        from rdflib import Graph, SH, Literal
        args = list(args)
        for i, a in enumerate(args):
            if isinstance(a, Graph):
                g = Graph()
                for s_, p_, o_ in a:
                    g.add((s_, p_, Literal(str(o_)[:300]) if p_ == SH.select else o_))
                args[i] = g
        return tuple(args), kwargs
    return wrap(CV, name, before=before)


def m_critic_cases_clipped():
    import text2shacl.generation.critic.validation as CV

    def after(result, args, kwargs):
        if isinstance(result, tuple) and result and isinstance(result[0], list):
            return (result[0][:3], *result[1:])
        return result[:3] if isinstance(result, list) else result
    return wrap(CV, "read_critic_cases", after=after)


def m_corrector_findings_clipped():
    return wrap(K, "_issues", after=lambda result, a, k: result[:1])


def m_corrector_failing_cases_clipped():
    def after(result, args, kwargs):
        payload = (result or {}).get("payload") or {}
        if payload.get("failing_case_ids"):
            result = {**result, "payload": {**payload, "failing_case_ids": payload["failing_case_ids"][:1]}}
        return result
    names = [n for n in ("requirement_correction", "ir_correction") if hasattr(K, n)]
    stack = contextlib.ExitStack()
    for name in names:
        stack.enter_context(wrap(K, name, after=after))
    return stack


def m_corrector_allowed_clipped():
    def after(result, args, kwargs):
        text = __import__("json").dumps(result).replace("http://example.org/e2e#age", "http://example.org/e2e#x")
        return __import__("json").loads(text)
    names = [n for n in ("requirement_correction", "ir_correction") if hasattr(K, n)]
    stack = contextlib.ExitStack()
    for name in names:
        stack.enter_context(wrap(K, name, after=after))
    return stack


def m_corrector_query_clipped():
    def after(result, args, kwargs):
        payload = (result or {}).get("payload") or {}
        if isinstance(payload.get("current_query"), str):
            result = {**result, "payload": {**payload, "current_query": payload["current_query"][:1000]}}
        return result
    names = [n for n in ("requirement_correction", "ir_correction") if hasattr(K, n)]
    stack = contextlib.ExitStack()
    for name in names:
        stack.enter_context(wrap(K, name, after=after))
    return stack


def m_integrator_drops():
    original = I.IntegratorAgent.__call__

    def mutated(self, state, *args, **kwargs):
        state = dict(state)
        for key in ("core_artifacts", "sparql_artifacts"):
            if state.get(key) and len(state[key]) > 32:
                state[key] = state[key][:32]
        return original(self, state, *args, **kwargs)
    return attr(I.IntegratorAgent, "__call__", mutated)


def m_serialized_partial():
    original = SE.SerializerAgent.__call__

    def mutated(self, state, *args, **kwargs):
        out = original(self, state, *args, **kwargs)
        result = (out or {}).get("serialization_result")
        if result and result.get("turtle_bytes"):
            text = result["turtle_bytes"].decode("utf-8")
            end = text.rfind(" .\n", 0, len(text) // 2)
            cut = text[:end + 3] if end > 0 else text
            out = {**out, "serialization_result": {**result, "turtle_bytes": cut.encode("utf-8")}}
        return out
    return attr(SE.SerializerAgent, "__call__", mutated)


def m_admission_first_assumption():
    original = SR.assumption_materiality

    def mutated(state, items, **kwargs):
        state = {**state, "semantic_assumptions": list(state.get("semantic_assumptions") or [])[:1]}
        return original(state, items, **kwargs)
    return everywhere(SR, "assumption_materiality", mutated)


def m_admission_no_anchor():
    return attr(RA, "MAX_ANCHORS", 0)


def m_anchor_order_random():
    def after(result, args, kwargs):
        anchors, total = result
        anchors = list(anchors)
        random.Random().shuffle(anchors)
        return anchors, total
    return wrap(RA, "resolve_anchors", after=after)


def m_anchor_nine_lost():
    return wrap(RA, "resolve_anchors", after=lambda result, a, k: (result[0], len(result[0])))


def m_fragments_omitted_dropped():
    def after(self, result, args, kwargs):
        self.request.pop("fragments_omitted", None)
        return result
    return method(RP.PresentationContract, "__init__", after=after)


def m_fragment_raw_clip():
    def raw(text, limit, *, syntax="TURTLE"):
        return {"text": text[:limit], "truncated": len(text) > limit,
                **({"truncation": {"original_chars": len(text), "displayed_chars": limit, "omitted_lines": 0,
                                   "boundary": "LINE", "reason": "PRESENTATION_TRUNCATED"}} if len(text) > limit else {})}
    return everywhere(TB, "bounded_fragment", raw)


def m_fragment_unmarked():
    original = TB.bounded_fragment

    def unmarked(text, limit, *, syntax="TURTLE"):
        out = original(text, limit, syntax=syntax)
        return {"text": out["text"], "truncated": False}
    return everywhere(TB, "bounded_fragment", unmarked)


def m_prefix_omitted():
    def after(self, result, args, kwargs):
        self.request["prefixes"] = {p: n for p, n in self.request["prefixes"].items() if p in ("sh", "rdf")}
        return result
    return method(RP.PresentationContract, "__init__", after=after)


def m_review_21_lost():
    original = RP.present_reviews

    def mutated(reviews, *args, **kwargs):
        return original(list(reviews)[:SR.MAX_REVIEW_AGENT_CALLS], *args, **kwargs)
    return everywhere(RP, "present_reviews", mutated)


def m_call_limit_as_success():
    original = RP.present_reviews

    def mutated(*args, **kwargs):
        records = original(*args, **kwargs)
        for record in records:
            if record.get("failure_reason") == "CALL_LIMIT":
                record.update(status="NO_ARTIFACT", failure_reason=None)
        return records
    return everywhere(RP, "present_reviews", mutated)


def m_comment_shortened():
    original = RP.PresentationContract.parse

    def mutated(self, content):
        data, error = MO.decode_model_json(content, allow_fence=True)
        if error is None and isinstance(data, dict) and isinstance(data.get("comment"), str):
            data["comment"] = data["comment"][:RP.MAX_PRESENTATION_COMMENT - 40].rsplit(".", 1)[0] + "."
            content = __import__("json").dumps(data)
        return original(self, content)
    return attr(RP.PresentationContract, "parse", mutated)


def m_partial_json_accepted():
    original = MO.decode_model_json

    def mutated(content, *, allow_fence=False):
        value, error = original(content, allow_fence=allow_fence)
        if error and error.get("cause") == "TRUNCATED":
            text = str(content)
            for closing in ("]}", "}", "]", "]]}", "}}"):
                repaired, again = original(text + closing, allow_fence=allow_fence)
                if again is None:
                    return repaired, None
        return value, error
    return everywhere(MO, "decode_model_json", mutated)


def m_cutoff_accepted():
    original = SH_.ask_json

    def mutated(model, messages, parse, *args, **kwargs):
        value, error = original(model, messages, parse, *args, **kwargs)
        if error and "cut off" in error.get("message", ""):
            return {}, None
        return value, error
    return everywhere(SH_, "ask_json", mutated)


def m_long_gap_refused():
    original = SC.validate_semantic_gap

    def mutated(value, *, constraint_text=None):
        if isinstance(value.get("phrase"), str) and len(value["phrase"]) > SC.MAX_TEXT:
            raise ValueError("text exceeds its bound")
        return original(value, constraint_text=constraint_text)
    return everywhere(SC, "validate_semantic_gap", mutated)


def m_wide_rerouted_direct():
    def after(self, result, args, kwargs):
        if isinstance(result, dict) and result.get("kind") == "LOGICAL" and len(result.get("operands") or ()) > 30:
            raise G._Invalid("inadmissible_outcome", "too large: Direct")
        return result
    return method(G._Reader, "expression", after=after)


def m_reasons_first_five():
    original = RV._review_reasons

    def mutated(entry, validation, *args, **kwargs):
        if validation and validation.get("checks"):
            failing = [c for c in validation["checks"] if c["status"] == "FAIL"][:5]
            validation = {**validation, "checks": failing}
        return original(entry, validation, *args, **kwargs)
    return everywhere(RV, "_review_reasons", mutated)


def m_reason_code_clipped():
    original = RV.review_reason

    def mutated(stage, code, detail=None):
        out = original(stage, code, detail)
        return {**out, "code": str(out["code"])[:5]}
    return everywhere(RV, "review_reason", mutated)


def m_reason_code_lost():
    original = RV.review_reason

    def mutated(stage, code, detail=None):
        out = original(stage, code, detail)
        return {**out, "code": None} if detail and len(detail) > 300 else out
    return everywhere(RV, "review_reason", mutated)


def m_prose_unmarked():
    def raw(text, limit):
        return None if text is None else str(text)[:limit]
    return everywhere(TB, "clip_prose", raw)


def m_join_unmarked():
    return everywhere(TB, "bounded_join", lambda items, limit, separator=", ": separator.join(
        [str(i) for i in items][:limit]))


def m_profile_fragment_unmarked():
    return wrap(PR, "fragment", after=lambda result, a, k: [l for l in result if not l.startswith("#")])


def m_sources_capped():
    original = SR.validate_review_candidate

    def mutated(candidate, **kwargs):
        if len(candidate.get("sources") or ()) > 8:
            raise ValueError("sources: one to eight typed refs")
        return original(candidate, **kwargs)
    return everywhere(SR, "validate_review_candidate", mutated)


def m_candidate_bound_dropped():
    original = L.best_effort_link

    def mutated(*args, search=None, **kwargs):
        return original(*args, search=None, **kwargs)
    return everywhere(L, "best_effort_link", mutated)


def m_candidates_unordered():
    original = L.completion_candidate_set

    def mutated(*args, **kwargs):
        offered, total = original(*args, **kwargs)
        offered = list(offered)
        random.Random().shuffle(offered)
        return offered, total
    return everywhere(L, "completion_candidate_set", mutated)


def m_candidates_silent():
    original = L.completion_candidate_set

    def mutated(*args, **kwargs):
        offered, total = original(*args, **kwargs)
        return offered, len(offered)
    return everywhere(L, "completion_candidate_set", mutated)


def m_context_order_random():
    def mutated(fact):
        return (random.random(),)
    return everywhere(CR, "_fact_order", mutated)


def m_readings_kept_four():
    original = G._Reader.gaps

    def mutated(self, data):
        try:
            return original(self, data)
        except G._Invalid as exc:
            if "separately settled readings disagree" in str(exc):
                return {**self.outcome("SEMANTIC_GAP"), "gaps": []}
            raise
    return attr(G._Reader, "gaps", mutated)


def m_case_limit_silent():
    original = V.generate_semantic_cases

    def mutated(*args, **kwargs):
        out = original(*args, **kwargs)
        return {**out, "limitations": [l for l in out["limitations"] if l["code"] != "case_limit"]}
    return everywhere(V, "generate_semantic_cases", mutated)


def m_case_bound_silent():
    original = V.generate_semantic_cases

    def mutated(*args, **kwargs):
        out = original(*args, **kwargs)
        return {k: v for k, v in out.items() if k != "bounds"}
    return everywhere(V, "generate_semantic_cases", mutated)


def m_decomposer_reason_dropped():
    def after(self, result, args, kwargs):
        for item in result.get("unresolved_candidates") or ():
            item.pop("reason", None)
        return result
    return method(RD.RequirementDecomposerAgent, "__call__", after=after)


def m_target_label_clipped():
    return everywhere(HI, "target_choice_label", lambda text, uri: f"{text} ({uri})"[:500])


def m_revision_detail_unmarked():
    def post_init(self):
        if self.detail is not None:
            object.__setattr__(self, "detail", self.detail[:500])
    return attr(LA.LinkerRevisionContext, "__post_init__", post_init)


def m_static_guard_blind():
    original = AUDIT.scan
    return attr(AUDIT, "scan", lambda root=AUDIT.SRC: [e for e in original(root) if e["kind"] != "SLICE"])


def m_escapes_ignored():
    def naive(text):
        return text.count('"""') % 2 == 1 or text.count("'''") % 2 == 1
    return everywhere(TB, "_open_string", naive)


def m_line_window_unbounded():
    def unbounded(line, start, end, limit):
        return {"text": line if len(line) <= limit else "…" + line[max(0, start - 10):end + 10] + "…",
                "truncated": len(line) > limit}
    return everywhere(TB, "line_window", unbounded)


def _search_entries(change):
    """ontology_linker.candidate_search with ``change(entry)`` applied to each entry (request, decision and trace)."""
    original = L.candidate_search

    def mutated(candidate_set):
        return [change(dict(e)) for e in original(candidate_set)]
    return everywhere(L, "candidate_search", mutated)


def m_search_complete():
    return _search_entries(lambda e: {**e, "complete": True})


def m_search_limit_omitted():
    def after(self, result, args, kwargs):
        for e in result.get("candidate_search") or ():
            e.pop("limit", None)
        return result
    return method(LA.LinkerModelRequest, "payload", after=after)


def m_search_returned_wrong():
    return _search_entries(lambda e: {**e, "returned": 0})


def m_search_not_exposed():
    stack = contextlib.ExitStack()

    def after(self, result, args, kwargs):
        result.pop("candidate_search", None)
        return result
    stack.enter_context(method(LA.LinkerModelRequest, "payload", after=after))
    start = LA.LINKER_INSTRUCTIONS.index(' The candidates come from bounded retrieval')
    end = LA.LINKER_INSTRUCTIONS.index("\n9. ")
    stack.enter_context(attr(LA, "LINKER_INSTRUCTIONS", LA.LINKER_INSTRUCTIONS[:start] + LA.LINKER_INSTRUCTIONS[end:]))
    return stack


def m_forced_choice():
    original = LA.parse_linker_response

    def mutated(content, request):
        response = original(content, request)
        if response.outcome == "no_link" and getattr(request, "refs", None):
            return LA.LinkerModelResponse("linked", sorted(request.refs)[0], None, response.rationale)
        return response
    return everywhere(LA, "parse_linker_response", mutated)


def m_search_provenance_dropped():
    original = L.finalize_link_selection

    def mutated(*args, **kwargs):
        result = original(*args, **kwargs)
        result.decision.pop("candidate_search", None)
        return result
    return everywhere(L, "finalize_link_selection", mutated)


def m_exact_marked_incomplete():
    return _search_entries(lambda e: {**e, "complete": False, "limit": e["limit"] or 1}
                           if e["method"] == "exact" else e)


def m_invented_candidate():
    original = LA._decision

    def mutated(value, request):
        ref = value.get("candidate_ref") if isinstance(value, dict) else None
        if isinstance(ref, str) and ref.startswith("K") and ref not in request.refs:
            value = {**value, "candidate_ref": sorted(request.refs)[0]}
        if isinstance(ref, str) and ref.startswith("http"):
            value = {**value, "candidate_ref": sorted(request.refs)[0]}
        return original(value, request)
    return everywhere(LA, "_decision", mutated)


MUTATIONS = {
    "M01_requirement_clipped": (m_requirement_clipped, ["g01"]),
    "M02_source_text_clipped": (lambda: _clip_constraint(1000), ["g01"]),
    "M03_mentions_clipped": (m_mentions_clipped, ["g02"]),
    "M04_authorized_terms_clipped": (m_authorized_terms_clipped, ["g02"]),
    "M05_target_candidates_clipped": (m_target_candidates_clipped, ["g20"]),
    "M06_context_facts_unmarked": (m_context_facts_unmarked, ["g04"]),
    "M07_context_incompleteness_dropped": (m_incompleteness_dropped, ["g03"]),
    "M08_grounder_evidence_unmarked": (m_grounder_evidence_unmarked, ["g03"]),
    "M09_ir_children_clipped": (m_ir_children_clipped, ["g02"]),
    "M10_closed_declared_clipped": (m_closed_declared_clipped, ["g08"]),
    "M11_value_in_clipped": (m_value_in_clipped, ["g10"]),
    "M12_logical_children_clipped_wide_and": (m_ir_children_clipped, ["g02", "g17"]),
    "M13_sequence_path_clipped": (m_sequence_path_clipped, ["g20"]),
    "M15_direct_requirement_clipped": (m_direct_requirement_clipped, ["g07"]),
    "M16_direct_allowed_iris_clipped": (m_direct_allowed_clipped, ["g07"]),
    "M17_critic_query_clipped": (m_critic_query_clipped, ["g07"]),
    "M18_critic_cases_clipped": (m_critic_cases_clipped, ["g07"]),
    "M19_corrector_findings_clipped": (m_corrector_findings_clipped, ["g22"]),
    "M20_corrector_allowed_terms_clipped": (m_corrector_allowed_clipped, ["g22"]),
    "M21_corrector_query_clipped": (m_corrector_query_clipped, ["g07"]),
    "M22_integrator_drops_above_limit": (m_integrator_drops, ["g08"]),
    "M23_final_validator_partial_graph": (m_serialized_partial, ["g08"]),
    "M24_admission_first_assumption_only": (m_admission_first_assumption, ["g23"]),
    "M25_admission_no_anchor": (m_admission_no_anchor, ["g09", "g23"]),
    "M26_anchor_order_nondeterministic": (m_anchor_order_random, ["g09"]),
    "M27_anchor_nine_silently_lost": (m_anchor_nine_lost, ["g09"]),
    "M28_fragment_raw_clipped": (m_fragment_raw_clip, ["g10"]),
    "M29_fragment_truncation_unmarked": (m_fragment_unmarked, ["g10"]),
    "M30_required_prefix_omitted": (m_prefix_omitted, ["g10"]),
    "M31_review_21_disappears": (m_review_21_lost, ["g12"]),
    "M32_call_limit_changes_status": (m_call_limit_as_success, ["g12"]),
    "M33_comment_silently_shortened": (m_comment_shortened, ["g13"]),
    "M34_partial_json_accepted": (m_partial_json_accepted, ["g13"]),
    "M35_output_cutoff_accepted": (m_cutoff_accepted, ["g13"]),
    "M36_long_constraint_gap_blamed_on_model": (m_long_gap_refused, ["g19"]),
    "M37_wide_meaning_not_grounded": (m_wide_rerouted_direct, ["g02"]),
    "M38_corrector_failing_cases_clipped": (m_corrector_failing_cases_clipped, ["g22"]),
    "M39_reason_code_clipped": (m_reason_code_clipped, ["g14"]),
    "M40_assumption_candidate_bound_lost": (m_candidate_bound_dropped, ["g06"]),
    "M41_error_code_lost_prose_kept": (m_reason_code_lost, ["g14"]),
    "M42_candidate_order_nondeterministic": (m_candidates_unordered, ["g06"]),
    "M43_context_order_nondeterministic": (m_context_order_random, ["g24"]),
    "M44_negation_suffix_lost": (lambda: _clip_before(" and it must not"), ["g01"]),
    "M45_threshold_suffix_lost": (lambda: _clip_before("at least 100"), ["g01"]),
    "M46_exception_suffix_lost": (lambda: _clip_before("except for DraftBook"), ["g01"]),
    "M47_datatype_suffix_lost": (lambda: _clip_before("xsd:dateTime"), ["g01"]),
    "M48_direct_feature_suffix_lost": (lambda: _clip_before("check digit"), ["g01"]),
    "M49_last_authorized_iri_lost": (m_last_authorized_lost, ["g02"]),
    "M50_static_guard_blind": (m_static_guard_blind, ["g18"]),
    # architecture-specific
    "M51_synthesis_context_unmarked": (m_synthesis_context_unmarked, ["g03"]),
    "M52_search_limit_reported_as_no_evidence": (m_search_limit_as_no_evidence, ["g04"]),
    "M53_deep_expression_dropped_silently": (m_deep_expression_silent, ["g04"]),
    "M54_more_than_four_readings_dropped": (m_readings_kept_four, ["g05"]),
    "M55_candidate_list_bound_silent": (m_candidates_silent, ["g06"]),
    "M56_case_limit_silent": (m_case_limit_silent, ["g17"]),
    "M57_case_bound_silent": (m_case_bound_silent, ["g17"]),
    "M58_decomposer_limit_reason_dropped": (m_decomposer_reason_dropped, ["g16"]),
    "M59_review_reasons_first_five": (m_reasons_first_five, ["g14"]),
    "M60_prose_cut_unmarked": (m_prose_unmarked, ["g14"]),
    "M61_list_cut_unmarked": (m_join_unmarked, ["g14"]),
    "M62_profile_fragment_unmarked": (m_profile_fragment_unmarked, ["g14"]),
    "M63_review_sources_capped": (m_sources_capped, ["g15"]),
    "M64_target_label_loses_iri": (m_target_label_clipped, ["g14"]),
    "M65_revision_detail_unmarked": (m_revision_detail_unmarked, ["g14"]),
    "M66_fragments_omitted_not_said": (m_fragments_omitted_dropped, ["g09"]),
    # review regressions
    "M67_escaped_quote_ends_literal": (m_escapes_ignored, ["g25"]),
    "M68_line_window_over_bound": (m_line_window_unbounded, ["g25"]),
    # the Linker's lexical bound (blocker A-C)
    "M69_incomplete_search_shown_complete": (m_search_complete, ["g26"]),
    "M70_search_limit_omitted": (m_search_limit_omitted, ["g26"]),
    "M71_search_returned_wrong": (m_search_returned_wrong, ["g26"]),
    "M72_prompt_hides_incompleteness": (m_search_not_exposed, ["g26"]),
    "M73_model_forced_to_choose": (m_forced_choice, ["g26"]),
    "M74_search_provenance_dropped": (m_search_provenance_dropped, ["g26"]),
    "M75_exact_marked_incomplete": (m_exact_marked_incomplete, ["g26"]),
    "M76_model_invents_candidate": (m_invented_candidate, ["g26"]),
}
