"""The Ontology Linker's decision boundary (``text2shacl.understanding.linking.decision``, 4A): a proposed selection becomes a
LinkDecision and an EntityLink only if legal — a candidate of the mention's CandidateSet, of a compatible kind,
citing evidence of that retrieval — whatever retrieval method found it; no_link is a decision; refusals,
policy checks, revisions, contracts, immutability, import isolation.

Proposals are built by hand (no model); CandidateSets come from hand-built channel results combined by
``combine_candidate_retrievals``.

    python tests/unit/understanding/test_ontology_linker.py
"""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import references_module, semantic_core_file
import json
import re
import os
import subprocess
import sys
from types import MappingProxyType

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

from text2shacl.ontology.retrieval.combination import combine_candidate_retrievals  # noqa: E402
from text2shacl.ontology.retrieval.candidates import (  # noqa: E402
    EXACT_NORMALIZATION_VERSION,
    LEXICAL_METHOD_VERSION,
    ExactRetrieval,
    LexicalRetrieval,
    SemanticRetrieval,
    semantic_method_version,
)
from text2shacl.ontology.catalog import build_ontology_catalog  # noqa: E402
from text2shacl.understanding.linking.decision import (  # noqa: E402
    LINKER_COMPONENT,
    LinkSelectionError,
    LinkSelectionResult,
    finalize_link_selection,
    validate_proposed_selection,
)
from text2shacl.understanding.linking.contracts import validate_entity_link, validate_link_decision  # noqa: E402

CHECKS = []
EX = "http://example.org/"
M1 = "C1.M1"
VERSIONS = {"exact": EXACT_NORMALIZATION_VERSION, "lexical": LEXICAL_METHOD_VERSION,
            "semantic": semantic_method_version("model-A")}
RESULT = {"exact": ExactRetrieval, "lexical": LexicalRetrieval, "semantic": SemanticRetrieval}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


# --- inputs ----------------------------------------------------------------------------------------------

def sig(method, score, text, evidence=None):
    return {"method": method, "score": score, "matched_text": text, "matched_source": "annotation",
            "evidence_id": evidence, "method_version": VERSIONS[method]}


def cand(name, *signals, types=("class",), mention_id=M1):
    return {"mention_id": mention_id, "uri": EX + name, "entity_types": list(types),
            "display": {"qname": f"ex:{name}", "label": name}, "retrieval_evidence": list(signals)}


def signal_record(eid, method, name, score, mention_id=M1):
    return {"evidence_id": eid, "kind": "retrieval_signal", "dedupe_key": f"sig:{mention_id}:{EX + name}:{method}",
            "fact_key": None, "ontology_ref": None, "produced_by": {"component": "test", "request_id": None},
            "mention_id": mention_id, "uri": EX + name, "method": method, "score": score,
            "method_version": VERSIONS[method]}


def span_record(eid):
    # Evidence that names no candidate URI (a text span of the constraint).
    return {"evidence_id": eid, "kind": "text_span", "dedupe_key": None, "fact_key": None, "ontology_ref": None,
            "produced_by": {"component": "test", "request_id": None}, "text_scope": "constraint",
            "scope_ref": "C1", "span": {"start": 0, "end": 6}, "text": "author"}


def channel(method, *candidates, mention_id=M1, evidence=()):
    candidate_set = {"mention_id": mention_id, "methods_run": [{"method": method, "truncated": False}],
                     "candidates": list(candidates)}
    if method == "exact":
        return ExactRetrieval(candidate_set, (), tuple(evidence))
    best = {c["uri"]: max(s["score"] for s in c["retrieval_evidence"]) for c in candidates}
    return RESULT[method](candidate_set, (), MappingProxyType(best), tuple(evidence))


def combined(*channels):
    return combine_candidate_retrievals(list(channels))


SCOPE = "author"


def mention(kind="UNKNOWN", mention_id=M1, text=SCOPE):
    return {"mention_id": mention_id, "text": text, "expected_kind": kind, "text_scope": "constraint",
            "scope_ref": mention_id.split(".")[0], "span": {"start": 0, "end": len(text)}}


def linked(name, evidence_ids=(), rationale=None, uri=None):
    return {"outcome": "linked", "uri": uri or EX + name, "evidence_ids": list(evidence_ids), "rationale": rationale,
            "no_link_reason": None}


def no_link(reason, evidence_ids=()):
    return {"outcome": "no_link", "uri": None, "evidence_ids": list(evidence_ids), "rationale": None,
            "no_link_reason": reason}


def finalize(selection, retrieval, kind="UNKNOWN", **options):
    options.setdefault("decision_id", "D:link:C1.M1#1")
    return finalize_link_selection(options.pop("mention", None) or mention(kind), retrieval, selection,
                                   scope_text=options.pop("scope_text", SCOPE), **options)


def refused(function):
    error = _raises(function)
    return isinstance(error, LinkSelectionError)


# Candidates A (class) and B (object_property), A by exact + semantic, B by lexical.
AB = combined(channel("exact", cand("A", sig("exact", 1.0, "a"))),
              channel("lexical", cand("B", sig("lexical", 0.8, "b"), types=("object_property",))),
              channel("semantic", cand("A", sig("semantic", 0.7, "a"))))


def main():
    linked_checks()
    authorization_checks()
    method_checks()
    kind_checks()
    no_link_checks()
    malformed_checks()
    evidence_checks()
    mention_checks()
    decision_checks()
    revision_checks()
    immutability_checks()
    additional_evidence_checks()
    isolation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def linked_checks():
    result = finalize(linked("B"), AB)
    decision, link = result.decision, result.link
    check("linked: candidates A, B; selecting B gives a LinkDecision linked B",
          decision["decision_type"] == "link" and decision["outcome"] == "linked" and decision["uri"] == EX + "B"
          and decision["mention_id"] == M1 and decision["status"] == "accepted" and decision["no_link_reason"] is None)
    check("linked: an EntityLink linked B, active, revision 1, citing the decision",
          link == {"link_id": "L:C1.M1#1", "mention_id": M1, "revision": 1, "outcome": "linked", "uri": EX + "B",
                   "entity_types": ["object_property"], "decision_id": "D:link:C1.M1#1", "status": "active",
                   "supersedes": None})
    check("linked: entity_types copied from the selected candidate",
          link["entity_types"] == next(c for c in AB.candidate_set["candidates"] if c["uri"] == EX + "B")["entity_types"])
    check("both satisfy the contract validators (validate_link_decision, validate_entity_link)",
          validate_link_decision(decision) and validate_entity_link(link))


def authorization_checks():
    catalog = build_ontology_catalog(Graph().parse(data="""@prefix ex: <http://example.org/> .
        @prefix owl: <http://www.w3.org/2002/07/owl#> .
        ex:A a owl:Class . ex:B a owl:ObjectProperty . ex:C a owl:Class .""", format="turtle"))
    check("an invented URI is refused: candidates A, B; selecting C fails — although ex:C is in the catalog",
          EX + "C" in catalog and refused(lambda: finalize(linked("C"), AB)))
    check("a URI found nowhere at all is refused too", refused(lambda: finalize(linked("Nowhere"), AB)))
    check("a malformed URI string is refused", refused(lambda: finalize(linked("", uri="not a uri"), AB)))
    check("the rationale authorizes nothing ('ex:C is obviously right' does not make C linkable)",
          refused(lambda: finalize(linked("C", rationale="ex:C is obviously right"), AB)))
    other = combined(channel("exact", cand("C", sig("exact", 1.0, "c"), mention_id="C1.M2"), mention_id="C1.M2"))
    check("a candidate of another mention is not a candidate of this one (mention mismatch refused)",
          refused(lambda: finalize(linked("C"), other)))
    check("an empty CandidateSet authorizes no URI", refused(lambda: finalize(linked("A"), combined(channel("exact")))))


def method_checks():
    semantic_only = combined(channel("exact"), channel("semantic", cand("A", sig("semantic", 0.42, "a"))))
    result = finalize(linked("A"), semantic_only)
    check("semantic-only candidate: selectable (a semantic signal may support the Linker's selection)",
          result.link["outcome"] == "linked" and result.link["uri"] == EX + "A")
    negative = combined(channel("semantic", cand("A", sig("semantic", -0.5, "a")), cand("B", sig("semantic", 0.9, "b"))))
    check("no score threshold: a candidate with a negative cosine, below another, is selectable",
          finalize(linked("A"), negative).link["uri"] == EX + "A")
    lexical_only = combined(channel("lexical", cand("A", sig("lexical", 0.3, "a"))))
    check("no exact required: a lexical-only candidate is selectable", finalize(linked("A"), lexical_only).link["uri"]
          == EX + "A")
    two = combined(channel("lexical", cand("A", sig("lexical", 0.6, "a"))),
                   channel("semantic", cand("A", sig("semantic", 0.6, "a"))))
    check("no exact required: a lexical + semantic candidate is selectable",
          finalize(linked("A"), two).link["uri"] == EX + "A")
    check("no method preference: B (lexical only) may be selected over A (exact + semantic)",
          finalize(linked("B"), AB).link["uri"] == EX + "B")


def kind_checks():
    # the expected
    # kind decides for a candidate found lexically; an EXACT name of another type is admitted, recorded as
    # exact_name_across_kind (the expected kind is the wording's guess, never an ontology fact).
    def one(types, method="lexical"):
        score = 1.0 if method == "exact" else 0.9
        return combined(channel(method, cand("X", sig(method, score, "x"), types=types)))

    cases = [("CLASS", ("class",), True), ("CLASS", ("object_property",), False),
             ("PROPERTY", ("object_property",), True), ("PROPERTY", ("datatype_property",), True),
             ("PROPERTY", ("undeclared",), True), ("PROPERTY", ("class",), False),
             ("INDIVIDUAL", ("individual",), True), ("INDIVIDUAL", ("class",), False),
             ("UNKNOWN", ("class",), True), ("UNKNOWN", ("undeclared",), True), ("UNKNOWN", ("individual",), True)]
    for kind, types, legal in cases:
        accepted = _raises(lambda kind=kind, types=types: finalize(linked("X"), one(types), kind=kind)) is None
        check(f"expected kind {kind} + {list(types)}, found lexically: {'legal' if legal else 'refused'}",
              accepted == legal)
        exact = _raises(lambda kind=kind, types=types: finalize(linked("X"), one(types, "exact"), kind=kind))
        rules = [] if exact is not None else [c["rule_id"] for c in
                                               finalize(linked("X"), one(types, "exact"), kind=kind).decision["policy_checks"]]
        expected_rule = "expected_kind_compatibility" if legal else "exact_name_across_kind"
        check(f"expected kind {kind} + {list(types)}, an exact name: legal, by {expected_rule}",
              exact is None and expected_rule in rules
              and ({"expected_kind_compatibility", "exact_name_across_kind"} - {expected_rule}).isdisjoint(rules))
    punned = one(("class", "individual"))
    check("punning ['class', 'individual'] found lexically: legal for CLASS and for INDIVIDUAL, not for PROPERTY",
          finalize(linked("X"), punned, kind="CLASS").link["entity_types"] == ["class", "individual"]
          and finalize(linked("X"), punned, kind="INDIVIDUAL").link["uri"] == EX + "X"
          and refused(lambda: finalize(linked("X"), punned, kind="PROPERTY")))


def no_link_checks():
    empty = combined(channel("exact"), channel("lexical"))
    for reason in ("no_suitable_candidate", "not_an_ontology_term"):
        for label, retrieval in (("no candidates", empty), ("candidates A, B", AB)):
            result = finalize(no_link(reason), retrieval)
            check(f"no_link {reason} with {label}: a decision and an EntityLink without URI",
                  result.decision["outcome"] == "no_link" and result.decision["uri"] is None
                  and result.decision["no_link_reason"] == reason
                  and result.link["outcome"] == "no_link" and result.link["uri"] is None
                  and result.link["entity_types"] == [] and result.link["status"] == "active"
                  and validate_link_decision(result.decision) and validate_entity_link(result.link))
    check("no_link keeps every candidate in candidate_uris (retrieval proposes, the Linker decided none)",
          finalize(no_link("no_suitable_candidate"), AB).decision["candidate_uris"] == [EX + "A", EX + "B"])
    spurious = combined(channel("semantic", cand("A", sig("semantic", 0.31, "a"))))
    check("not_an_ontology_term despite spurious candidates ('at least')",
          finalize(no_link("not_an_ontology_term"), spurious, mention=mention(text="at least"),
                   scope_text="at least").link["outcome"] == "no_link")


def malformed_checks():
    base = linked("A")
    cases = {
        "linked without URI": {**base, "uri": None},
        "linked with a no_link_reason": {**base, "no_link_reason": "no_suitable_candidate"},
        "no_link with a URI": {**no_link("no_suitable_candidate"), "uri": EX + "A"},
        "no_link without reason": {**no_link("no_suitable_candidate"), "no_link_reason": None},
        "no_link with an unknown reason": no_link("ambiguous"),
        "unknown outcome": {**base, "outcome": "pending"},
        "a missing key": {k: v for k, v in base.items() if k != "rationale"},
        "an extra key (confidence)": {**base, "confidence": 0.9},
        "evidence_ids not a list": {**base, "evidence_ids": "ev:r:1"},
        "a malformed evidence id": {**base, "evidence_ids": ["r1"]},
        "a repeated evidence id": {**base, "evidence_ids": ["ev:r:1", "ev:r:1"]},
        "an empty rationale": {**base, "rationale": ""},
        "not a mapping": ["linked", EX + "A"],
    }
    for label, selection in cases.items():
        check(f"malformed selection refused: {label}", refused(lambda selection=selection: finalize(selection, AB)))
    check("a well-formed proposal passes validate_proposed_selection", validate_proposed_selection(linked("A")))


def evidence_checks():
    retrieval = combined(
        channel("exact", cand("A", sig("exact", 1.0, "a")), evidence=[span_record("ev:r:9")]),
        channel("semantic", cand("A", sig("semantic", 0.7, "a", "ev:r:1")), cand("B", sig("semantic", 0.6, "b", "ev:r:2")),
                evidence=[signal_record("ev:r:1", "semantic", "A", 0.7), signal_record("ev:r:2", "semantic", "B", 0.6)]))
    result = finalize(linked("A", ["ev:r:1"]), retrieval)
    check("evidence: selecting A citing A's retrieval_signal is legal; the decision cites it",
          result.decision["evidence_ids"] == ["ev:r:1"])
    check("evidence: a dangling id is refused (no evidence is invented)",
          refused(lambda: finalize(linked("A", ["ev:r:404"]), retrieval)))
    check("evidence: selecting A citing B's retrieval_signal is refused",
          refused(lambda: finalize(linked("A", ["ev:r:2"]), retrieval)))
    check("evidence: a record naming no URI (text_span) is not refused for that",
          finalize(linked("A", ["ev:r:9", "ev:r:1"]), retrieval).decision["evidence_ids"] == ["ev:r:9", "ev:r:1"])
    check("evidence: none at all is legal (evidence_ids [])", finalize(linked("A"), retrieval).decision["evidence_ids"]
          == [])
    check("evidence: a no_link may cite a candidate's signal", finalize(no_link("no_suitable_candidate", ["ev:r:2"]),
                                                                       retrieval).decision["evidence_ids"] == ["ev:r:2"])
    stray = combined(channel("semantic", cand("A", sig("semantic", 0.7, "a")),
                             evidence=[signal_record("ev:r:5", "semantic", "Z", 0.1)]))
    check("evidence: a no_link citing evidence about a URI that is not a candidate is refused",
          refused(lambda: finalize(no_link("no_suitable_candidate", ["ev:r:5"]), stray)))
    alien = combined(channel("semantic", cand("A", sig("semantic", 0.7, "a")),
                             evidence=[signal_record("ev:r:6", "semantic", "A", 0.7, mention_id="C1.M2")]))
    check("evidence: a record about another mention is refused",
          refused(lambda: finalize(linked("A", ["ev:r:6"]), alien)))


def mention_checks():
    other = combined(channel("exact", cand("A", sig("exact", 1.0, "a"), mention_id="C1.M2"), mention_id="C1.M2"))
    check("mention mismatch: mention C1.M1, CandidateSet C1.M2 -> refused", refused(lambda: finalize(linked("A"), other)))
    check("the mention is validated against its scope text (a span that is not the text is refused)",
          refused(lambda: finalize(linked("A"), AB, scope_text="writer")))
    check("a malformed mention is refused", refused(lambda: finalize(linked("A"), AB,
                                                                     mention={**mention(), "expected_kind": "THING"})))
    check("a plain CandidateSet (not a CombinedRetrieval) is refused",
          refused(lambda: finalize(linked("A"), AB.candidate_set)))


def decision_checks():
    result = finalize(linked("B", rationale="B is the property the constraint restricts"), AB)
    decision = result.decision
    check("decided_by: ontology_linker, model_selection, no model call ref by default",
          LINKER_COMPONENT == "ontology_linker"
          and decision["decided_by"] == {"component": "ontology_linker", "method": "model_selection",
                                         "model_call_ref": None})
    check("decided_by carries a given method and model call ref",
          finalize(linked("A"), AB, decision_method="linker_revision", model_call_ref="call-7")
          .decision["decided_by"] == {"component": "ontology_linker", "method": "linker_revision",
                                      "model_call_ref": "call-7"})
    check("an unknown decision method is refused", refused(lambda: finalize(linked("A"), AB, decision_method="vibes")))
    check("the retired deterministic_exact method is refused (no producer; exact candidates still go to the model)",
          refused(lambda: finalize(linked("A"), AB, decision_method="deterministic_exact")))
    check("candidate_uris: every candidate of the CandidateSet, in URI order, not just the selected one",
          decision["candidate_uris"] == [EX + "A", EX + "B"])
    check("the rationale is recorded as given (non-authoritative)",
          decision["rationale"] == "B is the property the constraint restricts")
    check("policy_checks (linked): shape, mention, membership, kind, evidence — all passed",
          decision["policy_checks"] == [{"rule_id": rule, "passed": True} for rule in (
              "selection_shape", "mention_consistency", "candidate_membership", "expected_kind_compatibility",
              "evidence_references")])
    check("policy_checks (no_link): only the checks that apply (no membership, no kind)",
          [c["rule_id"] for c in finalize(no_link("not_an_ontology_term"), AB).decision["policy_checks"]]
          == ["selection_shape", "mention_consistency", "evidence_references"])
    check("no confidence, ambiguity or score in the decision or the link",
          not {"confidence", "ambiguity", "score", "combined_score"} & (set(decision) | set(result.link)))
    check("an empty decision_id is refused", refused(lambda: finalize(linked("A"), AB, decision_id="")))


def revision_checks():
    first = finalize(linked("A"), AB)
    check("revision 1: link id L:C1.M1#1, supersedes None", first.link["link_id"] == "L:C1.M1#1"
          and first.link["supersedes"] is None)
    second = finalize(linked("B"), AB, revision=2, supersedes="L:C1.M1#1", decision_id="D:link:C1.M1#2")
    check("revision 2 superseding L:C1.M1#1: legal, link id L:C1.M1#2",
          second.link["link_id"] == "L:C1.M1#2" and second.link["supersedes"] == "L:C1.M1#1"
          and validate_entity_link(second.link))
    check("revision 2 without supersedes: legal under the current contract (no revision store yet)",
          finalize(linked("A"), AB, revision=2).link["link_id"] == "L:C1.M1#2")
    for label, options in (("supersedes itself (L:C1.M1#2 at revision 2)", dict(revision=2, supersedes="L:C1.M1#2")),
                            ("supersedes a later revision", dict(revision=2, supersedes="L:C1.M1#3")),
                            ("supersedes another mention's link", dict(revision=2, supersedes="L:C1.M2#1")),
                            ("revision 1 superseding something", dict(supersedes="L:C1.M1#1")),
                            ("revision 0", dict(revision=0)), ("revision True", dict(revision=True)),
                            ("a malformed supersedes", dict(revision=2, supersedes="C1.M1#1"))):
        check(f"revision refused: {label}", refused(lambda options=options: finalize(linked("A"), AB, **options)))


def immutability_checks():
    selection = linked("A", rationale="r")
    before = json.dumps(AB.candidate_set)
    result = finalize(selection, AB)
    selection["evidence_ids"].append("ev:r:1")
    check("the result does not alias the proposal, and the CandidateSet is left untouched",
          result.decision["evidence_ids"] == [] and json.dumps(AB.candidate_set) == before)
    result.link["entity_types"].append("individual")
    check("the result does not alias the candidate's entity types",
          next(c for c in AB.candidate_set["candidates"] if c["uri"] == EX + "A")["entity_types"] == ["class"])
    check("LinkSelectionResult is read-only (frozen)",
          isinstance(result, LinkSelectionResult) and _raises(lambda: setattr(result, "link", None)))


def isolation_checks():
    code = ("import sys, text2shacl.understanding.linking.decision; print(sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai', 'torch') "
            "or m.startswith(('text2shacl.workflows', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit', 'text2shacl.workflows.full.workflow', "
            "'text2shacl.workflows.state'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("imports no LangGraph, agent, system, state, LLM client or inference module",
          done.returncode == 0 and done.stdout.strip() == "[]")

    text2shacl_root = os.path.join(REPO, "src", "text2shacl")
    users = []
    for root, _, files in os.walk(os.path.join(REPO, "src", "text2shacl")):
        for name in files:
            if name.endswith((".py", ".json")) and not semantic_core_file(os.path.join(root, name), text2shacl_root):
                with open(os.path.join(root, name), encoding="utf-8") as handle:
                    # The 4A module (text2shacl.understanding.linking.decision), not the ontology_linker agent's name.
                    if re.search(r"text2shacl\.ontology_linker(?!\w)", (text := handle.read())) or references_module(text, "text2shacl.understanding.linking.decision"):
                        users.append(os.path.relpath(os.path.join(root, name), REPO))
    check(f"no module outside the semantic core uses the linker boundary directly ({users or 'none'})",
          not users)


def annotation_record(eid, subject=EX + "A"):
    # Additional evidence of any source: built by hand here, nothing of Ontology Context is imported.
    return {"evidence_id": eid, "kind": "ontology_annotation", "dedupe_key": None, "fact_key": None,
            "ontology_ref": "onto:1", "produced_by": {"component": "some_runtime", "request_id": None},
            "subject": subject, "predicate": "http://www.w3.org/2000/01/rdf-schema#label", "value": "A",
            "language": "en", "datatype": None}


def additional_evidence_checks():
    retrieval = combined(
        channel("semantic", cand("A", sig("semantic", 0.7, "a", "ev:r:1")), cand("B", sig("semantic", 0.6, "b", "ev:r:2")),
                evidence=[signal_record("ev:r:1", "semantic", "A", 0.7), signal_record("ev:r:2", "semantic", "B", 0.6)]))
    plain = finalize(linked("A", ["ev:r:1"]), retrieval)
    check("additional_evidence: without it, the historical result (an explicit () changes nothing)",
          finalize(linked("A", ["ev:r:1"]), retrieval, additional_evidence=()) == plain
          and plain.decision["evidence_ids"] == ["ev:r:1"])
    extra = annotation_record("ev:x:1")
    check("additional_evidence: a valid record may be cited next to the retrieval's",
          finalize(linked("A", ["ev:r:1", "ev:x:1"]), retrieval, additional_evidence=[extra])
          .decision["evidence_ids"] == ["ev:r:1", "ev:x:1"])
    check("additional_evidence: the same id without the record is dangling",
          refused(lambda: finalize(linked("A", ["ev:x:1"]), retrieval)))
    check("additional_evidence: an id naming a different record than the retrieval's is refused",
          refused(lambda: finalize(linked("A", ["ev:r:1"]), retrieval,
                                   additional_evidence=[annotation_record("ev:r:1")])))
    check("additional_evidence: the retrieval's own record repeated is no collision",
          finalize(linked("A", ["ev:r:1"]), retrieval,
                   additional_evidence=[signal_record("ev:r:1", "semantic", "A", 0.7)]).decision["evidence_ids"]
          == ["ev:r:1"])
    check("additional_evidence: an invalid record is refused",
          refused(lambda: finalize(linked("A"), retrieval, additional_evidence=[{**extra, "kind": "guess"}])))
    check("additional_evidence: the URI and mention rules apply to it (a signal about B cannot support A)",
          refused(lambda: finalize(linked("A", ["ev:x:2"]), retrieval,
                                   additional_evidence=[signal_record("ev:x:2", "semantic", "B", 0.6)]))
          and refused(lambda: finalize(linked("A", ["ev:x:3"]), retrieval, additional_evidence=[
              signal_record("ev:x:3", "semantic", "A", 0.6, mention_id="C1.M2")])))
    check("additional_evidence: 4A names no source — no context_evidence argument, no Ontology Context import",
          "context_evidence" not in finalize_link_selection.__code__.co_varnames
          and "additional_evidence" in finalize_link_selection.__code__.co_varnames
          and "ontology_context" not in open(os.path.join(REPO, "src", "text2shacl", "understanding/linking/decision.py"),
                                             encoding="utf-8").read())


def _raises(function):
    try:
        function()
    except Exception as exc:  # the caller checks which
        return exc
    return None


if __name__ == "__main__":
    sys.exit(main())
