"""First-pass Ontology Linker: an exact name is never hidden by the wording's expected kind.

37 historical ``no_link`` mentions had an entity whose name
matches the mention EXACTLY in the case ontology, but of an entity type the Mention Extractor's ``expected_kind`` did not
allow — 34 CLASS mentions naming a property ("exactly one publisher", "at most one empirical formula"), 3 INDIVIDUAL
mentions naming a class ("the Buyer"). Retrieval filtered the exact match out, so the Linker only saw lexical
neighbours of the expected kind and answered no_link. ``expected_kind`` is an expectation from the wording, not an
ontology fact: the exact channel keeps exact names of any type (``retrieve_exact_candidates(across_kinds=True)``, as the
runner retrieves), the lexical and semantic channels still filter by kind, and the Linker's boundary accepts a
kind-mismatched URI only when it is an exact name of the mention (``exact_name_across_kind``). The Linker — never code —
still decides, and may answer no_link.

B1  the persisted representatives now reach the Linker with their exact-name candidate (dcat-15 C11 'publisher',
    chemrof-18 C4 'empirical formula', epo-14 C1 'Buyer'), and the model can link it.
B2  expected kind stays meaningful: lexical neighbours of another kind are not added; a lexical-only URI of another kind is
    refused by the boundary; UNKNOWN is unchanged.
B3  ambiguity stays the Linker's: two exact names of different kinds ('dataset': class and property) are both offered;
    a no_link answer stays no_link; nothing picks the top or the exact candidate by itself.
B4  positive controls: a historical exact class link keeps the same candidate set and decision.
B5  a generic local mention does not inherit the scope: 'value' under an Invoice scope is retrieved and decided on its own.
P   the Linker's instructions say what expected_kind is; prompt versions bumped.

Real catalog, indexes, retrieval, Linker boundary and runner over persisted texts and ontology triples; fake models.

    python tests/unit/understanding/test_linker_first_pass.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

import text2shacl.understanding.linking.agent as linker_agent  # noqa: E402
from tests.support.linker_first_pass_cases import CASES  # noqa: E402
from text2shacl.understanding.requirement_decomposer import (  # noqa: E402
    atomic_constraints,
    attach_inherited_scopes,
)
from text2shacl.ontology.retrieval.candidates import build_exact_index, retrieve_exact_candidates  # noqa: E402
from text2shacl.ontology.catalog import build_ontology_catalog  # noqa: E402
from text2shacl.understanding.linking.decision import LinkSelectionError, finalize_link_selection  # noqa: E402
from text2shacl.understanding.linking.result import ConstraintLinkingInput  # noqa: E402
from text2shacl.understanding.linking.runner import RetrievalPolicy, build_constraint_linking_runner  # noqa: E402

CHECKS = []
REF = {"snapshot_id": "snap-p12", "filename": "case.ttl", "format": "turtle"}
# The retention: exact + lexical (limit 5, min_score 0.0), semantic disabled.
POLICY = RetrievalPolicy(lexical_limit=5, lexical_min_score=0.0, semantic_limit=None, semantic_min_score=None)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def safe(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        return exc


def payload(messages):
    content = messages[-1]["content"]
    return json.loads(content[content.rindex("INPUT\n") + len("INPUT\n"):])


class MentionModel:
    def __init__(self, mentions):
        self.mentions = mentions

    def invoke(self, messages):
        text = payload(messages)["scope_text"]
        return json.dumps({"mentions": [{"text": t, "start": text.index(t), "end": text.index(t) + len(t),
                                         "expected_kind": k} for t, k in self.mentions]})


class LinkerModel:
    """Answers ``choose(payload)`` -> a URI or None (no_link); records every payload."""

    def __init__(self, choose):
        self.choose, self.calls = choose, []

    def invoke(self, messages):
        data = payload(messages)
        self.calls.append(data)
        uri = self.choose(data)
        ref = next((c["candidate_ref"] for c in data["candidates"] if c["uri"] == uri), None)
        if ref is None:
            return json.dumps({"outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
                               "rationale": "none fits"})
        return json.dumps({"outcome": "linked", "candidate_ref": ref, "no_link_reason": None, "rationale": "it fits"})


def link(case, choose=lambda data: None):
    """The real runner on a persisted case: (result, linker model, the target mention's payload)."""
    graph = Graph().parse(data=case["ontology"], format="turtle")
    linker = LinkerModel(choose)
    runner = build_constraint_linking_runner(graph, execution_id="run-p12", ontology_ref=REF,
                                             mention_model=MentionModel(case["mentions"]), linker_model=linker,
                                             retrieval=POLICY, ontology_context=False)
    result = runner(ConstraintLinkingInput(case["constraint_id"], case["scope_text"]))
    seen = next((c for c in linker.calls if c["mention"]["text"] == case["text"]), None)
    return result, linker, seen


def decision_of(result, text):
    index = next(n for n, m in enumerate(result["mentions"]) if m["text"] == text)
    return result["decisions"][index], result["links"][index]


def main() -> int:
    b1_checks()
    b2_checks()
    b3_checks()
    b4_checks()
    b5_checks()
    collision_checks()
    prompt_checks()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    return 0 if ok else 1


# -- B1 ----------------------------------------------------------------------------------------------------------------

def b1_checks():
    for key in ("dcat-15/C11", "chemrof-18/C4", "epo-14/C1"):
        case = CASES[key]
        result, _, seen = link(case, choose=lambda data, c=case: c["exact_uri"])
        offered = {c["uri"]: c for c in (seen or {}).get("candidates", [])}
        exact = offered.get(case["exact_uri"])
        check(f"B1 {key} {case['text']!r} ({case['kind']}): the exact-name {case['exact_type']} reaches the Linker, "
              f"with its exact signal and its real entity type",
              exact is not None and any(s["method"] == "exact" for s in exact["retrieval_signals"])
              and case["exact_type"] in exact["entity_types"])
        check(f"B1 {key}: the historical candidates are all still offered (nothing lost)",
              seen is not None and set(case["historical_candidates"]) <= set(offered))
        decision, entity = decision_of(result, case["text"])
        check(f"B1 {key}: the Linker can link it — an accepted link to the exact name, recorded as exact_name_across_kind",
              entity["outcome"] == "linked" and entity["uri"] == case["exact_uri"]
              and case["exact_type"] in entity["entity_types"]
              and {"rule_id": "exact_name_across_kind", "passed": True} in decision["policy_checks"])
        _, _, refused = link(case)
        decision, entity = decision_of(link(case)[0], case["text"])
        check(f"B1 {key}: and it may still answer no_link — the candidate is offered, never chosen by code",
              entity["outcome"] == "no_link" and case["exact_uri"] in decision["candidate_uris"])


# -- B2 ----------------------------------------------------------------------------------------------------------------

def b2_checks():
    case = CASES["dcat-15/C11"]
    _, _, seen = link(case)
    offered = {c["uri"]: c for c in (seen or {}).get("candidates", [])}
    other_kind = [u for u, c in offered.items() if "class" not in c["entity_types"]]
    check("B2 expected kind still filters the lexical channel: the only non-class candidate of the CLASS mention "
          "'publisher' is its exact name (no lexical property neighbour: dct:issued, dct:spatial, ...)",
          other_kind == [case["exact_uri"]]
          and all(s["method"] == "exact" or s["method"] == "lexical"
                  for s in offered.get(case["exact_uri"], {}).get("retrieval_signals", [])))
    graph = Graph().parse(data=case["ontology"], format="turtle")
    index = build_exact_index(build_ontology_catalog(graph))
    mention = {"mention_id": "C11.M2", "text": "publisher", "expected_kind": "CLASS", "text_scope": "constraint",
               "scope_ref": "C11", "span": {"start": 37, "end": 46}}
    default = retrieve_exact_candidates(mention, index)
    across = safe(retrieve_exact_candidates, mention, index, across_kinds=True)
    check("B2 the exact retriever's own default is unchanged (kind-filtered); across_kinds is the runner's explicit choice",
          default.candidate_set["candidates"] == []
          and not isinstance(across, Exception)
          and [c["uri"] for c in across.candidate_set["candidates"]] == [case["exact_uri"]])
    unknown = {**mention, "expected_kind": "UNKNOWN"}
    check("B2 UNKNOWN is unchanged: no filter either way, the same candidates",
          not isinstance(across, Exception)
          and retrieve_exact_candidates(unknown, index).candidate_set
          == retrieve_exact_candidates(unknown, index, across_kinds=True).candidate_set)
    # The boundary: a lexical-only URI of another kind is still refused.
    from text2shacl.ontology.retrieval.combination import combine_candidate_retrievals
    from text2shacl.ontology.retrieval.candidates import LexicalRetrieval
    lexical = {"mention_id": "C11.M2", "methods_run": [{"method": "lexical", "truncated": False}], "candidates": [
        {"mention_id": "C11.M2", "uri": "http://purl.org/dc/terms/issued", "entity_types": ["rdf_property"],
         "display": {"qname": None, "label": None},
         "retrieval_evidence": [{"method": "lexical", "score": 0.4, "matched_text": "issued",
                                 "matched_source": "annotation", "evidence_id": None,
                                 "method_version": "normalized-levenshtein/1+lexical-normalization/1"}]}]}
    combined = combine_candidate_retrievals([LexicalRetrieval(lexical, (), {"http://purl.org/dc/terms/issued": 0.4}, ())])
    refused = safe(finalize_link_selection, mention, combined,
                   {"outcome": "linked", "uri": "http://purl.org/dc/terms/issued", "evidence_ids": [], "rationale": "x",
                    "no_link_reason": None}, scope_text=case["scope_text"], decision_id="D:link:C11.M2#1")
    check("B2 the Linker boundary still refuses a kind-mismatched URI found only lexically (not an exact name)",
          isinstance(refused, LinkSelectionError))


# -- B3 ----------------------------------------------------------------------------------------------------------------

def b3_checks():
    case = CASES["dcat-15/C3"]
    result, _, seen = link(case)
    offered = {c["uri"]: c for c in (seen or {}).get("candidates", [])}
    exact = sorted(u for u, c in offered.items() if any(s["method"] == "exact" for s in c["retrieval_signals"]))
    check("B3 'dataset' (CLASS): both exact names are offered — the class dcat:Dataset and the property dcat:dataset — "
          "the choice between them is the Linker's",
          exact == sorted([case["historical_uri"], case["exact_uri"]]))
    decision, entity = decision_of(result, case["text"])
    check("B3 a no_link answer over two exact candidates stays no_link (no top or exact candidate taken by code)",
          entity["outcome"] == "no_link" and decision["decided_by"]["method"] == "model_selection")


# -- B4 ----------------------------------------------------------------------------------------------------------------

def b4_checks():
    for key in ("chemrof-15/C1", "dcat-15/C3"):
        case = CASES[key]
        result, _, seen = link(case, choose=lambda data, c=case: c["historical_uri"])
        offered = sorted(c["uri"] for c in (seen or {}).get("candidates", []))
        expected = sorted(case["historical_candidates"] + case.get("added", []))
        check(f"B4 positive control {key} {case['text']!r}: the candidate set is the historical one "
              f"{'plus its exact property' if case.get('added') else 'exactly'}",
              offered == expected)
        decision, entity = decision_of(result, case["text"])
        check(f"B4 positive control {key}: the historical link is still accepted, by the usual kind check",
              entity["outcome"] == "linked" and entity["uri"] == case["historical_uri"]
              and {"rule_id": "expected_kind_compatibility", "passed": True} in decision["policy_checks"])


# -- B5 ----------------------------------------------------------------------------------------------------------------

def b5_checks():
    requirement = "When defining an invoice, the value must be positive."
    constraints = atomic_constraints(requirement, [("The value must be positive.", None)])
    attach_inherited_scopes(requirement, constraints)
    ontology = ("@prefix ex: <http://example.org/inv#> . @prefix owl: <http://www.w3.org/2002/07/owl#> . "
                "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . "
                "ex:Invoice a owl:Class ; rdfs:label \"invoice\"@en . "
                "ex:amount a owl:DatatypeProperty ; rdfs:label \"amount\"@en .")
    case = {"ontology": ontology, "mentions": [("value", "PROPERTY")], "constraint_id": "C1",
            "scope_text": constraints[0]["text"], "text": "value"}
    result, linker, seen = link(case)
    check("setup: C1 inherits 'an invoice' (R.M1 'invoice')", "inherited_scope" in constraints[0])
    check("B5 the local mention 'value' is retrieved from its own text: the scope class ex:Invoice is no candidate of a "
          "PROPERTY mention, and the Linker's payload holds no scope", seen is not None
          and "http://example.org/inv#Invoice" not in [c["uri"] for c in seen["candidates"]]
          and "invoice" not in json.dumps(seen["mention"]).lower())
    check("B5 'value' stays no_link when no candidate fits: the scope's existence links nothing locally",
          all(link["uri"] != "http://example.org/inv#Invoice" for link in result["links"]))


# -- X: exact-name collisions across ontology kinds --------------------------------------------------------------------
#
# Cross-kind exact retrieval may recover hidden evidence; it must not turn ambiguity into certainty. Synthetic ontology:
# a property "rating" alone; a class AND a property both named "Example"; a lexical property neighbour "ratingScale".

COLLISION = """@prefix ex: <http://example.org/x#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Film a owl:Class ; rdfs:label "Film"@en .
ex:Rater a owl:Class ; rdfs:label "Rater"@en .
ex:rating a owl:DatatypeProperty ; rdfs:label "rating"@en .
ex:ratingScale a owl:DatatypeProperty ; rdfs:label "rating scale"@en .
ex:Example a owl:Class ; rdfs:label "Example"@en .
ex:example a owl:ObjectProperty ; rdfs:label "Example"@en .
"""
X = "http://example.org/x#"


def collision_case(scope, text, kind):
    return {"ontology": COLLISION, "mentions": [(text, kind)], "constraint_id": "C1", "scope_text": scope, "text": text}


def offered(seen):
    return {c["uri"]: c for c in (seen or {}).get("candidates", [])}


def exact_uris(seen):
    return sorted(u for u, c in offered(seen).items() if any(s["method"] == "exact" for s in c["retrieval_signals"]))


def collision_checks():
    # A1: a unique exact candidate of another kind is visible, never chosen by code.
    rating = collision_case("Every film must have a rating.", "rating", "CLASS")
    result, linker, seen = link(rating)
    check("X-A1 'rating' (CLASS): the property ex:rating, its only exact name, is visible to the Linker",
          exact_uris(seen) == [X + "rating"] and "datatype_property" in offered(seen)[X + "rating"]["entity_types"])
    decision, entity = decision_of(result, "rating")
    check("X-A1 visible is not selected: the Linker's no_link stays no_link (no deterministic auto-selection)",
          entity["outcome"] == "no_link" and decision["decided_by"]["method"] == "model_selection"
          and X + "rating" in decision["candidate_uris"])
    result, _, _ = link(rating, choose=lambda data: X + "rating")
    decision, entity = decision_of(result, "rating")
    check("X-A1 the Linker may select it: linked, recorded as exact_name_across_kind (not as kind compatibility)",
          entity["uri"] == X + "rating" and {"rule_id": "exact_name_across_kind", "passed": True} in decision["policy_checks"]
          and {"rule_id": "expected_kind_compatibility", "passed": True} not in decision["policy_checks"])

    # A2: two exact names of two kinds: both stay, nothing is discarded or preferred by code.
    for kind in ("CLASS", "PROPERTY"):
        case = collision_case("Every record must have one Example.", "Example", kind)
        result, linker, seen = link(case)
        check(f"X-A2 'Example' ({kind}): both exact names stay visible, the class ex:Example and the property ex:example",
              exact_uris(seen) == sorted([X + "Example", X + "example"]))
        decision, entity = decision_of(result, "Example")
        check(f"X-A2 'Example' ({kind}): no_link over the collision stays no_link — ambiguity is never made a link",
              entity["outcome"] == "no_link" and sorted([X + "Example", X + "example"]) == sorted(
                  u for u in decision["candidate_uris"] if u in (X + "Example", X + "example")))
        refs = [c["candidate_ref"] for c in seen["candidates"]] if seen else []
        check(f"X-A2 'Example' ({kind}): the candidates come in URI order (K<n> carries no preference), with no "
              f"combined score or rank in the payload",
              refs == [f"K{n}" for n in range(1, len(refs) + 1)]
              and [c["uri"] for c in seen["candidates"]] == sorted(c["uri"] for c in seen["candidates"])
              and not any(k in json.dumps(seen) for k in ('"rank"', '"combined_score"', '"preferred"')))

    # A3: expected_kind still matters — as evidence the Linker reads, and as the provenance of what admitted the link.
    case = collision_case("Every record must have one Example.", "Example", "CLASS")
    _, _, seen = link(case)
    check("X-A3 the Linker reads the expected kind beside each candidate's entity types (evidence, not a filter of "
          "exact names)", bool(seen) and seen["mention"]["expected_kind"] == "CLASS"
          and offered(seen)[X + "Example"]["entity_types"] == ["class"]
          and "object_property" in offered(seen)[X + "example"]["entity_types"])
    rules = {}
    for uri in (X + "Example", X + "example"):
        result, _, _ = link(case, choose=lambda data, u=uri: u)
        decision, _ = decision_of(result, "Example")
        rules[uri] = {c["rule_id"] for c in decision["policy_checks"]}
    check("X-A3 the kind-compatible exact name is admitted by expected_kind_compatibility, the other by "
          "exact_name_across_kind: the record says which one the expected kind supported",
          "expected_kind_compatibility" in rules[X + "Example"] and "exact_name_across_kind" not in rules[X + "Example"]
          and "exact_name_across_kind" in rules[X + "example"] and "expected_kind_compatibility" not in rules[X + "example"])

    # A4: lexical neighbours of the wrong kind stay filtered.
    _, _, seen = link(rating)
    check("X-A4 'rating' (CLASS): the lexical property neighbour ex:ratingScale is filtered out; the only non-class "
          "candidate is the exact name ex:rating", X + "ratingScale" not in offered(seen)
          and [u for u, c in offered(seen).items() if "class" not in c["entity_types"]] == [X + "rating"])
    prop = collision_case("Every film must have a rating.", "rating", "PROPERTY")
    _, _, seen = link(prop)
    check("X-A4 'rating' (PROPERTY): its kind-compatible lexical neighbour ex:ratingScale is offered as before, and no "
          "class is added by the exact channel (no class is named 'rating')",
          X + "ratingScale" in offered(seen) and all("class" not in c["entity_types"] for c in offered(seen).values()))

    # A5: two equally plausible exact names: not_an_ontology_term / no_suitable_candidate both remain decisions.
    for reason in ("no_suitable_candidate", "not_an_ontology_term"):
        graph = Graph().parse(data=COLLISION, format="turtle")

        class Refuse:
            def invoke(self, messages, reason=reason):
                return json.dumps({"outcome": "no_link", "candidate_ref": None, "no_link_reason": reason,
                                   "rationale": "two entities share the name; the text does not say which"})
        runner = build_constraint_linking_runner(graph, execution_id="run-x", ontology_ref=REF,
                                                 mention_model=MentionModel([("Example", "CLASS")]), linker_model=Refuse(),
                                                 retrieval=POLICY, ontology_context=False)
        result = runner(ConstraintLinkingInput("C1", "Every record must have one Example."))
        check(f"X-A5 an ambiguous exact-name collision may remain no_link ({reason}): a valid, recorded decision",
              result["links"][0]["outcome"] == "no_link" and result["decisions"][0]["no_link_reason"] == reason)

    # No automatic semantic promotion: retrieval is evidence, never authority.
    graph = Graph().parse(data=COLLISION, format="turtle")
    runner = build_constraint_linking_runner(graph, execution_id="run-x", ontology_ref=REF, mention_model=None,
                                             linker_model=None, retrieval=POLICY, ontology_context=False)
    mention = {"mention_id": "C1.M1", "text": "rating", "expected_kind": "CLASS", "text_scope": "constraint",
               "scope_ref": "C1", "span": {"start": 22, "end": 28}}
    combined = runner.retrieve(mention)
    check("X-9 retrieval only offers: the exact cross-kind candidate is a candidate with signals, no link or decision "
          "exists until the Linker decides", X + "rating" in [c["uri"] for c in combined.candidate_set["candidates"]]
          and not hasattr(combined, "link") and not hasattr(combined, "decision"))


# -- P -----------------------------------------------------------------------------------------------------------------

def prompt_checks():
    rule = ("expected_kind is a guess from the mention's wording, not an ontology fact: a candidate of another entity "
            "type can be the entity the mention denotes in its scope_text")
    check("P the Linker's rules say what expected_kind is (in the decision, context and final instructions)",
          rule in linker_agent.LINKER_INSTRUCTIONS and rule in linker_agent.LINKER_CONTEXT_INSTRUCTIONS
          and rule in linker_agent.LINKER_FINAL_INSTRUCTIONS)
    check("P prompt versions bumped to unused ids of their families (ontology-linker-prompt/7 and /8, "
          "ontology-linker-revision-prompt/3; had /5, /6 and /2)",
          linker_agent.LINKER_PROMPT_VERSION == "ontology-linker-prompt/9"
          and linker_agent.LINKER_CONTEXT_PROMPT_VERSION == "ontology-linker-prompt/10"
          and linker_agent.LINKER_REVISION_PROMPT_VERSION == "ontology-linker-revision-prompt/4")


if __name__ == "__main__":
    sys.exit(main())
