"""Correct admitted Direct implementations without changing their decided meaning."""
from tests.support.paths import ROOT as TEST_ROOT

from tests.support.architecture_contracts import SEMANTIC_ROOT_MODULES
import ast

import copy
import hashlib
import json
import re
import logging
import os
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from langchain_core.messages import AIMessage  # noqa: E402
from rdflib import SH, Graph, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402

import text2shacl.generation.corrector as corrector_module  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.workflows import Agent, GenerationRequest  # noqa: E402
from text2shacl.generation.critic.agent import ConstraintCriticAgent  # noqa: E402
from text2shacl.generation.validation.validator import ConstraintValidatorAgent  # noqa: E402
from text2shacl.generation.corrector import CorrectorAgent  # noqa: E402
from text2shacl.generation.direct_sparql.synthesizer import DirectSparqlSynthesizerAgent  # noqa: E402
from text2shacl.generation.corrector import CORRECTOR_PROMPT_FILE, CORRECTOR_PROMPT_VERSION  # noqa: E402
from text2shacl.generation.critic.validation import (  # noqa: E402
    correction_eligibility,
    is_approved,
    reevaluate_critique,
)
from text2shacl.generation.sparql.compiler import artifact_query  # noqa: E402
from text2shacl.workflows.state import VALUE_DATATYPE_IRIS  # noqa: E402
from text2shacl.ontology import parse_ontology_graph  # noqa: E402
from tests.support.pipeline_fixtures import upstream  # noqa: E402

logging.getLogger("rdflib").setLevel(logging.ERROR)
CHECKS = []
EX = "http://example.org/lib#"
XSD = "http://www.w3.org/2001/XMLSchema#"
NS = "http://example.org/shapes/"
INT = f"<{XSD}integer>"
REGISTRY = default_constraint_registry()
TEXT = "Every Book must have more than one author whose age is over 18; younger authors are allowed."
DOMAIN = "DOMAIN-CONTEXT-MARKER"
ONTOLOGY = """@prefix ex: <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:Book a owl:Class .
ex:Person a owl:Class .
ex:author a owl:ObjectProperty ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:age a owl:DatatypeProperty ; rdfs:domain ex:Person ; rdfs:range xsd:integer .
ex:pages a owl:DatatypeProperty ; rdfs:domain ex:Book ; rdfs:range xsd:integer .
"""
GRAPH = parse_ontology_graph(ONTOLOGY, "ontology.ttl")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class ScriptedModel:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))


TYPES = {"Book": ("CLASS", ["class"]), "author": ("PROPERTY", ["object_property"]),
         "age": ("PROPERTY", ["datatype_property"]), "pages": ("PROPERTY", ["datatype_property"])}


def base_state(names, text):
    """The upstream records as the pipeline writes them (``pipeline_fixtures``): each name linked where the text
    names it, the first linked class the target."""
    request = GenerationRequest(constraint=text, ontology=ONTOLOGY, constraint_number="R7", domain_context=DOMAIN,
                                options={"generation": {"shape_namespace": NS}})
    terms = [(re.search(rf"\b{name}\b", text).group(0), TYPES[name][0], EX + name, TYPES[name][1]) for name in names]
    return {"request": request,
            "constraints": [{"constraint_id": "C1", "source_requirement": text, "text": text,
                             "logical_operator": None}],
            "ontology_graph": GRAPH, **upstream(text, terms, graph=GRAPH, request=request)}


def validate(state):
    return {**state, **ConstraintValidatorAgent()(state)}


def correct(state, *replies):
    model = ScriptedModel(*replies)
    return CorrectorAgent(model)(state), model


def payload(model, call=0):
    return model.calls[call][1].content.split("\n", 1)[1]


def corrected(query, used, cases, issues=(), facts=(), assumptions=(), summary="fixed the comparison"):
    return {"status": "CORRECTED", "constraint_id": "C1", "select_query": query, "used_iris": list(used),
            "supporting_fact_ids": list(facts), "assumptions": list(assumptions),
            "addressed_issue_codes": list(issues), "addressed_case_ids": list(cases), "change_summary": summary}


# -- scalar comparison helpers -----------------------------

PAGES_TEXT = "Every Book must have pages: at least 1 page."


def pages_meaning():
    """The decided meaning pages >= 1: a specific Semantic IR (with an oracle)."""
    expression = {"kind": "COMPARISON", "path": {"steps": [{"property_iri": EX + "pages", "inverse": False,
                                                            "mention_id": "C1.M2", "supporting_fact_ids": []}]},
                  "operator": ">=", "right_literal": {"lexical_form": "1", "datatype": "INTEGER"},
                  "mention_ids": [], "supporting_fact_ids": []}
    return {"constraint_id": "C1", "expression": expression,
            "focus": {"entity_iri": EX + "Book", "mention_id": "C1.M1", "supporting_fact_ids": [],
                      "target_kind": "CLASS", "origin": "EXPLICIT_MENTION"},
            "provenance": {"entity_iris": [EX + "Book", EX + "pages"], "mention_ids": ["C1.M1", "C1.M2"],
                           "fact_ids": []}}




def pages_query(bound):
    return (f"SELECT DISTINCT $this WHERE {{ $this <{EX}pages> ?v . "
            f'FILTER(!(isNumeric(?v) && ?v >= "{bound}"^^{INT})) }}')


def strict_pages_query():
    """Wrong for pages >= 1, while keeping its written literal for strict preflight."""
    return pages_query(1).replace("?v >=", "?v >")


def wrong_pages_query():
    """Wrong for pages >= 1 (the comparison reversed) with only the written literal. Until this fixture was the
    pages query with bound 0: a 0 nobody wrote, accepted then because the preflight exempted every constant <= 1. Since
     magnitude authorizes nothing, so the invented 0 is refused before validation; this
    fixture keeps the test's purpose — a correction that passes preflight and fails the oracle — with a real literal."""
    return pages_query(1).replace("?v >=", "?v <=")


PAGE_IRIS = [EX + "pages", f"{XSD}integer"]


# -- FROM_REQUIREMENT: qualified count requirement, universal query ------------------------------------------

def binding(role, *steps):
    return {"role": role, "path": [{"property_iri": EX + s, "inverse": False} for s in steps], "meaning": role}


INTERPRETATION = {"semantic_summary": "A Book conforms when more than one of its authors is older than 18.",
                  "target_iri": EX + "Book",
                  "path_bindings": [binding("author", "author"), binding("author_age", "author", "age")],
                  "quantification": [{"role": "author_age", "kind": "AT_LEAST_N", "n": 2, "detail": None}],
                  "existence_conditions": [{"role": "author_age", "requirement": "MUST_EXIST", "detail": None}],
                  "equality_semantics": {"kind": "IDENTITY_NOT_APPLICABLE", "detail": None},
                  "vacuity_semantics": {"kind": "NO_VALUE_VIOLATES", "detail": None}, "implementation_notes": []}
EXISTS_QUERY = (f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . ?a <{EX}age> ?g . "
                f'FILTER(isNumeric(?g) && ?g > "18"^^{INT}) $this <{EX}author> ?b . ?b <{EX}age> ?h . '
                f'FILTER(isNumeric(?h) && ?h > "18"^^{INT}) FILTER(?a != ?b) }} }}')
UNIVERSAL_QUERY = (f"SELECT DISTINCT $this WHERE {{ $this <{EX}author> ?a . ?a <{EX}age> ?g . "
                   f'FILTER(!(isNumeric(?g) && ?g > "18"^^{INT})) }}')
# Still wrong after "correction": only one adult suffices, and minors are forbidden too.
STILL_WRONG = (f"SELECT DISTINCT $this WHERE {{ {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . ?a <{EX}age> ?g . "
               f'FILTER(?g > "18"^^{INT}) }} }} UNION {{ $this <{EX}author> ?b . ?b <{EX}age> ?h . '
               f'FILTER(?h <= "18"^^{INT}) }} }}')
AGE_IRIS = [EX + "author", EX + "age", f"{XSD}integer"]


def lit(lexical):
    return {"literal": {"lexical_form": lexical, "datatype_iri": XSD + "integer", "language": None}}


def authors(*ages):
    triples = []
    for n, age in enumerate(ages, 1):
        triples += [{"subject": "focus", "predicate_iri": EX + "author", "object": {"node": f"a{n}"}},
                    {"subject": f"a{n}", "predicate_iri": EX + "age", "object": lit(str(age))}]
    return triples


def case(case_id, expected, roles, triples, quote="more than one author whose age is over 18"):
    return {"case_id": case_id, "description": case_id.replace("_", " "), "expected": expected, "roles": roles,
            "triples": triples, "axes": ["QUANTIFICATION"],
            "citations": {"requirement_quotes": [quote], "fact_ids": []}}


CASES = {"status": "CASES", "constraint_id": "C1", "coverage": ["ABSENCE", "SATISFYING", "VIOLATING", "DISCRIMINATING"],
         "cases": [case("no_authors", "SHOULD_VIOLATE", ["ABSENCE"], []),
                   case("adults", "SHOULD_CONFORM", ["SATISFYING"], authors(20, 30)),
                   case("one_adult", "SHOULD_VIOLATE", ["VIOLATING"], authors(20)),
                   case("adults_and_minor", "SHOULD_CONFORM", ["DISCRIMINATING", "MIXED"], authors(20, 30, 10),
                        quote="younger authors are allowed"),
                   # Exactly 18 is no second qualifying witness beside the one adult.
                   case("exactly_18", "SHOULD_VIOLATE", ["BOUNDARY"], authors(20, 18))]}


def axis(name, verdict="MATCH", quote="more than one author whose age is over 18", detail=None):
    return {"axis": name, "verdict": verdict, "requirement_quotes": [quote] if verdict in ("MATCH", "MISMATCH") else [],
            "fact_ids": [], "detail": detail}


AXES = ("TARGET", "PATHS", "VALUES", "DIRECTION", "QUANTIFICATION", "EXISTENCE", "VACUITY", "EQUALITY", "NEGATION",
        "LOGICAL_SCOPE", "ADDED_CONDITIONS", "CONDITION_COVERAGE")
# The decided meaning a DIRECT_SYNTHESIS_REQUIRED grounding carries: the focus and a COMPLEX_CONDITION.
DECIDED = {"constraint_id": "C1",
           "focus": {"entity_iri": EX + "Book", "mention_id": "C1.M1", "supporting_fact_ids": [],
                     "target_kind": "CLASS", "origin": "EXPLICIT_MENTION"},
           "expression": {"kind": "COMPLEX_CONDITION",
                          "condition_text": "More than one (at least two distinct) authors of the book have an age over 18; younger authors "
                                            "are allowed.",
                          "mentioned_entities": [], "mentioned_properties": [EX + "author", EX + "age"],
                          "values": [{"lexical_form": "18", "datatype": "INTEGER"}],
                          "mention_ids": ["C1.M2", "C1.M3"], "supporting_fact_ids": []},
           "provenance": {"entity_iris": [EX + "Book", EX + "age", EX + "author"],
                          "mention_ids": ["C1.M1", "C1.M2", "C1.M3"], "fact_ids": []}}


def review(**overrides):
    """The twelve axes: TARGET, LOGICAL_SCOPE and the others MATCH, EQUALITY and NEGATION NOT_APPLICABLE."""
    axes = {name: axis(name) for name in AXES}
    axes.update(TARGET=axis("TARGET", quote="Every Book"),
                EQUALITY=axis("EQUALITY", "NOT_APPLICABLE", detail="no equality"),
                NEGATION=axis("NEGATION", "NOT_APPLICABLE", detail="no negation"),
                LOGICAL_SCOPE=axis("LOGICAL_SCOPE", quote="younger authors are allowed"))
    axes.update(overrides)
    return {"status": "REVIEWED", "constraint_id": "C1", "axes": list(axes.values())}


def requirement_state(query, review_reply=None, interpretation=None):
    """Direct synthesis, validation and critique: the state the corrector reads, and the critic's models."""
    state = base_state(["Book", "author", "age"], TEXT)
    state.update(semantic_groundings=[{"constraint_id": "C1", "status": "DIRECT_SYNTHESIS_REQUIRED",
                                       "semantic_constraint": DECIDED, "registry_classification": None,
                                       "retrieval_request": None,
                                       "reason": {"reason_code": "unsupported_semantics", "detail": None,
                                                  "feature": "QUALIFIED_VALUE_COUNT",
                                                  "phrase": "more than one author whose age is over 18"}}],
                 constraint_plans=[{"constraint_id": "C1", "status": "SKIPPED", "plan": None,
                                    "skip_reason": "direct_synthesis_required"}])
    reply = {"status": "GENERATED", "constraint_id": "C1", "select_query": query,
             "interpretation": interpretation or INTERPRETATION, "used_iris": AGE_IRIS, "supporting_fact_ids": [],
             "assumptions": []}
    state.update(DirectSparqlSynthesizerAgent(ScriptedModel(reply))(state))
    state = validate(state)
    case_model, review_model = ScriptedModel(CASES), ScriptedModel(review_reply or review())
    state.update(ConstraintCriticAgent(case_model, review_model)(state))
    return state, case_model, review_model


# -- a COMPLEX_CONDITION artifact the validator rejects for the decided meaning's terms ----------------------

AUTHOR_ONLY = f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{EX}author> ?a . }} }}"
AUTHOR_ONLY_INTERPRETATION = {**INTERPRETATION, "semantic_summary": "A Book conforms when it has an author.",
                              "path_bindings": [binding("author", "author")],
                              "quantification": [{"role": "author", "kind": "EXISTS", "n": None, "detail": None}],
                              "existence_conditions": [{"role": "author", "requirement": "MUST_EXIST",
                                                        "detail": None}]}
# The qualified count, plus a test on ex:pages: a term the text links (authorized) but the decided meaning does not
# involve.
WITH_PAGES = EXISTS_QUERY.replace(f"?a <{EX}age> ?g .", f"?a <{EX}age> ?g . $this <{EX}pages> ?p .")
PAGES_TEXT_TOO = TEXT + " Its pages do not matter."


def terms_state(query, used, interpretation, names=("Book", "author", "age"), text=TEXT):
    """A COMPLEX_CONDITION directly synthesized as ``query``, validated (INVALID for its terms) and critiqued
    (NOT_APPLICABLE: nothing to critique)."""
    state = base_state(list(names), text)
    state.update(semantic_groundings=[{"constraint_id": "C1", "status": "DIRECT_SYNTHESIS_REQUIRED",
                                       "semantic_constraint": DECIDED, "registry_classification": None,
                                       "retrieval_request": None,
                                       "reason": {"reason_code": "unsupported_semantics", "detail": None,
                                                  "feature": "QUALIFIED_VALUE_COUNT",
                                                  "phrase": "more than one author whose age is over 18"}}],
                 constraint_plans=[{"constraint_id": "C1", "status": "SKIPPED", "plan": None,
                                    "skip_reason": "direct_synthesis_required"}])
    reply = {"status": "GENERATED", "constraint_id": "C1", "select_query": query, "interpretation": interpretation,
             "used_iris": list(used), "supporting_fact_ids": [], "assumptions": []}
    state.update(DirectSparqlSynthesizerAgent(ScriptedModel(reply))(state))
    state = validate(state)
    state.update(ConstraintCriticAgent(ScriptedModel(), ScriptedModel())(state))
    return state


def decided_terms_checks():
    """COMPLEX_CONDITION + decided_terms_*: repairable once, then validated in full and critiqued against the same
    decided meaning."""
    def failures(state_):
        return {c["code"] for c in state_["constraint_validations"][0]["checks"] if c["status"] == "FAIL"}

    missing = terms_state(AUTHOR_ONLY, [EX + "author"], AUTHOR_ONLY_INTERPRETATION)
    foreign = terms_state(WITH_PAGES, AGE_IRIS + [EX + "pages"], INTERPRETATION, ("Book", "author", "age", "pages"),
                          PAGES_TEXT_TOO)
    check("1. a COMPLEX_CONDITION artifact leaving out ex:age: INVALID only for decided_terms_covered, never "
          "critiqued -> correctable once (FROM_REQUIREMENT, decided_terms_mismatch)",
          failures(missing) == {"decided_terms_covered"}
          and missing["constraint_critiques"][0]["status"] == "NOT_APPLICABLE"
          and correction_eligibility(missing["constraint_validations"][0], missing["constraint_critiques"][0])
          == ("FROM_REQUIREMENT", "decided_terms_mismatch"))
    check("2. one naming ex:pages, a linked (authorized) term outside the decided meaning: INVALID only for "
          "decided_terms_only -> correctable once",
          failures(foreign) == {"decided_terms_only"}
          and correction_eligibility(foreign["constraint_validations"][0], foreign["constraint_critiques"][0])
          == ("FROM_REQUIREMENT", "decided_terms_mismatch"))
    mixed = copy.deepcopy(missing)
    mixed["constraint_validations"][0]["checks"].append({"layer": "IRI_SAFETY", "code": "unauthorized_query_iri",
                                                         "status": "FAIL", "detail": "x"})
    check("... a term failure together with a safety failure stays non-correctable",
          correction_eligibility(mixed["constraint_validations"][0])
          == (None, "non_correctable_safety_or_origin_failure"))

    grounding_before = copy.deepcopy(missing["semantic_groundings"])
    fixed = {**corrected(EXISTS_QUERY, AGE_IRIS, [], ["decided_terms_covered"]), "interpretation": INTERPRETATION}
    update, model = correct(missing, fixed)
    sent, result = json.loads(payload(model)), update["constraint_corrections"][0]
    check("3. the corrector gets the decided meaning, the target, the validator's term issues and the expected, "
          "missing and foreign terms (no regression cases yet); it repairs the query and its interpretation",
          (result["status"], result["route"]) == ("CORRECTED", "FROM_REQUIREMENT")
          and sent["correction_kind"] == "DECIDED_TERMS" and sent["semantic_authority"] == "ADMITTED_DIRECT_CONTRACT"
          and sent["decided_terms"] == {"expected": [EX + "age", EX + "author"], "missing": [EX + "age"],
                                        "foreign": []}
          and sent["issue_codes"] == ["decided_terms_covered"] and sent["regression_cases"] == []
          and sent["claimed_interpretation"] == AUTHOR_ONLY_INTERPRETATION
          and sent["target"]["iri"] == EX + "Book" and result["interpretation"] == INTERPRETATION)
    after = validate({**missing, **update})
    revalidated = after["constraint_validations"][0]
    check("3. ... revalidated in full: decided_terms_covered and decided_terms_only run again and PASS; VALID, "
          "STRUCTURALLY_VERIFIED (not approved yet: the critic must judge it)",
          (revalidated["status"], revalidated["assurance"]) == ("VALID", "STRUCTURALLY_VERIFIED")
          and {c["code"]: c["status"] for c in revalidated["checks"]
               if c["code"].startswith("decided_terms")} == {"decided_terms_covered": "PASS",
                                                             "decided_terms_only": "PASS"}
          and not is_approved(revalidated, after["constraint_critiques"][0]))
    fixed_foreign = {**corrected(EXISTS_QUERY, AGE_IRIS, [], ["decided_terms_only"]), "interpretation": INTERPRETATION}
    after_foreign = validate({**foreign, **correct(foreign, fixed_foreign)[0]})
    check("3. ... the foreign term dropped: decided_terms_only PASS on revalidation",
          after_foreign["constraint_validations"][0]["status"] == "VALID")
    unfixed = {**corrected(AUTHOR_ONLY.replace("?a .", "?a . ?a <" + EX + "author> ?b ."), [EX + "author"], [],
                           ["decided_terms_covered"]), "interpretation": AUTHOR_ONLY_INTERPRETATION}
    update_unfixed, model_unfixed = correct(missing, unfixed, unfixed)
    check("4. a correction that does not repair the term is refused by the same term checks "
          "(decided_meaning_violation, twice): no corrected artifact, the artifact stays INVALID, not approved",
          update_unfixed["constraint_corrections"][0]["status"] == "FAILED"
          and update_unfixed["constraint_corrections"][0]["artifact"] is None
          and update_unfixed["constraint_corrections"][0]["trace"]["preflight_codes"]
          == ["decided_meaning_violation"] * 2
          and not is_approved(missing["constraint_validations"][0]))
    still_invalid = dict(revalidated, status="INVALID", checks=[{"layer": "PLAN_CONSISTENCY",
                                                                 "code": "decided_terms_covered", "status": "FAIL",
                                                                 "detail": "x"}])
    check("4. ... and a corrected artifact failing its second validation is repairable again (how many times is the "
          "orchestrator's recovery budget, never the eligibility)",
          correction_eligibility(still_invalid) == ("FROM_REQUIREMENT", "decided_terms_mismatch"))

    def critique_after(cases_reply, review_reply):
        case_model, review_model = ScriptedModel(cases_reply), ScriptedModel(review_reply)
        critique = ConstraintCriticAgent(case_model, review_model).rereview(after)["constraint_critiques"][0]
        return critique, case_model, review_model

    forall = {**INTERPRETATION, "quantification": [{"role": "author_age", "kind": "FORALL", "n": None,
                                                    "detail": None}]}
    wrong_meaning = copy.deepcopy(missing)
    wrong_update = correct(wrong_meaning, {**corrected(UNIVERSAL_QUERY, AGE_IRIS, [], ["decided_terms_covered"]),
                                           "interpretation": forall})[0]
    wrong_after = validate({**wrong_meaning, **wrong_update})
    wrong_critique = ConstraintCriticAgent(ScriptedModel(CASES), ScriptedModel(review(
        QUANTIFICATION=axis("QUANTIFICATION", "MISMATCH", detail="universal, the decision counts at least two adult authors")))) \
        .rereview(wrong_after)["constraint_critiques"][0]
    check("5. a repair that fixes the terms but changes the meaning (universal): terms PASS, VALID — and the "
          "critic, judging it against the same decided meaning, rejects it (never approved)",
          wrong_after["constraint_validations"][0]["status"] == "VALID"
          and (wrong_critique["status"], wrong_critique["category"]) == ("REJECTED", "SEMANTIC_MISMATCH")
          and not is_approved(wrong_after["constraint_validations"][0], wrong_critique)
          and any(r["passed"] is False for r in wrong_critique["case_results"]))
    approved, case_model, review_model = critique_after(CASES, review())
    sent_cases = json.loads(payload(case_model))
    check("6. a repair that keeps the meaning: the critic's first critique of it (both phases, a final attempt), "
          "against the same decided meaning -> APPROVED, approved; its query hash recorded",
          (approved["status"], approved["category"]) == ("APPROVED", None) and is_approved(revalidated, approved)
          and (len(case_model.calls), len(review_model.calls)) == (1, 1)
          and sent_cases["decided_meaning"]["semantic_constraint"]["expression"]["condition_text"]
          == DECIDED["expression"]["condition_text"] and sent_cases["final_attempt"]["no_more_context"]
          and approved["trace"]["reevaluated_query_sha256"] == result["trace"]["corrected_query_sha256"])
    check("7. the decided meaning is identical before and after the correction and the critique",
          after["semantic_groundings"] == grounding_before and after["semantic_groundings"][0]["semantic_constraint"]
          == DECIDED and not {"semantic_constraint", "decided_meaning", "meaning"} & set(result))


def decided_meaning_checks():
    """Every post-grounding correction implements the decided meaning; a semantic failure is corrected once and
    judged again by the same authority (the IR's oracle, or the critic against the same decided meaning)."""
    def rejected(state_, reply, code):
        update, model = correct(state_, reply, reply)
        result = update["constraint_corrections"][0]
        return (result["status"], result["reason_code"], result["artifact"]) == \
            ("FAILED", "invalid_correction_response", None) and result["trace"]["preflight_codes"] == [code, code]

    # Generic authority, grounding immutability and literal/term protection stay exercised on Direct.
    state_, _, _ = requirement_state(UNIVERSAL_QUERY)
    before = copy.deepcopy(state_["semantic_groundings"])
    fixed = corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor"])
    update, model = correct(state_, fixed)
    result = update["constraint_corrections"][0]
    check("the correction implements the same fixed meaning, target and admitted route",
          result["status"] == "CORRECTED" and result["route"] == "FROM_REQUIREMENT"
          and result["artifact"]["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
          and result["artifact"]["root_shape_iri"] == state_["direct_sparql_synthesis_results"][0]["artifact"]["root_shape_iri"])
    check("the correction changes no grounding and writes no meaning", validate({**state_, **update})["semantic_groundings"] == before
          and not {"semantic_constraint", "decided_meaning", "meaning"} & set(result))
    check("a correction substituting a context-only property cannot widen authorization",
          rejected(state_, corrected(EXISTS_QUERY.replace(EX + "age", EX + "pages"),
                                    [EX + "author", EX + "pages", XSD + "integer"], ["adults_and_minor"]), "unauthorized_iri"))
    check("a correction changing the decided threshold is refused by literal protection",
          rejected(state_, corrected(EXISTS_QUERY.replace('"18"', '"19"'), AGE_IRIS,
                                    ["adults_and_minor"]), "query_literals_accounted"))
    check("a correction aiming at a context-only class cannot change the fixed target",
          rejected(state_, corrected(EXISTS_QUERY.replace("WHERE {", f"WHERE {{ $this <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <{EX}Person> .", 1),
                                    AGE_IRIS + [EX + "Person", "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"], ["adults_and_minor"]), "unauthorized_iri")
          and (URIRef(result["artifact"]["root_shape_iri"]), SH.targetClass, URIRef(EX + "Book")) in result["artifact"]["graph"])

    # -- 10. no decided meaning: an inconsistent state, never a re-reading of the requirement --------------------
    for label, state_ in (("a direct artifact", terms_state(AUTHOR_ONLY, [EX + "author"],
                                                             AUTHOR_ONLY_INTERPRETATION)),
                          ("a critiqued COMPLEX_CONDITION artifact", requirement_state(UNIVERSAL_QUERY)[0])):
        undecided = copy.deepcopy(state_)
        undecided["semantic_groundings"][0]["semantic_constraint"] = None
        update, model = correct(undecided, "x")
        check(f"10. {label} whose grounding lost its decided meaning -> inconsistent_state, no model call",
              (update.get("constraint_correction_error") or {}).get("type") == "inconsistent_state"
              and model.calls == [])
        gone = {**state_, "semantic_groundings": []}
        update, model = correct(gone, "x")
        check(f"10. {label} without its grounding -> inconsistent_state, no model call",
              (update.get("constraint_correction_error") or {}).get("type") == "inconsistent_state"
              and model.calls == [])

    # -- B. a COMPLEX_CONDITION: the critic finds a SEMANTIC_MISMATCH --------------------------------------------
    forall = {**INTERPRETATION, "quantification": [{"role": "author_age", "kind": "FORALL", "n": None, "detail": None}],
              "semantic_summary": "A Book conforms when every author is older than 18."}
    mismatch = review(QUANTIFICATION=axis("QUANTIFICATION", "MISMATCH", detail="the decided meaning counts at least two adult authors"))
    state, case_model, review_model = requirement_state(UNIVERSAL_QUERY, mismatch, forall)
    critique = state["constraint_critiques"][0]
    check("4. a direct artifact of a COMPLEX_CONDITION the critic rejects as SEMANTIC_MISMATCH -> correctable "
          "(FROM_REQUIREMENT, semantic_mismatch)",
          (critique["status"], critique["category"]) == ("REJECTED", "SEMANTIC_MISMATCH")
          and correction_eligibility(state["constraint_validations"][0], critique)
          == ("FROM_REQUIREMENT", "semantic_mismatch"))
    fixed = {**corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor", "no_authors"], ["mismatching_axes"]),
             "interpretation": INTERPRETATION}
    update, model = correct(state, fixed)
    sent = json.loads(payload(model))
    result = update["constraint_corrections"][0]
    check("4. ... the corrector runs: the decided meaning as authority, the claimed interpretation and the mismatched "
          "axes, the frozen cases; it repairs the query and the interpretation",
          (result["status"], result["route"], len(model.calls)) == ("CORRECTED", "FROM_REQUIREMENT", 1)
          and sent["correction_kind"] == "SEMANTIC_MISMATCH" and sent["mismatched_axes"] == ["QUANTIFICATION"]
          and sent["claimed_interpretation"] == forall and "accepted_interpretation" not in sent
          and sent["decided_meaning"]["semantic_constraint"]["expression"]["kind"] == "COMPLEX_CONDITION"
          and result["interpretation"] == INTERPRETATION)
    check("... a SEMANTIC_MISMATCH repair without its interpretation -> invalid_schema; with another target -> "
          "target_mismatch",
          rejected(state, corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor"]), "invalid_schema")
          and rejected(state, {**fixed, "interpretation": {**INTERPRETATION, "target_iri": EX + "Person"}},
                       "target_mismatch"))
    check("SEMANTIC_MISMATCH trace: accepted and mismatched axes, issues and failing cases are the frozen motivation",
          result["trace"]["semantic_authority"] == "ADMITTED_DIRECT_CONTRACT"
          and result["trace"]["motivated_by"]["issue_codes"] == sent["issue_codes"] == ["mismatching_axes"]
          and result["trace"]["motivated_by"]["accepted_axes"] == [
              r["axis"] for r in critique["axis_reviews"] if r["verdict"] == "MATCH"]
          and result["trace"]["motivated_by"]["mismatched_axes"] == ["QUANTIFICATION"]
          and result["trace"]["motivated_by"]["failing_case_ids"] == sent["failing_case_ids"])
    after = validate({**state, **update})
    revalidated = after["constraint_validations"][0]
    check("the corrected artifact is revalidated in full: VALID, STRUCTURALLY_VERIFIED (a COMPLEX_CONDITION has no "
          "oracle), the corrected interpretation checked",
          (revalidated["status"], revalidated["assurance"]) == ("VALID", "STRUCTURALLY_VERIFIED")
          and any(c["code"] == "interpretation_iris_allowed" and c["status"] == "PASS" for c in revalidated["checks"]))
    check("structurally sound is not approved: the critique must be decided again",
          not is_approved(revalidated, critique))

    def rereview(reply):
        model_ = ScriptedModel(reply)
        update_ = ConstraintCriticAgent(ScriptedModel(), model_).rereview({**after, "constraint_validations":
                                                                           [revalidated]})
        return update_["constraint_critiques"][0], model_

    again, model = rereview(mismatch)
    check("5. the corrected COMPLEX_CONDITION, structure OK, but the critic still finds a mismatch -> REJECTED "
          "SEMANTIC_MISMATCH, not approved, repairable again",
          (again["status"], again["category"]) == ("REJECTED", "SEMANTIC_MISMATCH") and not is_approved(revalidated, again)
          and correction_eligibility(revalidated, again) == ("FROM_REQUIREMENT", "semantic_mismatch"))
    again, model = rereview(review())
    sent_review = json.loads(payload(model))
    check("6. a correct repair: the critic re-reviews the corrected interpretation against THE SAME decided meaning "
          "(a final attempt), the frozen cases re-run on the corrected artifact -> APPROVED",
          (again["status"], again["category"]) == ("APPROVED", None) and is_approved(revalidated, again)
          and sent_review["decided_meaning"]["semantic_constraint"]["expression"]["condition_text"]
          == DECIDED["expression"]["condition_text"]
          and sent_review["interpretation_claim"]["interpretation"] == INTERPRETATION and sent_review["final_attempt"]["no_more_context"]
          and [c["case_id"] for c in again["cases"]] == [c["case_id"] for c in critique["cases"]]
          and all(r["passed"] for r in again["case_results"]) and len(model.calls) == 1
          and again["trace"]["reevaluated_query_sha256"] == result["trace"]["corrected_query_sha256"])
    check("11. ... and the decided meaning is unchanged by the correction and the re-review",
          after["semantic_groundings"][0]["semantic_constraint"] == DECIDED)


def main():
    check("CorrectorAgent is an Agent named corrector, around an injected model",
          isinstance(CorrectorAgent(ScriptedModel()), Agent) and CorrectorAgent.name == "corrector")

    initial, _, _ = requirement_state(UNIVERSAL_QUERY)
    original = initial["direct_sparql_synthesis_results"][0]["artifact"]
    failing = ["adults_and_minor"]
    update, model = correct(initial, corrected(STILL_WRONG, AGE_IRIS, failing))
    result = update["constraint_corrections"][0]
    sent = json.loads(payload(model))
    trace = result["trace"]
    check("repair creates a new artifact; original query, root and generation mode stay stable",
          result["status"] == "CORRECTED" and len(model.calls) == 1 and result["artifact"] is not original
          and artifact_query(original) == UNIVERSAL_QUERY
          and result["artifact"]["root_shape_iri"] == original["root_shape_iri"]
          and result["artifact"]["generation_mode"] == original["generation_mode"])
    check("repair receives fixed meaning, validator findings and all frozen regression cases",
          sent["semantic_authority"] == "ADMITTED_DIRECT_CONTRACT"
          and sent["decided_meaning"]["semantic_constraint"] == corrector_module.without_mentions(
              {key: DECIDED[key] for key in ("constraint_id", "focus", "expression")})
          and sent["failing_case_ids"] and sent["regression_cases"])
    check("trace binds old/new query, prompt/input bytes, addressed ids and one model attempt",
          trace["correction_of_query_sha256"] == hashlib.sha256(UNIVERSAL_QUERY.encode()).hexdigest()
          and trace["corrected_query_sha256"] == hashlib.sha256(STILL_WRONG.encode()).hexdigest()
          and trace["prompt_sha256"] == hashlib.sha256(CORRECTOR_PROMPT_FILE.read_bytes()).hexdigest()
          and trace["input_sha256"] == hashlib.sha256(payload(model).encode()).hexdigest()
          and trace["addressed_case_ids"] == failing and trace["attempt_count"] == 1)
    check("versioned trace records authority, origin mode, round and frozen motivation",
          trace["prompt_version"] == CORRECTOR_PROMPT_VERSION == "constraint-corrector-prompt/3"
          and trace["semantic_authority"] == "ADMITTED_DIRECT_CONTRACT"
          and trace["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT" and trace["correction_round"] == 1
          and trace["motivated_by"]["failing_case_ids"] == sent["failing_case_ids"])
    still = validate({**initial, **update})
    second, model = correct(still, corrected(EXISTS_QUERY, AGE_IRIS, failing))
    chained = second["constraint_corrections"][0]
    check("a later correction repairs the artifact in force and extends the complete lineage",
          chained["status"] == "CORRECTED" and json.loads(payload(model))["current_query"] == STILL_WRONG
          and chained["trace"]["lineage"] == [hashlib.sha256(q.encode()).hexdigest()
                                               for q in (UNIVERSAL_QUERY, STILL_WRONG, EXISTS_QUERY)]
          and chained["trace"]["correction_round"] == 2)
    refused, model = correct(still, {"status": "FAILED", "constraint_id": "C1",
                                     "reason_code": "cannot_satisfy_regression_cases", "detail": "x"})
    kept = refused["constraint_corrections"][0]
    check("a refused second correction preserves the artifact and lineage already in force",
          kept["status"] == "FAILED" and kept["artifact"] is still["constraint_corrections"][0]["artifact"]
          and kept["trace"]["lineage"] == still["constraint_corrections"][0]["trace"]["lineage"])

    # -- FROM_REQUIREMENT: the central repair --------------------------------------------------------------
    state, case_model, review_model = requirement_state(UNIVERSAL_QUERY)
    critique = state["constraint_critiques"][0]
    check("FROM_REQUIREMENT upstream: VALID / STRUCTURALLY_VERIFIED, critique REJECTED IMPLEMENTATION_DEFECT "
          "(two adults + minor should conform, violates)",
          (critique["status"], critique["category"]) == ("REJECTED", "IMPLEMENTATION_DEFECT")
          and {r["case_id"]: (r["expected"], r["actual"]) for r in critique["case_results"]}["adults_and_minor"]
          == ("SHOULD_CONFORM", "VIOLATES")
          and correction_eligibility(state["constraint_validations"][0], critique) == ("FROM_REQUIREMENT",
                                                                                         "implementation_defect"))
    calls_before = len(case_model.calls) + len(review_model.calls)
    update, model = correct(state, corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor", "no_authors"],
                                             ["failing_cases"], summary="two distinct adult witnesses instead of forall"))
    result = update["constraint_corrections"][0]
    sent = json.loads(payload(model))
    check("7. FROM_REQUIREMENT payload: the decided meaning as authority, the accepted interpretation and axis "
          "verdicts, the current query, all frozen cases with data, expected, actual",
          sent["semantic_authority"] == "ADMITTED_DIRECT_CONTRACT" and sent["correction_kind"] == "IMPLEMENTATION_DEFECT"
          and sent["decided_meaning"]["semantic_constraint"] == {
              "constraint_id": "C1", "focus": {k: v for k, v in DECIDED["focus"].items() if k != "mention_id"},
              "expression": {k: v for k, v in DECIDED["expression"].items() if k != "mention_ids"}}
          and sent["accepted_interpretation"] == INTERPRETATION
          and [a["verdict"] for a in sent["accepted_axis_verdicts"]].count("MATCH") == 10
          and sent["current_query"] == UNIVERSAL_QUERY
          and [c["case_id"] for c in sent["regression_cases"]] == ["no_authors", "adults", "one_adult", "adults_and_minor", "exactly_18"]
          and set(sent["failing_case_ids"]) == {"no_authors", "one_adult", "adults_and_minor"}
          and all(c["data_triples"] for c in sent["regression_cases"] if c["case_id"] != "no_authors"))
    check("Direct payload: admitted QVC contract, all ten datatypes, frozen regression data without case prose",
          sent["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
          and sent["admitted_direct_feature"] == "QUALIFIED_VALUE_COUNT"
          and sent["datatype_iris"] == VALUE_DATATYPE_IRIS and len(sent["datatype_iris"]) == 10
          and all("description" not in c for c in sent["regression_cases"])
          and sent["regression_cases"] == [
              {"case_id": r["case_id"], "expected": "CONFORMS" if r["expected"] == "SHOULD_CONFORM" else "VIOLATES",
               **{k: r[k] for k in ("actual", "passed", "materialized", "axes", "data_triples")}}
              for r in critique["case_results"]])
    trace = result["trace"]
    check("Direct trace: versioned prompt, admitted feature, authority, generation mode, round and critic motivation",
          trace["prompt_version"] == CORRECTOR_PROMPT_VERSION
          and trace["semantic_authority"] == "ADMITTED_DIRECT_CONTRACT"
          and trace["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT" and trace["correction_round"] == 1
          and trace["admitted_direct_feature"] == "QUALIFIED_VALUE_COUNT"
          and trace["motivated_by"]["issue_codes"] == sent["issue_codes"] == ["failing_cases"]
          and trace["motivated_by"]["accepted_axes"] == [
              r["axis"] for r in critique["axis_reviews"] if r["verdict"] == "MATCH"]
          and trace["motivated_by"]["mismatched_axes"] == []
          and trace["motivated_by"]["failing_case_ids"] == sent["failing_case_ids"])
    text = payload(model)
    check("FROM_REQUIREMENT payload isolation: no requirement text, no domain context, no requirement quotes, "
          "no critic prose or prompts — the meaning reaches it only as the decided meaning",
          not any(marker in text for marker in (TEXT, DOMAIN, "requirement_quotes", "Every Book",
                                                "behavioural test cases", "prompt_sha256"))
          and DECIDED["expression"]["condition_text"] in text)
    check("FROM_REQUIREMENT: one model call -> CORRECTED, generation_mode unchanged",
          (result["status"], len(model.calls), result["artifact"]["generation_mode"])
          == ("CORRECTED", 1, "SYNTHESIZED_FROM_REQUIREMENT"))
    after = validate({**state, **update})
    validation = after["constraint_validations"][0]
    check("Validator on the correction: VALID, STRUCTURALLY_VERIFIED (the corrected IRIs and linkage checked)",
          (validation["status"], validation["assurance"]) == ("VALID", "STRUCTURALLY_VERIFIED"))
    again = reevaluate_critique(critique, result["artifact"], validation)
    check("frozen reevaluation, no model: the same cases and reviews -> APPROVED, and is_approved",
          (again["status"], again["category"]) == ("APPROVED", None) and is_approved(validation, again)
          and len(case_model.calls) + len(review_model.calls) == calls_before == 2)
    check("the cases are frozen: same ids, same expectations, same data; the reviews are the same",
          [(c["case_id"], c["expected"]) for c in again["cases"]] == [(c["case_id"], c["expected"]) for c in critique["cases"]]
          and [r["data_triples"] for r in again["case_results"]] == [r["data_triples"] for r in critique["case_results"]]
          and again["axis_reviews"] == critique["axis_reviews"])
    failed_case = "adults_and_minor"
    before = {r["case_id"]: r["passed"] for r in critique["case_results"]}
    now = {r["case_id"]: r["passed"] for r in again["case_results"]}
    check(f"traceability: original query hash -> case {failed_case} failed -> addressed -> corrected hash -> "
          f"the same case passes",
          result["trace"]["correction_of_query_sha256"] == hashlib.sha256(UNIVERSAL_QUERY.encode()).hexdigest()
          and before[failed_case] is False and failed_case in result["trace"]["addressed_case_ids"]
          and again["trace"]["reevaluated_query_sha256"] == result["trace"]["corrected_query_sha256"]
          and now[failed_case] is True)
    check("the original direct artifact and its result are untouched",
          artifact_query(state["direct_sparql_synthesis_results"][0]["artifact"]) == UNIVERSAL_QUERY)
    wrong = correct(state, corrected(STILL_WRONG, AGE_IRIS, ["adults_and_minor"]))[0]
    revalidated = validate({**state, **wrong})["constraint_validations"][0]
    again = reevaluate_critique(critique, wrong["constraint_corrections"][0]["artifact"], revalidated)
    check("post-correction behavioural failure: the frozen cases still fail -> REJECTED IMPLEMENTATION_DEFECT, "
          "repairable again",
          (again["status"], again["category"]) == ("REJECTED", "IMPLEMENTATION_DEFECT")
          and correction_eligibility(revalidated, again) == ("FROM_REQUIREMENT", "implementation_defect"))
    invalid_validation = dict(validation, status="INVALID")
    check("a correction the Validator rejects gets no critique (NOT_APPLICABLE artifact_not_validated)",
          reevaluate_critique(critique, result["artifact"], invalid_validation)["reason_code"] == "artifact_not_validated")

    # Direct preflight evidence is local to the constraint, plus domain context; request.constraint is not evidence.
    local = copy.deepcopy(state)
    local["request"] = replace(local["request"], constraint="Whole request mentions 21, but no local threshold.")
    local_update, local_model = correct(local, corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor"]))
    check("Direct literal evidence: the constraint's source_requirement supplies 18 even when request.constraint does not",
          local_update["constraint_corrections"][0]["status"] == "CORRECTED" and len(local_model.calls) == 1)
    invented = corrected(EXISTS_QUERY.replace('"18"', '"21"'), AGE_IRIS, ["adults_and_minor"])
    local_update, local_model = correct(local, invented, invented)
    check("Direct literal evidence: 21 in request.constraint alone is refused by preflight",
          local_update["constraint_corrections"][0]["status"] == "FAILED" and len(local_model.calls) == 2
          and local_update["constraint_corrections"][0]["trace"]["preflight_codes"] == ["query_literals_accounted"] * 2)
    local["request"] = replace(local["request"], domain_context="The domain context mentions 21.")
    local_update, local_model = correct(local, invented)
    check("Direct literal evidence: domain_context remains preflight evidence (full semantic review still follows)",
          local_update["constraint_corrections"][0]["status"] == "CORRECTED" and len(local_model.calls) == 1)

    for label, change in (
            ("grounding status", {"status": "GROUNDED"}),
            ("missing feature", {"reason": None}),
            ("unsupported feature", {"reason": {"feature": "EXISTS"}}),
            ("specific IR without oracle validation", {"semantic_constraint": pages_meaning()})):
        unadmitted = copy.deepcopy(state)
        unadmitted["semantic_groundings"][0].update(change)
        update_unadmitted, model_unadmitted = correct(unadmitted)
        check(f"Direct contract missing its admission ({label}): inconsistent_state, no model call",
              (update_unadmitted.get("constraint_correction_error") or {}).get("type") == "inconsistent_state"
              and model_unadmitted.calls == [])

    # -- what is never corrected (no model call) -------------------------------------------------------------
    def blocked(state_, reason):
        update, model = correct(state_)
        return update["constraint_corrections"][0]["reason_code"] == reason and model.calls == []

    for category, reason in (("INSUFFICIENT_EVIDENCE", "insufficient_evidence"),
                             ("INSUFFICIENT_BEHAVIORAL_COVERAGE", "insufficient_behavioral_coverage"),
                             ("CRITIC_OUTPUT_INVALID", "critic_output_invalid")):
        changed = copy.deepcopy(state)
        changed["constraint_critiques"][0]["category"] = category
        check(f"critique {category} -> NOT_APPLICABLE {reason}, no call", blocked(changed, reason))
    unclear = copy.deepcopy(state)
    unclear["constraint_critiques"][0]["axis_reviews"][1]["verdict"] = "UNCLEAR"
    check("IMPLEMENTATION_DEFECT with an UNCLEAR axis -> interpretation_not_accepted (defence in depth)",
          blocked(unclear, "interpretation_not_accepted"))
    inconsistent = copy.deepcopy(state)
    inconsistent["constraint_critiques"][0]["category"] = "SEMANTIC_MISMATCH"
    check("a SEMANTIC_MISMATCH critique with no axis in MISMATCH -> interpretation_not_accepted (defence in depth)",
          blocked(inconsistent, "interpretation_not_accepted"))
    retrieve = copy.deepcopy(state)
    retrieve["constraint_critiques"][0]["status"] = "RETRIEVE_MORE_CONTEXT"
    check("a critique asking for context -> critique_requires_context", blocked(retrieve, "critique_requires_context"))
    approved = copy.deepcopy(state)
    approved["constraint_critiques"][0].update(status="APPROVED", category=None)
    check("an approved artifact -> no_correction_needed", blocked(approved, "no_correction_needed"))
    compiled = {**state, "constraint_validations": [{"constraint_id": "C1", "status": "INVALID",
                                                     "generation_mode": "COMPILED_CORE", "checks": []}]}
    check("a compiled artifact that fails -> compiled_artifact_hard_failure, never an LLM fix",
          blocked(compiled, "compiled_artifact_hard_failure"))
    unsafe = copy.deepcopy(state)
    unsafe["constraint_validations"][0]["status"] = "INVALID"
    unsafe["constraint_validations"][0]["checks"].append({"layer": "IRI_SAFETY", "code": "unauthorized_query_iri",
                                                          "status": "FAIL", "detail": "x"})
    check("a semantic failure together with an unauthorized IRI -> non_correctable_safety_or_origin_failure",
          blocked(unsafe, "non_correctable_safety_or_origin_failure"))
    origin = copy.deepcopy(state)
    origin["constraint_validations"][0].update(status="INVALID", checks=[
        {"layer": "PLAN_CONSISTENCY", "code": "target_matches_origin", "status": "FAIL", "detail": "x"}])
    check("a direct artifact failing its target origin -> non_correctable_safety_or_origin_failure",
          blocked(origin, "non_correctable_safety_or_origin_failure"))
    structural = copy.deepcopy(state)
    structural["constraint_validations"][0]["status"] = "INVALID"
    structural["constraint_validations"][0]["checks"].append({"layer": "SHACL_META", "code": "sparql_parse",
                                                              "status": "FAIL", "detail": "x"})
    check("a structural failure (impossible after the synthesizers' preflight) -> resynthesis, not a patch",
          blocked(structural, "structural_failure_requires_resynthesis"))

    # -- the reply's contract -----------------------------------------------------------------------------------
    def rejected(reply, code, state_=state):
        update, model = correct(state_, reply, reply)
        result = update["constraint_corrections"][0]
        return (result["status"], result["reason_code"], result["artifact"]) == \
            ("FAILED", "invalid_correction_response", None) and result["trace"]["preflight_codes"] == [code, code] \
            and len(model.calls) == 2

    invented = EXISTS_QUERY.replace(EX + "age", EX + "adultAge")
    check("an IRI outside the original allowlist -> unauthorized_iri (the corrector cannot widen it)",
          rejected(corrected(invented, [EX + "author", EX + "adultAge", f"{XSD}integer"], ["adults_and_minor"]),
                   "unauthorized_iri"))
    check("non-empty assumptions -> unverified_assumption",
          rejected(corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor"], assumptions=["ages are in years"]),
                   "unverified_assumption"))
    check("an addressed case that does not exist -> invalid_addressed_ids",
          rejected(corrected(EXISTS_QUERY, AGE_IRIS, ["C9"]), "invalid_addressed_ids"))
    check("an addressed issue code that was never reported -> invalid_addressed_ids",
          rejected(corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor"], ["made_up_issue"]), "invalid_addressed_ids"))
    check("the same query back -> no_effect_correction",
          rejected(corrected(UNIVERSAL_QUERY, AGE_IRIS, ["adults_and_minor"]), "no_effect_correction"))
    check("a prefixed name -> prefixed_name (the shared preflight)",
          rejected(corrected(EXISTS_QUERY.replace(INT, "xsd:integer"), AGE_IRIS, ["adults_and_minor"]), "prefixed_name"))
    check("a reply that also restates the semantics (extra field) -> invalid_schema",
          rejected({**corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor"]), "interpretation": INTERPRETATION},
                   "invalid_schema"))
    update, model = correct(state, "not json", corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor"]))
    check("one structured retry: malformed, then valid -> CORRECTED, attempt_count 2",
          update["constraint_corrections"][0]["status"] == "CORRECTED"
          and update["constraint_corrections"][0]["trace"]["attempt_count"] == 2)
    update, model = correct(state, {"status": "FAILED", "constraint_id": "C1",
                                    "reason_code": "correction_requires_new_evidence", "detail": "needs a birth date"})
    check("FAILED from the model (needs new evidence): a normal result, no artifact, no context request",
          (update["constraint_corrections"][0]["status"], update["constraint_corrections"][0]["reason_code"])
          == ("FAILED", "correction_requires_new_evidence") and update["constraint_corrections"][0]["artifact"] is None)
    update, model = correct(state, TimeoutError("gateway timed out"))
    check("backend failure -> constraint_correction_error (backend), one call",
          update["constraint_correction_error"]["type"] == "backend" and len(model.calls) == 1)
    target_try = corrected(EXISTS_QUERY.replace("FILTER NOT EXISTS", f"?x <{EX}type> <{EX}Novel> . FILTER NOT EXISTS"),
                           AGE_IRIS + [EX + "type", EX + "Novel"], ["adults_and_minor"])
    check("an attempt to bring in another target IRI is rejected; the wrapper's target is code's anyway",
          rejected(target_try, "unauthorized_iri"))

    # -- determinism and independence ---------------------------------------------------------------------------
    first, model_a = correct(state, corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor"]))
    second, model_b = correct(state, corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor"]))
    a, b = first["constraint_corrections"][0], second["constraint_corrections"][0]
    check("deterministic: same payload, same hashes and trace, isomorphic artifact",
          payload(model_a) == payload(model_b) and a["trace"] == b["trace"]
          and {k: v for k, v in a.items() if k != "artifact"} == {k: v for k, v in b.items() if k != "artifact"}
          and isomorphic(a["artifact"]["graph"], b["artifact"]["graph"]))
    check("the result is the documented IR",
          set(a) == {"constraint_id", "status", "route", "artifact", "reason_code", "detail", "change_summary",
                     "used_iris", "supporting_fact_ids", "assumptions", "trace"})
    graph = Graph()
    graph += state["direct_sparql_synthesis_results"][0]["artifact"]["graph"]
    correct(state, corrected(EXISTS_QUERY, AGE_IRIS, ["adults_and_minor"]))
    check("the corrector mutates nothing (the original artifact graph is isomorphic to its snapshot)",
          isomorphic(graph, state["direct_sparql_synthesis_results"][0]["artifact"]["graph"]))
    tree = ast.parse(open(corrector_module.__file__).read())
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    check("no LangGraph, term matching/ranking, ontology traversal, registry; no agent class, no expand()",
          not any(m.startswith((*SEMANTIC_ROOT_MODULES, "langgraph", "text2shacl.ontology.retrieval.", "text2shacl.ontology",
                                "text2shacl.shacl.constraint_registry")) for m in imported)
          and not any(n.endswith("Agent") and n != "Agent" for n in names)
          and "expand(" not in open(corrector_module.__file__).read())

    decided_meaning_checks()
    decided_terms_checks()

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
