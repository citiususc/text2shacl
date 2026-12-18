"""The Critic reviews implementation fidelity; it does not repair upstream interpretation decisions.

Model-free. Groups:

A  route matrix: which generation modes reach a model Critic (only a STRUCTURALLY_VERIFIED Direct artifact)
B  structured routes (R/I/A): the Semantic IR governs; Critic verdicts never change a structured outcome
C  engine divergence: excused only when the artifact itself uses the affected operation
D  the 10-datatype contract of the Critic's cases
E  the Direct Critic's authority: the admitted Direct contract, the fixed target, authorized vocabulary only
F  the prompt contract (implementation fidelity, fixed decisions, versions)
G  out-of-scope findings: rejected before they can drive a correction
H  Direct admission gate before the Critic (the obsolete existential fixture)
I  the Direct Critic corpus (``critic_corpus``): 7 features, valid artifacts and defects
J  deterministic precedence and the pipeline's reaction (approval, correction eligibility, no REVIEW side effect)
K  provenance of a critique
L  malformed Critic output never reaches the Corrector
M  architecture guards (no evaluation import, no gold leakage, no upstream ownership)
N  the Critic -> Corrector handoff

What this suite cannot prove: that a real model writes these cases or finds these defects. It proves the authority
the Critic receives, the schema that can express a defect, what is admitted or rejected, and how the pipeline reacts.

    python tests/unit/generation/test_critic_implementation_fidelity.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast

import copy
import json
import logging
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

from rdflib import SH, Graph, Literal, URIRef  # noqa: E402

import tests.support.critic_corpus as K  # noqa: E402
import text2shacl.generation.critic.agent as critic_module  # noqa: E402
import text2shacl.generation.critic.validation as critic_validation  # noqa: E402
import tests.unit.generation.test_constraint_validator as V  # noqa: E402
from text2shacl.workflows.state import VALUE_DATATYPE_IRIS, VALUE_DATATYPE_NAMES  # noqa: E402
import text2shacl.understanding.grounding.grounder as ontology_semantic_grounder  # noqa: E402
from text2shacl.understanding.grounding.grounder import DIRECT_FEATURES  # noqa: E402

logging.disable(logging.INFO)
logging.getLogger("rdflib").setLevel(logging.ERROR)
CHECKS = []
ROOT = str(TEST_ROOT)
PACKAGE = "text2shacl.workflows.full"


QUIET = [False]


def check(name, condition):
    CHECKS.append(bool(condition))
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}")


def only(update):
    return update["constraint_critiques"][0]


def sent(model, call=0):
    return json.loads(model.calls[call][1].content.split("\n", 1)[1])


def gated(**options):
    """The Critic as the system builds it: with the Direct admission gate."""
    return {"direct_admission": ontology_semantic_grounder.direct_grounding_problem, **options}


QVC = K.QVC
BASE = K.state(QVC)
GOOD = K.synthesized(BASE, QVC["valid"], QVC["interpretation"])
CASES = K.cases_reply(QVC["cases"])


def critique(st, case_replies, review_replies=(), **options):
    return K.critique(st, case_replies, review_replies, **options)


# --- A: route matrix ------------------------------------------------------------------------------------------------

ROUTES = [  # (generation mode, status, assurance, expected NOT_APPLICABLE reason or None for a model critique)
    ("COMPILED_CORE", "VALID", "COMPILED_FROM_IR", "compiled_from_ir"),
    ("COMPILED_CORE", "VALID_WITH_WARNINGS", "STRUCTURALLY_VERIFIED", "ir_route_not_semantically_verified"),
    ("COMPILED_CORE", "INVALID", None, "artifact_not_validated"),
    ("COMPILED_SPARQL", "VALID", "COMPILED_FROM_IR", "compiled_from_ir"),
    ("COMPILED_SPARQL", "VALID", "STRUCTURALLY_VERIFIED", "ir_route_not_semantically_verified"),
    ("COMPILED_SPARQL", "INVALID", None, "artifact_not_validated"),
    ("SYNTHESIZED_FROM_REQUIREMENT", "VALID", "STRUCTURALLY_VERIFIED", None),
    ("SYNTHESIZED_FROM_REQUIREMENT", "VALID_WITH_WARNINGS", "STRUCTURALLY_VERIFIED", None),
    ("SYNTHESIZED_FROM_REQUIREMENT", "INVALID", None, "artifact_not_validated"),
    ("HITL_DRAFT_FALLBACK", "VALID", "STRUCTURALLY_VERIFIED", "artifact_not_validated"),
    (None, "NOT_APPLICABLE", None, "no_artifact"),  # NO_CONSTRAINT / SEMANTIC_GAP: no artifact
]


def group_a():
    for mode, status, assurance, reason in ROUTES:
        validation = {"constraint_id": "C1", "status": status, "assurance": assurance, "generation_mode": mode}
        check(f"A route {mode} {status} {assurance}: critic {'model review' if reason is None else reason}",
              critic_validation.not_applicable_reason(validation) == reason)
    validations = [{"constraint_id": "C1", "status": s, "assurance": a, "generation_mode": m}
                   for m, s, a, r in ROUTES if r is not None]
    update, case_model, review_model = critique({**GOOD, "constraint_validations": validations}, [])
    check("A every structured, HITL, invalid or artifact-less validation: NOT_APPLICABLE, zero model calls",
          all(c["status"] == "NOT_APPLICABLE" for c in update["constraint_critiques"])
          and case_model.calls == [] and review_model.calls == [])
    check("A only a validated Direct artifact is critiqued by a model (two phases)",
          [r for *_, r in ROUTES].count(None) == 2)


# --- B: structured routes, R/I/A --------------------------------------------------------------------------

def _core(min_count=None, max_count=None):
    """(semantic constraint, plan, compiled Core artifact) for a cardinality IR on ex:p."""
    return V.build(V.card("p", low=min_count, high=max_count))


def _swap(artifact, old, new):
    """The artifact with every (s, old, o) triple's predicate replaced (an implementation deviation)."""
    graph = Graph()
    for s, p, o in artifact["graph"]:
        graph.add((s, URIRef(new) if str(p) == old else p, o))
    return V.clone(artifact, graph)


def _with_count(artifact, predicate, value):
    graph = Graph()
    for s, p, o in artifact["graph"]:
        graph.add((s, p, Literal(value) if str(p) == predicate else o))
    return V.clone(artifact, graph)


APPROVED = {"constraint_id": "C1", "status": "APPROVED", "category": None, "axis_reviews": [], "cases": [1]}
NL_COMPLAINT = {"constraint_id": "C1", "status": "REJECTED", "category": "SEMANTIC_MISMATCH",
                "reason_code": "mismatching_axes", "cases": [{"case_id": "x"}],
                "axis_reviews": [{"axis": a, "verdict": "MISMATCH" if a == "QUANTIFICATION" else "MATCH",
                                  "detail": "the requirement asks for at least two values, not one"}
                                 for a in K.AXES]}


def group_b():
    # R = minCount 2 (the reference), I = minCount 1 (the authoritative IR), A = faithful minCount 1.
    sc_i, plan_i, faithful = _core(min_count=1)
    result = V.verdict(faithful, plan_i, sc_i)
    check("B interpretation error (R=min2, I=min1, A=min1): the validator verifies A against I",
          (result["status"], result["assurance"]) == ("VALID", "COMPILED_FROM_IR"))
    validation = {**result, "constraint_id": "C1"}
    check("B ... no model Critic is invoked on it (compiled_from_ir)",
          critic_validation.not_applicable_reason(validation) == "compiled_from_ir")
    check("B ... approved by the deterministic compilation; a Critic complaint preferring R (minCount 2) changes nothing",
          critic_validation.is_approved(validation) and critic_validation.is_approved(validation, NL_COMPLAINT))
    check("B ... and it never triggers a correction toward R",
          critic_validation.correction_eligibility(validation, NL_COMPLAINT) == (None, "no_correction_needed"))
    update, case_model, review_model = critique({**GOOD, "constraint_validations": [validation]}, [], [])
    check("B ... the Critic agent answers NOT_APPLICABLE without a model call",
          only(update)["status"] == "NOT_APPLICABLE" and case_model.calls == [] and review_model.calls == [])

    # R = I = minCount 2, A = maxCount 2: an implementation error the validator catches alone.
    sc2, plan2, core2 = _core(min_count=2)
    wrong = _swap(core2, str(SH.minCount), str(SH.maxCount))
    result = V.verdict(wrong, plan2, sc2)
    validation = {**result, "constraint_id": "C1"}
    check("B implementation error (I=min2, A=max2): deterministic regeneration failure, INVALID",
          result["status"] == "INVALID" and any(c["code"] == "compiled_artifact_mismatch" and c["status"] == "FAIL"
                                                for c in result["checks"]))
    check("B ... a Critic APPROVED cannot rescue it, and no model Critic runs on it",
          not critic_validation.is_approved(validation, APPROVED) and critic_validation.not_applicable_reason(validation) == "artifact_not_validated")

    # R = minCount 2, I = minCount 1, A = minCount 2: ACCIDENTAL_END_TO_END_MATCH, an implementation failure.
    accidental = _with_count(faithful, str(SH.minCount), 2)
    result = V.verdict(accidental, plan_i, sc_i)
    validation = {**result, "constraint_id": "C1"}
    check("B accidental end-to-end match (A==R, A!=I): INVALID against I",
          result["status"] == "INVALID")
    check("B ... never approved, whatever a Critic says about R",
          not critic_validation.is_approved(validation, APPROVED) and not critic_validation.is_approved(validation))
    check("B ... a compiled artifact is never patched toward anything (its route's stop)",
          critic_validation.correction_eligibility(validation, APPROVED) == (None, "compiled_artifact_hard_failure"))


def group_c():
    # The operation-specific divergence gate belonged exclusively to the retired runtime Oracle.
    check("C the Critic's own case execution excuses no divergence (deterministic infrastructure knowledge only)",
          "known_divergence" not in open(critic_validation.__file__).read()
          and "known_divergence" not in open(critic_module.__file__).read())


# --- D: datatypes -----------------------------------------------------------------------------------------------------

def group_d():
    check("D the Critic's case datatypes are the 10 current value datatypes",
          critic_validation.CASE_DATATYPES == frozenset(VALUE_DATATYPE_IRIS.values()) and len(critic_validation.CASE_DATATYPES) == 10)
    check("D ... the payload offers the 10 datatype IRIs",
          set(sent(critique(GOOD, [CASES], [K.review_reply()])[1])["verified_evidence"]["allowed_iris"]["datatypes"])
          == set(VALUE_DATATYPE_IRIS.values()))
    for name in VALUE_DATATYPE_NAMES:
        lexical = {"STRING": "x", "INTEGER": "20", "DECIMAL": "2.5", "BOOLEAN": "true", "DATE": "2026-01-01",
                   "DATETIME": "2026-01-01T10:00:00", "FLOAT": "2.5", "DOUBLE": "2.5E0",
                   "ANY_URI": "http://example.org/x", "LANG_STRING": "x"}[name]
        obj = {"literal": lexical, "datatype": name, **({"language": "en"} if name == "LANG_STRING" else {})}
        try:
            read = critic_validation._object(obj, "o")
            ok = read["literal"]["lexical_form"] == lexical
        except Exception as exc:  # a KeyError or an invalid_case is a stale datatype list
            ok, read = False, exc
        check(f"D compact literal with datatype {name} is accepted (no KeyError, no stale list): {read}", ok)
    try:
        critic_validation._object({"literal": "x", "datatype": "LANG_STRING"}, "o")
        untagged = False
    except critic_validation.CriticInputError:
        untagged = True
    except Exception:
        untagged = False
    check("D a LANG_STRING literal without a language tag is an invalid case (rdf:langString needs one)", untagged)
    prompt = open(critic_module.CASES_PROMPT_FILE).read()
    check("D the cases prompt lists the 10 datatype names",
          all(name in prompt for name in VALUE_DATATYPE_NAMES)
          and "STRING, INTEGER, DECIMAL, BOOLEAN, DATE, DATETIME)" not in prompt)


# --- E: the Direct Critic's authority ---------------------------------------------------------------------------------

def group_e():
    update, case_model, review_model = critique(GOOD, [CASES], [K.review_reply()])
    a, b = sent(case_model), sent(review_model)
    check(f"E the scripted valid QVC critique is APPROVED: {only(update)['status']}", only(update)["status"] == "APPROVED")
    for label, payload in (("cases", a), ("review", b)):
        contract = payload.get("admitted_direct_contract") or {}
        check(f"E {label} phase receives the admitted Direct contract (feature + local phrase), fixed",
              contract.get("feature") == "QUALIFIED_VALUE_COUNT" and contract.get("phrase") == K.QVC_PHRASE
              and "fixed" in (contract.get("note") or "").lower())
        check(f"E {label} phase: the target is fixed and authoritative",
              payload["verified_evidence"]["target"]["iri"] == K.EX + "Book"
              and payload["verified_evidence"]["target"]["authoritative"] is True)
        allowed = set().union(*payload["verified_evidence"]["allowed_iris"].values())
        context_only = {e["iri"] for e in payload["verified_evidence"]["context"]["entities"]} - allowed
        check(f"E {label} phase: allowed IRIs are the authorized terms, decided meaning, standard vocabulary and "
              f"datatypes only; context entities stay evidence ({sorted(context_only)[:2]}...)",
              {K.EX + "Book", K.EX + "author", K.EX + "age"} <= allowed and context_only
              and K.EX + "Person" not in payload["verified_evidence"]["allowed_iris"]["target_and_resolved_mentions"])
        check(f"E {label} phase: the requirement is the constraint's own atomic text only",
              payload["requirement"]["text"] == QVC["text"])
        scope = payload.get("review_scope") or {}
        check(f"E {label} phase: the review scope says what is fixed and that only implementation defects count",
              {"target", "ontology_links", "direct_admission"} <= set(scope.get("fixed_decisions") or ())
              and "implementation" in (scope.get("task") or "").lower())
    two = K.state(QVC)
    two["constraints"].append({"constraint_id": "C2", "source_requirement": QVC["text"],
                               "text": "Every Book must have an isbn.", "logical_operator": None})
    two_good = K.synthesized(two, QVC["valid"], QVC["interpretation"])
    update, case_model, _ = critique(two_good, [CASES], [K.review_reply()])
    check("E an unrelated sibling constraint's text is never in the Critic's payload",
          "Every Book must have an isbn" not in case_model.calls[0][1].content)
    leak = json.dumps(sent(case_model)).lower()
    check("E no gold, reference semantics, benchmark id or expected outcome in the production payload",
          not any(word in leak for word in ("gold", "reference_semantics", "benchmark", "expected_outcome",
                                            "point12", "semantic_fidelity")))


# --- F: prompts -------------------------------------------------------------------------------------------------------

def group_f():
    cases_prompt = open(critic_module.CASES_PROMPT_FILE).read()
    review_prompt = open(critic_module.REVIEW_PROMPT_FILE).read()
    for label, prompt in (("cases", cases_prompt), ("review", review_prompt)):
        check(f"F {label} prompt: implementation fidelity, fixed target, links and Direct admission",
              "implementation fidelity" in prompt and "The target is fixed" in prompt
              and "authorized vocabulary are fixed" in prompt and "Direct admission decision is fixed" in prompt)
        check(f"F {label} prompt: the admitted Direct contract is named", "admitted_direct_contract" in prompt)
    check("F review prompt: report only implementation defects, never a reinterpretation, a new target, term or route",
          "Report only implementation defects" in review_prompt and "never propose another target" in review_prompt
          and "never an IRI that is not in verified_evidence.allowed_iris" in review_prompt
          and "never rewrite the implementation" in review_prompt)
    check("F review prompt: no stale target-inference rule (MATCH by citing the facts the target was inferred from)",
          "MATCH only by citing at least one of those facts" not in review_prompt)
    check("F review prompt: a difference is never explained by an engine limitation",
          "engine limitation" in review_prompt)
    check("F prompt versions bumped and pinned",
          getattr(critic_module, "CRITIC_CASES_PROMPT_VERSION", None) == "constraint-critic-cases-prompt/2"
          and getattr(critic_module, "CRITIC_REVIEW_PROMPT_VERSION", None) == "constraint-critic-review-prompt/2")


# --- G: out-of-scope findings -----------------------------------------------------------------------------------------

def _invalid(review, code):
    update, _, review_model = critique(GOOD, [CASES], [review, review])
    result = only(update)
    return ((result["status"], result["category"], result["reason_code"]) == ("REJECTED", "CRITIC_OUTPUT_INVALID", code)
            and len(review_model.calls) == 2
            and critic_validation.correction_eligibility(GOOD["constraint_validations"][0], result) == (None, "critic_output_invalid"))


def group_g():
    check("G TARGET MISMATCH (asks for another target; the implementation's target is the fixed one): out of scope",
          _invalid(K.review_reply(TARGET=("MISMATCH", "the shape should rather target the persons, not the books")),
                   "out_of_scope_finding"))
    check("G a finding proposing an unauthorized domain IRI: rejected (unauthorized_iri)",
          _invalid(K.review_reply(PATHS=("MISMATCH", f"should use <{K.EX}writtenBy> instead of author")),
                   "unauthorized_iri"))
    check("G a finding naming a context-only entity as a term: rejected (context is evidence, never authority)",
          _invalid(K.review_reply(PATHS=("MISMATCH", f"should count {K.EX}Person nodes")), "unauthorized_iri"))
    check("G a finding reconsidering the route (Core instead of Direct): out of scope",
          _invalid(K.review_reply(QUANTIFICATION=("MISMATCH", "this is representable as COMPILED_CORE; Direct was "
                                                                "unnecessary")), "out_of_scope_finding"))
    check("G a finding carrying a replacement artifact: out of scope (the Corrector repairs)",
          _invalid(K.review_reply(QUANTIFICATION=("MISMATCH", "use SELECT DISTINCT $this WHERE { ?x ?y ?z }")),
                   "out_of_scope_finding"))
    ok = K.review_reply(QUANTIFICATION=("MISMATCH", f"the interpretation counts every <{K.EX}author>; the decided "
                                                    f"meaning counts authors whose <{K.EX}age> is over 18"))
    update, _, _ = critique(GOOD, [CASES], [ok, ok])  # a wrongful rejection would retry: a check, not a crash
    result = only(update)
    check("G a valid implementation-delta finding (authorized IRIs only) is admitted: SEMANTIC_MISMATCH, correctable",
          (result["status"], result["category"]) == ("REJECTED", "SEMANTIC_MISMATCH")
          and critic_validation.correction_eligibility(GOOD["constraint_validations"][0], result) == ("FROM_REQUIREMENT",
                                                                                   "semantic_mismatch"))
    match_detail = K.review_reply(TARGET=("MATCH", f"targets <{K.EX}Book>, the fixed target"))
    update, _, _ = critique(GOOD, [CASES], [match_detail, match_detail])
    check("G TARGET MATCH confirming the fixed target stays admitted", only(update)["status"] == "APPROVED")


# --- H: Direct admission gate -------------------------------------------------------------------------------------

EXISTENTIAL = {**QVC, "id": "obsolete-existential",
               "text": "Every Book must have at least one author whose age is over 18.",
               "phrase": "at least one author whose age is over 18",
               "condition": "At least one author of the book has an age over 18."}


def group_h():
    base = K.state(EXISTENTIAL)
    problem = ontology_semantic_grounder.direct_grounding_problem(base["semantic_groundings"][0], base["constraint_grounding_inputs"][0])
    check(f'H the obsolete existential Direct claim is not admissible (/18 GROUNDED):{problem and problem[0]}',
          problem is not None)
    st = K.synthesized(base, f"SELECT DISTINCT $this WHERE {{ FILTER NOT EXISTS {{ $this <{K.EX}author> ?a1 . "
                             f"{K._adult('a1')} }} }}", QVC["interpretation"])
    update, case_model, review_model = critique(st, [CASES], [K.review_reply()], **gated())
    result = only(update) if update.get("constraint_critiques") else {}
    check("H the gated Critic never reviews it: NOT_APPLICABLE direct_not_admitted, no model call, not approved",
          result.get("status") == "NOT_APPLICABLE" and result.get("reason_code") == "direct_not_admitted"
          and case_model.calls == [] and review_model.calls == []
          and not critic_validation.is_approved(st["constraint_validations"][0], result)
          and critic_validation.correction_eligibility(st["constraint_validations"][0], result)[0] is None)
    update, case_model, _ = critique(GOOD, [CASES], [K.review_reply()], **gated())
    check("H the gated Critic reviews an admitted Direct artifact as before",
          only(update)["status"] == "APPROVED" and len(case_model.calls) == 1)
    forged = K.state(QVC, reason={"reason_code": "unsupported_semantics", "detail": None})
    st = K.synthesized(forged, QVC["valid"], QVC["interpretation"])
    update, case_model, _ = critique(st, [CASES], [K.review_reply()], **gated())
    check("H a Direct record without its admitted feature and phrase (forged/resumed) is not reviewed",
          only(update)["reason_code"] == "direct_not_admitted" and case_model.calls == [])
    system_source = open(os.path.join(SRC, "text2shacl", "workflows/full/workflow.py")).read()
    check("H the system builds its Critic with the Direct admission gate",
          re.search(r"ConstraintCriticAgent\([^)]*direct_admission=direct_grounding_problem", system_source,
                    re.S) is not None)
    canonical = open(str(TEST_ROOT / 'tests/unit/generation/test_constraint_critic.py')).read()
    check("H the Critic suite's canonical Direct fixture is no longer the existential case",
          "TEXT = \"Every Book must have at least one author over 18" not in canonical
          and "more than one author whose age is over 18" in canonical)


# --- I: the Direct Critic corpus ----------------------------------------------------------------------------------------

def group_i():
    check(f"I the corpus covers the 7 current Direct features: {[fx['feature'] for fx in K.FIXTURES]}",
          sorted(fx["feature"] for fx in K.FIXTURES) == sorted(DIRECT_FEATURES))
    counts = {"valid": 0, "critic_defects": 0, "deterministic_defects": 0}
    for fx in K.FIXTURES:
        base = K.state(fx)
        check(f"I {fx['id']}: admitted Direct ({fx['feature']}, \"{fx['phrase']}\")",
              ontology_semantic_grounder.direct_grounding_problem(base["semantic_groundings"][0], base["constraint_grounding_inputs"][0]) is None)
        kinds = {d["kind"] for d in fx["defects"]}
        omission = kinds & {"OMISSION", "FIXED_LENGTH", "CONSTANT_FOR_VALUE", "LOCAL_FOR_GLOBAL"}
        check(f"I {fx['id']}: the key feature omitted (or replaced by its fixed-length / constant / local form), a "
              f"wrong polarity/boundary/direction, and an added constraint ({sorted(kinds)})",
              omission and (kinds - omission) & {"POLARITY", "BOUNDARY", "DIRECTION"} and "EXTRA_CONSTRAINT" in kinds)
        st = K.synthesized(base, fx["valid"], fx["interpretation"])
        validation = st["constraint_validations"][0]
        update, _, _ = critique(st, [K.cases_reply(fx["cases"])], [K.review_reply()], **gated())
        result = only(update)
        check(f"I {fx['id']} valid artifact: reaches the Critic (STRUCTURALLY_VERIFIED), scripted PASS admitted -> "
              f"APPROVED, approved by the pipeline",
              validation["assurance"] == "STRUCTURALLY_VERIFIED" and result["status"] == "APPROVED"
              and critic_validation.is_approved(validation, result))
        counts["valid"] += 1
        for defect in fx["defects"]:
            st = K.synthesized(base, defect["query"], defect.get("interpretation", fx["interpretation"]))
            validation = st["constraint_validations"][0]
            if defect.get("deterministic"):
                counts["deterministic_defects"] += 1
                check(f"I {defect['id']} ({defect['kind']}): rejected deterministically ({defect['deterministic']}) "
                      f"before any Critic",
                      validation["status"] == "INVALID"
                      and defect["deterministic"] in {c["code"] for c in validation["checks"] if c["status"] == "FAIL"}
                      and critic_validation.not_applicable_reason(validation) == "artifact_not_validated")
                continue
            counts["critic_defects"] += 1
            update, _, _ = critique(st, [K.cases_reply(fx["cases"])], [K.review_reply()], **gated())
            result = only(update)
            failed = [r["case_id"] for r in result["case_results"] if r["passed"] is False]
            check(f"I {defect['id']} ({defect['kind']}): the Critic's cases expose it ({failed}) -> REJECTED "
                  f"IMPLEMENTATION_DEFECT, unapproved, sent toward correction",
                  validation["assurance"] == "STRUCTURALLY_VERIFIED" and failed == defect["failing"]
                  and result["category"] == "IMPLEMENTATION_DEFECT" and not critic_validation.is_approved(validation, result)
                  and critic_validation.correction_eligibility(validation, result) == ("FROM_REQUIREMENT", "implementation_defect"))
            finding = K.review_reply(CONDITION_COVERAGE=(
                "MISMATCH", f"{defect['kind'].lower().replace('_', ' ')}: the implementation does not realize the "
                            f"admitted {fx['feature'].lower().replace('_', ' ')} as decided"))
            update, _, _ = critique(st, [K.cases_reply(fx["cases"])], [finding, finding], **gated())
            result = only(update)
            check(f"I {defect['id']}: a scripted valid finding (MISMATCH, implementation delta) is admitted -> "
                  f"SEMANTIC_MISMATCH, correctable",
                  result["category"] == "SEMANTIC_MISMATCH"
                  and critic_validation.correction_eligibility(validation, result)[0] == "FROM_REQUIREMENT")
    check(f"I corpus size: {counts}", counts["valid"] == len(K.FIXTURES) and counts["critic_defects"] >= 3 * 7)
    group_i.counts = counts


# --- J: deterministic precedence, pipeline reaction -------------------------------------------------------------------

def group_j():
    invalid = copy.deepcopy(GOOD["constraint_validations"][0])
    invalid.update(status="INVALID", checks=[{"layer": "SHACL_META", "code": "shacl_meta", "status": "FAIL"}])
    check("J deterministic INVALID + Critic APPROVED: still invalid, never approved", not critic_validation.is_approved(invalid, APPROVED))
    datatype = copy.deepcopy(GOOD["constraint_validations"][0])
    datatype.update(status="INVALID", checks=[{"layer": "IRI_SAFETY", "code": "unauthorized_iri", "status": "FAIL"}])
    check("J unauthorized domain term + Critic APPROVED: never approved, never corrected (safety)",
          not critic_validation.is_approved(datatype, APPROVED)
          and critic_validation.correction_eligibility(datatype, APPROVED) == (None, "non_correctable_safety_or_origin_failure"))
    check("J Critic approval alone never approves: a Direct artifact needs VALID + STRUCTURALLY_VERIFIED too",
          not critic_validation.is_approved({"status": "VALID", "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT", "assurance": None},
                          APPROVED) and not critic_validation.is_approved(None, APPROVED))
    update, _, _ = critique(GOOD, [CASES], [K.review_reply(QUANTIFICATION=("MISMATCH", "counts every author"))],
                           **gated())
    check("J a Critic rejection writes only its critique: no REVIEW, no product status, no other state",
          set(update) <= {"constraint_critiques", "constraint_critic_error"}
          and set(only(update)) == {"constraint_id", "status", "category", "reason_code", "detail", "target", "cases",
                                    "case_results", "axis_reviews", "retrieval_request", "trace"})
    for module in (critic_module, critic_validation):
        tree = ast.parse(open(module.__file__).read())
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        text = open(module.__file__).read()
        check(f"J {os.path.basename(module.__file__)}: creates no REVIEW and sets no product status",
              not any(m and ("semantic_reviews" in m or (m in ('text2shacl.composition.review_records',)) or "review_agent" in m)
                      for m in imported)
              and not re.search(r"\"(?:semantic_reviews|product_status|REVIEW_REQUIRED|READY)\"", text))


# --- K: provenance ------------------------------------------------------------------------------------------------

def group_k():
    update, _, _ = critique(GOOD, [CASES], [K.review_reply()], **gated())
    trace = only(update)["trace"]
    scope = trace.get("review_scope") or {}
    validation = GOOD["constraint_validations"][0]
    check("K the trace says why the Critic ran, on which route, artifact version and authority, and what the "
          "deterministic validation had decided",
          scope.get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT"
          and scope.get("validation_status") == validation["status"]
          and scope.get("validation_assurance") == "STRUCTURALLY_VERIFIED"
          and scope.get("reviewed_query_sha256") == validation["artifact_query_sha256"]
          and scope.get("semantic_authority") == "ADMITTED_DIRECT_CONTRACT"
          and scope.get("direct_feature") == "QUALIFIED_VALUE_COUNT"
          and scope.get("prompt_versions") == {"cases": "constraint-critic-cases-prompt/2",
                                               "review": "constraint-critic-review-prompt/2"})
    check("K no prompt text in the trace (hashes only)",
          "You review" not in json.dumps(trace, default=str) and len(json.dumps(trace, default=str)) < 20000)


# --- L: malformed output ----------------------------------------------------------------------------------------------

def group_l():
    update, _, _ = critique(GOOD, ["not json", "not json"])
    result = only(update)
    check("L malformed case phase twice: CRITIC_OUTPUT_INVALID, never correctable",
          result["category"] == "CRITIC_OUTPUT_INVALID"
          and critic_validation.correction_eligibility(GOOD["constraint_validations"][0], result) == (None, "critic_output_invalid"))
    update, _, _ = critique(GOOD, [CASES], ["{", "{"])
    result = only(update)
    check("L malformed review phase twice: CRITIC_OUTPUT_INVALID, never correctable",
          result["category"] == "CRITIC_OUTPUT_INVALID"
          and critic_validation.correction_eligibility(GOOD["constraint_validations"][0], result) == (None, "critic_output_invalid"))
    foreign = K.review_reply()
    foreign["constraint_id"] = "C9"
    update, _, _ = critique(GOOD, [CASES], [foreign, foreign])
    check("L a review about another constraint: rejected (foreign_constraint_id), never correctable",
          only(update)["reason_code"] == "foreign_constraint_id"
          and critic_validation.correction_eligibility(GOOD["constraint_validations"][0], only(update))[0] is None)
    partial = copy.deepcopy(only(critique(GOOD, [CASES], [K.review_reply(QUANTIFICATION=("MISMATCH", "x"))])[0]))
    partial["axis_reviews"] = partial["axis_reviews"][:5]
    check("L a critique with a partial axis review never reaches the Corrector",
          critic_validation.correction_eligibility(GOOD["constraint_validations"][0], partial) == (None, "interpretation_not_accepted"))


# --- M: architecture guards -------------------------------------------------------------------------------------------

def _imports(path):
    tree = ast.parse(open(path).read())
    return {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}


def group_m():
    production = []
    for directory, _, files in os.walk(os.path.join(SRC, "text2shacl")):
        production += [os.path.join(directory, f) for f in files if f.endswith(".py")]
    check("M no production module imports evaluation code (is evaluation infrastructure)",
          not any(m.startswith("evaluation") for p in production for m in _imports(p)))
    check("M no production module reads the corpus",
          not any("critic_corpus" in open(p).read() for p in production))
    forbidden = ("text2shacl.understanding.linking.decision", "text2shacl.understanding.linking.agent", "text2shacl.understanding.linking.runner",
                 "text2shacl.understanding.target_selection.selector", "text2shacl.understanding.target_selection.runner",
                 'text2shacl.understanding.linking.factory', 'text2shacl.understanding.target_selection.factory',
                 'text2shacl.understanding.grounding.factory', 'text2shacl.understanding.grounding.node',
                 'text2shacl.generation.planning.planner', "text2shacl.understanding.grounding.grounder")
    for module in (critic_module, critic_validation):
        imported = _imports(module.__file__)
        check(f"M {os.path.basename(module.__file__)}: no edge into Linker, Target Selector, Grounder, Planner or "
              f"Direct admission",
              not imported & set(forbidden))


# --- N: the Corrector handoff -----------------------------------------------------------------------------------------

def group_n():
    from text2shacl.generation.corrector import requirement_correction
    from text2shacl.generation.validation.authority import grounding_authority
    finding = K.review_reply(QUANTIFICATION=("MISMATCH", f"counts every <{K.EX}author>, not the adult ones"))
    result = only(critique(GOOD, [CASES], [finding])[0])
    authority = grounding_authority(GOOD["constraint_grounding_inputs"][0], GOOD["ontology_contexts"][0],
                                    GOOD["semantic_groundings"][0])
    material = requirement_correction(GOOD["direct_sparql_synthesis_results"][0], authority,
                                      GOOD["ontology_contexts"][0], GOOD["semantic_groundings"][0],
                                      GOOD["constraint_validations"][0], result)
    payload = material["payload"]
    check("N handoff: artifact, decided meaning, fixed target, authorized vocabulary, validator findings, the "
          "structured critic issues (mismatched axes, frozen cases)",
          payload["current_query"] and payload["decided_meaning"] and payload["target"]["iri"] == K.EX + "Book"
          and payload["allowed_iris"] and "validator_issues" in payload
          and payload["mismatched_axes"] == ["QUANTIFICATION"] and payload["regression_cases"])
    check("N handoff: the route and the admitted Direct feature",
          payload.get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT"
          and payload.get("admitted_direct_feature") == "QUALIFIED_VALUE_COUNT")
    check("N handoff: no requirement text and no Critic free text (the decided meaning is the authority)",
          QVC["text"] not in json.dumps(payload) and "counts every" not in json.dumps(payload))
    check("N handoff: the corrected interpretation must keep the fixed target",
          material["interpretation_target"] == K.EX + "Book")


# Retired 83/149/184 historical census; current Critic contracts remain synthetic.
# --- Retired census ---------------------------------------------------------------------------------------



GROUPS = {"A": group_a, "B": group_b, "C": group_c, "D": group_d, "E": group_e, "F": group_f, "G": group_g,
          "H": group_h, "I": group_i, "J": group_j, "K": group_k, "L": group_l, "M": group_m, "N": group_n}


def main():
    for name, group in GROUPS.items():
        try:
            group()
        except Exception as exc:  # a RED group that cannot even run counts as failing, with its reason
            check(f"{group.__name__} raised {type(exc).__name__}: {exc}", False)
    print(f"\ncorpus: {getattr(group_i, 'counts', None)}")
    if "--no-mutations" not in sys.argv:
        print("\n# mutations")
        import tests.support.critic_mutations as critic_mutations
        for name, letters, caught in critic_mutations.run(GROUPS, CHECKS, QUIET):
            check(f"MUT {name} is caught by {' '.join(letters)}", caught)
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
