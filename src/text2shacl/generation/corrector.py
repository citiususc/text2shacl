"""Implementation correction for admitted Direct contracts."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, get_args

from rdflib import URIRef

from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.shacl.generation_guidance import generation_instructions, guided_messages, guided_prompt_version
from text2shacl.runtime.log import logger
from text2shacl.generation.validation.authority import constraint_terms
from text2shacl.workflows.base import Agent
from text2shacl.inference.agent_io import PROMPTS_DIR, requirement_key
from text2shacl.generation.direct_sparql.synthesis import (
    IMPLEMENTATION_CONTRACT,
    INTERPRETATION_VOCABULARY,
    OPERATIONAL_ERRORS,
    PREFLIGHT_ERRORS,
    consultation_for,
    STANDARD_QUERY_IRIS,
    InconsistentTarget,
    Preflight,
    Problems,
    Rejected,
    ask,
    authorized_term_iris,
    canonical_json,
    check_interpretation,
    check_query,
    query_evidence,
    readable_query_iris,
    context_payload,
    model_id,
    optional_text,
    decided_iris,
    cited_aliases,
    decided_term_gaps,
    implementation_constants,
    sha256_text,
    strings,
    without_mentions,
)
from text2shacl.generation.artifact_lineage import effective_result
from text2shacl.generation.validation.authority import (
    AUTHORITY_FIELD,
    ConstraintAuthority,
    grounding_authority,
)
from text2shacl.generation.critic.validation import correction_eligibility
from text2shacl.shacl.profiles import profile_failure
from text2shacl.generation.sparql.inspection import inspect_sparql_query
from text2shacl.generation.sparql.compiler import (
    artifact_query,
    build_sparql_artifact,
)
from text2shacl.shacl.target_specs import (
    configured_target_fields,
    declared_targets,
    target_spec,
)
from text2shacl.workflows.state import (
    UnrepresentableFeature,
    VALUE_DATATYPE_IRIS,
    ConstraintCorrectionError,
    ConstraintCorrectionResult,
    WorkflowState,
)
from text2shacl.inference.prompts import load_prompt_from_json
from text2shacl.config.request_sections import generation_options

CORRECTOR_PROMPT_FILE = PROMPTS_DIR / "generation/sparql_corrector.json"
# The prompt states the implementation-repair contract (the /1 text was unversioned).
CORRECTOR_PROMPT_VERSION = "constraint-corrector-prompt/3"
# What each route's semantics rests on (payload ``semantic_authority`` and trace).
DIRECT_CONTRACT = "ADMITTED_DIRECT_CONTRACT"
DIRECT_FEATURES = get_args(UnrepresentableFeature)
FAILURE_REASONS = ("correction_requires_new_evidence", "cannot_satisfy_regression_cases", "semantics_not_implementable")
_RETRYABLE = (*PREFLIGHT_ERRORS, "no_effect_correction", "invalid_addressed_ids", "decided_meaning_violation",
              "invalid_interpretation", "target_mismatch")
DECIDED_MEANING_NOTE = ("decided_meaning is authoritative: the meaning the system decided for this constraint. Repair "
                        "the implementation so that it realizes exactly that meaning. Do not reinterpret, weaken, "
                        "strengthen or replace the decided semantics: keep its focus (the target), properties, "
                        "entities, values (IRI or literal, as decided), operators, direction, counts and "
                        "quantification, negations, logical scope and, for a COMPLEX_CONDITION, its condition_text.")
_CORRECTED_KEYS = {"select_query", "used_iris", "supporting_fact_ids", "assumptions", "change_summary"}


def _authorized_terms(state, constraint_id):
    """The constraint's authorized terms, for query role checks; none when its grounding input is absent."""
    found = next((g for g in state.get(AUTHORITY_FIELD) or [] if g["constraint_id"] == constraint_id), None)
    return constraint_terms(found) if found else ()


class _CorrectionPreflight(Preflight):
    """A reply against its own contract: the shared query checks, a query that
    actually changed, no assumption, addressed ids that exist."""

    outcome_keys = {"CORRECTED": _CORRECTED_KEYS, "FAILED": {"reason_code", "detail"}}
    # What the correction addresses is known to code (the issue codes, the failing cases): the model may say it,
    # checked against those closed lists, but never has to.
    optional_keys = {"CORRECTED": {"addressed_issue_codes", "addressed_case_ids"}}

    def __init__(self, constraint_id, authorized, facts, original_query, issue_codes, case_ids,
                 decided=None, interpretation_target=None, target_class=None, failing_case_ids=(),
                 original_interpretation=None, interpretation_only=False, values=(), query_checks=None):
        super().__init__(constraint_id)
        # IRIs the query may name as values only (supplementary IRIs): never an interpretation's path property.
        self.values = set(values)
        self.query_checks = query_checks or query_evidence(meaning=decided[0] if decided else None,
                                                        value_iris=values)
        self.failing_case_ids = list(failing_case_ids)
        # A SEMANTIC_MISMATCH whose frozen cases all pass may be a wrong claim about a right query: the query may
        # then stay as it is when the interpretation is corrected (never an invented no-op change).
        self.original_interpretation, self.interpretation_only = original_interpretation, interpretation_only
        self.authorized, self.facts = authorized, facts
        self.original_query, self.issue_codes, self.case_ids = original_query, set(issue_codes), set(case_ids)
        # ``decided``: (meaning, target, extra allowed IRIs, context facts) when the query must keep the decided
        # meaning's terms (a direct artifact); ``interpretation_target``: a corrected interpretation is required.
        self.decided, self.interpretation_target = decided, interpretation_target
        self.target_class = target_class
        if interpretation_target:
            self.outcome_keys = {**self.outcome_keys, "CORRECTED": _CORRECTED_KEYS | {"interpretation"}}

    def corrected(self, data) -> dict:
        declared = strings(data["used_iris"], "used_iris")
        fact_ids = strings(data["supporting_fact_ids"], "supporting_fact_ids")
        problems = Problems()  # every independent problem of the correction at once
        if strings(data["assumptions"], "assumptions"):
            problems.add("unverified_assumption", "assumptions must be empty: a correction cannot rest on one")
        used = problems.check(check_query, data["select_query"], declared, fact_ids, self.authorized | self.values,
                              self.facts, target_class=self.target_class, **self.query_checks)
        interpretation_only = False
        if data["select_query"] == self.original_query:
            if self.interpretation_only and not self.failing_case_ids and self.interpretation_target \
                    and data.get("interpretation") not in (None, self.original_interpretation):
                interpretation_only = True  # the query was right: only its interpretation is corrected
            else:
                problems.add("no_effect_correction", "the corrected query is identical to the current one" + (
                    "; when every regression case already passes and only the interpretation was wrong, keep the "
                    "query and correct the interpretation" if self.interpretation_only else ""))
        if self.decided and used is not None:  # the decided meaning's terms: none left out, none replaced or added
            meaning, target, extra, facts = self.decided
            _, missing, foreign = decided_term_gaps(used, meaning, target, extra, cited_aliases(facts, fact_ids))
            if missing or foreign:
                problems.add("decided_meaning_violation",
                             "the query must keep the decided meaning's terms: "
                             + "; ".join(part for part in (
                                 f"left out {', '.join(sorted(missing))}" if missing else "",
                                 f"not in the decided meaning {', '.join(sorted(foreign))}" if foreign else "")
                                 if part))
        # Optional claims, each from its closed list; by default, every issue code and every failing case.
        issues = problems.check(strings, data.get("addressed_issue_codes", sorted(self.issue_codes)),
                                "addressed_issue_codes")
        cases = problems.check(strings, data.get("addressed_case_ids", self.failing_case_ids), "addressed_case_ids")
        if issues is not None and cases is not None:
            unknown = sorted(set(issues) - self.issue_codes) + sorted(set(cases) - self.case_ids)
            if unknown:
                problems.add("invalid_addressed_ids", "addressed_issue_codes must come from issue_codes "
                             f"({', '.join(sorted(self.issue_codes)) or 'none'}) and addressed_case_ids from "
                             f"regression_cases ({', '.join(sorted(self.case_ids)) or 'none'}); not: "
                             f"{', '.join(unknown)} — or leave them out")
        if not isinstance(data["change_summary"], str) or not data["change_summary"].strip():
            problems.add("invalid_schema", "change_summary must be a non-empty string")
        interpretation = None
        if self.interpretation_target:
            interpretation = problems.check(
                check_interpretation, data["interpretation"], target=self.interpretation_target,
                authorized=self.authorized,
                used=set(used) if used is not None else readable_query_iris(data["select_query"]))
        problems.raise_any()
        result = {"status": "CORRECTED", "query": data["select_query"], "used_iris": used,
                  "supporting_fact_ids": fact_ids, "addressed_issue_codes": issues,
                  "addressed_case_ids": cases, "change_summary": data["change_summary"],
                  "interpretation_only": interpretation_only}
        if self.interpretation_target:
            result["interpretation"] = interpretation
        return result

    def failed(self, data) -> dict:
        if data["reason_code"] not in FAILURE_REASONS:
            raise Rejected("invalid_schema", f"reason_code must be one of {', '.join(FAILURE_REASONS)}")
        return {"status": "FAILED", "reason_code": data["reason_code"],
                "detail": optional_text(data["detail"], "detail")}


def _issues(validation) -> List[dict]:
    return [{key: issue[key] for key in ("layer", "code", "severity", "expression_path", "detail")}
            for issue in validation["issues"]]


def decided_meaning(grounding) -> dict:
    """The decided meaning as every correction receives it: the grounding's
    SemanticConstraint (focus and expression; mention ids dropped, they point
    into the requirement text). Raises InconsistentTarget without one: a
    post-grounding correction never re-decides the meaning."""
    meaning = (grounding or {}).get("semantic_constraint")
    if not meaning:
        raise InconsistentTarget("a correction after grounding without its decided meaning")
    return {"semantic_constraint": without_mentions({key: meaning[key] for key in ("constraint_id", "focus",
                                                                                  "expression")}),
            "note": DECIDED_MEANING_NOTE}


PROFILE_NOTE = ("SHACL-for-SHACL validation profiles regulate HOW the shapes are written, never WHAT they mean. "
                "Rewrite the implementation so that it satisfies them while realizing exactly the decided meaning "
                "(same focus, target, paths, operators, counts, quantification, negation, scope, values and term "
                "kinds). If that is impossible without changing the meaning, answer FAILED with "
                "semantics_not_implementable.")


def _profile_findings(validation) -> dict:
    """The failed profile verdict (each violation: profile, focus node, shape, component, message and the
    responsible fragment), when one motivated the correction."""
    report = validation.get("profile_validation")
    if not report or report.get("status") == "PASS":
        return {}
    return {"shacl_profile_findings": {"scope": report["scope"], "profile_ids": report["profile_ids"],
                                       "violations": report["violations"], "note": PROFILE_NOTE}}


def _validation_findings(validation) -> dict:
    """What the validation that motivated the correction found."""
    issues = _issues(validation)
    return {"validator_issues": issues, "issue_codes": sorted({issue["code"] for issue in issues}),
            "validation": {key: validation.get(key) for key in ("status", "assurance", "generation_mode")},
            **_profile_findings(validation)}


def _direct_evidence(direct, authority: ConstraintAuthority, context, grounding):
    """A direct artifact's target and allowlists, as the synthesizer had them: (target, the IRIs it may name as
    terms, those it may name as values only, the decided-terms check's inputs)."""
    target, problem = authority.target, authority.problem
    if target is None:
        raise InconsistentTarget(f"a direct artifact without an authoritative target ({problem})")
    meaning = grounding["semantic_constraint"]
    authorized, values = authority.split(authorized_term_iris(direct))
    decided = (meaning, target["iri"], authorized_term_iris(direct), context["facts"])
    return target, authorized, values, decided


def _direct_allowed(authority: ConstraintAuthority, meaning, direct) -> dict:
    allowed = {"target_and_resolved_mentions": sorted(authority.terms),
               # A supplementary IRI is no ontology term: it is listed with the authorized terms.
               "from_decided_meaning": sorted(decided_iris(meaning) - authority.value_iris),
               "standard_vocabulary": sorted(STANDARD_QUERY_IRIS - {authority.target["iri"]})}
    if authorized_term_iris(direct):  # only then: otherwise the section is absent
        allowed["from_authorized_terms"] = sorted(authorized_term_iris(direct))
    return allowed


def _frozen_cases(critique) -> List[dict]:
    """The Critic's frozen cases as the Corrector receives them: id, data, expected and actual outcome, axes. Never
    their description: Critic prose is explanation, not authority, like its free-form detail."""
    return [{"case_id": r["case_id"], "expected": "CONFORMS" if r["expected"] == "SHOULD_CONFORM" else "VIOLATES",
             "actual": r["actual"], "passed": r["passed"], "materialized": r["materialized"], "axes": r["axes"],
             "data_triples": r["data_triples"]} for r in critique["case_results"]]


def requirement_correction(direct, authority: ConstraintAuthority, context, grounding, validation, critique,
                           texts=()) -> dict:
    """FROM_REQUIREMENT: the admitted Direct contract (authoritative: the admitted
    feature, the decided meaning, the fixed target, the authorized terms), the
    synthesizer's interpretation with the critic's axis verdicts, the current
    query, the critic's frozen cases (data, expected, actual, axes — no
    requirement quotes, no case prose, no free-form detail) and the evidence.
    No requirement text, no Direct phrase, no domain context (``texts``, the
    constraint's own source requirement, only names a CHECK_DIGIT algorithm for
    its implementation constants). A grounding without an admitted feature has
    no Direct contract: inconsistent state, never corrected. After an
    IMPLEMENTATION_DEFECT the interpretation was accepted and only the query is
    repaired; after a SEMANTIC_MISMATCH the query and the interpretation are
    repaired to realize the decided meaning. After the validator rejected the
    meaning's terms (DECIDED_TERMS, no critique yet) the expected, missing and
    foreign terms are given and the query and the interpretation are repaired.
    After a SHACL-for-SHACL profile failed an approved artifact
    (SHACL_PROFILE) the interpretation stands, the profile findings are given,
    the critic's frozen cases are the regression suite and only the query is
    repaired."""
    meaning = decided_meaning(grounding)  # raises InconsistentTarget without one
    feature = (grounding.get("reason") or {}).get("feature")
    if grounding.get("status") != "DIRECT_SYNTHESIS_REQUIRED" or feature not in DIRECT_FEATURES \
            or meaning["semantic_constraint"]["expression"].get("kind") != "COMPLEX_CONDITION":
        raise InconsistentTarget("a direct artifact without an admitted Direct contract (feature and COMPLEX_CONDITION)")
    target, authorized, values, decided = _direct_evidence(direct, authority, context, grounding)
    mentions = authority.mentions
    issues = _issues(validation)
    if profile_failure(validation):  # approved, then a profile failed: the critique's frozen cases still hold
        kind = "SHACL_PROFILE"
        specific = {"accepted_interpretation": direct["interpretation"], **_profile_findings(validation)}
        regression = _frozen_cases(critique)
        codes = {issue["code"] for issue in issues}
    elif validation.get("status") == "INVALID":  # the validator rejected its terms: there is no critique yet
        kind = "DECIDED_TERMS"
        named = set(inspect_sparql_query(artifact_query(direct["artifact"]) or "")["iris"])
        required, missing, foreign = decided_term_gaps(
            named, grounding["semantic_constraint"], target["iri"], authorized_term_iris(direct),
            cited_aliases(context["facts"], direct.get("supporting_fact_ids")))
        specific = {"claimed_interpretation": direct["interpretation"],
                    "decided_terms": {"expected": sorted(required), "missing": sorted(missing),
                                      "foreign": sorted(foreign)}}
        regression, codes = [], {issue["code"] for issue in issues}
    else:
        kind = "SEMANTIC_MISMATCH" if critique.get("category") == "SEMANTIC_MISMATCH" else "IMPLEMENTATION_DEFECT"
        verdicts = [{"axis": r["axis"], "verdict": r["verdict"]} for r in critique["axis_reviews"]]
        specific = ({"claimed_interpretation": direct["interpretation"], "axis_verdicts": verdicts,
                     "mismatched_axes": [v["axis"] for v in verdicts if v["verdict"] == "MISMATCH"]}
                    if kind == "SEMANTIC_MISMATCH"
                    else {"accepted_interpretation": direct["interpretation"], "accepted_axis_verdicts": verdicts})
        regression = _frozen_cases(critique)
        codes = {issue["code"] for issue in issues} | {critique["reason_code"]}
    payload = {
        "constraint_id": direct["constraint_id"], "semantic_authority": DIRECT_CONTRACT, "correction_kind": kind,
        # The route and the admitted Direct feature (its local phrase is requirement text: never here).
        "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT", "admitted_direct_feature": feature,
        "target": {"iri": target["iri"], "origin": target["origin"], **configured_target_fields(target),
                   "mention_id": target["mention_id"],
                   "supporting_fact_ids": target["supporting_fact_ids"]},
        "decided_meaning": meaning, **specific,
        "current_query": artifact_query(direct["artifact"]), "validator_issues": issues,
        "issue_codes": sorted(codes),
        "regression_cases": regression,
        "failing_case_ids": [c["case_id"] for c in regression if c["materialized"] and c["passed"] is False],
        "resolved_entities": [{key: m[key] for key in ("mention_id", "iri", "kind")} for m in mentions],
        "allowed_iris": _direct_allowed(authority, grounding["semantic_constraint"], direct),
        "datatype_iris": VALUE_DATATYPE_IRIS,
        "context": context_payload(context), "implementation_contract": IMPLEMENTATION_CONTRACT,
        "failure_reasons": list(FAILURE_REASONS)}
    constants = implementation_constants(grounding, texts)
    if constants:  # A CHECK_DIGIT whose requirement names its algorithm; that algorithm's constants only
        payload["implementation_constants"] = {
            **constants, "note": "Constants the named algorithm's implementation needs. Never compare one directly "
                                 "with a data value: that would be a new domain condition."}
    if "claimed_interpretation" in specific:  # the interpretation is corrected too: its closed values, explained
        payload["interpretation_vocabulary"] = INTERPRETATION_VOCABULARY
    return {"payload": payload, "authorized": authorized, "values": values,
            "artifact": direct["artifact"], "target": target_spec(target["kind"], target["iri"]), "decided": decided,
            "implementation_constants": constants,
            # The interpretation is repaired only when it was not accepted as it stands.
            "interpretation_target": target["iri"] if kind not in ("IMPLEMENTATION_DEFECT", "SHACL_PROFILE") else None}


def _result(constraint_id, status, **fields) -> ConstraintCorrectionResult:
    result = {"constraint_id": constraint_id, "status": status, "route": None, "artifact": None, "reason_code": None,
              "detail": None, "change_summary": None, "used_iris": [], "supporting_fact_ids": [],
              "assumptions": [], "trace": None}
    result.update(fields)
    return result


class CorrectorAgent(Agent[WorkflowState]):
    """Validation results -> one correction result each, in the same order. One
    model call per eligible artifact, plus at most one after a rejected reply;
    none otherwise. Reads ``constraint_validations``, ``constraint_critiques``,
    ``constraint_corrections`` (an earlier correction), the synthesis results,
    plans, groundings, ``constraint_grounding_inputs`` (each constraint's authority),
    contexts, and from the request only the shape namespace, prefix and
    requirement identity."""

    name = "corrector"
    # The request's shared generation block: set from the state at each call, None
    # without generation guidance, which leaves every prompt exactly as it is.
    _guidance = None

    def __init__(self, model, context_port=None):
        self.model = model
        self.context_port = context_port  # Ontology Context on demand (``ontology_context_consultation``), or None
        self._prompt = load_prompt_from_json(CORRECTOR_PROMPT_FILE, "correct")
        self._format_retry_prompt = load_prompt_from_json(CORRECTOR_PROMPT_FILE, "format_retry")
        self.prompt_sha256 = hashlib.sha256(CORRECTOR_PROMPT_FILE.read_bytes()).hexdigest()
        self.prompt_version = CORRECTOR_PROMPT_VERSION

    def __call__(self, state: WorkflowState) -> dict:
        self._guidance = generation_instructions(state)
        validations, request = state.get("constraint_validations"), state.get("request")
        if validations is None or request is None:
            return self._failed("missing_input", "the state lacks validation results or the request", None)
        priors: Dict[str, dict] = {}
        for prior in state.get("constraint_corrections") or []:
            if prior["constraint_id"] in priors:
                return self._failed("duplicate_correction", "two corrections for one constraint",
                                    prior["constraint_id"])
            priors[prior["constraint_id"]] = prior
        ids = [v["constraint_id"] for v in validations]
        duplicate = next((i for i in ids if ids.count(i) > 1), None)
        if duplicate:
            return self._failed("duplicate_correction", "two validation results for one constraint", duplicate)
        critiques = {c["constraint_id"]: c for c in state.get("constraint_critiques") or []}
        results: List[ConstraintCorrectionResult] = []
        for validation in validations:
            constraint_id = validation["constraint_id"]
            prior = priors.get(constraint_id)
            in_force = prior if prior is not None and prior.get("artifact") is not None else None
            route, reason = correction_eligibility(validation, critiques.get(constraint_id))
            if route is None:
                # Nothing to repair: an earlier correction stays the one in force.
                results.append({**in_force, "status": "NOT_APPLICABLE", "reason_code": reason, "detail": None}
                               if in_force else _result(constraint_id, "NOT_APPLICABLE", reason_code=reason))
                continue
            try:
                material = self._material(state, route, validation, critiques.get(constraint_id), in_force)
                if material is None:
                    return self._failed("inconsistent_state", f"an eligible {route} correction without its inputs",
                                        constraint_id)
                material = {**material, "terms": _authorized_terms(state, constraint_id)}
                result, error = self._correct(constraint_id, route, validation, material, request, in_force)
            except InconsistentTarget as exc:
                return self._failed("inconsistent_state", str(exc), constraint_id)
            except Exception as exc:
                return self._failed("internal_corrector_error", f"{type(exc).__name__}: {exc}", constraint_id)
            if error:
                return self._failed(error["type"], error["message"], constraint_id)
            results.append(result)
            logger.info(f"[correct] {constraint_id} {route} {result['status']}"
                        f"{' (' + result['reason_code'] + ')' if result['reason_code'] else ''}")
        return {"constraint_corrections": results}

    def _material(self, state, route, validation, critique, in_force=None) -> Optional[dict]:
        """What one correction works from: the artifact in force (``in_force``,
        an earlier correction's, else the generated one) and its evidence."""
        constraint_id = validation["constraint_id"]

        def find(key):
            return next((item for item in state.get(key) or [] if item["constraint_id"] == constraint_id), None)

        context, grounding = find("ontology_contexts"), find("semantic_groundings")
        if grounding is None:  # every correction follows the grounding that decided the meaning
            return None
        # The route stays the artifact's own: FROM_REQUIREMENT only for an admitted Direct artifact. Any other
        # pairing is an inconsistent state, never a reroute.
        if route != "FROM_REQUIREMENT":
            return None
        direct, record = find("direct_sparql_synthesis_results"), find(AUTHORITY_FIELD)
        if None in (direct, record, context) or direct["status"] != "GENERATED":
            return None
        direct = effective_result(direct, in_force)
        authority = grounding_authority(record, context, grounding)
        # The constraint's OWN source requirement (never the whole request, never the Decomposer's paraphrase: B2) and
        # the domain context: preflight evidence for literals, as the Direct Synthesizer had it — never model input.
        constraint = find("constraints") or {}
        request = state.get("request")
        texts = (constraint.get("source_requirement"), getattr(request, "domain_context", None))
        material = requirement_correction(direct, authority, context, grounding, validation, critique, texts)
        return {**material, "texts": texts}

    def _correct(self, constraint_id, route, validation, material, request, in_force=None):
        """One correction of the artifact in force, or a backend error (the only
        one not turned into a result). FAILED keeps an earlier correction in
        force: its artifact, IRIs, facts and interpretation are carried forward."""
        payload, artifact = material["payload"], material["artifact"]
        text = canonical_json(payload)
        original = artifact_query(artifact)
        lineage = list((in_force or {}).get("trace", {}).get("lineage") or [sha256_text(original)])
        check = _CorrectionPreflight(constraint_id, material["authorized"],
                                     {fact["fact_id"] for fact in payload["context"]["facts"]}, original,
                                     payload["issue_codes"], [c["case_id"] for c in payload["regression_cases"]],
                                     material["decided"], material["interpretation_target"],
                                     target_class=material["target"]["iri"] if material["target"]["kind"] == "CLASS"
                                     else None, failing_case_ids=payload["failing_case_ids"],
                                     original_interpretation=payload.get("claimed_interpretation"),
                                     interpretation_only=payload.get("correction_kind") == "SEMANTIC_MISMATCH",
                                     values=material.get("values", ()),
                                     query_checks=query_evidence(
                                         texts=material.get("texts", ()),
                                         values=[v.value for v in request.supplementary_values] +
                                                [dict(c.answer) for c in request.semantic_clarifications],
                                         meaning=payload["decided_meaning"]["semantic_constraint"], context=payload["context"],
                                         target=material["target"], value_iris=material.get("values", ()),
                                         terms=material.get("terms", ()),
                                         implementation=material.get("implementation_constants")))
        consultation = consultation_for(self.context_port, self.name, constraint_id, material["authorized"],
                                        (entity["iri"] for entity in payload["context"]["entities"]), self.model,
                                        note="You repair an implementation: what you learn changes no meaning, no "
                                             "focus and no authorized term.")
        with call_provenance.prompt(guided_prompt_version(CORRECTOR_PROMPT_VERSION, self._guidance)):
            reply, error = ask(self.model, guided_messages(self._prompt.format_messages(payload=text), self._guidance), check,
                               self._format_retry_prompt, "correct", retry_on=_RETRYABLE, consultation=consultation)
        if error and error["type"] in OPERATIONAL_ERRORS:
            return None, error
        verdicts = payload.get("accepted_axis_verdicts") or payload.get("axis_verdicts") or []
        trace = {"model": model_id(self.model), "prompt_version": CORRECTOR_PROMPT_VERSION,
                 "prompt_sha256": self.prompt_sha256, "input_sha256": sha256_text(text),
                 # implementation repair provenance: the authority the repair answered to, the artifact's own (origin) generation
                 # mode — which the corrected artifact keeps —, and which correction of this constraint it is. A
                 # format retry inside one correction counts in attempt_count, never as a round.
                 "semantic_authority": payload["semantic_authority"], "generation_mode": artifact["generation_mode"],
                 "correction_round": len(lineage),
                 **({"admitted_direct_feature": payload["admitted_direct_feature"]}
                    if payload.get("admitted_direct_feature") else {}),
                 **({"implementation_constants": material["implementation_constants"]["algorithm"]}
                    if material.get("implementation_constants") else {}),
                 "attempt_count": check.attempts, "preflight_codes": list(check.codes),
                 "correction_of_query_sha256": sha256_text(original), "corrected_query_sha256": None,
                 "addressed_issue_codes": [], "addressed_case_ids": [],
                 # What the correction answered to, and the meaning it had to keep.
                 "decided_meaning_sha256": sha256_text(canonical_json(payload["decided_meaning"])),
                 "motivated_by": {"validation_status": validation.get("status"),
                                  "validation_failures": sorted({c["code"] for c in validation.get("checks") or []
                                                                 if c["status"] == "FAIL"}),
                                  "critique_category": payload.get("correction_kind"),
                                  "issue_codes": payload["issue_codes"],
                                  "accepted_axes": [v["axis"] for v in verdicts if v["verdict"] == "MATCH"],
                                  "mismatched_axes": [v["axis"] for v in verdicts if v["verdict"] == "MISMATCH"],
                                  "failing_case_ids": payload["failing_case_ids"]}}
        trace["lineage"] = lineage
        failure = (("invalid_correction_response", f"{error['type']}: {error['message']}") if error
                   else (reply["reason_code"], reply["detail"]) if reply["status"] == "FAILED" else None)
        if failure:  # every reply was rejected by the preflight, or the model answered FAILED
            if in_force:
                return {**in_force, "status": "FAILED", "route": route, "reason_code": failure[0],
                        "detail": failure[1], "trace": trace}, None
            return _result(constraint_id, "FAILED", route=route, reason_code=failure[0], detail=failure[1],
                           trace=trace), None
        generation = generation_options(request.options)
        corrected = build_sparql_artifact(constraint_id, material["target"], reply["query"],
                                          artifact["generation_mode"], artifact["planning_reasons"],
                                          generation.get("shape_namespace") or "", requirement_key(request),
                                          generation.get("shape_prefix") or None)
        root = URIRef(artifact["root_shape_iri"])
        if corrected["root_shape_iri"] != artifact["root_shape_iri"] \
                or declared_targets(corrected["graph"], root) != declared_targets(artifact["graph"], root):
            raise InconsistentTarget("the corrected artifact would not keep the original root and target")
        trace.update(corrected_query_sha256=sha256_text(reply["query"]), lineage=lineage + [sha256_text(reply["query"])],
                     addressed_issue_codes=reply["addressed_issue_codes"],
                     addressed_case_ids=reply["addressed_case_ids"], interpretation_only=reply["interpretation_only"])
        result = _result(constraint_id, "CORRECTED", route=route, artifact=corrected,
                         change_summary=reply["change_summary"], used_iris=reply["used_iris"],
                         supporting_fact_ids=reply["supporting_fact_ids"], trace=trace)
        if "interpretation" in reply:  # a SEMANTIC_MISMATCH repair: the interpretation the critic reviews again
            result["interpretation"] = reply["interpretation"]
        return result, None

    @staticmethod
    def _failed(error_type: str, message: str, constraint_id: Optional[str]) -> dict:
        error: ConstraintCorrectionError = {"type": error_type, "message": message, "constraint_id": constraint_id}
        logger.warn(f"[correct] failed ({constraint_id or 'all constraints'}): {error_type}: {message}")
        return {"constraint_corrections": [], "constraint_correction_error": error}
