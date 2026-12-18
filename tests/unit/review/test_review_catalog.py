"""REVIEWS-B, the ReviewCatalog: kinds, typed parameter schemas, the candidate validator, OTHER, identities, the internal
comment, the classification tables, the fallback templates and the validation of a final comment. Pure, no model.
-8, 11-13.

    python tests/unit/review/test_review_catalog.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.understanding.grounding import semantic_completion as sc# noqa: E402
from text2shacl.review import semantic_reviews as sr# noqa: E402

CHECKS = []
EX = "http://example.org/lib#"
TEXT = "Every Book must have an emergency contact of at least 18 years."
KNOWN = {EX + "contactPhone", EX + "contactEmail", EX + "Book", EX + "age"}
PREFIXES = {"ex": EX}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def refused(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError:
        return True
    return False


def term(iri, label=None):
    return {"iri": iri, "label": label}


def candidate(kind="TERM_MAPPING", params=None, comment=None, sources=None, cid="C1", number=1):
    params = params if params is not None else {
        "selected_term": term(EX + "contactPhone", "contact phone"), "role": "property", "selection_basis": "BEST_EFFORT",
        "source": "ONTOLOGY_SUPPORTED", "mention": {"mention_id": "C1.M2", "text": "emergency contact"}}
    sources = sources if sources is not None else [{"type": "assumption", "ref": "SA:C1:1"}]
    return {"candidate_id": f"RC:{cid}:{number}", "constraint_id": cid, "kind": kind, "params": params, "comment": comment,
            "sources": sources, "issue_key": sr.issue_key(cid, kind, params, sources)}


def valid(value, **kwargs):
    kwargs.setdefault("constraint_text", TEXT)
    kwargs.setdefault("known_terms", KNOWN)
    return sr.validate_review_candidate(value, **kwargs)


def rejected(value, **kwargs):
    kwargs.setdefault("constraint_text", TEXT)
    kwargs.setdefault("known_terms", KNOWN)
    return refused(sr.validate_review_candidate, value, **kwargs)


def catalog():
    check("the catalog is exactly the seven review kinds",
          sr.REVIEW_KINDS == ("TERM_MAPPING", "TARGET_SELECTION", "VALUE_ASSUMPTION", "UNREPRESENTED_MENTION",
                              "INTERPRETATION", "UNVERIFIED_IMPLEMENTATION", "OTHER"))
    good = candidate()
    check("a known kind with its exact params is accepted", valid(good) == good)
    params = dict(good["params"])
    del params["role"]
    check("a missing required param is rejected", rejected(candidate(params=params)))
    check("an extra param is rejected", rejected(candidate(params={**good["params"], "confidence": 0.9})))
    check("a wrongly typed or out-of-enum param is rejected",
          rejected(candidate(params={**good["params"], "role": "verb"}))
          and rejected(candidate(params={**good["params"], "source": "GUESS"}))
          and rejected(candidate(params={**good["params"], "selected_term": EX + "contactPhone"})))
    check("an unknown kind is rejected", rejected({**good, "kind": "SEVERITY"}))
    check("an IRI outside the catalog and standard vocabulary is rejected",
          rejected(candidate(params={**good["params"], "selected_term": term(EX + "invented")})))
    check("a mention not written in the constraint is rejected",
          rejected(candidate(params={**good["params"], "mention": {"mention_id": None, "text": "safety officer"}})))
    check("a specific kind accepts an optional internal comment, bounded to 500 characters",
          valid(candidate(comment="No exact property exists.")) and rejected(candidate(comment="x" * 501)))
    check("an issue_key that does not match the recomputed one is rejected", rejected({**good, "issue_key": "0" * 64}))
    # sources are provenance — every one kept, no count cap (nine are valid).
    check("sources are non-empty and typed, never capped",
          rejected(candidate(sources=[])) and valid(candidate(sources=[{"type": "assumption", "ref": f"SA:C1:{n}"}
                                                                       for n in range(1, 10)]))
          and rejected(candidate(sources=[{"type": "rumour", "ref": "x"}])))
    # No whole-candidate size cap at admission; an oversized field is rejected by its own bound.
    check("an oversized field is rejected by its own bound (a 20 000-character label)",
          rejected(candidate(comment=None, params={**good["params"], "selected_term": term(EX + "contactPhone", "l" * 20000)})))


def conditional():
    def interp(**params):
        return candidate("INTERPRETATION", {"source": "MODEL_INFERENCE", **params})
    check("INTERPRETATION AUTOMATIC_ALTERNATIVE needs its alternative, and only it may carry one",
          valid(interp(reason="AUTOMATIC_ALTERNATIVE", alternative={"alternative_id": "I1", "count": 2, "meaning_sha256": "a" * 64}))
          and rejected(interp(reason="AUTOMATIC_ALTERNATIVE"))
          and rejected(interp(reason="AUTOMATIC_ALTERNATIVE", alternative={"alternative_id": "I1", "count": 2}))
          and rejected(interp(reason="UNSETTLED_GAP", gap_kind="MISSING_VALUE", alternative={"alternative_id": "I1", "count": 2, "meaning_sha256": "a" * 64})))
    check("UNSETTLED_GAP needs gap_kind; DETERMINISTIC_FALLBACK needs property",
          valid(interp(reason="UNSETTLED_GAP", gap_kind="MISSING_VALUE")) and rejected(interp(reason="UNSETTLED_GAP"))
          and valid(interp(reason="DETERMINISTIC_FALLBACK", property=term(EX + "contactPhone")))
          and rejected(interp(reason="DETERMINISTIC_FALLBACK")))
    mention = {"mention_id": "C1.M2", "text": "emergency contact"}
    check("UNREPRESENTED_MENTION LINKED_PROPERTY_UNUSED needs its linked term; the other reason forbids it",
          valid(candidate("UNREPRESENTED_MENTION", {"mention": mention, "reason": "LINKED_PROPERTY_UNUSED",
                                                    "linked_term": term(EX + "contactPhone")}))
          and rejected(candidate("UNREPRESENTED_MENTION", {"mention": mention, "reason": "LINKED_PROPERTY_UNUSED"}))
          and rejected(candidate("UNREPRESENTED_MENTION", {"mention": mention, "reason": "UNRESOLVED_MENTION_DISMISSED",
                                                           "linked_term": term(EX + "contactPhone")})))
    check("VALUE_ASSUMPTION types its value; TARGET_SELECTION its target and strategy",
          valid(candidate("VALUE_ASSUMPTION", {"value": {"lexical_form": "18", "datatype": "INTEGER"},
                                               "value_basis": "RESOLVED_GAP_VALUE", "source": "MODEL_INFERENCE"}))
          and rejected(candidate("VALUE_ASSUMPTION", {"value": {"lexical_form": "18", "datatype": "NUMBERISH"},
                                                      "value_basis": "RESOLVED_GAP_VALUE", "source": "MODEL_INFERENCE"}))
          and valid(candidate("TARGET_SELECTION", {"target": {"kind": "CLASS", "iri": EX + "Book", "label": "Book"},
                                                   "strategy": "T2", "source": "ONTOLOGY_SUPPORTED"}))
          and rejected(candidate("TARGET_SELECTION", {"target": {"kind": "CLASS", "iri": EX + "Book", "label": "Book"},
                                                      "strategy": "T9", "source": "ONTOLOGY_SUPPORTED"})))
    check("UNVERIFIED_IMPLEMENTATION needs non-empty, unique failed checks from its closed list",
          valid(candidate("UNVERIFIED_IMPLEMENTATION", {"failed_checks": ["CRITIC_REJECTED"], "implementation": "SPARQL",
                                                        "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT",
                                                        "critic_axes": ["PATHS"]},
                          sources=[{"type": "critique", "ref": "C1"}]))
          and rejected(candidate("UNVERIFIED_IMPLEMENTATION", {"failed_checks": [], "implementation": "SPARQL",
                                                               "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT"}))
          and rejected(candidate("UNVERIFIED_IMPLEMENTATION", {"failed_checks": ["FELT_WRONG"], "implementation": "SPARQL",
                                                               "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT"})))


def other():
    unknown = [{"type": "assumption", "ref": "SA:C1:7"}]
    check("OTHER requires a comment and accepts no params",
          valid(candidate("OTHER", {}, comment="Unclassified assumption.", sources=unknown), assumption_origins={"SA:C1:7": None})
          and rejected(candidate("OTHER", {}, sources=unknown), assumption_origins={"SA:C1:7": None})
          and rejected(candidate("OTHER", {"mention": {"mention_id": None, "text": "emergency contact"}}, comment="x",
                                 sources=unknown), assumption_origins={"SA:C1:7": None}))
    check("OTHER is refused when a specific kind applies: an assumption with a known origin, a classified reason",
          rejected(candidate("OTHER", {}, comment="x", sources=[{"type": "assumption", "ref": "SA:C1:1"}]),
                   assumption_origins={"SA:C1:1": "BEST_EFFORT_TERM"})
          and rejected(candidate("OTHER", {}, comment="x", sources=[{"type": "review_reason", "ref": "CRITIC/semantic_mismatch"}]))
          and rejected(candidate("OTHER", {}, comment="x", sources=[{"type": "critique", "ref": "C1"}])))
    check("  ... and accepted only for an unclassified source",
          valid(candidate("OTHER", {}, comment="x", sources=[{"type": "review_reason", "ref": "NEW_STAGE/new_code"}])))


def tables():
    mapped = {origin: sr.ORIGIN_REVIEWS[origin][0] for origin in sc.ASSUMPTION_ORIGINS if origin in sr.ORIGIN_REVIEWS}
    check("every assumption origin maps to a specific kind, never OTHER", set(mapped) == set(sc.ASSUMPTION_ORIGINS)
          and "OTHER" not in mapped.values() and set(sr.ORIGIN_REVIEWS) == set(sc.ASSUMPTION_ORIGINS))
    consistent = {"TERM": {"TERM_MAPPING"}, "TARGET": {"TARGET_SELECTION"}, "VALUE": {"VALUE_ASSUMPTION"},
                  "INTERPRETATION": {"INTERPRETATION", "UNREPRESENTED_MENTION"}}
    check("  ... consistently with the assumption kind",
          all(mapped[o] in consistent[k] for o, k in sc.ASSUMPTION_ORIGINS.items()))
    check("the same structured issue maps to the same kind and key, twice",
          candidate() == candidate() and sr.issue_key("C1", "TERM_MAPPING", candidate()["params"], [])
          == sr.issue_key("C1", "TERM_MAPPING", candidate()["params"], [{"type": "assumption", "ref": "SA:C1:9"}]))
    for stage, code in (("VALIDATOR", "missing_term"), ("CRITIC", "semantic_mismatch"), ("CORRECTOR", "correction_exhausted"),
                        ("BEST_ARTIFACT", "earlier_version_selected"), ("COMPLETION", "semantic_assumption"),
                        ("HITL_DRAFT_FALLBACK", "hitl_draft"), ("SHACL_PROFILE", "shacl_profile_violation"),
                        ("FINAL_VALIDATION", "x"), ("DECOMPOSITION", "NOT_SHACL_EXPRESSIBLE"),
                        ("SYSTEM", "backend"), ("INTEGRATION", "shape_iri_collision"), ("STRUCTURE", "x"),
                        ("GENERATION", "no_artifact"), ("GROUNDING", "grounding_no_target"), ("LINKING", "x"),
                        ("TARGET_SELECTION", "x"), ("CONTEXT", "x"), ("AUTOMATIC_CHECKS", "not_approved"),
                        ("EXECUTION", "stopped"), ("COMPLETION", "external_term_not_in_ontology"),
                        ("COMPLETION", "unrecorded_material_decisions")):
        if sr.classify_reason(stage, code) is None:
            check(f"review reason {stage}/{code} is classified", False)
    check("every review reason the pipeline writes is classified; an unknown one is not (it becomes OTHER)",
          sr.classify_reason("VALIDATOR", "anything") == "IMPLEMENTATION"
          and sr.classify_reason("COMPLETION", "semantic_assumption") == "DUPLICATE"
          and sr.classify_reason("SHACL_PROFILE", "x") == "WARNING" and sr.classify_reason("NEW_STAGE", "x") is None)


def comments():
    allowed = {EX + "contactPhone"}
    text = sr.sanitize_comment(f"Also <{EX}emergencyPhone> and {EX}contactEmail exist; keep <{EX}contactPhone>.\n\tdone", allowed)
    check("an internal comment: IRIs outside the allowed set become [term], control characters spaces",
          f"<{EX}contactPhone>" in text and "emergencyPhone" not in text and "contactEmail" not in text
          and "[term]" in text and "\n" not in text and "\t" not in text)
    check("  ... bounded to 500 characters", len(sr.sanitize_comment("word " * 400, allowed)) <= 500)
    good = "ex:contactPhone was selected as the closest property for the emergency contact. Review this mapping."
    facts = {"allowed_iris": allowed, "allowed_numbers": {"18"}, "prefixes": PREFIXES}
    check("a valid final comment is accepted", sr.validate_review_comment(good, **facts) == good)
    check("an empty, an over-long or an over-wordy comment is rejected",
          refused(sr.validate_review_comment, "  ", **facts) and refused(sr.validate_review_comment, "a" * 601, **facts)
          and refused(sr.validate_review_comment, "word " * 91, **facts))
    check("an IRI or a document QName outside the allowed set is rejected",
          refused(sr.validate_review_comment, f"Use <{EX}emergencyPhone> instead.", **facts)
          and refused(sr.validate_review_comment, "Replace it with ex:emergencyPhone.", **facts)
          and refused(sr.validate_review_comment, "See https://example.com/x.", **facts))
    check("a number not supported by the input is rejected; a supported one is accepted",
          refused(sr.validate_review_comment, "Use threshold 42 instead.", **facts)
          and sr.validate_review_comment("The threshold 18 was assumed.", **facts))
    check("control characters are rejected", refused(sr.validate_review_comment, "line\nbreak", **facts))
    check("review 5/6: a one-character QName and a number in exponent notation are checked too",
          refused(sr.validate_review_comment, "Replace it with ex:p.", **facts)
          and refused(sr.validate_review_comment, "The threshold is 1e99.", **facts)
          and sr.validate_review_comment("The threshold is 1.8e1.", allowed_iris=allowed, allowed_numbers={"18"}, prefixes=PREFIXES))


def templates():
    cases = [("TERM_MAPPING", candidate()["params"]),
             ("TERM_MAPPING", {"selected_term": term(EX + "contactPhone"), "role": "property", "selection_basis": "DRAFT_FALLBACK",
                               "source": "AUTOMATIC_FALLBACK", "declined_interaction": True,
                               "alternatives": [term(EX + "contactEmail")]}),
             ("TARGET_SELECTION", {"target": {"kind": "CLASS", "iri": EX + "Book", "label": "Book"}, "strategy": "T2",
                                   "source": "ONTOLOGY_SUPPORTED"}),
             ("VALUE_ASSUMPTION", {"value": {"lexical_form": "18", "datatype": "INTEGER"}, "value_basis": "RESOLVED_GAP_VALUE",
                                   "source": "MODEL_INFERENCE"}),
             ("UNREPRESENTED_MENTION", {"mention": {"mention_id": "C1.M2", "text": "emergency contact"},
                                        "reason": "UNRESOLVED_MENTION_DISMISSED"}),
             ("UNVERIFIED_IMPLEMENTATION", {"failed_checks": ["CRITIC_REJECTED"], "implementation": "SPARQL",
                                            "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT"})]
    cases += [("INTERPRETATION", {"reason": reason, "source": "MODEL_INFERENCE", **extra})
              for reason, extra in (("AUTOMATIC_ALTERNATIVE", {"alternative": {"alternative_id": "I1", "count": 2, "meaning_sha256": "a" * 64}}),
                                    ("UNSETTLED_GAP", {"gap_kind": "MISSING_VALUE"}),
                                    ("DETERMINISTIC_FALLBACK", {"property": term(EX + "contactPhone")}),
                                    ("BEST_EFFORT_DRAFT", {}), ("VACUOUS_CONFIGURED_TARGET", {}),
                                    # LINKER_DEGRADED retired (operational); OPEN_GAP added (a gap, no artifact)
                                    ("OPEN_GAP", {"gap_kind": "MISSING_VALUE"}))]
    texts = [(sr.fallback_comment(kind, params, [], prefixes=PREFIXES), params) for kind, params in cases]
    interp = [t for (t, _), (kind, _) in zip(texts, cases) if kind == "INTERPRETATION"]
    check("every kind and INTERPRETATION reason has a deterministic template, non-empty and bounded",
          all(isinstance(t, str) and t.strip() and len(t) <= 600 for t, _ in texts) and len(set(interp)) == len(interp) == 6)
    check("  ... each one passes the final-comment validation with only its own facts",
          all(sr.validate_review_comment(t, allowed_iris=sr._param_iris(params), allowed_numbers=sr.numbers_of(TEXT, params), prefixes=PREFIXES)
              for t, params in texts))
    check("the template follows the typed params, never the comment: a comment naming another term changes nothing",
          "contactEmail" not in sr.fallback_comment("TERM_MAPPING", candidate(comment=f"use {EX}contactEmail")["params"], [],
                                                    prefixes=PREFIXES, comment=f"use {EX}contactEmail")
          and candidate(comment="anything")["issue_key"] == candidate(comment=None)["issue_key"])
    check("OTHER's fallback is its sanitized comment",
          sr.fallback_comment("OTHER", {}, [], prefixes=PREFIXES, comment="An unclassified issue.") == "Review note: An unclassified issue.")


def main():
    catalog()
    conditional()
    other()
    tables()
    comments()
    templates()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
