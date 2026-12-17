"""F3 restatement deduplication must not lose sentence coverage or provenance.

    python tests/integration/workflows/test_restatement_dedup_coverage.py

Defect: the classification of an uncovered sentence may return a
constraint whose TEXT restates an existing constraint while its SOURCE_TEXT points at the new sentence. Coverage of the
sentence is accepted through that source pointer, then F3 drops the constraint as a restatement: the final constraints
no longer cover the sentence, and there is no unresolved candidate for it (silent loss of an obligation).

Contract (A1): after deduplication a classified sentence counts as covered only through what is retained — the other
constraints the classification added (their own source_text or text, unchanged standard) or the kept constraint's own
words (the dropped text). A declared source pointer of a dropped restatement is preserved as provenance in
``duplicates_dropped`` but is never evidence of coverage. A sentence left without retained support gets an explicit
disposition: an UNRESOLVED_VALIDATION_CANDIDATE with reason RESTATEMENT_COVERAGE_UNVERIFIED. No general linguistic
equivalence is attempted: different words or another operator are never a restatement.
"""

import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(("ok   " if condition else "FAIL ") + name)


def run(requirement, *replies):
    import tests.support.workflow as s
    from text2shacl.understanding.requirement_decomposer import RequirementDecomposerAgent
    model = s.ScriptedModel(*replies)
    request = s.GenerationRequest(constraint=requirement, ontology=s.ONTOLOGY)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = RequirementDecomposerAgent(model)({"request": request})
    return result, model


def c(text, source=None, operator=None):
    return {"text": text, "logical_operator": operator, **({"source_text": source} if source else {})}


def reply(*constraints, excluded=()):
    return {"constraints": list(constraints), "excluded_statements": list(excluded)}


def accounting_gaps(requirement, result):
    """The final-accounting oracle: requirement sentences neither covered by a retained constraint (its source_text,
    or its own text, each alone), nor excluded, nor recorded as unresolved."""
    from text2shacl.understanding.grounding.semantic_completion import uncovered_sentences
    constraints = result.get("constraints") or []
    exclusions = result.get("excluded_statements") or []
    unresolved = {u["text"] for u in result.get("unresolved_candidates") or []}
    by_source = set(uncovered_sentences(requirement, constraints, exclusions))
    by_text = set(uncovered_sentences(requirement, [{"text": k["text"]} for k in constraints], exclusions))
    return sorted((by_source & by_text) - unresolved)


BASE = "Each parcel must have a label."
TARGET = "Every consignment requires a unique globally allocated tracking identifier."


def r6_source_pointer_loss():
    """reproduction: the restatement's pointer covers a sentence its text does not express."""
    requirement = BASE + " " + TARGET
    result, model = run(requirement, reply(c(BASE, BASE)), reply(c(BASE, TARGET)))
    check("R6 two model calls (decomposition + one classification)", len(model.calls) == 2)
    check("R6 the restatement is still dropped (F3 kept): one constraint",
          [k["text"] for k in result["constraints"]] == [BASE])
    unresolved = result.get("unresolved_candidates") or []
    check("R6 the sentence its text does not express is an explicit unresolved candidate",
          [(u["text"], u["kind"], u.get("reason")) for u in unresolved]
          == [(TARGET, "UNRESOLVED_VALIDATION_CANDIDATE", "RESTATEMENT_COVERAGE_UNVERIFIED")])
    dropped = result.get("duplicates_dropped") or []
    check("R6 duplicates_dropped keeps the discarded provenance claim (declared pointer, sentence, kept id)",
          len(dropped) == 1 and dropped[0]["duplicate_of"] == "C1" and dropped[0]["source_text"] == TARGET
          and dropped[0].get("declared_source_text") == TARGET)
    check("R6 duplicates_dropped says the sentence is not covered by retained text",
          dropped and dropped[0].get("covered_by_retained_text") is False)
    check("R6 final accounting: no requirement sentence silently uncovered", accounting_gaps(requirement, result) == [])


def real_restatement_covered_by_kept_text():
    """A genuine restatement: the kept constraint's own words cover the sentence -> dropped, nothing unresolved."""
    kept = "Each record must have exactly one title."
    first = "Records carry one heading."
    second = "Exactly one title is mandatory for each record."
    requirement = first + " " + second
    result, model = run(requirement, reply(c(kept, first)), reply(c(kept, second)))
    check("REAL the sentence was classified (2 calls)", len(model.calls) == 2)
    check("REAL one constraint kept", [k["text"] for k in result["constraints"]] == [kept])
    check("REAL nothing unresolved (the kept text covers the sentence)", not result.get("unresolved_candidates"))
    dropped = result.get("duplicates_dropped") or []
    check("REAL dropped and marked covered by retained text",
          len(dropped) == 1 and dropped[0].get("covered_by_retained_text") is True)
    check("REAL final accounting clean", accounting_gaps(requirement, result) == [])


def restatement_without_declared_pointer():
    """No declared source_text: the classification's coverage came from its text, which equals the kept text."""
    lot = "The record may include a direct link to at most one Lot."
    requirement = "Every record must have exactly one title. The record may include one direct link to a Lot at most."
    second = "The record may include one direct link to a Lot at most."
    result, _ = run(requirement, reply(c("Every record must have exactly one title.",
                                         "Every record must have exactly one title."), c(lot, "Every record must have")),
                    reply(c(lot)))
    dropped = result.get("duplicates_dropped") or []
    check("NOPTR dropped restatement covered by the kept text: nothing unresolved",
          len(dropped) == 1 and not result.get("unresolved_candidates")
          and dropped[0].get("covered_by_retained_text") is True)
    check("NOPTR no declared pointer recorded when the model gave none",
          dropped and "declared_source_text" not in dropped[0] and dropped[0]["source_text"] == second)
    check("NOPTR final accounting clean", accounting_gaps(requirement, result) == [])


def sibling_constraint_covers_sentence():
    """The same classification adds a genuine constraint that covers the sentence: the restatement is dropped, the
    sibling kept, nothing unresolved."""
    sibling = "Every consignment must have exactly one unique globally allocated tracking identifier."
    requirement = BASE + " " + TARGET
    result, _ = run(requirement, reply(c(BASE, BASE)), reply(c(BASE, TARGET), c(sibling, TARGET)))
    texts = [k["text"] for k in result["constraints"]]
    check("SIB restatement dropped, sibling kept", texts == [BASE, sibling])
    check("SIB nothing unresolved", not result.get("unresolved_candidates"))
    dropped = result.get("duplicates_dropped") or []
    check("SIB dropped marked covered by retained text",
          len(dropped) == 1 and dropped[0].get("covered_by_retained_text") is True)
    check("SIB final accounting clean", accounting_gaps(requirement, result) == [])


def no_union_of_source_and_text():
    """must not come back: the kept constraint's source_text and its text each cover < 50 % of the sentence;
    only their token UNION would cover it. That is not coverage: the sentence is left explicitly unresolved."""
    first = "Customs declaration rules apply to shipments."
    second = "Every parcel requires a barcode and a customs declaration."
    kept = "Each parcel must have a barcode."
    requirement = first + " " + second
    result, _ = run(requirement, reply(c(kept, first)), reply(c(kept, second)))
    check("UNION the restatement is dropped", len(result.get("duplicates_dropped") or []) == 1
          and [k["text"] for k in result["constraints"]] == [kept])
    check("UNION source_text and text are judged alone: the sentence is unresolved",
          [(u["text"], u.get("reason")) for u in result.get("unresolved_candidates") or []]
          == [(second, "RESTATEMENT_COVERAGE_UNVERIFIED")])


def case_sensitive_literal_is_not_a_restatement():
    """finding 1: case inside a quoted literal is meaningful ("OPEN" vs "open"): not a restatement."""
    base = "Each parcel must have a label."
    upper = 'If status equals "OPEN", each parcel must have a label.'
    lower = 'If status equals "open", each parcel must have a label.'
    requirement = " ".join([base, upper, lower])
    result, _ = run(requirement, reply(c(base, base)), reply(c(upper, upper), c(lower, upper)), reply(c(lower, lower)))
    texts = [k["text"] for k in result["constraints"]]
    check("AR1-1 both case-distinct conditions are kept", upper in texts and lower in texts)
    check("AR1-1 neither is recorded as a duplicate of the other",
          not any({d["text"], next(k["text"] for k in result["constraints"] if k["constraint_id"] == d["duplicate_of"])}
                  == {upper, lower} for d in result.get("duplicates_dropped") or []))
    check("AR1-1 case and spacing outside quotes still restate",
          run(requirement, reply(c(base, base)), reply(c(upper, upper), c("if  STATUS equals \"OPEN\", each parcel must have a label.", upper)),
              reply(c(lower, lower)))[0].get("duplicates_dropped", [{}])[0].get("duplicate_of") is not None)


def other_retained_constraint_covers_sentence():
    """finding 2: a sentence covered by ANOTHER retained constraint (here a main-decomposition one, verbatim)
    is covered: no unresolved entry."""
    base = "Each parcel must have a label."
    tracking = "Every consignment requires a unique globally allocated tracking identifier."
    requirement = base + " " + tracking
    result, _ = run(requirement, reply(c(base, base), c(tracking, base)), reply(c(base, tracking)))
    check("AR1-2 nothing unresolved", not result.get("unresolved_candidates"))
    check("AR1-2 duplicate marked covered", [d.get("covered_by_retained_text") for d in result.get("duplicates_dropped") or []] == [True])
    check("AR1-2 final accounting clean", accounting_gaps(requirement, result) == [])


def later_classification_covers_sentence():
    """finding 3: coverage is judged on the FINAL retained material: a later classification that retains a
    constraint covering an earlier sentence resolves it."""
    base = "Each parcel must have a label."
    tracking = "Every consignment requires a unique globally allocated tracking identifier."
    warehouses = "All warehouses must record temperature readings daily."
    requirement = " ".join([base, tracking, warehouses])
    result, _ = run(requirement, reply(c(base, base)), reply(c(base, tracking)), reply(c(tracking, warehouses), c(warehouses, warehouses)))
    check("AR1-3 nothing unresolved", not result.get("unresolved_candidates"))
    check("AR1-3 duplicate marked covered (final material)",
          [d.get("covered_by_retained_text") for d in result.get("duplicates_dropped") or []] == [True])
    check("AR1-3 final accounting clean", accounting_gaps(requirement, result) == [])


def defaulted_pointer_is_not_evidence():
    """finding 4 (decision). (a) Two identical siblings in one reply: the one that carries the model's own
    source declaration is the one retained, whatever their order (so the disposition does not depend on order; a
    declared source of a RETAINED constraint is evidence under the existing standard). (b) The sentence assigned by
    default to a retained classification constraint that declared no source is provenance, never evidence: when the
    only pointer was on a dropped restatement, the sentence stays explicitly unresolved."""
    base = "Each parcel must have a label."
    tracking = "Every consignment requires a unique globally allocated tracking identifier."
    weight = "Each shipment must have a weight."
    requirement = base + " " + tracking
    for order, replies in (("plain-first", reply(c(weight), c(weight, tracking))),
                           ("pointer-first", reply(c(weight, tracking), c(weight)))):
        result, _ = run(requirement, reply(c(base, base)), replies)
        check(f"AR1-4a {order}: same disposition (declared pointer of the retained sibling)",
              not result.get("unresolved_candidates")
              and [d.get("declared_source_text") for d in result.get("duplicates_dropped") or []] == [None])
    result, _ = run(requirement, reply(c(base, base)), reply(c(base, tracking), c(weight)))
    check("AR1-4b defaulted pointer is not evidence: the sentence is unresolved",
          [(u["text"], u.get("reason")) for u in result.get("unresolved_candidates") or []]
          == [(tracking, "RESTATEMENT_COVERAGE_UNVERIFIED")])
    check("AR1-4b the retained sibling still gets the sentence as its (provenance) source_text",
          any(k["text"] == weight and k.get("source_text") == tracking for k in result["constraints"]))


def different_condition_or_operator_is_not_a_restatement():
    """No general equivalence: another operator or other words (a condition, a bound direction) are never dropped."""
    requirement = BASE + " " + TARGET
    for name, classified in {
        "operator NOT": c(BASE, TARGET, operator="NOT"),
        "condition added": c("If active, each parcel must have a label.", TARGET),
        "bound direction": c("Each parcel must have at most one label.", TARGET),
    }.items():
        result, _ = run(requirement, reply(c(BASE, BASE)), reply(classified))
        check(f"NEQ {name}: kept as a new constraint, nothing dropped",
              len(result["constraints"]) == 2 and not result.get("duplicates_dropped"))


def several_restatements_one_sentence():
    """Two restatements from one classification: both dropped, ONE unresolved entry for the sentence."""
    other = "Each parcel must have a weight."
    requirement = BASE + " " + other + " " + TARGET
    result, model = run(requirement, reply(c(BASE, BASE), c(other, other)),
                        reply(c(BASE, TARGET), c(other, TARGET)))
    check("MULTI 2 calls", len(model.calls) == 2)
    check("MULTI both restatements dropped", len(result.get("duplicates_dropped") or []) == 2
          and [k["text"] for k in result["constraints"]] == [BASE, other])
    check("MULTI exactly one unresolved entry for the sentence",
          [u["text"] for u in result.get("unresolved_candidates") or []] == [TARGET])
    check("MULTI final accounting clean", accounting_gaps(requirement, result) == [])


def repeated_constraint_within_one_classification():
    """The same new constraint twice in one classification reply: kept once, the repeat recorded as dropped."""
    sibling = "Every consignment must have exactly one unique globally allocated tracking identifier."
    requirement = BASE + " " + TARGET
    result, _ = run(requirement, reply(c(BASE, BASE)), reply(c(sibling, TARGET), c(sibling, TARGET)))
    texts = [k["text"] for k in result["constraints"]]
    check("INTRA the repeated constraint is kept once", texts == [BASE, sibling])
    dropped = result.get("duplicates_dropped") or []
    check("INTRA the repeat is recorded with the kept constraint's final id",
          len(dropped) == 1 and dropped[0]["duplicate_of"] == "C2")
    check("INTRA nothing unresolved", not result.get("unresolved_candidates"))


def renumbering_with_unresolved():
    """Ids are renumbered after sorting: duplicate_of names the kept constraint by its final id; unresolved kept."""
    first = "Every crate must have a tracking identifier."
    requirement = first + " " + BASE + " " + TARGET
    result, _ = run(requirement, reply(c(BASE, BASE)), reply(c(first, first)), reply(c(BASE, TARGET)))
    ids = {k["text"]: k["constraint_id"] for k in result["constraints"]}
    check(f"RENUM ids follow the requirement order ({ids})", ids == {first: "C1", BASE: "C2"})
    dropped = result.get("duplicates_dropped") or []
    check("RENUM duplicate_of is the kept constraint's final id", len(dropped) == 1 and dropped[0]["duplicate_of"] == "C2")
    check("RENUM the unsupported sentence is unresolved",
          [u.get("reason") for u in result.get("unresolved_candidates") or []] == ["RESTATEMENT_COVERAGE_UNVERIFIED"])
    check("RENUM final accounting clean", accounting_gaps(requirement, result) == [])


def malformed_classification_unchanged():
    """A malformed or failed classification keeps its existing disposition (unresolved, no reason, nothing dropped)."""
    requirement = BASE + " " + TARGET
    for name, classification in {"malformed json": "{", "backend failure": RuntimeError("scripted failure"),
                                 "empty": reply()}.items():
        result, model = run(requirement, reply(c(BASE, BASE)), classification)
        unresolved = result.get("unresolved_candidates") or []
        check(f"BAD {name}: one unresolved candidate without a reason, nothing dropped",
              len(model.calls) == 2 and [(u["text"], u.get("reason")) for u in unresolved] == [(TARGET, None)]
              and not result.get("duplicates_dropped"))


def trace_records_enriched_duplicates():
    from text2shacl.runtime.tracing.capture import decision_decomposition
    requirement = BASE + " " + TARGET
    result, _ = run(requirement, reply(c(BASE, BASE)), reply(c(BASE, TARGET)))
    dropped = result["duplicates_dropped"]
    decision = decision_decomposition(result["constraints"], [], unresolved=1, duplicates=dropped)
    check("TRACE the decomposition decision records the enriched duplicates", decision.get("duplicates_dropped") == dropped)


GROUPS = [r6_source_pointer_loss, real_restatement_covered_by_kept_text, restatement_without_declared_pointer,
          sibling_constraint_covers_sentence, no_union_of_source_and_text,
          different_condition_or_operator_is_not_a_restatement,
          several_restatements_one_sentence, repeated_constraint_within_one_classification,
          renumbering_with_unresolved, malformed_classification_unchanged, trace_records_enriched_duplicates,
          case_sensitive_literal_is_not_a_restatement, other_retained_constraint_covers_sentence,
          later_classification_covers_sentence, defaulted_pointer_is_not_evidence]


def main():
    for group in GROUPS:
        try:
            group()
        except Exception as exc:  # a crash is a failed group, reported, never hidden
            check(f"{group.__name__} raised {type(exc).__name__}: {exc}", False)
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
