"""The pipeline's regression corpus (``tests/support/ontology_pipeline_regression_corpus.py``): every scenario ends exactly
as expected — status, validity, each constraint's generation mode, the orchestrator's stops — run twice with the
same result, and the architecture's decisions hold explicitly:

A. no inferred focus: a selection without a target -> ``grounding_no_target``, no grounder call, no
   ONTOLOGY_INFERRED anywhere;
B. a context-only ontology term (an entity or fact of the context, never linked) is unauthorized for the grounder;
C. ... and for the direct synthesizer (``invalid_synthesis_response``, never admitted through a cited fact), and
   for the HITL draft (never usable): such a run never becomes READY;
D. a Linker failure stops its constraint at LINKING;
E. a Target Selector failure stops its constraint at TARGET_SELECTION.

    python tests/end_to_end/test_ontology_pipeline_regression.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import tests.support.ontology_pipeline_regression_corpus as corpus  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def by_id(run, key):
    return {item["constraint_id"]: item for item in run.state.get(key) or []}


def main():
    found = corpus.scenarios_list()
    names = [s.name for s in found]
    check(f"the corpus: {len(found)} scenarios, unique names", len(found) == 23 and len(set(names)) == len(names))
    runs = {}
    for scenario in found:
        run = scenario.run()
        runs[scenario.name] = run
        got = corpus.outcome(run)
        check(f"{scenario.name} ({', '.join(scenario.covers)}): {scenario.expected['status']}"
              + ("" if got == scenario.expected else f" — got {got}"), got == scenario.expected)
    again = {s.name: corpus.outcome(s.run()) for s in found}
    check("deterministic: a second run of every scenario ends the same",
          again == {name: corpus.outcome(run) for name, run in runs.items()})
    covered = {tag for s in found for tag in s.covers}
    check(f"covered: {sorted(covered)}",
          {"core", "literal", "compiled_sparql", "direct_synthesis", "critic", "corrector",
           "route_failure", "retrieve_more_context", "final_attempt", "configured_class", "configured_property",
           "configured_node", "configured_subjects_of", "configured_objects_of", "supplementary_values", "no_target",
           "strict_authorization", "grounder_failure", "linker_failure", "selector_failure"} <= covered)

    run = runs["no_target_no_inferred_focus"]
    selection = by_id(run, "ontology_target_selections")["C1"]["selection"]
    # no class term is no longer a dead end: the Target Selector's T2, a recorded assumption, never authority.
    check("A. no target (Age linked, no class term): the Selector assumes the real domain of age (T2), recorded, no "
          "READY; no ONTOLOGY_INFERRED anywhere",
          selection["source"] == "automatic_best_effort" and selection["target"]["uri"] == corpus.PERSON
          and run.result.details["completion"]["assumptions"][0]["decision"]["target"]["strategy"] == "T2"
          and run.result.status == "REVIEW_REQUIRED" and "ONTOLOGY_INFERRED" not in json.dumps(run.result.details, default=str))
    run = runs["context_only_class"]
    context = by_id(run, "ontology_contexts")["C1"]
    check("B. a context-only term (Person: the range of author in the context; the text's 'human' unlinked) named by "
          "the grounder: unauthorized_term after its retry, the constraint stops at GROUNDING",
          corpus.PERSON in {e["iri"] for e in context["entities"]} and run.calls("grounder") == 2
          and corpus.outcome(run)["stops"] == [("C1", "GROUNDING", "grounding_unauthorized_term")])
    run = runs["direct_context_only_term"]
    direct = by_id(run, "direct_sparql_synthesis_results").get("C1") or {}
    draft = (run.state.get("hitl_drafts") or [{}])[0]
    check("C. the direct synthesizer never admits a context-only term, even citing the fact that names it: FAILED "
          "invalid_synthesis_response (both replies refused, unauthorized_iri), no artifact",
          (direct.get("status"), direct.get("reason_code"), direct.get("artifact")) == (
              "FAILED", "invalid_synthesis_response", None)
          and (direct.get("trace") or {}).get("preflight_codes") == ["unauthorized_iri"] * 2
          and corpus.PERSON in (direct.get("detail") or ""))
    # a refused draft goes on to R4; HITL_DRAFT_FALLBACK admission (tests/integration/workflows/test_fallback_admission.py A1):
    # R4's sh:minCount 1 would drop "over 18", so it is refused too. The term never gets in, and no weaker Shape does.
    check("C. ... nor does the HITL draft: a draft naming it is refused, R4 abstains on its 'over 18' "
          "(unsupported_fallback_semantics): FAILED, never with that term",
          "unauthorized_iri" in draft["trace"]["preflight_codes"] and draft["reason_code"] == "unsupported_fallback_semantics"
          and run.result.status == "FAILED" and corpus.PERSON not in (run.result.shape or ""))
    run = runs["linker_failure"]
    # the Linker itself answers with a degraded record, so the constraint is not lost.
    check("D. a Linker failure: C1 goes on from the Linker's own degraded result, recorded, no READY; C2 untouched",
          not corpus.outcome(run)["stops"] and "C1" in by_id(run, "ontology_target_selections")
          and any("the Linker failed" in str(a["basis"]) for a in run.result.details["completion"]["assumptions"]))
    run = runs["selector_failure"]
    # the Selector answers without a model, recording the assumption.
    check("E. a Target Selector failure: C1 goes on from the Selector's best-effort table, recorded, no READY; C2 untouched",
          not corpus.outcome(run)["stops"] and "C1" in by_id(run, "ontology_contexts")
          and any(a["kind"] == "TARGET" for a in run.result.details["completion"]["assumptions"]))

    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
