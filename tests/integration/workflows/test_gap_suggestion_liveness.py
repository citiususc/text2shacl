"""Regression coverage for suggestions ride only on a LIVE mention gap.

Closes the surviving mutant P10. The unresolved mention's gap Review
(UNREPRESENTED_MENTION / UNAUTHORIZED_MENTION) carries unselected ``candidates`` only while the gap is live: the mention
is still ``no_link`` for the role the gap asks and the reading did not set it aside. A mention the run linked later (a
stale gap) or a gap of another role still gets its Review, never suggestions: a suggestion beside a decided mention
would read as an alternative to an approved term. Scripted models only.

    python tests/integration/workflows/test_gap_suggestion_liveness.py
"""
import copy
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import tests.unit.generation.test_r3_term_evidence as r3  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
from text2shacl.review import semantic_reviews as reviews_module# noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def gap_reviews(state):
    found = reviews_module._gap_candidates(reviews_module._Records(state), "C1", draft=False)
    return [c for c in found if c["kind"] == "UNREPRESENTED_MENTION"]


def main():
    run = r3.unsupported()
    state = run.state
    live = gap_reviews(state)
    check("control: the live gap of an unresolved 'emergency contact' carries unselected suggestions",
          len(live) == 1 and [c["iri"] for c in live[0]["params"].get("candidates", [])]
          == [p.EX + "contactEmail", p.EX + "contactPhone"] and "selected_term" not in live[0]["params"])
    stale = copy.deepcopy({k: v for k, v in state.items() if k != "ontology_graph"})
    stale["ontology_graph"] = state["ontology_graph"]
    linking = next(r for r in stale["ontology_linking_results"] if r["constraint_id"] == "C1")
    link = next(l for l in linking["links"] if l["mention_id"] == "C1.M2")
    link.update(outcome="linked", uri=p.EX + "contactEmail", entity_types=["datatype_property"])
    found = gap_reviews(stale)
    check("a stale gap (the mention is linked now) keeps its Review but never carries suggestions (mutant P10)",
          len(found) == 1 and "candidates" not in found[0]["params"] and "candidates_total" not in found[0]["params"])
    other = copy.deepcopy({k: v for k, v in state.items() if k != "ontology_graph"})
    other["ontology_graph"] = state["ontology_graph"]
    for gap in other["semantic_gaps"]:
        if gap["constraint_id"] == "C1" and gap["kind"] == "MISSING_TERM":
            gap["role"] = "class"
    found = gap_reviews(other)
    check("a gap asking another role than the mention's never carries suggestions",
          len(found) == 1 and "candidates" not in found[0]["params"])
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    sys.exit(main())
