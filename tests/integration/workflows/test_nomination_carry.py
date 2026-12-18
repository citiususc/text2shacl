"""B': R1's best effort carries
the Grounder's earlier-round nominations for the same mention and role.

``system._carried_nominations(state, cid, gap)``: the gap's own nominations first, then those of earlier link-revision
requests the Grounder made for the same constraint, mention and role, minus every term that mention was already linked
to (one the Grounder then found wrong). Nothing else: another mention, another role, another constraint, a request not
made by the Grounder, a phrase-only gap. A carried nomination is evidence only (``grounder_nomination``); the best effort
still validates it like any other candidate.

    python tests/integration/workflows/test_nomination_carry.py
"""
from tests.support.paths import ROOT as TEST_ROOT
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("TEXT2SHACL_SRC") or os.path.join(str(TEST_ROOT), "src"))

from text2shacl.workflows.full import workflow as system# noqa: E402

CHECKS = []
EX = "http://example.org/lib#"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def request(cid="C1", mention="C1.M2", role="property", nominated=(), by="semantic_grounder", previous=None):
    return {"constraint_id": cid, "mention_id": mention, "source": "link_revision", "status": "REFUSED",
            "request": {"requested_by": by, "constraint_id": cid, "mention_id": mention, "needed_role": role,
                        "nominated": list(nominated)},
            "previous_link": previous}


def gap(mention="C1.M2", role="property", nominated=()):
    return {"constraint_id": "C1", "kind": "MISSING_TERM", "mention_id": mention, "role": role,
            "nominated": list(nominated)}


def call_site():
    """R1 binds what ``_carried_nominations`` returns (spied: the earlier round is simulated), and only with the switch."""
    import logging
    from unittest import mock
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    import tests.support.workflow as s
    logging.disable(logging.CRITICAL)
    seen = []

    def spy(state, cid, gap):
        seen.append(gap["mention_id"])
        return list(gap.get("nominated") or []) + [p.EX + "contactEmail"]

    def run():
        return p.execute(s.Run(p.book("Every Book must have an emergency contact.",
                                      ("emergency contact", "PROPERTY", None, ())),
                               ontology=p.EXTRA, grounder=[p.term_gap("C1.M2"), p.has_property]))
    with mock.patch.object(system, "_carried_nominations", spy):
        on = run()
        with mock.patch.object(system, "CARRY_NOMINATIONS", False):
            off = run()
    origins = lambda r: [(a["basis"]["origin"], a["decision"]["term"]["iri"]) for a in p.assumptions(r, "TERM")]  # noqa: E731
    check("call site: R1 asks _carried_nominations for its gap and binds the carried nomination (grounder_nomination)",
          seen[:1] == ["C1.M2"] and origins(on) == [("BEST_EFFORT_TERM", p.EX + "contactEmail")]
          and {"rule_id": "best_effort_evidence:grounder_nomination", "passed": True}
          in on.state["ontology_linking_results"][0]["decisions"][-1]["policy_checks"])
    check("  ... with the switch off (frozen comparisons) the gap's own nominations only: no evidence, no BEST_EFFORT_TERM",
          not any(o == "BEST_EFFORT_TERM" for o, _ in origins(off)))


def main():
    carried = system._carried_nominations
    state = {"link_revision_log": [request(nominated=[EX + "type"])]}
    check("an earlier round's nomination for the same mention and role is carried (BE244 pattern)",
          carried(state, "C1", gap()) == [EX + "type"])
    check("the gap's own nominations come first, no repetition",
          carried({"link_revision_log": [request(nominated=[EX + "a", EX + "b"])]}, "C1", gap(nominated=[EX + "b"]))
          == [EX + "b", EX + "a"])
    for name, record in [("another role", request(role="class", nominated=[EX + "x"])),
                         ("another mention", request(mention="C1.M3", nominated=[EX + "x"])),
                         ("another constraint", request(cid="C2", mention="C1.M2", nominated=[EX + "x"])),
                         ("a request not made by the Grounder", request(by="person", nominated=[EX + "x"]))]:
        check(f"not carried: {name}", carried({"link_revision_log": [record]}, "C1", gap()) == [])
    state = {"link_revision_log": [request(nominated=[EX + "wrong", EX + "other"]),
                                   request(previous={"mention_id": "C1.M2", "uri": EX + "wrong"})]}
    check("a term the mention was already linked to (then flagged by the Grounder) is not carried back",
          carried(state, "C1", gap()) == [EX + "other"])
    check("a phrase-only gap keeps its own nominations (no mention identity to carry by)",
          carried({"link_revision_log": [request(nominated=[EX + "x"])]}, "C1", gap(mention=None, nominated=[EX + "y"]))
          == [EX + "y"])
    check("no log: the gap's own nominations", carried({}, "C1", gap(nominated=[EX + "y"])) == [EX + "y"])
    call_site()
    check("the production switch is on (False only in tests/support/best_effort_neutral.py for frozen comparisons)",
          system.CARRY_NOMINATIONS is True and system.R3_REQUIRES_EVIDENCE is True)
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
