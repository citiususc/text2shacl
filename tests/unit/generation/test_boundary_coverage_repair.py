"""Boundary obligations and the monotonic coverage repair of the critic's cases — model-free.

A decided meaning's ordered comparisons become typed boundary obligations (a VALUE compared with N, a COUNT of
things compared with N, or EITHER when the text does not say), each met only by a BOUNDARY case with evidence of
its own kind. Every missing obligation is reported at once, in the meaning's order. When a reply's cases are all
valid and only obligations are missing, those cases are kept and the one retry asks only for additional cases: a
repair can add coverage, never remove it.

The fixtures are generic (an Order with lines and weights), equivalent to the smoke-08 shape — a value threshold
inside a counted qualifier and a count threshold on it — never the smoke's own terms.

    python tests/unit/generation/test_boundary_coverage_repair.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from text2shacl.text.comparators import (  # noqa: E402
    COUNT,
    EITHER,
    VALUE,
    boundary_obligations,
)
from text2shacl.generation.critic.validation import (  # noqa: E402
    CaseEvidence,
    CriticInputError,
    read_critic_cases,
)

CHECKS = []
EX = "http://example.org/shop#"
XSD = "http://www.w3.org/2001/XMLSchema#"
CONTEXT = {"facts": [], "entities": [{"iri": EX + "Order", "kind": "Class"},
                                     {"iri": EX + "line", "kind": "ObjectProperty"},
                                     {"iri": EX + "weight", "kind": "DatatypeProperty"}]}
ALLOWED = {EX + "Order", EX + "line", EX + "weight"}
TEXT = "An order may have at most three lines that weigh less than 30 kg."


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def meaning(text):
    return {"focus": {"entity_iri": EX + "Order"}, "expression": {"kind": "COMPLEX_CONDITION", "condition_text": text}}


TWO_THRESHOLDS = meaning("For each Order, the number of its lines whose ex:weight is less than 30 must be at most 3.")


def evidence(m=TWO_THRESHOLDS):
    return CaseEvidence(TEXT, CONTEXT, ALLOWED, m)


def lines(*weights, start=1):
    triples = []
    for n, w in enumerate(weights, start):
        triples += [{"subject": "focus", "predicate_iri": EX + "line", "object": {"node": f"l{n}"}},
                    {"subject": f"l{n}", "predicate_iri": EX + "weight", "object": {"literal": str(w),
                                                                                   "datatype": "INTEGER"}}]
    return triples


def case(description, expected, roles, triples, axes=("VALUES",)):
    return {"description": description, "expected": expected, "roles": list(roles), "axes": list(axes),
            "triples": triples}


BASE = [case("no lines", "SHOULD_CONFORM", ["ABSENCE"], []),
        case("one light line", "SHOULD_CONFORM", ["SATISFYING"], lines(10)),
        case("four light lines", "SHOULD_VIOLATE", ["VIOLATING"], lines(5, 6, 7, 8)),
        case("light and heavy", "SHOULD_CONFORM", ["DISCRIMINATING"], lines(10, 50))]
AT_30 = case("a line weighing exactly 30", "SHOULD_CONFORM", ["BOUNDARY"], lines(30))       # the VALUE boundary
THREE = case("exactly three light lines", "SHOULD_CONFORM", ["BOUNDARY"], lines(1, 2, 3))  # the COUNT boundary


def error_of(*args, **kwargs):
    try:
        read_critic_cases(*args, **kwargs)
    except CriticInputError as exc:
        return exc
    return None


def main():
    obligations()
    coverage()
    repair()
    end_to_end()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


# -- A, B, C, H: what each threshold measures -------------------------------------------------------------------

def _kinds(m):
    return [(o["kind"], str(o["threshold"]), o["operator"])
            for o in boundary_obligations(m["expression"], [EX + "weight"])]


def obligations():
    check("A. one value threshold: VALUE (a datatype property compared)",
          _kinds(meaning("Every Order's ex:weight is less than 30.")) == [(VALUE, "30", "<")])
    check("B. one count threshold: COUNT (a counted noun after the number)",
          _kinds(meaning("Every Order has at most three lines.")) == [(COUNT, "3", "<=")])
    check("C. two independent thresholds (a value inside a counted qualifier, a count on it), in text order",
          _kinds(TWO_THRESHOLDS) == [(VALUE, "30", "<"), (COUNT, "3", "<=")])
    check("... the same shape worded with a comparative: still VALUE then COUNT",
          _kinds(meaning("The number of lines lighter than 30 is at most 3.")) == [(VALUE, "30", "<"),
                                                                                   (COUNT, "3", "<=")])
    check("a structured meaning is typed exactly: a literal COMPARISON is VALUE, a CARDINALITY is COUNT",
          [o["kind"] for o in boundary_obligations({"kind": "LOGICAL", "operator": "AND", "operands": [
              {"kind": "COMPARISON", "operator": ">", "path": {"steps": []},
               "right_literal": {"lexical_form": "2", "datatype": "INTEGER"}},
              {"kind": "CARDINALITY", "path": {"steps": []}, "max_count": 2}]})] == [VALUE, COUNT])
    check("a threshold the text does not type is EITHER",
          _kinds(meaning("The score is more than 2.")) == [(EITHER, "2", ">")])
    same = meaning("For each Order, the number of lines whose ex:weight is more than 3 must be at most 3.")
    check("H. the same number in two dimensions: two obligations (VALUE 3 and COUNT 3), never one",
          _kinds(same) == [(VALUE, "3", ">"), (COUNT, "3", "<=")])


# -- H, coverage typed -------------------------------------------------------------------------------------------

def coverage():
    same = evidence(meaning("For each Order, the number of lines whose ex:weight is more than 3 must be at most 3."))
    value_three = case("a line weighing 3", "SHOULD_CONFORM", ["BOUNDARY"], lines(3))
    count_three = case("three heavy lines", "SHOULD_CONFORM", ["BOUNDARY"], lines(10, 11, 12))
    missing = getattr(error_of(BASE + [value_three], None, same), "missing", None) or []
    check("H. a literal 3 meets the VALUE obligation only: the COUNT of 3 is still missing",
          [(o["kind"], str(o["threshold"])) for o in missing] == [(COUNT, "3")])
    missing = getattr(error_of(BASE + [count_three], None, same), "missing", None) or []
    check("H. three values meet the COUNT obligation only: the VALUE 3 is still missing",
          [(o["kind"], str(o["threshold"])) for o in missing] == [(VALUE, "3")])
    check("... both kinds of evidence: every obligation met",
          error_of(BASE + [value_three, count_three], None, same) is None)
    error = error_of(BASE, None, evidence())
    lines_ = str(error).splitlines()
    check("K. every missing obligation in one message, in the meaning's order (the value one, then the count one), "
          "each saying what evidence it needs",
          error is not None and error.type == "missing_boundary_case" and len(lines_) == 3
          and '"less than 30"' in lines_[1] and "value exactly 30" in lines_[1]
          and '"at most 3"' in lines_[2] and "exactly 3 of the counted" in lines_[2])
    check("K. ... deterministic: the same cases, the same message", str(error) == str(error_of(BASE, None, evidence())))
    not_boundary = [*BASE, case("exactly three, but SATISFYING", "SHOULD_CONFORM", ["SATISFYING"], lines(1, 2, 3)),
                    AT_30]
    missing = getattr(error_of(not_boundary, None, evidence()), "missing", None) or []
    check("a case at the threshold counts only with role BOUNDARY (as in the real run's first reply)",
          [(o["kind"], str(o["threshold"])) for o in missing] == [(COUNT, "3")])


# -- D, E, F, G, I, J: the monotonic repair ------------------------------------------------------------------

def repair():
    first = error_of(BASE + [AT_30], None, evidence())
    check("D. the first reply meets the VALUE obligation, not the COUNT one: a coverage-only failure carrying its "
          "valid cases and the one missing obligation",
          first is not None and [c["description"] for c in first.cases] == [c["description"] for c in BASE + [AT_30]]
          and [(o["kind"], str(o["threshold"])) for o in first.missing] == [(COUNT, "3")])
    merged = read_critic_cases([THREE], None, evidence(), kept=first.cases)
    check("E/F. the repair returns only the COUNT case; merged after the kept ones: both obligations met, ids "
          "continue", [c["description"] for c in merged][-2:] == [AT_30["description"], THREE["description"]]
          and [c["case_id"] for c in merged] == [f"case-{n}" for n in range(1, 7)])
    replaced = [c for c in BASE] + [THREE]  # the real run's second reply: the whole set again, the 30 case gone
    merged = read_critic_cases(replaced, None, evidence(), kept=first.cases)
    check("G. a repair that sends the whole set again without the VALUE case cannot remove it: the kept case stays, "
          "repeats are dropped, the new COUNT case is added",
          AT_30["description"] in [c["description"] for c in merged] and len(merged) == 6)
    clash = dict(THREE, case_id="case-1")
    merged = read_critic_cases([clash], None, evidence(), kept=first.cases)
    check("a new case reusing a kept id gets the next free one (never overwrites a kept case)",
          merged[0]["description"] == BASE[0]["description"] and merged[-1]["case_id"] == "case-6")
    broken = [*BASE, dict(AT_30, expected="MAYBE")]
    error = error_of(broken, None, evidence())
    check("J. an invalid case is never kept: the error is a normal one (no cases carried), the usual repair",
          error is not None and getattr(error, "cases", None) is None and error.type == "invalid_case")

    from text2shacl.generation.critic.agent import _CasePreflight

    preflight = _CasePreflight("C1", evidence(), set(), None, {"kind": "CLASS", "iri": EX + "Order",
                                                               "origin": "EXPLICIT_MENTION"})
    whole = json.dumps({"status": "CASES", "constraint_id": "C1", "cases": BASE + [AT_30]})
    _, error = preflight.parse(whole[: len(whole) // 2])
    check("I. a cut-off reply is never merged: nothing is kept (malformed_json, the usual repair)",
          error["type"] == "malformed_json" and preflight.kept is None)
    _, error = preflight.parse(whole)
    check("the first complete reply missing only the COUNT obligation: its cases are kept, and the retry asks only "
          "for additional cases for that obligation",
          error["type"] == "missing_boundary_case" and preflight.kept is not None
          and "are KEPT" in error["message"] and "ONLY the additional cases" in error["message"]
          and '"at most 3"' in error["message"] and "less than 30" not in error["message"])
    value, error = preflight.parse(json.dumps({"status": "CASES", "constraint_id": "C1", "cases": [THREE]}))
    check("the retry's additional case is merged: all six cases, both obligations met, the repair traced",
          error is None and len(value["cases"]) == 6
          and preflight.coverage_repair() == {"kept_case_ids": [f"case-{n}" for n in range(1, 6)],
                                              "added_case_ids": ["case-6"]})


# -- end to end through the critic ----------------------------------------------------------------------------------

def end_to_end():
    from tests.unit.generation.test_constraint_critic import BOUNDARY_CASE, DIRECT_CASES, GOOD, cases, critique, \
        only, review

    update, case_model, _ = critique(GOOD, [cases(DIRECT_CASES[:-1]), cases([BOUNDARY_CASE], coverage=())],
                                     [review()])
    phase = only(update)["trace"]["case_phase"]
    check("end to end: the first case reply misses the boundary, the retry sends only the boundary case, the critic "
          "runs all five cases and APPROVES; the trace records what was kept and what was added",
          only(update)["status"] == "APPROVED" and len(case_model.calls) == 2
          and phase["coverage_repair"] == {"kept_case_ids": [c["case_id"] for c in DIRECT_CASES[:-1]],
                                           "added_case_ids": [BOUNDARY_CASE["case_id"]]}
          and only(update)["trace"]["case_ids"] == [c["case_id"] for c in DIRECT_CASES])
    retry = case_model.calls[1][-1].content
    check("... the retry message keeps the four cases by id and asks only for the missing obligations",
          "are KEPT" in retry and all(c["case_id"] in retry for c in DIRECT_CASES[:-1])
          and "ONLY the additional cases" in retry)


if __name__ == "__main__":
    main()
