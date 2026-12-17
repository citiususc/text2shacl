"""Counting rules of evaluation/atomic_review_stats on synthetic persisted cases. No campaign data, model or network."""
import json
import statistics
import tempfile
from pathlib import Path

from evaluation.metrics import reviews as sens  # noqa: E402
from evaluation.metrics.reviews import (UNMAPPED, campaign_records, describe,  # noqa: E402
                                                  summarize)


# Synthetic records use the canonical persistence writer/loader.
from tests.support.record_support import write_details

def constraint(n, text=None, origin="DECOMPOSITION"):
    return {"constraint_id": f"C{n}", "text": text or f"Constraint number {n}.", "origin": origin}


def review(cid, key, kind="TERM_MAPPING", reason="BEST_EFFORT", anchors=None, review_id=None):
    out = {"review_id": review_id if review_id is not None else f"RV:{cid}:{key}", "constraint_id": cid, "kind": kind,
           "reason_code": reason, "source_kind": "ASSUMPTION",
           "anchors": anchors if anchors is not None else [{"constraint_id": cid}]}
    if key is not None:
        out["issue_key"] = key
    return out


def write_case(root, name, constraints=None, reviews=(), presentations=None, decomposer_error=None, events=True,
               details=True, policy=None, system_error=None):
    case = root / "runs" / "r1" / "cases" / name
    (case / "trace").mkdir(parents=True)
    (case / "request.json").write_text(json.dumps({"constraint": f"Requirement text of {name}."}))
    constraints = constraints or []
    if events:
        lines = [{"agent_id": "ontology_linker", "output": {}},
                 {"agent_id": "requirement_decomposer", "error": decomposer_error,
                  "output": {"constraints": [] if decomposer_error else constraints}}]
        (case / "trace" / "events.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    if details:
        body = {"status": "REVIEW_REQUIRED" if reviews else "READY", "system_error": system_error,
                "contributions": [{"constraint_id": c["constraint_id"]} for c in constraints],
                "reviews": list(reviews),
                "review_presentations": presentations if presentations is not None
                else [{"review_id": r.get("review_id")} for r in reviews],
                "review_audit": {"candidates": len(reviews), "discarded": [], "duplicates": []},
                "completion": {"excluded_statements": []}}
        if policy is not None:
            body["uncertainty_policy"] = policy
        write_details(case, body)
    return case


def main():
    checks, failures = 0, 0

    def check(name, test):
        nonlocal checks, failures
        checks += 1
        try:
            assert test() is not False
            print("ok " + name)
        except Exception as exc:
            failures += 1
            print("FAIL " + name + " " + type(exc).__name__ + " " + str(exc)[:200])

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        # 1. zero Reviews, several constraints
        write_case(root, "a-1", [constraint(1), constraint(2), constraint(3, origin="UNCOVERED_SENTENCE")])
        # 2. several Reviews on one constraint + one spanning two constraints + two presentations of one Review
        write_case(root, "a-2", [constraint(1), constraint(2)],
                   [review("C1", "k1"), review("C1", "k2", kind="TARGET_SELECTION", reason="T1"),
                    review("C1", "k3", anchors=[{"constraint_id": "C1"}, {"constraint_id": "C2"}])],
                   presentations=[{"review_id": "RV:C1:k1"}, {"review_id": "RV:C1:k1"},
                                  {"review_id": "RV:C1:k2"}, {"review_id": "RV:C1:k3"}])
        # 3. identities: a repeated issue_key, a review_id only, nothing at all
        write_case(root, "a-3", [constraint(1)],
                   [review("C1", "dup"), review("C1", "dup"), review("C1", None, review_id="RV:only"),
                    review("C1", None, review_id=None) | {"review_id": None}, review("C9", "elsewhere"),
                    review("C1", "odd", kind="OTHER", reason="SOMETHING")])
        # 4. a failed decomposition (no constraints; error), counted with zero
        write_case(root, "b-1", decomposer_error={"type": "invalid_schema", "message": "x"},
                   system_error={"agent": "requirement_decomposer", "type": "invalid_schema"})
        # 5. a valid decomposition that kept no constraint
        write_case(root, "b-2", [])
        # 6. incomplete traces: no events (count unknown, never zero), no details (Reviews unknown)
        write_case(root, "c-1", [constraint(1)], [review("C1", "z")], events=False)
        write_case(root, "c-2", [constraint(1)], details=False)
        # 7. a run at another sensitivity: accepted Assumptions are never Reviews
        write_case(root, "d-1", [constraint(1), constraint(2, text="  constraint NUMBER 1. ")],
                   [review("C2", "r")],
                   policy={"review_sensitivity": 0.5, "decisions": [
                       {"issue_key": "r", "outcome": "REVIEW"}, {"issue_key": "s", "outcome": "ASSUMPTION"},
                       {"issue_key": "t", "outcome": "ASSUMPTION"}]})

        records = {r["case"]: r for r in campaign_records(root / "runs")}
        summary = summarize(list(records.values()))

        check("every case directory is a requirement", lambda: summary["requirements"]["eligible"] == 8)
        check("zero-Review requirement counted", lambda: records["a-1"]["review_counts"]["unique"] == 0
              and "a-1" in [r["case"] for r in records.values() if r["review_counts"]["unique"] == 0])
        check("several constraints, both Decomposer origins",
              lambda: records["a-1"]["decomposition"]["n_constraints"] == 3
              and records["a-1"]["decomposition"]["origins"] == {"DECOMPOSITION": 2, "UNCOVERED_SENTENCE": 1})
        check("several Reviews on one constraint", lambda: records["a-2"]["review_counts"]["unique"] == 3
              and all(r["constraint_id"] == "C1" for r in records["a-2"]["reviews"]))
        check("a spanning Review counts once, on its own constraint",
              lambda: records["a-2"]["review_counts"]["spanning"] == 1
              and sum(1 for r in records["a-2"]["reviews"] if r["identity"] == "k3") == 1)
        check("presentations are not Reviews", lambda: records["a-2"]["review_counts"]["presentations"] == 4
              and records["a-2"]["review_counts"]["unique"] == 3)
        check("a repeated identity collapses", lambda: records["a-3"]["review_counts"]["duplicate_identities_collapsed"] == 1)
        check("review_id is the identity when issue_key is missing",
              lambda: "RV:only" in [r["identity"] for r in records["a-3"]["reviews"]])
        check("a Review with no identity is counted, flagged, never merged",
              lambda: records["a-3"]["review_counts"]["unidentified"] == 1
              and records["a-3"]["review_counts"]["unique"] == 5)
        check("a Review on an unknown constraint is unassigned, not invented",
              lambda: records["a-3"]["review_counts"]["unassigned"] == 1
              and [r["assigned"] for r in records["a-3"]["reviews"] if r["identity"] == "elsewhere"] == [False])
        check("an unknown reason is UNMAPPED", lambda: UNMAPPED in summary["reviews_by_component"])
        check("failed decomposition: zero, classified", lambda: records["b-1"]["decomposition"]
              == {**records["b-1"]["decomposition"], "outcome": "DECOMPOSITION_FAILED", "n_constraints": 0,
                  "error_type": "invalid_schema"})
        check("valid decomposition with no constraint: zero, classified",
              lambda: records["b-2"]["decomposition"]["outcome"] == "NO_CONSTRAINTS"
              and records["b-2"]["decomposition"]["n_constraints"] == 0)
        check("zero-constraint requirements stay in the denominator",
              lambda: {z["case"] for z in summary["requirements"]["zero_constraint_cases"]} == {"b-1", "b-2"}
              and summary["constraints_per_requirement"]["n"] == 7)
        check("missing events: unknown, listed, not zero",
              lambda: records["c-1"]["decomposition"]["n_constraints"] is None
              and summary["requirements"]["unknown_decomposition"] == ["c-1"]
              and "events_missing" in records["c-1"]["problems"])
        check("missing details: Reviews excluded and listed",
              lambda: "details_missing" in summary["requirements"]["with_problems"]["c-2"]
              and summary["reviews_per_requirement"]["n"] == 7)
        check("a Review of an unknown-count case is not assigned to a constraint",
              lambda: summary["reviews_per_constraint"]["assigned_reviews"] == 3 + 4 + 1)
        check("Reviews per constraint include zero-Review constraints",
              lambda: summary["reviews_per_constraint"]["per_constraint"]["n"]
              == sum(r["decomposition"]["n_constraints"] or 0 for r in records.values()))
        check("accepted Assumptions are not Reviews",
              lambda: records["d-1"]["review_counts"]["unique"] == 1
              and records["d-1"]["review_counts"]["assumptions_accepted_by_policy"] == 2)
        check("the recorded sensitivity is kept", lambda: records["d-1"]["review_sensitivity"] == 0.5
              and summary["review_sensitivity_recorded"]["0.5"] == 1)
        check("text deduplication is reported beside the identity count",
              lambda: records["d-1"]["decomposition"]["n_constraints"] == 2
              and records["d-1"]["decomposition"]["n_constraints_text_dedup"] == 1)
        check("totals add up", lambda: summary["reviews_per_requirement"]["total"]
              == sum(r["review_counts"]["unique"] for r in records.values() if "details_missing" not in r["problems"]))

        # counterfactual: the same persisted issues at two sensitivities, through the production threshold
        def fake_evaluate(_runs):
            row = lambda case, risk, assumable=True: {"case": case, "issue": {}, "assessment": {"assumable": assumable, "risk": risk}}
            return [row("a-2", "2/7"), row("a-2", "6/7"), row("a-2", "1/7", assumable=False)], 1, {}
        only = [records["a-2"], records["a-1"]]
        # Policy-volume statistics accept assessed synthetic issues, without campaign replay.
        cf = sens.counterfactual(fake_evaluate(None)[0], only, sensitivities=(0.0, 0.5, 1.0))
        at = lambda s: cf["by_sensitivity"][s]["reviews_per_requirement"]
        check("1.0: every admitted issue is a Review", lambda: at("1.0")["total"] == 3)
        check("0.5: only risk >= 4/7 or not assumable", lambda: at("0.5")["total"] == 2)
        check("0.0: only the not assumable", lambda: at("0.0")["total"] == 1)
        check("counterfactual denominators include zero-Review requirements", lambda: at("0.0")["n"] == 2)
        check("row-count cross-check holds", lambda: cf["row_count_mismatch"] == {})

    # descriptive statistics against the standard library
    values = [0, 1, 1, 2, 3, 5, 8, 13, 21, 2]
    d = describe(values)
    check("mean", lambda: abs(d["mean"] - statistics.mean(values)) < 1e-4)
    check("median", lambda: d["median"] == statistics.median(values))
    check("sample sd", lambda: abs(d["sd_sample"] - statistics.stdev(values)) < 1e-4)
    check("population sd", lambda: abs(d["sd_population"] - statistics.pstdev(values)) < 1e-4)
    check("p75/p90 inclusive interpolation", lambda: (d["p75"], d["p90"]) == tuple(
        round(statistics.quantiles(values, n=20, method="inclusive")[i], 4) for i in (14, 17)))
    check("shares", lambda: (d["zero"]["n"], d["one"]["n"], d["multiple"]["n"]) == (1, 2, 7))
    check("distribution sums to n", lambda: sum(d["distribution"].values()) == len(values))
    check("empty", lambda: describe([]) == {"n": 0})

    print(f"{checks} checks, " + ("all passed" if not failures else f"{failures} failed"))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
