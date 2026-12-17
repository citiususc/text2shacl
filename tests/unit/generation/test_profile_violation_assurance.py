"""L2-FIX: a SHACL-profile violation that makes a validation record INVALID removes its assurance.

Contract (ConstraintValidationResult, SO-R): ``INVALID => assurance is None``. Before the fix,
``with_profile_report`` changed ``status`` to INVALID but kept the previous assurance (review finding L2,
pre-existing, LOW: no approval bypass, since ``is_approved`` reads the status first). Deterministic: no model,
embedding or provider call.
"""
import copy
import sys


from text2shacl.shacl.profiles import (PROFILE_LAYER, PROFILE_PASS, PROFILE_TERMINAL, PROFILE_VIOLATION,
                                  profile_checked, profile_failure, with_profile_report)
from text2shacl.generation.critic.validation import is_approved

CHECKS = []


def check(name, value):
    CHECKS.append(bool(value))
    print(("ok  " if value else "FAIL ") + name)


def record(status="VALID", assurance="COMPILED_FROM_IR", mode="COMPILED_CORE", checks=None, issues=None):
    return {"constraint_id": "C1", "status": status, "assurance": assurance, "implementation": "CORE",
            "generation_mode": mode, "reason": None,
            "checks": list(checks if checks is not None else [{"layer": "SHACL_META", "code": "ok", "status": "PASS",
                                                                 "detail": "fine"}]),
            "issues": list(issues or []), "artifact_query_sha256": None, "artifact_digest": "d" * 64}


def report(status="FAIL", profiles=("P1",), scope="ARTIFACT", n=1):
    violations = [{"profile_id": profiles[i % len(profiles)], "focus_node": f"urn:x:f{i}", "component": "sh:C",
                   "message": f"m{i}", "severity": "Violation"} for i in range(n if status != "PASS" else 0)]
    return {"scope": scope, "status": status, "profile_ids": list(profiles), "violations": violations, "warnings": []}


def main():
    # 1. The defect: compiled, approved record + repairable violation.
    before = record()
    frozen = copy.deepcopy(before)
    check("precondition: the compiled VALID record is approved", is_approved(before))
    out = with_profile_report(before, report("FAIL"))
    check("L2 FAIL: status INVALID", out["status"] == "INVALID")
    check("L2 FAIL: assurance removed (INVALID => assurance None)", out["assurance"] is None)
    check("L2 FAIL: earlier checks kept, profile FAIL check appended",
          out["checks"][:-1] == frozen["checks"] and out["checks"][-1]["layer"] == PROFILE_LAYER
          and out["checks"][-1]["code"] == PROFILE_VIOLATION and out["checks"][-1]["status"] == "FAIL")
    check("L2 FAIL: an ERROR issue for the profile is appended",
          len(out["issues"]) == 1 and out["issues"][0]["code"] == PROFILE_VIOLATION
          and out["issues"][0]["severity"] == "ERROR")
    check("L2 FAIL: the profile report is recorded", out["profile_validation"]["status"] == "FAIL"
          and out["profile_validation"]["profile_ids"] == ["P1"])
    check("L2 FAIL: not approved", not is_approved(out))
    check("L2 FAIL: profile_checked / profile_failure read it", profile_checked(out)
          and profile_failure(out) == PROFILE_VIOLATION)
    check("L2 FAIL: every other field unchanged",
          {k: v for k, v in out.items() if k not in ("status", "assurance", "checks", "issues", "profile_validation")}
          == {k: v for k, v in frozen.items() if k not in ("status", "assurance", "checks", "issues")})
    check("L2 FAIL: the input record is not mutated", before == frozen)

    # 2. Non-repairable violation.
    out = with_profile_report(record(), report("FAIL_NON_REPAIRABLE"))
    check("L2 FAIL_NON_REPAIRABLE: INVALID, PROFILE_TERMINAL, assurance None, not approved",
          out["status"] == "INVALID" and profile_failure(out) == PROFILE_TERMINAL and out["assurance"] is None
          and not is_approved(out))

    # 3. A conforming profile changes neither status nor assurance.
    for assurance, mode in (("COMPILED_FROM_IR", "COMPILED_CORE"), ("COMPILED_FROM_IR", "COMPILED_SPARQL"),
                            ("STRUCTURALLY_VERIFIED", "SYNTHESIZED_FROM_REQUIREMENT")):
        base = record(assurance=assurance, mode=mode)
        out = with_profile_report(base, report("PASS", profiles=("P1", "P2")))
        check(f"PASS ({mode}): status and assurance {assurance} kept, PASS check recorded",
              out["status"] == "VALID" and out["assurance"] == assurance
              and out["checks"][-1]["code"] == PROFILE_PASS and out["issues"] == base["issues"])
    passed = with_profile_report(record(status="VALID_WITH_WARNINGS"), report("PASS"))
    check("PASS on VALID_WITH_WARNINGS keeps the status and assurance",
          passed["status"] == "VALID_WITH_WARNINGS" and passed["assurance"] == "COMPILED_FROM_IR")

    # 4. Structurally verified + approved critique.
    structural = record(assurance="STRUCTURALLY_VERIFIED", mode="SYNTHESIZED_FROM_REQUIREMENT")
    critique = {"status": "APPROVED"}
    check("precondition: structural record with an approved critique is approved", is_approved(structural, critique))
    out = with_profile_report(structural, report("FAIL"))
    check("L2 structural: INVALID, assurance None, not approved even with an approved critique",
          out["status"] == "INVALID" and out["assurance"] is None and not is_approved(out, critique))

    # 6. An already INVALID record stays INVALID without assurance.
    invalid = record(status="INVALID", assurance=None,
                     checks=[{"layer": "IRI_SAFETY", "code": "x", "status": "FAIL", "detail": "d"}],
                     issues=[{"layer": "IRI_SAFETY", "code": "x", "severity": "ERROR"}])
    out = with_profile_report(invalid, report("FAIL", scope="DOCUMENT"))
    check("already INVALID + FAIL: INVALID, None, both failures kept",
          out["status"] == "INVALID" and out["assurance"] is None and len(out["checks"]) == 2
          and len(out["issues"]) == 2)

    # 7. Several profiles and successive verdicts (artifact PASS, then document FAIL).
    first = with_profile_report(record(), report("PASS", profiles=("P1", "P2")))
    second = with_profile_report(first, report("FAIL", profiles=("P1", "P2"), scope="DOCUMENT", n=7))
    profile_checks = [c for c in second["checks"] if c["layer"] == PROFILE_LAYER]
    check("artifact PASS then document FAIL: INVALID, assurance None, both profile checks kept",
          second["status"] == "INVALID" and second["assurance"] is None
          and [c["status"] for c in profile_checks] == ["PASS", "FAIL"])
    check("several profiles: the PASS detail names both", "P1, P2" in profile_checks[0]["detail"])
    check("seven violations: bounded summary (+2 more) kept", profile_checks[1]["detail"].endswith("(+2 more)"))
    check("the intermediate record is not mutated", first["status"] == "VALID"
          and first["assurance"] == "COMPILED_FROM_IR")

    # 8. Invariant over every combination: INVALID => assurance None.
    ok = True
    for status in ("VALID", "VALID_WITH_WARNINGS", "INVALID"):
        for assurance in (None, "COMPILED_FROM_IR", "STRUCTURALLY_VERIFIED"):
            for verdict in ("PASS", "FAIL", "FAIL_NON_REPAIRABLE"):
                if status == "INVALID" and assurance is not None:
                    continue  # not a well-formed input record
                out = with_profile_report(record(status=status, assurance=assurance), report(verdict))
                ok &= not (out["status"] == "INVALID" and out["assurance"] is not None)
                ok &= (verdict == "PASS") == (out["status"] == status) or status == "INVALID"
    check("invariant: no output record is INVALID with an assurance (all combinations)", ok)

    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
