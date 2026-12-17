"""One vocabulary and one rule for where an authoritative target comes from, read alike by the grounding
authority, the Critic and the Constraint Validator — offline.

    python tests/unit/understanding/test_target_provenance.py

Before the Direct validator's ``target_provenance_consistent`` accepted CONFIGURED, INHERITED_SCOPE and
EXPLICIT_MENTION only: a Direct artifact whose target was completed by the automatic best-effort decision or chosen
explicitly by a person — origins the authority produces and the Critic presents — failed with PROVENANCE_ERROR.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

HERE = Path(__file__).resolve().parent

from rdflib import Graph  # noqa: E402

from text2shacl.generation.critic.agent import _target_block  # noqa: E402
from text2shacl.generation.validation import validator  # noqa: E402
from text2shacl.understanding.grounding.grounding_input import focus_provenance  # noqa: E402
from text2shacl.understanding.target_provenance import (  # noqa: E402
    ORIGIN_OF_SOURCE, TARGET_ORIGINS, provenance_problem)
from text2shacl.workflows.state import TargetOrigin  # noqa: E402

CHECKS = []
IRI = "http://example.org/lib#Book"
MENTION = {"mention_id": "M1", "text": "book"}
VALID = {
    "CONFIGURED": {"origin": "CONFIGURED", "kind": "CLASS", "configured_term": IRI, "mention_id": None},
    "EXPLICIT_MENTION": {"origin": "EXPLICIT_MENTION", "kind": "CLASS", "mention_id": "M1"},
    "INHERITED_SCOPE": {"origin": "INHERITED_SCOPE", "kind": "CLASS", "mention_id": None},
    "AUTOMATIC_BEST_EFFORT": {"origin": "AUTOMATIC_BEST_EFFORT", "kind": "CLASS", "mention_id": None},
    "EXPLICIT": {"origin": "EXPLICIT", "kind": "CLASS", "mention_id": None},
}
INVALID = {
    "CONFIGURED without its configured term": {"origin": "CONFIGURED", "kind": "CLASS", "mention_id": None},
    "CONFIGURED with a mention": {**VALID["CONFIGURED"], "mention_id": "M1"},
    "EXPLICIT_MENTION without its mention": {"origin": "EXPLICIT_MENTION", "kind": "CLASS", "mention_id": None},
    "INHERITED_SCOPE with a mention of the constraint": {**VALID["INHERITED_SCOPE"], "mention_id": "M1"},
    "AUTOMATIC_BEST_EFFORT with a mention": {**VALID["AUTOMATIC_BEST_EFFORT"], "mention_id": "M1"},
    "EXPLICIT with a mention": {**VALID["EXPLICIT"], "mention_id": "M1"},
    "an unknown origin": {"origin": "INFERRED", "kind": "CLASS", "mention_id": None},
    "no origin": {"kind": "CLASS", "mention_id": None},
}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def validator_status(target):
    report = validator._Report("DIRECT_SPARQL_SYNTHESIS")
    direct = {"result": {"used_iris": [], "supporting_fact_ids": [], "interpretation": {}},
              "context": {"facts": []}, "target": {"iri": IRI, **target}, "authorized_iris": [IRI]}
    validator._direct_provenance(report, {"graph": Graph(), "root_shape_iri": IRI + "-shape"}, direct)
    return next(c for c in report.checks if c["code"] == "target_provenance_consistent")


def main():
    check("the contract's origins are exactly the state's TargetOrigin", set(TARGET_ORIGINS) == set(get_args(TargetOrigin)))
    for origin, target in VALID.items():
        status = validator_status(target)
        block = _target_block(SimpleNamespace(target={"iri": IRI, "supporting_fact_ids": [], **target},
                                              mentions=[MENTION]))
        check(f"{origin}: consistent for the contract, the Validator (PASS) and the Critic (same origin and mention)",
              provenance_problem(target) is None and status["status"] == "PASS"
              and block["origin"] == origin and block["mention_id"] == target["mention_id"])
    for name, target in INVALID.items():
        status = validator_status(target)
        check(f"refused: {name} (Validator FAIL, PROVENANCE_ERROR)",
              provenance_problem(target) is not None and status["status"] == "FAIL")
    for source, origin in ORIGIN_OF_SOURCE.items():
        check(f"the authority reads selection source {source!r} as {origin}, without a mention",
              focus_provenance({"target_selection": {"selection": {"source": source}}, "links": []}) == (origin, None))
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
