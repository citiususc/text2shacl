"""The durable Target Selector record (``text2shacl.understanding.target_selection.result``): every reference a
persisted selection makes resolves without reconstruction — ``source`` link: each link id to an active
EntityLink of the constraint's linking result (not copied); ``source`` configured: ``configured_term`` and the
decision's ``evidence_ids`` to the one ConfiguredTerm the record keeps, a target term of this constraint whose
URI is the target's. No configured provenance for a textual target or no target.

Records come from the real ``select_target`` (fake models) and are then tampered with.

    python tests/unit/understanding/test_ontology_target_selection_result.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from tests.support.target_selection import (  # noqa: E402
    BOOK,
    CLASS,
    EX,
    PROPERTY,
    SCOPE,
    AUTHOR,
    Model,
    configured,
    linking,
    none,
    pick,
    term,
)

from text2shacl.understanding.target_selection.result import (  # noqa: E402
    TargetSelectionRecordError,
    constraint_target_selection,
    validate_constraint_target_selection,
)
from text2shacl.understanding.target_selection.selector import TargetSelectionResult, select_target  # noqa: E402

CHECKS = []
VOLUME = EX + "Volume"
LINKED = linking(SCOPE, term("Book", "CLASS", BOOK, CLASS), term("author", "PROPERTY", AUTHOR, PROPERTY))
TARGET = configured("target", VOLUME)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def configured_record(terms=(TARGET,), kind="CLASS"):
    return constraint_target_selection("C1", select_target(LINKED, scope_text=SCOPE, model=None,
                                                           configured_terms=list(terms),
                                                           configured_target_kind=kind))


def textual_record():
    return constraint_target_selection("C1", select_target(LINKED, scope_text=SCOPE, model=Model(pick("T1"))))


def refused(record, **kwargs):
    try:
        validate_constraint_target_selection(record, **kwargs)
    except TargetSelectionRecordError as exc:
        return exc.field
    return None


def edited(record, edit):
    value = copy.deepcopy(record)
    edit(value)
    return value


def main():
    configured_checks()
    tamper_checks()
    textual_checks()
    no_target_checks()
    builder_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def configured_checks():
    record = configured_record([configured("property", AUTHOR, n=2), TARGET])
    cited = record["selection"]["configured_term"]
    resolved = [t for t in record["configured_terms"] if t["evidence_id"] == cited]
    check("configured: the cited id resolves, from the durable record alone, to exactly the ConfiguredTerm that "
          "authorised it — the original, unchanged, not rebuilt from the URI",
          resolved == [TARGET] and record["decision"]["evidence_ids"] == [cited]
          and record["selection"]["target"]["uri"] == TARGET["uri"])
    check("configured: only the cited term is kept (not the run's configured property)",
          record["configured_terms"] == [TARGET])
    check("configured: the kind is the selection's (NODE here), the term carries none",
          configured_record(kind="NODE")["selection"]["target"]["kind"] == "NODE" and "kind" not in TARGET)
    check("configured: valid against the run's terms as given, and plain JSON",
          validate_constraint_target_selection(record, configured_terms=[TARGET, configured("property", AUTHOR, 2)])
          is record and json.loads(json.dumps(record)) == record)
    scoped = configured("target", VOLUME, scope={"type": "constraint", "constraint_id": "C1"})
    check("configured: a term scoped to this constraint resolves too",
          validate_constraint_target_selection(configured_record([scoped])) is not None)


def tamper_checks():
    record = configured_record()
    check("missing provenance: the cited term removed -> refused",
          refused(edited(record, lambda v: v.update(configured_terms=[]))) == "selection.configured_term")
    check("wrong URI: term A, selection URI B -> refused (exact IRI; validate_target_selection, given the held "
          "term)",
          refused(edited(record, lambda v: (v["selection"]["target"].update(uri=BOOK),
                                            v["decision"].update(target_uri=BOOK))))
          == "selection.configured_term")
    check("wrong role: a property term backing the target -> refused",
          refused(edited(record, lambda v: v["configured_terms"][0].update(role="property")))
          == "selection.configured_term")
    check("wrong scope: a C2 term cited by C1 -> refused",
          refused(edited(record, lambda v: v["configured_terms"][0].update(
              scope={"type": "constraint", "constraint_id": "C2"}))) == "selection.configured_term")
    collision = {**TARGET, "uri": BOOK}
    check("collision: one id, two different terms in the record -> refused; the same term twice too",
          refused(edited(record, lambda v: v["configured_terms"].append(collision)))
          == "configured_terms[1].evidence_id"
          and refused(edited(record, lambda v: v["configured_terms"].append(dict(TARGET))))
          == "configured_terms[1].evidence_id")
    check("collision with the run's terms: the record's term is not the one given under its id -> refused, and a "
          "run naming one id twice with different content -> refused",
          refused(record, configured_terms=[collision]) == "configured_terms"
          and refused(record, configured_terms=[TARGET, collision]) == "configured_terms")
    check("the decision's evidence ids must be exactly the cited term (an extra or another id -> refused)",
          refused(edited(record, lambda v: v["decision"].update(evidence_ids=["ev:run-1:9"])))
          == "decision.evidence_ids"
          and refused(edited(record, lambda v: v["decision"].update(evidence_ids=["ev:run-1:1", "ev:run-1:9"])))
          == "decision.evidence_ids")
    check("a term that breaks its own contract (not an IRI) -> refused by validate_configured_term",
          refused(edited(record, lambda v: v["configured_terms"][0].update(uri="not a uri")))
          == "configured_terms[0].uri")


def textual_checks():
    record = textual_record()
    check("textual: resolves by link_ids against the constraint's linking result only — no configured term kept",
          record["selection"]["source"] == "link" and record["configured_terms"] == []
          and validate_constraint_target_selection(record, linking_result=LINKED) is record)
    check("textual: a link id the linking result does not have -> refused (the links are not copied, they resolve)",
          refused(record, linking_result={**LINKED, "links": LINKED["links"][1:]}) == "selection.link_ids[0]")
    check("textual: a configured term slipped in, or a cited configuration evidence id -> refused (the sources stay "
          "apart)",
          refused(edited(record, lambda v: v.update(configured_terms=[TARGET]))) == "configured_terms"
          and refused(edited(record, lambda v: v["decision"].update(evidence_ids=["ev:run-1:1"])))
          == "decision.evidence_ids")
    forged = edited(record, lambda v: (v["selection"].update(source="configured", link_ids=[],
                                                             configured_term="ev:run-1:1"),
                                       v["decision"].update(from_link_ids=[], from_configured=True)))
    check("textual turned configured without its term -> refused (provenance never inferred from the URI)",
          refused(forged) == "selection.configured_term")


def no_target_checks():
    unlinked = linking(SCOPE, term("Book", "CLASS", None))
    deterministic = constraint_target_selection("C1", select_target(unlinked, scope_text=SCOPE, model=None))
    declined = constraint_target_selection("C1", select_target(LINKED, scope_text=SCOPE,
                                                               model=Model(none("not_mentioned"))))
    check("no target (no_linked_class_term, not_mentioned): no configured provenance, no cited evidence",
          all(r["configured_terms"] == [] and r["decision"]["evidence_ids"] == [] and r["selection"]["target"] is None
              for r in (deterministic, declined)))
    check("no target with a spurious configured term -> refused",
          refused(edited(declined, lambda v: v.update(configured_terms=[TARGET]))) == "configured_terms")


def builder_checks():
    result = select_target(LINKED, scope_text=SCOPE, model=None, configured_terms=[TARGET],
                           configured_target_kind="CLASS")
    bare = TargetSelectionResult(result.decision, result.selection)
    try:
        constraint_target_selection("C1", bare)
        trusted = True
    except TargetSelectionRecordError as exc:
        trusted = exc.field != "selection.configured_term"
    check("builder: a configured result without its term is refused (no provenance, no record)", not trusted)
    lying = TargetSelectionResult(result.decision, result.selection, {**TARGET, "evidence_id": "ev:run-1:7"})
    try:
        constraint_target_selection("C1", lying)
        accepted = True
    except TargetSelectionRecordError:
        accepted = False
    check("builder: a runner declaring another term than the one the selection cites is refused (never trusted)",
          not accepted)
    record = constraint_target_selection("C1", result)
    result.supporting_configured_term["uri"] = BOOK
    check("builder: the record holds a copy (changing the runner's term afterwards changes nothing)",
          record["configured_terms"] == [TARGET])


if __name__ == "__main__":
    sys.exit(main())
