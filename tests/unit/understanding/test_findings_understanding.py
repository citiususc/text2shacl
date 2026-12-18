"""findings on the Understanding side:,,,, (offline, no model).

uses the dcat-15 C5 evidence extracted before the campaigns were retired: the second historical gap phrase
("dates when the catalog was last modified") is a reconstruction, not the constraint's words, and must stay refused.
"""
from tests.support.paths import ROOT as TEST_ROOT

import sys

ROOT = TEST_ROOT

from text2shacl.understanding.grounding.semantic_completion import (  # noqa: E402
    recover_constraint_fragment,
    semantic_gap_id,
    validate_semantic_gap,
)
from text2shacl.understanding.grounding.grounder import evidence_superclasses  # noqa: E402
from text2shacl.understanding.linking import runner as linking_runner  # noqa: E402
from text2shacl.understanding.linking.contracts import DecisionMethod  # noqa: E402
from text2shacl.understanding.target_selection import selector  # noqa: E402
from text2shacl.text.modal_expressions import MODAL, first_modal, subject_before_modal  # noqa: E402
from text2shacl.understanding import requirement_decomposer  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append((name, bool(condition)))
    print(("ok   " if condition else "FAIL ") + name)


C5 = ("If you choose to record the dates when the catalog was formally issued or last modified, you may provide at "
      "most one of each, and they must be formatted strictly as either a date or a date-time value.")


def gap(phrase, constraint_id="C5"):
    value = {"constraint_id": constraint_id, "kind": "MISSING_TERM", "mention_id": None, "phrase": phrase,
             "role": "property", "nominated": [], "parameter": None, "proposed_value": None, "alternatives": [],
             "detail": None}
    value["gap_id"] = semantic_gap_id(value)
    return value


def refused(value, text):
    try:
        validate_semantic_gap(value, constraint_text=text)
    except ValueError as exc:
        return str(exc)
    return None


def constraint_fragment_checks():
    literal = "dates when the catalog was formally issued"
    check("a verbatim phrase is returned unchanged", recover_constraint_fragment(literal, C5) == literal)
    check("whitespace, typographic quotes and edge punctuation are normalized to the constraint's own span",
          recover_constraint_fragment("  dates when the catalog\nwas formally issued.", C5) == literal
          and recover_constraint_fragment("“date-time value”", 'a "date-time value" here')
          == '"date-time value"')
    check("(dcat-15 C5 evidence): the reconstructed phrase 'dates when the catalog was last modified' is NOT "
          "recovered (it is not the constraint's words)",
          recover_constraint_fragment("dates when the catalog was last modified", C5) is None)
    check("case, word order and spelling are never relaxed",
          recover_constraint_fragment("Dates when the catalog was formally issued", C5) is None
          and recover_constraint_fragment("catalog the when dates", C5) is None
          and recover_constraint_fragment("dates when the catalogue was formally issued", C5) is None)
    check("an ambiguous fragment (two occurrences) is not recovered",
          recover_constraint_fragment("one.", "one value or one label") is None)
    check("a fragment of another constraint is not recovered",
          recover_constraint_fragment("must list at least one dataset", C5) is None)
    check("an empty or non-text phrase recovers nothing",
          recover_constraint_fragment("  . ", C5) is None and recover_constraint_fragment(None, C5) is None)
    message = refused(gap("dates when the catalog was last modified"), C5)
    check(f'the refusal names the phrase so the existing format retry can ask for the original fragment ({message})', message and "dates when the catalog was last modified" in message
          and "exact words" in message)
    check("the constraint's own fragment passes validation", refused(gap(literal), C5) is None)
    source = (ROOT / "src/text2shacl/understanding/grounding/grounder.py").read_text(encoding="utf-8")
    check("the Grounder recovers only through recover_constraint_fragment, from its own constraint text",
          "recover_constraint_fragment(phrase, self.constraint[\"text\"])" in source)


def linking_decision_method_checks():
    check("'deterministic_exact' is no linking decision method",
          "deterministic_exact" not in DecisionMethod.__args__)
    check("the Linker judgements are model selection, no-candidates and revision only",
          linking_runner.LINKER_JUDGEMENTS == frozenset({"model_selection", "deterministic_no_candidates",
                                                         "linker_revision"}))


def target_response_checks():
    fields = set(selector.TargetSelectorResponse.__dataclass_fields__)
    check("the Target Selector response has no best_ref field", "best_ref" not in fields
          and "best_ref" not in selector.TargetSelectionResult.__dataclass_fields__)
    check("the reply contract is exactly target_ref, no_target_reason, rationale",
          selector._RESPONSE_KEYS == ("target_ref", "no_target_reason", "rationale"))
    import inspect
    check("the automatic target ladder takes no best_ref",
          "best_ref" not in inspect.signature(selector.assumed_target_selection).parameters)
    source = inspect.getsource(selector)
    check("no best_ref reference is left in the selector", "best_ref" not in source)


def modal_word_checks():
    check("whole modal words, any case", bool(first_modal("Each Item MUST have a label"))
          and bool(first_modal("it Shall be")) and bool(first_modal("a value has to be given")))
    check("a word containing a modal is not one ('mustard', 'shallow', 'canopy', 'maybe')",
          first_modal("Mustard seeds in a shallow canopy, maybe") is None)
    check("the T4 subject stops at the first whole modal ('Mustard seeds should be listed')",
          subject_before_modal("Mustard seeds should be listed") == "Mustard seeds ")
    check("a modal inside a quoted literal is part of the value",
          subject_before_modal('A note "must" be quoted; the record shall exist') == 'A note "must" be quoted; the record ')
    check("no modal -> the whole text", subject_before_modal("Every invoice has a date") == "Every invoice has a date")
    check("the Decomposer and the Target Selector share one modal recognizer",
          requirement_decomposer._MODAL is MODAL and selector._MODAL is MODAL)
    import inspect
    check("T4 no longer splits on the substrings 'must'/'shall'",
          'split("must")' not in inspect.getsource(selector) and "subject_before_modal" in inspect.getsource(selector))


def evidence_hierarchy_checks():
    facts = [{"kind": "SUBCLASS_OF", "subject": "ex:Manager", "object": "ex:Employee"},
             {"kind": "SUBCLASS_OF", "subject": "ex:Employee", "object": "ex:Person"},
             {"kind": "SUBCLASS_OF", "subject": "ex:A", "object": "ex:B"},
             {"kind": "SUBCLASS_OF", "subject": "ex:B", "object": "ex:A"},
             {"kind": "DOMAIN", "subject": "ex:name", "object": "ex:Person"}]
    check("a class is compatible with itself", "ex:Person" in evidence_superclasses("ex:Person", facts))
    check("direct and transitive subclasses reach the declared domain",
          "ex:Person" in evidence_superclasses("ex:Employee", facts)
          and "ex:Person" in evidence_superclasses("ex:Manager", facts))
    check("the closure never goes down the hierarchy (Person is not an Employee)",
          "ex:Employee" not in evidence_superclasses("ex:Person", facts))
    check("an unrelated class or a class without facts is only itself",
          evidence_superclasses("ex:Invoice", facts) == {"ex:Invoice"})
    check("a cyclic hierarchy terminates", evidence_superclasses("ex:A", facts) == {"ex:A", "ex:B"})


def main():
    constraint_fragment_checks()
    linking_decision_method_checks()
    target_response_checks()
    modal_word_checks()
    evidence_hierarchy_checks()
    failed = [name for name, ok in CHECKS if not ok]
    if failed:
        print(f"{len(failed)} of {len(CHECKS)} checks FAILED")
        return 1
    print(f"{len(CHECKS)} checks, all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
