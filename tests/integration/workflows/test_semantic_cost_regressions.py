"""regression checks for the semantic and cost fixes of the diagnosis.

    python tests/integration/workflows/test_semantic_cost_regressions.py

Each group pins one defect found in the full-ontology campaign (the recorded regression fixture),
diagnosed in the recorded analysis:

* F1 signed number words: "this integer must be negative one or lower" writes -1 (chemrof-1 lost its whole document
  because the literal check refused both "-1" and the model's retry "negative one").
* F3 restated constraints: the classification of an "uncovered" sentence that only restates a constraint the
  decomposition already has (same words and operator) is dropped, with its provenance (13 duplicates in 9 cases: each
  one linked, grounded and generated twice, duplicate shapes).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(("ok   " if condition else "FAIL ") + name)


def f1_signed_number_words():
    from text2shacl.text.number_words import signed_word_numbers, word_numbers
    from text2shacl.understanding.grounding.grounder import _value_written
    text = "Furthermore, this integer must be negative one or lower."
    check("F1 -1 written as 'negative one'", _value_written("-1", "INTEGER", text))
    check("F1 -2 written as 'minus two'", _value_written("-2", "INTEGER", "at least minus two degrees"))
    check("F1 -21 written as 'negative twenty-one'", _value_written("-21", "INTEGER", "negative twenty-one"))
    check("F1 -1.0 DECIMAL written as 'negative one'", _value_written("-1.0", "DECIMAL", text))
    check("F1 -1 NOT written by a bare 'one'", not _value_written("-1", "INTEGER", "exactly one value"))
    check("F1 -2 NOT written by 'negative one'", not _value_written("-2", "INTEGER", text))
    check("F1 digits unchanged: -1 written as '-1'", _value_written("-1", "INTEGER", "must be -1 or lower"))
    check("F1 positives unchanged ('one' writes 1)", _value_written("1", "INTEGER", "exactly one value"))
    check("F1 signed_word_numbers reads the sign", signed_word_numbers("negative one, minus 3, two") == {-1, 2})
    check("F1 word_numbers unchanged (unsigned reading)", word_numbers("negative one") == {1})
    # #3: the sign is exclusive - "negative one" never supports the positive literal.
    check("F1 1 NOT written by 'negative one'", not _value_written("1", "INTEGER", text))
    check("F1 2 NOT written by 'minus two'", not _value_written("2", "INTEGER", "at least minus two degrees"))
    check("F1 0 written as 'zero'", _value_written("0", "INTEGER", "must be zero"))
    check("F1 1 still written when 'one' also appears unsigned", _value_written("1", "INTEGER",
                                                                               "negative one or at most one"))


def f3_restated_constraints():
    import contextlib
    import io
    import tests.support.workflow as s
    from text2shacl.understanding.requirement_decomposer import RequirementDecomposerAgent
    from text2shacl.runtime.tracing.capture import decision_decomposition
    lot = "The record may include a direct link to at most one Lot."
    requirement = ("Every record must have exactly one title. The record may include a direct link to at most one Lot, "
                   "representing a qualitative, quantitative or strategic subdivision of the goods, services or works "
                   "to be procured within the overall procurement procedure.")
    main_reply = {"constraints": [{"text": "Every record must have exactly one title.", "logical_operator": None},
                                  {"text": lot, "logical_operator": None}]}
    sentence = requirement[requirement.index("The record may"):]
    # As in the campaign: the main reply gave no source_text; the classification quotes its whole sentence.
    restated = {"constraints": [{"text": "  the record may include a direct link to at most one Lot. ",
                                 "logical_operator": None, "source_text": sentence}]}
    model = s.ScriptedModel(main_reply, restated)
    request = s.GenerationRequest(constraint=requirement, ontology=s.ONTOLOGY)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = RequirementDecomposerAgent(model)({"request": request})
    constraints = result.get("constraints") or []
    check("F3 the uncovered sentence was classified (2 model calls)", len(model.calls) == 2)
    check(f"F3 the restatement is not added: 2 constraints ({len(constraints)})",
          [c["text"] for c in constraints] == ["Every record must have exactly one title.", lot])
    # contract deliberately reopened: this check used to require "not left unresolved",
    # but the sentence was covered ONLY through the dropped restatement's source pointer (the kept text "The record may
    # include a direct link to at most one Lot." covers < 50 % of the sentence's content tokens). Dropping the
    # restatement left the sentence silently uncovered; it is now an explicit unresolved candidate.
    check("F3 the sentence covered only by the dropped pointer is left explicitly unresolved (A1)",
          [(u["text"], u.get("reason")) for u in result.get("unresolved_candidates") or []]
          == [(sentence, "RESTATEMENT_COVERAGE_UNVERIFIED")])
    dropped = result.get("duplicates_dropped") or []
    check("F3 the dropped restatement is recorded with what it duplicates and its sentence",
          len(dropped) == 1 and dropped[0]["duplicate_of"] == "C2" and dropped[0]["source_text"].startswith(
              "The record may include a direct link to at most one Lot, representing"))
    decision = decision_decomposition(constraints, [], duplicates=dropped)
    check("F3 the decomposition decision records it (and only when some)",
          decision.get("duplicates_dropped") == dropped
          and "duplicates_dropped" not in decision_decomposition(constraints, []))
    different = {"constraints": [{"text": lot, "logical_operator": "NOT", "source_text": sentence}]}
    model = s.ScriptedModel(main_reply, different)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = RequirementDecomposerAgent(model)({"request": request})
    check("F3 same words with another operator is not a restatement (kept)",
          len(result.get("constraints") or []) == 3 and not result.get("duplicates_dropped"))


def f3_duplicate_provenance_after_renumbering():
    """#2: ``duplicate_of`` names the kept constraint by its FINAL id (ids are renumbered after sorting)."""
    import contextlib
    import io
    import tests.support.workflow as s
    from text2shacl.understanding.requirement_decomposer import RequirementDecomposerAgent
    first = "Every record must have exactly one title."
    lot = "The record may include a direct link to at most one Lot."
    last = ("The record may include a direct link to at most one Lot, representing a qualitative, quantitative or "
            "strategic subdivision of the goods, services or works to be procured within the overall procurement "
            "procedure.")
    requirement = first + " " + last
    model = s.ScriptedModel({"constraints": [{"text": lot, "logical_operator": None}]},
                            {"constraints": [{"text": first, "logical_operator": None, "source_text": first}]},
                            {"constraints": [{"text": lot, "logical_operator": None, "source_text": last}]})
    request = s.GenerationRequest(constraint=requirement, ontology=s.ONTOLOGY)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = RequirementDecomposerAgent(model)({"request": request})
    ids = {c["text"]: c["constraint_id"] for c in result.get("constraints") or []}
    dropped = result.get("duplicates_dropped") or []
    check(f"F3 renumbered: title C1, Lot C2 ({ids})", ids == {first: "C1", lot: "C2"})
    check("F3 duplicate_of names the kept Lot constraint by its final id (C2)",
          len(dropped) == 1 and dropped[0]["duplicate_of"] == ids.get(lot))


def rl_cooldown_lock_bounded_by_deadline():
    """#1: a held cooldown lock never keeps a call past its deadline."""
    import fcntl
    import tempfile
    import threading
    import time
    from pathlib import Path
    from unittest import mock
    from text2shacl.inference.policy import (ModelDeadlineExceeded, ProviderCooldown, RetryPolicy, TimeoutPolicy,
                                        call_with_policy)
    with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"TEXT2SHACL_PROVIDER_STATE_DIR": directory}):
        cooldown = ProviderCooldown("https://review.invalid", "fake")
        with Path(directory, cooldown.key + ".json.lock").open("a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            timer = threading.Timer(1.0, lambda: fcntl.flock(held, fcntl.LOCK_UN))
            timer.start()
            stats, raised, started = {}, False, time.monotonic()
            try:
                call_with_policy(lambda d: "ok", RetryPolicy(coordinate_cooldown=True), TimeoutPolicy(model_seconds=.05),
                                 is_transient=lambda e: False, cooldown=cooldown, telemetry=stats)
            except ModelDeadlineExceeded:
                raised = True
            elapsed = time.monotonic() - started
            timer.join()
        check(f"RL held lock: the deadline is honoured ({elapsed:.3f}s < 0.5s), ModelDeadlineExceeded",
              raised and elapsed < 0.5)
        value = call_with_policy(lambda d: "ok", RetryPolicy(coordinate_cooldown=True), TimeoutPolicy(model_seconds=5),
                                 is_transient=lambda e: False, cooldown=cooldown, telemetry={})
        check("RL free lock: the call proceeds as before", value == "ok")


GROUPS = [f1_signed_number_words, f3_restated_constraints, f3_duplicate_provenance_after_renumbering,
          rl_cooldown_lock_bounded_by_deadline]


def main():
    for group in GROUPS:
        group()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
