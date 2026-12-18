"""The Decomposer's ``qualifier_split`` gate rejects only a split-off bare permission, never a prohibition or a bound.

``requirement_decomposer.parse_decomposition`` rejects a multi-constraint reply in which one constraint "only permits
something" (``standalone_permission``): a clause such as "other reviewers are also allowed" qualifies the scope or the
quantification of another constraint and validates nothing on its own, so it must stay, word for word, in the text of
the constraint it qualifies. The reply is asked for once more; a second such reply is a ``decomposition_error`` and the
run a ``system_error`` with no constraint.

The gate owns only that structural question. It never links, selects a target or grounds; it does not rewrite a
constraint's text; a qualifier kept inside its constraint reaches the Linker exactly as the model wrote it.

Q1  a prohibition is not a permission: a permission verb whose subject is negated ("no outside properties are
    permitted", "no other details are permitted") states a closure, a constraint of its own;
Q2  a cardinality bound is not a permission: "may also specify a single chemical role", "up to one", "a maximum of
    one" bound a property;
Q3  a genuine bare permission split off from its constraint is still ``qualifier_split``, naming that constraint only;
    kept inside its constraint it is accepted, in that constraint only, word for word; a negation that does not govern
    the permission ("authors with no affiliation are also allowed") does not make it a prohibition;
Q4  a split with no permission at all is unchanged;
Q5  the six runs that ended FAILED with ``qualifier_split`` (``qualifier_split_cases``, their persisted
    Decomposer replies replayed with no model) now yield constraints and reach the Linker; the constraint texts that
    forced a retry in seven other runs are no longer rejected.

    python tests/unit/understanding/test_qualifier_split.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import AIMessage  # noqa: E402

from tests.fixtures.model_responses.qualifier_split_cases import QUALIFIER_SPLIT_FAILURES, RECOVERED_ON_RETRY  # noqa: E402
from text2shacl.workflows.base import GenerationRequest  # noqa: E402
from text2shacl.understanding.requirement_decomposer import (  # noqa: E402
    RequirementDecomposerAgent,
    atomic_constraints,
    parse_decomposition,
    standalone_permission,
)
from text2shacl.understanding.grounding.semantic_completion import uncovered_sentences  # noqa: E402

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def _reply(*texts):
    return json.dumps({"constraints": [{"text": t, "logical_operator": None} for t in texts]})


def _texts(pairs):
    return [text for text, _ in pairs] if pairs is not None else None


class _Persisted:
    """The persisted Decomposer replies for one requirement, in call order.

    A call that asks about the whole requirement (the decomposition and its retry) gets the next persisted reply; any
    other call (the classification of an uncovered sentence, not persisted with the case) fails as a backend would,
    which records the sentence as unresolved and never manufactures a constraint.
    """

    def __init__(self, requirement, replies):
        self.requirement, self.replies = requirement, list(replies)
        self.decompositions, self.other_calls = 0, 0

    def invoke(self, messages):
        if any(self.requirement in str(getattr(m, "content", "")) for m in messages):
            self.decompositions += 1
            content, finish = self.replies.pop(0)
            return AIMessage(content=content, response_metadata={"finish_reason": finish})
        self.other_calls += 1
        raise RuntimeError("no persisted reply for this call")


def _decompose(requirement, replies):
    model = _Persisted(requirement, replies)
    update = RequirementDecomposerAgent(model)({"request": GenerationRequest(constraint=requirement, ontology="")})
    return model, update


# -- Q5 (cleanest case first) -------------------------------------------------------------------------------------

def historical_closure():
    case = QUALIFIER_SPLIT_FAILURES["snik-2"]
    requirement, replies = case["requirement"], case["replies"]
    pairs, error = parse_decomposition(replies[0][0], requirement=requirement)
    check("snik-2: the first persisted reply, with 'No other details are permitted.' as its own constraint, is accepted",
          error is None and _texts(pairs)[-1] == "No other details are permitted.")
    check("snik-2: ... and so is the retry, which kept that closure in the sentence before it",
          parse_decomposition(replies[1][0], requirement=requirement)[1] is None)
    model, update = _decompose(requirement, replies)
    check("snik-2 replayed through the Decomposer: one call, three constraints, no decomposition_error",
          "decomposition_error" not in update and model.decompositions == 1
          and [c["constraint_id"] for c in update["constraints"]] == ["C1", "C2", "C3"]
          and update["constraints"][2]["text"] == "No other details are permitted.")


# -- Q1 / Q2 --------------------------------------------------------------------------------------------------------

def prohibitions_and_bounds_are_not_permissions():
    for text in ("No other details are permitted.",
                 "No outside properties are permitted aside from basic system types.",
                 "When defining a polymer part, no outside properties are permitted other than the ignored type.",
                 "The data model is strictly closed, meaning no outside properties are permitted.",
                 "The data model is strict and no outside properties are allowed other than ignored system types.",
                 "You must adhere to a strict data model where no outside properties are permitted.",
                 "Each record has a title. Nothing else is allowed.",
                 "None of the other fields are accepted.",
                 "The schema specifies that no other properties are permitted.",
                 "No additional properties, including annotations, are permitted.",
                 "Additional properties are allowed under no circumstances."):
        check(f"Q1 a negated subject of the permission verb is a prohibition, not a permission: {text!r}",
              not standalone_permission(text))
    for text in ("It may also specify a single chemical role, structured as an internal nested record.",
                 "You may also provide a single optional string to represent the name of the chemical entity.",
                 "A record may also include up to one parent class.",
                 "You can also provide a maximum of one string-formatted name.",
                 "Two or fewer names are allowed.",
                 "It may also specify between one and three chemical roles."):
        check(f"Q2 a cardinality bound is not a permission: {text!r}", not standalone_permission(text))


# -- Q3 -------------------------------------------------------------------------------------------------------------

def qualifier_stays_with_its_constraint():
    requirement = ("Every article must have a title. At least one reviewer of every article must be an expert; other "
                   "reviewers are also allowed.")
    pairs, error = parse_decomposition(_reply("Every article must have a title.",
                                              "At least one reviewer of every article must be an expert.",
                                              "Other reviewers are also allowed."), requirement=requirement)
    check("Q3 a bare permission split off from its constraint is qualifier_split, naming that constraint only",
          pairs is None and error["type"] == "qualifier_split" and "constraint 3" in error["message"]
          and "constraint 1" not in error["message"] and "constraint 2" not in error["message"])
    joined = ("At least one reviewer of every article must be an expert; other reviewers are also allowed.")
    pairs, error = parse_decomposition(_reply("Every article must have a title.", joined), requirement=requirement)
    constraints = atomic_constraints(requirement, pairs) if pairs is not None else []
    check("Q3 kept inside its constraint, the qualifier is accepted word for word, in that constraint only",
          error is None and [c["text"] for c in constraints] == ["Every article must have a title.", joined]
          and sum("other reviewers are also allowed" in c["text"] for c in constraints) == 1
          and all(c["source_requirement"] == requirement for c in constraints))
    requirement = "Every article must have a title. No other properties are permitted."
    pairs, error = parse_decomposition(_reply("Every article must have a title.", "No other properties are permitted."),
                                       requirement=requirement)
    check("Q1 a closure split from the constraint before it is its own constraint, neither dropped nor merged",
          error is None and _texts(pairs) == ["Every article must have a title.", "No other properties are permitted."])
    for text in ("Younger authors are also allowed.", "Other reviewers are also allowed.", "Other values are permitted.",
                 "Authors with no affiliation are also allowed.", "Translations without an ISBN are also accepted.",
                 "If no reviewer is an expert, other reviewers are also allowed.",
                 "Where no expert is available, other reviewers are also allowed.",
                 "Authors older than 18 are also allowed."):
        check(f"Q3 still a bare permission: {text!r}", standalone_permission(text))
    model, update = _decompose(
        "At least one reviewer must be an expert; reviewers with no degree are also allowed.",
        [(_reply("At least one reviewer must be an expert.", "Reviewers with no degree are also allowed."), "stop")] * 2)
    check("Q3 split off after the retry too: an explicit decomposition_error qualifier_split, no constraint",
          update["constraints"] == [] and update["decomposition_error"]["type"] == "qualifier_split"
          and model.decompositions == 2)


# -- Q1 with a shared context ---------------------------------------------------------------------------------------

def shared_context():
    case = QUALIFIER_SPLIT_FAILURES["chemrof-20"]
    requirement = case["requirement"]
    first = json.loads(case["replies"][0][0])["constraints"]
    pairs, error = parse_decomposition(case["replies"][0][0], requirement=requirement)
    constraints = atomic_constraints(requirement, pairs) if pairs is not None else []
    check("chemrof-20: the context clause, the closure and six bounds are seven constraints, every text as written",
          error is None and [c["text"] for c in constraints] == [item["text"] for item in first]
          and [c["constraint_id"] for c in constraints] == [f"C{n}" for n in range(1, 8)]
          and constraints[0]["text"].startswith("When defining a Chemical Salt Grouping Class")
          and all(c["source_requirement"] == requirement for c in constraints))
    check("chemrof-20: the retry, the closure and its context repeated in every constraint, is no permission either",
          parse_decomposition(case["replies"][1][0], requirement=requirement)[1] is None)
    requirement = ("When defining a Book, no outside properties are allowed. Each book must have exactly one title and "
                   "may also have a single subtitle.")
    texts = ["When defining a Book, no outside properties are allowed.", "Each book must have exactly one title.",
             "A book may also have a single subtitle."]
    pairs, error = parse_decomposition(_reply(*texts), requirement=requirement)
    check("a shared subject, a closure and two bounds: every constraint accepted, as written",
          error is None and _texts(pairs) == texts)


# -- Q4 -------------------------------------------------------------------------------------------------------------

def no_permission_unchanged():
    texts = ["Every X must have a title.", "Every X must have at least one keyword.", "Every X may have at most two P."]
    check("Q4 independent obligations and bounds still split, unchanged",
          _texts(parse_decomposition(_reply(*texts))[0]) == texts)
    check("Q4 a permission that is the whole requirement is still not a split",
          parse_decomposition(_reply("Other P are also allowed."))[1] is None)
    check("Q4 the existing markers still hold: 'not allowed' and 'at most' are never permissions",
          not standalone_permission("Discounts are not allowed.")
          and not standalone_permission("Every X may have at most two P."))


# -- Q5 -------------------------------------------------------------------------------------------------------------

def point12_cases():
    families = {}
    for case_id, case in QUALIFIER_SPLIT_FAILURES.items():
        requirement, replies = case["requirement"], case["replies"]
        families.setdefault(case["family"], []).append(case_id)
        errors = [(parse_decomposition(content, requirement=requirement)[1] or {}).get("type") for content, _ in replies]
        check(f"{case_id} ({case['family']}): no persisted reply is qualifier_split any more {errors}",
              "qualifier_split" not in errors)
        accepted = errors.index(None) if None in errors else None
        model, update = _decompose(requirement, replies)
        reply = json.loads(replies[accepted][0]) if accepted is not None else {}
        expected = [item["text"].strip() for item in reply.get("constraints", [])]
        uncovered = uncovered_sentences(requirement, update["constraints"], reply.get("excluded_statements", []))
        check(f"{case_id}: replayed, the Decomposer keeps reply {accepted} as the constraints, every text as written, "
              f"and goes on to the Linker ({(update.get('decomposition_error') or {}).get('type')})",
              "decomposition_error" not in update and accepted is not None and model.decompositions == accepted + 1
              and [c["text"] for c in update["constraints"]] == expected
              and len(update.get("unresolved_candidates", ())) == len(uncovered) == model.other_calls)
    check("the six group into two families: five prohibitions and one bound",
          sorted(families["PROHIBITION"]) == ["chemrof-19", "chemrof-20", "chemrof-41", "chemrof-54", "snik-2"]
          and families["BOUND"] == ["chemrof-55"])
    case = QUALIFIER_SPLIT_FAILURES["chemrof-54"]
    check("chemrof-54: its first reply, cut off at the length limit, is still a format error (malformed_json)",
          parse_decomposition(case["replies"][0][0], requirement=case["requirement"])[1]["type"] == "malformed_json")
    for case_id, texts in RECOVERED_ON_RETRY.items():
        for text in texts:
            check(f"{case_id}: a constraint that forced a retry is not a permission: {text[:70]!r}",
                  not standalone_permission(text))


def main():
    historical_closure()
    prohibitions_and_bounds_are_not_permissions()
    qualifier_stays_with_its_constraint()
    shared_context()
    no_permission_unchanged()
    point12_cases()
    failed = len(CHECKS) - sum(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    assert not failed


if __name__ == "__main__":
    main()
