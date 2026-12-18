"""Q1 (prohibition, not permission) for a prohibition worded with a negated subject and a modal.

``standalone_permission`` already read a negated subject of the permission verb ("no other details are permitted") as a
prohibition. It did not read the modal form: "While no arbitrary information can be added, an entity type is also
permitted to use standard top-level properties...". That constraint states a closure (nothing beyond the listed
properties) and the properties it allows; it is validatable on its own. Flagged as a bare permission, it made the
Decomposer ask again, the temperature-0 model returned the same reply, and the whole run of snik-1 ended FAILED
(``qualifier_split``) in the 2026-11-29 overnight campaign and in s31.

Contract (reliability checks):

N1  a negative quantifier (no / none / nothing / neither) opening a clause, and governing a modal of possibility or
    permission (can, could, may, might, shall) in that clause, is a prohibition: the constraint is not a bare
    permission. The clause may open the text, follow clause punctuation, a coordinating word, or a concessive
    subordinator (while, although, though, whereas).
N2  a negation inside a condition (if / where / when / whenever / unless... no X can...) or inside a modifier ("authors
    with no affiliation can also be added") does not govern the permission: the text stays a bare permission and is
    still ``qualifier_split`` when split off.
N3  the persisted snik-1 replies, replayed with no model, are accepted and reach the Linker with their three
    constraints, every text as written; the genuine bare permissions of the historical census stay flagged.

    python tests/unit/understanding/test_qualifier_split_negated_modal.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import AIMessage  # noqa: E402

from tests.fixtures.model_responses.qualifier_split_negated_modal_cases import NEGATED_MODAL_FAILURES, S31_SNIK1_REPLIES  # noqa: E402
from text2shacl.workflows.base import GenerationRequest  # noqa: E402
from text2shacl.understanding.requirement_decomposer import (  # noqa: E402
    RequirementDecomposerAgent,
    parse_decomposition,
    standalone_permission,
)

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def _reply(*texts):
    return json.dumps({"constraints": [{"text": t, "logical_operator": None} for t in texts]})


class _Persisted:
    """Persisted replies for the whole-requirement calls; any other call fails as a backend would."""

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


def n1_negated_modal_is_prohibition():
    for text in ("While no arbitrary information can be added, an entity type is also permitted to use standard "
                 "top-level properties.",
                 "No other details can be added, but labels are also allowed.",
                 "Nothing else may be recorded; a comment is also permitted.",
                 "Although nothing more can be stated, a title is also accepted.",
                 "Whereas none of the other fields may be filled, a note is also allowed.",
                 "A record has a title, and no other property could be added; a label is also permitted.",
                 "Labels are also allowed, but no other property shall be used.",
                 # review R3: one parenthetical between the subject and the modal, as _PROHIBITION allows.
                 "No additional properties, including annotations, can be added; labels are also allowed."):
        check(f"N1 a negated subject governing a modal is a prohibition, not a permission: {text!r}",
              not standalone_permission(text))


def n2_negation_not_governing_stays_permission():
    for text in ("If no reviewer can be found, other reviewers are also allowed.",
                 "Where no expert can attend, other reviewers are also allowed.",
                 "When no expert can attend, other reviewers are also allowed.",
                 "Whenever no expert can attend, other reviewers are also allowed.",
                 "Unless no expert can attend, other reviewers are also allowed.",
                 "Authors with no affiliation can also be added.",
                 "Reviewers with no degree may also be listed.",
                 "Younger authors are also allowed.",
                 "If no reviewer is an expert, other reviewers are also allowed.",
                 "Where no expert is available, other reviewers are also allowed.",
                 # review R1: a negation coordinated inside the condition is still inside the condition.
                 "If the editor is unavailable and no reviewer can attend, guest reviewers are also allowed.",
                 "When the deadline has passed or nothing can be changed, late entries are also accepted."):
        check(f"N2 a negation that does not govern the permission leaves a bare permission: {text!r}",
              standalone_permission(text))
    requirement = "At least one reviewer must be an expert. If no expert can attend, other reviewers are also allowed."
    pairs, error = parse_decomposition(_reply("At least one reviewer must be an expert.",
                                              "If no expert can attend, other reviewers are also allowed."),
                                       requirement=requirement)
    check("N2 split off, the conditional permission is still qualifier_split, naming constraint 2 only",
          pairs is None and error["type"] == "qualifier_split" and "constraint 2" in error["message"]
          and "constraint 1" not in error["message"])


def n3_persisted_snik1():
    case = NEGATED_MODAL_FAILURES["snik-1"]
    requirement, replies = case["requirement"], case["replies"]
    expected = [item["text"].strip() for item in json.loads(replies[0][0])["constraints"]]
    for n, (content, _) in enumerate(replies):
        pairs, error = parse_decomposition(content, requirement=requirement)
        check(f"N3 snik-1 persisted reply {n} is accepted (no qualifier_split), three constraints as written",
              error is None and [t for t, _ in pairs] == expected and len(expected) == 3)
    model = _Persisted(requirement, replies)
    update = RequirementDecomposerAgent(model)({"request": GenerationRequest(constraint=requirement, ontology="")})
    check("N3 snik-1 replayed through the Decomposer: one decomposition call, C1-C3, no decomposition_error",
          "decomposition_error" not in update and model.decompositions == 1
          and [c["constraint_id"] for c in update["constraints"]] == ["C1", "C2", "C3"]
          and [c["text"] for c in update["constraints"]] == expected)
    check("N3 the closure constraint keeps its prohibition and its permitted properties word for word",
          len(update["constraints"]) == 3 and update["constraints"][2]["text"].startswith("While no arbitrary information can be added")
          and "its typical features" in update["constraints"][2]["text"])
    pairs, error = parse_decomposition(S31_SNIK1_REPLIES[0][0], requirement=requirement)
    check("N3 s31 snik-1 reply 0 (same split) is accepted: the retry that dropped the closure is never asked",
          error is None and len(pairs) == 3)
    check("N3 s31 snik-1 retry (closure excluded, exclusion text rewritten) is still refused as invalid_schema",
          parse_decomposition(S31_SNIK1_REPLIES[1][0], requirement=requirement)[1]["type"] == "invalid_schema")
    # The one genuine bare permission of the historical census (persisted in s31, sp24, and the overnight
    # campaign) stays flagged.
    text = ("The record may also include direct links to monetary values that represent the declared statistical "
            "value of the packaged item.")
    check("N3 the census's genuine bare permission is still a standalone permission", standalone_permission(text))


def main():
    n1_negated_modal_is_prohibition()
    n2_negation_not_governing_stays_permission()
    n3_persisted_snik1()
    failed = len(CHECKS) - sum(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    assert not failed


if __name__ == "__main__":
    main()
