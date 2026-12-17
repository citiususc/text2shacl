"""A decomposed constraint keeps the requirement's opening frame as ``inherited_scope``, apart from its own text.

A requirement often opens with a frame clause that scopes all of it ("When defining an Invoice,...", "For each order,
...") and then states its constraints without naming that entity again ("It must have...", "The record allows...",
"The price itself must be..."). Split into constraints, those texts no longer say what they are about. The Decomposer
records, on each constraint whose own text does not restate it, the frame's phrase as ``inherited_scope``: its text and
its span over ``source_requirement`` (the provenance). It never rewrites the constraint's text, never links, never
selects a target and never makes the frame a condition.

S1  the frame's phrase is inherited by every constraint whose text does not restate it, the text kept as written;
S2  its span locates the phrase inside the frame clause of ``source_requirement``;
S3  with no frame nothing is inherited: a sentence's subject is never passed to another sentence's constraint;
S4  a pronoun or elliptical constraint inherits the frame; without a frame a pronoun is left unresolved;
S5  a condition is never a frame: a conditional opening, a frame carrying its own condition, two frames (which one
    governs a constraint is then not determined) or "For example" give no inherited scope;
S6  sibling semantics never leak: the inherited scope is the frame's phrase alone, the same for every constraint;
S7  a constraint that restates the frame (and a requirement with no frame) keeps exactly its former keys;
S8  a qualifier stays in its constraint's text; the frame stays apart;
D1  Mention Extraction and the Linker read the local text only (``constraint_linking_input``);
D2  the Target Selector's input carries the inherited scope apart from the local text; its decision is unchanged;
D3  the grounding input keeps it; the Grounder sees it apart from the constraint text, adds no term for it, and its
    instructions say it is not part of the condition;
D4  ``validate_atomic_constraint`` accepts a constraint with or without it and refuses one whose span is not its text;
P1  persisted Decomposer replies (``inherited_scope_cases``), replayed with no model: the constraints that
    lost the frame (chemrof-15, invoice-50, invoice-44, invoice-38) now carry it, the controls (snik-1, snik-7) carry
    nothing, and every constraint text is still exactly the one the run kept.

    python tests/unit/understanding/test_inherited_scope.py
"""

import copy
import dataclasses
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import AIMessage  # noqa: E402

from tests.fixtures.model_responses.inherited_scope_cases import INHERITED_SCOPE_CASES  # noqa: E402
from tests.fixtures.model_responses.qualifier_split_cases import QUALIFIER_SPLIT_FAILURES  # noqa: E402
from tests.support.target_selection import EX, configured, linking, term  # noqa: E402
from text2shacl.workflows.base import GenerationRequest  # noqa: E402
from text2shacl.understanding.target_selection.node import OntologyTargetSelectorAgent  # noqa: E402
from text2shacl.understanding.requirement_decomposer import (  # noqa: E402
    RequirementDecomposerAgent,
    requirement_frame,
)
from text2shacl.understanding.grounding.grounding_input import (  # noqa: E402
    GroundingInputError,
    build_constraint_grounding_input,
    validate_atomic_constraint,
)
from text2shacl.understanding.linking.result import constraint_linking_input  # noqa: E402
from text2shacl.understanding.grounding.grounder import SEMANTIC_GROUNDER_INSTRUCTIONS, ground_constraint  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

CHECKS = []
# A constraint's keys before inherited_scope; ``source_text`` (optional) is the Decomposer's too.
FORMER_KEYS = {"constraint_id", "source_requirement", "text", "logical_operator", "origin"}
INVOICE, TOTAL, ORDER = EX + "Invoice", EX + "total", EX + "Order"
CLASS, DATATYPE = ["class"], ["datatype_property"]


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class Replies:
    """Answers every call with the next reply, in call order (a tuple: content and finish_reason)."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def invoke(self, messages):
        self.calls += 1
        content, finish = self.replies.pop(0) if isinstance(self.replies[0], tuple) else (self.replies.pop(0), "stop")
        return AIMessage(content=content, response_metadata={"finish_reason": finish})


def reply(*constraints):
    return json.dumps({"constraints": [{"text": text, "logical_operator": operator}
                                       for text, operator in (c if isinstance(c, tuple) else (c, None)
                                                              for c in constraints)]})


def decompose(requirement, *replies):
    return RequirementDecomposerAgent(Replies(*replies))(
        {"request": GenerationRequest(constraint=requirement, ontology="")})["constraints"]


def scope_of(requirement, phrase, occurrence=0):
    start = -1
    for _ in range(occurrence + 1):
        start = requirement.index(phrase, start + 1)
    return {"text": phrase, "span": {"start": start, "end": start + len(phrase)}}


def former(constraint):
    """Whether ``constraint`` holds exactly the keys a constraint had before inherited_scope."""
    return set(constraint) - {"source_text"} == FORMER_KEYS


def scopes(constraints):
    return [c.get("inherited_scope") for c in constraints]


def main():
    decomposer_checks()
    downstream_checks()
    historical_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# -- the Decomposer -------------------------------------------------------------------------------------------------

def decomposer_checks():
    # S1 / S2
    requirement = "When defining an Invoice, the identifier must be a string and the total must be positive."
    texts = ["The identifier must be a string.", "The total must be positive."]
    constraints = decompose(requirement, reply(*texts))
    frame = scope_of(requirement, "an Invoice")
    check("S1 both constraints inherit the frame 'an Invoice', their texts exactly as the model wrote them",
          scopes(constraints) == [frame, frame] and [c["text"] for c in constraints] == texts)
    check("S1 the inherited scope is text and provenance only: no URI, no target, no term",
          all(set(c.get("inherited_scope") or {}) == {"text", "span"} for c in constraints)
          and "http" not in json.dumps(scopes(constraints)))
    requirement = "When defining an Invoice, the total of an Invoice must be positive and its date must be set."
    constraints = decompose(requirement, reply("The total must be positive.", "Its date must be set."))
    span = (constraints[0].get("inherited_scope") or {}).get("span") or {}
    check("S2 the span locates the frame's phrase in source_requirement, inside the frame clause, not a later "
          "occurrence of the same words",
          span == {"start": 14, "end": 24} and requirement[span["start"]:span["end"]] == "an Invoice"
          and span["end"] <= requirement.index(",") and constraints[0]["source_requirement"] == requirement)
    requirement = "For each order, the total must be positive and the currency must be given."
    constraints = decompose(requirement, reply("The total must be positive.", "The currency must be given."))
    check("S1 a 'For each X,' frame is a frame too",
          scopes(constraints) == [scope_of(requirement, "each order")] * 2)

    # S3
    requirement = "An Invoice must have an identifier, and a Payment must have a positive amount."
    constraints = decompose(requirement, reply("An Invoice must have an identifier.",
                                               "A Payment must have a positive amount."))
    check("S3 no frame: the Invoice constraint's subject is not passed to the Payment constraint, nor the reverse",
          scopes(constraints) == [None, None])

    # S4
    requirement = "When defining an Invoice, it must have exactly one identifier. It must also have a total."
    constraints = decompose(requirement, reply("It must have exactly one identifier.", "It must have a total."))
    check("S4 pronoun constraints under a frame both inherit it", scopes(constraints) == [scope_of(requirement,
                                                                                                    "an Invoice")] * 2)
    requirement = "An Invoice must have an identifier. It must have a total."
    constraints = decompose(requirement, reply("An Invoice must have an identifier.", "It must have a total."))
    check("S4 without a frame a pronoun is left unresolved: nothing is invented from the sibling sentence",
          scopes(constraints) == [None, None])

    # S5
    requirement = "When an order is shipped, it must have a shipping date and a carrier."
    constraints = decompose(requirement, reply(("If an order is shipped, it must have a shipping date.", "IF_THEN"),
                                               ("If an order is shipped, it must have a carrier.", "IF_THEN")))
    check("S5 a conditional opening is not a frame: the condition stays in each text, no inherited scope",
          scopes(constraints) == [None, None])
    requirement = ("When defining an Order, if it is shipped it must have a shipping date; it must have an "
                   "identifier.")
    constraints = decompose(requirement, reply(("If the order is shipped, it must have a shipping date.", "IF_THEN"),
                                               "It must have an identifier."))
    check("S5 a frame with a conditional constraint: the condition stays in its text and is inherited by none; the "
          "conditional restates the order (former keys), the other constraint inherits the frame",
          former(constraints[0]) and scopes(constraints)[1] == scope_of(requirement, "an Order")
          and "shipped" not in json.dumps(scopes(constraints)))
    requirement = "When defining an Order, if it is shipped it must have a date; it must have an identifier."
    constraints = decompose(requirement, reply(("If it is shipped, it must have a date.", "IF_THEN"),
                                               "It must have an identifier."))
    check("S5 both governed by the frame, only one by the condition: both inherit the frame, the condition stays in "
          "its own constraint's text",
          scopes(constraints) == [scope_of(requirement, "an Order")] * 2
          and constraints[0]["text"].startswith("If it is shipped") and "shipped" not in constraints[1]["text"]
          and "shipped" not in json.dumps(scopes(constraints)))
    for requirement in ("When an order is shipped, it must have a shipping date.",
                        "When the total exceeds the limit, a reason must be given.",
                        "While processing a payment, the amount must be positive.",
                        "If an order is shipped, it must have a carrier.",
                        "For example, the total must be positive."):
        check(f"S5 a conditional or non-frame opening is not a frame: {requirement!r}",
              requirement_frame(requirement) is None)
    for requirement, texts in (
            ("When defining an Invoice with at least two lines, the total must be positive.",
             ["The total must be positive."]),
            ("When defining an Invoice, the total must be positive. When defining a Payment, the amount must be set.",
             ["The total must be positive.", "The amount must be set."]),
            ("For example, the total must be positive and the date must be set.",
             ["The total must be positive.", "The date must be set."]),
            ("When defining an order with two lines, it must have a total.", ["It must have a total."]),
            ("When defining an order with a decimal price, it must have a total.", ["It must have a total."]),
            ("When defining an Invoice, it must have a total. For the Payment, it must have a date.",
             ["It must have a total.", "It must have a date."]),
            ("When defining an Invoice, it must have a total; when defining a Payment, it must have a date.",
             ["It must have a total.", "It must have a date."])):
        check(f"S5 no inherited scope (a frame with its own condition, two frames, or no frame): {requirement!r}",
              scopes(decompose(requirement, reply(*texts))) == [None] * len(texts))

    # S6
    requirement = "When defining an Invoice, the identifier must be a string and the amount must be positive."
    constraints = decompose(requirement, reply("The identifier must be a string.", "The amount must be positive."))
    first, second = scopes(constraints)
    check("S6 no sibling semantics in either inherited scope: neither the identifier's datatype nor the amount's "
          "comparison, one frame for both",
          first == second == scope_of(requirement, "an Invoice")
          and not {"string", "identifier", "amount", "positive"} & set(json.dumps(scopes(constraints)).split()))

    # S7
    requirement = "When defining an Invoice, every invoice must have an identifier and every invoice must have a total."
    constraints = decompose(requirement, reply("Every invoice must have an identifier.",
                                               "Every invoice must have a total."))
    check("S7 constraints that restate the frame's entity keep exactly their former keys",
          all(former(c) for c in constraints) and len(constraints) == 2)
    requirement = "When defining details for a Book record, a title is required. The title must be a string."
    constraints = decompose(requirement, reply("Details for a Book record must include a title.",
                                               "The title must be a string."))
    check("S7 only the frame's leading determiner is set aside: a constraint writing 'details for a Book record' "
          "restates the frame; its sibling inherits it",
          former(constraints[0]) and scopes(constraints)[1] == scope_of(requirement, "details for a Book record"))
    requirement = 'When defining an Invoice, its name must be "Invoice" and it must reference another Invoice.'
    constraints = decompose(requirement, reply('Its name must be "Invoice".', "It must reference another Invoice."))
    check("S7 a quoted literal or an object naming the frame's entity is not a restatement of the subject: both "
          "inherit the frame",
          scopes(constraints) == [scope_of(requirement, "an Invoice")] * 2)
    requirement = 'When defining an Invoice, the label "Invoice" must not be empty.'
    constraints = decompose(requirement, reply('The label "Invoice" must not be empty.'))
    check("S7 a quoted literal before the modal is not a restatement either: the constraint inherits the frame",
          scopes(constraints) == [scope_of(requirement, "an Invoice")])
    simple = "Every book must have exactly one title."
    check("S7 a requirement with no frame keeps exactly the former keys",
          former(decompose(simple, reply(simple))[0]))
    requirement = "When defining an item record, you must provide one net price. The price must be a decimal."
    constraints = decompose(requirement, reply("When defining an item record, you must provide one net price.",
                                               "The price must be a decimal."))
    check("S7 a constraint that copies the frame clause keeps its keys; its sibling inherits the frame",
          former(constraints[0]) and scopes(constraints)[1] == scope_of(requirement, "an item record"))

    # S8
    requirement = ("When defining an article, at least one reviewer must be an expert; other reviewers are also "
                   "allowed. It must have a title.")
    joined = "At least one reviewer must be an expert; other reviewers are also allowed."
    constraints = decompose(requirement, reply(joined, "It must have a title."))
    check("S8 the qualifier stays word for word in its constraint's text; the frame stays apart, without it",
          [c["text"] for c in constraints] == [joined, "It must have a title."]
          and scopes(constraints) == [scope_of(requirement, "an article")] * 2
          and "allowed" not in json.dumps(scopes(constraints)))
    case = QUALIFIER_SPLIT_FAILURES["chemrof-20"]
    constraints = decompose(case["requirement"], *case["replies"][1:2])
    check("S8 chemrof-20's retry (its frame repeated in every constraint by the qualifier_split retry): nothing is "
          "inherited by a constraint that already restates the frame",
          constraints and all("inherited_scope" not in c for c in constraints
                              if "chemical salt grouping class" in c["text"].lower()))


# -- what later stages see --------------------------------------------------------------------------------------------

def _scoped(text="The total must be positive."):
    requirement = f"When defining an Invoice, {text[0].lower()}{text[1:]}"
    return {"constraint_id": "C1", "source_requirement": requirement, "text": text, "logical_operator": None,
            "origin": "DECOMPOSITION", "inherited_scope": scope_of(requirement, "an Invoice")}


def _plain(scoped):
    return {key: value for key, value in scoped.items() if key != "inherited_scope"}


def downstream_checks():
    scoped = _scoped()
    # D1
    linking_input = constraint_linking_input(scoped)
    check("D1 Mention Extraction and the Linker read the local text only: the frame never becomes a local mention",
          linking_input.scope_text == scoped["text"] and "Invoice" not in linking_input.scope_text
          and [f.name for f in dataclasses.fields(linking_input)] == ["constraint_id", "scope_text"])

    # D2
    result = linking(scoped["text"], term("total", "PROPERTY", TOTAL, DATATYPE))
    seen = []

    def runner(selection_input):
        seen.append(selection_input)
        return select_target(selection_input.linking_result, scope_text=selection_input.scope_text, model=None)

    with_scope = OntologyTargetSelectorAgent(runner)({"constraints": [scoped], "ontology_linking_results": [result]})
    without = OntologyTargetSelectorAgent(runner)({"constraints": [_plain(scoped)],
                                                   "ontology_linking_results": [result]})
    check("D2 the Target Selector's input carries the inherited scope, apart from the local text",
          getattr(seen[0], "inherited_scope", None) == scoped["inherited_scope"]
          and seen[0].scope_text == scoped["text"] and getattr(seen[1], "inherited_scope", "missing") is None)
    check("D2 the selection is the Target Selector's, unchanged by the evidence: still no linked class term",
          with_scope == without and with_scope["ontology_target_selections"][0]["selection"]["target"] is None)

    # D3
    def grounding_input(constraint):
        linked = linking(constraint["text"], term("total", "PROPERTY", TOTAL, DATATYPE))
        selection = constraint_target_selection("C1", select_target(
            linked, scope_text=constraint["text"], model=None, configured_terms=[configured("target", INVOICE)],
            configured_target_kind="CLASS"))
        return build_constraint_grounding_input(constraint=constraint, linking_result=linked,
                                                target_selection=selection,
                                                configured_terms=selection["configured_terms"])

    try:
        value = grounding_input(scoped)
    except GroundingInputError as exc:
        value = {"error": str(exc)}
    check("D3 the grounding input keeps the inherited scope, apart from the constraint's text",
          (value.get("constraint") or {}).get("inherited_scope") == scoped["inherited_scope"]
          and value["constraint"]["text"] == scoped["text"])
    payloads = []
    for constraint in (scoped, _plain(scoped)):
        try:
            model = _Capture()
            ground_constraint(grounding_input(constraint), model=model)
            payloads.append(model.payload)
        except GroundingInputError:
            payloads.append({})
    with_scope, without = payloads
    check("D3 the Grounder sees the inherited scope apart from the constraint text, and the text unchanged",
          (with_scope.get("constraint") or {}).get("inherited_scope") == "an Invoice"
          and with_scope["constraint"]["text"] == scoped["text"]
          and "inherited_scope" not in (without.get("constraint") or {}))
    check("D3 the inherited scope authorizes nothing: the same authorized terms with or without it",
          with_scope.get("authorized_terms") == without.get("authorized_terms") is not None)
    check("D3 the Grounder's instructions say the inherited scope is not part of the condition",
          "inherited_scope" in SEMANTIC_GROUNDER_INSTRUCTIONS
          and "it is not part of the condition, so add nothing to the expression for it and take no\n  literal or "
              "count from it" in SEMANTIC_GROUNDER_INSTRUCTIONS)

    # D4
    def refused(constraint):
        try:
            validate_atomic_constraint(constraint)
        except GroundingInputError as exc:
            return exc.field
        return None

    moved = copy.deepcopy(scoped)
    moved["inherited_scope"]["span"] = {"start": 0, "end": 10}
    extra = copy.deepcopy(scoped)
    extra["inherited_scope"]["uri"] = INVOICE
    check("D4 a constraint with no inherited scope (a former record) and one with a valid scope are accepted",
          refused(_plain(scoped)) is None and refused(scoped) is None)
    check("D4 a span that is not the scope's text in source_requirement, or a scope with a URI, is refused",
          (refused(moved) or "").startswith("constraint.inherited_scope")
          and (refused(extra) or "").startswith("constraint.inherited_scope"))


class _Capture:
    """The Grounder's model: records the first payload, then answers what cannot be read (the outcome is not the
    point here)."""

    def __init__(self):
        self.payload = None

    def invoke(self, messages):
        if self.payload is None:
            self.payload = json.loads(messages[1]["content"][len("INPUT\n"):])
        return "not json"


# -- persisted replies ---------------------------------------------------------------------------------------

def historical_checks():
    expected = {"chemrof-15": "a chemical mixture", "invoice-50": "an item record",
                "invoice-44": "a Formal Organization", "invoice-38": "a Formal Organization"}
    restated = {"chemrof-15": {"C1"}, "invoice-50": {"C1"}, "invoice-44": set(), "invoice-38": set()}
    for case, phrase in expected.items():
        data = INHERITED_SCOPE_CASES[case]
        requirement = data["requirement"]
        constraints = decompose(requirement, *data["replies"])
        frame = scope_of(requirement, phrase)
        check(f"P1 {case}: the persisted replies replayed give exactly the constraint texts the run kept",
              [c["text"] for c in constraints] == data["constraints"])
        check(f"P1 {case}: every constraint that does not restate {phrase!r} inherits it, with its span; the others "
              f"({sorted(restated[case]) or 'none'}) keep their former keys",
              all(c.get("inherited_scope") == frame for c in constraints if c["constraint_id"] not in restated[case])
              and all(former(c) for c in constraints if c["constraint_id"] in restated[case]))
        check(f"P1 {case}: every constraint the run left without an initial target "
              f"({', '.join(data['no_initial_target'])}) now carries the frame as evidence",
              all(c.get("inherited_scope") == frame for c in constraints
                  if c["constraint_id"] in data["no_initial_target"]))
    constraints = decompose(INHERITED_SCOPE_CASES["invoice-44"]["requirement"],
                            *INHERITED_SCOPE_CASES["invoice-44"]["replies"])
    check("P1 invoice-44 C3 ('this strict location number constraint is waived') depends on C1: that dependency is "
          "not a frame and is not represented; C3 carries the frame alone",
          set(constraints[2].get("inherited_scope") or {}) == {"text", "span"}
          and "location" not in json.dumps(constraints[2].get("inherited_scope")))
    for case in ("snik-1", "snik-7"):
        data = INHERITED_SCOPE_CASES[case]
        constraints = decompose(data["requirement"], *data["replies"])
        check(f"P1 {case} (no frame): the texts the run kept, and no constraint carries an inherited scope — "
              f"not even an elliptical one",
              [c["text"] for c in constraints] == data["constraints"]
              and all(former(c) for c in constraints))


if __name__ == "__main__":
    sys.exit(main())
