"""Which spans become ontology mentions, and how a constraint's inherited scope becomes requirement-level mention
evidence (``text2shacl.understanding.linking.mention_extractor``).

Mention Extraction answers "which literal spans name a domain term, and of which expected kind" — never a URI (the
Ontology Linker's), a target (the Target Selector's) or the constraint's logic (the Grounder's).

V  domain vs constraint vocabulary: a reply's domain terms stay mentions; the form a value takes (the Grounder's
   datatypes written in words), a character length, an operator, a number or a quoted literal never reach the Linker.
   Each is set aside with its reason (``MentionExtractionResult.excluded``), never silently. A domain term that
   contains such a word stays a mention ("InChI string", "maximumSpeed", a film's "length" in minutes).
I  INDIVIDUAL vs literal: a quoted value or a number is a literal, not an individual; a named instance stays an
   INDIVIDUAL; an unquoted value the model calls UNKNOWN stays UNKNOWN (no forced reading).
S  inherited scope: a constraint whose text does not restate the requirement's opening frame gets the frame's noun
   phrase as a requirement-level mention ``R.M1`` (span over ``source_requirement``), apart from its local
   ``C<n>.M<k>`` mentions; siblings share the same identity; no scope, no scope mention; no leakage across
   requirements; the scope mention reaches the Target Selector's input as evidence and never the grounding input.
R  the ``R.M<k>`` contract as it stands: valid mention, refused by the per-constraint linking result and the grounding
   input (not linked in this version).
P  persisted replies (``mention_boundary_cases``, ``inherited_scope_cases``), replayed with no model.

Fake models only: no inference.

    python tests/unit/understanding/test_mention_boundaries.py
"""

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import text2shacl.understanding.linking.mention_extractor as extractor  # noqa: E402
import text2shacl.understanding.target_selection.result as selection_result  # noqa: E402
from tests.fixtures.model_responses.inherited_scope_cases import INHERITED_SCOPE_CASES  # noqa: E402
from tests.fixtures.model_responses.mention_boundary_cases import DBPEDIA_6_REQUIREMENT, MENTION_REPLIES  # noqa: E402
from tests.unit.understanding.test_inherited_scope import decompose  # noqa: E402
from tests.support.target_selection import EX, linking, term  # noqa: E402
from text2shacl.understanding.target_selection.node import OntologyTargetSelectorAgent  # noqa: E402
from text2shacl.understanding.requirement_decomposer import (  # noqa: E402
    _DETERMINER,
    attach_inherited_scopes,
)
from text2shacl.understanding.grounding.grounding_input import GroundingInputError, build_constraint_grounding_input  # noqa: E402
from text2shacl.understanding.linking.contracts import is_mention_id, validate_mention  # noqa: E402
from text2shacl.understanding.linking.result import LinkingResultError, validate_constraint_linking_result  # noqa: E402
from text2shacl.understanding.ontology_contracts import ContractViolation  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

CHECKS = []
FILM, RATING = EX + "Film", EX + "rating"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


class FakeModel:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def invoke(self, messages):
        self.calls += 1
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


def span(scope, text, kind, occurrence=0):
    start = -1
    for _ in range(occurrence + 1):
        start = scope.index(text, start + 1)
    return {"text": text, "start": start, "end": start + len(text), "expected_kind": kind}


def extract(scope, *mentions, constraint_id="C1", reply=None):
    """The extraction of ``scope`` from a model that answers ``mentions`` (``(text, kind)`` or ``(text, kind, n)``)."""
    if reply is None:
        reply = {"mentions": [span(scope, *m) for m in mentions]}
    return extractor.extract_mentions(scope, constraint_id=constraint_id, model=FakeModel(reply))


def kept(result):
    return [(m["text"], m["expected_kind"]) for m in result.mentions]


def excluded(result):
    return [(e["text"], e["reason"]) for e in getattr(result, "excluded", None) or ()]


def safe(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception as exc:  # the check says which outcome it expects
        return exc


def main() -> int:
    vocabulary_checks()
    individual_checks()
    prompt_checks()
    scope_checks()
    requirement_mention_checks()
    historical_checks()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# -- V: domain vs constraint vocabulary --------------------------------------------------------------------------------

def vocabulary_checks():
    scope = "A Film's rating must be an integer."
    result = extract(scope, ("Film", "CLASS"), ("rating", "PROPERTY"), ("integer", "CLASS"))
    check("V1 (A) a domain class stays a mention: Film CLASS", ("Film", "CLASS") in kept(result))
    check("V2 (B) a domain property stays a mention: rating PROPERTY", ("rating", "PROPERTY") in kept(result))
    check("V3 (C) a datatype is not sent to linking: 'integer' is set aside as a datatype",
          ("integer", "CLASS") not in kept(result) and excluded(result) == [("integer", "datatype")])
    check("V3 mention ids are numbered over the kept mentions (C1.M1, C1.M2), the set-aside span takes none",
          [m["mention_id"] for m in result.mentions] == ["C1.M1", "C1.M2"])

    scope = "A Film must have at most one rating."
    for phrase in ("at most", "one", "at most one"):
        result = extract(scope, ("Film", "CLASS"), (phrase, "UNKNOWN"), ("rating", "PROPERTY"))
        check(f"V4 (D) the cardinality phrase {phrase!r} is no mention; Film and rating stay",
              kept(result) == [("Film", "CLASS"), ("rating", "PROPERTY")] and len(excluded(result)) == 1)
    scope = "A Film's rating has a maximum of 5."
    result = extract(scope, ("rating", "PROPERTY"), ("maximum", "PROPERTY"), ("5", "INDIVIDUAL"))
    check("V4 (D) 'maximum' and '5' are no mentions (an operator, a number)",
          kept(result) == [("rating", "PROPERTY")]
          and sorted(excluded(result)) == [("5", "number"), ("maximum", "operator")])
    scope = "The maximum of a Range must be greater than its minimum."
    result = extract(scope, ("maximum", "PROPERTY"), ("Range", "CLASS"), ("minimum", "PROPERTY"))
    check("V4 a comparator noun no number bounds stays a mention: the 'maximum' and 'minimum' of a Range",
          kept(result) == [("maximum", "PROPERTY"), ("Range", "CLASS"), ("minimum", "PROPERTY")]
          and excluded(result) == [])
    for scope, text in (("The maximumSpeed of a Car must be positive.", "maximumSpeed"),
                        ("The record may contain the group framework agreement maximum value.", "maximum value")):
        result = extract(scope, (text, "PROPERTY"))
        check(f"V4 a domain property containing an operator word stays a mention: {text!r}",
              kept(result) == [(text, "PROPERTY")] and excluded(result) == [])

    scope = "The identifier must be exactly 13 characters long."
    for phrase in ("characters", "13 characters", "exactly 13 characters"):
        result = extract(scope, ("identifier", "PROPERTY"), (phrase, "CLASS"))
        check(f"V5 (E) a character length ({phrase!r}) is no mention; identifier stays",
              kept(result) == [("identifier", "PROPERTY")] and excluded(result) == [(phrase, "character_length")])
    scope = "The price itself is strictly limited to a maximum length of thirteen characters."
    result = extract(scope, ("price", "PROPERTY"), ("maximum length", "PROPERTY"), ("characters", "CLASS"))
    check("V5 (E) 'maximum length' measured in characters is no mention",
          kept(result) == [("price", "PROPERTY")]
          and excluded(result) == [("maximum length", "character_length"), ("characters", "character_length")])
    for scope, text, kind in (("A Film must have at least one character.", "character", "PROPERTY"),
                              ("The length of a Film must be at most 200 minutes.", "length", "PROPERTY")):
        result = extract(scope, (text, kind))
        check(f"V5 a domain term in an unrelated context stays a mention: {text!r} in {scope!r}",
              kept(result) == [(text, kind)] and excluded(result) == [])

    designators = ("string", "text string", "standard text string", "language-specific text string",
                   "language-tagged string", "literal text value", "integer", "whole number", "whole number integer",
                   "decimal number", "floating-point value", "boolean value", "true or false value", "date-time",
                   "date-time value")
    missed = []
    for designator in designators:
        scope = f"The code must be recorded as a {designator}."
        result = extract(scope, ("code", "PROPERTY"), (designator, "CLASS"))
        if kept(result) != [("code", "PROPERTY")] or excluded(result) != [(designator, "datatype")]:
            missed.append(designator)
    check(f"V6 every datatype designator of the Grounder's datatypes is set aside ({missed or 'all'})", not missed)
    domain = (("Every chemical entity must specify exactly one string-based identifier.", "string-based identifier"),
              ("The mixture can have at most one overall InChI string.", "InChI string"),
              ("Each entity may feature one or more SMILES strings.", "SMILES strings"),
              ("The record may contain at most one boolean indicator.", "boolean indicator"),
              ("You must specify exactly one date for the supplier's order number.", "date"),
              ("This specific date value must be provided.", "date value"),
              ("The supplier order number must be given.", "supplier order number"),
              ("The catalog must include at least one title, provided as text.", "text"))
    for scope, text in domain:
        result = extract(scope, (text, "PROPERTY"))
        check(f"V6 a domain term containing a datatype word, or a role-dependent word, stays a mention: {text!r}",
              kept(result) == [(text, "PROPERTY")] and excluded(result) == [])
    result = extract("A Film's rating must be an integer.", ("Film", "CLASS"), ("rating", "PROPERTY"),
                     ("integer", "CLASS"))
    check("V7 a set-aside span keeps its text, span, expected kind and reason (auditable, never silent)",
          (getattr(result, "excluded", None) or [{}])[0] == {
              "text": "integer", "span": {"start": 27, "end": 34}, "expected_kind": "CLASS", "reason": "datatype"})
    check("V7 strict parsing is unchanged: an overlapping span is still an error even when it would be set aside",
          isinstance(safe(extract, "A Film's rating must be an integer.", reply={"mentions": [
              span("A Film's rating must be an integer.", "an integer", "CLASS"),
              span("A Film's rating must be an integer.", "integer", "CLASS")]}),
              extractor.MentionExtractionOutputError))


# -- I: INDIVIDUAL vs literal -----------------------------------------------------------------------------------------

def individual_checks():
    scope = 'The status must equal "active".'
    result = extract(scope, ("status", "PROPERTY"), ("active", "INDIVIDUAL"))
    check("I1 (F) a quoted value is a literal, never an ontology individual: set aside as a quoted literal",
          kept(result) == [("status", "PROPERTY")] and excluded(result) == [("active", "quoted_literal")])
    scope = "The supplier's order number must be 'X1' and the author's name 'Kubrick'."
    result = extract(scope, ("supplier's order number", "PROPERTY"), ("X1", "INDIVIDUAL"),
                     ("author's name", "PROPERTY"), ("Kubrick", "INDIVIDUAL"))
    check("I1 an apostrophe is no quotation mark: possessive domain terms stay, single-quoted values are literals",
          kept(result) == [("supplier's order number", "PROPERTY"), ("author's name", "PROPERTY")]
          and excluded(result) == [("X1", "quoted_literal"), ("Kubrick", "quoted_literal")])
    scope = "A Film's rating must be at least 3.5 or twelve."
    result = extract(scope, ("rating", "PROPERTY"), ("3.5", "INDIVIDUAL"), ("twelve", "INDIVIDUAL"))
    check("I2 a numeric literal (digits or a number word) is never an INDIVIDUAL mention",
          kept(result) == [("rating", "PROPERTY")] and excluded(result) == [("3.5", "number"), ("twelve", "number")])
    scope = "Every Film must be directed by Stanley Kubrick."
    result = extract(scope, ("Film", "CLASS"), ("Stanley Kubrick", "INDIVIDUAL"))
    check("I3 (G) a named instance stays an INDIVIDUAL mention (the category remains expressible)",
          kept(result) == [("Film", "CLASS"), ("Stanley Kubrick", "INDIVIDUAL")] and excluded(result) == [])
    scope = "The currency of an Invoice must be EUR."
    for kind in ("UNKNOWN", "INDIVIDUAL"):
        result = extract(scope, ("currency", "PROPERTY"), ("Invoice", "CLASS"), ("EUR", kind))
        check(f"I4 (H) an unquoted controlled value keeps the model's reading ({kind}); the code forces neither "
              f"literal nor individual", ("EUR", kind) in kept(result) and excluded(result) == [])
    check("I5 the expected kinds stay the four of the contract (INDIVIDUAL and UNKNOWN included)",
          extractor.MENTION_KINDS == ("CLASS", "PROPERTY", "INDIVIDUAL", "UNKNOWN"))


# -- prompt contract ---------------------------------------------------------------------------------------------------

def prompt_checks():
    text = extractor.MENTION_EXTRACTOR_INSTRUCTIONS
    check("prompt version ontology-mention-extractor-prompt/3",
          extractor.MENTION_EXTRACTOR_PROMPT_VERSION == "ontology-mention-extractor-prompt/3")
    for rule in ("the form a value must take", '"text string"', '"decimal number"', '"boolean value"',
                 "characters", "the characters a pattern allows", "constraint semantics",
                 "A domain term that contains such a word is still a domain term", '"password string"',
                 "given only as examples", '"such as Paris or Rome"',
                 "value written as data is a literal value, not an individual",
                 "UNKNOWN when", "might be either an instance or a literal value"):
        check(f"prompt states: {rule!r}", rule in text)
    check("prompt: the extractor sees one constraint's text only (no requirement, no inherited scope)",
          "inherited_scope" not in text and "source_requirement" not in text)


# -- S: inherited scope ------------------------------------------------------------------------------------------------

def _chemrof():
    data = INHERITED_SCOPE_CASES["chemrof-15"]
    return {c["constraint_id"]: c for c in decompose(data["requirement"], *data["replies"])}


def _scope_mentions(constraint):
    """The constraint's scope mentions; None when there is no producer or it raised (the check then fails)."""
    function = getattr(extractor, "inherited_scope_mentions", None)
    result = safe(function, constraint) if function is not None else None
    return None if isinstance(result, Exception) else result


def scope_checks():
    chemrof = _chemrof()
    c2 = chemrof["C2"]
    local = extract(c2["text"], constraint_id="C2", reply=MENTION_REPLIES["chemrof-15"]["C2"]["reply"])
    scope = _scope_mentions(c2) or ()
    requirement = c2["source_requirement"]
    frame = c2["inherited_scope"]
    mention = scope[0] if scope else {}
    check("S1 (I) the inherited scope becomes one requirement-level mention: R.M1 'chemical mixture', CLASS, "
          "text_scope requirement, scope_ref R",
          len(scope) == 1 and {k: mention.get(k) for k in ("mention_id", "text", "expected_kind", "text_scope",
                                                           "scope_ref")}
          == {"mention_id": "R.M1", "text": "chemical mixture", "expected_kind": "CLASS",
              "text_scope": "requirement", "scope_ref": "R"})
    check("S1 its span is over source_requirement, inside the inherited scope's span (its noun phrase, determiner "
          "aside), and it is a valid mention there",
          bool(mention) and frame["span"]["start"] <= mention["span"]["start"] < mention["span"]["end"]
          <= frame["span"]["end"] and requirement[mention["span"]["start"]:mention["span"]["end"]] == mention["text"]
          and not isinstance(safe(validate_mention, mention, requirement), Exception))
    check("S1 the local mentions stay local: C2.M<k> over the constraint text, none of them the scope",
          all(m["text_scope"] == "constraint" and m["scope_ref"] == "C2" for m in local.mentions)
          and "chemical mixture" not in [m["text"] for m in local.mentions] and local.mentions)
    check("S1 provenance is distinct: no local mention id is a requirement mention id and vice versa",
          not {m["mention_id"] for m in local.mentions} & {m["mention_id"] for m in scope}
          and all(m["mention_id"].startswith("R.") for m in scope))

    scoped = [c for c in chemrof.values() if "inherited_scope" in c]
    identities = [_scope_mentions(c) for c in scoped]
    check(f"S2 (J) the {len(scoped)} siblings that inherit the frame share one identity: the same R.M1, text and span",
          len(scoped) >= 10 and all(i == identities[0] for i in identities) and len(identities[0] or ()) == 1)
    check("S2 each sibling gets its own copy (changing one changes no other)",
          _mutated_copy_is_independent(scoped[0], scoped[1]))

    c1 = chemrof["C1"]
    check("S3 (K) a constraint that restates the frame ('Every chemical mixture must ...') has no inherited scope and "
          "no scope mention", "inherited_scope" not in c1 and _scope_mentions(c1) == ())
    snik = INHERITED_SCOPE_CASES["snik-1"]
    snik_constraints = decompose(snik["requirement"], *snik["replies"])
    check("S4 (L) no frame, no scope mention: snik-1 (C3 'No arbitrary information can be added.' included)",
          snik_constraints and all(_scope_mentions(c) == () for c in snik_constraints))
    invoice = INHERITED_SCOPE_CASES["invoice-50"]
    invoice_constraints = {c["constraint_id"]: c for c in decompose(invoice["requirement"], *invoice["replies"])}
    item = _scope_mentions(invoice_constraints["C2"]) or ()
    check("S4 (L) a scope mention belongs to its own requirement: invoice-50 C2 gets 'item record', never "
          "'chemical mixture'; invoice-50 C1 (restates the frame) gets none",
          [m["text"] for m in item] == ["item record"] and _scope_mentions(invoice_constraints["C1"]) == ()
          and isinstance(safe(validate_mention, (_scope_mentions(c2) or [{}])[0],
                              invoice_constraints["C2"]["source_requirement"]), ContractViolation))
    tampered = copy.deepcopy(c2)
    tampered["inherited_scope"]["span"] = {"start": 0, "end": 4}
    check("S4 an inherited scope whose span is not its text in source_requirement is refused, never repaired",
          isinstance(safe(extractor.inherited_scope_mentions, tampered), (ValueError, ContractViolation))
          if hasattr(extractor, "inherited_scope_mentions") else False)
    bare = {"constraint_id": "C1", "source_requirement": "When defining Invoice Details, the date is required.",
            "text": "The date is required.", "logical_operator": None}
    attach_inherited_scopes(bare["source_requirement"], [bare])
    check("S5 a frame phrase without a determiner is kept whole ('Invoice Details')",
          [m["text"] for m in _scope_mentions(bare) or ()] == ["Invoice Details"])
    check("S5 the determiners stripped are the Decomposer's own (kept equal)",
          getattr(extractor, "SCOPE_DETERMINER", None) is not None
          and extractor.SCOPE_DETERMINER.pattern == _DETERMINER.pattern)

    # S6 (M): what downstream stages see.
    linked = linking(c2["text"], term("standard string-based name", "PROPERTY", EX + "name", ["datatype_property"]),
                     cid="C2")
    seen = []

    def runner(selection_input):
        seen.append(selection_input)
        return select_target(selection_input.linking_result, scope_text=selection_input.scope_text, model=None)

    with_scope = OntologyTargetSelectorAgent(runner)({"constraints": [c2], "ontology_linking_results": [linked]})
    plain = {k: v for k, v in c2.items() if k != "inherited_scope"}
    without = OntologyTargetSelectorAgent(runner)({"constraints": [plain], "ontology_linking_results": [linked]})
    check("S6 the Target Selector's input carries the scope mention as evidence (R.M1), beside the inherited scope",
          [m["mention_id"] for m in getattr(seen[0], "scope_mentions", ()) or ()] == ["R.M1"]
          and getattr(seen[0], "inherited_scope", None) == frame
          and tuple(getattr(seen[1], "scope_mentions", ("missing",))) == ())
    check("S6 the selection stays the Target Selector's: identical with or without the scope mention",
          with_scope == without)
    builder = getattr(selection_result, "constraint_target_selection_input", None)
    check("S6 the Target Selector input is built in one place from the constraint and its linking result",
          builder is not None and builder(c2, linked).scope_mentions == tuple(scope))
    # A requirement mention built by hand: the boundary holds whatever writes R.M<k>.
    start = requirement.index("chemical mixture")
    forged_mention = {"mention_id": "R.M1", "text": "chemical mixture", "expected_kind": "CLASS",
                      "text_scope": "requirement", "scope_ref": "R", "span": {"start": start, "end": start + 16}}
    injected = copy.deepcopy(linked)
    injected["mentions"].append(copy.deepcopy(forged_mention))
    check("S7 (M) a scope mention never enters a constraint's linking result (refused: not a mention of C2)",
          isinstance(safe(validate_constraint_linking_result, injected, scope_text=c2["text"]), LinkingResultError))
    selection = constraint_target_selection("C2", select_target(linked, scope_text=c2["text"], model=None))
    grounding = safe(build_constraint_grounding_input, constraint=c2, linking_result=linked,
                     target_selection=selection, configured_terms=[])
    check("S7 (M) the grounding input holds the local mentions only: no R.M id among its mentions, links or terms",
          isinstance(grounding, dict) and "R.M" not in json.dumps(grounding["mentions"] + grounding["links"]))
    forged = copy.deepcopy(grounding) if isinstance(grounding, dict) else {}
    if forged:
        forged["mentions"].append(copy.deepcopy(forged_mention))
    from text2shacl.understanding.grounding.grounding_input import validate_constraint_grounding_input
    check("S7 (M) a scope mention forced into the grounding input's mentions is refused (no condition term)",
          isinstance(safe(validate_constraint_grounding_input, forged), GroundingInputError))


def _mutated_copy_is_independent(first, second):
    one, two = _scope_mentions(first), _scope_mentions(second)
    if not one or not two:
        return False
    one[0]["text"] = "changed"
    return two[0]["text"] == "chemical mixture" and _scope_mentions(first)[0]["text"] == "chemical mixture"


# -- R: the R.M<k> contract ---------------------------------------------------------------------------------------------

def requirement_mention_checks():
    requirement = "When defining a Book, every author must be named."
    mention = {"mention_id": "R.M1", "text": "Book", "expected_kind": "CLASS", "text_scope": "requirement",
               "scope_ref": "R", "span": {"start": 16, "end": 20}}
    check("R1 R.M<k> is a mention id; a requirement mention is valid against the requirement's text",
          is_mention_id("R.M1") and not isinstance(safe(validate_mention, mention, requirement), Exception))
    for label, change in (("a constraint scope_ref", {"scope_ref": "C1"}), ("a constraint text_scope",
                                                                          {"text_scope": "constraint"}),
                          ("a span that is not its text", {"span": {"start": 0, "end": 4}}),
                          ("a C<n>.M<k> id", {"mention_id": "C1.M1"})):
        check(f"R1 a requirement mention with {label} is refused",
              isinstance(safe(validate_mention, {**mention, **change}, requirement), ContractViolation))


# -- P: persisted replies --------------------------------------------------------------------------------------

def _replay(case, cid):
    data = MENTION_REPLIES[case][cid]
    return extract(data["scope_text"], constraint_id=cid, reply=data["reply"])


def historical_checks():
    chemrof = _chemrof()
    expected = {
        ("chemrof-15", "C2"): ([("standard string-based name", "PROPERTY"), ("nickel", "INDIVIDUAL"),
                                ("carbon-16", "INDIVIDUAL")], []),
        ("chemrof-15", "C3"): ([("IUPAC name", "PROPERTY")], [("string", "datatype")]),
        ("chemrof-15", "C8"): ([("mixture", "CLASS"), ("InChI string", "PROPERTY")], []),
        ("chemrof-15", "C10"): ([("InChI chemical sublayer", "CLASS"), ("uppercase letters", "CLASS"),
                                 ("numbers", "CLASS"), ("periods", "CLASS")], []),
        ("chemrof-15", "C13"): ([("chemical mixture", "CLASS"), ("radical", "CLASS")], [("boolean value", "datatype")]),
        ("invoice-50", "C2"): ([("price", "PROPERTY")], [("decimal number", "datatype")]),
        ("invoice-50", "C3"): ([("price", "PROPERTY")], [("length", "character_length"),
                                                         ("characters", "character_length")]),
        ("dbpedia-6", "C1"): ([("film", "CLASS"), ("rating", "PROPERTY")], [("integer", "datatype")]),
        ("snik-1", "C3"): ([("information", "CLASS")], []),
    }
    for (case, cid), (mentions, aside) in expected.items():
        result = safe(_replay, case, cid)
        check(f"P1 {case} {cid}: kept {[t for t, _ in mentions]}, set aside {aside or 'nothing'}",
              not isinstance(result, Exception) and kept(result) == mentions and excluded(result) == aside)
    # chemrof-15 C2 and C10 above: example values given as INDIVIDUAL and the characters of a pattern stay mentions
    # under the deterministic rules. Their role is one only the model reads (the prompt contract); its effect needs a
    # model rerun to be measured.
    invoice = INHERITED_SCOPE_CASES["invoice-50"]
    invoice_constraints = {c["constraint_id"]: c for c in decompose(invoice["requirement"], *invoice["replies"])}
    check("P2 chemrof-15 inherited scope: C2, C3, C10 and C13 carry R.M1 'chemical mixture' beside their local "
          "mentions; C1 carries none",
          all([m["text"] for m in _scope_mentions(chemrof[c]) or ()] == ["chemical mixture"]
              for c in ("C2", "C3", "C10", "C13")) and _scope_mentions(chemrof["C1"]) == ())
    check("P2 invoice-50: C2 and C3 carry R.M1 'item record' (scope provenance) beside 'price'; C1 restates the frame",
          all([(m["mention_id"], m["text"]) for m in _scope_mentions(invoice_constraints[c]) or ()]
              == [("R.M1", "item record")] for c in ("C2", "C3"))
          and _scope_mentions(invoice_constraints["C1"]) == ())
    dbpedia = {"constraint_id": "C1", "source_requirement": DBPEDIA_6_REQUIREMENT,
               "text": MENTION_REPLIES["dbpedia-6"]["C1"]["scope_text"], "logical_operator": None}
    attach_inherited_scopes(DBPEDIA_6_REQUIREMENT, [dbpedia])
    check("P3 dbpedia-6 (standalone control): no frame, no scope mention", _scope_mentions(dbpedia) == ())
    snik = INHERITED_SCOPE_CASES["snik-1"]
    snik_c3 = decompose(snik["requirement"], *snik["replies"])[2]
    check("P4 snik-1 C3 (ambiguous, no frame): no scope mention is invented", _scope_mentions(snik_c3) == ())


if __name__ == "__main__":
    sys.exit(main())
