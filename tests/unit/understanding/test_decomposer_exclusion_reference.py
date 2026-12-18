"""F1: an exclusion whose reference differs from exactly one requirement span ONLY typographically (whitespace
runs, a trailing run of. ! ?;:, and the case of its first letter) is read as that verbatim span; any other
difference is still the unchanged ``invalid_schema`` error. Regression: dcat-15 (end-to-end regression), whose two Decomposer replies appended a period to the
requirement's last sentence and failed the whole run."""
import json
import sys

from langchain_core.messages import AIMessage

from text2shacl.workflows.base import GenerationRequest
from text2shacl.understanding.requirement_decomposer import (
    RequirementDecomposerAgent, parse_decomposition)

CHECKS = []
ERROR = "exclusion needs a requirement substring and a closed reason"


def check(name, cond):
    CHECKS.append(bool(cond))
    print(("ok" if cond else "FAIL") + ": " + name)


DCAT15_REQUIREMENT = (
    "When defining a Catalog, which serves as a curated collection of metadata about resources, several c"
    "onstraints apply.   The catalog must include at least one title and at least one description, both p"
    "rovided as text. It is also required to specify exactly one publisher responsible for making the res"
    "ource available, which must be provided as a specific identifier URL. Furthermore, the catalog must "
    "list at least one dataset. If you choose to record the dates when the catalog was formally issued or"
    " last modified, you may provide at most one of each, and they must be formatted strictly as either a"
    " date or a date-time value.   The catalog can be structured hierarchically, meaning it may be includ"
    "ed in at most one parent catalog, while any parts of a catalog must also be catalogs. It may also in"
    "clude catalog records that describe the registration of individual datasets or data services.   For "
    "legal and informational purposes, the catalog can link to at most one license document giving offici"
    "al permission for its use, at most one rights statement detailing intellectual property rights, and "
    "at most one homepage document. Finally, any specified languages, spatial coverage characteristics, o"
    "r theme taxonomies used to classify the datasets must be provided as specific identifier URLs.  Any "
    "violation of the specified constraints results in a validation error with severity level Violation"
)
DCAT15_CONSTRAINTS = [
    ("The catalog must include at least one title, provided as text.", None),
    ("The catalog must include at least one description, provided as text.", None),
    ("The catalog must specify exactly one publisher, which must be provided as a specific identifier URL.", None),
    ("The catalog must list at least one dataset.", None),
    ("If you choose to record the dates when the catalog was formally issued or last modified, you may provide at most one of each, and they must be formatted strictly as either a date or a date-time value.", "IF_THEN"),
    ("The catalog may be included in at most one parent catalog.", None),
    ("Any parts of a catalog must also be catalogs.", None),
    ("The catalog can link to at most one license document giving official permission for its use.", None),
    ("The catalog can link to at most one rights statement detailing intellectual property rights.", None),
    ("The catalog can link to at most one homepage document.", None),
    ("Any specified languages must be provided as specific identifier URLs.", None),
    ("Any specified spatial coverage characteristics must be provided as specific identifier URLs.", None),
    ("Any specified theme taxonomies must be provided as specific identifier URLs.", None),
]
DCAT15_EXCLUSIONS = [
    {"text": "It may also include catalog records that describe the registration of individual datasets or data services.", "reason": "NOT_VALIDATION"},
    {"text": "Any violation of the specified constraints results in a validation error with severity level Violation.", "reason": "NO_CONSTRAINT"},
]


class Model:
    def __init__(self, *replies, default=None):
        self.replies, self.calls, self.default = list(replies), [], default

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=json.dumps(self.replies.pop(0) if self.replies else self.default))


def reply(constraints, exclusions):
    return {"constraints": [{"text": t, "logical_operator": o} for t, o in constraints], "excluded_statements": exclusions}


def parsed(requirement, exclusions, constraints=(("Every Book must have an author.", None),)):
    return parse_decomposition(json.dumps(reply(constraints, exclusions)), requirement=requirement)


def rejected(requirement, text, reason="NO_CONSTRAINT"):
    pairs, error = parsed(requirement, [{"text": text, "reason": reason}])
    return pairs is None and error == {"type": "invalid_schema", "message": ERROR}


def canonical(requirement, text, span, reason="NO_CONSTRAINT"):
    pairs, error = parsed(requirement, [{"text": text, "reason": reason}])
    return error is None and pairs.exclusions == [{"text": span, "reason": reason, "reply_text": text}] \
        and span in requirement


def run(requirement, *replies, default=None):
    model = Model(*replies, default=default)
    return RequirementDecomposerAgent(model)({"request": GenerationRequest(requirement, "")}), model


def main():
    req = DCAT15_REQUIREMENT
    tail = "Any violation of the specified constraints results in a validation error with severity level Violation"
    check("fixture: the requirement ends without a period", req.endswith(tail))
    # -- the regression (F1-C2): both persisted replies are this one reply -----------------------------------------
    pairs, error = parse_decomposition(json.dumps(reply(DCAT15_CONSTRAINTS, DCAT15_EXCLUSIONS)), requirement=req)
    check("dcat-15: the reply with the appended period parses", error is None)
    check("dcat-15: 13 constraints kept, in order", pairs is not None and [t for t, _ in pairs] == [t for t, _ in DCAT15_CONSTRAINTS])
    check("dcat-15: the drifted exclusion reads the requirement's own span, the model's words kept",
          pairs is not None and pairs.exclusions[1] == {"text": tail, "reason": "NO_CONSTRAINT",
                                                        "reply_text": tail + "."})
    check("dcat-15: the verbatim exclusion is untouched (no reply_text)",
          pairs is not None and pairs.exclusions[0] == DCAT15_EXCLUSIONS[0])
    by_hand = [DCAT15_EXCLUSIONS[0], {"text": tail, "reason": "NO_CONSTRAINT"}]
    # The uncovered sentences of this decomposition are classified as before (one call each; an empty reply here).
    unclassified = {"constraints": []}
    fixed, by_hand_model = run(req, reply(DCAT15_CONSTRAINTS, by_hand), default=unclassified)
    result, model = run(req, reply(DCAT15_CONSTRAINTS, DCAT15_EXCLUSIONS), reply(DCAT15_CONSTRAINTS, DCAT15_EXCLUSIONS),
                        default=unclassified)
    whole = [c for c in model.calls if req in "\n".join(m.content for m in c)]
    check("dcat-15 agent: one decomposition call, no FORMAT_RETRY", len(whole) == 1)
    check("dcat-15 agent: as many calls as the reply corrected by hand",
          len(model.calls) == len(by_hand_model.calls) and len(model.calls) >= 1)
    check("dcat-15 agent: no decomposition error, 13 constraints",
          "decomposition_error" not in result and len(result["constraints"]) == 13)
    check("dcat-15 agent: same constraints and unresolved candidates as the reply corrected by hand",
          result["constraints"] == fixed["constraints"]
          and result["unresolved_candidates"] == fixed["unresolved_candidates"])
    check("dcat-15 agent: same exclusion texts as by hand",
          [e["text"] for e in result["excluded_statements"]] == [e["text"] for e in fixed["excluded_statements"]])
    # -- typographic drift only (F1-C3, F1-C6 positives) -----------------------------------------------------------
    r = "Every Book must have an author.  Greetings to   all readers. The entity may use links."
    check("r4: a capitalized first letter is not recovered (chemrof-4 shape)", rejected(
        "Finally, the entity may use direct links to categorize itself.",
        "The entity may use direct links to categorize itself."))
    check("whitespace runs", canonical(r, "Greetings to all readers.", "Greetings to   all readers"))
    check("trailing semicolon dropped", canonical(r, "The entity may use links;", "The entity may use links"))
    check("trailing period and space dropped", canonical(r, "  Greetings to   all readers . ", "Greetings to   all readers"))
    check("a verbatim exclusion is never rewritten",
          parsed(r, [{"text": "Greetings to", "reason": "NOT_VALIDATION"}])[0].exclusions
          == [{"text": "Greetings to", "reason": "NOT_VALIDATION"}])
    # -- anything else is the unchanged error (F1-C4, F1-C6 negatives) -----------------------------------------------
    check("word inserted (snik-1 shape)", rejected("It may include components.", "It may also include components."))
    check("word dropped (invoice-53 shape)", rejected("It will result in an invalid record.", "It will result an invalid record."))
    check("word changed", rejected("It may include components.", "It may contain components."))
    check("negation added", rejected("Authors may be omitted.", "Authors may not be omitted."))
    check("negation removed", rejected("Authors may not be omitted.", "Authors may be omitted."))
    check("number changed", rejected("A book has at most 3 authors.", "A book has at most 4 authors."))
    check("case beyond the first letter", rejected("Its status is OPEN.", "Its status is open."))
    check("case of a later word", rejected("the entity uses Links.", "The entity uses links."))
    check("partial word at the end", rejected("Severity level Violations apply", "Severity level Violation."))
    check("partial word at the start", rejected("The subentity may use links", "Entity may use links."))
    check("ambiguous: two spans differing in whitespace", rejected("The book. The  book.", "The book!"))
    check("words joined", rejected("The pre processing step.", "The preprocessing step."))
    check("word split", rejected("The preprocessing step.", "The pre processing step."))
    # -- review round 1 (findings F1-F3 and two observations), each reproduced before the fix ------------------
    pairs, error = parsed("US must have approval.", [{"text": "uS.", "reason": "NO_CONSTRAINT"}])
    check("F1: a case change that changes the coverage tokens (uS -> US) is rejected",
          pairs is None and error["message"] == ERROR)
    check("F2: a multi-character case mapping is no first-letter variant (ß vs S)",
          rejected("S must have approval.", "ß."))
    check("F3: overlapping distinct spans are ambiguous", rejected("x. x.  x.", "x. x!"))
    check("F3: overlapping distinct spans are ambiguous (short)", rejected("a, a,  a,", "a, a!"))
    check("obs.: a span never stops inside a number (3 of 3.5)", rejected("Dose must be 3.5 mg.", "Dose must be 3!"))
    check("obs.: no case change inside a quoted literal", rejected('The literal is "Open".', "open."))
    check("r4: a unicode first letter is not folded either",
          rejected("Hence école is optional.", "École is optional."))
    check("partial word at the start, same case", rejected("The subentity may use links", "entity may use links."))
    check("whitespace never vanishes (a - b is not a-b)", rejected("Use a-b now", "Use a - b now."))
    check("a multi-character case mapping is no variant even when the tokens agree (ΐ vs Ι)",
          rejected("Ιbc must hold.", "ΐbc must hold."))
    # -- review round 2 (findings F4, F5), each reproduced before the fix ------------------------------------
    check("F4: no case change inside a quoted literal after inner whitespace", rejected('Value must be " Open".', "open."))
    check("F4: no case change on a later word of a quoted literal", rejected('The literal is "Status Open".', "open."))
    check("F4: no capitalization of a quoted literal either", rejected('Value must be "open" here.', "Open here."))
    check("F4: no case change inside curly quotes", rejected("Value must be \u201c open\u201d.", "Open."))
    check("F4: no case change inside single quotes", rejected("Value must be ' open' now.", "Open' now."))
    check("F4: a lower-casing drift is no variant (the model only capitalizes a clause start)",
          rejected("Finally, The entity may use links.", "the entity may use links."))
    import time
    started = time.perf_counter()
    pairs, error = parsed("Hello world", [{"text": "Hello" + " " * 200000 + "world.", "reason": "NO_CONSTRAINT"}])
    check("F5: trailing punctuation is dropped in linear time (200,000 inner spaces < 2 s)",
          time.perf_counter() - started < 2 and error is None and pairs.exclusions[0]["text"] == "Hello world")
    # -- each guard isolated in the one case-change direction allowed (capitalization) -------------------------------
    check("capitalization that changes the coverage tokens (uS -> US) is rejected", rejected("uS must have approval.", "US."))
    check("capitalization of a letter with a multi-character case mapping is rejected (\u1f80 vs \u1f88)",
          rejected("\u1f80bc must hold.", "\u1f88bc must hold."))
    check("capitalization after a bracket is rejected", rejected("(the entity may use links", "The entity may use links."))
    # -- review (finding F6), reproduced before the fix: no capitalization once any quote or apostrophe opened ----
    check("F6: unclosed straight single quote", rejected("Value must be ' open", "Open."))
    check("F6: apostrophe inside a straight single-quoted literal", rejected("Value must be ' don't open'", "Open."))
    check("F6: apostrophe inside a curly single-quoted literal",
          rejected("Value must be \u2018 don\u2019t open\u2019", "Open."))
    check("F6: nested literal", rejected("Value must be \u2018 say \"don\u2019t open\" end\u2019", "Open."))
    check("F6: guillemets", rejected("Value must be \u00ab open \u00bb now.", "Open \u00bb now."))
    check("F6: backtick", rejected("Value must be ` open` now.", "Open` now."))
    check("conservative: a prose apostrophe before the span also blocks capitalization (recovered by the exact rule only)",
          rejected("We don't care; the entity may use links.", "The entity may use links."))
    check("r4: no capitalization even with no quote anywhere before the span",
          rejected("Note: the label may be \"x\".", "The label may be \"x\"."))
    check("r4: exact case with a quote after the span is recovered (trailing period only)",
          canonical("Note: the label may be \"x\"", "the label may be \"x\".", "the label may be \"x\""))
    # -- review (finding F7): quotation characters outside any enumerated list ----------------------------
    for opening, closing in (("\u301d", "\u301e"), ("\u301d", "\u301f"), ("\u2032", "\u2032"), ("\u2033", "\u2033"),
                             ("\ufe41", "\ufe42"), ("\ufe43", "\ufe44"), ("\uff62", "\uff63"), ("\u275d", "\u275e"),
                             ("\u275b", "\u275c")):
        check(f'F7: no case change inside{opening}{closing}',
              rejected(f"Value must be {opening} open{closing}", "Open."))
    # -- review (F8, L1): a span opens after whitespace / the text start and closes at the text end or before
    # sentence punctuation followed by whitespace / the text end; nothing else -----------------------------------------
    check("F8: not inside a fraction", rejected("3/4", "3!"))
    check("F8: not before an Arabic decimal separator", rejected("3\u066b5", "3!"))
    check("F8: not before a grouping separator", rejected("Dose 1\u202f234 mg", "Dose 1!"))
    check("F8: not before a space either (a clause does not end there)", rejected("Dose 1 mg daily.", "Dose 1."))
    check("L1: not before a combining mark", rejected("cafe\u0301 is optional", "cafe!"))
    check("L1: not after a combining mark", rejected("e\u0301tude is optional.", "tude is optional!"))
    check("not after an opening bracket", rejected("(the entity may use links)", "the entity may use links."))
    check("before a comma followed by a space", canonical("Hello world, again.", "Hello world.", "Hello world"))
    check("before sentence punctuation at the text end", canonical("It is fine; ok", "It is fine.", "It is fine"))
    check("punctuation only", rejected("Hello world", "..."))
    check("leading punctuation is not drift", rejected("Hello world", "(Hello world"))
    check("invalid reason still rejected even when verbatim", rejected("Hello world.", "Hello world.", "UNKNOWN"))
    check("invalid reason still rejected with drift", rejected("Hello world", "Hello world.", "UNKNOWN"))
    pairs, error = parsed("Hello world", [{"text": "Hello world.", "reason": "NO_CONSTRAINT", "note": "x"}])
    check("extra key still rejected", pairs is None and error["message"] == ERROR)
    pairs, error = parse_decomposition(json.dumps({"constraints": [{"text": "Every Book must have an author.",
        "logical_operator": None, "source_text": "Every Book must have an author."}]}),
        requirement="Every Book must have an author!")
    check("source_text keeps the exact-substring rule", pairs is None and "source_text" in error["message"])
    check("two identical spans are one span (not ambiguous)",
          canonical("say hello world. say hello world.", "say hello  world.", "say hello world"))
    check("a lower-cased reply of an upper-case span is no variant (only capitalization)",
          canonical("Yes yes yes", "yes yes.", "yes yes"))
    # -- the classification call canonicalizes against its sentence ----------------------------------------------------
    two = "Every Book must have an author. Greetings to   all readers"
    result, model = run(two, {"constraints": [{"text": "Every Book must have an author.", "logical_operator": None}]},
                        {"constraints": [], "excluded_statements": [{"text": "Greetings to all readers.",
                                                                     "reason": "NO_CONSTRAINT"}]})
    check("classification: the drifted exclusion of the uncovered sentence reads that sentence's span",
          len(model.calls) == 2 and result["excluded_statements"]
          == [{"text": "Greetings to   all readers", "reason": "NO_CONSTRAINT", "reply_text": "Greetings to all readers."}]
          and result["unresolved_candidates"] == [])
    assert all(CHECKS), "some checks failed"
    print(f"{len(CHECKS)} checks, all passed")


if __name__ == "__main__":
    try:
        main()
    except AssertionError:
        print(f"{len(CHECKS)} checks, FAILED")
        sys.exit(1)
