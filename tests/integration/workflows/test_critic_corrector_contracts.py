"""The second real-model smoke run's causes, each guarded — model-free.

1. critic cases: a compact contract (the model writes the data and the expectation; code fills in ids, coverage,
   rdf:type, literal datatypes), the long form still accepted;
2. a reply cut off at the output limit is reported as such (never repaired by guessing);
3. critic review: a MATCH rests on the authoritative decided meaning (no forced quote); a MISMATCH says what differs;
4. decided terms: a class a COMPLEX_CONDITION only lists as involved is allowed, never required (no forced
   range typing);
5. corrector: addressed ids optional and closed, interpretation enums explained, and a SEMANTIC_MISMATCH on a
   right query repaired in its interpretation only — never by a no-op query change;
6. the comparator truth table at the threshold.

    python tests/integration/workflows/test_critic_corrector_contracts.py
"""

import json
import os
import sys
from decimal import Decimal

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import AIMessage  # noqa: E402

from text2shacl.text.comparators import SIDE, side_sentence  # noqa: E402
from text2shacl.generation.critic.validation import (  # noqa: E402
    CaseEvidence,
    CriticInputError,
    read_axis_reviews,
    read_critic_cases,
)
from text2shacl.inference.agent_io import ask_json, json_reply  # noqa: E402
from text2shacl.generation.direct_sparql.synthesis import (  # noqa: E402
    INTERPRETATION_VOCABULARY,
    Rejected,
    decided_term_gaps,
)

CHECKS = []
EX = "http://example.org/lib#"
XSD = "http://www.w3.org/2001/XMLSchema#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def rejected(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except (Rejected, CriticInputError) as exc:
        return exc
    return None


def main():
    compact_cases()
    truncation()
    review_evidence()
    decided_terms()
    corrector_contract()
    interpretation_only_correction()
    comparator_truth_table()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


# -- 1. compact critic cases ----------------------------------------------------------------------------------------

CONTEXT = {"facts": [], "entities": [{"iri": EX + "Book", "kind": "Class"}, {"iri": EX + "author", "kind": "Property"},
                                     {"iri": EX + "age", "kind": "Property"}, {"iri": EX + "Person", "kind": "Class"}]}
ALLOWED = {EX + "Book", EX + "author", EX + "age", EX + "Person", RDF_TYPE}
TEXT = "Every Book must have more than one author whose age is over 18; younger authors are allowed."
MEANING = {"focus": {"entity_iri": EX + "Book"},
           "expression": {"kind": "COMPLEX_CONDITION",
                          "condition_text": "More than one (at least two distinct) authors of the book have an age over 18; younger authors are allowed."}}


def _evidence():
    return CaseEvidence(TEXT, CONTEXT, ALLOWED, MEANING)


def _author(age, node="a1"):
    return [{"subject": "focus", "predicate_iri": EX + "author", "object": {"node": node}},
            {"subject": node, "predicate_iri": EX + "age", "object": {"literal": str(age), "datatype": "INTEGER"}}]


COMPACT = [
    {"description": "no author", "expected": "SHOULD_VIOLATE", "roles": ["ABSENCE"], "axes": ["EXISTENCE"],
     "triples": []},
    {"description": "two adults", "expected": "SHOULD_CONFORM", "roles": ["SATISFYING"], "axes": ["VALUES"],
     "triples": _author(20) + _author(30, "a2")},
    {"description": "one adult", "expected": "SHOULD_VIOLATE", "roles": ["VIOLATING"], "axes": ["VALUES"],
     "triples": _author(20)},
    {"description": "two adults and a minor", "expected": "SHOULD_CONFORM", "roles": ["DISCRIMINATING", "MIXED"],
     "axes": ["QUANTIFICATION"], "triples": _author(20) + _author(30, "a2") + [
         {"subject": "focus", "predicate_iri": EX + "author", "object": {"node": "a3"}},
         {"subject": "a3", "predicate_iri": EX + "age", "object": {"literal": "10", "datatype": "INTEGER"}},
         # "a" is rdf:type; a case types a node only with a class the decided meaning tests (here its focus).
         {"subject": "focus", "predicate_iri": "a", "object": {"iri": EX + "Book"}}]},
    {"description": "one adult and exactly 18", "expected": "SHOULD_VIOLATE", "roles": ["BOUNDARY"], "axes": ["VALUES"],
     "triples": _author(20) + _author(18, "a2")},
]


def compact_cases():
    cases = read_critic_cases(COMPACT, None, _evidence())
    literal = cases[1]["triples"][1]["object"]["literal"]
    check("compact cases: no case_id, citations or coverage needed; code assigns case-1.., completes the literal "
          "(INTEGER -> xsd:integer) and reads \"a\" as rdf:type",
          [c["case_id"] for c in cases] == [f"case-{n}" for n in range(1, 6)]
          and literal == {"lexical_form": "20", "datatype_iri": XSD + "integer", "language": None}
          and cases[3]["triples"][-1]["predicate_iri"] == RDF_TYPE
          and all(c["citations"] == {"requirement_quotes": [], "fact_ids": []} for c in cases))
    long_form = [dict(c, case_id=f"k{n}", citations={"requirement_quotes": ["age is over 18"], "fact_ids": []},
                      triples=[{**t, "object": ({"literal": {"lexical_form": t["object"]["literal"],
                                                             "datatype_iri": XSD + "integer", "language": None}}
                                                if "literal" in t["object"] else t["object"])}
                               for t in c["triples"] if t["predicate_iri"] != "a"])
                 for n, c in enumerate(COMPACT)]
    again = read_critic_cases(long_form, ["ABSENCE"], _evidence())
    check("the long form is still accepted and normalized identically (the internal form is unchanged)",
          [t["object"] for t in again[1]["triples"]] == [t["object"] for t in cases[1]["triples"]])
    bad = [dict(COMPACT[0], citations={"requirement_quotes": ["age at least 18"], "fact_ids": []}), *COMPACT[1:]]
    check("an optional quote, when given, is still verified: an invented one is refused",
          getattr(rejected(read_critic_cases, bad, None, _evidence()), "type", None) == "invalid_citation")
    bad = [dict(COMPACT[1], triples=[_author(20)[0], {"subject": "a1", "predicate_iri": EX + "age",
                                                      "object": {"literal": "20", "datatype": "INT"}}]),
           *COMPACT[2:], COMPACT[0]]
    check("a compact literal's datatype is one of the closed names", "datatype is one of" in str(
        rejected(read_critic_cases, bad, None, _evidence())))

    from tests.support.workflow import DIRECT, EXISTS_QUERY, Run, direct, review
    # QUALIFIED_VALUE_COUNT: the compact fixture has the same admitted meaning as the system kit.
    kit = COMPACT
    replies = {"status": "CASES", "constraint_id": "C1", "cases": [
        {**c, "triples": [{**t, "predicate_iri": t["predicate_iri"]} for t in c["triples"]
                          if t["predicate_iri"] != "a"]} for c in kit]}
    run = Run(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", replies).script("critic_review", review("C1"))
    result = run.go()
    check("end to end: a compact CASES reply (no coverage field, no ids, no quotes) is accepted, the cases run, "
          "the critique APPROVED and the document emitted", result.valid and not run.unused()
          and run.calls("critic_cases") == 1)


# -- 2. truncation -----------------------------------------------------------------------------------------------

class _Model:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


class _Retry:
    @staticmethod
    def format_messages(problem):
        return [AIMessage(content=problem)]


def truncation():
    whole = json.dumps({"cases": [{"description": "x" * 20}]})
    cut = whole[: len(whole) // 2]
    _, error = json_reply(cut)
    check("a reply that stops before its JSON closes: reported as most likely cut off (shorter reply asked), "
          "nothing repaired or guessed", error["type"] == "malformed_json" and "stops before its JSON is complete"
          in error["message"] and "shorter" in error["message"])
    _, error = json_reply('{"cases": [1, 2,, 3]}')
    check("a syntax error inside the text is a plain malformed reply (never called a truncation)",
          error["type"] == "malformed_json" and "stops before" not in error["message"])
    check("a markdown fence around the JSON is still accepted (the only mechanical normalization)",
          json_reply('```json\n{"a": 1}\n```') == ({"a": 1}, None))
    model = _Model(AIMessage(content=cut, response_metadata={"finish_reason": "length"}),
                   AIMessage(content=whole, response_metadata={"finish_reason": "stop"}))
    value, error = ask_json(model, [], json_reply, _Retry(), "test")
    check("the provider's finish_reason: length makes the repair request say so explicitly; the retry is the same "
          "single structured-output retry", value == json.loads(whole) and error is None and len(model.calls) == 2
          and "finish_reason: length" in model.calls[1][-1].content)

    import httpx

    from text2shacl.inference.providers.databricks import _DatabricksChatRunnable
    from text2shacl.inference.policy import RetryPolicy, TimeoutPolicy

    class _Response:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": cut}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 3000, "total_tokens": 3100}}

    saved_post, saved_env = httpx.post, {k: os.environ.get(k) for k in ("DATABRICKS_BASE_URL", "DATABRICKS_TOKEN")}
    httpx.post = lambda *a, **k: _Response()
    os.environ.update(DATABRICKS_BASE_URL="https://gateway.invalid", DATABRICKS_TOKEN="not-a-token")
    try:
        runnable = _DatabricksChatRunnable("m", temperature=0.0, max_tokens=3000, retry=RetryPolicy(max_retries=0),
                                           timeouts=TimeoutPolicy())
        reply = runnable.invoke("hello")
    finally:
        httpx.post = saved_post
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    check("the Databricks wrapper keeps the finish reason and the token usage on the reply (traced), so a cut-off "
          "reply can be proven (no network: the HTTP call is stubbed)",
          reply.content == cut and reply.response_metadata["finish_reason"] == "length"
          and reply.usage_metadata["output_tokens"] == 3000)


# -- 3. review evidence -------------------------------------------------------------------------------------------

AXES = ("TARGET", "PATHS", "VALUES", "DIRECTION", "QUANTIFICATION", "EXISTENCE", "VACUITY", "EQUALITY", "NEGATION",
        "LOGICAL_SCOPE", "ADDED_CONDITIONS", "CONDITION_COVERAGE")
TARGET = {"kind": "CLASS", "iri": EX + "Book", "origin": "EXPLICIT_MENTION", "supporting_fact_ids": []}


def review_evidence():
    reviews = [{"axis": a, "verdict": "MATCH"} for a in AXES]
    reviews[1] = {"axis": "PATHS", "verdict": "MATCH", "requirement_quotes": ["more than one author"]}
    read = read_axis_reviews(reviews, _evidence(), TARGET)
    check("each review records what it rests on: the decided meaning always, quotes when real ones were given",
          read[0]["evidence"] == ["DECIDED_MEANING"]
          and read[1]["evidence"] == ["DECIDED_MEANING", "REQUIREMENT_QUOTES"])
    mismatch = [dict(r, verdict="MISMATCH", detail="the interpretation counts every author") if r["axis"] ==
                "QUANTIFICATION" else r for r in reviews]
    check("a MISMATCH is accepted with a detail saying what differs; without one it is refused",
          rejected(read_axis_reviews, mismatch, _evidence(), TARGET) is None
          and rejected(read_axis_reviews, [dict(r, detail=None) for r in mismatch], _evidence(), TARGET) is not None)


# -- 4. decided terms: involved is not required --------------------------------------------------------------------

def decided_terms():
    def meaning(text):
        return {"focus": {"entity_iri": EX + "Book"},
                "expression": {"kind": "COMPLEX_CONDITION", "condition_text": text,
                               "mentioned_properties": [EX + "author", EX + "age"],
                               "mentioned_entities": [EX + "Person"]}}

    query_iris = {EX + "author", EX + "age"}
    _, missing, foreign = decided_term_gaps(query_iris, meaning(
        "Each Book has more than one author (ex:author) whose age (ex:age) is greater than 18."), EX + "Book")
    check("a class the condition only lists as involved (Person, the range of author) is allowed, never required: "
          "a query without ?author a Person is complete", missing == set() and foreign == set())
    _, missing, _ = decided_term_gaps(query_iris, meaning("Each Book has more than one author who is a Person older "
                                                          "than 18."), EX + "Book")
    check("... a class the condition text states is required", missing == {EX + "Person"})
    _, missing, _ = decided_term_gaps({EX + "author"}, meaning("the author's age is greater than 18"), EX + "Book")
    check("mentioned properties stay required (the paths the condition walks)", missing == {EX + "age"})


# -- 5. corrector ---------------------------------------------------------------------------------------------------

def _preflight(**overrides):
    from text2shacl.generation.corrector import _CorrectionPreflight
    from text2shacl.generation.direct_sparql.synthesis import query_evidence
    from tests.support.workflow import EXISTS_QUERY, INTERPRETATION

    arguments = dict(constraint_id="C1", authorized={EX + "author", EX + "age", XSD + "integer"},
                     facts=set(), original_query=EXISTS_QUERY, issue_codes=["mismatching_axes"],
                     case_ids=["a", "b"], interpretation_target=EX + "Book", failing_case_ids=[],
                     original_interpretation=INTERPRETATION, interpretation_only=True,
                     # What production supplies: the constraint's own source requirement. EXISTS_QUERY's 18 is accounted by it, inside EXISTS too.
                     query_checks=query_evidence(texts=(TEXT,)))
    arguments.update(overrides)
    return _CorrectionPreflight(**{k: v for k, v in arguments.items()
                                   if k not in ("constraint_id", "authorized", "facts", "original_query",
                                                "issue_codes", "case_ids")},
                                constraint_id=arguments["constraint_id"], authorized=arguments["authorized"],
                                facts=arguments["facts"],
                                original_query=arguments["original_query"], issue_codes=arguments["issue_codes"],
                                case_ids=arguments["case_ids"])


def _corrected(query=None, interpretation=None, **extra):
    from tests.support.workflow import AGE_IRIS, EXISTS_QUERY, INTERPRETATION

    reply = {"status": "CORRECTED", "constraint_id": "C1", "select_query": query or EXISTS_QUERY,
             "used_iris": list(AGE_IRIS), "supporting_fact_ids": [], "assumptions": [],
             "change_summary": "corrected the interpretation",
             "interpretation": interpretation or {**INTERPRETATION, "vacuity_semantics": {"kind": "NO_VALUE_VIOLATES",
                                                                                         "detail": "corrected"}}}
    reply.update(extra)
    return reply


def corrector_contract():
    from tests.support.workflow import EXISTS_QUERY, INTERPRETATION

    result = _preflight().read(_corrected())
    check("addressed ids are optional: by default every issue code and every failing case; an interpretation-only "
          "repair of a SEMANTIC_MISMATCH whose cases all pass keeps the query",
          result["addressed_issue_codes"] == ["mismatching_axes"] and result["addressed_case_ids"] == []
          and result["interpretation_only"] and result["query"] == EXISTS_QUERY)
    error = rejected(_preflight().read, _corrected(addressed_case_ids=["zz"]))
    check("given addressed ids must come from the closed lists, which the repair message names",
          error is not None and error.type == "invalid_addressed_ids" and "regression_cases (a, b)" in str(error))
    error = rejected(_preflight().read, _corrected(interpretation={**INTERPRETATION, "vacuity_semantics": {
        "kind": "APPLICABLE", "detail": None}}, addressed_case_ids=["zz"]))
    check("an invented enum value and a foreign id: both reported in one repair request",
          error is not None and len(error.problems) == 2 and "vacuity_semantics.kind must be one of" in str(error))
    check("the same query with an unchanged interpretation is no correction (no_effect_correction)",
          getattr(rejected(_preflight().read, _corrected(interpretation=INTERPRETATION)), "type", None)
          == "no_effect_correction")
    check("... and with failing cases the query must change, whatever the interpretation",
          getattr(rejected(_preflight(failing_case_ids=["a"]).read, _corrected()), "type", None)
          == "no_effect_correction")
    check("... and outside a SEMANTIC_MISMATCH (an implementation defect) it must change too",
          getattr(rejected(_preflight(interpretation_only=False).read, _corrected()), "type", None)
          == "no_effect_correction")
    # The requirement is evidence for its own 18 only: a threshold it does not write, inside EXISTS, is refused.
    invented = EXISTS_QUERY.replace('"18"', '"21"')
    error = rejected(_preflight(original_query=invented).read, _corrected(query=invented))
    check("the requirement as evidence accounts for its 18, never for an invented 21 inside EXISTS",
          error is not None and "query_literals_accounted" in [t for t, _ in error.problems] and "21" in str(error))
    check("the interpretation vocabulary explains every closed value (vacuity included) to the models that write one",
          {"VACUOUSLY_SATISFIED", "NO_VALUE_VIOLATES", "NOT_APPLICABLE"} <= set(INTERPRETATION_VOCABULARY["meanings"])
          and INTERPRETATION_VOCABULARY["vacuity"][:3] == ["VACUOUSLY_SATISFIED", "NO_VALUE_VIOLATES",
                                                            "NOT_APPLICABLE"])


def interpretation_only_correction():
    """07's path: a right query, a SEMANTIC_MISMATCH on the interpretation's vacuity label (every frozen case
    passing), a correction of the interpretation alone, the review asked again, APPROVED, emitted."""
    from tests.support.workflow import (
        DIRECT,
        EXISTS_QUERY,
        INTERPRETATION,
        Run,
        axis,
        cases,
        direct,
        payload,
        review,
    )

    wrong_label = {**INTERPRETATION, "vacuity_semantics": {"kind": "NOT_APPLICABLE",
                                                           "detail": "a book without authors violates"}}
    first = {**direct(EXISTS_QUERY, "C1"), "interpretation": wrong_label}
    mismatch = review("C1", VACUITY=axis("VACUITY", "MISMATCH", detail="claims NOT_APPLICABLE; decided meaning: "
                                                                        "a book without two such authors violates"))
    sent = []

    def corrector(messages):
        sent.append(payload(messages))
        return _corrected()

    run = Run(DIRECT).script("direct_synthesizer", first).script("critic_cases", cases("C1")) \
        .script("critic_review", mismatch, review("C1")).script("corrector", corrector)
    result = run.go()
    entry = run.entry("C1")
    check("SEMANTIC_MISMATCH on a right query: the corrector repairs the interpretation only (same query, no dummy "
          "change), the review is asked again, APPROVED, the document emitted with the original query",
          result.valid and run.calls("corrector") == 1 and run.calls("critic_review") == 2
          and EXISTS_QUERY.split("WHERE", 1)[1].split()[0] in result.shape and "dummy" not in result.shape
          and entry["corrected"] and not run.unused())
    check("the corrector's payload carries the interpretation vocabulary and no failing case",
          sent and sent[0]["interpretation_vocabulary"]["meanings"]["NO_VALUE_VIOLATES"]
          and sent[0]["failing_case_ids"] == [] and sent[0]["correction_kind"] == "SEMANTIC_MISMATCH")


# -- 6. comparator truth table ----------------------------------------------------------------------------------

def comparator_truth_table():
    holds = {">": lambda v, n: v > n, ">=": lambda v, n: v >= n, "<": lambda v, n: v < n, "<=": lambda v, n: v <= n}
    n = Decimal(18)
    table = {op: holds[op](n, n) for op in holds}
    sentences = {op: side_sentence({"operator": op, "value": n}) for op in holds}
    check(f"at the threshold N: > N and < N are not satisfied by N, >= N and <= N are ({table})",
          table == {">": False, ">=": True, "<": False, "<=": True}
          and all(("does not satisfy" in sentences[op]) == (not table[op]) for op in holds))
    check("the side N falls on is invariant under negation: > with its negation <=, >= with its negation <",
          SIDE[">"] == SIDE["<="] and SIDE[">="] == SIDE["<"] and SIDE[">"] != SIDE[">="])


if __name__ == "__main__":
    main()
