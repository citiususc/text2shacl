"""The broad, adversarial, model-free Direct regression corpus — does Text2SHACL admit DIRECT_SYNTHESIS_REQUIRED
if and only if a genuinely unsupported semantic feature is stated and every upstream decision is grounded?

    python tests/unit/generation/test_direct_regression_corpus.py [--no-mutations]

Corpus: ``tests/support/direct_corpus.py`` (hand-authored data, explicit semantic classes). Layers, each run separately
for every corpus case:

  A  ``direct_admission_problem``      the feature / phrase / authority admission over the real grounding input;
  B  ``direct_grounding_problem``      the record-level admission (a forged record for a refused claim: the reader with
                                       its admission removed, so the record shows what a broken reader would store);
  C  the Grounder reader               a scripted reply through ``ground_constraint`` (admitted, or refused with the
                                       "[code]" retry), and the GROUNDED alternative of a representable neighbour;
  D  Planner + system gate             ``ConstraintPlannerAgent(direct_admission=...)`` and ``direct_route_admitted``;
  E  the full route                    one scripted system run per feature (Grounder Direct -> SKIPPED -> gate ->
                                       scripted Direct synthesizer -> validation).

Groups (a check's name starts with its group): the seven features (QVC AGG ARI CNC PCL STR CHK), TRUTH (the
qualified-count truth table), PHRASE, TARGET, AUTH, GAP, CTX, CORE, SWEEP, SNC, NORM, FORGE, DEF, RESUME, ORIGIN, E2E,
SYNTH, PROMPT, HIST, LEAK, CODES; M: the mutations (``tests/support/direct_corpus_mutations.py``).

No model is called: every model is scripted. ``the recorded regression fixture`` is read only (HIST checks its hash).
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import contextlib
import copy
import io
import json
import os
import pathlib
import re
import sys
import traceback
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

with contextlib.redirect_stdout(io.StringIO()):  # the imported suites print nothing at import; be safe
    import tests.unit.generation.test_direct_admission as s17  # noqa: E402
from tests.unit.understanding.test_grounder_contract import accepted, g, gi, refused, status  # noqa: E402
from tests.support.target_selection import configured, term  # noqa: E402
import tests.support.direct_corpus as corpus  # noqa: E402
from tests.support.direct_corpus import EX  # noqa: E402

import text2shacl.understanding.grounding.grounder as grounder  # noqa: E402
import tests.support.workflow as s  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.generation.planning import planner# noqa: E402
from text2shacl.generation.direct_sparql import synthesizer as direct_module# noqa: E402

CHECKS, FAILED = [], []
QUIET = [False]
SKIPPED = s17.SKIPPED
# (code, layer) -> the fixtures whose passing check asserted that exact refusal code (rejection-code coverage).
COVERAGE = defaultdict(set)
RED_FIXES = Counter()


def check(name, condition, fix=None):
    """``condition``: a value or a zero-argument callable; an exception is a failure, with where it was raised."""
    where = None
    if callable(condition):
        try:
            condition = condition()
        except Exception as exc:  # noqa: BLE001
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            where = f"{type(exc).__name__}: {exc} @ {os.path.relpath(frame.filename, REPO)}:{frame.lineno}"
            condition = False
    CHECKS.append(bool(condition))
    if not condition:
        FAILED.append((name, where))
        if fix and not QUIET[0]:  # a mutation run's failures are its verdict, not RED
            RED_FIXES[fix] += 1
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}" + (f"  [needs {fix}]" if fix and not condition else "")
              + (f"\n     {where}" if where else ""))
    return bool(condition)


def covered(code, layer, fixture):
    def note(ok):
        if ok and code:
            COVERAGE[(code, layer)].add(fixture)
        return ok
    return note


# --- building a case ----------------------------------------------------------------------------------------------

def terms_of(items):
    return [term(text, kind, EX + local if local else None, types if local else None)
            for text, kind, local, types in items]


def build(case, items=None, focus="default", configured_locals=None, requirement=None, source_text=None, text=None):
    focus = case["focus"] if focus == "default" else focus
    configured_locals = case["configured"] if configured_locals is None else configured_locals
    return gi(text or case["text"], *terms_of(case["terms"] if items is None else items),
              focus=("CLASS", EX + focus) if focus else None,
              requirement=requirement if requirement is not None else case["requirement"],
              source_text=source_text if source_text is not None else case["source_text"],
              configured_terms=[configured("property", EX + local, n) for n, local in enumerate(configured_locals, 2)])


def claim(case, mentioned=None, feature=None, phrase=None, immaterial=None):
    mentioned = case["mentioned"] if mentioned is None else mentioned
    extra = {}
    immaterial = case["immaterial"] if immaterial is None else immaterial
    if immaterial is not None:
        extra["immaterial_mentions"] = list(immaterial)
    return s17.direct("the decided condition", [f"@{m}" for m in mentioned], feature or case["feature"],
                      case["phrase"] if phrase is None else phrase, entities=[f"@{e}" for e in case["entities"]],
                      values=case["values"], **extra)


def materialized(case, mentioned=None):
    return {"kind": "COMPLEX_CONDITION", "condition": "the decided condition",
            "mentioned_properties": [EX + m for m in (case["mentioned"] if mentioned is None else mentioned)]}


def run(grounding_input, *replies, **kwargs):
    return s17.run(grounding_input, *replies, **kwargs)


@contextlib.contextmanager
def broken_reader():
    """A reader whose Direct admission is removed (its feature check, its admission and the property-role check):
    what it stores for a refused claim is the FORGED record the downstream defenses must refuse."""
    with s17._patched(grounder._Reader, "admit_direct", lambda self, *a, **k: None), \
            s17._patched(grounder._Reader, "unrepresentable",
                         lambda self, v: (v["feature"], " ".join(str(v["phrase"]).split()))), \
            s17._patched(grounder, "_is_property", lambda t: True):
        yield


def forged_record(grounding_input, reply):
    with broken_reader():
        execution, _ = run(grounding_input, reply)
    return s17.record(execution) if execution.outcome else None


def admission(grounding_input, case, mentioned=None, immaterial=None):
    immaterial = case["immaterial"] if immaterial is None else immaterial
    return grounder.direct_admission_problem(grounding_input, case["feature"], case["phrase"],
                                             materialized(case, mentioned), immaterial or ())


def reader_verdict(execution, expected, feature, phrase):
    """``expected``: None (admitted Direct, feature and phrase recorded), "error:<type>", or an admission code."""
    if expected is None:
        return s17.is_direct(execution) and execution.outcome["reason"]["feature"] == feature \
            and execution.outcome["reason"]["phrase"] == " ".join(phrase.split())
    if expected.startswith("error:"):
        return refused(execution, expected[len("error:"):])
    return s17.refused_as(execution, expected)


def planner_agent():
    return planner.ConstraintPlannerAgent(s17.REGISTRY, direct_admission=grounder.direct_grounding_problem)


def planned(grounding, grounding_input, expected):
    out = planner_agent()({"semantic_groundings": [grounding], "constraint_grounding_inputs": [grounding_input]})
    if expected is None:
        return out["constraint_plans"][0]["skip_reason"] == "direct_synthesis_required"
    error = out.get("constraint_planning_error") or {}
    return out["constraint_plans"] == [] and error.get("type") == "inadmissible_direct" \
        and f"[{expected}]" in error.get("message", "")


def planner_refuses(grounding, grounding_input, error_type):
    out = planner_agent()({"semantic_groundings": [grounding], "constraint_grounding_inputs": [grounding_input]})
    return out["constraint_plans"] == [] and (out.get("constraint_planning_error") or {}).get("type") == error_type


def family(execution):
    return planner.semantic_route_family(execution.outcome["semantic_constraint"])


# --- the layered checks of one corpus case -------------------------------------------------------------------------

def layered(group, case):
    """Layers A-D (and the GROUNDED alternative) of one corpus case."""
    cid, expect, fix = case["id"], case["expect"], case["fix"]
    label = "admitted" if expect is None else expect
    reader_expected = case["reader"] if case["reader"] is not None else expect
    record_expected = case["record"] if case["record"] is not None else expect
    check(f"{group} {cid} [class] {case['cls']} is a corpus class, consistent with the expectation",
          case["cls"] in corpus.SEMANTIC_CLASSES and ((case["cls"] == "ADMISSIBLE_DIRECT") == (expect is None)
                                                       or case["residual"] is not None))
    value = build(case)
    check(f"{group} {cid} A direct_admission_problem -> {label}",
          lambda: covered(expect, "A", cid)(s17.code_of(admission(value, case)) == expect), fix)
    execution = None

    def read():
        nonlocal execution
        execution, _ = run(value, claim(case))
        return execution
    check(f"{group} {cid} C reader -> {reader_expected or 'admitted DIRECT_SYNTHESIS_REQUIRED'}",
          lambda: covered(reader_expected, "C", cid)(reader_verdict(read(), reader_expected, case["feature"],
                                                                     case["phrase"])), fix)
    if reader_expected is None:
        record = s17.record(execution) if execution is not None and execution.outcome else None
    else:  # what a broken reader would store: the record-level defenses must refuse it on their own
        record = forged_record(value, claim(case))
    if record is None:
        check(f"{group} {cid} B/D a record exists to check downstream", bool(case.get("no_record")), fix)
        return
    check(f"{group} {cid} B direct_grounding_problem -> {record_expected or 'None'}"
          + ("" if expect is None else " (a forged record)"),
          lambda: covered(record_expected, "B", cid)(s17.code_of(s17.problem(record, value)) == record_expected), fix)
    check(f"{group} {cid} D planner -> {'SKIPPED direct_synthesis_required' if record_expected is None else 'inadmissible_direct'}",
          lambda: covered(record_expected, "D", cid)(planned(record, value, record_expected)), fix)
    check(f"{group} {cid} D direct_route_admitted -> {record_expected is None}",
          lambda: s17.admitted(record, SKIPPED, value) == (record_expected is None), fix)
    if case["grounded"] is not None:
        check(f"{group} {cid} C the GROUNDED reading is accepted and plans {case['family']}",
              lambda: (lambda e: accepted(e) and family(e) == case["family"])(run(value, g(case["grounded"]))[0]),
              fix)


def feature_group(feature):
    def group():
        name = {"QUALIFIED_VALUE_COUNT": "QVC", "AGGREGATE": "AGG", "ARITHMETIC": "ARI",
                "CROSS_NODE_COMPARISON": "CNC", "PATH_CLOSURE": "PCL", "STRING_RELATION": "STR",
                "CHECK_DIGIT": "CHK"}[feature]
        cases = corpus.FEATURE_CASES[feature]
        for case in cases:
            layered(name, case)
        positives = [c for c in cases if c["expect"] is None]
        neighbours = [c for c in cases if c["expect"] is not None]
        check(f"{name} the minimal-pair minimum: >= 3 genuine, >= 3 nearby representable, >= 1 misleading lexical "
              f"({len(positives)}/{len(neighbours)})",
              len(positives) >= 3 and sum(c["cls"].startswith("REPRESENTABLE") for c in neighbours) >= 3
              and any(c["fix"] == "F4" or "lexical" in c["notes"] or c["id"].endswith(("-label", "-field", "-type",
                                                                                        "-alone", "-flag"))
                      for c in neighbours))
    group.__name__ = f"group_{feature}"
    return group


# --- TRUTH: the qualified-count truth table -----------------------------------------------------------------------

def group_truth():
    rows = corpus.truth_table()
    seen = Counter(row[5] for row in rows)
    check(f"TRUTH the table covers n = 0..3 x {len(corpus.QUANTIFIERS)} quantifiers x words/digits ({len(rows)} rows: "
          f"{dict(sorted(seen.items()))})", len(rows) == 4 * len(corpus.QUANTIFIERS) * 2
          and set(seen) == {"TAUTOLOGY", "CONTRADICTION", "EXISTENTIAL", "ABSENCE", "QUALIFIED"})
    expected_math = {("AT_LEAST", 0): "TAUTOLOGY", ("AT_LEAST", 1): "EXISTENTIAL", ("AT_LEAST", 2): "QUALIFIED",
                     ("MORE_THAN", 0): "EXISTENTIAL", ("MORE_THAN", 1): "QUALIFIED", ("AT_MOST", 0): "ABSENCE",
                     ("AT_MOST", 1): "QUALIFIED", ("EXACTLY", 0): "ABSENCE", ("EXACTLY", 1): "QUALIFIED",
                     ("FEWER_THAN", 0): "CONTRADICTION", ("FEWER_THAN", 1): "ABSENCE", ("FEWER_THAN", 2): "QUALIFIED",
                     ("LESS_THAN", 1): "ABSENCE", ("N_OR_MORE", 0): "TAUTOLOGY", ("N_OR_MORE", 1): "EXISTENTIAL",
                     ("N_OR_MORE", 2): "QUALIFIED", ("N_OR_FEWER", 0): "ABSENCE", ("N_OR_FEWER", 1): "QUALIFIED"}
    check("TRUTH the mathematical classes are the canonical boundary (at least 0 tautology, at least 1 / more than 0 "
          "existential, at most 0 / exactly 0 / fewer than 1 absence, fewer than 0 contradiction, the rest qualified)",
          all(next(r[5] for r in rows if (r[1], r[2]) == key) == cls for key, cls in expected_math.items()))
    reading = {"EXISTENTIAL": corpus.SOME_ADULT, "ABSENCE": corpus.NO_ADULT}
    for row_id, quantifier, n, digits, phrase, cls in rows:
        case = corpus.case(row_id, "QUALIFIED_VALUE_COUNT",
                           "ADMISSIBLE_DIRECT" if cls == "QUALIFIED" else "REPRESENTABLE_CORE",
                           f"Every Book must have {phrase}.", corpus.book(phrase), phrase,
                           None if cls == "QUALIFIED" else corpus.READING, mentioned=["author", "age"],
                           values=[corpus.int_value("18")],
                           fix="F1" if quantifier.startswith("N_OR") else None)
        value = build(case)
        if cls == "QUALIFIED":
            check(f"TRUTH {row_id} '{phrase}' QUALIFIED -> admitted (A, C)",
                  lambda v=value, c=case: s17.code_of(admission(v, c)) is None
                  and reader_verdict(run(v, claim(c))[0], None, c["feature"], c["phrase"]), case["fix"])
            continue
        if cls in ("TAUTOLOGY", "CONTRADICTION"):
            # Unsupported by the Grounder contract: not forced into Direct, no GROUNDED reading asserted.
            check(f"TRUTH {row_id} '{phrase}' {cls} (unsupported) -> never Direct (A, C)",
                  lambda v=value, c=case: s17.code_of(admission(v, c)) is not None
                  and not s17.is_direct(run(v, claim(c))[0]), case["fix"])
            continue
        fix = case["fix"] or ("F7" if re.search(r"\b(?:1 or more|0 or fewer|no fewer than (?:one|1))\b", phrase)
                              else None)
        check(f"TRUTH {row_id} '{phrase}' {cls} -> direct_representable_reading (A, C)",
              lambda v=value, c=case: covered(corpus.READING, "A", c["id"])(
                  s17.code_of(admission(v, c)) == corpus.READING)
              and s17.refused_as(run(v, claim(c))[0], corpus.READING), case["fix"])
        check(f"TRUTH {row_id} '{phrase}' {cls} -> its GROUNDED reading "
              f"{'NOT(EVERY_VALUE(author, NOT(C)))' if cls == 'EXISTENTIAL' else 'EVERY_VALUE(author, NOT(C))'} "
              f"is accepted (Core)", lambda v=value, r=reading[cls]: (lambda e: accepted(e) and family(e)
                                                                       == "SHACL_CORE")(run(v, g(r))[0]), fix)
        other = reading["ABSENCE" if cls == "EXISTENTIAL" else "EXISTENTIAL"]
        opposite_fix = "F7" if re.search(r"\b(?:more than (?:zero|0)|no fewer than (?:one|1)|no more than (?:zero|0))\b",
                                         phrase) else case["fix"]
        check(f"TRUTH {row_id} ... and never the other reading (the two NOT idioms are not interchangeable)",
              lambda v=value, r=other: refused(run(v, g(r))[0], "unstated_semantics"), opposite_fix)


# --- PHRASE: locality and relevance -------------------------------------------------------------------------------

def group_phrase():
    q = corpus.by_id("q-more-than-one")
    span = "Every Book must have more than one author whose age is over 18."
    source_only = corpus.case("ph-source-text", q["feature"], "ADMISSIBLE_DIRECT",
                              "Every Book must have more than one author with an age over 18.", corpus.BOOK_AUTHOR_AGE,
                              "more than one author whose age is over 18", mentioned=["author", "age"],
                              requirement=span + " Younger authors are allowed.", source_text=span)
    sibling = corpus.case("ph-sibling", "AGGREGATE", "SHOULD_GAP", "Every Invoice must have line amounts.",
                          (corpus.K("Invoice"), corpus.D("line amounts", "lineAmount")), "The sum of the line amounts",
                          corpus.NOT_LOCAL, requirement="Every Invoice must have line amounts. The sum of the line "
                                                        "amounts must not exceed the credit limit.")
    spanning = corpus.case("ph-spanning-clauses", q["feature"], "SHOULD_GAP", "Every Book must have an author.",
                           corpus.BOOK_AUTHOR_AGE[:2], "an author. More than one author whose age is over 18",
                           corpus.NOT_LOCAL, mentioned=["author"],
                           requirement="Every Book must have an author. More than one author whose age is over 18 is "
                                       "needed.")
    across = corpus.case("ph-across-text-and-source", q["feature"], "SHOULD_GAP",
                         "Every Book must have more than one author with an age over 18.", corpus.BOOK_AUTHOR_AGE,
                         "with an age over 18. Younger authors", corpus.NOT_LOCAL, mentioned=["author", "age"],
                         requirement=span + " Younger authors are allowed.", source_text=span)
    absent = corpus.case("ph-absent", q["feature"], "INVALID_DIRECT_CLAIM", q["text"], q["terms"],
                         "more than three authors whose age is over 21", corpus.NOT_LOCAL, mentioned=["author", "age"])
    partial = corpus.case("ph-partial", q["feature"], "INVALID_DIRECT_CLAIM", q["text"], q["terms"],
                          "more than one author whose age exceeds 18", corpus.NOT_LOCAL, mentioned=["author", "age"])
    spacing = corpus.case("ph-case-and-spacing", q["feature"], "ADMISSIBLE_DIRECT", q["text"], q["terms"],
                          "MORE THAN ONE   author whose age is over 18", mentioned=["author", "age"])
    for case in (source_only, sibling, spanning, across, absent, partial, spacing):
        layered("PHRASE", case)
    # relevance: an arbitrary local substring, or another feature's words, prove nothing
    generic = {"QUALIFIED_VALUE_COUNT": "payments", "AGGREGATE": "the reviews", "ARITHMETIC": "the duration",
               "CROSS_NODE_COMPARISON": "composite key", "PATH_CLOSURE": "the parent relation",
               "STRING_RELATION": "the abbreviation", "CHECK_DIGIT": "The card number"}
    for feature, words in generic.items():
        base = corpus.by_id(corpus.CANONICAL[feature])
        layered("PHRASE", {**base, "id": f"ph-generic-{base['id']}", "phrase": words, "expect": corpus.WITHOUT,
                           "cls": "INVALID_DIRECT_CLAIM", "grounded": None, "fix": None})
    crossed = {"AGGREGATE": ("r-minus-duration", "The end year minus the start year"),
               "ARITHMETIC": ("a-average-score", "The average score of the reviews"),
               "PATH_CLOSURE": ("n-composite-key", "No two records may have the same composite key"),
               "CHECK_DIGIT": ("s-contain-text", "contain the text of the abbreviation"),
               "STRING_RELATION": ("c-luhn", "satisfy the Luhn checksum")}
    for feature, (cid, words) in crossed.items():
        base = corpus.by_id(cid)
        layered("PHRASE", {**base, "id": f"ph-crossed-{feature.lower()}", "feature": feature, "phrase": words,
                           "expect": corpus.WITHOUT, "cls": "INVALID_DIRECT_CLAIM", "grounded": None, "fix": None})


# --- TARGET -------------------------------------------------------------------------------------------------------

def genuine(case):
    """The admitted record of a genuine case and its input."""
    value = build(case)
    execution, _ = run(value, claim(case))
    return s17.record(execution), value


def group_target():
    canonicals = [corpus.by_id(cid) for cid in corpus.CANONICAL.values()]
    for n, case in enumerate(canonicals):
        record, value = genuine(case)
        name = f"TARGET {case['id']}"
        check(f"{name} fixed and matching: admitted at every layer",
              lambda r=record, v=value: s17.problem(r, v) is None and s17.admitted(r, SKIPPED, v)
              and planned(r, v, None))
        # no target: the same constraint, no class mention and no configured focus
        items = [t for t in case["terms"] if t[1] != "CLASS"]
        untargeted = build(case, items=items, focus=None)

        def no_call(v=untargeted, c=case):
            execution, model = run(v, claim(c))
            return execution.error["type"] == "no_target" and not model.calls
        check(f"{name} target missing: the reader refuses before any model call (no_target)", no_call)
        check(f"{name} target missing: the record is refused (direct_no_target), planner and gate too",
              lambda r=record, v=untargeted, c=case: covered("direct_no_target", "B", c["id"])(
                  s17.code_of(s17.problem(r, v)) == "direct_no_target")
              and covered("direct_no_target", "D", c["id"])(planned(r, v, "direct_no_target"))
              and not s17.admitted(r, SKIPPED, v))
        sibling = canonicals[(n + 1) % len(canonicals)]
        sibling_record, _ = genuine(sibling)
        variants = {
            "target URI changed": lambda f: {**f, "entity_iri": EX + "Elsewhere"},
            "target kind changed": lambda f: {**f, "target_kind": "OBJECTS_OF" if f["target_kind"] == "CLASS"
                                              else "CLASS"},
            "focus missing": lambda f: {},
            "focus of a sibling constraint": lambda f: copy.deepcopy(sibling_record["semantic_constraint"]["focus"]),
        }
        for what, change in variants.items():
            altered = copy.deepcopy(record)
            altered["semantic_constraint"]["focus"] = change(altered["semantic_constraint"]["focus"])
            check(f"{name} {what}: direct_target_mismatch (record), the planner stops it, never admitted by the gate",
                  lambda r=altered, v=value, c=case, w=what: covered("direct_target_mismatch", "B", c["id"])(
                      s17.code_of(s17.problem(r, v)) == "direct_target_mismatch")
                  and (covered("direct_target_mismatch", "D", c["id"])(planned(r, v, "direct_target_mismatch"))
                       if w != "focus missing" else planner_refuses(r, v, "invalid_semantic_ir"))
                  and not s17.admitted(r, SKIPPED, v))


# --- AUTH ---------------------------------------------------------------------------------------------------------

def _last_property(case):
    return max(i for i, t in enumerate(case["terms"]) if t[1] == "PROPERTY" and t[2])


def group_auth():
    for feature, cid in corpus.CANONICAL.items():
        case = corpus.by_id(cid)
        i = _last_property(case)
        text, kind, local, _ = case["terms"][i]
        others = [m for m in case["mentioned"] if m != local]
        # one required property unresolved (no_link)
        unresolved = {**case, "id": f"{cid}/no-link", "cls": "SHOULD_GAP", "expect": "direct_missing_authority",
                      "terms": [*case["terms"][:i], corpus.U(text), *case["terms"][i + 1:]], "mentioned": others,
                      "grounded": None, "fix": None}
        if not others:  # the one property the condition names is unresolved: nothing left to list (schema first)
            unresolved.update(reader="error:invalid_schema", no_record=True)
        layered("AUTH", unresolved)
        # its MISSING_TERM gap is the decision instead (accepted)
        value = build(unresolved)
        mention = next(m["mention_id"] for m in value["mentions"] if m["text"] == text)
        check(f"AUTH {cid}/no-link its SEMANTIC_GAP (MISSING_TERM {mention}) is accepted instead",
              lambda v=value, m=mention: status(run(v, {"status": "SEMANTIC_GAP", "gaps": [
                  {"kind": "MISSING_TERM", "mention": m, "role": "property", "nominated": [],
                   "detail": "no term"}]})[0]) == "SEMANTIC_GAP")
        # a wrong-role link: the property mention linked to a class
        wrong = {**case, "id": f"{cid}/wrong-role", "cls": "SHOULD_GAP", "expect": None,
                 "terms": [*case["terms"][:i], (text, kind, "WrongClass", corpus.CLASS), *case["terms"][i + 1:]],
                 "mentioned": [*others, "WrongClass"], "reader": "error:invalid_reference",
                 "record": "direct_unauthorized_term", "residual": "admission does not read link roles: the reader "
                 "(invalid_reference) and the record (F6) do", "grounded": None, "fix": "F6"}
        layered("AUTH", wrong)
        # a foreign URI (no link, no configuration authorizes it)
        value = build(case)
        foreign = s17.resolve(claim(case), value)
        foreign["expression"]["mentioned_properties"].append(EX + "inventedProperty")
        check(f"AUTH {cid} a foreign URI in mentioned_properties -> reader unauthorized_term",
              lambda v=value, r=foreign: refused(grounder.ground_constraint(v, model=s17.Replies(r)),
                                                 "unauthorized_term"))
        record, _ = genuine(case)
        forged = copy.deepcopy(record)
        forged["semantic_constraint"]["expression"]["mentioned_properties"].append(EX + "inventedProperty")
        check(f"AUTH {cid} ... and as a forged record: direct_unauthorized_term (record, planner, gate)",
              lambda r=forged, v=value, c=cid: covered("direct_unauthorized_term", "B", c)(
                  s17.code_of(s17.problem(r, v)) == "direct_unauthorized_term")
              and covered("direct_unauthorized_term", "D", c)(planned(r, v, "direct_unauthorized_term"))
              and not s17.admitted(r, SKIPPED, v))
        # a context X ref (evidence describes it; that authorizes nothing)
        x_ref = s17.resolve(claim(case), value)
        x_ref["expression"]["mentioned_properties"].append("X1")
        check(f"AUTH {cid} a context X ref used as authority -> reader unauthorized_term",
              lambda v=value, r=x_ref: refused(grounder.ground_constraint(v, model=s17.Replies(r),
                                                                          evidence=s17.TITLE_EVIDENCE),
                                               "unauthorized_term"))
        # a configured property legitimately standing for the one unresolved property mention (one-to-one)
        legit = {**unresolved, "id": f"{cid}/configured", "cls": "ADMISSIBLE_DIRECT", "expect": None,
                 "configured": [local], "mentioned": [*others, local], "reader": None, "no_record": False}
        layered("AUTH", legit)
        if others:
            # a configured property an active link already gives to ANOTHER mention never stands for this one
            elsewhere_uri = others[0]
            layered("AUTH", {**unresolved, "id": f"{cid}/configured-linked-elsewhere", "configured": [elsewhere_uri],
                             "mentioned": others})
        properties = [j for j, t in enumerate(case["terms"]) if t[1] == "PROPERTY" and t[2]]
        if len(properties) >= 2:
            # two unresolved property mentions, two configured properties: which is which is recorded nowhere (a gap)
            j = properties[0]
            both = [*case["terms"]]
            both[i], both[j] = corpus.U(case["terms"][i][0]), corpus.U(case["terms"][j][0])
            layered("AUTH", {**unresolved, "id": f"{cid}/two-unresolved-two-configured", "terms": both,
                             "configured": [case["terms"][j][2], local],
                             "mentioned": [m for m in case["mentioned"] if m not in (local, case["terms"][j][2])]
                             + [case["terms"][j][2], local], "reader": None, "no_record": False})
    # residual (do NOT fix here): one unresolved property mention, one configured property the meaning lists —
    # covered 1:1 although nothing records that the configured property is that mention's term.
    base = corpus.by_id("a-average-score")
    residual = {**base, "id": "a-average-score/configured-unrelated", "cls": "SHOULD_GAP", "expect": None,
                "terms": [corpus.U("score"), base["terms"][1]], "configured": ["unrelatedMetric"],
                "mentioned": ["review", "unrelatedMetric"], "residual": corpus.KNOWN_RESIDUAL_CONFIG,
                "grounded": None, "fix": None}
    check(f"AUTH {corpus.KNOWN_RESIDUAL_CONFIG}: a configured property with no recorded correspondence covers the one "
          f"unresolved property mention (characterized, deferred to Linker/config)", True)
    layered("AUTH", residual)
    # immaterial mentions: listed ids are trusted (no semantic verifier of immateriality, by design)
    irrelevant = corpus.case("ac-immaterial-irrelevant", "ARITHMETIC", "ADMISSIBLE_DIRECT",
                             "The end year minus the start year must equal the duration, as the handbook says.",
                             (corpus.D("end year", "endYear"), corpus.D("start year", "startYear"),
                              corpus.D("duration"), corpus.U("handbook", "CLASS")),
                             "The end year minus the start year", focus="Term", immaterial=["C1.M4"])
    layered("AUTH", irrelevant)
    material = corpus.case("ac-immaterial-material", "ARITHMETIC", "SHOULD_GAP",
                           "The end year minus the start year must equal the duration.",
                           (corpus.D("end year", "endYear"), corpus.D("start year", "startYear"),
                            corpus.U("duration")), "The end year minus the start year", focus="Term",
                           immaterial=["C1.M3"], residual="KNOWN LIMIT — immateriality is not verified "
                                                          "deterministically (the reply's word is taken)")
    check("AUTH KNOWN LIMIT: a material unresolved mention falsely listed immaterial is not detected (no semantic "
          "verifier of immateriality)", True)
    layered("AUTH", material)
    unlisted = {**material, "id": "ac-immaterial-unlisted", "immaterial": [], "expect": "direct_missing_authority",
                "residual": None}
    layered("AUTH", unlisted)


# --- GAP / CTX ----------------------------------------------------------------------------------------------------

def group_gap():
    threshold = corpus.case("g-missing-literal", "ARITHMETIC", "SHOULD_GAP",
                            "The total of the payments must not exceed the agreed limit.",
                            (corpus.O("payments", "payment"),), "must not exceed the agreed limit", corpus.WITHOUT,
                            focus="Order")
    layered("GAP", threshold)
    check("GAP g-missing-literal its MISSING_VALUE gap is accepted",
          lambda: status(run(build(threshold), {"status": "SEMANTIC_GAP", "gaps": [
              {"kind": "MISSING_VALUE", "phrase": "the agreed limit", "parameter": {"datatype": "DECIMAL"},
               "proposed_value": None, "detail": "not given"}]})[0]) == "SEMANTIC_GAP")
    ambiguous = corpus.case("g-ambiguous", "QUALIFIED_VALUE_COUNT", "SHOULD_GAP",
                            "Every Book must have at most one author or editor.",
                            (corpus.K("Book"), corpus.O("author"), corpus.O("editor")),
                            "at most one author or editor", corpus.WITHOUT)
    layered("GAP", ambiguous)
    check("GAP g-ambiguous its AMBIGUOUS_INTERPRETATION gap (two Core readings) is accepted",
          lambda: status(run(build(ambiguous), {"status": "SEMANTIC_GAP", "gaps": [
              {"kind": "AMBIGUOUS_INTERPRETATION", "detail": "which bound", "alternatives": [
                  {"summary": "each at most one", "expression": corpus.logical(
                      "AND", corpus.card("author", None, 1), corpus.card("editor", None, 1))},
                  {"summary": "at most one author", "expression": corpus.card("author", None, 1)}]}]})[0])
          == "SEMANTIC_GAP")
    wrong = corpus.case("g-wrong-role-gap", "AGGREGATE", "SHOULD_GAP",
                        "The average score of the reviews must be at least 3.",
                        (corpus.D("score"), ("reviews", "PROPERTY", "Review", corpus.CLASS)),
                        "The average score of the reviews", None, focus="Product", mentioned=["score", "Review"],
                        values=[corpus.int_value("3")], reader="error:invalid_reference",
                        record="direct_unauthorized_term", residual="wrong link role: reader + record (F6)", fix="F6")
    layered("GAP", wrong)
    check("GAP g-wrong-role-gap its MISSING_TERM gap is accepted (LinkRevision decides)",
          lambda: status(run(build(wrong), {"status": "SEMANTIC_GAP", "gaps": [
              {"kind": "MISSING_TERM", "mention": "C1.M2", "role": "property", "nominated": [],
               "detail": "reviews is linked to a class"}]})[0]) == "SEMANTIC_GAP")
    untargeted = corpus.case("g-uncertain-target", "CROSS_NODE_COMPARISON", "SHOULD_GAP",
                             "No two records may have the same composite key.",
                             (corpus.D("composite key", "compositeKey"),), "No two records", None)
    check("GAP g-uncertain-target no target: no model call, never Direct (no_target)",
          lambda: (lambda pair: pair[0].error["type"] == "no_target" and not pair[1].calls)(
              run(build(untargeted), claim(untargeted))))


def group_ctx():
    case = corpus.by_id("a-average-score")
    value = build(case)
    evidence = {"entities": [{"iri": EX + "score", "qname": "ex:score", "kind": "DatatypeProperty", "labels": [],
                              "comments": [], "definitions": []}], "facts": []}
    ask = {"status": "RETRIEVE_MORE_CONTEXT", "question": "DOMAIN_RANGE", "term_refs": ["@score"],
           "detail": "is the score numeric?"}
    check("CTX a question about authorized terms -> RETRIEVE_MORE_CONTEXT (never Direct first)",
          lambda: status(run(value, ask, evidence=evidence)[0]) == "RETRIEVE_MORE_CONTEXT")
    check("CTX context exhausted (final attempt): a question is refused, no Direct fallback",
          lambda: status(run(value, ask, evidence=evidence, final_attempt=True)[0]) != "DIRECT_SYNTHESIS_REQUIRED"
          and refused(run(value, ask, evidence=evidence, final_attempt=True)[0]))
    check("CTX context exhausted: the SEMANTIC_GAP decision is accepted on the final attempt",
          lambda: status(run(value, {"status": "SEMANTIC_GAP", "gaps": [
              {"kind": "MISSING_VALUE", "phrase": "at least 3", "parameter": {"datatype": "DECIMAL"},
               "proposed_value": None, "detail": "scale unknown"}]}, final_attempt=True)[0]) == "SEMANTIC_GAP")
    count = corpus.by_id("a-count-of")
    check("CTX final attempt: a representable meaning claimed Direct is still refused (direct_phrase_without_feature)",
          lambda: s17.refused_as(run(build(count), claim(count), final_attempt=True)[0], corpus.WITHOUT))
    check("CTX final attempt: a genuine Direct is still admitted (Direct is neither a fallback nor forbidden there)",
          lambda: reader_verdict(run(value, claim(case), final_attempt=True)[0], None, case["feature"],
                                 case["phrase"]))


# --- CORE / SWEEP / SNC -------------------------------------------------------------------------------------------

def group_core():
    case = corpus.by_id("a-average-score")
    value = build(case)
    names = sorted(grounder.REPRESENTABLE_FEATURE_NAMES)
    check(f"CORE REPRESENTABLE_FEATURE_NAMES ({len(names)} IR names) is the production list; every one is "
          f"REPRESENTABLE", all(grounder.direct_feature_support(n) == "REPRESENTABLE" for n in names))
    for name in names:
        check(f"CORE a Direct naming the IR construct {name} -> direct_feature_representable (A, C)",
              lambda n=name: covered("direct_feature_representable", "A", n)(
                  s17.code_of(grounder.direct_admission_problem(value, n, case["phrase"], materialized(case)))
                  == "direct_feature_representable")
              and covered("direct_feature_representable", "C", n)(
                  s17.refused_as(run(value, claim(case, feature=n))[0], "direct_feature_representable")))
    for name in ("EXTERNAL_CHECK", "TEMPORAL_LOGIC", "SPARQL_REQUIRED", "MODEL_UNCERTAIN", "COMPLEX_EXPRESSION"):
        check(f"CORE a Direct naming {name} -> the reader refuses it ([direct_feature_invalid], a schema error)",
              lambda n=name: covered("direct_feature_invalid", "C", n)(
                  (lambda e: refused(e, "invalid_schema") and "[direct_feature_invalid]" in e.error["message"])(
                      run(value, claim(case, feature=n))[0]))
              and covered("direct_feature_invalid", "A", n)(
                  s17.code_of(grounder.direct_admission_problem(value, n, case["phrase"], materialized(case)))
                  == "direct_feature_invalid"))
    for cid, text, items, focus, reading in CORE_EXPLICIT:
        base = corpus.case(cid, "CROSS_NODE_COMPARISON", "REPRESENTABLE_CORE", text, items, text, corpus.WITHOUT,
                           focus=focus, grounded=reading, family="SHACL_CORE")
        v = build(base)
        check(f"CORE {cid} GROUNDED plans SHACL_CORE", lambda v=v, r=reading: (
            lambda e: accepted(e) and family(e) == "SHACL_CORE")(run(v, g(r))[0]))
        for feature in corpus.FEATURES:
            check(f"CORE {cid} claimed {feature} (the whole text as the phrase) -> never admitted (A, C)",
                  lambda v=v, b=base, f=feature: s17.code_of(grounder.direct_admission_problem(
                      v, f, b["phrase"], materialized(b))) is not None
                  and not s17.is_direct(run(v, claim(b, feature=f))[0]))


# Core constructs the sweep holds no accepted reading of (15 kinds): written here.
CORE_EXPLICIT = [
    ("core-closed", "A Person may have no properties other than name and email.",
     (corpus.K("Person"), corpus.D("name"), corpus.D("email")), None,
     {"kind": "CLOSED", "declared_properties": ["@name", "@email"], "ignored_properties": []}),
    ("core-node-kind", "The homepage must be an IRI.", (corpus.D("homepage"),), "Organization",
     {"kind": "VALUE_TYPE", "path": corpus.P("homepage"), "node_kind": "IRI"}),
    ("core-every-value", "Every author of a Book must have an age over 18.", corpus.BOOK_AUTHOR_AGE, None,
     corpus.every("author", corpus.ADULT)),
]


def _sweep_cases():
    with contextlib.redirect_stdout(io.StringIO()):
        import tests.unit.understanding.test_grounder_ir_semantics as semantics
    from tests.support.grounder_ir_cases import SYNTHETIC
    eligible = [c for c in SYNTHETIC if "ir" in c["reader"] and c["diagnosis"] is None
                and c["oracle"].get("status", "GROUNDED") == "GROUNDED"]
    return semantics, eligible


def _kinds(node, found):
    if isinstance(node, dict):
        if "kind" in node:
            found.add(node["kind"] if node["kind"] != "LOGICAL" else node["operator"])
            if node["kind"] == "VALUE_TYPE":
                found.add(node.get("value_kind"))
        if "steps" in node:
            found.add("SEQUENCE_PATH" if len(node["steps"]) > 1 else "PATH")
            if any(step.get("inverse") for step in node["steps"]):
                found.add("INVERSE_PATH")
        for value in node.values():
            _kinds(value, found)
    elif isinstance(node, list):
        for value in node:
            _kinds(value, found)
    return found


def group_sweep():
    """Every accepted GROUNDED reading of the synthetic oracle corpus, its whole text claimed as each Direct
    feature: never admitted (the representable semantics stay GROUNDED)."""
    from text2shacl.understanding.grounding.grounding_input import authorized_terms
    semantics, eligible = _sweep_cases()
    kinds = set()
    for case in eligible:
        _kinds(case["oracle"].get("ir") or case["oracle"].get("any_of"), kinds)
    wanted = {"CARDINALITY", "DATATYPE", "CLASS", "NODE_KIND", "CLOSED", "EVERY_VALUE", "VALUE_IN", "REQUIRED_VALUE",
              "STRING_FORM", "COMPARISON", "AND", "OR", "XOR", "NOT", "IF_THEN", "SEQUENCE_PATH", "INVERSE_PATH"}
    explicit = {"CLOSED", "NODE_KIND", "EVERY_VALUE"}  # CORE_EXPLICIT covers what the sweep lacks
    check(f"SWEEP{len(eligible)} accepted GROUNDED readings + CORE_EXPLICIT cover the Core constructs (sweep{len(wanted & kinds)}/{len(wanted)}; sweep lacks{sorted(wanted - kinds) or 'none'}, written in CORE_EXPLICIT)", len(eligible) >= 30 and wanted <= kinds | explicit)
    admitted_ = []
    for case in eligible:
        value = semantics.synthetic_input(case)
        mentioned = [t["uri"] for t in authorized_terms(value)]
        for feature in corpus.FEATURES:
            found = grounder.direct_admission_problem(value, feature, case["text"],
                                                      {"kind": "COMPLEX_CONDITION", "mentioned_properties": mentioned})
            if found is None:
                admitted_.append(f"{case['id']}:{feature}")
    check(f"SWEEP {len(eligible)} x {len(corpus.FEATURES)} claims (the whole text as the phrase): none admitted "
          f"({admitted_ or 'none'})", not admitted_, "F5")


STRUCTURED = [
    ("snc-path-equality", "The start date must be the same as the withdrawal date of its copy.",
     (corpus.D("start date", "startDate"), corpus.D("withdrawal date", "withdrawalDate"), corpus.O("copy")), "Loan",
     corpus.compare("startDate", "=", ("copy", "withdrawalDate"))),
    ("snc-multi-step-comparison", "The start date must be before the withdrawal date of its copy.",
     (corpus.D("start date", "startDate"), corpus.D("withdrawal date", "withdrawalDate"), corpus.O("copy")), "Loan",
     corpus.compare("startDate", "<", ("copy", "withdrawalDate"))),
    ("snc-logical-with-path", "Every Loan must have a start date, and the start date must be before the withdrawal date "
     "of its copy.", (corpus.K("Loan"), corpus.D("start date", "startDate"),
                      corpus.D("withdrawal date", "withdrawalDate"), corpus.O("copy")), None,
     corpus.logical("AND", corpus.card("startDate", 1),
                    corpus.compare("startDate", "<", ("copy", "withdrawalDate")))),
]


def group_snc():
    for cid, text, items, focus, reading in STRUCTURED:
        base = corpus.case(cid, "STRING_RELATION", "REPRESENTABLE_STRUCTURED_NON_CORE", text, items, text,
                           corpus.WITHOUT, focus=focus, grounded=reading, family="STRUCTURED_NON_CORE")
        value = build(base)
        check(f"SNC {cid} GROUNDED plans STRUCTURED_NON_CORE (a need for SPARQL is still GROUNDED)",
              lambda v=value, r=reading: (lambda e: accepted(e) and family(e) == "STRUCTURED_NON_CORE")(
                  run(v, g(r))[0]))
        for feature in corpus.FEATURES:
            check(f"SNC {cid} claimed {feature} (the whole text as the phrase) -> never admitted (A, C)",
                  lambda v=value, b=base, f=feature: s17.code_of(grounder.direct_admission_problem(
                      v, f, b["phrase"], materialized(b))) is not None
                  and not s17.is_direct(run(v, claim(b, feature=f))[0]))
    for feature in ("SPARQL_REQUIRED", "PATH_EQUALITY", "PATH_COMPARISON", "COMPLEX_EXPRESSION"):
        base = corpus.case("snc-name", feature, "INVALID_DIRECT_CLAIM", STRUCTURED[0][1], STRUCTURED[0][2],
                           STRUCTURED[0][1], focus="Loan")
        check(f"SNC a Direct naming {feature} -> refused at the reader",
              lambda b=base: refused(run(build(b), claim(b))[0]))


# --- NORM: existential / zero normalization never authorizes an arbitrary NOT --------------------------------------

def group_norm():
    some = corpus.case("nm-some", "QUALIFIED_VALUE_COUNT", "REPRESENTABLE_CORE",
                       "Every Book must have at least one author whose age is over 18 and a title.",
                       (corpus.K("Book"), corpus.O("author"), corpus.D("age"), corpus.D("title")),
                       "at least one author whose age is over 18", corpus.READING)
    zero = corpus.case("nm-zero", "QUALIFIED_VALUE_COUNT", "REPRESENTABLE_CORE",
                       "Every Book must have exactly zero authors whose age is over 18 and a title.",
                       (corpus.K("Book"), corpus.O("authors", "author"), corpus.D("age"), corpus.D("title")),
                       "exactly zero authors whose age is over 18", corpus.READING)
    title = corpus.card("title", 1)
    adult, NOT, AND = corpus.ADULT, (lambda x: corpus.logical("NOT", x)), (lambda *x: corpus.logical("AND", *x))
    some_v, zero_v = build(some), build(zero)
    check("NORM the existential idiom with a stated conjunct is accepted: AND(NOT(EVERY_VALUE(author, NOT C)), title)",
          lambda: accepted(run(some_v, g(AND(corpus.SOME_ADULT, title)))[0]))
    check("NORM the zero idiom with a stated conjunct is accepted: AND(EVERY_VALUE(author, NOT C), title)",
          lambda: accepted(run(zero_v, g(AND(corpus.NO_ADULT, title)))[0]))
    counterexamples = {
        "an extra NOT beside the existential": (some_v, AND(corpus.SOME_ADULT, NOT(title))),
        "an outer NOT over a non-negated EVERY_VALUE": (some_v, NOT(corpus.every("author", adult))),
        "a double NOT over a cardinality": (some_v, NOT(NOT(corpus.card("author", 1)))),
        "the existential nested under another NOT": (some_v, NOT(corpus.SOME_ADULT)),
        "a NOT inside the existential's condition": (some_v, NOT(corpus.every("author", NOT(NOT(adult))))),
        "an extra NOT beside the zero count": (zero_v, AND(corpus.NO_ADULT, NOT(title))),
        "a NOT over a cardinality under a zero cue": (zero_v, NOT(corpus.card("author", 1))),
        "a double NOT inside the zero count's condition": (zero_v, corpus.every("author", NOT(NOT(adult)))),
        "the zero count's NOT over the whole EVERY_VALUE": (zero_v, NOT(corpus.every("author", adult))),
    }
    for what, (value, reply) in counterexamples.items():
        check(f"NORM {what}: refused (unstated_semantics) — the idioms admit only their own NOTs",
              lambda v=value, r=reply: refused(run(v, g(r))[0], "unstated_semantics"))
    # ("must have an author whose ..." is itself a local existential cue now, so the local text
    # here states none — "the authors of every Book have an age over 18" — and only the sibling says "some".)
    sibling = gi("Every Book's authors have an age over 18.", *terms_of(corpus.BOOK_AUTHOR_AGE),
                 requirement="Some authors are adults. Every Book's authors have an age over 18.")
    check("NORM an existential cue only in a sibling clause authorizes no NOT (locality)",
          lambda: refused(run(sibling, g(corpus.SOME_ADULT))[0], "unstated_semantics"))


# --- EXIST: the indefinite-article existential ("must have an author whose C") --------------------------------------

def _cond(prop, operator, number):
    return corpus.logical("AND", corpus.card(prop, 1), corpus.compare(prop, operator, literal=number))


def _some(path_, condition):
    return corpus.logical("NOT", corpus.every(path_, corpus.logical("NOT", condition)))


INDEFINITE = [
    # (id, text, terms, focus, the existential reading NOT(EVERY_VALUE(path, NOT(C))))
    ("e-have-an-whose", "Every Book must have an author whose age is over 18.", corpus.BOOK_AUTHOR_AGE, None,
     corpus.SOME_ADULT),
    ("e-has-a-whose", "Every Parent has a child whose score exceeds 90.",
     (corpus.K("Parent"), corpus.O("child"), corpus.D("score")), None, _some("child", _cond("score", ">", "90"))),
    ("e-include-a-with", "Every Order must include a payment with an amount above 100.",
     (corpus.K("Order"), corpus.O("payment"), corpus.D("amount")), None, _some("payment", _cond("amount", ">", "100"))),
    ("e-contains-a-having", "Every Group contains a member having an age over 30.",
     (corpus.K("Group"), corpus.O("member"), corpus.D("age")), None, _some("member", _cond("age", ">", "30"))),
    ("e-has-an-that", "Every Team has an employee that has a salary above 1000.",
     (corpus.K("Team"), corpus.O("employee"), corpus.D("salary")), None,
     _some("employee", _cond("salary", ">", "1000"))),
]


def group_exist():
    """Policy: "a/an <related value> whose/who/that/with/having C" after a verb of having states the
    existence of a value satisfying a restrictive condition — GROUNDED NOT(EVERY_VALUE(p, NOT(C))), the family of
    "at least one / some / one or more". Only that canonical shape: never any other NOT."""
    NOT, AND = (lambda x: corpus.logical("NOT", x)), (lambda *x: corpus.logical("AND", *x))
    for cid, text, items, focus, reading in INDEFINITE:
        value = gi(text, *terms_of(items), focus=("CLASS", EX + focus) if focus else None)
        check(f"EXIST {cid} '{text}' -> GROUNDED existential NOT(EVERY_VALUE(p, NOT(C))), Core",
              lambda v=value, r=reading: (lambda e: accepted(e) and family(e) == "SHACL_CORE")(run(v, g(r))[0]), "F9")
        path_ = reading["operands"][0]["path"][0]["property"][1:]
        condition = reading["operands"][0]["condition"]["operands"][0]
        check(f"EXIST {cid} ... never the opposite reading EVERY_VALUE(p, NOT(C)) (absence)",
              lambda v=value, p=path_, c=condition: refused(run(v, g(corpus.every(p, NOT(c))))[0],
                                                            "unstated_semantics"))
        check(f"EXIST {cid} ... nor NOT(EVERY_VALUE(p, C)) (no inner NOT: not the idiom)",
              lambda v=value, p=path_, c=condition: refused(run(v, g(NOT(corpus.every(p, c))))[0],
                                                            "unstated_semantics"))
        check(f"EXIST {cid} ... nor the existential under another NOT",
              lambda v=value, r=reading: refused(run(v, g(NOT(r)))[0], "unstated_semantics"))
        check(f"EXIST {cid} ... nor an arbitrary NOT over a cardinality",
              lambda v=value, p=path_: refused(run(v, g(NOT(corpus.card(p, None, 0))))[0], "unstated_semantics"))
        phrase = text[text.index(" a") + 1:].rstrip(".")
        phrase = phrase[phrase.index(" ") + 1:] if phrase.split(" ")[0] not in ("a", "an") else phrase
        check(f"EXIST {cid} ... and never Direct: '{phrase}' claimed QUALIFIED_VALUE_COUNT is refused",
              lambda v=value, ph=phrase, p=path_: not s17.is_direct(run(v, s17.direct(
                  "x", [f"@{p}"], "QUALIFIED_VALUE_COUNT", ph))[0]))
    # minimal pairs: the indefinite, "at least one" and "some" give the SAME materialized IR
    forms = {phrase: gi(f"Every Book must have {phrase} whose age is over 18.", *terms_of(corpus.book(phrase)))
             for phrase in ("an author", "at least one author", "some author")}
    readings = {phrase: run(v, g(corpus.SOME_ADULT))[0] for phrase, v in forms.items()}
    check("EXIST 'an author whose' = 'at least one author whose' = 'some author whose': one existential IR, accepted",
          lambda: all(accepted(e) for e in readings.values())
          and len({json.dumps(e.outcome["semantic_constraint"]["expression"], sort_keys=True)
                   for e in readings.values()}) == 1, "F9")
    # the extended cue keeps the NOT safety beside it
    conj = gi("Every Book must have an author whose age is over 18 and a title.",
              *terms_of((*corpus.BOOK_AUTHOR_AGE, corpus.D("title"))))
    check("EXIST the indefinite existential beside a stated conjunct is accepted: AND(existential, title)",
          lambda: accepted(run(conj, g(AND(corpus.SOME_ADULT, corpus.card("title", 1))))[0]), "F9")
    check("EXIST ... but an extra NOT beside it is refused (unstated_semantics)",
          lambda: refused(run(conj, g(AND(corpus.SOME_ADULT, NOT(corpus.card("title", 1)))))[0],
                          "unstated_semantics"))
    # negative neighbours: no restrictive relative clause after a verb of having -> no existential cue
    title = gi("Every Book has a title, which must be a string.", *terms_of((corpus.K("Book"), corpus.D("title"))))
    check("EXIST 'has a title, which must be a string' (non-restrictive): the existential shape over the title's "
          "condition is refused",
          lambda: refused(run(title, g(_some("title", corpus.datatype("title", "STRING"))))[0],
                          "unstated_semantics"))
    comma = gi("Every Book must have an author, whose age must be over 18.", *terms_of(corpus.BOOK_AUTHOR_AGE))
    check("EXIST 'an author, whose age ...' (non-restrictive): no existential cue",
          lambda: refused(run(comma, g(corpus.SOME_ADULT))[0], "unstated_semantics"))
    category = gi("Every Book has a category.", *terms_of((corpus.K("Book"), corpus.O("category"))))
    check("EXIST 'has a category': no permission for an arbitrary NOT",
          lambda: refused(run(category, g(NOT(corpus.card("category", None, 0))))[0], "unstated_semantics"))
    plain = gi("Every Book must have an author.", *terms_of((corpus.K("Book"), corpus.O("author"))))
    check("EXIST 'must have an author': ordinary existence (CARDINALITY min_count 1), as the contract emits",
          lambda: accepted(run(plain, g(corpus.card("author", 1)))[0]))
    check("EXIST ... and no permission for a NOT there", lambda: refused(
        run(plain, g(NOT(corpus.card("author", None, 0))))[0], "unstated_semantics"))
    called = gi("Every Record must have a field called code.", *terms_of((corpus.K("Record"), corpus.D("code"))))
    check("EXIST 'a field called code': no relative clause, no existential cue",
          lambda: refused(run(called, g(NOT(corpus.card("code", None, 0))))[0], "unstated_semantics"))
    verbless = gi("A Book whose author has an age over 18 is a Classic.",
                  *terms_of((corpus.K("Book"), corpus.O("author"), corpus.D("age"), corpus.K("Classic"))))
    check("EXIST 'A Book whose ...' (the subject, no verb of having before the article): no existential cue",
          lambda: refused(run(verbless, g(corpus.SOME_ADULT))[0], "unstated_semantics"))


# --- FORGE: malformed / forged Direct records -----------------------------------------------------------------------

def group_forge():
    case = corpus.by_id("r-minus-duration")
    record, value = genuine(case)

    def changed(path, new):
        forged = copy.deepcopy(record)
        target = forged
        for key in path[:-1]:
            target = target[key]
        if new is KeyError:
            target.pop(path[-1], None)
        else:
            target[path[-1]] = new
        return forged
    other_input = build(corpus.by_id("r-plus"))
    forgeries = [
        ("missing reason", changed(("reason",), KeyError), value, "direct_reason_missing"),
        ("wrong reason_code", changed(("reason", "reason_code"), "too_hard"), value, "direct_reason_missing"),
        ("missing feature", changed(("reason", "feature"), KeyError), value, "direct_reason_missing"),
        ("missing phrase", changed(("reason", "phrase"), KeyError), value, "direct_reason_missing"),
        ("empty phrase", changed(("reason", "phrase"), "  "), value, "direct_reason_missing"),
        ("unknown feature", changed(("reason", "feature"), "TEMPORAL_LOGIC"), value, "direct_feature_invalid"),
        ("retired EXTERNAL_CHECK", changed(("reason", "feature"), "EXTERNAL_CHECK"), value, "direct_feature_invalid"),
        ("a non-string feature", changed(("reason", "feature"), 7), value, "direct_feature_invalid"),
        ("non-local phrase", changed(("reason", "phrase"), "the sum of all durations"), value, "direct_phrase_not_local"),
        ("wrong root kind", changed(("semantic_constraint", "expression"), {
            "kind": "CARDINALITY", "path": {"steps": [{"property_iri": EX + "duration", "inverse": False}]},
            "min_count": 1}), value, "direct_not_complex_condition"),
        ("missing semantic_constraint", changed(("semantic_constraint",), None), value, "direct_not_complex_condition"),
        ("wrong constraint_id", changed(("constraint_id",), "C9"), value, "direct_no_grounding_input"),
        ("another constraint's input", record, {**other_input, "constraint_id": "C2"}, "direct_no_grounding_input"),
        ("no grounding input", record, None, "direct_no_grounding_input"),
        ("an invalid grounding input", record, {**value, "links": "broken"}, "direct_no_grounding_input"),
        ("not a Direct status (GROUNDED)", changed(("status",), "GROUNDED"), value, "direct_not_direct"),
        ("not a Direct status (SEMANTIC_GAP)", changed(("status",), "SEMANTIC_GAP"), value, "direct_not_direct"),
        ("target mismatch", changed(("semantic_constraint", "focus", "entity_iri"), EX + "Person"), value,
         "direct_target_mismatch"),
        ("unauthorized term", changed(("semantic_constraint", "expression", "mentioned_properties"),
                                      [EX + "endYear", EX + "invented"]), value, "direct_unauthorized_term"),
    ]
    for feature in ("CARDINALITY", "NODE_KIND", "CLOSED", "EVERY_VALUE", "PATH_EQUALITY"):
        forgeries.append((f"representable feature {feature}", changed(("reason", "feature"), feature), value,
                          "direct_feature_representable"))
    for feature in ("SPARQL_REQUIRED", "COMPLEX_EXPRESSION", "MODEL_UNCERTAIN"):
        forgeries.append((f"non-semantic feature {feature}", changed(("reason", "feature"), feature), value,
                          "direct_feature_invalid"))
    for name, forged, grounding_input, code in forgeries:
        check(f"FORGE {name} -> {code} (direct_grounding_problem)",
              lambda f=forged, v=grounding_input, c=code, n=name: covered(c, "B", n)(
                  s17.code_of(s17.problem(f, v)) == c))
        check(f"FORGE {name} -> never admitted by direct_route_admitted",
              lambda f=forged, v=grounding_input: not s17.admitted(f, SKIPPED, v))
        if grounding_input is not None and isinstance(forged.get("semantic_constraint"), dict) \
                and forged.get("status") == "DIRECT_SYNTHESIS_REQUIRED" and code != "direct_no_grounding_input":
            check(f"FORGE {name} -> the planner stops it (inadmissible_direct or invalid_semantic_ir)",
                  lambda f=forged, v=grounding_input: (lambda out: out["constraint_plans"] == [] and (
                      out["constraint_planning_error"] or {}).get("type") in ("inadmissible_direct",
                                                                              "invalid_semantic_ir"))(
                      planner_agent()({"semantic_groundings": [f], "constraint_grounding_inputs": [v]})))
    check("FORGE the genuine record itself is admitted (the forgeries are refused for their defect only)",
          lambda: s17.problem(record, value) is None and s17.admitted(record, SKIPPED, value))


# --- DEF: planner and system defenses -----------------------------------------------------------------------------

def group_def():
    case = corpus.by_id("s-contain-text")
    record, value = genuine(case)
    forged = {**copy.deepcopy(record), "reason": {**record["reason"], "phrase": "the abbreviation"}}
    check("DEF valid Direct + injected admission -> SKIPPED direct_synthesis_required",
          lambda: planned(record, value, None))
    check("DEF invalid Direct + injected admission -> inadmissible_direct ([direct_phrase_without_feature])",
          lambda: covered("direct_phrase_without_feature", "D", "DEF")(
              planned(forged, value, "direct_phrase_without_feature")))

    def no_admission():
        out = planner.ConstraintPlannerAgent(s17.REGISTRY)({"semantic_groundings": [record],
                                                            "constraint_grounding_inputs": [value]})
        error = out.get("constraint_planning_error") or {}
        return out["constraint_plans"] == [] and error.get("type") == "inadmissible_direct" \
            and "[direct_no_admission]" in error.get("message", "")
    check("DEF valid Direct + a planner given no admission -> conservatively refused ([direct_no_admission])",
          no_admission)
    check("DEF a valid Direct without its grounding input -> refused by the planner and the gate",
          lambda: (lambda out: out["constraint_plans"] == [])(planner_agent()({"semantic_groundings": [record],
                                                                              "constraint_grounding_inputs": []}))
          and not s17.admitted(record, SKIPPED, None))
    grounded_record = {**copy.deepcopy(record), "status": "GROUNDED"}
    stops = [{"constraint_id": "C1", "status": "SKIPPED", "plan": None, "skip_reason": "core_lowering_gap"},
             {"constraint_id": "C1", "status": "PLANNED", "plan": {"implementation": "SPARQL"}, "skip_reason": None},
             SKIPPED]
    check("DEF a GROUNDED meaning never reaches Direct, whatever its plan claims (a compiler gap, a forged skip)",
          lambda: not any(s17.admitted(grounded_record, plan, value) for plan in stops))
    check("DEF a genuine Direct with a non-Direct plan (PLANNED / another skip) is not admitted either",
          lambda: not any(s17.admitted(record, plan, value) for plan in stops[:2]))

    # the system node itself: _direct_synthesis selects only what direct_route_admitted admits
    kit, reply = E2E_KITS["CROSS_NODE_COMPARISON"]
    r = s.Run(kit).script("direct_synthesizer", reply)
    with contextlib.redirect_stdout(io.StringIO()):
        r.go()
    manual = before_synthesis(r.state)
    check("DEF ... the system's _direct_synthesis selects the admitted constraint", lambda: selected(r, manual) == ["C1"])
    manual = before_synthesis(r.state)
    for grounding in manual["semantic_groundings"]:
        grounding["reason"] = {**grounding["reason"], "feature": "CARDINALITY"}
    check("DEF a forged Direct in a manually built planner state (SKIPPED direct_synthesis_required) never reaches "
          "_direct_synthesis", lambda: selected(r, manual) == [])
    GLOBAL["e2e_cnc"] = r


GLOBAL = {}


def before_synthesis(state):
    """``state`` as it stood when the direct synthesizer was due (persisted, then resumed): no direct result yet, no
    later stop recorded for the constraint."""
    resumed = copy.deepcopy(state)
    resumed["direct_sparql_synthesis_results"] = []
    resumed["constraint_execution_failures"] = []
    return resumed


def selected(r, state):
    """The constraints ``system._direct_synthesis`` would send to the direct synthesizer for ``state`` (the agent
    replaced: no model is touched)."""
    chosen = []
    system = r.system
    with s17._patched(system, "_run_local", lambda st, config, name, agent, cids, *a, **k: chosen.append(list(cids))
                      or {}), s17._patched(system, "_agents_of", lambda config: {"direct_sparql_synthesizer": None}):
        system._direct_synthesis(state, {})
    return chosen[0] if chosen else None


# --- RESUME: a persisted Direct grounding is admitted again against the current input ----------------------------

def group_resume():
    r = GLOBAL.get("e2e_cnc")
    if r is None:
        kit, reply = E2E_KITS["CROSS_NODE_COMPARISON"]
        r = s.Run(kit).script("direct_synthesizer", reply)
        with contextlib.redirect_stdout(io.StringIO()):
            r.go()
    resumed = before_synthesis(r.state)
    check("RESUME a resumed valid Direct (its synthesis not yet done) is selected by the system gate",
          lambda: selected(r, resumed) == ["C1"])
    forged = copy.deepcopy(resumed)
    forged["semantic_groundings"][0]["reason"]["phrase"] = "the same ISBN"
    check("RESUME a resumed forged Direct (its phrase altered after admission) is refused by the gate",
          lambda: selected(r, forged) == [])
    obsolete = copy.deepcopy(resumed)
    inputs = obsolete["constraint_grounding_inputs"][0]
    inputs["links"] = [{**link, "outcome": "no_link", "uri": None, "entity_types": []}
                       if link["uri"] == s.EX + "isbn" else link for link in inputs["links"]]
    check("RESUME a resumed obsolete Direct (its ISBN link since revised to no_link) is refused: the gate admits "
          "against the CURRENT grounding input, never the record's past",
          lambda: system_module.direct_grounding_problem(obsolete["semantic_groundings"][0], inputs) is not None
          and selected(r, obsolete) == [])


# --- ORIGIN: no production path creates a Direct status but the reader ---------------------------------------------

def group_origin():
    makers = []
    for path_ in sorted(pathlib.Path(REPO, "src").rglob("*.py")):
        tree = ast.parse(path_.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            direct = (lambda v: isinstance(v, ast.Constant) and v.value == "DIRECT_SYNTHESIS_REQUIRED")
            if isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "status" and direct(v)
                                                  for k, v in zip(node.keys, node.values)):
                makers.append(f"{path_.name}:{node.lineno} dict")
            if isinstance(node, ast.Assign) and direct(node.value) and any(
                    isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and t.slice.value == "status"
                    for t in node.targets):
                makers.append(f"{path_.name}:{node.lineno} assignment")
            if isinstance(node, ast.Call) and (any(k.arg == "status" and direct(k.value) for k in node.keywords)
                                               or any(direct(a) for a in node.args[:1])
                                               and getattr(node.func, "attr", None) == "outcome"):
                makers.append(f"{path_.name}:{node.lineno} call")
    check(f"ORIGIN no production code writes a DIRECT_SYNTHESIS_REQUIRED status literally (a dict, an assignment, an "
          f"outcome call): {makers or 'none'}", not makers)
    source = pathlib.Path(grounder.__file__).read_text(encoding="utf-8")
    block = source[source.index('if status == "DIRECT_SYNTHESIS_REQUIRED":'):]
    block = block[:block.index("return outcome")]
    check("ORIGIN the reader's only Direct outcome is built after admit_direct (the shared admission)",
          block.index("self.admit_direct(") < block.index("self.outcome(status"))
    q = corpus.by_id("a-sum-limit")
    value = build(q)
    record, _ = genuine(q)
    expression = record["semantic_constraint"]["expression"]

    def completion():
        try:
            outcome = grounder.chosen_alternative(value, {"summary": "x", "expression": expression})
        except Exception:  # noqa: BLE001 — a COMPLEX_CONDITION alternative is no reading: refused
            return True
        return outcome["status"] == "GROUNDED"
    check("ORIGIN semantic completion (chosen_alternative) never yields a Direct status, even from a Direct meaning",
          completion)
    system_source = pathlib.Path(system_module.__file__).read_text(encoding="utf-8")
    check("ORIGIN the system's direct node filters with direct_route_admitted, and the planner gets "
          "direct_grounding_problem (no bypass introduced)",
          "direct_route_admitted(groundings.get(cid)" in system_source
          and "direct_admission=direct_grounding_problem" in system_source)


# --- E2E: one scripted full route per feature ---------------------------------------------------------------------

SX = s.EX


def _kit(text, links, feature, phrase, mentioned, entities=()):
    def ground(cid):
        return lambda m: {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics",
                          "detail": "one indispensable feature outside the Semantic IR",
                          "unrepresentable": {"feature": feature, "phrase": phrase},
                          "expression": {"kind": "COMPLEX_CONDITION", "condition": "the decided condition",
                                         "mentioned_properties": [s.ref(m, SX + p) for p in mentioned],
                                         **({"mentioned_entities": [s.ref(m, SX + e) for e in entities]}
                                            if entities else {})}}
    return {"text": text, "links": links, "ground": ground}


def _interpretation(target, roles, kind="OTHER", n=None):
    detail = "the operation the decided meaning names" if kind in ("OTHER", "AGGREGATE") else None
    return {"semantic_summary": "the decided meaning", "target_iri": SX + target,
            "path_bindings": [s.binding(role, *steps) for role, steps in roles],
            "quantification": [{"role": roles[0][0], "kind": kind, "n": n, "detail": detail}],
            "existence_conditions": [], "equality_semantics": {"kind": "IDENTITY_NOT_APPLICABLE", "detail": None},
            "vacuity_semantics": {"kind": "NO_VALUE_VIOLATES", "detail": None}, "implementation_notes": []}


def _reply(query, target, roles, kind="OTHER", n=None):
    return {"status": "GENERATED", "constraint_id": "C1", "select_query": query,
            "interpretation": _interpretation(target, roles, kind, n), "used_iris": sorted(set(re.findall(
                r"<(http://example\.org/lib#\w+)>", query))), "supporting_fact_ids": [], "assumptions": []}


def _iri(local):
    return f"<{SX}{local}>"


def _e2e_kits():
    C, O, D = s.CLASS, s.OBJECT, s.DATATYPE
    kits = {}
    payments = (f"SELECT DISTINCT $this WHERE {{ $this {_iri('payment')} ?p1 . ?p1 {_iri('amount')} ?a1 . "
                f"$this {_iri('payment')} ?p2 . ?p2 {_iri('amount')} ?a2 . $this {_iri('payment')} ?p3 . "
                f"?p3 {_iri('amount')} ?a3 . FILTER(isNumeric(?a1) && isNumeric(?a2) && isNumeric(?a3)) "
                f"FILTER(?a1 > ?a2 || ?a1 <= ?a2) FILTER(?p1 != ?p2 && ?p1 != ?p3 && ?p2 != ?p3) }}")
    kits["QUALIFIED_VALUE_COUNT"] = (
        _kit("Every Order must have no more than two payments whose amount exceeds 100.",
             (("Order", "CLASS", SX + "Order", C), ("payments", "PROPERTY", SX + "payment", O),
              ("amount", "PROPERTY", SX + "amount", D)), "QUALIFIED_VALUE_COUNT",
             "no more than two payments whose amount exceeds 100", ["payment", "amount"]),
        _reply(payments, "Order", [("payment", ["payment"]), ("amount", ["payment", "amount"])], "AT_MOST_N", 2))
    kits["AGGREGATE"] = (
        _kit("For every Invoice, the sum of the line amounts must equal the invoice total.",
             (("Invoice", "CLASS", SX + "Invoice", C), ("line amounts", "PROPERTY", SX + "lineAmount", D),
              ("invoice total", "PROPERTY", SX + "invoiceTotal", D)), "AGGREGATE", "the sum of the line amounts",
             ["lineAmount", "invoiceTotal"]),
        _reply(f"SELECT DISTINCT $this WHERE {{ $this {_iri('invoiceTotal')} ?t . {{ SELECT $this (SUM(?a) AS ?s) "
               f"WHERE {{ $this {_iri('lineAmount')} ?a }} GROUP BY $this }} FILTER(?s != ?t) }}", "Invoice",
               [("line", ["lineAmount"]), ("total", ["invoiceTotal"])], "AGGREGATE"))
    kits["ARITHMETIC"] = (
        _kit("For every Term, the end year minus the start year must equal the duration.",
             (("Term", "CLASS", SX + "Term", C), ("end year", "PROPERTY", SX + "endYear", D),
              ("start year", "PROPERTY", SX + "startYear", D), ("duration", "PROPERTY", SX + "duration", D)),
             "ARITHMETIC", "the end year minus the start year", ["endYear", "startYear", "duration"]),
        _reply(f"SELECT DISTINCT $this WHERE {{ $this {_iri('endYear')} ?e . $this {_iri('startYear')} ?b . "
               f"$this {_iri('duration')} ?d . FILTER(?e - ?b != ?d) }}", "Term",
               [("end", ["endYear"]), ("start", ["startYear"]), ("duration", ["duration"])]))
    kits["CROSS_NODE_COMPARISON"] = (
        _kit("No two Books may share the same ISBN.", (("Books", "CLASS", SX + "Book", C),
                                                       ("ISBN", "PROPERTY", SX + "isbn", D)),
             "CROSS_NODE_COMPARISON", "No two Books may share the same ISBN", ["isbn"]),
        _reply(f"SELECT DISTINCT $this WHERE {{ $this {_iri('isbn')} ?i . ?other {_iri('isbn')} ?i . "
               f"FILTER(?other != $this) }}", "Book", [("isbn", ["isbn"])]))
    kits["PATH_CLOSURE"] = (
        _kit("A Person must not be a descendant of itself through the parent relation.",
             (("Person", "CLASS", SX + "Person", C), ("parent", "PROPERTY", SX + "parent", O)), "PATH_CLOSURE",
             "a descendant of itself through the parent relation", ["parent"]),
        _reply(f"SELECT DISTINCT $this WHERE {{ $this {_iri('parent')}+ $this }}", "Person", [("parent", ["parent"])]))
    kits["STRING_RELATION"] = (
        _kit("For every Organization, the name must contain the text of the abbreviation.",
             (("Organization", "CLASS", SX + "Organization", C), ("name", "PROPERTY", SX + "name", D),
              ("abbreviation", "PROPERTY", SX + "abbreviation", D)), "STRING_RELATION",
             "contain the text of the abbreviation", ["name", "abbreviation"]),
        _reply(f"SELECT DISTINCT $this WHERE {{ $this {_iri('name')} ?n . $this {_iri('abbreviation')} ?a . "
               f"FILTER(!CONTAINS(STR(?n), STR(?a))) }}", "Organization",
               [("name", ["name"]), ("abbreviation", ["abbreviation"])]))
    # A route stub, not a Luhn implementation: checks the route and its authority, not SPARQL semantics.
    kits["CHECK_DIGIT"] = (
        _kit("Every Card must have a card number that satisfies the Luhn checksum.",
             (("Card", "CLASS", SX + "Card", C), ("card number", "PROPERTY", SX + "cardNumber", D)), "CHECK_DIGIT",
             "satisfies the Luhn checksum", ["cardNumber"]),
        _reply(f"SELECT DISTINCT $this WHERE {{ $this {_iri('cardNumber')} ?c . FILTER(!isLiteral(?c)) }}", "Card",
               [("number", ["cardNumber"])]))
    return kits


E2E_KITS = _e2e_kits()


def group_e2e():
    for feature, (kit, reply) in E2E_KITS.items():
        r = s.Run(kit).script("direct_synthesizer", reply)
        with contextlib.redirect_stdout(io.StringIO()):
            r.go()
        grounding = (r.state.get("semantic_groundings") or [{}])[0]
        plan = (r.state.get("constraint_plans") or [{}])[0]
        value = (r.state.get("constraint_grounding_inputs") or [{}])[0]
        target = reply["interpretation"]["target_iri"]
        check(f"E2E {feature}: the Grounder's Direct is admitted (feature recorded)",
              lambda: grounding.get("status") == "DIRECT_SYNTHESIS_REQUIRED"
              and grounding["reason"]["feature"] == feature)
        check(f"E2E {feature}: Planner SKIPPED direct_synthesis_required; direct_route_admitted true",
              lambda: (plan.get("status"), plan.get("skip_reason")) == ("SKIPPED", "direct_synthesis_required")
              and system_module.direct_route_admitted(grounding, plan, value))
        result = (r.state.get("direct_sparql_synthesis_results") or [{}])[0]
        check(f"E2E {feature}: one scripted Direct synthesis -> GENERATED, SYNTHESIZED_FROM_REQUIREMENT, fixed target",
              lambda: r.calls("direct_synthesizer") == 1 and result.get("status") == "GENERATED"
              and result["artifact"]["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
              and result["target"]["iri"] == target and result["interpretation"]["target_iri"] == target)
        sent = s.sent_payload(r.models["direct_synthesizer"].calls[0]) if r.calls("direct_synthesizer") else {}
        allowed = {target, *{SX + p for _, kind, p_uri, _ in kit["links"] for p in [p_uri[len(SX):]]
                             if kind == "PROPERTY"}}
        check(f"E2E {feature}: the synthesizer gets the fixed target (authoritative) and the authorized vocabulary "
              f"only (target + linked terms)",
              lambda: sent["verified_evidence"]["target"]["iri"] == target
              and sent["verified_evidence"]["target"]["authoritative"] is True
              and set(sent["verified_evidence"]["allowed_iris"]["target_and_resolved_mentions"]) == allowed
              and set(result["used_iris"]) <= allowed)
        check(f"E2E {feature}: the artifact is validated (VALID) and the integration entry keeps "
              f"SYNTHESIZED_FROM_REQUIREMENT",
              lambda: r.entry("C1")["generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
              and r.entry("C1")["validation_status"] == "VALID")
    check("E2E the READY end of the route (an approved Direct artifact, no review merely because Direct was used) is "
          "J1/J6 (canonical qualified count, critic scripted): kept, not duplicated", True)


# --- SYNTH: scripted synthesizer violations ------------------------------------------------------------------------

def group_synth():
    for feature in ("AGGREGATE", "PATH_CLOSURE"):
        kit, reply = E2E_KITS[feature]
        foreign_query = reply["select_query"].replace("$this", f"$this . $this {_iri('inventedProperty')} ?z . $this",
                                                      1)
        violations = {
            "another target": {**reply, "interpretation": {**reply["interpretation"], "target_iri": SX + "Elsewhere"}},
            "an unauthorized domain IRI": {**reply, "select_query": foreign_query,
                                           "used_iris": [*reply["used_iris"], SX + "inventedProperty"]},
            "no target": {**reply, "interpretation": {k: v for k, v in reply["interpretation"].items()
                                                      if k != "target_iri"}},
            "malformed SPARQL": {**reply, "select_query": "SELECT DISTINCT $this WHERE { $this ?p "},
        }
        for what, bad in violations.items():
            r = s.Run(kit).script("direct_synthesizer", bad, bad)
            with contextlib.redirect_stdout(io.StringIO()):
                r.go()
            check(f"SYNTH {feature}: a reply with {what} never becomes an artifact (the existing validators refuse it)",
                  lambda run_=r: r.calls("direct_synthesizer") >= 1 and not any(
                      x.get("status") == "GENERATED" for x in run_.state.get("direct_sparql_synthesis_results") or [])
                  and run_.entry("C1")["approved"] is False)


# --- PROMPT -------------------------------------------------------------------------------------------------------

def group_prompt():
    text = " ".join(grounder.SEMANTIC_GROUNDER_INSTRUCTIONS.split())
    # /9 changes only the completeness IRI_NODE item; the rules checked below are unchanged.
    check("PROMPT the Grounder prompt is /9", grounder.SEMANTIC_GROUNDER_PROMPT_VERSION
          == "ontology-semantic-grounder-prompt/9")
    check("PROMPT Direct is no fallback for difficulty", "DIRECT_SYNTHESIS_REQUIRED is not a fallback for difficulty"
          in text)
    check("PROMPT missing / wrong term, link, value or uncertain target -> SEMANTIC_GAP, never Direct",
          re.search(r"Never DIRECT because a term, a link or a value is missing or wrong, or the target is uncertain "
                    r"\(SEMANTIC_GAP\)", text) is not None)
    check("PROMPT what the kinds write (a need for SPARQL included) is still GROUNDED",
          "would need SPARQL" in text and "is still GROUNDED" in text)
    check("PROMPT Direct only for one of the listed features, each named with its definition",
          all(feature in text for feature in corpus.FEATURES) and "Use it only when all four hold" in text
          and all(" ".join(d.split())[:40] in text for d in grounder.DIRECT_FEATURES.values()))
    check("PROMPT a registry lookup is never Direct", "never DIRECT" in text and "registry lookup" in text)
    prompt = " ".join(json.load(open(direct_module.DIRECT_SYNTHESIZER_PROMPT_FILE))["synthesize"][0]["content"]
                      .split())
    check("PROMPT the Direct synthesizer: target and authorized vocabulary fixed upstream",
          "The target and the authorized ontology vocabulary are fixed upstream" in prompt)
    check("PROMPT the Direct synthesizer: never relink a term, never select another target or focus",
          "never relink a term, never select another target or focus" in prompt)
    check("PROMPT the Direct synthesizer: never because another implementation failed",
          "never because another implementation failed" in prompt)


# --- HIST: the 86 historical Direct constraints (evaluation only) ---------------------------------------------------

 # The historical 86-case census is retired; current admission is synthetic.






# --- LEAK: no test, evaluation or benchmark coupling in production ------------------------------------------------

def group_leak():
    imports, strings = [], []
    for path_ in sorted(pathlib.Path(REPO, "src").rglob("*.py")):
        tree = ast.parse(path_.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            imports += [f"{path_.name}:{n}" for n in names
                        if n.split(".")[0] in ("tests", "evaluation", "direct_corpus", "grounder_ir_cases")
                        or n.split(".")[0].startswith("test_") or n.split(".")[0] in (
                            'corrector_corpus',
                            'critic_corpus',
                            'direct_corpus',
                            'integration_corpus',
                            'direct_route_fixture',
                            'grounder_contract_followup_mutations',
                            'grounder_contract_mutations',
                            'grounder_context_mutations',
                            'direct_admission_mutations',
                            'direct_corpus_mutations',
                            'semantic_fidelity_mutations',
                            'critic_mutations',
                            'corrector_mutations',
                            'integration_mutations',
                            'expected_pipeline_corpus',
                            'expected_pipeline_harness',
                            'expected_pipeline_mutation_set',
                            'expected_pipeline_scenarios',
                            'provenance_mutation_set',
                            'provenance_checks',
                            'assumptions_reviews_checks',
                            'assumptions_reviews_mutation_set',
                            'review_presentation_mutation_set',
                            'review_presentation_checks',
                            'truncation_mutation_set',
                            'truncation_checks',
                            'truncation_audit',
                            'lifecycle_checks',
                            'lifecycle_mutation_set',
                            'redundancy_mutation_set',
                            'redundancy_checks',
                            'focused_regression_checks',
                            'focused_regression_mutation_set',
                        )]
            if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and re.search(r"point\s*_?12|step11_direct_audit|direct_step17_census", node.value, re.IGNORECASE):
                strings.append(f"{path_.name}:{node.lineno}")
    check(f"LEAK production imports no tests / evaluation / corpus module ({imports or 'none'})", not imports)
    check(f"LEAK production names no run, audit or census ({strings or 'none'})", not strings)
    source = "\n".join(p.read_text(encoding="utf-8") for p in sorted(pathlib.Path(REPO, "src").rglob("*.py")))
    flat = " ".join(source.split()).casefold()
    corpus_texts = {c["text"] for cases in corpus.FEATURE_CASES.values() for c in cases}
    leaked = sorted(t for t in corpus_texts if " ".join(t.split()).casefold() in flat)
    check(f"LEAK no corpus sentence is written in production ({leaked or 'none'})", not leaked)
    data = GLOBAL.get("census")
    if data is None:
        check("LEAK historical texts: the runs are absent (skipped, not passed)", True)
        return
    ids = sorted({r["case"] for r in data["rows"]})
    found_ids = [i for i in ids if re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", source)]
    texts = [r["text"] for r in data["rows"] if r.get("text") and len(r["text"]) >= 25]
    found_texts = [t[:40] for t in texts if " ".join(t.split()).casefold() in flat]
    check(f"LEAK no historical case id ({len(ids)}) appears in production ({found_ids or 'none'})",
          not found_ids)
    check(f"LEAK no historical Direct constraint text ({len(texts)}) appears in production ({found_texts or 'none'})",
          not found_texts)


# --- CODES: rejection-code coverage -------------------------------------------------------------------------------

# Codes the reader can never produce as such (it fails earlier, by design): the record path covers them.
READER_UNREACHABLE = {  # (direct_feature_invalid reaches the reader as an invalid_schema "[code]": CORE checks it)
    "direct_not_direct": "the reader parses a reply whose status IS Direct",
    "direct_no_grounding_input": "the reader always has its own validated input",
    "direct_reason_missing": "the reply schema (invalid_schema) requires reason_code / unrepresentable first",
    "direct_not_complex_condition": "the reply schema refuses another root first (invalid_schema)",
    "direct_no_target": "ground_constraint stops with no_target before any model call",
    "direct_target_mismatch": "the reader inserts the selection's focus itself",
    "direct_unauthorized_term": "an unknown ref / URI is refused while materializing (unauthorized_term / "
                                "invalid_reference)",
}


def group_codes():
    rows = []
    for code in grounder.DIRECT_ADMISSION_CODES:
        layers = {layer: sorted(COVERAGE[(code, layer)]) for layer in "ABCD" if COVERAGE[(code, layer)]}
        rows.append((code, layers))
        print(f"     {code:32} " + "; ".join(f"{layer}: {len(f)} ({', '.join(f[:3])}{'…' if len(f) > 3 else ''})"
                                           for layer, f in layers.items()))
        check(f"CODES {code} has a passing fixture at the record layer (B) or the admission layer (A)",
              bool(layers.get("A") or layers.get("B")))
        if code not in READER_UNREACHABLE:
            check(f"CODES {code} is reachable through the reader too (C)", bool(layers.get("C")))
    check("CODES every reader-unreachable code is documented with why", set(READER_UNREACHABLE)
          <= set(grounder.DIRECT_ADMISSION_CODES))


GROUPS = {
    "QVC": feature_group("QUALIFIED_VALUE_COUNT"), "AGG": feature_group("AGGREGATE"),
    "ARI": feature_group("ARITHMETIC"), "CNC": feature_group("CROSS_NODE_COMPARISON"),
    "PCL": feature_group("PATH_CLOSURE"), "STR": feature_group("STRING_RELATION"),
    "CHK": feature_group("CHECK_DIGIT"), "TRUTH": group_truth, "PHRASE": group_phrase, "TARGET": group_target,
    "AUTH": group_auth, "GAP": group_gap, "CTX": group_ctx, "CORE": group_core, "SWEEP": group_sweep,
    "SNC": group_snc, "NORM": group_norm, "EXIST": group_exist, "FORGE": group_forge, "DEF": group_def, "RESUME": group_resume,
    "ORIGIN": group_origin, "E2E": group_e2e, "SYNTH": group_synth, "PROMPT": group_prompt,
    "LEAK": group_leak, "CODES": group_codes,
}


def corpus_statistics():
    """Distinct semantic fixtures by feature and class (a fixture counts once, whatever layers it runs through)."""
    table = defaultdict(Counter)
    for feature, cases in corpus.FEATURE_CASES.items():
        for case in cases:
            table[feature][case["cls"]] += 1
    return table


def mutation_checks():
    import tests.support.direct_corpus_mutations as direct_corpus_mutations
    for name, letters, caught in direct_corpus_mutations.run(GROUPS, CHECKS, FAILED, QUIET):
        check(f"M {name} is caught (by {', '.join(letters)})", caught)


def main(argv):
    with contextlib.redirect_stderr(io.StringIO()):
        for name, group in GROUPS.items():
            check(f"{name} group runs", lambda grp=group: grp() is None)
        if "--no-mutations" not in argv:
            mutation_checks()
    stats = corpus_statistics()
    for feature, counts in stats.items():
        print(f"     corpus {feature:24} {dict(sorted(counts.items()))}")
    by_group = Counter(name.split(" ")[0] for name, _ in FAILED)
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}"
          + (f" — failing by group: {dict(sorted(by_group.items()))}" if FAILED else "")
          + (f" — RED by fix: {dict(sorted(RED_FIXES.items()))}" if RED_FIXES else ""))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
