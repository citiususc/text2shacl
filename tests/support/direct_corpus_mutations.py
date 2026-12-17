"""The mutations: each one reintroduces a Direct over-admission, a false rejection or a bypass at ONE production
point, and ``test_direct_regression_corpus`` must catch it — a check of the named (focused) corpus groups fails while it
is applied.

    MUTATIONS = [(name, groups, patch_factory),...]   # patch_factory() -> a context manager

Test-side only: production never reads this module. Every patch is undone on exit.
"""

import contextlib
import re
from unittest import mock

import text2shacl.understanding.grounding.grounder as grounder
from text2shacl.workflows.full import workflow as system_module
from text2shacl.generation.planning import planner as planner_module

ALWAYS = re.compile(r"")
NEVER = re.compile(r"(?!)")
CUES = grounder._FEATURE_CUES
ORIGINAL_SUPPORT = grounder.direct_feature_support
ORIGINAL_PROBLEM = grounder.direct_admission_problem
ORIGINAL_RECORD_PROBLEM = grounder.direct_grounding_problem
ORIGINAL_ADMITTED = system_module.direct_route_admitted
ORIGINAL_BOUND = grounder._qualified_bound
ORIGINAL_IS_PROPERTY = grounder._is_property


def attr(target, name, value):
    return lambda: mock.patch.object(target, name, value)


def several(*factories):
    @contextlib.contextmanager
    def patch():
        with contextlib.ExitStack() as stack:
            for factory in factories:
                stack.enter_context(factory())
            yield
    return patch


def cue(feature, pattern):
    return attr(grounder, "_FEATURE_CUES", {**CUES, feature: pattern})


def widened(feature, extra):
    """The feature's cue, also matching ``extra`` (words that state no such operation)."""
    return cue(feature, re.compile(CUES[feature].pattern + "|" + extra, re.IGNORECASE))


def problem_without(*codes):
    def mutated(*args, **kwargs):
        found = ORIGINAL_PROBLEM(*args, **kwargs)
        return None if found and found[0] in codes else found
    return attr(grounder, "direct_admission_problem", mutated)


def record_problem_without(*codes):
    def mutated(grounding, grounding_input):
        found = ORIGINAL_RECORD_PROBLEM(grounding, grounding_input)
        return None if found and found[0] in codes else found
    return several(attr(grounder, "direct_grounding_problem", mutated),
                   attr(system_module, "direct_grounding_problem", mutated))


def admits(names):
    """Feature names ``names`` accepted as Direct features, any phrase proving them."""
    def support(feature):
        return "GENUINELY_UNREPRESENTABLE" if isinstance(feature, str) and names(feature) else ORIGINAL_SUPPORT(feature)

    class Cues(dict):
        def __missing__(self, key):
            return ALWAYS
    definitions = type("Definitions", (dict,), {"__missing__": lambda self, key: "an admitted name"})
    return several(attr(grounder, "direct_feature_support", support), attr(grounder, "_FEATURE_CUES", Cues(CUES)),
                   attr(grounder, "DIRECT_FEATURES", definitions(grounder.DIRECT_FEATURES)))


def bound(rule):
    """``_qualified_bound`` replaced: ``rule(phrase)`` -> (quantifier, n) / None / ORIGINAL."""
    def mutated(phrase):
        found = rule(phrase.lower())
        return ORIGINAL_BOUND(phrase) if found == "ORIGINAL" else found
    return attr(grounder, "_qualified_bound", mutated)


def _admit_without_feature_gate(grounding, plan, grounding_input=None):
    return ((grounding or {}).get("status") == "DIRECT_SYNTHESIS_REQUIRED" and (plan or {}).get("status") == "SKIPPED"
            and plan.get("skip_reason") == "direct_synthesis_required")


def _admits_grounded_stops(grounding, plan, grounding_input):
    if (grounding or {}).get("status") == "GROUNDED" and (plan or {}).get("status") != "PLANNED":
        return True
    return ORIGINAL_ADMITTED(grounding, plan, grounding_input)


def _trusts_recorded_reason(grounding, plan, grounding_input):
    """A resumed record trusted on its own reason, never admitted again against the current grounding input."""
    reason = (grounding or {}).get("reason") or {}
    return ORIGINAL_ADMITTED(grounding, plan, grounding_input) or (
        _admit_without_feature_gate(grounding, plan) and reason.get("feature") in grounder.DIRECT_FEATURES
        and bool(reason.get("phrase")))


def _without_role_check(grounding, grounding_input):
    """Record admission without the property-role check (F6 undone)."""
    with mock.patch.object(grounder, "_is_property", lambda term: True):
        return ORIGINAL_RECORD_PROBLEM(grounding, grounding_input)


def _count_coverage():
    import tests.support.direct_admission_mutations as direct_admission_mutations
    return direct_admission_mutations._count_coverage


# The cue patterns the fixes replaced (each mutation restores one).
STEP17_QVC = re.compile(r"\b(?:at\s+least|at\s+most|exactly|more\s+than|fewer\s+than|less\s+than|"
                        r"no\s+(?:more|fewer|less)\s+than|not\s+(?:more|fewer|less)\s+than|up\s+to|"
                        r"some|none|only)\b(?:\s+\S+){0,6}?\s+"
                        r"(?:whose|which|that|who|with|having|of\s+(?:its|their|the|these|every|each|a|"
                        r"an))\b|\b(?:some|any|one|none)\s+of\s+(?:its|their|the)\b", re.IGNORECASE)
STEP17_ARITHMETIC = grounder._cue(r"plus|minus|difference\s+(?:between|of)|sum\s+of|multipl\w*|divid\w*|ratio|"
                                  r"product\s+of|calculat\w*|comput\w*|percent\w*\s+of|added\s+to|subtract\w*|modulo|"
                                  r"remainder")
STEP17_PATH = grounder._cue(r"transitiv\w*|recursiv\w*|ancestors?|descendants?|indirect(?:ly)?|reachable|"
                            r"any\s+(?:depth|level|distance|number\s+of\s+(?:steps|levels|hops|links))|"
                            r"chains?\s+of|one\s+or\s+more\s+(?:steps|levels|hops|links)")
STEP17_EXISTENTIAL = grounder._cue(r"at\s+least\s+(?:one|1|a\s+single)|more\s+than\s+(?:zero|0)|one\s+or\s+more|some|"
                                   r"any\s+of|one\s+of\s+(?:its|their|the)|there\s+(?:is|are|exists?)|exists?")
STEP17_ZERO = grounder._cue(r"(?:exactly|at\s+most|no\s+more\s+than|not\s+more\s+than|up\s+to|only)\s+(?:zero|0)|"
                            r"(?:fewer|less)\s+than\s+(?:one|1|a\s+single)|zero")
STEP17_NOT = re.compile(r"(?<![\w-])(?:not|no|never|none|without|cannot|neither|nor|except|other\s+than|excluding|"
                        r"exclud\w*|forbid\w*|prohibit\w*|disallow\w*)(?![\w-])|n['’]t\b", re.IGNORECASE)
WITHOUT_NAMING_GUARD = {f: re.compile(p.pattern.replace(grounder._NAMING_NOUN, ""), re.IGNORECASE)
                        for f, p in CUES.items() if grounder._NAMING_NOUN in p.pattern}

MUTATIONS = [
    # the taxonomy
    ("1 any representable IR construct admitted as a Direct feature", "CORE FORGE",
     admits(lambda f: f in grounder.REPRESENTABLE_FEATURE_NAMES)),
    ("2 an unknown feature admitted", "FORGE", admits(lambda f: f == "TEMPORAL_LOGIC")),
    ("3 the retired EXTERNAL_CHECK admitted", "FORGE CORE", admits(lambda f: f == "EXTERNAL_CHECK")),
    # the qualified-count boundary
    ("4 any 'at least' qualified count Direct (at least one included)", "TRUTH",
     bound(lambda p: ("at least", 1) if "at least" in p else "ORIGINAL")),
    ("5 'exactly zero' a qualified count", "TRUTH", bound(lambda p: ("exactly", 0) if re.search(
        r"exactly (?:zero|0)\b", p) else "ORIGINAL")),
    ("6 'at most zero' a qualified count", "TRUTH", bound(lambda p: ("at most", 0) if re.search(
        r"at most (?:zero|0)\b", p) else "ORIGINAL")),
    ("7 'fewer than one' a qualified count", "TRUTH", bound(lambda p: ("fewer than", 1) if re.search(
        r"fewer than (?:one|1)\b", p) else "ORIGINAL")),
    ("8 a genuine 'more than one' refused (no bound read)", "QVC", bound(lambda p: None if "more than" in p
                                                                        else "ORIGINAL")),
    ("9 ordinary cardinality classified a qualified count (no condition needed)", "QVC",
     widened("QUALIFIED_VALUE_COUNT", r"\b(?:at\s+least|at\s+most|exactly)\s+\w+\s+\w+")),
    # misleading lexical cues
    ("10 'unique' / 'distinct' alone classified CROSS_NODE_COMPARISON", "CNC",
     widened("CROSS_NODE_COMPARISON", r"\bunique\b|\bdistinct\b")),
    ("11 'total number' / 'count of' classified AGGREGATE", "AGG", widened("AGGREGATE", r"\btotal\b|\bcount\s+of\b")),
    ("12 a constant substring classified STRING_RELATION (quoted constant check off, constant forms cued)", "STR",
     several(attr(grounder, "_QUOTED_CONSTANT", NEVER),
             widened("STRING_RELATION", r"\b(?:starts?|begins?)\s+with\b|\bcontains?\b|\bprefix\b"))),
    ("13 a fixed sequence classified PATH_CLOSURE", "PCL",
     widened("PATH_CLOSURE", r"\b(?:grand)?parents?\b|\blevels?\b|\bconnected\b|\bhierarchy\b|'s\s+\w+")),
    ("14 a registry lookup classified CHECK_DIGIT (outside-data refusal off)", "CHK",
     several(attr(grounder, "_OUTSIDE_DATA", NEVER), cue("CHECK_DIGIT", ALWAYS))),
    # the phrase
    ("15 a non-local phrase admitted", "PHRASE", problem_without("direct_phrase_not_local")),
    ("16 a generic local word admitted as feature evidence", "PHRASE AGG ARI",
     problem_without("direct_phrase_without_feature")),
    # target and authority (record level)
    ("17 a missing target admitted", "TARGET", record_problem_without("direct_no_target")),
    ("18 a target mismatch admitted", "TARGET", record_problem_without("direct_target_mismatch")),
    ("19 an unauthorized term admitted", "AUTH FORGE", record_problem_without("direct_unauthorized_term")),
    ("20 a wrong-role link admitted (no role check anywhere)", "AUTH GAP",
     several(attr(grounder, "_is_property", lambda term: True))),
    ("21 missing authority admitted", "AUTH", problem_without("direct_missing_authority")),
    # representable semantics
    ("22 structured non-Core semantics admitted (any phrase proves any feature)", "SNC",
     attr(grounder, "_FEATURE_CUES", {f: ALWAYS for f in CUES})),
    ("23 a compiler gap admitted (a GROUNDED planning stop routed to Direct)", "DEF",
     attr(system_module, "direct_route_admitted", _admits_grounded_stops)),
    # downstream defenses
    ("24 a forged Direct bypasses the planner", "DEF FORGE",
     attr(planner_module, "_direct_refusal", lambda grounding, grounding_input, admission=None: None)),
    ("25 a forged Direct bypasses the system gate", "DEF FORGE RESUME",
     attr(system_module, "direct_route_admitted", _admit_without_feature_gate)),
    ("26 a planner without a validator admits Direct", "DEF",
     attr(planner_module, "_no_direct_admission", lambda grounding, grounding_input: None)),
    # normalization
    ("27 an arbitrary NOT accepted under an existential cue", "NORM",
     attr(grounder, "_LOGICAL_CUES", {**grounder._LOGICAL_CUES, "NOT": re.compile(
         grounder._LOGICAL_CUES["NOT"].pattern + "|" + grounder._EXISTENTIAL.pattern, re.IGNORECASE)})),
    ("28 an arbitrary NOT accepted under a zero cue", "NORM",
     attr(grounder, "_LOGICAL_CUES", {**grounder._LOGICAL_CUES, "NOT": re.compile(
         grounder._LOGICAL_CUES["NOT"].pattern + "|" + grounder._ZERO_COUNT.pattern, re.IGNORECASE)})),
    # resume
    ("29 a resumed obsolete Direct admitted without revalidation (its recorded reason trusted)", "RESUME",
     attr(system_module, "direct_route_admitted", _trusts_recorded_reason)),
    # false rejection
    ("30 every genuine Direct blocked (no feature cue ever matches)", "QVC AGG ARI CNC PCL STR CHK E2E",
     attr(grounder, "_FEATURE_CUES", {f: NEVER for f in CUES})),
    # feature-specific and the fixes undone, one at a time
    ("31 F1 undone: 'two or more ... whose' refused as no qualified count", "QVC TRUTH",
     several(cue("QUALIFIED_VALUE_COUNT", re.compile(CUES["QUALIFIED_VALUE_COUNT"].pattern.replace(
         "|" + grounder._OR_COUNT, ""), re.IGNORECASE)), attr(grounder, "_QUALIFIED_OR_BOUND", NEVER))),
    ("32 F2 undone: 'the width times the height' refused", "ARI", cue("ARITHMETIC", STEP17_ARITHMETIC)),
    ("33 F2 over-widened: bare 'times' (a count of occurrences) admitted as ARITHMETIC", "ARI",
     widened("ARITHMETIC", r"\btimes\b")),
    ("34 F3 undone: 'through one or more parent links' refused", "PCL", cue("PATH_CLOSURE", STEP17_PATH)),
    ("35 F4 undone: a cue word naming a field ('the sum label') admitted", "AGG ARI CNC PCL CHK",
     attr(grounder, "_FEATURE_CUES", {**CUES, **WITHOUT_NAMING_GUARD})),
    ("36 F5 undone: a non-restrictive 'exactly one title, which ...' admitted as a qualified count", "QVC SWEEP",
     cue("QUALIFIED_VALUE_COUNT", re.compile(STEP17_QVC.pattern.replace(
         "some|none|only)", "some|none|only|" + grounder._OR_COUNT + ")"), re.IGNORECASE))),
    ("37 F6 undone: a forged record listing a class as a property admitted downstream", "AUTH GAP",
     several(attr(grounder, "direct_grounding_problem", _without_role_check),
             attr(system_module, "direct_grounding_problem", _without_role_check))),
    ("38 F7 undone: the Step 17 existential / zero cues (opposite readings admitted)", "TRUTH",
     several(attr(grounder, "_EXISTENTIAL", STEP17_EXISTENTIAL), attr(grounder, "_ZERO_COUNT", STEP17_ZERO))),
    ("39 F7 undone: 'no more / fewer than' counted as a negation word", "TRUTH",
     attr(grounder, "_LOGICAL_CUES", {**grounder._LOGICAL_CUES, "NOT": STEP17_NOT})),
    ("40 the existential idiom refused again (every NOT needs a negation word)", "TRUTH NORM QVC",
     attr(grounder, "_EXISTENTIAL", NEVER)),
    ("41 the zero idiom refused again", "TRUTH NORM QVC", attr(grounder, "_ZERO_COUNT", NEVER)),
    ("42 the outside-data refusal off (a registry claimed CHECK_DIGIT with a checksum word passes)", "CHK",
     attr(grounder, "_OUTSIDE_DATA", NEVER)),
    ("43 the quoted-constant STRING_RELATION refusal off", "STR", attr(grounder, "_QUOTED_CONSTANT", NEVER)),
    ("44 configured properties cover unresolved property mentions by count (the provisional Step 17 rule)", "AUTH",
     lambda: mock.patch.object(grounder, "direct_admission_problem", _count_coverage())),
    ("45 the record admits another constraint's / no grounding input", "FORGE",
     record_problem_without("direct_no_grounding_input")),
    ("46 the record admits a non-Direct status", "FORGE", record_problem_without("direct_not_direct")),
    ("47 the record admits a structured root", "FORGE", record_problem_without("direct_not_complex_condition")),
    ("48 the record admits a missing reason", "FORGE", record_problem_without("direct_reason_missing")),
    # The indefinite existential and the narrowed lexical cues
    ("49 any a/an authorizes the existential NOT", "EXIST", attr(grounder, "_EXISTENTIAL", re.compile(
        grounder._EXISTENTIAL.pattern + r"|\b(?:a|an)\b", re.IGNORECASE))),
    ("50 the indefinite existential refused again (F9 undone)", "EXIST", attr(grounder, "_EXISTENTIAL", re.compile(
        grounder._EXISTENTIAL.pattern.replace("|" + grounder._INDEFINITE_EXISTENTIAL, ""), re.IGNORECASE))),
    ("51 a non-restrictive 'an author, whose ...' taken as the existential", "EXIST",
     attr(grounder, "_EXISTENTIAL", re.compile(grounder._EXISTENTIAL.pattern + r"|\b(?:have|has)\s+(?:a|an)\s+"
                                               r"[\w-]+,\s+(?:whose|who|which)\b", re.IGNORECASE))),
    ("52 bare 'across' proves CROSS_NODE_COMPARISON", "CNC", widened("CROSS_NODE_COMPARISON", r"\bacross\b")),
    ("53 bare 'chain' proves PATH_CLOSURE", "PCL", widened("PATH_CLOSURE", r"\bchains?\b")),
    ("54 bare 'reachable' proves PATH_CLOSURE", "PCL", widened("PATH_CLOSURE", r"\breachable\b")),
    ("55 bare 'mean' (a verb included) proves AGGREGATE", "AGG", widened("AGGREGATE", r"\bmean\b")),
    ("56 'average <noun>' (a property name) proves AGGREGATE", "AGG", widened("AGGREGATE", r"\baverage\s+\w+")),
]


def run(groups, checks, failed, quiet):
    """Each mutation applied in turn: its groups run quietly; it is caught when one of their checks fails (or a group
    raises). The checks and failures it adds are removed: only the verdict is reported."""
    for name, letters, factory in MUTATIONS:
        names = letters.split()
        start, failures = len(checks), len(failed)
        quiet[0] = True
        crashed = False
        try:
            with factory():
                for letter in names:
                    try:
                        groups[letter]()
                    except Exception:  # noqa: BLE001 — a group that cannot run under the mutation caught it
                        crashed = True
        finally:
            quiet[0] = False
        caught = crashed or not all(checks[start:])
        del checks[start:]
        del failed[failures:]
        yield name, names, caught
