"""The mutations: each one reintroduces a Direct over-admission (or a wrong refusal) at one production point,
and ``test_direct_admission`` must catch it (a check of the named groups fails while it is applied).

    MUTATIONS = [(name, groups, patch_factory),...]   # patch_factory() -> a context manager

Test-side only: production never reads this module. Every patch is undone on exit.
"""

import contextlib
import re
from unittest import mock

import text2shacl.understanding.grounding.grounder as grounder
from text2shacl.workflows.full import workflow as system_module
from text2shacl.generation.planning import planner as planner_module
from text2shacl.generation.direct_sparql import synthesizer as direct_module

ALWAYS = re.compile(r"")
NEVER = re.compile(r"(?!)")
G = grounder._Reader
ORIGINAL_SUPPORT = grounder.direct_feature_support
ORIGINAL_PROBLEM = grounder.direct_admission_problem
ORIGINAL_RECORD_PROBLEM = grounder.direct_grounding_problem
ORIGINAL_ADMITTED = system_module.direct_route_admitted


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


def problem_without(*codes):
    """``direct_admission_problem`` (in the reader and for records) that no longer finds ``codes``."""
    def mutated(*args, **kwargs):
        found = ORIGINAL_PROBLEM(*args, **kwargs)
        return None if found and found[0] in codes else found
    return attr(grounder, "direct_admission_problem", mutated)


def record_problem_without(*codes):
    def mutated(grounding, grounding_input):
        found = ORIGINAL_RECORD_PROBLEM(grounding, grounding_input)
        if found and found[0] in codes:
            reason = (grounding or {}).get("reason") or {}
            meaning = (grounding or {}).get("semantic_constraint") or {}
            return ORIGINAL_PROBLEM(grounding_input, reason.get("feature"), reason.get("phrase"),
                                    meaning.get("expression"), (grounding or {}).get("immaterial_mentions") or ())
        return found
    return several(attr(grounder, "direct_grounding_problem", mutated),
                   attr(system_module, "direct_grounding_problem", mutated))


def admit_name(name):
    """An IR construct ``name`` accepted as a Direct feature, its phrase proving it whatever it says."""
    def support(feature):
        return "GENUINELY_UNREPRESENTABLE" if feature == name else ORIGINAL_SUPPORT(feature)
    return several(attr(grounder, "direct_feature_support", support),
                   attr(grounder, "_FEATURE_CUES", {**grounder._FEATURE_CUES, name: ALWAYS}),
                   attr(grounder, "DIRECT_FEATURES", {**grounder.DIRECT_FEATURES, name: "an IR construct"}))


def _admits_grounded_stops(grounding, plan, grounding_input):
    """The admission closure undone: a GROUNDED constraint whose route stopped (a lowering gap) goes to Direct."""
    if (grounding or {}).get("status") == "GROUNDED" and (plan or {}).get("status") != "PLANNED":
        return True
    return ORIGINAL_ADMITTED(grounding, plan, grounding_input)


def _admits_grounded(grounding, plan, grounding_input):
    """A GROUNDED constraint whose route failed (a compiler bug, a refused artifact) goes to Direct."""
    return (grounding or {}).get("status") in ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED") \
        or ORIGINAL_ADMITTED(grounding, plan, grounding_input)


def _admit_without_feature_gate(grounding, plan, grounding_input=None):
    """The earlier rule: the raw status and the skip, no admission."""
    return ((grounding or {}).get("status") == "DIRECT_SYNTHESIS_REQUIRED" and (plan or {}).get("status") == "SKIPPED"
            and plan.get("skip_reason") == "direct_synthesis_required")


def _any_feature(self, value):
    return value["feature"], " ".join(str(value["phrase"]).split())


def _target_from_reply(value, target, authorized, used):
    return ORIGINAL_CHECK(value, target=(value or {}).get("target_iri", target), authorized=authorized, used=used)


ORIGINAL_CHECK = direct_module.check_interpretation
ORIGINAL_PAYLOAD = direct_module.build_payload


def _payload_with_foreign_iri(*args, **kwargs):
    payload = ORIGINAL_PAYLOAD(*args, **kwargs)
    payload["verified_evidence"]["allowed_iris"]["target_and_resolved_mentions"].append("http://example.org/Person")
    return payload


def _routes_grounded(groundings):
    return [g for g in groundings or [] if g["status"] in ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED")]


def _configured_covers_all(grounding_input, feature, phrase, expression=None, immaterial=()):
    """The earlier rule: one configured property the meaning lists covers every unresolved PROPERTY mention."""
    found = ORIGINAL_PROBLEM(grounding_input, feature, phrase, expression, immaterial)
    configured = {t["uri"] for t in grounding_input.get("property_terms") or ()} \
        & set((expression or {}).get("mentioned_properties") or ())
    if found and found[0] == "direct_missing_authority" and configured:
        others = [m for m, link in zip(grounding_input["mentions"], grounding_input["links"])
                  if link["outcome"] == "no_link" and m["expected_kind"] != "PROPERTY"
                  and m["mention_id"] not in set(immaterial or ())]
        return found if others else None
    return found


ORIGINAL_BOUND = grounder._qualified_bound


def _bound_also(words, quantifier, n):
    """``_qualified_bound`` that again calls a zero count written with ``words`` a bounded (Direct) count."""
    def mutated(phrase):
        return (quantifier, n) if words in phrase.lower() else ORIGINAL_BOUND(phrase)
    return attr(grounder, "_qualified_bound", mutated)


def _count_coverage(grounding_input, feature, phrase, expression=None, immaterial=()):
    """The provisional rule: configured properties the meaning lists cover unresolved PROPERTY mentions by
    count — whichever mentions, whatever an active link already makes them."""
    found = ORIGINAL_PROBLEM(grounding_input, feature, phrase, expression, immaterial)
    if not found or found[0] != "direct_missing_authority":
        return found
    configured = {t["uri"] for t in grounding_input.get("property_terms") or ()} \
        & set((expression or {}).get("mentioned_properties") or ())
    unresolved = [(m["mention_id"], m["expected_kind"]) for m, link in zip(grounding_input["mentions"],
                                                                           grounding_input["links"])
                  if link["outcome"] == "no_link" and m["mention_id"] not in set(immaterial or ())]
    properties = [mid for mid, kind in unresolved if kind == "PROPERTY"]
    uncovered = [mid for mid, kind in unresolved if kind != "PROPERTY"] + properties[len(configured):]
    return found if uncovered else None


OLD_FINAL = ("Final attempt: no more evidence can be retrieved. Do not answer RETRIEVE_MORE_CONTEXT: decide GROUNDED "
             "when a kind expresses the meaning, NO_CONSTRAINT when it states nothing to enforce, SEMANTIC_GAP when a "
             "term or value is missing, else DIRECT_SYNTHESIS_REQUIRED.\n")
OLD_EXTERNAL = {**grounder.DIRECT_FEATURES, "EXTERNAL_CHECK": "checksums, registries"}

MUTATIONS = [
    ("1 CARDINALITY admitted as a Direct feature", "C", admit_name("CARDINALITY")),
    ("2 NODE_KIND admitted as a Direct feature", "C", admit_name("NODE_KIND")),
    ("3 CLOSED admitted as a Direct feature", "C", admit_name("CLOSED")),
    ("4 EVERY_VALUE admitted as a Direct feature", "C", admit_name("EVERY_VALUE")),
    ("5 structured path equality admitted as Direct (any phrase proves a STRING_RELATION)", "D",
     attr(grounder, "_FEATURE_CUES", {**grounder._FEATURE_CUES, "STRING_RELATION": ALWAYS,
                                      "CROSS_NODE_COMPARISON": ALWAYS})),
    ("6 a compiler capability gap admitted as Direct (a GROUNDED planning stop routed there)", "H",
     attr(system_module, "direct_route_admitted", _admits_grounded_stops)),
    ("7 a compiler bug admitted as Direct (a GROUNDED route failure routed there)", "H",
     attr(system_module, "direct_route_admitted", _admits_grounded)),
    ("8 a missing ontology term admitted as Direct (authority unchecked)", "E",
     problem_without("direct_missing_authority")),
    ("9 a wrong link admitted as Direct (a class used as a mentioned property)", "E",
     attr(grounder, "_is_property", lambda term: True)),
    ("10 a missing literal admitted as Direct (any phrase proves ARITHMETIC)", "E",
     attr(grounder, "_FEATURE_CUES", {**grounder._FEATURE_CUES, "ARITHMETIC": ALWAYS})),
    ("11 an uncertain target admitted as Direct (target unchecked on the record)", "EI",
     record_problem_without("direct_no_target", "direct_target_mismatch", "direct_unauthorized_term")),
    ("12 a context-resolvable issue admitted as Direct (the final attempt defaults to DIRECT again)", "F",
     attr(grounder, "FINAL_ATTEMPT_INSTRUCTIONS", OLD_FINAL)),
    ("13 a Direct after malformed IR admitted without its proof", "G",
     several(attr(G, "admit_direct", lambda self, *a, **k: None), attr(G, "unrepresentable", _any_feature))),
    ("14 an invalid or unrelated phrase proves Direct", "I",
     problem_without("direct_phrase_not_local", "direct_phrase_without_feature")),
    ("15 a forged raw Direct bypasses admission (planner and system trust the status)", "I",
     several(attr(system_module, "direct_route_admitted", _admit_without_feature_gate),
             attr(planner_module, "_direct_refusal", lambda grounding, grounding_input, admission=None: None))),
    ("16 a valid genuine Direct incorrectly rejected (qualified counts never proven)", "BJ",
     attr(grounder, "_FEATURE_CUES", {**grounder._FEATURE_CUES, "QUALIFIED_VALUE_COUNT": NEVER})),
    ("17 the Direct synthesizer changes the target (the reply's target trusted)", "J",
     attr(direct_module, "check_interpretation", _target_from_reply)),
    ("18 the Direct synthesizer gains an unauthorized ontology URI", "J",
     attr(direct_module, "build_payload", _payload_with_foreign_iri)),
    ("19 a downstream structured failure reaches Direct (GROUNDED routed to the synthesizer)", "H",
     several(attr(system_module, "direct_route_admitted", _admits_grounded),
             attr(direct_module, "routed_to_direct", _routes_grounded))),
    ("20 an obsolete Direct feature remains admitted (EXTERNAL_CHECK)", "AI",
     several(attr(grounder, "DIRECT_FEATURES", OLD_EXTERNAL),
             attr(grounder, "direct_feature_support",
                  lambda f: "GENUINELY_UNREPRESENTABLE" if f in OLD_EXTERNAL else ORIGINAL_SUPPORT(f)),
             attr(grounder, "_FEATURE_CUES", {**grounder._FEATURE_CUES, "EXTERNAL_CHECK": ALWAYS}))),
    # architecture-specific
    ("21 the existential idiom refused again (its NOTs need a negation word)", "C",
     attr(grounder, "_EXISTENTIAL", NEVER)),
    ("22 every NOT admitted without a negation word (idiom over-broad)", "C",
     attr(grounder, "_LOGICAL_CUES", {**grounder._LOGICAL_CUES, "NOT": ALWAYS})),
    ("23 one configured property covers every unresolved property mention (Step 12 rule)", "E",
     attr(grounder, "direct_admission_problem", _configured_covers_all)),
    ("24 an existential count admitted as QUALIFIED_VALUE_COUNT (bound ignored)", "C",
     attr(grounder, "_qualified_bound", lambda phrase: ("at least", 1))),
    ("25 a registry / lookup check admitted as Direct (outside-data refusal off)", "C",
     several(attr(grounder, "_OUTSIDE_DATA", NEVER),
             attr(grounder, "_FEATURE_CUES", {**grounder._FEATURE_CUES, "CHECK_DIGIT": ALWAYS}))),
    ("26 the prompt's features diverge from the taxonomy (CHECK_DIGIT dropped)", "K",
     attr(grounder, "SEMANTIC_GROUNDER_INSTRUCTIONS",
          grounder.SEMANTIC_GROUNDER_INSTRUCTIONS.replace("CHECK_DIGIT", "EXTERNAL_CHECK"))),
    ("27 the planner trusts the Direct status (route admission off, system gate kept)", "I",
     attr(planner_module, "_direct_refusal", lambda grounding, grounding_input, admission=None: None)),
    ("28 the system gate trusts the Direct status (planner kept)", "I",
     attr(system_module, "direct_route_admitted", _admit_without_feature_gate)),
    # the qualified-count zero boundary and the configured-property audit
    ("29 'exactly zero ... whose' admitted as a qualified count (Direct)", "Q", _bound_also("exactly zero", "exactly", 0)),
    ("30 'at most zero ... whose' admitted as a qualified count (Direct)", "Q", _bound_also("at most zero", "at most", 0)),
    ("31 'fewer than one ... whose' admitted as a qualified count (Direct)", "Q",
     _bound_also("fewer than one", "fewer than", 1)),
    ("32 a configured property covers an unresolved mention another link already owns (count-based coverage)", "E",
     attr(grounder, "direct_admission_problem", _count_coverage)),
    ("33 any NOT admitted whenever an existential cue is present (idiom not tied to its shape)", "Q",
     attr(grounder, "_LOGICAL_CUES", {**grounder._LOGICAL_CUES, "NOT": re.compile(
         grounder._LOGICAL_CUES["NOT"].pattern + "|" + grounder._EXISTENTIAL.pattern, re.IGNORECASE)})),
]


def run(groups, checks, failed, quiet):
    """Each mutation applied in turn: its groups run quietly; it is caught when one of their checks fails (or a
    group raises). The checks and failures it adds are removed: only the verdict is reported."""
    for name, letters, factory in MUTATIONS:
        start, failures = len(checks), len(failed)
        quiet[0] = True
        crashed = False
        try:
            with factory():
                for letter in letters:
                    try:
                        groups[letter]()
                    except Exception:  # noqa: BLE001 — a group that cannot run under the mutation caught it
                        crashed = True
        finally:
            quiet[0] = False
        caught = crashed or not all(checks[start:])
        del checks[start:]
        del failed[failures:]
        yield name, caught
