"""Semantic Reviews: observations for the user about material decisions still present in the final SHACL.

Everything here is deterministic and model free: the catalog of kinds and
their typed parameter schemas, the candidate validator, the classification of every structured source, identities and
deduplication, the fallback templates, the validation of a final comment, and the ReviewManager (``build_reviews``).
how an admitted Review is shown (fragment, comment) is ``text2shacl.review.presentation``, after admission. Nothing here changes a link, a selection, a grounding,
a plan, an assumption, an artifact, a status or a document byte: it reads records and returns new ones.

Not ``composition/review.py``: that module selects and composes each constraint's contribution and its status. These
Reviews are what a person should look at in the composed result.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from rdflib import OWL, RDF, RDFS, SH, XSD, Graph, URIRef

from text2shacl.config.request_sections import generation_options
from text2shacl.text.bounds import clip_prose
from text2shacl.understanding.grounding.semantic_completion import (ASSUMPTION_ORIGINS, GAP_KINDS, OMITTED_SEMANTICS_ORIGINS, SOURCES,
                                       assumption_lifecycle, gap_id,
                                       vacuous_target)

REVIEW_KINDS = ("TERM_MAPPING", "TARGET_SELECTION", "VALUE_ASSUMPTION", "UNREPRESENTED_MENTION", "INTERPRETATION",
                "UNVERIFIED_IMPLEMENTATION", "OTHER")
SOURCE_TYPES = ("assumption", "link_revision", "review_reason", "critique", "validation", "draft", "grounding")
FALLBACK_REASONS = ("NO_MODEL", "BUDGET_EXHAUSTED", "BACKEND_FAILURE", "INVALID_OUTPUT", "VALIDATION_FAILED", "CALL_LIMIT",
                    "STALE_SOURCE")
# Review admission has no count or size cap — every source of a Review is
# kept (a source is provenance), and a candidate is never dropped for its size. The bounds below are presentation
# bounds (characters / words), each enforced by rejection or a visible cut, never a silent one.
MAX_ANCHORS, MAX_COMMENT, MAX_REVIEW_COMMENT, MAX_REVIEW_WORDS = 8, 500, 600, 90
# How many admitted Reviews are sent to the ReviewAgent (a presentation-service budget: the others are CALL_LIMIT,
# every Review kept, its status unchanged). Counts Reviews sent, not model calls (each may take a format retry).
MAX_REVIEW_AGENT_CALLS = 20
# The excerpts a Review's params carry (presentation; the full records stay in the run's details): supporting facts
# of a value, a draft's uncertainties in its comment, an unclassified decision in its comment (characters).
MAX_PARAM_FACTS, MAX_DRAFT_UNCERTAINTIES, MAX_DECISION_EXCERPT = 3, 2, 300

SELECTION_BASES = ("BEST_EFFORT", "NOMINATION_REVISION", "LINKER_DEGRADED_EXACT_LABEL", "DRAFT_FALLBACK")
# UNRESOLVED_TARGET: an open VACUOUS_TARGET left the constraint with no artifact — the target is unsettled, and
# no Assumption chose it (a Review without an Assumption).
STRATEGIES = ("T1", "T1b", "T2", "T3", "T4", "GLOBAL_TYPED_NODES_FALLBACK", "UNRESOLVED_TARGET")
VALUE_BASES = ("RESOLVED_GAP_VALUE", "UNWRITTEN_BOOLEAN", "DRAFT_VALUE")
# UNAUTHORIZED_MENTION — a mention the final reading still reports as a MISSING_TERM gap, with no artifact
# for the constraint (a Review without an Assumption). OPEN_GAP — the constraint ends in a semantic gap of another kind
# with no artifact. LINKER_DEGRADED was retired: a Linker failure is operational, never a semantic Review.
MENTION_REASONS = ("LINKED_PROPERTY_UNUSED", "UNRESOLVED_MENTION_DISMISSED", "UNAUTHORIZED_MENTION")
INTERPRETATION_REASONS = ("AUTOMATIC_ALTERNATIVE", "UNSETTLED_GAP", "DETERMINISTIC_FALLBACK", "BEST_EFFORT_DRAFT",
                          "VACUOUS_CONFIGURED_TARGET", "OPEN_GAP")
# What an admitted Review stands on (``source_kind``), and why a candidate was not admitted (``suppression``).
SOURCE_KINDS = ("ASSUMPTION", "DRAFT", "GAP", "CONFIGURED_TARGET", "IMPLEMENTATION", "REVIEW_REASON")
SUPPRESSIONS = ("RESOLVED", "SUPERSEDED", "IMMATERIAL", "DERIVATIVE_DUPLICATE", "DUPLICATE", "INTERNAL_FAILURE")
FAILED_CHECKS = ("VALIDATOR_FAILED", "CRITIC_REJECTED", "NOT_SEMANTICALLY_VERIFIED", "CORRECTION_EXHAUSTED",
                 "EARLIER_VERSION_SELECTED")
DATATYPES = ("STRING", "INTEGER", "DECIMAL", "BOOLEAN", "DATE", "DATETIME")
TARGET_KINDS = ("CLASS", "NODE", "SUBJECTS_OF", "OBJECTS_OF")
# GENERATED_WITHOUT_IR: produced by the ablation workflows only (``text2shacl.generation.ir_free``).
_GENERATION_MODES = ("COMPILED_CORE", "COMPILED_SPARQL", "SYNTHESIZED_FROM_REQUIREMENT", "GENERATED_WITHOUT_IR")
_CRITIC_AXES = ("TARGET", "PATHS", "VALUES", "DIRECTION", "QUANTIFICATION", "EXISTENCE", "VACUITY", "EQUALITY",
                "NEGATION", "LOGICAL_SCOPE", "ADDED_CONDITIONS", "CONDITION_COVERAGE")
# Standard terms a Review may name although no catalog lists them: the fallback terms and the T5 target.
STANDARD_TERMS = frozenset({str(RDF.value), str(RDFS.Resource), str(RDF.type), str(OWL.Thing)})
_STANDARD_NAMESPACES = (str(RDF), str(RDFS), str(OWL), str(XSD), str(SH))

# Why an assumption was taken -> the Review kind and the basis or reason code it carries (section 6). Total over
# ASSUMPTION_ORIGINS; never OTHER.
ORIGIN_REVIEWS = {
    "LINKER_DEGRADED_TERM": ("TERM_MAPPING", "LINKER_DEGRADED_EXACT_LABEL"),
    "NOMINATION_REVISION": ("TERM_MAPPING", "NOMINATION_REVISION"),
    "BEST_EFFORT_TERM": ("TERM_MAPPING", "BEST_EFFORT"),
    "FALLBACK_TERM": ("TERM_MAPPING", "DRAFT_FALLBACK"),
    "FALLBACK_PROPERTY": ("TERM_MAPPING", "DRAFT_FALLBACK"),
    "TARGET_BEST_EFFORT": ("TARGET_SELECTION", None),
    "UNWRITTEN_BOOLEAN": ("VALUE_ASSUMPTION", "UNWRITTEN_BOOLEAN"),
    "RESOLVED_GAP_VALUE": ("VALUE_ASSUMPTION", "RESOLVED_GAP_VALUE"),
    "DRAFT_VALUE": ("VALUE_ASSUMPTION", "DRAFT_VALUE"),
    "DISMISSED_UNRESOLVED_MENTION": ("UNREPRESENTED_MENTION", "UNRESOLVED_MENTION_DISMISSED"),
    "UNUSED_LINKED_PROPERTY": ("UNREPRESENTED_MENTION", "LINKED_PROPERTY_UNUSED"),
    "UNSETTLED_GAP": ("INTERPRETATION", "UNSETTLED_GAP"),
    "AUTOMATIC_ALTERNATIVE": ("INTERPRETATION", "AUTOMATIC_ALTERNATIVE"),
}
assert set(ORIGIN_REVIEWS) == set(ASSUMPTION_ORIGINS)
# exactly the origins whose Review is an omitted mention are recorded as omitted semantics.
assert {o for o, (kind, _) in ORIGIN_REVIEWS.items() if kind == "UNREPRESENTED_MENTION"} == set(OMITTED_SEMANTICS_ORIGINS)

# Every review_reason stage the pipeline writes (section 5): IMPLEMENTATION evidence of an UNVERIFIED_IMPLEMENTATION
# Review, DUPLICATE of a structured source, or a WARNING / OPERATIONAL reason that never becomes a Review.
_REASON_STAGES = {
    "VALIDATOR": "IMPLEMENTATION", "CRITIC": "IMPLEMENTATION", "CORRECTOR": "IMPLEMENTATION",
    "BEST_ARTIFACT": "IMPLEMENTATION", "HITL_DRAFT_FALLBACK": "DUPLICATE",
    "FINAL_VALIDATION": "WARNING", "SHACL_PROFILE": "WARNING", "DECOMPOSITION": "WARNING",
    "SYSTEM": "WARNING", "INTEGRATION": "WARNING", "STRUCTURE": "OPERATIONAL", "GENERATION": "OPERATIONAL",
    "GROUNDING": "OPERATIONAL", "LINKING": "OPERATIONAL", "TARGET_SELECTION": "OPERATIONAL", "CONTEXT": "OPERATIONAL",
    "PLANNING": "OPERATIONAL", "DIRECT_SYNTHESIS": "OPERATIONAL",
    "CORRECTION": "OPERATIONAL", "VALIDATION": "OPERATIONAL", "CRITIQUE": "OPERATIONAL",
    "AUTOMATIC_CHECKS": "OPERATIONAL", "EXECUTION": "OPERATIONAL",
    # A synthesis that failed (a draft's normal-path outcome) is operational: it was an unclassified OTHER.
    "SYNTHESIS": "OPERATIONAL",
}
_COMPLETION_REASONS = {"semantic_assumption": "DUPLICATE", "external_term_not_in_ontology": "WARNING",
                       # The reason of an omitted mention (the UNREPRESENTED_MENTION Review's own duplicate).
                       "unrepresented_mention": "DUPLICATE",
                       # The reason of a Review without an Assumption (the configured target's vacuity).
                       "vacuous_configured_target": "DUPLICATE",
                       "unrecorded_material_decisions": "WARNING",
                       # A CLOSED shape whose requirement inventory the records show may be incomplete.
                       "closed_inventory_incomplete": "WARNING",
                       # A later check set the approved artifact aside: why a draft or another version is there.
                       "approved_artifact_invalidated": "OPERATIONAL"}


def classify_reason(stage: str, code: str) -> Optional[str]:
    """IMPLEMENTATION, DUPLICATE, WARNING, OPERATIONAL, or None for a reason no table knows (it becomes OTHER)."""
    if stage == "COMPLETION":
        return _COMPLETION_REASONS.get(code)
    return _REASON_STAGES.get(stage)


# -- the schemas -------------------------------------------------------------------------------------------------

class _Context:
    def __init__(self, constraint_text, known_terms):
        self.text, self.known = constraint_text or "", set(known_terms or ()) | STANDARD_TERMS


def _fail(message):
    raise ValueError(message)


def _text(value, bound=200, nullable=False):
    if nullable and value is None:
        return
    if not isinstance(value, str) or not value.strip() or len(value) > bound:
        _fail("expected bounded non-empty text")


def _enum(values):
    def check(value, context):
        if value not in values:
            _fail(f"{value!r} is not one of {values}")
    return check


def _true(value, context):
    if value is not True:
        _fail("a flag is true or absent")


def _term(value, context):
    if not isinstance(value, dict) or set(value) != {"iri", "label"}:
        _fail("a term is {iri, label}")
    _text(value["iri"], 1000)
    _text(value["label"], 200, nullable=True)
    if value["iri"] not in context.known:
        _fail("a term must be a catalog term or standard vocabulary")


def _terms(value, context):
    if not isinstance(value, list) or not 1 <= len(value) <= 3:
        _fail("one to three terms")
    for item in value:
        _term(item, context)
    if len({t["iri"] for t in value}) != len(value):
        _fail("terms repeat")


# an unresolved mention's gap
# Review lists bounded ontology suggestions (``candidates``, none selected; display only, never authority) and is also
# admitted beside a HITL draft, so a partial draft never hides the obligation it leaves out. False restores the
# legacy admission exactly, for comparisons with older captured trees (tests/support/best_effort_neutral.py).
GAP_SUGGESTIONS = True


def _linker():
    """The linker's owner (the agent module), imported when a gap Review is built or checked: this module never uses
    the linker core module directly (tests/unit/understanding/test_ontology_linker.py, isolation)."""
    from text2shacl.understanding.linking import node as ontology_linker
    return ontology_linker


def _candidates(value, context):
    if not isinstance(value, list) or len(value) > _linker().MAX_COMPLETION_CANDIDATES:
        _fail("candidates exceed the completion display bound")
    for item in value:
        _term(item, context)
    if len({t["iri"] for t in value}) != len(value):
        _fail("candidates repeat")


def _candidate_total(value, context):
    if type(value) is not int or value <= _linker().MAX_COMPLETION_CANDIDATES:
        _fail("candidates_total must disclose truncation")


def _mention(value, context):
    if not isinstance(value, dict) or set(value) != {"mention_id", "text"}:
        _fail("a mention is {mention_id, text}")
    _text(value["mention_id"], 100, nullable=True)
    _text(value["text"])
    if value["text"] not in context.text:
        _fail("a mention is written in the constraint")


def _phrase(value, context):
    _text(value)
    if value not in context.text:
        _fail("a phrase is written in the constraint")


def _value(value, context):
    if not isinstance(value, dict) or set(value) != {"lexical_form", "datatype"}:
        _fail("a value is {lexical_form, datatype}")
    _text(value["lexical_form"])
    if value["datatype"] not in DATATYPES:
        _fail("unknown datatype")


def _target(value, context):
    if not isinstance(value, dict) or set(value) != {"kind", "iri", "label"} or value["kind"] not in TARGET_KINDS:
        _fail("a target is {kind, iri, label}")
    _term({"iri": value["iri"], "label": value["label"]}, context)


def _evidence(value, context):
    if not isinstance(value, list) or not 1 <= len(value) <= 3:
        _fail("one to three facts")
    for item in value:
        if not isinstance(item, dict) or set(item) != {"fact_id", "text"}:
            _fail("a fact is {fact_id, text}")
        _text(item["fact_id"], 100)
        _text(item["text"], 300)


def _alternative(value, context):
    if not isinstance(value, dict) or set(value) != {"alternative_id", "count", "meaning_sha256"} \
            or not re.fullmatch(r"I[1-4]", str(value["alternative_id"])) \
            or not re.fullmatch(r"[a-f0-9]{64}", str(value["meaning_sha256"])) \
            or not (value["count"] is None or type(value["count"]) is int and 2 <= value["count"] <= 4):
        _fail("an alternative is {alternative_id: I1..I4, count: 2..4 | null, meaning_sha256}")


def _list_of(values, low=1, high=None):
    def check(value, context):
        if not isinstance(value, list) or not low <= len(value) <= (high or len(values)) or len(set(value)) != len(value) \
                or any(item not in values for item in value):
            _fail(f"a list of distinct values of {values}")
    return check


def _codes(value, context):
    if not isinstance(value, list) or not value or any(
            not isinstance(c, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", c) for c in value) \
            or len(set(value)) != len(value):
        _fail("at least one distinct check code")


def _version(value, context):
    if not isinstance(value, dict) or set(value) != {"version", "of"} or any(type(v) is not int or v < 1 for v in value.values()):
        _fail("a version is {version, of}")


_SOURCE = _enum(SOURCES)
SCHEMAS = {
    "TERM_MAPPING": ({"selected_term": _term, "role": _enum(("property", "class", "individual")),
                      "selection_basis": _enum(SELECTION_BASES), "source": _SOURCE},
                     {"mention": _mention, "alternatives": _terms, "declined_interaction": _true, "standard_fallback": _true}),
    "TARGET_SELECTION": ({"target": _target, "strategy": _enum(STRATEGIES), "source": _SOURCE},
                         {"declined_interaction": _true}),
    "VALUE_ASSUMPTION": ({"value": _value, "value_basis": _enum(VALUE_BASES), "source": _SOURCE},
                         {"phrase": _phrase, "evidence": _evidence, "declined_interaction": _true}),
    "UNREPRESENTED_MENTION": ({"mention": _mention, "reason": _enum(MENTION_REASONS)}, {"linked_term": _term,
                               "candidates": _candidates, "candidates_total": _candidate_total}),
    "INTERPRETATION": ({"reason": _enum(INTERPRETATION_REASONS), "source": _SOURCE},
                       {"alternative": _alternative, "gap_kind": _enum(tuple(k for k in GAP_KINDS if k != "VACUOUS_TARGET")),
                        "property": _term, "phrase": _phrase, "declined_interaction": _true,
                        "settled_term_objected": _mention}),
    "UNVERIFIED_IMPLEMENTATION": ({"failed_checks": _list_of(FAILED_CHECKS), "implementation": _enum(("CORE", "SPARQL")),
                                   "generation_mode": _enum(_GENERATION_MODES)},
                                  {"critic_axes": _list_of(_CRITIC_AXES), "validator_codes": _codes,
                                   "selected_version": _version}),
    "OTHER": ({}, {}),
}
# Parameters some reasons require and every other reason forbids: {kind: {parameter: reasons}}.
_CONDITIONAL = {
    "INTERPRETATION": {"alternative": ("AUTOMATIC_ALTERNATIVE",), "gap_kind": ("UNSETTLED_GAP", "OPEN_GAP"),
                       "property": ("DETERMINISTIC_FALLBACK",)},
    "UNREPRESENTED_MENTION": {"linked_term": ("LINKED_PROPERTY_UNUSED",)},
}


def validate_params(kind: str, params: Mapping[str, Any], *, constraint_text: str, known_terms: Iterable[str]) -> None:
    if kind not in SCHEMAS:
        _fail(f"unknown Review kind {kind!r}")
    if not isinstance(params, dict):
        _fail("params is an object")
    required, optional = SCHEMAS[kind]
    if not set(required) <= set(params) <= set(required) | set(optional):
        _fail(f"{kind} params must be exactly its schema: {sorted(set(params) ^ set(required) - set(optional))}")
    if kind == "UNREPRESENTED_MENTION":
        if any(k in params for k in ("candidates", "candidates_total")) and params.get("reason") != "UNAUTHORIZED_MENTION":
            _fail("suggestions are only for unauthorized mentions")
        if "candidates_total" in params and len(params.get("candidates", [])) != _linker().MAX_COMPLETION_CANDIDATES:
            _fail("truncation requires a full bounded candidate list")
    context = _Context(constraint_text, known_terms)
    for name, value in params.items():
        (required.get(name) or optional[name])(value, context)
    for name, reasons in _CONDITIONAL.get(kind, {}).items():
        if (params.get("reason") in reasons) != (name in params):
            _fail(f"{name} is required for {'/'.join(reasons)} and forbidden otherwise")


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def decision_key(kind: str, params: Mapping[str, Any], sources: Sequence[Mapping[str, str]] = ()) -> list:
    """The semantic decision of a Review (section 11): never its comment, anchors or wording."""
    mention = params.get("mention") or {}

    def iri(name):
        return (params.get(name) or {}).get("iri") if isinstance(params.get(name), dict) else params.get(name)
    if kind == "TERM_MAPPING":
        return [iri("selected_term"), params.get("role"), mention.get("mention_id") or mention.get("text")]
    if kind == "TARGET_SELECTION":
        return [(params.get("target") or {}).get("kind"), (params.get("target") or {}).get("iri")]
    if kind == "VALUE_ASSUMPTION":
        return [(params.get("value") or {}).get("lexical_form"), (params.get("value") or {}).get("datatype")]
    if kind == "UNREPRESENTED_MENTION":
        return [mention.get("mention_id") or mention.get("text")]
    if kind == "INTERPRETATION":
        alternative = params.get("alternative") or {}
        key = [params.get("reason"), alternative.get("alternative_id"), alternative.get("meaning_sha256"),
               params.get("gap_kind"), params.get("phrase")]
        if params.get("reason") == "OPEN_GAP":  # One open question per gap id (its parameter is part of it)
            key.append(next((s["ref"] for s in sources if s["type"] == "grounding"), None))
        return key
    if kind == "UNVERIFIED_IMPLEMENTATION":
        return []
    return [sources[0]["ref"] if sources else None]


def issue_key(constraint_id: str, kind: str, params: Mapping[str, Any], sources: Sequence[Mapping[str, str]] = ()) -> str:
    return hashlib.sha256(_canonical({"constraint_id": constraint_id, "kind": kind,
                                      "decision_key": decision_key(kind, params, sources)}).encode()).hexdigest()


def _classified(source, assumption_origins) -> bool:
    """Whether a specific kind covers this source (section 8): then OTHER may not stand for it."""
    if source["type"] == "assumption":
        return (assumption_origins or {}).get(source["ref"]) in ORIGIN_REVIEWS
    if source["type"] == "review_reason":
        stage, _, code = source["ref"].partition("/")
        return classify_reason(stage, code) is not None
    return True


def validate_review_candidate(candidate, *, constraint_text: str, known_terms: Iterable[str],
                              assumption_origins: Optional[Mapping[str, Optional[str]]] = None):
    """The candidate itself, or ValueError (section 7)."""
    keys = {"candidate_id", "constraint_id", "kind", "params", "comment", "sources", "issue_key"}
    if not isinstance(candidate, dict) or set(candidate) != keys:
        _fail("a candidate has exactly its seven fields")
    cid = candidate["constraint_id"]
    if not isinstance(cid, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", cid) \
            or not re.fullmatch(rf"RC:{re.escape(cid)}:[1-9][0-9]*", str(candidate["candidate_id"])):
        _fail("candidate identity")
    kind = candidate["kind"]
    validate_params(kind, candidate["params"], constraint_text=constraint_text, known_terms=known_terms)
    comment = candidate["comment"]
    if comment is not None and (not isinstance(comment, str) or not comment.strip() or len(comment) > MAX_COMMENT
                                or re.search(r"[\x00-\x1f\x7f]", comment)):
        _fail("a comment is a single bounded line")
    sources = candidate["sources"]
    if not isinstance(sources, list) or not sources or any(
            not isinstance(s, dict) or set(s) != {"type", "ref"} or s["type"] not in SOURCE_TYPES
            or not isinstance(s["ref"], str) or not 0 < len(s["ref"]) <= 200 for s in sources):
        _fail("sources: at least one typed ref")
    if kind == "OTHER":
        if comment is None:
            _fail("OTHER requires its comment")
        if any(_classified(s, assumption_origins) for s in sources):
            _fail("OTHER cannot stand for a source a specific kind classifies")
    if candidate["issue_key"] != issue_key(cid, kind, candidate["params"], sources):
        _fail("issue_key mismatch")
    return candidate


# -- text: the internal comment, the final comment ----------------------------------------------------------------

_ANGLE_IRI = re.compile(r"<([^<>\s]+)>")
_BARE_IRI = re.compile(r"\b(?:[a-zA-Z][a-zA-Z0-9+.-]*://|urn:)[^\s<>\"'`]+")
_QNAME = re.compile(r"(?<![\w:/#<])([A-Za-z][\w-]*):([A-Za-z_](?:[\w.-]*\w)?)")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w])")


def _bare(match) -> str:
    return match.group(0).rstrip(".,;:!?)")


def sanitize_comment(text: Optional[str], allowed_iris: Iterable[str]) -> Optional[str]:
    """An internal comment as data (section 4): one line, IRIs outside ``allowed_iris`` replaced by [term], bounded."""
    if text is None:
        return None
    allowed = set(allowed_iris)
    line = re.sub(r"[\x00-\x1f\x7f]", " ", str(text))
    line = _ANGLE_IRI.sub(lambda m: m.group(0) if m.group(1) in allowed else "[term]", line)

    def bare(match):
        iri = _bare(match)
        return match.group(0) if iri in allowed else "[term]" + match.group(0)[len(iri):]
    line = _BARE_IRI.sub(bare, line)
    line = re.sub(r"\s+", " ", line).strip()
    if len(line) > MAX_COMMENT:
        line = line[:MAX_COMMENT - 3].rsplit(" ", 1)[0] + "..."
    return line or None


def numbers_of(*values) -> set:
    """Every number written in digits in these values (strings, or any JSON value's leaves)."""
    found = set()

    def visit(value):
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item)
        elif isinstance(value, bool) or value is None:
            return
        else:
            found.update(_canonical_number(n) for n in _NUMBER.findall(_without_iris(str(value))))
    for value in values:
        visit(value)
    return found


def _canonical_number(text: str) -> str:
    try:
        from decimal import Decimal
        return format(Decimal(text).normalize(), "f")
    except Exception:
        return text


def _without_iris(text: str) -> str:
    return _QNAME.sub(" ", _BARE_IRI.sub(" ", _ANGLE_IRI.sub(" ", text)))


def _standard(iri: str) -> bool:
    return iri.startswith(_STANDARD_NAMESPACES)


def validate_review_comment(text, *, allowed_iris: Iterable[str], allowed_numbers: Iterable[str],
                            prefixes: Mapping[str, str]) -> str:
    """A final Review comment, trimmed, or ValueError (section 12): bounded, one line, and naming only the terms and
    numbers its input holds. It does not try to prove the prose correct."""
    if not isinstance(text, str) or not text.strip():
        _fail("empty comment")
    text = text.strip()
    if len(text) > MAX_REVIEW_COMMENT or len(text.split()) > MAX_REVIEW_WORDS:
        _fail("comment too long")
    if re.search(r"[\x00-\x1f\x7f]", text):
        _fail("control characters")
    allowed = set(allowed_iris)
    named = [m.group(1) for m in _ANGLE_IRI.finditer(text)] + [_bare(m) for m in _BARE_IRI.finditer(_ANGLE_IRI.sub(" ", text))]
    for prefix, local in _QNAME.findall(_BARE_IRI.sub(" ", _ANGLE_IRI.sub(" ", text))):
        if prefix in prefixes:
            named.append(prefixes[prefix] + local)
    for iri in named:
        if iri not in allowed and not _standard(iri):
            _fail(f"unsupported term {iri}")
    numbers = {_canonical_number(n) for n in allowed_numbers}
    for number in _NUMBER.findall(_without_iris(text)):
        if _canonical_number(number) not in numbers:
            _fail(f"unsupported number {number}")
    return text


# -- the deterministic templates (section 13) -------------------------------------------------------------------------

def compact(iri: str, prefixes: Mapping[str, str]) -> str:
    best = max(((p, n) for p, n in prefixes.items() if iri.startswith(n) and re.fullmatch(r"[A-Za-z_][\w.-]*[\w]|[A-Za-z_]",
                                                                                            iri[len(n):] or "-")),
               key=lambda pair: len(pair[1]), default=None)
    return f"{best[0]}:{iri[len(best[1]):]}" if best else f"<{iri}>"


def _named(term, prefixes) -> str:
    name = compact(term["iri"], prefixes)
    label = term.get("label")
    return f'{name} ("{label}")' if label and label.casefold() != name.split(":")[-1].casefold() else name


_BASES = {"BEST_EFFORT": "the closest available term, chosen automatically",
          "NOMINATION_REVISION": "a term only the semantic reading suggested",
          "LINKER_DEGRADED_EXACT_LABEL": "an exact label match after ontology linking failed",
          "DRAFT_FALLBACK": "a fallback term of a best-effort draft"}
_STRATEGIES = {"T1": "a class the constraint mentions", "T1b": "an individual the constraint mentions",
               "T2": "the single declared domain of a linked property", "T3": "the subjects of a linked property",
               "T4": "a class matching the constraint's subject", "GLOBAL_TYPED_NODES_FALLBACK": "every typed node, as a last resort",
               "UNRESOLVED_TARGET": "a target that makes the constraint hold for every node it selects, so no shape was produced"}
_TARGET_PHRASES = {"CLASS": "instances of {}", "NODE": "the node {}", "SUBJECTS_OF": "subjects of {}", "OBJECTS_OF": "objects of {}"}
_VALUE_BASES = {"RESOLVED_GAP_VALUE": "the constraint writes no value", "UNWRITTEN_BOOLEAN": "the constraint does not write it",
                "DRAFT_VALUE": "assumed by a best-effort draft"}
_CHECKS = {"VALIDATOR_FAILED": "the validator reported failures", "CRITIC_REJECTED": "the semantic critic rejected it",
           "NOT_SEMANTICALLY_VERIFIED": "its meaning could not be verified", "CORRECTION_EXHAUSTED": "corrections were exhausted",
           "EARLIER_VERSION_SELECTED": "an earlier version was kept"}
_GAPS = {"MISSING_TERM": "a missing term", "MISSING_VALUE": "a missing value", "AMBIGUOUS_INTERPRETATION": "an ambiguous reading"}
_COMPONENTS = {str(SH.minInclusive): "the inclusive minimum", str(SH.maxInclusive): "the inclusive maximum",
               str(SH.minExclusive): "the exclusive minimum", str(SH.maxExclusive): "the exclusive maximum",
               str(SH.minCount): "the minimum count", str(SH.maxCount): "the maximum count",
               str(SH.hasValue): "the required value", str(SH["in"]): "an allowed value",
               str(SH.minLength): "the minimum length", str(SH.maxLength): "the maximum length"}


def fallback_comment(kind: str, params: Mapping[str, Any], anchors: Sequence[Mapping[str, Any]], *,
                     prefixes: Mapping[str, str], comment: Optional[str] = None) -> str:
    """The Review's comment when no model words it: a pure function of the typed params and anchors."""
    p = params
    if kind == "TERM_MAPPING":
        term = _named(p["selected_term"], prefixes)
        mention = (p.get("mention") or {}).get("text")
        if p.get("standard_fallback"):
            text = f"The ontology has no {p['role']} for " + (f'"{mention}"' if mention else "this constraint") + \
                   f", so the generic {term} is used."
        elif mention:
            text = f'{term} was selected for "{mention}" ({_BASES[p["selection_basis"]]}).'
        else:
            text = f"{term} was added as the {p['role']} the shape checks ({_BASES[p['selection_basis']]})."
        if p.get("alternatives"):
            text += " Other candidates considered: " + ", ".join(_named(t, prefixes) for t in p["alternatives"]) + "."
        if p.get("declined_interaction"):
            text += " The question about it was declined, so it was chosen automatically."
        return text + " Review this mapping if a more specific term is intended."
    if kind == "TARGET_SELECTION":
        target = _TARGET_PHRASES[p["target"]["kind"]].format(_named(p["target"], prefixes))
        text = f"The shape applies to {target} ({_STRATEGIES[p['strategy']]})."
        if p.get("declined_interaction"):
            text += " The question about the target was declined, so it was chosen automatically."
        return text + " Confirm that this target matches the intended scope."
    if kind == "VALUE_ASSUMPTION":
        value = p["value"]
        text = f"The value {value['lexical_form']} ({value['datatype'].lower()}) was assumed" + \
               (f' for "{p["phrase"]}"' if p.get("phrase") else "") + f" ({_VALUE_BASES[p['value_basis']]})"
        role = next((_COMPONENTS[a["predicate"]] for a in anchors if a.get("predicate") in _COMPONENTS), None)
        text += f", used as {role}." if role else "."
        if p.get("declined_interaction"):
            text += " The question about it was declined, so it was chosen automatically."
        return text + " Check whether this assumed value is appropriate."
    if kind == "UNREPRESENTED_MENTION":
        if p["reason"] == "UNAUTHORIZED_MENTION":
            text = f'No ontology term with evidence of meaning was found for "{p["mention"]["text"]}".'
            if p.get("candidates"):
                text += " Suggestions, none selected: " + ", ".join(_named(t, prefixes) for t in p["candidates"]) + "."
                if p.get("candidates_total"):
                    text += f' Showing {len(p["candidates"])} of {p["candidates_total"]} suggestions.'
            return text
        linked = f", linked to {_named(p['linked_term'], prefixes)}," if p.get("linked_term") else ""
        return f'The shape does not enforce "{p["mention"]["text"]}"{linked} from the constraint text. ' \
               "Check whether this part of the requirement must be enforced."
    if kind == "INTERPRETATION":
        reason = p["reason"]
        if reason == "AUTOMATIC_ALTERNATIVE":
            count = p["alternative"]["count"]
            text = f"The constraint can be read in {count if count else 'several'} ways; reading " \
                   f"{p['alternative']['alternative_id']} was chosen automatically. Confirm that the shape matches the " \
                   "intended meaning."
        elif reason == "DETERMINISTIC_FALLBACK":
            text = f"Only the presence or absence of {_named(p['property'], prefixes)} is checked; other conditions in " \
                   "the text are not enforced. Review the shape against the requirement."
        elif reason == "BEST_EFFORT_DRAFT":
            text = "This shape is a best-effort draft written when the normal path produced none; check it against the " \
                   "requirement before use."
        elif reason == "UNSETTLED_GAP":
            text = f"An uncertainty about this constraint ({_GAPS[p['gap_kind']]}) was never settled; check the shape " \
                   "against the requirement."
        elif reason == "VACUOUS_CONFIGURED_TARGET":
            text = "With the configured target, this existence test holds for every selected node; check that the " \
                   "target is the intended one."
        else:  # OPEN_GAP
            text = f"No shape was produced for this constraint: {_GAPS[p['gap_kind']]} was never settled. Clarify the " \
                   "requirement to generate it."
        if p.get("settled_term_objected"):
            text += f' The person\'s term for "{p["settled_term_objected"]["text"]}" was kept although the reading ' \
                    "reported it as unsuitable."
        if p.get("declined_interaction"):
            text += " The question was declined, so this was decided automatically."
        return text
    if kind == "UNVERIFIED_IMPLEMENTATION":
        checks = "; ".join(_CHECKS[c] for c in p["failed_checks"])
        axes = f"; critic axes: {', '.join(a.lower() for a in p['critic_axes'])}" if p.get("critic_axes") else ""
        return f"Text2SHACL's automatic checks did not confirm that this shape implements the constraint ({checks}{axes}). " \
               "Review it before use."
    return clip_prose(f"Review note: {comment or 'an unclassified issue was recorded.'}", MAX_REVIEW_COMMENT)


# -- candidates from the run's records (section 5) ----------------------------------------------------------------

def _by_id(state, key) -> Dict[str, dict]:
    return {item["constraint_id"]: item for item in state.get(key) or []}


class _Records:
    """Read-only views of the state a candidate needs."""

    def __init__(self, state):
        self.state = state
        self.constraints = _by_id(state, "constraints")
        self.linking = _by_id(state, "ontology_linking_results")
        self.groundings = _by_id(state, "semantic_groundings")
        self.contexts = _by_id(state, "ontology_contexts")
        self.critiques = _by_id(state, "constraint_critiques")
        self.validations = _by_id(state, "constraint_validations")
        self.corrections = _by_id(state, "constraint_corrections")
        self.drafts = _by_id(state, "hitl_drafts")
        self.selections = _by_id(state, "ontology_target_selections")
        self.failures = {f["constraint_id"] for f in state.get("constraint_execution_failures") or []}
        graph = state.get("ontology_graph")
        self.graph = graph if isinstance(graph, Graph) else Graph()
        # The terms a Review may name: every term the run's ontology declares, plus the standard ones.
        self.known = {str(s) for s in self.graph.subjects() if isinstance(s, URIRef)}

    def text(self, cid) -> str:
        return (self.constraints.get(cid) or {}).get("text") or ""

    def label(self, iri) -> Optional[str]:
        value = self.graph.value(URIRef(iri), RDFS.label) if iri else None
        return clip_prose(str(value), 200) if value is not None and str(value).strip() else None

    def term(self, iri) -> dict:
        return {"iri": iri, "label": self.label(iri)}

    def mention(self, cid, mention_id) -> Optional[dict]:
        linking = self.linking.get(cid) or {}
        found = next((m for m in linking.get("mentions") or () if m["mention_id"] == mention_id), None)
        if found is None or not found["text"] or found["text"] not in self.text(cid) or len(found["text"]) > 200:
            return None
        return {"mention_id": mention_id, "text": found["text"]}

    def active_link(self, cid, mention_id) -> Optional[dict]:
        linking = self.linking.get(cid) or {}
        return next((l for l in linking.get("links") or () if l["mention_id"] == mention_id), None)

    def declined(self, cid, question) -> bool:
        """Whether a person declined the question ``question`` (a gap id) of ``cid``: then it was decided automatically."""
        bindings = self.state.get("semantic_interaction_bindings") or {}
        return any(h["constraint_id"] == cid and h.get("action") == "decline"
                   and (bindings.get(h["interaction_id"]) or {}).get("gap_id") == question
                   for h in self.state.get("interaction_history") or [])


def _gap_key(gap_id: str) -> Tuple[Optional[str], Optional[str]]:
    """(kind, key) of a code-made gap id "G:<cid>:<kind>:<key>"."""
    parts = str(gap_id).split(":", 3)
    return (parts[2], parts[3]) if len(parts) == 4 else (None, None)


def _assumption_candidate(records, assumption, item) -> dict:
    cid, decision, basis = assumption["constraint_id"], assumption["decision"], assumption.get("basis") or {}
    origin = basis.get("origin")
    sources = [{"type": "assumption", "ref": assumption["assumption_id"]}]
    if origin not in ORIGIN_REVIEWS:
        comment = sanitize_comment(f"An unclassified {assumption['kind']} assumption was recorded: "
                                   f"{clip_prose(_canonical(decision), MAX_DECISION_EXCERPT)}", ())
        return {"constraint_id": cid, "kind": "OTHER", "params": {}, "comment": comment, "sources": sources}
    kind, code = ORIGIN_REVIEWS[origin]
    declined = {"declined_interaction": True} if basis.get("declined_interaction") else {}
    comment, params = None, {}
    if kind == "TERM_MAPPING":
        chosen = decision["term"]
        mention = records.mention(cid, chosen.get("mention_id")) if chosen.get("mention_id") else None
        alternatives = [records.term(iri) for iri in basis.get("alternatives") or () if iri in records.known | STANDARD_TERMS]
        params = {"selected_term": records.term(chosen["iri"]), "role": chosen["role"], "selection_basis": code,
                  "source": assumption["source"], **({"mention": mention} if mention else {}),
                  **({"alternatives": alternatives[:3]} if alternatives else {}), **declined,
                  **({"standard_fallback": True} if chosen["iri"] in (str(RDF.value), str(RDFS.Resource)) else {})}
        comment = basis.get("detail")
    elif kind == "TARGET_SELECTION":
        target = decision["target"]
        params = {"target": {"kind": target["kind"], "iri": target["iri"], "label": records.label(target["iri"])},
                  "strategy": target["strategy"], "source": assumption["source"], **declined}
    elif kind == "VALUE_ASSUMPTION":
        facts = {f["fact_id"]: f for f in (records.contexts.get(cid) or {}).get("facts") or ()}
        evidence = [{"fact_id": fid, "text": _fact_text(records, facts[fid])} for fid in basis.get("fact_ids") or ()
                    if fid in facts][:MAX_PARAM_FACTS]
        params = {"value": {"lexical_form": str(decision["value"]["lexical_form"]), "datatype": decision["value"]["datatype"]},
                  "value_basis": code, "source": assumption["source"], **({"evidence": evidence} if evidence else {}),
                  **declined}
    elif kind == "UNREPRESENTED_MENTION":
        _, mention_id = _gap_key(assumption["gap_id"])
        mention = records.mention(cid, mention_id) or {"mention_id": None, "text": ""}
        link = records.active_link(cid, mention_id)
        params = {"mention": mention, "reason": code}
        if code == "LINKED_PROPERTY_UNUSED":
            params["linked_term"] = records.term(link["uri"]) if link and link.get("uri") else {"iri": "", "label": None}
    else:
        params = {"reason": code, "source": assumption["source"], **declined}
        if code == "AUTOMATIC_ALTERNATIVE":
            params["alternative"] = {"alternative_id": decision["alternative_id"], "count": None,
                                     "meaning_sha256": basis.get("meaning_sha256") or decision["expression_sha256"]}
        elif code == "UNSETTLED_GAP":
            gap_kind, _ = _gap_key(assumption["gap_id"])
            params["gap_kind"] = gap_kind
        comment = decision.get("detail")
    if kind == "TERM_MAPPING":
        sources += _revision_sources(records, cid, params)
    return {"constraint_id": cid, "kind": kind, "params": params, "comment": comment, "sources": sources}


def _fact_text(records, fact) -> str:
    def name(value):
        return records.label(value) or str(value).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    obj = fact.get("object") or fact.get("value") or "an expression"
    return clip_prose(f"{name(fact['subject'])} {str(fact['predicate']).rsplit('#', 1)[-1].rsplit('/', 1)[-1]} "
                      f"{name(obj)}", 300)


def _r4_property(item) -> Optional[str]:
    graph = ((item or {}).get("artifact") or {}).get("graph")
    if not isinstance(graph, Graph):
        return None
    return next((str(o) for o in graph.objects(None, SH.path) if isinstance(o, URIRef)), None)


def _settled_objection(records, cid):
    for index, record in enumerate(records.state.get("link_revision_log") or []):
        if record["constraint_id"] == cid and record["status"] == "REFUSED" and record["reason_code"] == "human_settled":
            mention = records.mention(cid, record.get("mention_id"))
            if mention:
                return mention, index
    return None


def _revision_sources(records, cid, params) -> List[dict]:
    """The Linker revisions behind a TERM_MAPPING: same constraint and mention, their new link still in force with the
    selected term. A superseded record explains nothing in the emitted Shape."""
    found = []
    mention_id = (params.get("mention") or {}).get("mention_id")
    links = {l["link_id"]: l for l in (records.linking.get(cid) or {}).get("links") or ()}
    for index, record in enumerate(records.state.get("link_revision_log") or []):
        link = links.get(record.get("new_link_id"))
        if record["constraint_id"] == cid and record["status"] == "REVISED" and record["source"] in ("link_revision", "best_effort") \
                and link and link["uri"] == params["selected_term"]["iri"] and (mention_id is None or record["mention_id"] == mention_id):
            found.append({"type": "link_revision", "ref": f"LR:{index}"})
    return found


_VALID = ("VALID", "VALID_WITH_WARNINGS")
_UNVERIFIED_ENTRY_CODES = {"not_semantically_verified", "not_criticised", "critique_requires_context", "critic_output_invalid",
                           "not_validated", "pending_context"}


def _implementation_candidate(records, item, in_force_sha) -> Optional[dict]:
    """UNVERIFIED_IMPLEMENTATION for an included, not approved, non-draft contribution (section 5)."""
    version = item.get("selected_version") or {}
    if version.get("version") in ("IN_FORCE", "HITL_DRAFT") or item.get("generation_mode") == "HITL_DRAFT_FALLBACK":
        return None
    cid = item["constraint_id"]
    in_force = version.get("query_sha256") == in_force_sha
    checks, sources, axes, codes = [], [{"type": "validation", "ref": cid}], [], []
    reasons = {(r["stage"], r["code"]) for r in item.get("review_reasons") or ()}
    if version.get("validation_status") not in _VALID:
        checks.append("VALIDATOR_FAILED")
        if in_force:
            # Every failing check code (never the first five only); deduplicated, in check order.
            codes = list(dict.fromkeys(c["code"] for c in (records.validations.get(cid) or {}).get("checks") or ()
                                       if c.get("status") == "FAIL"))
    critique = records.critiques.get(cid) or {}
    if in_force and critique.get("status") == "REJECTED":
        checks.append("CRITIC_REJECTED")
        sources.append({"type": "critique", "ref": cid})
        axes = sorted({a["axis"] for a in critique.get("axis_reviews") or () if a.get("verdict") in ("MISMATCH", "UNCLEAR")},
                      key=_CRITIC_AXES.index)
    if any(code in _UNVERIFIED_ENTRY_CODES for _, code in reasons):
        checks.append("NOT_SEMANTICALLY_VERIFIED")
    correction = records.corrections.get(cid) or {}
    if in_force and (correction.get("status") == "FAILED" or any(code in ("correction_exhausted", "correction_failed")
                                                                  for _, code in reasons)):
        checks.append("CORRECTION_EXHAUSTED")
    if not in_force:
        checks.append("EARLIER_VERSION_SELECTED")
    if not checks:
        return None  # only warnings (a profile, a stop): nothing about the meaning to review
    sources += [{"type": "review_reason", "ref": f"{stage}/{code}"} for stage, code in sorted(reasons)
                if classify_reason(stage, code) == "IMPLEMENTATION"]
    artifact = item["artifact"]
    params = {"failed_checks": sorted(set(checks), key=FAILED_CHECKS.index), "implementation": artifact["implementation"],
              "generation_mode": artifact["generation_mode"], **({"critic_axes": axes} if axes else {}),
              **({"validator_codes": codes} if codes else {}),
              **({"selected_version": {"version": version["version"], "of": version["of"]}}
                 if isinstance(version.get("version"), int) and isinstance(version.get("of"), int) else {})}
    comment = next((a.get("detail") for a in critique.get("axis_reviews") or () if in_force and a.get("verdict") == "MISMATCH"
                    and a.get("detail")), None)
    return {"constraint_id": cid, "kind": "UNVERIFIED_IMPLEMENTATION", "params": params, "comment": comment,
            "sources": sources}


def _vacuous(records, cid) -> bool:
    """The configured target makes the decided reading vacuous (a configured decision, not an Assumption)."""
    grounding = records.groundings.get(cid) or {}
    selection = (records.selections.get(cid) or {}).get("selection") or {}
    return selection.get("source") == "configured" and grounding.get("status") in ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED") \
        and vacuous_target(grounding["semantic_constraint"])


def _draft_candidate(records, item) -> Optional[dict]:
    """The Review of an included HITL draft. A fallback draft is not an Assumption, but its reading is the
    unresolved, material uncertainty of what the result holds for the constraint: a Review without an Assumption (its
    source the draft record). One Review per draft: the normal path's stop and the HITL_DRAFT_FALLBACK reasons attach
    as its sources, never a generic second item."""
    if item.get("generation_mode") != "HITL_DRAFT_FALLBACK" or not item.get("included") or item.get("artifact") is None:
        return None
    cid = item["constraint_id"]
    draft = records.drafts.get(cid) or {}
    core = item["artifact"].get("implementation") == "CORE"
    params = {"reason": "DETERMINISTIC_FALLBACK" if core else "BEST_EFFORT_DRAFT",
              "source": "AUTOMATIC_FALLBACK" if core else "MODEL_INFERENCE"}
    if core:
        prop = _r4_property(item)
        params["property"] = records.term(prop) if prop else {"iri": "", "label": None}
        comment = "R4 interprets only presence or prohibition of the first usable property; it leaves out any other " \
                  "condition the text may require."
    else:
        uncertainties = [str(u) for u in draft.get("uncertainties") or []]
        comment = "; ".join([draft.get("summary") or "", *uncertainties[:MAX_DRAFT_UNCERTAINTIES]]) \
            + (f" (+{len(uncertainties) - MAX_DRAFT_UNCERTAINTIES} more uncertainties)"
               if len(uncertainties) > MAX_DRAFT_UNCERTAINTIES else "") or None
    if records.text(cid) and records.declined(cid, gap_id(cid, "AMBIGUOUS_INTERPRETATION", phrase=records.text(cid))):
        params["declined_interaction"] = True
    sources = [{"type": "draft", "ref": cid}]
    objected = _settled_objection(records, cid)
    if objected:
        params["settled_term_objected"], index = objected
        sources.append({"type": "link_revision", "ref": f"LR:{index}"})
    sources += [{"type": "review_reason", "ref": f"{r['stage']}/{r['code']}"[:200]} for r in item.get("review_reasons") or ()
                if r["stage"] == "HITL_DRAFT_FALLBACK"]
    return {"constraint_id": cid, "kind": "INTERPRETATION", "params": params, "comment": comment, "sources": sources}


def _vacuous_candidate(records, item) -> Optional[dict]:
    """A configured target that makes the reading vacuous, read from the current grounding and selection."""
    cid = item["constraint_id"]
    if not item.get("included") or item.get("artifact") is None or not _vacuous(records, cid) \
            or (item.get("generation_mode") == "HITL_DRAFT_FALLBACK" and item["artifact"].get("implementation") == "CORE"):
        return None
    return {"constraint_id": cid, "kind": "INTERPRETATION",
            "params": {"reason": "VACUOUS_CONFIGURED_TARGET", "source": "AUTOMATIC_FALLBACK"},
            "comment": "The configured target makes this existence test true of every node it selects.",
            "sources": [{"type": "grounding", "ref": cid},
                        {"type": "review_reason", "ref": "COMPLETION/vacuous_configured_target"}]}


def _gap_candidates(records, cid, *, draft=False) -> List[dict]:
    """A constraint that ends in an open semantic gap with no artifact — Text2SHACL refused to choose — is reviewed
    without an Assumption: the mention it could not authorize (UNAUTHORIZED_MENTION) or the open question (OPEN_GAP).
    Only the gaps of the final reading (``semantic_gaps``), never an earlier one; never for an operational stop."""
    grounding = records.groundings.get(cid) or {}
    if cid in records.failures or (grounding.get("status") != "SEMANTIC_GAP"
                                   and not (draft and not grounding)):
        return []
    found = []
    for gap in records.state.get("semantic_gaps") or ():
        if gap["constraint_id"] != cid:
            continue
        if draft and gap["kind"] != "MISSING_TERM":
            continue
        if gap["kind"] == "VACUOUS_TARGET":
            # Code-raised (never for a configured target): the current target makes the decided reading vacuous and the
            # T ladder settled nothing better — the target question is open and a person can answer it (a target).
            target = ((records.selections.get(cid) or {}).get("selection") or {}).get("target") or {}
            if target.get("uri") and target.get("kind") in TARGET_KINDS:
                found.append({"constraint_id": cid, "kind": "TARGET_SELECTION", "comment": None,
                              "params": {"target": {"kind": target["kind"], "iri": target["uri"],
                                                    "label": records.label(target["uri"])},
                                         "strategy": "UNRESOLVED_TARGET", "source": "AUTOMATIC_FALLBACK"},
                              "sources": [{"type": "grounding", "ref": str(gap["gap_id"])[:200]}]})
            continue
        mention = records.mention(cid, gap.get("mention_id")) if gap.get("mention_id") else None
        sources = [{"type": "grounding", "ref": str(gap["gap_id"])[:200]}]
        if gap["kind"] == "MISSING_TERM" and mention:
            params = {"mention": mention, "reason": "UNAUTHORIZED_MENTION"}
            link = records.active_link(cid, mention["mention_id"])
            raw_mention = next((m for m in records.linking[cid]["mentions"]
                                if m["mention_id"] == mention["mention_id"]), {})
            role = {"CLASS": "class", "INDIVIDUAL": "individual"}.get(raw_mention.get("expected_kind"), "property")
            # live = the mention is still no_link for the role the gap asks and the reading did not set it
            # aside. Only a live gap carries suggestions, and beside a draft only a live gap is reviewed.
            live = GAP_SUGGESTIONS and bool(link) and link["outcome"] == "no_link" and gap.get("role") == role \
                and mention["mention_id"] not in (grounding.get("immaterial_mentions") or ())
            if draft and not live:
                continue
            if live:
                request = records.state.get("request")
                options = getattr(request, "options", None) or {}
                offered, total = _linker().completion_candidate_set(records.linking[cid], graph=records.graph, role=role,
                    mention_id=mention["mention_id"], phrase=gap.get("phrase") or mention["text"],
                    nominated=gap.get("nominated") or [],
                    target=((records.selections.get(cid) or {}).get("selection") or {}).get("target"),
                    shape_namespace=generation_options(options).get("shape_namespace"))
                if offered:
                    params["candidates"] = [{"iri": t["uri"], "label": clip_prose(t["label"], 200)} for t in offered]
                    if total > len(offered):
                        params["candidates_total"] = total
            found.append({"constraint_id": cid, "kind": "UNREPRESENTED_MENTION",
                          "params": params, "comment": None, "sources": sources})
            continue
        if draft:
            continue  # beside a draft: only a live mention gap (the draft's own Review covers the rest)
        phrase = gap.get("phrase")
        params = {"reason": "OPEN_GAP", "source": "MODEL_INFERENCE", "gap_kind": gap["kind"]}
        if isinstance(phrase, str) and phrase and phrase in records.text(cid) and len(phrase) <= 200:
            params["phrase"] = phrase
        found.append({"constraint_id": cid, "kind": "INTERPRETATION", "params": params,
                      "comment": sanitize_comment(gap.get("detail"), ()) if gap.get("detail") else None, "sources": sources})
    return found


_SOURCE_KIND_OF = {"assumption": "ASSUMPTION", "draft": "DRAFT", "grounding": "GAP", "validation": "IMPLEMENTATION",
                   "review_reason": "REVIEW_REASON"}


def _source_kind(candidate) -> str:
    first = candidate["sources"][0]
    if first["type"] == "grounding" and candidate["params"].get("reason") == "VACUOUS_CONFIGURED_TARGET":
        return "CONFIGURED_TARGET"
    return _SOURCE_KIND_OF.get(first["type"], "REVIEW_REASON")


def _admission_candidates(state, items: Sequence[dict], in_force_sha: Mapping[str, Optional[str]]):
    """(validated, deduplicated candidates in source order; invalid ones; per issue key {source_kind, assumption_ids};
    the duplicates merged). Sources, in order: the active Assumptions (``semantic_assumptions``: the decisions still in
    the current lineage — a retired one is no source), each included contribution's draft, configured-target vacuity,
    unclassified reasons and implementation evidence, then each constraint's open gap with no artifact."""
    records = _Records(state)
    by_cid = {item["constraint_id"]: item for item in items}
    raw = []
    for assumption in state.get("semantic_assumptions") or []:
        raw.append(_assumption_candidate(records, assumption, by_cid.get(assumption["constraint_id"])))
    for item in items:
        if not item.get("included") or item.get("artifact") is None:
            continue
        for extra in (_draft_candidate(records, item), _vacuous_candidate(records, item)):
            if extra:
                raw.append(extra)
        for reason in item.get("review_reasons") or ():
            if classify_reason(reason["stage"], reason["code"]) is None:
                raw.append({"constraint_id": item["constraint_id"], "kind": "OTHER", "params": {},
                            "comment": sanitize_comment(f"An unclassified review reason was recorded: {reason['stage']} / "
                                                        f"{reason['code']}.", ()),
                            "sources": [{"type": "review_reason", "ref": f"{reason['stage']}/{reason['code']}"[:200]}]})
        implementation = _implementation_candidate(records, item, in_force_sha.get(item["constraint_id"]))
        if implementation:
            raw.append(implementation)
    for constraint in state.get("constraints") or []:
        item = by_cid.get(constraint["constraint_id"])
        draft = GAP_SUGGESTIONS and bool(item and item.get("included") and item.get("generation_mode") == "HITL_DRAFT_FALLBACK")
        if draft or not (item and item.get("included")):
            raw += _gap_candidates(records, constraint["constraint_id"], draft=draft)
    # Duplicate reasons attach to the candidates they duplicate.
    for candidate in raw:
        item = by_cid.get(candidate["constraint_id"]) or {}
        codes = {(r["stage"], r["code"]) for r in item.get("review_reasons") or ()}
        # An omitted mention's Review duplicates the unrepresented_mention reason; a decision's, semantic_assumption.
        code = "unrepresented_mention" if candidate["kind"] == "UNREPRESENTED_MENTION" else "semantic_assumption"
        if candidate["sources"][0]["type"] == "assumption" and ("COMPLETION", code) in codes:
            candidate["sources"].append({"type": "review_reason", "ref": f"COMPLETION/{code}"})
    origins = {a["assumption_id"]: (a.get("basis") or {}).get("origin") for a in state.get("semantic_assumptions") or []}
    merged, order, meta, duplicates = {}, [], {}, []
    for candidate in raw:
        candidate["sources"] = _unique(candidate["sources"])
        candidate["issue_key"] = issue_key(candidate["constraint_id"], candidate["kind"], candidate["params"], candidate["sources"])
        ids = [s["ref"] for s in candidate["sources"] if s["type"] == "assumption"]
        found = merged.get(candidate["issue_key"])
        if found is None:
            merged[candidate["issue_key"]] = candidate
            order.append(candidate["issue_key"])
            meta[candidate["issue_key"]] = {"source_kind": _source_kind(candidate), "assumption_ids": ids}
            continue
        # One underlying decision found by several sources (stages, retries, a resume): one candidate, every source kept.
        duplicates.append({"kind": candidate["kind"], "constraint_id": candidate["constraint_id"],
                           "sources": list(candidate["sources"]), "issue_key": candidate["issue_key"],
                           "suppression": "DUPLICATE"})
        found["sources"] = _unique(found["sources"] + candidate["sources"])
        meta[candidate["issue_key"]]["assumption_ids"] += [i for i in ids if i not in meta[candidate["issue_key"]]["assumption_ids"]]
        if candidate["params"].get("declined_interaction"):
            found["params"]["declined_interaction"] = True
        found["comment"] = found["comment"] or candidate["comment"]
    valid, invalid, numbers = [], [], {}
    for key in order:
        candidate = merged[key]
        cid = candidate["constraint_id"]
        numbers[cid] = numbers.get(cid, 0) + 1
        allowed = _param_iris(candidate["params"])
        candidate["comment"] = sanitize_comment(candidate["comment"], allowed) if candidate["comment"] else None
        ordered = {"candidate_id": f"RC:{cid}:{numbers[cid]}", "constraint_id": cid, "kind": candidate["kind"],
                   "params": candidate["params"], "comment": candidate["comment"], "sources": candidate["sources"],
                   "issue_key": candidate["issue_key"]}
        try:
            valid.append(validate_review_candidate(ordered, constraint_text=records.text(cid), known_terms=records.known,
                                                   assumption_origins=origins))
        except ValueError as exc:
            invalid.append({"candidate_id": ordered["candidate_id"], "kind": ordered["kind"], "sources": ordered["sources"],
                            "error": clip_prose(str(exc), 300)})
    return valid, invalid, meta, duplicates


def review_candidates(state, items: Sequence[dict], in_force_sha: Mapping[str, Optional[str]]) -> Tuple[List[dict], List[dict]]:
    """(validated, deduplicated candidates in source order; invalid ones with their error). ``items``: the composed
    contributions; ``in_force_sha``: constraint id -> the query SHA-256 of its artifact in force."""
    valid, invalid, _, _ = _admission_candidates(state, items, in_force_sha)
    return valid, invalid


def _unique(sources):
    seen, out = set(), []
    for source in sources:
        key = (source["type"], source["ref"])
        if key not in seen:
            seen.add(key)
            out.append(source)
    return out


def _param_iris(params) -> set:
    found = set()

    def visit(value):
        if isinstance(value, dict):
            if isinstance(value.get("iri"), str):
                found.add(value["iri"])
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    visit(params)
    return found


# -- the ReviewManager (section 14) --------------------------------------------------------------------------------

_RETIRED_SUPPRESSION = {"RESOLVED_BY_PERSON": "RESOLVED"}  # every other retirement: SUPERSEDED


def _derivative_of(records, target, terms) -> Optional[dict]:
    """Causal dominance: the TERM_MAPPING candidate a TARGET_SELECTION
    candidate is entirely derived from, or None. Only when the target introduces no independent choice: the target is a
    CLASS taken from the linked classes (strategy T1 or T4), it is that TERM_MAPPING's selected class (same
    constraint), and that class is the only class the constraint's links (and every requirement-level link of the run)
    name — so settling the mapping settles the target. Never by constraint, URI or kind alone."""
    chosen = target["params"]["target"]
    # Only a strategy that takes the target from the constraint's linked classes (T1: a linked class; T4: an offered
    # class) can be determined by a class mapping; T2 (a property's domain), T3 and T5 choose independently of it.
    if chosen["kind"] != "CLASS" or target["params"]["strategy"] not in ("T1", "T4"):
        return None
    cid = target["constraint_id"]
    # Every class link of the constraint (mention -> URI), and of every requirement frame: the target is determined by
    # the mapping only when the mapping's own mention is the one class link there is (another mention linking the same
    # class, even with authority, leaves the Selector a choice of focus of its own).
    classes = {(l["mention_id"], l["uri"]) for l in (records.linking.get(cid) or {}).get("links") or ()
               if l["outcome"] == "linked" and "class" in (l.get("entity_types") or ())}
    classes |= {(None, l["uri"]) for r in records.state.get("requirement_linking_results") or () for l in r.get("links") or ()
                if l.get("outcome") == "linked" and "class" in (l.get("entity_types") or ())}
    return next((t for t in terms if t["constraint_id"] == cid and t["params"]["role"] == "class"
                 and t["params"]["selected_term"]["iri"] == chosen["iri"] and (t["params"].get("mention") or {}).get("mention_id")
                 and classes == {(t["params"]["mention"]["mention_id"], chosen["iri"])}), None)


def _reason_code(kind, params) -> str:
    return {"TERM_MAPPING": params.get("selection_basis"), "TARGET_SELECTION": params.get("strategy"),
            "VALUE_ASSUMPTION": params.get("value_basis"), "UNREPRESENTED_MENTION": params.get("reason"),
            "INTERPRETATION": params.get("reason")}.get(kind) or ("UNVERIFIED" if kind == "UNVERIFIED_IMPLEMENTATION"
                                                                 else "UNCLASSIFIED")


def _materiality(records, cid, item) -> dict:
    """What the Review is material to, from the current records: the constraint's contribution (an approved
    artifact, a HITL draft, or nothing generated), its selected artifact digest, its grounding status and the
    kinds of its open gaps."""
    included = bool(item and item.get("included") and item.get("artifact") is not None)
    draft = included and item.get("generation_mode") == "HITL_DRAFT_FALLBACK"
    return {"contribution": "HITL_DRAFT" if draft else "APPROVED_ARTIFACT" if included else "NOT_GENERATED",
            "generation_mode": (item or {}).get("generation_mode") if included else None,
            "artifact_digest": ((item or {}).get("selection") or {}).get("artifact_digest") if included else None,
            "grounding_status": (records.groundings.get(cid) or {}).get("status"),
            "gap_kinds": sorted({g["kind"] for g in records.state.get("semantic_gaps") or () if g["constraint_id"] == cid})}


def assumption_materiality(state, items: Sequence[dict], *, graphs: Mapping[str, Graph],
                           prefixes: Mapping[str, str]) -> List[dict]:
    """The ONE materiality predicate, for status and for Review admission alike. For each ACTIVE Assumption (in
    state order): ``material`` True when its decision is in the constraint's included contribution exactly as composed
    (the factual anchor predicate of its own record: a term, target, value or reading found there) — basis ANCHORED;
    False when the contribution is included and does not hold it — NOT_IN_CONTRIBUTION; None when the constraint has no
    included contribution (NO_CONTRIBUTION: the result is not READY for that constraint anyway, and no Review can be
    anchored). Reads records only; builds no Review."""
    from text2shacl.review.anchors import resolve_anchors

    records = _Records(state)
    by_cid = {item["constraint_id"]: item for item in items}
    found = []
    for assumption in state.get("semantic_assumptions") or []:
        cid = assumption["constraint_id"]
        item = by_cid.get(cid)
        if not item or not item.get("included") or cid not in graphs:
            found.append({"assumption_id": assumption["assumption_id"], "constraint_id": cid, "material": None,
                          "basis": "NO_CONTRIBUTION"})
            continue
        candidate = _assumption_candidate(records, assumption, item)
        anchors, _ = resolve_anchors(candidate, item, graphs[cid], prefixes=prefixes, linking=records.linking.get(cid),
                                     grounding=records.groundings.get(cid), assumption_basis=assumption.get("basis") or {})
        found.append({"assumption_id": assumption["assumption_id"], "constraint_id": cid, "material": bool(anchors),
                      "basis": "ANCHORED" if anchors else "NOT_IN_CONTRIBUTION"})
    return found


def _delegated_issues(state) -> set:
    """The issue keys a person delegated back to Text2SHACL ("I don't know") at the final review checkpoint."""
    return {r["issue_key"] for r in state.get("review_resolutions") or () if r.get("response") == "DELEGATED"}


def uncertainty_decisions(state, admitted: Sequence[dict], records=None, *, graphs: Mapping[str, Graph],
                          sensitivity: Optional[float] = None) -> List[dict]:
    """The policy record of each admitted issue, in admitted order —
    ASSUMPTION (kept internal) or REVIEW. Deterministic: the admitted entry, the Assumptions' bases, the constraint's
    linking result, the included graphs and the ontology, nothing else. ``sensitivity``: the run's (default: the
    state's, else 1.0)."""
    from text2shacl.review.uncertainty_policy import DEFAULT_REVIEW_SENSITIVITY, decide, policy_issue

    records = records or _Records(state)
    if sensitivity is None:
        sensitivity = state.get("review_sensitivity", DEFAULT_REVIEW_SENSITIVITY)
    bases = {a["assumption_id"]: a.get("basis") or {} for a in state.get("semantic_assumptions") or []}
    delegated = _delegated_issues(state)
    answered = state.get("review_resolutions") or ()
    decisions = []
    for entry in admitted:
        candidate = entry["candidate"]
        shaped = {"constraint_id": candidate["constraint_id"], "kind": candidate["kind"], "params": candidate["params"],
                  "source_kind": entry["source_kind"], "anchors": entry["anchors"],
                  "assumption_ids": entry["assumption_ids"], "materiality": entry["materiality"]}
        issue = policy_issue(shaped, bases=bases, linking=records.linking.get(candidate["constraint_id"]), graphs=graphs)
        if candidate["issue_key"] in delegated:
            issue["delegated"] = True
        decided = decide(issue, sensitivity, ontology=records.graph)
        decisions.append({"issue_key": candidate["issue_key"], "constraint_id": candidate["constraint_id"],
                          "kind": candidate["kind"], "reason_code": _reason_code(candidate["kind"], candidate["params"]),
                          "subject": decision_key(candidate["kind"], candidate["params"], candidate["sources"]),
                          "source_kind": entry["source_kind"], "assumption_ids": list(entry["assumption_ids"]),
                          "proposed": copy.deepcopy(candidate["params"]),
                          "alternatives": copy.deepcopy(candidate["params"].get("alternatives") or []),
                          "evidence_inputs": {k: issue[k] for k in ("target_classes", "anchor_predicates",
                                                                     "dependent_constraints", "alternatives_considered",
                                                                     "candidate_classes", "competing_targets", "vacuous_existence",
                                                                     "delegated")
                                             if k in issue},
                          "review_answers": [copy.deepcopy(r) for r in answered
                                             if r.get("issue_key") == candidate["issue_key"]],
                          **decided})
    return decisions


def accepted_assumptions(decisions: Sequence[dict]) -> List[str]:
    """The Assumptions the policy accepted: every one an ASSUMPTION outcome stands on, and no REVIEW does."""
    reviewed = {i for d in decisions if d["outcome"] == "REVIEW" for i in d["assumption_ids"]}
    accepted = []
    for decision in decisions:
        if decision["outcome"] == "ASSUMPTION":
            accepted += [i for i in decision["assumption_ids"] if i not in reviewed and i not in accepted]
    return accepted


def admit_reviews(state, items: Sequence[dict], *, graphs: Mapping[str, Graph], in_force_sha: Mapping[str, Optional[str]],
                  prefixes: Mapping[str, str]) -> Tuple[List[dict], dict]:
    """The deterministic admission of Reviews — no model, no wording. (admitted entries in order, audit).
    A candidate is admitted only when its issue is unresolved at finalization (its source is current: an active
    Assumption, the included draft, the current grounding), material (it survives on the included contribution exactly
    as composed, or it is the open gap that left the constraint with none), user-relevant (never an operational or
    implementation reason, never a run stopped by a system error) and not explained in full by another admitted Review.
    Each entry: {candidate, anchors, anchors_total, source_kind, assumption_ids, materiality}. Every candidate not admitted
    is in ``audit.discarded`` with its ``suppression`` code; every retired Assumption in ``audit.retired``."""
    from text2shacl.review.anchors import anchor_order, resolve_anchors

    records = _Records(state)
    candidates, invalid, meta, duplicates = _admission_candidates(state, items, in_force_sha)
    by_cid = {item["constraint_id"]: item for item in items}
    order = {c["constraint_id"]: n for n, c in enumerate(state.get("constraints") or [])}
    bases = {a["assumption_id"]: a.get("basis") or {} for a in state.get("semantic_assumptions") or []}
    stopped = bool(state.get("system_error"))
    # The same predicate the status reads: an Assumption-sourced candidate is admitted only when one of its Assumptions
    # is material (never re-judged here by other means).
    material = {m["assumption_id"]: m["material"] for m in assumption_materiality(state, items, graphs=graphs,
                                                                                  prefixes=prefixes)}
    anchored, discarded = [], []

    def drop(candidate, reason, suppression, **extra):
        discarded.append({"candidate_id": candidate["candidate_id"], "kind": candidate["kind"],
                          "sources": candidate["sources"], "reason": reason, "suppression": suppression, **extra})
    for candidate in candidates:
        cid = candidate["constraint_id"]
        item = by_cid.get(cid)
        kind_of = meta[candidate["issue_key"]]["source_kind"]
        if not item or not item.get("included") or cid not in graphs:
            if kind_of == "GAP" and not stopped:
                anchored.append((candidate, [], 0))  # the open gap left this constraint with no artifact: no fragment
                continue
            drop(candidate, "NOT_INCLUDED", "INTERNAL_FAILURE" if stopped else "IMMATERIAL")
            continue
        first = next((s["ref"] for s in candidate["sources"] if s["type"] == "assumption"), None)
        ids = meta[candidate["issue_key"]]["assumption_ids"]
        if kind_of == "ASSUMPTION" and not any(material.get(i) is True for i in ids):
            drop(candidate, "NOT_SURVIVING", "IMMATERIAL")
            continue
        anchors, total = resolve_anchors(candidate, item, graphs[cid], prefixes=prefixes, linking=records.linking.get(cid),
                                         grounding=records.groundings.get(cid), assumption_basis=bases.get(first))
        if not anchors:
            drop(candidate, "NOT_SURVIVING", "IMMATERIAL")
            continue
        anchored.append((candidate, anchors, total))
    # Causal dominance: a TARGET_SELECTION entirely derived from a TERM_MAPPING admitted on the same constraint.
    terms = [c for c, _, _ in anchored if c["kind"] == "TERM_MAPPING"]
    kept = []
    for entry in anchored:
        candidate = entry[0]
        upstream = _derivative_of(records, candidate, terms) if candidate["kind"] == "TARGET_SELECTION" else None
        if upstream is None:
            kept.append(entry)
            continue
        drop(candidate, "DERIVATIVE", "DERIVATIVE_DUPLICATE", dominated_by=upstream["issue_key"])
        upstream["sources"] = _unique(upstream["sources"] + candidate["sources"])
        ids = meta[upstream["issue_key"]]["assumption_ids"]
        ids += [i for i in meta[candidate["issue_key"]]["assumption_ids"] if i not in ids]
    kept.sort(key=lambda entry: (order.get(entry[0]["constraint_id"], len(order)),
                                 anchor_order(entry[1][0]) if entry[1] else (),
                                 REVIEW_KINDS.index(entry[0]["kind"]), entry[0]["issue_key"]))
    admitted = [{"candidate": candidate, "anchors": anchors, "anchors_total": total,
                 "source_kind": meta[candidate["issue_key"]]["source_kind"],
                 "assumption_ids": list(meta[candidate["issue_key"]]["assumption_ids"]),
                 "materiality": _materiality(records, candidate["constraint_id"], by_cid.get(candidate["constraint_id"]))}
                for candidate, anchors, total in kept]
    # an admitted issue the run's review sensitivity accepts is an internal
    # Assumption, not a Review (at sensitivity 1.0, none is).
    decisions = uncertainty_decisions(state, admitted, records, graphs=graphs)
    assumed = [d for d in decisions if d["outcome"] == "ASSUMPTION"]
    admitted = [entry for entry, d in zip(admitted, decisions) if d["outcome"] == "REVIEW"]
    retired = [{"assumption_id": r["assumption"]["assumption_id"], "identity": r["identity"],
                "constraint_id": r["assumption"]["constraint_id"], "origin": (r["assumption"].get("basis") or {}).get("origin"),
                "reason": r["retired"]["reason"], "suppression": _RETIRED_SUPPRESSION.get(r["retired"]["reason"], "SUPERSEDED")}
               for r in assumption_lifecycle(state.get("assumption_history"), state.get("semantic_assumptions"))
               if r["status"] == "RETIRED" and r["retired"]]
    audit = {"candidates": len(candidates), "admitted": len(admitted), "discarded": discarded, "invalid": invalid,
             "duplicates": duplicates, "retired": retired, "decisions": decisions,
             "assumed": [{"issue_key": d["issue_key"], "constraint_id": d["constraint_id"], "kind": d["kind"],
                          "assumption_ids": d["assumption_ids"], "reason": d["reason"]} for d in assumed]}
    return admitted, audit


def build_reviews(state, items: Sequence[dict], *, graphs: Mapping[str, Graph], in_force_sha: Mapping[str, Optional[str]],
                  prefixes: Mapping[str, str]) -> Tuple[List[dict], dict]:
    """(Reviews in order, review_audit). An admitted issue the uncertainty policy accepts is no Review: it is listed in
    ``review_audit.assumed`` (absent when none); the policy record of every admitted issue is ``admit_reviews``' audit
    ``decisions`` (the run keeps them in ``uncertainty_decisions``). ``items``: the composed contributions, ``graphs``: constraint id -> the graph
    each included one contributes to the document (``standardize_apart``). Admission is ``admit_reviews`` (deterministic);
    so is everything here: no model. Each Review holds its deterministic template comment (``comment_source`` FALLBACK,
    ``fallback_reason`` NO_MODEL until a presentation says otherwise). The ReviewAgent presents the admitted
    Reviews afterwards (``text2shacl.review.presentation``), on demand; it never sees a candidate that was not admitted. The
    state is only read."""
    admitted, admission = admit_reviews(state, items, graphs=graphs, in_force_sha=in_force_sha, prefixes=prefixes)
    reviews, numbers = [], {}
    for entry in admitted:
        candidate, anchors, total = entry["candidate"], entry["anchors"], entry["anchors_total"]
        cid = candidate["constraint_id"]
        numbers[cid] = numbers.get(cid, 0) + 1
        comment = fallback_comment(candidate["kind"], candidate["params"], anchors, prefixes=prefixes,
                                   comment=candidate["comment"])
        reviews.append({"review_id": f"RV:{cid}:{numbers[cid]}", "constraint_id": cid, "kind": candidate["kind"],
                        "params": copy.deepcopy(candidate["params"]), "anchors": anchors, "anchors_total": total,
                        "comment": comment, "comment_source": "FALLBACK", "fallback_reason": "NO_MODEL",
                        "sources": copy.deepcopy(candidate["sources"]), "issue_key": candidate["issue_key"],
                        # The structured admission record read by the presentation layer (never decided by the ReviewAgent).
                        "source_kind": entry["source_kind"], "assumption_ids": entry["assumption_ids"],
                        "reason_code": _reason_code(candidate["kind"], candidate["params"]),
                        "subject": decision_key(candidate["kind"], candidate["params"], candidate["sources"]),
                        "materiality": entry["materiality"]})
    audit = {"candidates": admission["candidates"], "reviews": len(reviews), "discarded": admission["discarded"],
             "invalid": admission["invalid"], "other_count": sum(r["kind"] == "OTHER" for r in reviews),
             "fallback_counts": {"NO_MODEL": len(reviews)} if reviews else {}, "agent_calls": 0,
             **{key: admission[key] for key in ("duplicates", "retired", "assumed") if admission[key]}}
    return reviews, audit


def public_reviews(reviews: Sequence[dict]) -> List[dict]:
    return [copy.deepcopy(r) for r in reviews]


__all__ = ["REVIEW_KINDS", "ORIGIN_REVIEWS", "FALLBACK_REASONS", "MAX_REVIEW_AGENT_CALLS", "SOURCE_KINDS", "SUPPRESSIONS",
           "admit_reviews", "assumption_materiality", "classify_reason", "uncertainty_decisions", "accepted_assumptions",
           "validate_params", "validate_review_candidate", "decision_key", "issue_key", "sanitize_comment", "numbers_of",
           "validate_review_comment", "fallback_comment", "compact", "review_candidates", "build_reviews"]
