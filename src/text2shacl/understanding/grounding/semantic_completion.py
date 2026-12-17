"""Pure, deterministic foundations for auditable semantic completion.

These records describe decisions; they grant no authority to RDF terms.
Validators return the validated record and raise ValueError for malformed input.
"""
from __future__ import annotations

import hashlib
import json
import re
from urllib.parse import urlsplit
from typing import Literal, Optional, TypedDict

from rdflib import BNode, Graph, Literal as RDFLiteral, OWL, RDF, RDFS, URIRef, XSD
from rdflib.namespace import SH
from rdflib.plugins.sparql.parser import parseQuery
from rdflib.plugins.sparql.algebra import translateGroupGraphPattern, translateQuery
from rdflib.plugins.sparql.operators import EBV
from rdflib.plugins.sparql.evalutils import _eval
from rdflib.plugins.sparql.parserutils import CompValue
from rdflib.plugins.sparql.sparql import FrozenBindings, QueryContext
from rdflib.paths import Path as PropertyPath
from rdflib import Variable
from pyparsing import ParseResults

from text2shacl.runtime import exact_reuse
from text2shacl.shacl.public_names import DEFAULT_SHAPE_NAMESPACE
from text2shacl.ontology.retrieval.term_matching import tokens

MAX_COMPLETION_ROUNDS = 3
MAX_INTERACTIONS_PER_CONSTRAINT = 3
MAX_TEXT = 1000
GAP_KINDS = ("MISSING_TERM", "MISSING_VALUE", "AMBIGUOUS_INTERPRETATION", "VACUOUS_TARGET")
ASSUMPTION_KINDS = ("TARGET", "TERM", "VALUE", "INTERPRETATION")
SOURCES = ("ONTOLOGY_SUPPORTED", "CONTEXT_SUPPORTED", "MODEL_INFERENCE", "AUTOMATIC_FALLBACK")
CLARIFICATION_KINDS = ("TERM", "VALUE", "DATATYPE", "DIRECTION", "INTERPRETATION")
EXCLUSION_REASONS = ("NO_CONSTRAINT", "NOT_VALIDATION", "NOT_SHACL_EXPRESSIBLE")
OPERATIONAL_STOPS = ("RESOURCE_EXHAUSTED", "BACKEND_UNAVAILABLE", "OUTPUT_UNUSABLE", "SOFTWARE_FAILURE")
# Why an assumption was taken: one closed code per creating site, and the assumption kind it creates.
# Reviews classify by it; prose is never read for a decision.
# an Assumption is a concrete semantic decision Text2SHACL makes
# despite insufficient authority, to continue. Four former origins are not one and were retired: the R3 draft
# (BEST_EFFORT_DRAFT) and the R4 draft (DETERMINISTIC_FALLBACK) are fallback drafts, the Linker's failure with no exact
# match (LINKER_DEGRADED_NO_TERM) is an operational failure, and a configured target that makes the reading vacuous
# (VACUOUS_CONFIGURED_TARGET) is a configured decision. What they still mean for a person is a Review without an
# Assumption (text2shacl.review.semantic_reviews), or an operational reason.
ASSUMPTION_ORIGINS = {
    "LINKER_DEGRADED_TERM": "TERM", "TARGET_BEST_EFFORT": "TARGET",
    "NOMINATION_REVISION": "TERM", "UNSETTLED_GAP": "INTERPRETATION", "DISMISSED_UNRESOLVED_MENTION": "INTERPRETATION",
    "UNUSED_LINKED_PROPERTY": "INTERPRETATION", "UNWRITTEN_BOOLEAN": "VALUE",
    "BEST_EFFORT_TERM": "TERM", "RESOLVED_GAP_VALUE": "VALUE", "AUTOMATIC_ALTERNATIVE": "INTERPRETATION",
    "FALLBACK_TERM": "TERM", "FALLBACK_PROPERTY": "TERM", "DRAFT_VALUE": "VALUE",
}
# The Assumption origins that record OMITTED semantics (part of the requirement the reading does not enforce), not
# an uncertain decision: their review reason is ``unrepresented_mention``, never ``semantic_assumption``.
OMITTED_SEMANTICS_ORIGINS = ("DISMISSED_UNRESOLVED_MENTION", "UNUSED_LINKED_PROPERTY")
MAX_ASSUMPTION_ALTERNATIVES = 3
# Why an Assumption left the active view. It stays in ``assumption_history`` (append-only): a historical
# Assumption is never deleted, it is retired.
#   RESOLVED_BY_PERSON             a person's answer settled the decision (HITL answer, request clarification)
#   SUPERSEDED_BY_LINK_REVISION    the Linker revised the link the decision was (an authoritative revision)
#   SUPERSEDED_BY_TARGET_SELECTION the Target Selector decided the target itself (not by best effort)
#   REPLACED                       a later best-effort decision of the same kind replaced it (a new target strategy)
#   REPLACED_BY_DRAFT              the R4 draft's own reading replaced the readings the normal path had assumed
#   STALE_READING                  the reading it was taken over is no longer the constraint's grounding
#   STALE_DECISION                 its term or target is no longer the one in force (another owner's decision replaced it)
RETIREMENT_REASONS = ("RESOLVED_BY_PERSON", "SUPERSEDED_BY_LINK_REVISION", "SUPERSEDED_BY_TARGET_SELECTION", "REPLACED",
                      "REPLACED_BY_DRAFT", "STALE_READING", "STALE_DECISION")


class SemanticGap(TypedDict):
    gap_id: str
    constraint_id: str
    kind: Literal["MISSING_TERM", "MISSING_VALUE", "AMBIGUOUS_INTERPRETATION", "VACUOUS_TARGET"]
    mention_id: Optional[str]
    phrase: Optional[str]
    role: Optional[Literal["property", "class", "individual"]]
    nominated: list[str]
    parameter: Optional[dict]
    proposed_value: Optional[dict]
    alternatives: list[dict]
    detail: Optional[str]


class SemanticAssumption(TypedDict):
    assumption_id: str
    constraint_id: str
    gap_id: str
    kind: Literal["TARGET", "TERM", "VALUE", "INTERPRETATION"]
    decision: dict
    source: Literal["ONTOLOGY_SUPPORTED", "CONTEXT_SUPPORTED", "MODEL_INFERENCE", "AUTOMATIC_FALLBACK"]
    basis: dict


class SemanticClarification(TypedDict):
    clarification_id: str
    origin: Literal["REQUEST", "HITL"]
    constraint_id: Optional[str]
    kind: Literal["TERM", "VALUE", "DATATYPE", "DIRECTION", "INTERPRETATION"]
    selector: dict
    answer: dict


def _text(value, *, nullable=False):
    if nullable and value is None:
        return
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT:
        raise ValueError("expected bounded non-empty text")


def _keys(value, keys, optional=()):
    if not isinstance(value, dict) or not set(keys) <= set(value) <= set(keys) | set(optional):
        raise ValueError("unexpected record keys")


def _json(value):
    try:
        encoded = json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("record must be JSON safe") from exc
    if len(encoded) > 16000:
        raise ValueError("record exceeds its bound")
    if isinstance(value, str) and len(value) > MAX_TEXT:
        raise ValueError("text exceeds its bound")
    if isinstance(value, dict):
        for item in value.values():
            _json(item)
    elif isinstance(value, list):
        for item in value:
            _json(item)


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ValueError("expected an identifier, never free text")
    return value


def expression_sha256(expression) -> str:
    """The canonical digest of one Semantic IR expression (the alternatives' ``expression_sha256``)."""
    return hashlib.sha256(json.dumps(expression, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def gap_id(constraint_id, kind, *, mention_id=None, phrase=None, role=None, parameter=None, expressions=()):
    """A semantic gap's identity. A mention's gap: ``G:<cid>:<kind>:<mention_id>``. A
    phrase's gap: ``G:<cid>:<kind>:<slug>-<h>``, ``h`` the first 12 hex digits of SHA-256 over its content — kind, the
    whole phrase, role, parameter and the digests of its alternatives' expressions, sorted. The slug is for reading
    only; no position, no model prose. The same question in any order or reading has the same id; different
    questions have different ids, however long or alike their phrases."""
    _identifier(constraint_id)
    if kind not in GAP_KINDS:
        raise ValueError("unknown gap kind")
    if mention_id is not None:
        return f"G:{constraint_id}:{kind}:{_identifier(mention_id)}"
    if not isinstance(phrase, str) or not phrase.strip():  # hashed whole: any length (a whole constraint, too)
        raise ValueError("a phrase gap needs its phrase")
    content = {"kind": kind, "phrase": phrase, "role": role, "parameter": parameter,
               "alternatives": sorted(expression_sha256(e) for e in expressions)}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                            .encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^a-z0-9]+", "-", phrase.casefold()).strip("-")[:80] or "phrase"
    return f"G:{constraint_id}:{kind}:{slug}-{digest}"


def semantic_gap_id(gap) -> str:
    """The id a gap record must carry, from its own fields."""
    if gap.get("mention_id") is not None:
        return gap_id(gap["constraint_id"], gap["kind"], mention_id=gap["mention_id"])
    return gap_id(gap["constraint_id"], gap["kind"], phrase=gap["phrase"], role=gap.get("role"),
                  parameter=gap.get("parameter"), expressions=[a["expression"] for a in gap.get("alternatives") or ()])


def assumption_id(constraint_id, number):
    _identifier(constraint_id)
    if type(number) is not int or number < 1:
        raise ValueError("assumption number must be positive")
    return f"SA:{constraint_id}:{number}"


def assumption_identity(assumption) -> str:
    """The identity of the semantic decision an Assumption records — never of the record, the attempt, the
    retry, the trace position or the model call that produced it. ``AI:`` + the first 24 hex digits of SHA-256 over the
    canonical JSON of {constraint, kind, origin, subject, selected}: the subject is the gap (the question) and, for a
    term, its mention and role; the selected value is the term IRI, the target (kind, IRI), the value (lexical form,
    datatype) or the reading (alternative id and meaning hash). Free text (``detail``, ``basis.detail``), sources,
    alternatives considered and the record number are not part of it: the same decision taken again (a format retry, a
    regrounding, a resume) has the same identity."""
    decision, basis = assumption.get("decision") or {}, assumption.get("basis") or {}
    if "term" in decision:
        term = decision["term"]
        subject, selected = {"mention_id": term.get("mention_id"), "role": term.get("role")}, term.get("iri")
    elif "target" in decision:
        subject, selected = None, [decision["target"].get("kind"), decision["target"].get("iri")]
    elif "value" in decision:
        subject, selected = None, [str(decision["value"].get("lexical_form")), decision["value"].get("datatype")]
    elif "alternative_id" in decision:
        subject, selected = None, [decision["alternative_id"], basis.get("meaning_sha256") or decision.get("expression_sha256")]
    else:
        subject, selected = None, None
    content = {"constraint_id": assumption.get("constraint_id"), "kind": assumption.get("kind"),
               "origin": basis.get("origin"), "gap_id": assumption.get("gap_id"), "subject": subject, "selected": selected}
    return "AI:" + hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]


def assumption_created(assumption) -> dict:
    """The ``assumption_history`` entry of a new Assumption."""
    return {"event": "CREATED", "assumption_id": assumption["assumption_id"], "identity": assumption_identity(assumption),
            "constraint_id": assumption["constraint_id"], "assumption": dict(assumption)}


def assumption_retired(assumption, reason, ref=None) -> dict:
    """The ``assumption_history`` entry retiring an Assumption from the active view: ``reason`` one of
    RETIREMENT_REASONS, ``ref`` the record that settled it (a link revision ``LR:<n>``, an interaction id, a link id)."""
    if reason not in RETIREMENT_REASONS:
        raise ValueError("unknown assumption retirement reason")
    return {"event": "RETIRED", "assumption_id": assumption["assumption_id"], "identity": assumption_identity(assumption),
            "constraint_id": assumption["constraint_id"], "reason": reason, "ref": ref}


def assumption_lifecycle(history, active=()) -> list:
    """Every Assumption the run ever took, in creation order, each with its lifecycle: ``status`` ACTIVE (in
    the active view) or RETIRED, ``retired`` {reason, ref} of its last retirement. ``history`` is the append-only
    ``assumption_history``; ``active`` the active view (``semantic_assumptions``), authoritative for ACTIVE."""
    live = {a["assumption_id"] for a in active or ()}
    records, order = {}, []
    for entry in history or ():
        aid = entry["assumption_id"]
        if entry["event"] == "CREATED":
            if aid not in records:
                order.append(aid)
            records[aid] = {"assumption": entry["assumption"], "identity": entry["identity"], "retired": None}
        elif aid in records:
            records[aid]["retired"] = {"reason": entry["reason"], "ref": entry.get("ref")}
    return [{**records[aid], "status": "ACTIVE" if aid in live else "RETIRED"} for aid in order]


def clarification_id(number=None, *, interaction_id=None):
    if interaction_id is not None:
        if not isinstance(interaction_id, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]+", interaction_id) or len(interaction_id) > 200:
            raise ValueError("interaction_id must be a bounded runtime identifier")
        return f"SC:{interaction_id}"
    if type(number) is not int or number < 1:
        raise ValueError("request clarification number must be positive")
    return f"SC:req:{number}"


_FRAGMENT_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})
_FRAGMENT_EDGE = " \t\r\n.,;:!?"


def recover_constraint_fragment(phrase, constraint_text):
    """The exact fragment of ``constraint_text`` a gap ``phrase`` denotes, or None.

    Only verifiable, meaning-preserving normalizations are applied: runs of whitespace are one space, typographic quotes
    are straight quotes, and leading/trailing whitespace and sentence punctuation of the phrase are dropped.
    Case, words, word order and spelling must match exactly. The fragment is returned only when the normalized phrase
    occurs exactly once in the normalized constraint text; it is then the constraint's own characters (its provenance is
    the constraint span), never the model's paraphrase. A phrase already written verbatim is returned unchanged."""
    if not isinstance(phrase, str) or not isinstance(constraint_text, str):
        return None
    if phrase and phrase in constraint_text:
        return phrase
    core = " ".join(phrase.translate(_FRAGMENT_QUOTES).split()).strip(_FRAGMENT_EDGE)
    if not core:
        return None
    normal, index = [], []  # normalized characters and, for each, its offset in constraint_text
    previous_space = True
    for offset, char in enumerate(constraint_text.translate(_FRAGMENT_QUOTES)):
        if char.isspace():
            if not previous_space:
                normal.append(" ")
                index.append(offset)
            previous_space = True
            continue
        normal.append(char)
        index.append(offset)
        previous_space = False
    text = "".join(normal)
    first = text.find(core)
    if first < 0 or text.find(core, first + 1) >= 0:
        return None
    start, end = index[first], index[first + len(core) - 1] + 1
    return constraint_text[start:end]


def validate_semantic_gap(value, *, constraint_text=None):
    _keys(value, SemanticGap.__annotations__)
    # The phrase is written in the constraint (checked below when the constraint is given): its length is the
    # constraint's, never cut to MAX_TEXT — an ambiguity over a long constraint is a gap, not an invalid reply.
    _json({key: item for key, item in value.items() if key != "phrase"})
    phrase_excess = max(0, len(value["phrase"]) - MAX_TEXT) if isinstance(value.get("phrase"), str) else 0
    if len(json.dumps(value, allow_nan=False)) - phrase_excess > 16000:  # the record bound, the phrase counted to MAX_TEXT
        raise ValueError("record exceeds its bound")
    cid, kind = value["constraint_id"], value["kind"]
    _identifier(cid)
    if kind not in GAP_KINDS or value["role"] not in (None, "property", "class", "individual"):
        raise ValueError("unknown gap kind or role")
    _text(value["detail"], nullable=True)
    phrase_bound = len(constraint_text) if constraint_text is not None else MAX_TEXT
    if value["phrase"] is not None and (not isinstance(value["phrase"], str) or not value["phrase"].strip()
                                        or len(value["phrase"]) > max(phrase_bound, MAX_TEXT)):
        raise ValueError("expected bounded non-empty text")
    if constraint_text is not None and value["phrase"] and value["phrase"] not in constraint_text:
        # The retry names the phrase, so the model can return the constraint's own fragment instead.
        raise ValueError(f"gap phrase {json.dumps(value['phrase'], ensure_ascii=False)} is not written in constraint: "
                         "the phrase must copy a fragment of the constraint's exact words")
    if value["mention_id"] is None and not value["phrase"]:
        raise ValueError("expected bounded non-empty text")
    if not isinstance(value["alternatives"], list) or any(
            not isinstance(a, dict) or not isinstance(a.get("expression"), dict) for a in value["alternatives"]):
        raise ValueError("invalid alternative")
    if value["gap_id"] != semantic_gap_id(value):
        raise ValueError("gap identity mismatch")
    if not isinstance(value["nominated"], list) or any(not isinstance(x, str) for x in value["nominated"]):
        raise ValueError("nominated must list terms")
    if value["parameter"] is not None:
        _keys(value["parameter"], ("datatype",))
        _text(value["parameter"]["datatype"])
    if value["proposed_value"] is not None:
        _keys(value["proposed_value"], ("text", "datatype", "fact_ids", "context_quote"))
        _text(value["proposed_value"]["text"])
        _text(value["proposed_value"]["datatype"])
        _text(value["proposed_value"]["context_quote"], nullable=True)
        if not isinstance(value["proposed_value"]["fact_ids"], list) or any(
                not isinstance(fact, str) for fact in value["proposed_value"]["fact_ids"]):
            raise ValueError("fact_ids must be a list")
    alternatives = value["alternatives"]
    if not isinstance(alternatives, list) or (kind == "AMBIGUOUS_INTERPRETATION" and not 2 <= len(alternatives) <= 4):
        raise ValueError("ambiguous gap needs two to four alternatives")
    for index, alternative in enumerate(alternatives, 1):
        _keys(alternative, ("alternative_id", "expression", "summary"))
        if alternative["alternative_id"] != f"I{index}" or not isinstance(alternative["expression"], dict):
            raise ValueError("invalid alternative")
        _text(alternative["summary"])
    return value


def gap_fingerprint(gap):
    """Stable semantic identity; descriptions and model prose are never hashed."""
    structured = {key: gap.get(key) for key in ("gap_id", "constraint_id", "kind", "mention_id", "role", "parameter")}
    # In presentation order: a person answers the question as shown, so reordered alternatives are another question
    # (a pending answer to it is stale). Identity across readings is the content-derived gap_id's.
    structured["alternatives"] = [a.get("expression") for a in gap.get("alternatives", ())]
    return hashlib.sha256(json.dumps(structured, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_semantic_assumption(value):
    _keys(value, SemanticAssumption.__annotations__)
    _json(value)
    cid = _identifier(value["constraint_id"])
    if not re.fullmatch(rf"SA:{re.escape(cid)}:[1-9][0-9]*", value["assumption_id"]):
        raise ValueError("assumption identity mismatch")
    if not str(value["gap_id"]).startswith(f"G:{cid}:") or value["kind"] not in ASSUMPTION_KINDS or value["source"] not in SOURCES:
        raise ValueError("invalid assumption")
    decision = value["decision"]
    expected = {"TARGET": {"target"}, "TERM": {"term"}, "VALUE": {"value"}}.get(value["kind"])
    if expected is not None:
        _keys(decision, expected)
        part = decision[next(iter(expected))]
        fields = {"TARGET": ("kind", "iri", "strategy"), "TERM": ("iri", "role", "mention_id"),
                  "VALUE": ("lexical_form", "datatype")}[value["kind"]]
        _keys(part, fields)
        for key in fields:
            _text(part[key], nullable=key == "mention_id")
    elif set(decision) == {"detail"}:
        _text(decision["detail"])
    else:
        _keys(decision, ("alternative_id", "expression_sha256"))
        if not re.fullmatch(r"I[1-4]", decision["alternative_id"]) or not re.fullmatch(r"[a-f0-9]{64}", decision["expression_sha256"]):
            raise ValueError("invalid interpretation identity")
    if value["kind"] == "TERM" and decision["term"]["role"] not in ("property", "class", "individual"):
        raise ValueError("unknown decision term role")
    if value["kind"] == "TARGET" and decision["target"]["kind"] not in ("CLASS", "NODE", "SUBJECTS_OF", "OBJECTS_OF"):
        raise ValueError("unknown decision target kind")
    basis = value["basis"]
    _keys(basis, ("origin",), ("fact_ids", "quote", "declined_interaction", "detail", "alternatives", "meaning_sha256",
                               "candidate_bound"))
    if ASSUMPTION_ORIGINS.get(basis["origin"]) != value["kind"]:
        raise ValueError("assumption origin unknown or of another kind")
    if "alternatives" in basis:
        chosen = (decision.get("term") or {}).get("iri")
        alternatives = basis["alternatives"]
        if basis["origin"] != "BEST_EFFORT_TERM" or not isinstance(alternatives, list) \
                or not 1 <= len(alternatives) <= MAX_ASSUMPTION_ALTERNATIVES or len(set(alternatives)) != len(alternatives) \
                or any(not isinstance(a, str) or not a or a == chosen for a in alternatives):
            raise ValueError("alternatives: one to three other terms of a best-effort choice")
    if "candidate_bound" in basis:  # The choice was made from a bounded list (offered < total), never complete
        bound = basis["candidate_bound"]
        if basis["origin"] != "BEST_EFFORT_TERM" or not isinstance(bound, dict) or set(bound) != {"offered", "total"} \
                or any(type(bound[k]) is not int for k in bound) or not 1 <= bound["offered"] < bound["total"]:
            raise ValueError("candidate_bound: {offered, total} of a best-effort choice from a bounded list")
    if ("meaning_sha256" in basis) != (basis["origin"] == "AUTOMATIC_ALTERNATIVE") or (
            "meaning_sha256" in basis and not re.fullmatch(r"[a-f0-9]{64}", str(basis["meaning_sha256"]))):
        raise ValueError("an automatic alternative, and only it, records its meaning hash")
    if "fact_ids" in basis and (not isinstance(basis["fact_ids"], list) or any(not isinstance(f, str) for f in basis["fact_ids"])):
        raise ValueError("basis fact_ids must list strings")
    for key in ("quote", "detail"):
        if key in basis:
            _text(basis[key], nullable=True)
    if "declined_interaction" in basis and not (type(basis["declined_interaction"]) is bool or isinstance(basis["declined_interaction"], str) and re.fullmatch(r"HI:[A-Za-z0-9_.:-]+:[1-9][0-9]*", basis["declined_interaction"])):
        raise ValueError("declined_interaction must be an interaction id or boolean")
    return value


def meaning_sha256(expression):
    """The identity of a decided meaning: SHA-256 of its canonical JSON (sorted keys, compact separators)."""
    return hashlib.sha256(json.dumps(expression, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_semantic_clarification(value):
    _keys(value, SemanticClarification.__annotations__)
    _json(value)
    if value["origin"] not in ("REQUEST", "HITL") or value["kind"] not in CLARIFICATION_KINDS:
        raise ValueError("unknown clarification kind or origin")
    pattern = r"SC:req:[1-9][0-9]*" if value["origin"] == "REQUEST" else r"SC:[A-Za-z0-9_.:-]+"
    if not re.fullmatch(pattern, value["clarification_id"]):
        raise ValueError("clarification identity mismatch")
    if value["constraint_id"] is not None:
        _identifier(value["constraint_id"])
    selector = value["selector"]
    if not isinstance(selector, dict) or len(selector) != 1 or not set(selector) <= {"mention_text", "phrase", "gap_id"}:
        raise ValueError("clarification has exactly one selector")
    _text(next(iter(selector.values())))
    answer = value["answer"]
    fields = {"TERM": ("iri", "role"), "VALUE": ("lexical_form", "datatype"), "DATATYPE": ("datatype",),
              "DIRECTION": ("direction",), "INTERPRETATION": ("alternative_id", "expression_sha256")}[value["kind"]]
    _keys(answer, fields, ("external",) if value["kind"] == "TERM" else ())
    for key in fields:
        _text(answer[key])
    if value["kind"] == "TERM" and (answer["role"] not in ("property", "class", "individual")
            or "external" in answer and type(answer["external"]) is not bool):
        raise ValueError("invalid term role or external flag")
    if value["kind"] == "DIRECTION" and answer["direction"] not in ("forward", "inverse"):
        raise ValueError("unknown direction")
    return value


_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
# A full stop with no space after it ("value.If"): a lowercase letter, the stop, then a capitalized word.
_UNSPACED_BREAK = re.compile(r"(?<=[a-z][.!?])(?=[A-Z][a-z])")
# The word before such a stop is part of a token whose dot is its own (an IRI, a prefixed name, a path, an e-mail
# address, an abbreviation such as "e.g", a domain such as "www.example", a version or number): never a boundary.
_DOTTED_TOKEN = re.compile(r"[./:@#\\_\d]")


def requirement_sentences(text):
    """The individual statements of a requirement, in order, each verbatim (stripped of surrounding whitespace).

    A statement ends at ``.``, ``!`` or ``?`` followed by whitespace, at a line break, or where the space after the
    stop is missing: a lowercase word ending in the stop directly followed by a capitalized word (``value.If``),
    unless that word is part of a dotted token (see ``_DOTTED_TOKEN``)."""
    statements = []
    for chunk in _SENTENCE_BREAK.split(text):
        start = 0
        for boundary in _UNSPACED_BREAK.finditer(chunk):
            word = re.search(r"\S*$", chunk[start:boundary.start() - 1]).group()
            if not _DOTTED_TOKEN.search(word):
                statements.append(chunk[start:boundary.start()])
                start = boundary.start()
        statements.append(chunk[start:])
    return [s.strip() for s in statements if s.strip()]


def uncovered_sentences(requirement, constraints, exclusions):
    """Coverage against each individual statement (``requirement_sentences``), using content-token sets."""
    covered = [set(tokens(c.get("source_text") or c["text"])) for c in constraints]
    covered += [set(tokens(e["text"])) for e in exclusions]
    sentences = requirement_sentences(requirement)
    return [s for s in sentences if (ts := set(tokens(s))) and not any(len(ts & other) / len(ts) >= .5 for other in covered)]


def vacuous_target(meaning):
    focus = meaning.get("focus") or meaning.get("target") or {}
    kind = focus.get("kind") or focus.get("target_kind")
    iri = focus.get("entity_iri") or focus.get("iri")
    if kind not in ("SUBJECTS_OF", "OBJECTS_OF"):
        return False
    expression = meaning.get("expression") or {}
    def existence(node):
        if node.get("kind") == "LOGICAL" and node.get("operator") == "AND":
            return bool(node.get("operands")) and all(existence(child) for child in node["operands"])
        steps = (node.get("path") or {}).get("steps", ())
        # Only "has at least one": a required value, a higher count or an upper bound can all fail on a selected node.
        return (len(steps) == 1 and steps[0].get("property_iri") == iri
                and bool(steps[0].get("inverse")) == (kind == "OBJECTS_OF")
                and node.get("kind") == "CARDINALITY" and node.get("min_count") == 1 and node.get("max_count") is None)
    return existence(expression)


def _reserved(iri, shape_namespace=None):
    lowered = iri.casefold()
    # The system's own URN spaces (generated shapes, Critic cases, canonical labels) never name a semantic term.
    return (iri.startswith("urn:text2shacl:") or bool(shape_namespace and iri.startswith(shape_namespace))
            or any(word in lowered for word in ("placeholder", "pending_binding"))
            or lowered.startswith(("urn:assumed:", "urn:temporary:", "urn:synthetic:")))


def no_synthetic_terms(graph):
    # The established generated-shapes namespace names shapes, never semantic terms.
    owned = {s for t in (SH.NodeShape, SH.PropertyShape, SH.SPARQLConstraint) for s in graph.subjects(RDF.type, t)}
    owned |= {s for s in graph.subjects(RDF.first, None)}
    structural_refs = {SH.property, SH.node, SH["not"], SH["and"], SH["or"], SH.xone,
                       SH.qualifiedValueShape, SH.sparql, RDF.first, RDF.rest}
    for subject, predicate, obj in graph:
        if predicate == SH.select and isinstance(obj, RDFLiteral):
            if any(_reserved(iri) for iri in SPARQL_IRI_REF.findall(sparql_code(str(obj)))):
                return False
        for position, term in enumerate((subject, predicate, obj)):
            if not isinstance(term, URIRef) or not _reserved(str(term)):
                continue
            if str(term).startswith(DEFAULT_SHAPE_NAMESPACE) and term in owned and (
                    position == 0 or position == 2 and predicate in structural_refs):
                continue
            return False
    return True


SPARQL_IRI_REF = re.compile(r'<([^<>"{}|^`\\\s]*)>')
_SPARQL_LEXICAL = re.compile(
    SPARQL_IRI_REF.pattern + r'|"""(?:\\.|(?!""").)*"""'
    + r"|'''(?:\\.|(?!''').)*'''"
    + r'|"(?:\\.|[^"\\])*"' + r"|'(?:\\.|[^'\\])*'|\#[^\r\n]*", re.S)


def sparql_code(query, *, keep_comments=False):
    """Mask strings and comments, recognizing IRIREFs before their embedded # or quotes. ``keep_comments``: only the strings, for
    the forbidden-form scan, which has always read comments too: nothing a writer needs is in a comment naming an update."""
    return _SPARQL_LEXICAL.sub(lambda m: m[0] if m[0].startswith('<') or (keep_comments and m[0].startswith('#')) else ' ', query)


def _walk_query(node):
    yield node
    if isinstance(node, (CompValue, dict, PropertyPath)):
        for value in (vars(node) if isinstance(node, PropertyPath) else node).values():
            yield from _walk_query(value)
    elif isinstance(node, (list, tuple, set, ParseResults)):
        for value in node:
            yield from _walk_query(value)


IR_DATATYPES = {str(XSD.string): "STRING", str(XSD.integer): "INTEGER", str(XSD.decimal): "DECIMAL",
                str(XSD.boolean): "BOOLEAN", str(XSD.date): "DATE", str(XSD.dateTime): "DATETIME"}


def preflight_algebra(query):
    """Translate without losing FILTERs in EXISTS (RDFLib removes them in-place)."""
    parsed = parseQuery(query)
    groups = [(n, list(n['part'])) for n in _walk_query(parsed)
              if isinstance(n, CompValue) and n.name == 'GroupGraphPatternSub' and 'part' in n]
    exists = [n for n in _walk_query(parsed)
              if isinstance(n, CompValue) and n.name in ('Builtin_EXISTS', 'Builtin_NOTEXISTS')]
    algebra = translateQuery(parsed).algebra
    for group, parts in groups:
        group['part'] = parts
    for node in reversed(exists):
        node['graph'] = translateGroupGraphPattern(node['graph'])
    return algebra


def query_scopes(algebra):
    """Bindings per SELECT, UNION arm and EXISTS. Fixed values survive data joins;
    ``constants`` separately tracks local variables with no data participation.
    UNION arms are checked locally before their possible values reach outer patterns.
    """
    scopes = []

    def visit(root, inherited=None):
        nodes, subqueries, unions, exists, pending = [], [], [], [], [root]
        while pending:
            node = pending.pop()
            if isinstance(node, CompValue):
                if node.name == "ToMultiSet" and isinstance(node['p'], CompValue) and node['p'].name != 'values':
                    subqueries.append(node['p'])
                    continue
                if node.name == 'Union':
                    unions.append((node['p1'], node['p2']))
                    continue
                if node.name in ('Builtin_EXISTS', 'Builtin_NOTEXISTS'):
                    nodes.append(node)
                    exists.append(node['graph'])
                    continue
            nodes.append(node)
            if isinstance(node, (CompValue, dict)):
                pending.extend(value for key, value in node.items() if key != "_vars")
            elif isinstance(node, (list, tuple, set, ParseResults)):
                pending.extend(node)
            elif isinstance(node, PropertyPath):
                pending.extend(vars(node).values())
        values = {v: set(held) for v, held in (inherited or {}).get('values', {}).items()}
        fixed = set((inherited or {}).get('fixed', ()))
        constants = set()
        joined = set()
        for node in nodes:
            if isinstance(node, CompValue) and node.name in ('BGP', 'TriplesBlock'):
                for row in node.get('triples') or ():
                    joined.update(term for term in row if isinstance(term, Variable))
        for subquery in subqueries:
            inner = visit(subquery)
            projection = subquery
            while isinstance(projection, CompValue) and projection.name != "Project":
                projection = projection['p']
            for variable in projection['PV']:
                if variable in inner['values']:
                    values.setdefault(variable, set()).update(inner['values'][variable])
                if variable in inner['fixed']:
                    fixed.add(variable)
                if variable in inner['constants'] and variable not in joined:
                    constants.add(variable)
        for node in nodes:
            if isinstance(node, CompValue) and node.name == 'values':
                for row in node.get('res') or ():
                    for variable, term in row.items():
                        if term != 'UNDEF':
                            values.setdefault(variable, set()).add(term)
                            fixed.add(variable)
                            if variable not in joined:
                                constants.add(variable)
        assigned = {}
        for node in nodes:
            if isinstance(node, CompValue) and node.name in ('Extend', 'Bind'):
                assigned.setdefault(node['var'], []).append(node['expr'])

        def propagate():
            # Acyclic aliases settle within the number of assignments. Cyclic
            # expressions can keep producing new terms: discard partial knowledge
            # if the bound is reached, never infer a refusal from non-convergence.
            for _ in range(len(assigned) + 2):
                changed = False
                for variable, expressions in assigned.items():
                    held = set()
                    for expression in expressions:
                        if _constant_expression(expression, fixed):
                            held |= _constant_values(expression, values)
                    if not held <= values.get(variable, set()):
                        values.setdefault(variable, set()).update(held)
                        changed = True
                    for known in (fixed, constants):
                        if known is constants and variable in joined:
                            continue
                        if variable not in known and all(_constant_expression(e, known) for e in expressions):
                            known.add(variable)
                            changed = True
                if not changed:
                    return
            values.clear()
            fixed.clear()
            constants.clear()

        propagate()
        for arms in unions:
            seed = {'values': values, 'fixed': fixed}
            branches = [visit(arm, seed) for arm in arms]
            for branch in branches:
                for variable, held in branch['values'].items():
                    values.setdefault(variable, set()).update(held)
            fixed.update(set.intersection(*(b['fixed'] for b in branches)))
            constants.update(set.intersection(*(b['constants'] for b in branches)))
            constants.difference_update(joined)
        if unions:
            propagate()
        # What RAND, NOW and STRUUID return is unknown, but always a literal: never evaluated, its kind is still known. A
        # variable a pattern also binds as subject or object may hold data instead (an OPTIONAL BIND that cannot join).
        data_bound = {term for node in nodes if isinstance(node, CompValue) and node.name == 'BGP'
                      for row in node.get('triples') or () for term in (row[0], row[2]) if isinstance(term, Variable)}
        literal_results = {variable for variable, expressions in assigned.items() if variable not in data_bound
                           and all(isinstance(e, CompValue) and e.name in _LITERAL_VOLATILE for e in expressions)}
        scope = {'nodes': nodes, 'values': values, 'fixed': fixed, 'constants': constants - joined,
                 'literal_results': literal_results}
        for graph in exists:
            visit(graph, scope)
        scopes.append(scope)
        return scope

    visit(algebra)
    return scopes


# BNODE's result kind is known without constructing runtime blank nodes.
_BNODE_VALUE = BNode('sparql-preflight-bnode')
_VOLATILE = {'Builtin_RAND', 'Builtin_UUID', 'Builtin_STRUUID', 'Builtin_NOW', 'Builtin_BNODE'}
_LITERAL_VOLATILE = {'Builtin_RAND', 'Builtin_STRUUID', 'Builtin_NOW'}


def _empty_exists(node):
    return (isinstance(node, CompValue) and node.name in ('Builtin_EXISTS', 'Builtin_NOTEXISTS')
            and isinstance(node['graph'], CompValue) and node['graph'].name == 'BGP'
            and not node['graph']['triples'])


def _constant_values(expression, values):
    """What a constant expression returns, which its operands need not be; nothing when that cannot be evaluated."""
    if isinstance(expression, (URIRef, RDFLiteral)):
        return {expression}
    if isinstance(expression, Variable):
        return set(values.get(expression, ()))
    if isinstance(expression, CompValue) and expression.name == 'Builtin_BNODE':
        return {_BNODE_VALUE}
    if _empty_exists(expression):
        return {RDFLiteral(expression.name == 'Builtin_EXISTS')}
    if any(isinstance(part, CompValue) and part.name in _VOLATILE for part in _walk_query(expression)):
        return set()
    variables = {part for part in _walk_query(expression) if isinstance(part, Variable)}
    if any(len(values.get(variable, ())) != 1 for variable in variables):
        return set()
    try:
        bindings = {variable: next(iter(values[variable])) for variable in variables}
        result = _eval(expression, FrozenBindings(QueryContext(Graph()), bindings))
    except Exception:
        return set()
    return {result} if isinstance(result, (URIRef, RDFLiteral)) else set()


def _constant_expression(expression, constants):
    """No data can reach this filter expression: every variable is a constant, and no pattern is consulted."""
    for part in _walk_query(expression):
        if isinstance(part, Variable) and part not in constants:
            return False
        if isinstance(part, CompValue) and part.name in ("Builtin_EXISTS", "Builtin_NOTEXISTS") and not _empty_exists(part):
            return False
    return True


def query_inert(query):
    """Whether the deterministic floor proves a missing or inert constraint test. Within a run, computed once
    per exact text (``text2shacl.runtime.exact_reuse``); an unparseable query (inert) is computed every time."""
    # (imported here: sparql_inspection imports this module)
    from text2shacl.generation.sparql.inspection import INSPECTION_LOGGERS, \
        inspection_environment
    return exact_reuse.reuse("semantic_completion.query_inert", query, lambda: _query_inert(query),
                             environment=inspection_environment(), loggers=INSPECTION_LOGGERS)


def _query_inert(query):
    """(inert, exact): exact False when the query does not parse — a failure is never stored."""
    try:
        algebra = preflight_algebra(query)
    except Exception as exc:
        return True, exact_reuse.STACK if isinstance(exc, RecursionError) else False
    return _inert(query, algebra), True


def _inert(query, algebra):
    # RDFLib drops a literal false FILTER from the algebra (an empty filter list and false are alike to it), so the parse is read too.
    if any(isinstance(n, CompValue) and n.name == 'Filter' and _constant_expression(n.get('expr'), set())
           for n in _walk_query(parseQuery(query))):
        return True
    # Only the outer solution slice: $this is pre-bound, so DISTINCT $this
    # produces at most one row. Additional projected variables can produce more.
    outer = algebra['p']
    if isinstance(outer, CompValue) and outer.name == 'Slice':
        if 'length' in outer and outer['length'] == 0:
            return True
        child = outer['p']
        if (outer['start'] > 0 and child.name == 'Distinct'
                and child['p'].name == 'Project' and child['p']['PV'] == [Variable('this')]):
            return True
    nodes = list(_walk_query(algebra))
    triples = any(isinstance(n, CompValue) and n.name in ('BGP', 'TriplesBlock') and n.get('triples') for n in nodes)
    standards = (str(RDF), str(RDFS), str(OWL), str(XSD), str(SH))
    application_term = any(isinstance(n, URIRef) and not str(n).startswith(standards) for n in nodes)
    scopes = query_scopes(algebra)
    for scope in scopes:
        for node in scope['nodes']:
            # A filter no data can reach is no test, wherever it is.
            if isinstance(node, CompValue) and node.name == 'Filter' and _constant_expression(node['expr'], scope['constants']):
                return True
    # A join or correlation may restrict a data variable to a fixed value. A true
    # test still consults data; only a test proven false empties its pattern,
    # and that empties the query only through the operators that require it.
    if _proven_empty(algebra, {id(node): scope for scope in scopes for node in scope['nodes']}):
        return True
    return not triples or not application_term


def _proven_empty(node, scope_of):
    """Whether a pattern provably yields no solution: a filter proven false, or a zero-length slice, reached only through
    operators whose result is empty when that part is (join, filter, projection; a UNION only when every arm is). OPTIONAL's
    and MINUS's right sides, and anything not listed, never empty their parent."""
    if not isinstance(node, CompValue):
        return False
    name = node.name
    if name == 'Slice':
        return node.get('length') == 0 or _proven_empty(node['p'], scope_of)
    if name == 'Filter':
        return _proven_false(node['expr'], scope_of.get(id(node)), scope_of) or _proven_empty(node['p'], scope_of)
    if name == 'Join':
        return _proven_empty(node['p1'], scope_of) or _proven_empty(node['p2'], scope_of)
    if name == 'Union':
        return _proven_empty(node['p1'], scope_of) and _proven_empty(node['p2'], scope_of)
    if name in ('LeftJoin', 'Minus'):
        return _proven_empty(node['p1'], scope_of)
    if name in ('SelectQuery', 'Project', 'Distinct', 'Reduced', 'OrderBy', 'Extend', 'ToMultiSet'):
        return _proven_empty(node['p'], scope_of)
    return False


def _proven_false(expression, scope, scope_of):
    """A filter expression that is false for every solution of its pattern: EXISTS over a pattern proven empty, or a test
    over values the pattern fixes. A test mixing data and a constant stays a declared limit."""
    if isinstance(expression, CompValue) and expression.name == 'Builtin_EXISTS' and not _empty_exists(expression):
        return _proven_empty(expression['graph'], scope_of)
    if scope is None or not _constant_expression(expression, scope['fixed']):
        return False
    held = _constant_values(expression, scope['values'])
    try:
        return bool(held) and all(not EBV(value) for value in held)
    except Exception:
        return False


def unwritten_booleans(expression, text, accounted=()):
    """Boolean values a meaning holds that neither the constraint's text nor a supplied value states."""
    found = []
    def visit(node):
        if isinstance(node, dict):
            if str(node.get("datatype") or "").casefold().endswith("boolean") and node.get("lexical_form") in ("true", "false"):
                found.append(node["lexical_form"])
            for child in node.values():
                visit(child)
        elif isinstance(node, (list, tuple)):
            for child in node:
                visit(child)
    visit(expression)
    return [value for value in dict.fromkeys(found) if value not in accounted
            and not re.search(rf"(?<!\w){value}(?!\w)", text or "", re.I)]


# What leads from a shape to the shapes and list cells it is made of.
_SHAPE_REFERENCES = (SH.property, SH.node, SH['not'], SH['and'], SH['or'], SH.xone, SH.qualifiedValueShape,
                     RDF.first, RDF.rest)


def faithfulness_floor(artifact, *, allow_vacuous_target=False):
    """A rooted executable component, not just a target or a vacuous bound. ``allow_vacuous_target``: the target
    was configured, so its vacuity is the caller's recorded assumption, and the owner cannot move it."""
    graph = artifact.get("graph")
    if not isinstance(graph, Graph) or not no_synthetic_terms(graph):
        return False
    root = URIRef(artifact.get("root_shape_iri") or "")
    targets = (SH.targetClass, SH.targetNode, SH.targetSubjectsOf, SH.targetObjectsOf)
    if not any(any(graph.objects(root, predicate)) for predicate in targets):
        return False
    # A SHACL list node is an IRI or a blank node (SHACL 1.0, "SHACL lists"): a logical list is followed from its head
    # whichever the Core generator, a model or a person wrote.
    reachable, queue = set(), [root]
    while queue:
        node = queue.pop()
        if node in reachable:
            continue
        reachable.add(node)
        for predicate, obj in graph.predicate_objects(node):
            if isinstance(obj, BNode) or predicate in _SHAPE_REFERENCES:
                queue.append(obj)
    components = {SH.minCount, SH.maxCount, SH.hasValue, SH['in'], SH['class'], SH.datatype, SH.nodeKind,
                  SH.pattern, SH.minLength, SH.maxLength, SH.minInclusive, SH.maxInclusive, SH.minExclusive,
                  SH.maxExclusive, SH.equals, SH.disjoint, SH.lessThan, SH.lessThanOrEquals, SH.closed,
                  SH.qualifiedMinCount, SH.qualifiedMaxCount, SH.sparql}
    # A root AND requires each child, unlike OR, XOR, NOT or a condition.
    required, pending = set(), [root]
    while pending:
        shape = pending.pop()
        if shape in required:
            continue
        required.add(shape)
        for head in graph.objects(shape, SH['and']):
            try:
                pending.extend(graph.items(head))
            except ValueError:
                return False
    # "At least one" on the target's own property follows from the target: it tests nothing by itself.
    entailed = set()
    for predicate, inverse in ((SH.targetSubjectsOf, False), (SH.targetObjectsOf, True)):
        for target in graph.objects(root, predicate):
            for shape in required:
                for node in graph.objects(shape, SH.property):
                    path = graph.value(node, SH.path)
                    if path == target if not inverse else path is not None and graph.value(path, SH.inversePath) == target:
                        entailed.add(node)
    meaningful = False
    for node in reachable:
        for predicate, obj in graph.predicate_objects(node):
            if predicate in components:
                if predicate in (SH.minCount, SH.qualifiedMinCount) and obj.toPython() == 0:
                    continue
                if predicate == SH.minCount and obj.toPython() == 1 and node in entailed and not allow_vacuous_target:
                    continue
                if predicate == SH.sparql:
                    queries = list(graph.objects(obj, SH.select))
                    if not queries or any(query_inert(str(q)) for q in queries):
                        return False
                meaningful = True
    return meaningful


# A Core bound and the side of its threshold; the integer bounds also hold the strict form of their neighbour
# (minCount 101 is "> 100", maxCount 2 is "< 3").
_CORE_BOUNDS = {SH.minCount: ">=", SH.qualifiedMinCount: ">=", SH.minLength: ">=", SH.minInclusive: ">=",
                SH.minExclusive: ">", SH.maxCount: "<=", SH.qualifiedMaxCount: "<=", SH.maxLength: "<=",
                SH.maxInclusive: "<=", SH.maxExclusive: "<"}
_INTEGER_BOUNDS = {SH.minCount, SH.qualifiedMinCount, SH.minLength, SH.maxCount, SH.qualifiedMaxCount, SH.maxLength}
# What a violation query states for a requirement's comparison: its negation ("at least 100" is violated by "< 100").
_NEGATED = {">=": "<", ">": "<=", "<": ">=", "<=": ">", "=": "!=", "!=": "="}
# A negation right before a comparison phrase (at most one word between): "cannot exceed", "must not be more than".
_NEGATION_BEFORE = re.compile(r"\b(?:not|never|cannot|(?:can|must|should|won|shan|does|do|did|is|are|was|were|has|"
                              r"have|had|would|could|may|might|need)n['’]t)\s+(?:\w+\s+)?$", re.IGNORECASE)


def _decimal(value):
    from decimal import Decimal, InvalidOperation
    try:
        number = value.toPython() if hasattr(value, "toPython") else value
        if isinstance(number, bool):
            return None
        return Decimal(str(number))
    except (InvalidOperation, ValueError, TypeError):
        return None


def _artifact_numbers(artifact):
    """What an artifact states about numbers: its Core bounds as (operator, value) pairs, the numbers its shapes
    require as values (``sh:hasValue``, ``sh:in``), the numeric comparisons of its SPARQL queries
    (``sparql_inspection.query_comparisons``) and how many queries it has. A shape reached only through ``sh:not``
    is left out: there a bound means its opposite."""
    from text2shacl.generation.sparql.inspection import query_comparisons
    graph = artifact.get("graph")
    bounds, values, compared, queries = set(), set(), [], 0
    if not isinstance(graph, Graph):
        return bounds, values, compared, queries
    reachable, queue = set(), [URIRef(artifact.get("root_shape_iri") or "")]
    while queue:
        node = queue.pop()
        if node in reachable:
            continue
        reachable.add(node)
        for predicate, obj in graph.predicate_objects(node):
            if predicate != SH['not'] and (isinstance(obj, BNode) or predicate in _SHAPE_REFERENCES):
                queue.append(obj)
    for node in reachable:
        for predicate, obj in graph.predicate_objects(node):
            value = _decimal(obj) if isinstance(obj, RDFLiteral) else None
            if predicate in _CORE_BOUNDS and value is not None:
                operator = _CORE_BOUNDS[predicate]
                bounds.add((operator, value))
                if predicate in _INTEGER_BOUNDS:
                    bounds.add((">", value - 1) if operator == ">=" else ("<", value + 1))
            elif predicate == SH.hasValue and value is not None:
                values.add(value)
            elif predicate == SH['in']:
                try:
                    values.update(v for v in (_decimal(item) for item in graph.items(obj)
                                              if isinstance(item, RDFLiteral)) if v is not None)
                except ValueError:
                    pass
            elif predicate == SH.sparql:
                for query in graph.objects(obj, SH.select):
                    compared += query_comparisons(str(query))
                    queries += 1
    return bounds, values, compared, queries


def _canonical(operator, value):
    """One form for two comparisons equal over integers: ``>= N`` is ``> N-1``, ``<= N`` is ``< N+1`` (an integral N
    only: no integer stands next to 0.5)."""
    if value == value.to_integral_value():
        if operator == ">=":
            return ">", value - 1
        if operator == "<=":
            return "<", value + 1
    return operator, value


def _near(threshold):
    """The constants a query may write for a threshold: the number, and the integer next to it for an integral one."""
    value = threshold["value"]
    return {value, value - 1, value + 1} if value == value.to_integral_value() else {value}


def _states(comparison, threshold) -> bool:
    """Whether one query comparison states ``threshold``: in a violation context (not negated) its negation, in a
    negated one (inside NOT EXISTS or ``!``) the threshold itself; a "between" bound either strictness; an "exactly"
    by ``!=`` (or ``=`` negated), or by one of its two sides, which ``_query_keeps`` then requires both of."""
    if comparison["negated"] is None:
        return False
    operator, value = threshold["operator"], threshold["value"]
    found = _canonical(comparison["op"], comparison["value"])
    if operator == "=":
        sides = ("=", ">=", "<=") if comparison["negated"] else ("!=", "<", ">")
        return any(found == _canonical(side, value) for side in sides)
    variants = [operator] + ([{">=": ">", "<=": "<"}[operator]] if threshold.get("loose") else [])
    return any(found == _canonical(variant if comparison["negated"] else _NEGATED[variant], value) for variant in variants)


def _sense(operator):
    return "below" if operator in ("<", "<=") else "above" if operator in (">", ">=") else None


def _query_keeps(threshold, compared, required) -> Optional[str]:
    """None when the queries keep ``threshold``, else why not: "missing" (no comparison with its number),
    "reversed" (a comparison with its number states another direction or strictness, or one it needs is absent),
    "unread" (its number compared only where polarity is not read), "contradictory" (an AND of violations below and
    above, which no single value meets)."""
    near = _near(threshold)
    relevant = [c for c in compared if c["value"] in near]
    if not relevant:
        # A query states exactly 0 and 1 by its pattern ("at least one": a NOT EXISTS; "at most one": two distinct
        # values), with no number: nothing to compare.
        return None if threshold["value"] in (0, 1) else "missing"
    if all(c["negated"] is None for c in relevant):
        return "unread"
    # A violation context ANDing a violation below a number with one above it can never hold for one value: an
    # unsatisfiable report ("< 3 && > 3"), never a kept threshold.
    for c in relevant:
        if c["negated"] is False and c.get("conjunction") is not None and any(
                d is not c and d["negated"] is False and d.get("conjunction") == c["conjunction"]
                and _sense(d["op"]) and _sense(c["op"]) and _sense(d["op"]) != _sense(c["op"]) for d in compared):
            return "contradictory"
    # A comparison with this number must state some threshold of the text that writes it, never another direction.
    if any(not any(_states(c, other) for other in required if c["value"] in _near(other)) for c in relevant):
        return "reversed"
    stating = [c for c in relevant if _states(c, threshold)]
    if threshold["operator"] == "=":
        value = threshold["value"]
        whole = {_canonical(c["op"], c["value"]) for c in stating}
        if not ({_canonical("!=", value), _canonical("=", value)} & whole
                or {_canonical("<", value), _canonical(">", value)} <= whole
                or {_canonical(">=", value), _canonical("<=", value)} <= whole):
            return "reversed"
        return None
    return None if stating else "reversed"


def unpreserved_thresholds(text, artifact=None, *, query=None):
    """The explicit quantitative thresholds of a constraint's ``text`` that a draft does not keep, in text order:
    {"phrase", "operator", "value", "problem"} each. A threshold is what ``semantic_comparators`` reads
    conservatively: an ordered comparison directly attached to a number ("at least 100", "no more than one", "fewer
    than 3"), an "exactly N", or the two bounds of a "between A and B" (either strictness). A negation right before
    a comparison ("cannot exceed three") turns it round (``<= 3``); a negated "exactly" or "between" is not read and
    nothing keeps it ("unread").

    Core: kept by a bound with the same number on the same side (``sh:minCount 100`` for "at least 100";
    ``sh:minCount 101`` or ``sh:minExclusive 100`` for "more than 100"; both bounds, or ``sh:hasValue``/``sh:in``,
    for "exactly").

    SPARQL (``query``: a query alone, with no artifact): read with ``sparql_inspection.query_comparisons``, the
    comparisons of an expression with a numeric constant. A query reports violations, so a comparison in a violation
    context must state the threshold's negation ("at least 100": ``< 100`` or ``<= 99``), and one inside NOT EXISTS
    or ``!`` the threshold itself (``> 18`` for "over 18"); the integer next to an integral threshold may stand for
    it, never next to a fractional one. Kept only by a comparison stating it, and with no comparison of its number
    stating anything else ("reversed"); a number compared only inside IF, COALESCE, BIND or an OPTIONAL's condition
    is not read ("unread"), nor one written outside a comparison (a pattern's ``{10}``: "missing"). Exactly 0 and 1
    with no comparison of them are kept: a query states them by its pattern (NOT EXISTS, two distinct values).

    A floor against obvious weakening and contradiction, not a proof of equivalence: it never reads which property
    or path a threshold is about, a comparison between two variables, nor a number the scanner does not read as a
    threshold ("3 authors" with no comparator); it never rejects a draft for a number it does not read. What it
    cannot read for a threshold it does read, it refuses: false refusals over a knowingly contradictory draft."""
    from text2shacl.text.comparators import comparisons, exact_numbers, ranges
    text = text or ""
    required, unread = [], []
    for threshold in [*comparisons(text, spans=True), *exact_numbers(text), *ranges(text)]:
        # The scanner reads no negation it does not phrase itself ("no more than"): one right before the comparison
        # ("cannot exceed three", "must not be more than 5") turns it round; a negated "exactly" or "between" is not
        # read, so nothing keeps it.
        if _NEGATION_BEFORE.search(text[:threshold["start"]]):
            if threshold["operator"] == "=" or threshold.get("loose"):
                unread.append(threshold)
                continue
            threshold = {**threshold, "operator": _NEGATED[threshold["operator"]]}
        required.append(threshold)
    if not required and not unread:
        return []
    bounds, values, compared, queries = _artifact_numbers(artifact or {})
    if query is not None:
        from text2shacl.generation.sparql.inspection import query_comparisons
        compared = compared + query_comparisons(query)
        queries += 1
    missing = [{"phrase": t["phrase"], "operator": t["operator"], "value": str(t["value"]), "problem": "unread"}
               for t in unread]
    for threshold in required:
        operator, value = threshold["operator"], threshold["value"]
        variants = [operator] + ([{">=": ">", "<=": "<"}[operator]] if threshold.get("loose") else [])
        if operator == "=":
            core = ((">=", value) in bounds and ("<=", value) in bounds) or value in values
        else:
            core = any((variant, value) in bounds for variant in variants)
        problem = None if core else _query_keeps(threshold, compared, required) if queries else "missing"
        if problem:
            missing.append({"phrase": threshold["phrase"], "operator": operator, "value": str(value), "problem": problem})
    return missing


def _stop_class(failure):
    explicit = failure.get("class") or failure.get("failure_class")
    if explicit in OPERATIONAL_STOPS:
        return explicit
    if failure.get("kind") != "OPERATIONAL":
        return None
    error = failure.get("error_type") or ""
    if error == "budget_exhausted":
        return "RESOURCE_EXHAUSTED"
    if error == "backend":
        return "BACKEND_UNAVAILABLE"
    if error in ("malformed_json", "invalid_schema", "invalid_synthesis_response", "invalid_correction_response"):
        return "OUTPUT_UNUSABLE"
    if error.startswith("internal_") or error in ("inconsistent_state", "runner_failure"):
        return "SOFTWARE_FAILURE"
    return None


def completion_audit(state):
    contributions = state.get("contributions") or state.get("constraint_contributions") or []
    if isinstance(contributions, dict):
        contributions = list(contributions.values())
    by_id = {c["constraint_id"]: c for c in contributions if c.get("included", True)}
    failures = {f["constraint_id"]: f for f in state.get("constraint_execution_failures") or []}
    configured = {s["constraint_id"] for s in state.get("ontology_target_selections") or []
                  if s["selection"].get("source") == "configured"}
    # A NO_CONSTRAINT grounding imposes nothing, by decision: covered, with no contribution.
    inert = {g["constraint_id"] for g in state.get("semantic_groundings") or [] if g.get("status") == "NO_CONSTRAINT"}
    coverage = []
    for constraint in state.get("constraints") or []:
        cid = constraint["constraint_id"]
        item, failure = by_id.get(cid), failures.get(cid, {})
        if item and faithfulness_floor(item.get("artifact") or {}, allow_vacuous_target=cid in configured):
            coverage.append({"constraint_id": cid, "status": "CONTRIBUTED", "mode": item.get("completion_mode", "NORMAL")})
        elif cid in inert and not failure:
            coverage.append({"constraint_id": cid, "status": "NO_CONSTRAINT"})
        elif (stop := _stop_class(failure)) in OPERATIONAL_STOPS:
            coverage.append({"constraint_id": cid, "status": "OPERATIONAL_STOP", "class": stop})
        else:
            coverage.append({"constraint_id": cid, "status": "coverage_invariant_violation"})
    return coverage


def _leaves(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from _leaves(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _leaves(child)
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
        yield str(value)


def derive_source(*, decision, basis=None, facts=(), catalog_terms=(), domain_context=None,
                  evidence_entities=(), model_selected=False):
    basis = basis or {}
    decided = set(_leaves(decision))
    cited = set(basis.get("fact_ids") or ())
    for fact in facts:
        if fact.get("fact_id") in cited and decided & set(_leaves({k: fact[k] for k in ("subject", "object", "value") if k in fact})):
            return "ONTOLOGY_SUPPORTED"
    quote = basis.get("quote")
    for term in catalog_terms:
        if term.get("iri") in decided and quote and set(tokens(quote)) & set(tokens(term.get("label") or "")):
            return "ONTOLOGY_SUPPORTED"
    if quote and domain_context and quote in domain_context:
        return "CONTEXT_SUPPORTED"
    if decided & {e.get("iri") if isinstance(e, dict) else e for e in evidence_entities}:
        return "CONTEXT_SUPPORTED"
    return "MODEL_INFERENCE" if model_selected else "AUTOMATIC_FALLBACK"


def unrecorded_material_decisions(*, links=(), targets=(), literals=(), assumptions=(), accounted_values=()):
    missing = []
    for kind, entries in (("TERM", links), ("TARGET", targets)):
        for entry in entries:
            method = entry.get("method") or (entry.get("decided_by") or {}).get("method") or (
                (entry.get("decision") or {}).get("decided_by") or {}).get("method") or (entry.get("decision") or {}).get("method")
            if method != "automatic_best_effort":
                continue
            def accounts(a):
                if a.get("constraint_id") != entry.get("constraint_id") or a.get("kind") != kind:
                    return False
                part = a.get("decision", {}).get("term" if kind == "TERM" else "target") or {}
                iri = entry.get("iri") or entry.get("uri") or entry.get("entity_iri") or (
                    entry.get("target") or {}).get("iri") or (entry.get("selection", {}).get("target") or {}).get("uri")
                if iri is not None and part.get("iri") != iri:
                    return False
                return kind != "TERM" or part.get("mention_id") == entry.get("mention_id")
            if not any(accounts(a) for a in assumptions):
                missing.append({"kind": kind, "constraint_id": entry.get("constraint_id"), "mention_id": entry.get("mention_id")})
    accounted = set(map(str, accounted_values)) | {str(a["decision"]["value"]["lexical_form"])
        for a in assumptions if a.get("kind") == "VALUE" and "value" in a.get("decision", {})}
    missing += [{"kind": "VALUE", "lexical_form": str(value)} for value in literals if str(value) not in accounted]
    return missing


def check_clarification_term(graph, term, role, *, prefixes=None, external=False, shape_namespace=None):
    """Resolve and check an explicit term without changing the ontology graph."""
    _text(term)
    if role not in ("property", "class", "individual", "datatype"):
        raise ValueError("unknown term role")
    namespaces = {str(p): str(n) for p, n in graph.namespaces()}
    namespaces.update(prefixes or {})
    prefix, sep, local = term.partition(":")
    if sep and prefix in namespaces:
        term = namespaces[prefix] + local
    elif not (re.match(r"[A-Za-z][A-Za-z0-9+.-]*://", term)
              or term.startswith(("urn:", "did:", "tag:", "mailto:", "doi:"))):
        raise ValueError("term must be a full IRI or a declared QName")
    if not re.fullmatch(r'[^\s<>"{}|^`\\]+', term) or _reserved(term, shape_namespace):
        raise ValueError("reserved or invalid term IRI")
    try:
        parsed = urlsplit(term)
        if ("://" in term and not parsed.hostname) or re.search(r"%(?![0-9a-fA-F]{2})|[\x00-\x20\x7f]", term):
            raise ValueError("invalid full IRI")
    except ValueError as exc:
        raise ValueError("invalid full IRI") from exc
    if type(external) is not bool:
        raise ValueError("external must be boolean")
    iri = URIRef(term)
    types = set(graph.objects(iri, RDF.type))
    roles = set()
    if types & {OWL.Class, RDFS.Class}:
        roles.add("class")
    if types & {RDF.Property, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty} or any(graph.triples((None, iri, None))):
        roles.add("property")
    if OWL.NamedIndividual in types or types - {OWL.Class, RDFS.Class, RDF.Property, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty, RDFS.Datatype}:
        roles.add("individual")
    if RDFS.Datatype in types or term.startswith(str(XSD)):
        roles.add("datatype")
    standard = term.startswith((str(RDF), str(RDFS), str(OWL), str(SH), str(XSD)))
    if standard and not any(term in namespace for namespace in (RDF, RDFS, OWL, SH, XSD)):
        raise ValueError("unknown standard vocabulary term")
    if standard:
        if term in (str(RDFS.Resource), str(OWL.Thing), str(RDFS.Class), str(OWL.Class)):
            roles.add("class")
        elif term.startswith(str(XSD)) or term in (str(RDF.langString), str(RDF.XMLLiteral)):
            roles.add("datatype")
        elif term in (str(RDF.type), str(RDF.value), str(RDFS.label), str(RDFS.subClassOf), str(RDFS.domain), str(RDFS.range)):
            roles.add("property")
        if role not in roles:
            raise ValueError("standard vocabulary term is not role compatible")
    elif roles:
        if role not in roles:
            raise ValueError("term role does not match ontology")
    elif not external:
        raise ValueError("term is not in ontology; explicit external true is required")
    return term
