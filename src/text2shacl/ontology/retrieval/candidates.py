"""Candidate retrieval over an ``OntologyCatalog``: exact (3A), lexical / fuzzy (3B) and semantic (3C)
channels, separately.

Each channel has its own normalization, index and signals; they are not combined here (a later step).
Exact retrieval, below, finds every entity with an exactly equal name. Lexical retrieval
(``build_lexical_index`` / ``retrieve_lexical_candidates``) ranks names by one explicit metric. Semantic
retrieval (``build_semantic_index`` / ``retrieve_semantic_candidates``, at the end of this module) ranks
labels, aliases, definitions and derived names by the cosine of embeddings from an injected embedder.

Exact candidate retrieval: mention text -> every entity with that exact name.

    index = build_exact_index(catalog)
    result = retrieve_exact_candidates(mention, index)
    result.candidate_set          # CandidateSet: every exact match, grouped by URI, no winner

Deliberately conservative: it answers "which entities have a name that, after a
minimal explicit normalization (``normalize_exact``), equals this mention?",
never "which entity does the user mean?". It returns 0..N ``LinkCandidate``s —
all of them when several entities share a name — and selects nothing: no
``EntityLink``, no ``no_link``, no ranking (candidates in URI order; the score
1.0 of an exact signal means "normalized equality", not a probability). That is
for the future Ontology Linker, after combining methods.

Names indexed: an entity's ``labels`` and ``aliases`` (asserted annotations) and
its ``derived_names`` (``local_name``, ``split_local_name``). Never its
``definitions`` or other ``annotations``: a definition containing a word does
not make that word a name of the entity.

The index is built once from a catalog and read-only (it is not part of the
catalog: the catalog holds data, retrieval layers hold indexes); no singleton,
no global cache, no persistence. Nothing here imports the multi-agent runtime,
and no agent uses this module yet.
"""

from __future__ import annotations

import math
import numbers
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Dict, List, Literal, Mapping, Optional, Protocol, Sequence, Tuple

from text2shacl.ontology.catalog import OntologyCatalog
from text2shacl.ontology.retrieval.term_matching import split_camel
from text2shacl.understanding.linking.contracts import (
    MENTION_KINDS,
    CandidateSet,
    LinkCandidate,
    RetrievalSignal,
    is_mention_id,
    validate_candidate_set,
)
from text2shacl.understanding.ontology_contracts import (
    PROPERTY_ENTITY_TYPES,
    ContractViolation,
    EvidenceProducer,
    LexicalMatchEvidence,
    validate_evidence,
)

# The one name of the normalization below: every exact signal and evidence carries it.
EXACT_NORMALIZATION_VERSION = "exact-normalization/1"
EXACT_METHOD = "exact"
# What an exact signal's score means: normalized equality (never a probability, never a ranking).
EXACT_SCORE = 1.0

_WHITESPACE = re.compile(r"\s+")


def normalize_exact(text: str) -> str:
    """``exact-normalization/1``: Unicode NFC, trim, every run of whitespace to one space, casefold, NFC again
    (casefolding can leave a non-composed sequence). Nothing else: no stemming, no stopwords, no accent
    removal (``résumé`` stays distinct from ``resume``), no punctuation removal, no camelCase splitting
    (split names are indexed as their own ``split_local_name``), no substring."""
    text = unicodedata.normalize("NFC", text)
    text = _WHITESPACE.sub(" ", text).strip()
    return unicodedata.normalize("NFC", text.casefold())


# Mention expected kind -> the entity types a candidate may have (at least one; a filter, not a score).
# ``undeclared`` is a possible PROPERTY (undeclared predicates are in the catalog) but never a CLASS or an
# INDIVIDUAL: nothing about it is inferred.
KIND_COMPATIBILITY = MappingProxyType({
    "CLASS": frozenset({"class"}),
    "PROPERTY": frozenset({*PROPERTY_ENTITY_TYPES, "undeclared"}),
    "INDIVIDUAL": frozenset({"individual"}),
    "UNKNOWN": None,  # no filter
})

# "definition" only in the semantic index: a definition describes an entity, it does not name it.
NameSource = Literal["label", "alias", "definition", "derived_name"]


@dataclass(frozen=True)
class NameTarget:
    """One indexed text of one entity, with its provenance; shared by the exact, lexical and semantic index.
    ``source`` label / alias / definition: an asserted annotation (``predicate``, ``language``, ``fact_key``
    of its triple); derived_name: computed from the URI
    (``derivation`` local_name / split_local_name, ``derivation_version``), no triple, so no fact key."""

    uri: str
    source: NameSource
    text: str
    predicate: Optional[str] = None
    language: Optional[str] = None
    datatype: Optional[str] = None
    fact_key: Optional[str] = None
    derivation: Optional[str] = None
    derivation_version: Optional[str] = None

    def sort_key(self) -> Tuple:
        return (self.uri, self.source, self.text, self.predicate or "", self.language or "", self.datatype or "",
                self.derivation or "")


# The exact index's name for its targets (3A); the same record as the lexical index's.
ExactTarget = NameTarget


@dataclass(frozen=True)
class EntitySummary:
    entity_types: Tuple[str, ...]
    qname: Optional[str]
    label: Optional[str]


@dataclass(frozen=True)
class ExactIndex:
    """normalized name -> every target with that name (several URIs, a URI under several names). Read-only."""

    entries: Mapping[str, Tuple[ExactTarget, ...]]
    entities: Mapping[str, EntitySummary]
    normalization_version: str = EXACT_NORMALIZATION_VERSION

    def lookup(self, text: str) -> Tuple[ExactTarget, ...]:
        """Every target whose name normalizes to ``normalize_exact(text)`` (empty for none)."""
        return self.entries.get(normalize_exact(text), ())


# The asserted names of an entity (source, OntologyEntity field): what the exact and lexical index hold.
_NAME_FIELDS = (("label", "labels"), ("alias", "aliases"))


def _catalog_names(catalog: OntologyCatalog, fields=_NAME_FIELDS) -> Tuple[List[NameTarget], Dict[str, EntitySummary]]:
    """Every text an index may hold — the literal values of ``fields`` (labels and aliases unless asked
    otherwise; never generic annotations) and the derived names — and each entity's summary. Shared by the
    exact, lexical and semantic index."""
    names: List[NameTarget] = []
    entities: Dict[str, EntitySummary] = {}
    for uri in catalog:
        entity = catalog[uri]
        # Display label: the first asserted label with text (a blank label is no display label), or None.
        entities[uri] = EntitySummary(tuple(entity["entity_types"]), entity["qname"],
                                      next((a["value"] for a in entity["labels"] if a["value"].strip()), None))
        names += [NameTarget(uri, source, a["value"], a["predicate"], a["language"], a["datatype"], a["fact_key"])
                  for source, field in fields for a in entity[field]
                  if a.get("value_kind", "literal") == "literal"]
        names += [NameTarget(uri, "derived_name", d["value"], derivation=d["method"],
                             derivation_version=d["method_version"]) for d in entity["derived_names"]]
    return names, entities


def _grouped(names: List[NameTarget], normalize: Callable[[str], str]) -> Mapping[str, Tuple[NameTarget, ...]]:
    entries: Dict[str, List[NameTarget]] = defaultdict(list)
    for target in names:
        key = normalize(target.text)
        if key:
            entries[key].append(target)
    return MappingProxyType({key: tuple(sorted(targets, key=NameTarget.sort_key))
                             for key, targets in sorted(entries.items())})


def build_exact_index(catalog: OntologyCatalog) -> ExactIndex:
    """The exact index of ``catalog``: labels, aliases and derived names of every entity; nothing else."""
    names, entities = _catalog_names(catalog)
    return ExactIndex(_grouped(names, normalize_exact), MappingProxyType(dict(sorted(entities.items()))))


def kind_allows(expected_kind: str, entity_types) -> bool:
    """Whether an entity with ``entity_types`` may be a candidate for a mention of ``expected_kind`` (at least
    one compatible type; punning passes once)."""
    allowed = KIND_COMPATIBILITY[expected_kind]
    return allowed is None or bool(allowed & set(entity_types))


@dataclass(frozen=True)
class ExactRetrieval:
    """``candidate_set``: the CandidateSet (contract-valid). ``matches``: every matched name with its full
    provenance (label / alias / derived name, predicate, language, fact key, derivation), per candidate in
    URI order. ``evidence``: one ``lexical_match`` Evidence per match, only when the caller supplied evidence
    ids (else empty: the retriever owns no evidence store)."""

    candidate_set: CandidateSet
    matches: Tuple[ExactTarget, ...]
    evidence: Tuple[LexicalMatchEvidence, ...]


def _signal_source(target: ExactTarget) -> str:
    # RetrievalSignal.matched_source distinguishes asserted annotations from derived names; label vs alias
    # stays in ``matches`` and in the evidence (its fact key names the triple, hence the predicate).
    return "derived_name" if target.source == "derived_name" else "annotation"


def _evidence(target: ExactTarget, mention_id: str, evidence_id: str, producer: EvidenceProducer,
              ontology_ref: Optional[str]) -> LexicalMatchEvidence:
    return validate_evidence({
        "evidence_id": evidence_id, "kind": "lexical_match",
        "dedupe_key": f"lex:{mention_id}:{target.uri}:{EXACT_NORMALIZATION_VERSION}:{target.source}:"
                      f"{target.predicate or target.derivation}:{target.language or ''}:{target.text}",
        "fact_key": None, "ontology_ref": ontology_ref, "produced_by": dict(producer),
        "mention_id": mention_id, "uri": target.uri, "matched_text": target.text,
        "matched_source": _signal_source(target), "annotation_fact_key": target.fact_key,
        "method": EXACT_METHOD, "method_version": EXACT_NORMALIZATION_VERSION})


def _mention_fields(mention) -> Tuple[str, str, str]:
    """(mention_id, text, expected_kind) of an OntologyMention; a malformed one is refused, never guessed."""
    mention_id, text, kind = mention.get("mention_id"), mention.get("text"), mention.get("expected_kind")
    if not is_mention_id(mention_id):
        raise ContractViolation("mention.mention_id", f"{mention_id!r} is not a mention id")
    if not isinstance(text, str):
        raise ContractViolation("mention.text", "must be a string")
    if kind not in MENTION_KINDS:
        raise ContractViolation("mention.expected_kind", f"{kind!r} is not one of {', '.join(MENTION_KINDS)}")
    return mention_id, text, kind


def retrieve_exact_candidates(mention, index: ExactIndex, *,
                              new_evidence_id: Optional[Callable[[], str]] = None,
                              produced_by: Optional[EvidenceProducer] = None,
                              ontology_ref: Optional[str] = None, across_kinds: bool = False) -> ExactRetrieval:
    """Every entity of ``index`` with a name exactly equal (``normalize_exact``) to the mention's text and an
    entity type its ``expected_kind`` allows, as a CandidateSet — one LinkCandidate per URI, in URI order,
    one exact RetrievalSignal per distinct (source, matched text). No match is an empty candidate list (not an
    error, not a ``no_link``). ``mention``: an OntologyMention (only its id, text and expected kind are read).

    ``across_kinds``: also the exact names of entities of any other type. The expected kind is the wording's
    expectation, never an ontology fact ("exactly one publisher" may name a property): an entity the text names
    exactly is offered with its real entity types, and the Linker decides. Only this channel crosses kinds — a
    lexical or semantic neighbour of another type stays filtered — and the Linker's boundary admits a kind-mismatched
    URI only with an exact signal (``ontology_linker.CHECK_EXACT_ACROSS_KIND``). Off by default (the retriever's own
    contract); the productive runner turns it on.

    Evidence: with ``new_evidence_id`` (the caller's id allocator, e.g. a future evidence store) and
    ``produced_by``, one ``lexical_match`` Evidence per match is built and each signal cites the first
    evidence of its group; without them, signals carry no evidence id and ``matches`` keeps the provenance."""
    mention_id, text, kind = _mention_fields(mention)
    if (new_evidence_id is None) != (produced_by is None):
        raise ValueError("new_evidence_id and produced_by go together")
    by_uri: Dict[str, List[ExactTarget]] = defaultdict(list)
    for target in index.lookup(text):
        if across_kinds or kind_allows(kind, index.entities[target.uri].entity_types):
            by_uri[target.uri].append(target)
    candidates: List[LinkCandidate] = []
    matches: List[ExactTarget] = []
    evidence: List[LexicalMatchEvidence] = []
    for uri in sorted(by_uri):
        targets = sorted(by_uri[uri], key=ExactTarget.sort_key)
        groups: Dict[Tuple[str, str], List[str]] = {}
        for target in targets:
            ids = groups.setdefault((_signal_source(target), target.text), [])
            if new_evidence_id is not None:
                record = _evidence(target, mention_id, new_evidence_id(), produced_by, ontology_ref)
                evidence.append(record)
                ids.append(record["evidence_id"])
        signals: List[RetrievalSignal] = [
            {"method": EXACT_METHOD, "score": EXACT_SCORE, "matched_text": matched_text, "matched_source": source,
             "evidence_id": ids[0] if ids else None, "method_version": EXACT_NORMALIZATION_VERSION}
            for (source, matched_text), ids in sorted(groups.items())]
        summary = index.entities[uri]
        candidates.append({"mention_id": mention_id, "uri": uri, "entity_types": list(summary.entity_types),
                           "display": {"qname": summary.qname, "label": summary.label},
                           "retrieval_evidence": signals})
        matches.extend(targets)
    candidate_set: CandidateSet = {"mention_id": mention_id,
                                   "methods_run": [{"method": EXACT_METHOD, "truncated": False}],
                                   "candidates": candidates}
    return ExactRetrieval(validate_candidate_set(candidate_set), tuple(matches), tuple(evidence))


# --- lexical / fuzzy retrieval ---------------------------------------------------------------------------
#
# The second channel: names lexically similar to the mention, by ONE explicit metric. A lexical score is a
# candidate-generation and ranking signal only: never a probability, never comparable with the exact
# channel's 1.0 or a future semantic score, never a decision — and a retrieval signal is never an
# authorization (only an EntityLink of the future Ontology Linker makes a URI usable).

LEXICAL_METHOD = "lexical"
LEXICAL_NORMALIZATION_VERSION = "lexical-normalization/1"
LEXICAL_METRIC_VERSION = "normalized-levenshtein/1"
# The one method_version of every lexical signal and evidence: the metric and the normalization.
LEXICAL_METHOD_VERSION = f"{LEXICAL_METRIC_VERSION}+{LEXICAL_NORMALIZATION_VERSION}"

# Token separators (lexical-normalization/1): underscore, hyphen-minus and the Unicode hyphens and dashes.
_SEPARATORS = re.compile(r"[_\-‐-―]+")


def normalize_lexical(text: str) -> str:
    """``lexical-normalization/1``: Unicode NFC; camelCase / PascalCase split into words
    (``term_matching.split_camel``: ``hasAuthor`` -> ``has Author``, ``XMLParser`` -> ``XML Parser``); ``_``,
    ``-`` and Unicode hyphens/dashes as word boundaries; whitespace collapsed and trimmed; casefold; NFC.
    Nothing else: no stemming, no stopwords, no token removal or reordering, no accent removal (``résumé``
    stays ``résumé``), no translation or synonyms. Distinct from ``normalize_exact`` on purpose."""
    text = unicodedata.normalize("NFC", text)
    text = _SEPARATORS.sub(" ", split_camel(text))
    text = _WHITESPACE.sub(" ", text).strip()
    return unicodedata.normalize("NFC", text.casefold())


def _lexical_pattern(pattern: str) -> Dict[str, int]:
    """One bit per Unicode code point position; repeated characters share a mask."""
    masks: Dict[str, int] = {}
    for position, char in enumerate(pattern):
        masks[char] = masks.get(char, 0) | (1 << position)
    return masks


def _pattern_distance(pattern: str, text: str, masks: Mapping[str, int]) -> int:
    """Myers' exact bit-vector recurrence for the ordinary Levenshtein DP.

    Positive/negative encode adjacent row differences (+1/-1); addition carries
    propagate the diagonal transitions. The high bit gives the change in the
    final row's distance for each text column. Only the pattern's low bits are
    retained: higher bits cannot affect them. Python ints span arbitrarily many
    words, so this also handles patterns longer than a machine word exactly.
    """
    if pattern == text:
        return 0
    length = len(pattern)
    if not length:
        return len(text)
    score = length
    high = 1 << (length - 1)
    mask = (1 << length) - 1
    positive, negative = mask, 0
    for char in text:
        equal = masks.get(char, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        positive_h = negative | ~(horizontal | positive)
        negative_h = positive & horizontal
        score += bool(positive_h & high) - bool(negative_h & high)
        positive_h = (positive_h << 1) | 1
        negative_h <<= 1
        positive = (negative_h | ~(vertical | positive_h)) & mask
        negative = positive_h & vertical
    return score


def levenshtein_distance(a: str, b: str) -> int:
    """Exact insertion/deletion/substitution distance over Unicode code points.

    Bit-parallel dynamic programming, with the shorter string as the pattern;
    O(len(longer) * ceil(len(shorter) / integer-word-bits)) integer word work.
    """
    if a == b:
        return 0
    if len(a) > len(b):
        a, b = b, a
    return _pattern_distance(a, b, _lexical_pattern(a))


def _lexical_scorer(query: str) -> Callable[[str], float]:
    """Compile once per retrieval; the local pattern is read-only while scoring."""
    masks = _lexical_pattern(query)

    def score(name: str) -> float:
        longest = max(len(query), len(name))
        return 1.0 if longest == 0 else 1.0 - _pattern_distance(query, name, masks) / longest

    return score


def lexical_similarity(a: str, b: str) -> float:
    """``normalized-levenshtein/1`` over two lexically normalized strings: ``1 - distance / max(len)``, in
    [0, 1]. 1.0: equal after lexical normalization. 0.0: no measurable similarity — the distance is the
    longer length, i.e. no character of one can be kept in an alignment with the other. Two empty strings
    are equal (1.0). Not a probability."""
    longest = max(len(a), len(b))
    return 1.0 if longest == 0 else 1.0 - levenshtein_distance(a, b) / longest


@dataclass(frozen=True)
class LexicalIndex:
    """lexically normalized name -> every target with that name. Its own normalization and index: not the
    ExactIndex, and not part of the catalog. Read-only."""

    entries: Mapping[str, Tuple[NameTarget, ...]]
    entities: Mapping[str, EntitySummary]
    normalization_version: str = LEXICAL_NORMALIZATION_VERSION
    method_version: str = LEXICAL_METHOD_VERSION


def build_lexical_index(catalog: OntologyCatalog) -> LexicalIndex:
    """The lexical index of ``catalog``: the same names as the exact index (labels, aliases, derived names;
    never definitions or other annotations), under ``normalize_lexical``."""
    names, entities = _catalog_names(catalog)
    return LexicalIndex(_grouped(names, normalize_lexical), MappingProxyType(dict(sorted(entities.items()))))


@dataclass(frozen=True)
class LexicalMatch:
    """One scored name: the target (full provenance), its lexically normalized form and its score."""

    target: NameTarget
    normalized_name: str
    score: float


@dataclass(frozen=True)
class LexicalRetrieval:
    """``candidate_set``: contract-valid, candidates by best score then URI, each with the signals of its
    best-scoring names. ``matches``: every scored name of every returned candidate (diagnosis, provenance:
    label / alias / derived name, predicate, language, fact key). ``best_scores``: URI -> best score of each
    returned candidate. ``evidence``: one ``retrieval_signal`` Evidence per returned candidate, only when the
    caller supplied evidence ids."""

    candidate_set: CandidateSet
    matches: Tuple[LexicalMatch, ...]
    best_scores: Mapping[str, float]
    evidence: Tuple[Dict, ...]


def _retention(limit, min_score, low: float, high: float) -> None:
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit is None (no truncation) or a positive integer")
    if min_score is not None and (isinstance(min_score, bool) or not isinstance(min_score, (int, float))
                                  or not low <= min_score <= high):
        raise ValueError(f"min_score is None (no threshold asked) or a number in [{low:g}, {high:g}]")


def _ranked_retrieval(mention_id: str, entities: Mapping[str, EntitySummary], by_uri: Mapping[str, List], *,
                      method: str, method_version: str, limit: Optional[int], min_score: Optional[float],
                      new_evidence_id: Optional[Callable[[], str]], produced_by: Optional[EvidenceProducer],
                      ontology_ref: Optional[str], rescue: Optional[Callable[[List[str]], List[str]]] = None):
    """The scored channels' common tail (lexical, semantic), over ``by_uri`` (URI -> its scored matches, each
    with ``target`` and ``score``): best score per URI -> sort by best score descending, then URI ->
    ``min_score`` -> ``limit``. One LinkCandidate per kept URI, with a signal per (source, text) of the
    matches that tie its best score, and — with an evidence allocator — one ``retrieval_signal`` Evidence
    they all cite. Returns (candidate_set, matches of the kept URIs, best scores, evidence)."""
    best = {uri: max(m.score for m in found) for uri, found in by_uri.items()}
    ranked = sorted(best, key=lambda uri: (-best[uri], uri))
    if min_score is not None:
        ranked = [uri for uri in ranked if best[uri] >= min_score]
    kept = ranked[:limit] if limit is not None else ranked
    rescued = rescue(ranked[len(kept):], kept) if rescue is not None and limit is not None else []
    kept = kept + rescued
    omitted = len(ranked) - len(kept)
    candidates: List[LinkCandidate] = []
    matches: List = []
    evidence: List[Dict] = []
    for uri in kept:
        found = sorted(by_uri[uri], key=lambda m: (-m.score, m.target.sort_key()))
        evidence_id = None
        if new_evidence_id is not None:
            record = validate_evidence({
                "evidence_id": new_evidence_id(), "kind": "retrieval_signal",
                "dedupe_key": f"sig:{mention_id}:{uri}:{method_version}", "fact_key": None,
                "ontology_ref": ontology_ref, "produced_by": dict(produced_by), "mention_id": mention_id, "uri": uri,
                "method": method, "score": best[uri], "method_version": method_version})
            evidence.append(record)
            evidence_id = record["evidence_id"]
        signals = sorted({(_signal_source(m.target), m.target.text) for m in found if m.score == best[uri]})
        summary = entities[uri]
        candidates.append({"mention_id": mention_id, "uri": uri, "entity_types": list(summary.entity_types),
                           "display": {"qname": summary.qname, "label": summary.label},
                           "retrieval_evidence": [
                               {"method": method, "score": best[uri], "matched_text": matched_text,
                                "matched_source": source, "evidence_id": evidence_id,
                                "method_version": method_version}
                               for source, matched_text in signals]})
        matches.extend(found)
    run = {"method": method, "truncated": omitted > 0}
    if omitted:
        run["omitted"] = omitted
    if rescued:  # kept beyond the bound by the head-noun rescue (``head_noun_rescue``)
        run["rescued"] = len(rescued)
    if limit is not None:  # The channel's bound, so a consumer can tell a bounded list from a complete one
        run["limit"] = limit
    candidate_set: CandidateSet = {"mention_id": mention_id, "methods_run": [run], "candidates": candidates}
    return (validate_candidate_set(candidate_set), tuple(matches), MappingProxyType({uri: best[uri] for uri in kept}),
            tuple(evidence))


def head_noun_rescue(query: str, names_by_uri: Mapping[str, Sequence[str]], beyond: Sequence[str],
                     count: int, kept: Sequence[str] = ()) -> List[str]:
    """The URIs a bounded lexical list left out that the mention's HEAD NOUN (its last
    normalized token: "string-based identifier" -> "identifier") names, at most ``count``, in this order: a name with
    the head as one of its tokens (also singular / plural: "identifiers" ~ "identifier"), then a one-token name the
    head abbreviates ("id" for "identifier", at least 2 characters); ties by the lexical order of ``beyond`` (best
    score, then URI). A whole-string edit distance ranks "smiles string" above "id" for "string-based identifier"
    (they share "string", a modifier): the noun that names the property was cut. Only names from the index, only the
    URIs the channel already scored and kind-filtered; the Linker still decides — nothing is selected here.
    Nothing is rescued when a ``kept`` candidate already names the head (the head is represented), or when more cut
    URIs than ``count`` name it (no principled choice among them: "editor" over editorRole01..40)."""
    tokens = query.split()
    if count < 1 or not tokens or len(tokens[-1]) < 3:
        return []
    head = tokens[-1]
    singular = head.removesuffix("s")
    forms = {head, singular, singular + "s"}

    def match(uri):
        rank = None
        for name in names_by_uri.get(uri, ()):
            parts = name.split()
            if forms & set(parts):
                return 0
            # an abbreviation: 2-4 characters of a head of at least 6 ("id" / "identifier"; never "mo" / "model")
            if len(parts) == 1 and 2 <= len(parts[0]) <= 4 and len(head) >= 6 and head.startswith(parts[0]):
                rank = 1
        return rank
    if any(match(uri) is not None for uri in kept):
        return []
    order = {uri: n for n, uri in enumerate(beyond)}
    found = {uri: rank for uri in beyond for rank in [match(uri)] if rank is not None}
    if len(found) > count:
        return []
    return sorted(found, key=lambda uri: (found[uri], order[uri]))


def retrieve_lexical_candidates(mention, index: LexicalIndex, *, limit: Optional[int] = None,
                                min_score: Optional[float] = None,
                                new_evidence_id: Optional[Callable[[], str]] = None,
                                produced_by: Optional[EvidenceProducer] = None,
                                ontology_ref: Optional[str] = None, head_rescue: int = 0) -> LexicalRetrieval:
    """Every entity with a name lexically similar to the mention, by ``normalized-levenshtein/1`` over
    ``lexical-normalization/1``:

    1. score every indexed name against the normalized mention text (all of them, before any retention);
       a score of 0 (no measurable similarity) is not a match — the metric's own notion, not a quality
       threshold;
    2. keep the names whose entity the mention's ``expected_kind`` allows (``KIND_COMPATIBILITY``, shared
       with exact retrieval);
    3. aggregate by URI: its best score, and the names that reach it exactly;
    4. sort by best score descending, then URI (a deterministic tie-break, never a selection);
    5. ``min_score`` (the caller's retention policy; None = none asked): drop candidates whose best score is
       below it;
    6. ``limit`` (None = no truncation): keep the first ``limit``; ``methods_run`` says truncated, and how
       many were omitted.
    7. ``head_rescue`` (0 = none): with a bound, also keep up to that many of the cut URIs whose name
       the mention's head noun names (``head_noun_rescue``); ``methods_run`` counts them (``rescued``).

    Nothing is selected: several URIs may share the best score and all stay. No match is an empty
    candidate list, not an error. Evidence: with ``new_evidence_id`` and ``produced_by``, one
    ``retrieval_signal`` Evidence per returned candidate (mention, URI, method, best score, method version),
    cited by its signals — a similarity is not a lexical_match assertion, and it authorizes nothing."""
    mention_id, text, kind = _mention_fields(mention)
    _retention(limit, min_score, 0.0, 1.0)
    if (new_evidence_id is None) != (produced_by is None):
        raise ValueError("new_evidence_id and produced_by go together")
    query = normalize_lexical(text)
    by_uri: Dict[str, List[LexicalMatch]] = defaultdict(list)
    if query:
        score_name = _lexical_scorer(query)
        for name, targets in index.entries.items():
            score = score_name(name)
            if score <= 0.0:
                continue
            for target in targets:
                if kind_allows(kind, index.entities[target.uri].entity_types):
                    by_uri[target.uri].append(LexicalMatch(target, name, score))
    names = {uri: [m.normalized_name for m in found] for uri, found in by_uri.items()}
    return LexicalRetrieval(*_ranked_retrieval(
        mention_id, index.entities, by_uri, method=LEXICAL_METHOD, method_version=LEXICAL_METHOD_VERSION,
        limit=limit, min_score=min_score, new_evidence_id=new_evidence_id, produced_by=produced_by,
        ontology_ref=ontology_ref,
        rescue=(lambda beyond, kept: head_noun_rescue(query, names, beyond, head_rescue, kept)) if head_rescue
        else None))


# --- semantic retrieval ----------------------------------------------------------------------------------
#
# The third channel: entries whose embedding is close to the mention's, by cosine. The core never names a
# model: the caller injects a ``SemanticEmbedder`` — one embedding backend / configuration, with its stable
# id, that encodes documents (the index entries) and queries (the mention) into one vector space, possibly
# differently (query instructions or prefixes). A semantic score is a candidate-generation and ranking signal only: cosine in [-1, 1], never a
# probability, never comparable with the exact or lexical scores, never a decision.
#
# Cost, brute force by design (a reference backend; FAISS / HNSW may replace it later behind the same
# contract): building embeds each distinct normalized text once (one embedder call) and L2-normalizes each
# vector once, O(U·d); a query embeds the mention once and takes one dot product per distinct text,
# O(U·d), then sorts the compatible URIs, O(C log C). U distinct texts, d dimensions, C candidates.

SEMANTIC_METHOD = "semantic"
SEMANTIC_NORMALIZATION_VERSION = "semantic-text-normalization/1"
SEMANTIC_SCORING_VERSION = "cosine/1"

# What the semantic index embeds besides derived names: labels, aliases — and definitions, unlike the exact
# and lexical index, since a definition describes what the entity means. Never generic annotations
# (versions, seeAlso, codes, notes, IRIs: noise).
_SEMANTIC_FIELDS = (("label", "labels"), ("alias", "aliases"), ("definition", "definitions"))

class SemanticEmbedder(Protocol):
    """One embedding backend / configuration: ``embedding_model_id`` is the stable id of all of it — the
    model and how it encodes documents and queries (one space; never a document id and a query id).
    ``embed_documents``: one vector per text, in order (the index entries). ``embed_query``: one vector (the
    mention). Nothing here loads or names a model."""

    embedding_model_id: str

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...

    def embed_query(self, text: str) -> Sequence[float]: ...


class InvalidEmbedding(ValueError):
    """An embedder returned something that is not one real, finite, non-zero vector per text of one
    dimension. Refused, never repaired: a defective embedder must not produce scores."""


class EmbeddingModelMismatch(ValueError):
    """A query names another embedding model / config than the index was built with."""


def semantic_method_version(embedding_model_id: str) -> str:
    """The one ``method_version`` of semantic signals and evidence: scoring, text normalization and the
    embedding model / config — ``cosine/1+semantic-text-normalization/1+model:<embedding_model_id>``."""
    return f"{SEMANTIC_SCORING_VERSION}+{SEMANTIC_NORMALIZATION_VERSION}+model:{_model_id(embedding_model_id)}"


def normalize_semantic(text: str) -> str:
    """``semantic-text-normalization/1``: Unicode NFC, every run of whitespace to one space, trim. Nothing
    else — the embedding model gets text close to the original: case kept (``Author`` is not ``author``;
    casing may carry meaning, e.g. acronyms, and no model in use needs it removed), no camelCase splitting
    (the split local name is its own entry), no accent removal, no stemming, lemmatization or stopwords."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def _model_id(value) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("embedding_model_id is the non-empty, stable id of the embedding model / config")
    return value


def _unit_vectors(vectors, texts: Sequence[str],
                  dimension: Optional[int] = None) -> Tuple[Tuple[Tuple[float, ...], ...], int]:
    """``vectors`` (an embedder's output for ``texts``), validated — one vector per text, one dimension > 0
    (``dimension`` when given), real finite numbers, non-zero norm — and L2-normalized. Raises
    ``InvalidEmbedding``."""
    try:
        vectors = list(vectors)
    except TypeError:
        raise InvalidEmbedding(f"the embedder returned {type(vectors).__name__}, not a sequence of vectors")
    if len(vectors) != len(texts):
        raise InvalidEmbedding(f"the embedder returned {len(vectors)} vectors for {len(texts)} texts")
    unit = []
    for text, vector in zip(texts, vectors):
        where = f"the embedding of {text!r}"
        if isinstance(vector, (str, bytes, Mapping)):
            raise InvalidEmbedding(f"{where} is not a vector")
        try:
            values = tuple(vector)
        except TypeError:
            raise InvalidEmbedding(f"{where} is not a vector")
        if not values:
            raise InvalidEmbedding(f"{where} has dimension 0")
        if dimension is None:
            dimension = len(values)
        elif len(values) != dimension:
            raise InvalidEmbedding(f"{where} has dimension {len(values)}, not {dimension}")
        if any(isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x) for x in values):
            raise InvalidEmbedding(f"{where} has a value that is not a finite real number")
        norm = math.hypot(*values)
        if norm == 0.0 or not math.isfinite(norm):
            raise InvalidEmbedding(f"{where} has norm {norm}")
        unit.append(tuple(float(x) / norm for x in values))
    return tuple(unit), dimension


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    # Cosine of two unit vectors, clamped: rounding may leave it a hair outside [-1, 1].
    return max(-1.0, min(1.0, math.fsum(x * y for x, y in zip(a, b))))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """``cosine/1``: the cosine of two vectors (validated like an embedding), in [-1, 1] — 1 same direction,
    0 orthogonal, -1 opposite. Not rescaled to [0, 1]."""
    (unit_a,), dimension = _unit_vectors([a], ["a"])
    (unit_b,), _ = _unit_vectors([b], ["b"], dimension)
    return _dot(unit_a, unit_b)


@dataclass(frozen=True)
class SemanticIndex:
    """normalized semantic text -> every target with that text (``entries``) and its one L2-normalized vector
    (``vectors``: a text shared by several entities or sources is embedded once). Data only — vectors and
    metadata, no embedder: the query is embedded by the caller's embedder, whose ``embedding_model_id`` must
    be the index's. ``dimension`` is None only when there is no text. Read-only; no global cache."""

    entries: Mapping[str, Tuple[NameTarget, ...]]
    vectors: Mapping[str, Tuple[float, ...]]
    entities: Mapping[str, EntitySummary]
    dimension: Optional[int]
    embedding_model_id: str
    normalization_version: str = SEMANTIC_NORMALIZATION_VERSION
    scoring_version: str = SEMANTIC_SCORING_VERSION

    @property
    def method_version(self) -> str:
        return semantic_method_version(self.embedding_model_id)


def _embedder_id(embedder, operation: str) -> str:
    """The embedder's ``embedding_model_id``, once it is known to offer ``operation``."""
    if not callable(getattr(embedder, operation, None)):
        raise TypeError(f"a SemanticEmbedder has {operation}(); {type(embedder).__name__} has not")
    return _model_id(getattr(embedder, "embedding_model_id", None))


def build_semantic_index(catalog: OntologyCatalog, embedder: SemanticEmbedder) -> SemanticIndex:
    """The semantic index of ``catalog``: each label, alias, definition and derived name of every entity as
    its own entry (never the entity concatenated into one document: provenance kept, no dilution across
    fields or languages, every language indexed untranslated), each distinct normalized text embedded once
    as a document (``embedder.embed_documents``, one call, sorted order). The index keeps the embedder's
    ``embedding_model_id`` (part of every signal's method version), not the embedder."""
    model = _embedder_id(embedder, "embed_documents")
    names, entities = _catalog_names(catalog, _SEMANTIC_FIELDS)
    entries = _grouped(names, normalize_semantic)
    texts = list(entries)
    vectors, dimension = _unit_vectors(embedder.embed_documents(list(texts)), texts) if texts else ((), None)
    return SemanticIndex(entries, MappingProxyType(dict(zip(texts, vectors))),
                         MappingProxyType(dict(sorted(entities.items()))), dimension, model)


@dataclass(frozen=True)
class DelegatingSemanticEmbedder:
    """An asymmetric backend from an existing embeddings object (duck-typed: ``embed_documents`` and
    ``embed_query``, e.g. from ``text2shacl.inference.models.build_embeddings``; nothing is imported). Build with
    ``semantic_embedder``."""

    embedding_model_id: str
    embeddings: object

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return self.embeddings.embed_documents(list(texts))

    def embed_query(self, text: str) -> Sequence[float]:
        return self.embeddings.embed_query(text)


def semantic_embedder(embeddings, *, embedding_model_id: str) -> DelegatingSemanticEmbedder:
    """``embeddings`` (documents through its ``embed_documents``, the mention through its ``embed_query``) as a
    ``SemanticEmbedder`` identified by ``embedding_model_id``. An object without ``embed_query`` is refused —
    never a silent fallback to document encoding: a symmetric model is declared with
    ``SymmetricSemanticEmbedder``."""
    for operation in ("embed_documents", "embed_query"):
        if not callable(getattr(embeddings, operation, None)):
            raise TypeError(f"{type(embeddings).__name__} has no {operation}(): an incomplete asymmetric backend "
                            f"(a symmetric model is wrapped explicitly with SymmetricSemanticEmbedder)")
    return DelegatingSemanticEmbedder(_model_id(embedding_model_id), embeddings)


@dataclass(frozen=True)
class SymmetricSemanticEmbedder:
    """A symmetric backend, declared as such: one function encodes documents and queries alike —
    ``embed_query(text)`` is ``embed_documents_fn([text])[0]``."""

    embedding_model_id: str
    embed_documents_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]]

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return self.embed_documents_fn(list(texts))

    def embed_query(self, text: str) -> Sequence[float]:
        vectors = list(self.embed_documents_fn([text]))
        if len(vectors) != 1:
            raise InvalidEmbedding(f"the embedder returned {len(vectors)} vectors for 1 text")
        return vectors[0]


@dataclass(frozen=True)
class SemanticMatch:
    """One scored entry: the target (full provenance), the normalized text that was embedded and its cosine."""

    target: NameTarget
    text: str
    score: float


@dataclass(frozen=True)
class SemanticRetrieval:
    """As ``LexicalRetrieval``: ``candidate_set`` (candidates by best cosine then URI, each with the signals
    of its best-scoring entries), ``matches`` (every scored entry of every returned candidate: label / alias /
    definition / derived name, predicate, language, fact key or derivation), ``best_scores`` and, with
    evidence ids, one ``retrieval_signal`` Evidence per returned candidate."""

    candidate_set: CandidateSet
    matches: Tuple[SemanticMatch, ...]
    best_scores: Mapping[str, float]
    evidence: Tuple[Dict, ...]


def retrieve_semantic_candidates(mention, index: SemanticIndex, embedder: SemanticEmbedder, *,
                                 limit: Optional[int] = None, min_score: Optional[float] = None,
                                 new_evidence_id: Optional[Callable[[], str]] = None,
                                 produced_by: Optional[EvidenceProducer] = None,
                                 ontology_ref: Optional[str] = None) -> SemanticRetrieval:
    """Every entity with an entry semantically close to the mention, by ``cosine/1`` between the query
    embedding of the mention's text alone (``semantic-text-normalization/1``; no constraint, requirement or
    neighbouring mention: context is the Linker's) and each entry's document embedding:

    1. the embedder's ``embedding_model_id`` must be the index's (else ``EmbeddingModelMismatch``, before any
       embedding: two models of one dimension must never be compared silently);
    2. embed the mention once, as a query (``embedder.embed_query``); score every entry whose entity the ``expected_kind`` allows
       (``KIND_COMPATIBILITY``, shared with exact and lexical retrieval);
    3. aggregate by URI, rank, ``min_score`` (in [-1, 1]), ``limit`` — as lexical retrieval.

    No implicit threshold: with neither ``min_score`` nor ``limit``, every compatible entity of the catalog
    is returned — negative cosines included — which can be large. Cosine has no universal semantic
    boundary; retention is the caller's policy. A mention whose text normalizes to nothing, or an index
    without entries, gives no candidates (and embeds nothing)."""
    mention_id, text, kind = _mention_fields(mention)
    _retention(limit, min_score, -1.0, 1.0)
    if (new_evidence_id is None) != (produced_by is None):
        raise ValueError("new_evidence_id and produced_by go together")
    model = _embedder_id(embedder, "embed_query")
    if model != index.embedding_model_id:
        raise EmbeddingModelMismatch(f"the index was built with {index.embedding_model_id!r}, the query names "
                                     f"{model!r}")
    query = normalize_semantic(text)
    by_uri: Dict[str, List[SemanticMatch]] = defaultdict(list)
    if query and index.entries:
        (vector,), _ = _unit_vectors([embedder.embed_query(query)], [query], index.dimension)
        for entry, targets in index.entries.items():
            score = _dot(vector, index.vectors[entry])
            for target in targets:
                if kind_allows(kind, index.entities[target.uri].entity_types):
                    by_uri[target.uri].append(SemanticMatch(target, entry, score))
    return SemanticRetrieval(*_ranked_retrieval(
        mention_id, index.entities, by_uri, method=SEMANTIC_METHOD, method_version=index.method_version,
        limit=limit, min_score=min_score, new_evidence_id=new_evidence_id, produced_by=produced_by,
        ontology_ref=ontology_ref))
