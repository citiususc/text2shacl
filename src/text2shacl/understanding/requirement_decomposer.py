"""RequirementDecomposerAgent: a requirement split into ``AtomicConstraint``s,
before anything looks at the ontology."""

from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple

from text2shacl.text.modal_expressions import MODAL, QUOTED
from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.runtime.log import logger
from text2shacl.understanding.grounding.semantic_completion import (EXCLUSION_REASONS, requirement_sentences,
                                                                   uncovered_sentences)
from text2shacl.text.comparators import ranges
from text2shacl.workflows.base import Agent
from text2shacl.inference.agent_io import (
    FORMAT_ERRORS,
    PROMPTS_DIR,
    ask_json,
    json_reply,
)
from text2shacl.workflows.state import (
    COMPOSITE_OPERATORS,
    AtomicConstraint,
    DecompositionError,
    WorkflowState,
)
from text2shacl.inference.prompts import load_prompt_from_json

DECOMPOSER_PROMPT_FILE = PROMPTS_DIR / "understanding/requirement_decomposer.json"
# The identity of the prompt above, recorded with every call made with it (``model_call_provenance``). Bump it
# whenever the prompt file changes (``tests/support/provenance_checks.py`` pins each version to the file's digest).
DECOMPOSER_PROMPT_VERSION = "requirement-decomposer-prompt/1"
# A sentence that only grants a permission ("younger authors are also allowed") and states no obligation, bound or
# prohibition. Split off from a larger requirement it validates nothing on its own: it qualifies the scope or the
# quantification of another constraint and belongs in that constraint's text. Deliberately narrow: a sentence with
# any obligation marker is never flagged.
_PERMITTED = r"\b(?:is|are|be)\s+(?:also\s+|still\s+)?(?:allowed|permitted|acceptable|accepted)\b"
_PERMISSION = re.compile(_PERMITTED + r"|\bmay\s+also\b|\bcan\s+also\b", re.IGNORECASE)
# Obligations, bounds ("a single", "up to", "a maximum of", "two or fewer"; "between one and three" is read by
# semantic_comparators.ranges) and negated permissions ("not allowed", "under no circumstances").
_OBLIGATION = re.compile(r"\b(?:must|shall|should|required|requires?|has\s+to|have\s+to|needs?\s+to|at\s+least|"
                         r"at\s+most|exactly|only|never|cannot|can't|forbidden|prohibited|not\s+allowed|"
                         r"not\s+permitted|mandatory|no\s+more\s+than|no\s+fewer\s+than|no\s+less\s+than|"
                         r"may\s+not|must\s+not|single|up\s+to|maximum|minimum|or\s+(?:fewer|more|less)|"
                         r"(?:under|in)\s+no\s+(?:circumstances?|case)|by\s+no\s+means|at\s+no\s+time)\b",
                         re.IGNORECASE)
# A prohibition worded with the permission verb: a negative quantifier opening the clause whose verb it is ("no outside
# properties are permitted", "the model is closed, meaning nothing else is allowed"), one parenthetical ("no other
# properties, including annotations, are permitted") allowed between them. A negation inside a modifier ("authors
# with no affiliation are also allowed") or in another clause ("if no reviewer is an expert, other reviewers are also
# allowed") leaves the permission a permission.
_CLAUSE = r"[^.!?,;:]*?"
_PROHIBITION = re.compile(r"(?:^|[.!?,;:(]|\b(?:and|but|or|so|that|meaning|where|whereby|thus|hence)\b)\s*"
                          r"(?:no|none|nothing|neither)\b" + _CLAUSE + r"(?:,[^.!?,;:]*,)?" + _CLAUSE + _PERMITTED,
                          re.IGNORECASE)
# The same prohibition worded with a modal instead of the permission verb ("while no arbitrary information can be added,
# ...", "nothing else may be recorded"): the negative quantifier opens its clause and governs the modal in it. A
# conditional opener (if, where, when, whenever, unless) is deliberately absent: "if no expert can attend, other
# reviewers are also allowed" is a condition on a permission, not a prohibition; nor does a negation inside a modifier
# ("authors with no affiliation can also be added") open a clause.
# One parenthetical is allowed between the subject and the modal, as in _PROHIBITION ("no additional properties,
# including annotations, can be added"). A negation coordinated inside a condition ("if the editor is unavailable and no
# reviewer can attend, ...") is still inside it: a match whose clause segment opens with a conditional word is no
# prohibition (``_negated_modal``). Known limit: a relative "that" ("records that no reviewer can verify are also
# allowed") reads as a prohibition — the cheap direction, the permission stays a constraint of its own.
_NEGATED_MODAL = re.compile(r"(?:^|[.!?,;:(]|\b(?:and|but|or|so|that|meaning|whereby|thus|hence|while|although|"
                            r"though|whereas)\b)\s*(?P<negation>(?:no|none|nothing|neither)\b)" + _CLAUSE
                            + r"(?:,[^.!?,;:]*,)?" + _CLAUSE + r"\b(?:can|could|may|might|shall)\b", re.IGNORECASE)
_CONDITIONAL_OPENER = re.compile(r"\b(?:if|where|when|whenever|unless)\b", re.IGNORECASE)


def _negated_modal(text: str) -> bool:
    """Whether a negative quantifier governing a modal states a prohibition in ``text`` (outside a condition)."""
    for match in _NEGATED_MODAL.finditer(text):
        start = match.start("negation")
        segment = text[max((text.rfind(p, 0, start) for p in ".!?,;:("), default=-1) + 1:start]
        if not _CONDITIONAL_OPENER.search(segment):
            return True
    return False
# The requirement's opening frame: a clause that opens the requirement and scopes all of it to one entity ("When
# defining a Book, ...", "When curating a journal article, defined as ..., ...", "For each order, ..."); its
# phrase runs to the first clause punctuation. The verbs are those of describing data, a closed list: "When an order is
# shipped, ..." is a condition (an IF_THEN, whose text keeps it), never a frame. Case-sensitive: a sentence opening.
_FRAMING_VERBS = ("defining", "curating", "describing", "cataloguing", "cataloging", "classifying", "configuring",
                  "detailing", "documenting", "recording", "registering", "modelling", "modeling", "creating",
                  "specifying", "representing")
_FRAME_PHRASE = r"[^,;:.!?()—–]+?)\s*(?=[,;:()—–])"
_FRAME = re.compile(r"\s*(?:(?:When|While|Whenever)\s+(?:" + "|".join(_FRAMING_VERBS) + r")\s+(?P<when>"
                    + _FRAME_PHRASE + r"|For\s+(?P<for>(?:a|an|any|each|every|all)\s" + _FRAME_PHRASE + r")")
# Another frame opening a later sentence or clause, in either case and with "For the" too (wider than an opening
# frame, so that a doubt abstains): which frame governs a constraint is then not determined.
_LATER_FRAME = re.compile(r"(?:[.!?;]|\n)\s*(?:(?:[Ww]hen|[Ww]hile|[Ww]henever)\s+(?:" + "|".join(_FRAMING_VERBS)
                          + r")\s|[Ff]or\s+(?:the|a|an|any|each|every|all)\s)")
# A frame phrase with a condition of its own ("an order with at least two lines", "an order with two lines", "an
# order without a date", "an order with a decimal price"): inherited as a scope, the condition would leave the
# constraint's semantics. Such a frame is not inherited.
_SCOPE_CONDITION = re.compile(r"\d|\b(?:no|not|none|never|without|unless|if|whose|where|when|whether|one|two|three|"
                              r"four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|hundred|thousand|dozen|"
                              r"several|many|multiple|both|string|integer|decimal|boolean|float|double|numeric)\b",
                              re.IGNORECASE)
_DETERMINER = re.compile(r"^(?:a|an|the|any|each|every|all|your|our)\s+", re.IGNORECASE)
# What restates a frame is its phrase as the constraint's subject: before the first modal, outside a quoted literal
# ('Its name must be "Book"' and "It must cite another Book" do not restate "a Book").
_MODAL, _QUOTED = MODAL, QUOTED  # the shared recognizer (text.modal_expressions)
# How far one requirement can multiply the work after it: the constraints a run keeps,
# counted over every pass, and the classification calls spent on uncovered sentences. A sentence beyond either bound is
# recorded as an UNRESOLVED_VALIDATION_CANDIDATE with no call, exactly as one whose classification failed.
MAX_DECOMPOSED_CONSTRAINTS = 64
MAX_UNCOVERED_CLASSIFICATIONS = 16
# Which call wrote a constraint: the main decomposition, or the classification of one uncovered sentence; or no call:
# the whole requirement taken as one unit (``WholeRequirementAgent``, the ablation workflows without a decomposition).
CONSTRAINT_ORIGINS = ("DECOMPOSITION", "UNCOVERED_SENTENCE", "WHOLE_REQUIREMENT")
# The decomposer's own reply errors: a format problem, or a qualifier split off from what it qualifies.
_RETRYABLE = (*FORMAT_ERRORS, "qualifier_split")


def standalone_permission(text: str) -> bool:
    """Whether ``text`` only grants a permission (no obligation, bound or prohibition)."""
    return (bool(_PERMISSION.search(text)) and not _OBLIGATION.search(text) and not _PROHIBITION.search(text)
            and not _negated_modal(text) and not ranges(text))


def requirement_frame(requirement: str) -> Optional[dict]:
    """The phrase the requirement's opening frame scopes it to, as ``{"text", "span"}`` over ``requirement``
    ("When defining a Book, ..." -> "a Book"), or None: no opening frame, another frame opening a later
    sentence, or a phrase with a condition of its own (a number, a bound, a negation, an "if" ...)."""
    match = _FRAME.match(requirement)
    if match is None or _LATER_FRAME.search(requirement, match.end()):
        return None
    group = "when" if match.group("when") is not None else "for"
    text = match.group(group)
    if _SCOPE_CONDITION.search(text) or _OBLIGATION.search(text) or ranges(text):
        return None
    return {"text": text, "span": {"start": match.start(group), "end": match.end(group)}}


def restates(text: str, phrase: str) -> bool:
    """Whether ``text`` writes ``phrase`` itself as its subject, without its determiner ("Every book must ..."
    restates "a Book"): as whole words, case and spacing aside, before the first modal and outside quoted literals."""
    words = _DETERMINER.sub("", phrase.strip(), count=1).split()
    unquoted = _QUOTED.sub(" ", text)
    modal = _MODAL.search(unquoted)
    subject = unquoted[:modal.start()] if modal else unquoted
    return bool(words) and re.search(r"(?<!\w)" + r"\s+".join(map(re.escape, words)) + r"(?!\w)", subject,
                                     re.IGNORECASE) is not None


def attach_inherited_scopes(requirement: str, constraints: List[AtomicConstraint]) -> None:
    """Give each constraint whose text does not restate the requirement's opening frame that frame as its
    ``inherited_scope`` (a copy each). The text is never changed; without a frame nothing is attached."""
    frame = requirement_frame(requirement)
    if frame is None:
        return
    for constraint in constraints:
        if not restates(constraint["text"], frame["text"]):
            constraint["inherited_scope"] = {"text": frame["text"], "span": dict(frame["span"])}


# The sentence punctuation a trailing run of which (with the spaces around it) an exclusion reference
# may add to the requirement's words (a period after a last sentence that ends without one). Stripped character by
# character: linear (an unanchored regex is quadratic in inner whitespace).
_TRAILING_PUNCTUATION = ".!?;:,"


def _trailing_stripped(text: str) -> str:
    """``text`` without outer whitespace and without a trailing run of ``_TRAILING_PUNCTUATION`` and whitespace."""
    end = len(text)
    while end and (text[end - 1].isspace() or text[end - 1] in _TRAILING_PUNCTUATION):
        end -= 1
    return text[:end].strip()


def _typographic_span(text: str, requirement: str) -> Optional[str]:
    """The one span of ``requirement`` that ``text`` quotes up to typography only — any whitespace run
    for any whitespace run and a trailing run of ``. ! ? ; : ,`` dropped — matched as whole words; None when there is
    none, or when two different spans match (ambiguous). Every other character, its case included, must be the
    requirement's own: a word added, dropped or changed, a negation, a number or a case change is a different
    statement, or a literal's own words, not a typographic variant (case changes are not recovered: every review
    round found a way for one to reach inside a quoted literal). The span is a whole clause end: it opens at the text
    start or after whitespace, and closes at the text end or right before a ``. ! ? ; : ,`` that the text end or
    whitespace follows — never inside a word, a number ("3" of "3.5", "3/4") or a grapheme. Overlapping matches count.
    The span differs from the model's words in whitespace only, so it has exactly their coverage tokens: the exclusion
    never covers more than what the model quoted."""
    core = _trailing_stripped(text)
    words = core.split()
    if not words or not re.search(r"\w", core):
        return None
    pattern = r"(?<!\S)" + r"\s+".join(re.escape(word) for word in words) + r"(?=\Z|[.!?;:,](?:\s|\Z))"
    spans = {match.group(1) for match in re.finditer(r"(?=(" + pattern + r"))", requirement)}  # overlapping too
    if len(spans) != 1:
        return None
    return spans.pop()


class Decomposition(list):
    """Compatible (text, operator) pairs with the gate's additional evidence."""

    def __init__(self, pairs, exclusions, source_texts):
        super().__init__(pairs)
        self.exclusions = exclusions
        self.source_texts = source_texts


def parse_decomposition(
    reply: Any, *, requirement: Optional[str] = None,
) -> Tuple[Optional[List[Tuple[str, Optional[str]]]], Optional[DecompositionError]]:
    """Read the model's reply as ``{"constraints": [{"text", "logical_operator"}]}``.

    Returns the ``(text, logical_operator)`` pairs in reply order, or the error
    that makes the reply unusable.
    """
    data, error = json_reply(reply)
    if error:
        return None, error

    items = data.get("constraints") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None, {"type": "invalid_schema",
                      "message": 'expected a JSON object with a "constraints" list'}
    exclusions = data.get("excluded_statements", [])
    if not isinstance(exclusions, list):
        return None, {"type": "invalid_schema", "message": "excluded_statements must be a list"}
    read = []
    for exclusion in exclusions:
        if (not isinstance(exclusion, dict) or set(exclusion) != {"text", "reason"}
                or not isinstance(exclusion.get("text"), str) or not exclusion["text"].strip()
                or exclusion.get("reason") not in EXCLUSION_REASONS):
            return None, {"type": "invalid_schema", "message": "exclusion needs a requirement substring and a closed reason"}
        if requirement is not None and exclusion["text"] not in requirement:
            # A reference that drifted only typographically reads as the requirement's own span; the
            # model's words are kept beside it (traceability), never used as the reference.
            span = _typographic_span(exclusion["text"], requirement)
            if span is None:
                return None, {"type": "invalid_schema",
                              "message": "exclusion needs a requirement substring and a closed reason"}
            exclusion = {"text": span, "reason": exclusion["reason"], "reply_text": exclusion["text"]}
        read.append(exclusion)
    exclusions = read
    if not items and not exclusions:
        return None, {"type": "empty", "message": "the decomposition lists no constraint or exclusion"}
    if len(items) > MAX_DECOMPOSED_CONSTRAINTS:
        return None, {"type": "invalid_schema", "message": f"the decomposition lists {len(items)} constraints; a "
                      f"requirement has at most {MAX_DECOMPOSED_CONSTRAINTS}"}

    pairs, problems, source_texts = [], [], []
    for position, item in enumerate(items, start=1):
        constraint = item.get("text") if isinstance(item, dict) else None
        if not isinstance(constraint, str) or not constraint.strip():
            problems.append(("invalid_schema", f'constraint {position} has no "text"'))
            continue
        source_text = item.get("source_text")
        if source_text is not None and (not isinstance(source_text, str) or not source_text.strip()
                                        or requirement is not None and source_text not in requirement):
            problems.append(("invalid_schema", f'constraint {position} source_text must be a requirement substring'))
            continue
        source_texts.append(source_text)
        operator = item.get("logical_operator")
        if operator is not None and operator not in COMPOSITE_OPERATORS:
            problems.append(("invalid_schema", f'constraint {position} has logical_operator {operator!r}; '
                                               f'expected null or one of {", ".join(COMPOSITE_OPERATORS)}'))
            continue
        pairs.append((position, constraint.strip(), operator))
    if len(items) > 1:  # a lone permission is the whole requirement: not a split
        for position, text, _ in pairs:
            if standalone_permission(text):
                problems.append(("qualifier_split",
                                 f"constraint {position} ({text!r}) only permits something: it is not a constraint "
                                 f"that can be validated on its own. Keep it, word for word, in the text of the "
                                 f"constraint whose scope or quantification it qualifies"))
    if problems:  # every independent problem at once, in constraint order
        if len(problems) == 1:
            return None, {"type": problems[0][0], "message": problems[0][1]}
        return None, {"type": problems[0][0], "message": "this reply has several problems; fix them all in one "
                      "reply:\n" + "\n".join(f"- {message}" for _, message in problems)}
    return Decomposition([(text, operator) for _, text, operator in pairs], exclusions, source_texts), None


# A double-quoted literal (straight or curly quotes): its case and spacing are part of what it says.
_QUOTED = re.compile(r'"[^"]*"|\u201c[^\u201d]*\u201d')


def _restatement_key(constraint) -> Tuple[str, Optional[str]]:
    """Two constraints restate each other when their words (case and whitespace aside) and operator are the same.
    case and spacing inside a double-quoted literal are kept ("OPEN" is not "open")."""
    text, parts, at = constraint["text"], [], 0
    for literal in _QUOTED.finditer(text):
        parts.append(" ".join(text[at:literal.start()].split()).casefold())
        parts.append(literal.group())
        at = literal.end()
    parts.append(" ".join(text[at:].split()).casefold())
    return " ".join(part for part in parts if part), constraint.get("logical_operator")


def _covered_by_retained(sentence: str, constraints, exclusions, declared) -> bool:
    """Whether ``sentence`` is covered by retained material — a constraint's DECLARED source_text, or
    its own text, each judged ALONE with the usual content-token standard (never their union), or an exclusion.
    ``declared`` holds the ``id()`` of each constraint whose source_text the model declared: a source_text assigned by
    default to a classified constraint is provenance, not evidence."""
    sources = [{"text": c["source_text"] if id(c) in declared and c.get("source_text") else c["text"]}
               for c in constraints]
    return (not uncovered_sentences(sentence, sources, exclusions)
            or not uncovered_sentences(sentence, [{"text": c["text"]} for c in constraints], exclusions))


def atomic_constraints(
    source_requirement: str, pairs: List[Tuple[str, Optional[str]]], origin: str = "DECOMPOSITION",
) -> List[AtomicConstraint]:
    """Number the decomposition: the n-th constraint is ``C<n>``; ``origin``: the call that wrote it."""
    return [
        {
            "constraint_id": f"C{position}",
            "source_requirement": source_requirement,
            "text": text,
            "logical_operator": operator,
            "origin": origin,
            **({"source_text": pairs.source_texts[position - 1]}
               if getattr(pairs, "source_texts", None) and pairs.source_texts[position - 1] else {}),
        }
        for position, (text, operator) in enumerate(pairs, start=1)
    ]


class RequirementDecomposerAgent(Agent[WorkflowState]):
    """Requirement -> ordered constraints that can each be validated on their own.

    Reads only the requirement text and its domain context (as help for reading
    the wording): never the ontology, never the SHACL generation guidance.
    """

    name = "requirement_decomposer"

    def __init__(self, model):
        self.model = model
        self._prompt = load_prompt_from_json(DECOMPOSER_PROMPT_FILE, "decompose")
        self._format_retry_prompt = load_prompt_from_json(DECOMPOSER_PROMPT_FILE, "format_retry")

    def __call__(self, state: WorkflowState) -> dict:
        request = state["request"]
        requirement = request.constraint
        messages = self._prompt.format_messages(
            requirement=requirement,
            domain_context=request.domain_context or "(none)",
        )
        with call_provenance.prompt(DECOMPOSER_PROMPT_VERSION, purpose="decompose"):
            pairs, error = ask_json(
                self.model, messages, lambda reply: parse_decomposition(reply, requirement=requirement),
                self._format_retry_prompt, "decompose", retry_on=_RETRYABLE,
            )
        if error:
            logger.warn(f"[decompose] no constraints: {error['type']}: {error['message']}")
            return {"constraints": [], "excluded_statements": [], "unresolved_candidates": [], "decomposition_error": error}

        constraints = atomic_constraints(requirement, pairs)
        exclusions = list(pairs.exclusions)
        unresolved, added_constraints, classifications, duplicates = [], False, 0, []
        # The constraints whose source_text the model declared (by identity: ids are renumbered later).
        declared = {id(c) for c in constraints if c.get("source_text")}
        for sentence in uncovered_sentences(requirement, constraints, exclusions):
            if classifications >= MAX_UNCOVERED_CLASSIFICATIONS or len(constraints) >= MAX_DECOMPOSED_CONSTRAINTS:
                # beyond a bound — said so, distinguishable from a classification that failed.
                unresolved.append({"text": sentence, "kind": "UNRESOLVED_VALIDATION_CANDIDATE",
                                   "reason": "CLASSIFICATION_LIMIT" if classifications >= MAX_UNCOVERED_CLASSIFICATIONS
                                   else "CONSTRAINT_LIMIT"})
                continue
            classifications += 1
            # Exactly one classification attempt through the same budgeted model.
            # Failure records the sentence and never manufactures a constraint.
            with call_provenance.prompt(DECOMPOSER_PROMPT_VERSION, purpose="classify_uncovered_sentence"):
                classified, classification_error = ask_json(
                    self.model, self._prompt.format_messages(requirement=sentence,
                        domain_context=request.domain_context or "(none)"),
                    lambda reply: parse_decomposition(reply, requirement=sentence),
                    self._format_retry_prompt, "decompose-classify", retry_on=())
            added = atomic_constraints(requirement, classified, "UNCOVERED_SENTENCE") if classification_error is None else []
            excluded = classified.exclusions if classification_error is None else []
            if classification_error or uncovered_sentences(sentence, added, excluded) \
                    or len(constraints) + len(added) > MAX_DECOMPOSED_CONSTRAINTS:
                over = not classification_error and not uncovered_sentences(sentence, added, excluded)
                unresolved.append({"text": sentence, "kind": "UNRESOLVED_VALIDATION_CANDIDATE",
                                   **({"reason": "CONSTRAINT_LIMIT"} if over else {})})
                continue
            # A classified sentence that only restates a constraint the decomposition already
            # has (same words, same logical operator) adds nothing: it would be linked, grounded and generated twice
            # (13 duplicates in the full-ontology campaign). Coverage was checked above, with it; it is dropped here.
            # The kept constraint itself is held (not its id): ids are renumbered below, after sorting.
            # A repeat inside this same reply is a restatement too; and a dropped
            # restatement's declared source pointer stops being evidence of coverage (it is kept as provenance only):
            # the sentence must still be covered by what is retained, or it is left explicitly unresolved.
            # Of identical siblings in this reply, the one carrying the model's own source declaration is retained
            # (the disposition must not depend on their order); the others are restatements of it.
            known = {_restatement_key(c): c for c in constraints}
            retained, dropped_here = [], []
            for constraint in sorted(added, key=lambda c: not c.get("source_text")):
                if _restatement_key(constraint) in known:
                    dropped_here.append((constraint, known[_restatement_key(constraint)]))
                else:
                    known[_restatement_key(constraint)] = constraint
                    retained.append(constraint)
            added = [constraint for constraint in added if any(constraint is kept for kept in retained)]
            declared.update(id(c) for c in added if c.get("source_text"))
            for constraint, kept in dropped_here:
                duplicates.append({"dropped": constraint, "kept": kept, "sentence": sentence})
            added_constraints = added_constraints or bool(added)
            for constraint in added:
                constraint.setdefault("source_text", sentence)
                constraint["constraint_id"] = f"C{len(constraints) + 1}"
                constraints.append(constraint)
            exclusions.extend(excluded)
        # A sentence whose restatements were dropped must be covered by the FINAL
        # retained material (every retained constraint and exclusion, from any sentence or classification), judged
        # once all classifications are done; otherwise it is left explicitly unresolved, once per sentence.
        for duplicate in duplicates:
            duplicate["supported"] = _covered_by_retained(duplicate["sentence"], constraints, exclusions, declared)
        for sentence in dict.fromkeys(d["sentence"] for d in duplicates if not d["supported"]):
            unresolved.append({"text": sentence, "kind": "UNRESOLVED_VALIDATION_CANDIDATE",
                               "reason": "RESTATEMENT_COVERAGE_UNVERIFIED"})
        if added_constraints:
            sentences = requirement_sentences(requirement)
            def source_position(constraint):
                written = constraint.get("source_text") or constraint["text"]
                position = requirement.find(written)
                if position >= 0:
                    return position
                return next((requirement.find(sentence) for sentence in sentences
                             if not uncovered_sentences(sentence, [constraint], [])), len(requirement))
            constraints.sort(key=source_position)
            for number, constraint in enumerate(constraints, 1):
                constraint["constraint_id"] = f"C{number}"
        attach_inherited_scopes(requirement, constraints)
        logger.info(
            "[decompose] " + ", ".join(
                f"{c['constraint_id']}({c['logical_operator'] or 'simple'})" for c in constraints
            )
        )
        return {"constraints": constraints, "excluded_statements": exclusions, "unresolved_candidates": unresolved,
                **({"duplicates_dropped": [
                    {"text": d["dropped"]["text"], "duplicate_of": d["kept"]["constraint_id"], "source_text": d["sentence"],
                     # The model's own pointer, kept as a provenance claim (never as coverage evidence),
                     # and whether the sentence is covered by the final retained material (else it is unresolved).
                     **({"declared_source_text": d["dropped"]["source_text"]} if d["dropped"].get("source_text") else {}),
                     "covered_by_retained_text": d["supported"]}
                    for d in duplicates]} if duplicates else {})}


def whole_requirement_unit(requirement: str) -> List[AtomicConstraint]:
    """The requirement as ONE unit, by code: ``C1`` whose text is the requirement verbatim (no paraphrase, no split, no
    exclusion, no operator: ``logical_operator`` None, since no reading decided one), origin ``WHOLE_REQUIREMENT``. Its
    text restates any opening frame, so it inherits no scope."""
    return [{"constraint_id": "C1", "source_requirement": requirement, "text": requirement, "logical_operator": None,
             "origin": "WHOLE_REQUIREMENT"}]


class WholeRequirementAgent(Agent[WorkflowState]):
    """Requirement -> itself as one constraint (``whole_requirement_unit``): no model, no decomposition, no exclusion.

    The deterministic replacement of the Requirement Decomposer in the workflows that ablate it (``without_decomposer``,
    ``without_understanding``). A requirement that states several constraints (several properties, several targets)
    stays one unit: nothing here chooses among them or drops any; what the later stages cannot settle for one unit is
    theirs to report (a gap, a review, a failure), never resolved here."""

    name = "requirement_decomposer"

    def __call__(self, state: WorkflowState) -> dict:
        requirement = state["request"].constraint
        if not isinstance(requirement, str) or not requirement.strip():
            error = {"type": "empty", "message": "the requirement is empty"}
            return {"constraints": [], "excluded_statements": [], "unresolved_candidates": [], "decomposition_error": error}
        logger.info("[decompose] C1 (the whole requirement, no decomposition)")
        return {"constraints": whole_requirement_unit(requirement), "excluded_statements": [],
                "unresolved_candidates": []}
