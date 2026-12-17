"""What the two SPARQL synthesizers share: the preflight of a model's reply.

Small pure functions, not a framework: reading an outcome's strict keys,
checking a query against the shared SPARQL inspection, authorizing every IRI
it names (an authorized term: the bounded context is evidence, never an
authorization), reading a context retrieval request, serializing the context,
and hashing what the model was sent. The two agents stay separate, because what
they are given and what their artifacts can be trusted for differ.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, HumanMessage
from rdflib import RDF, RDFS, XSD

from text2shacl.shacl.constraint_registry import CONTEXT_NEEDS, ConstraintRegistry
from text2shacl.runtime.execution_budget import BUDGET_EXHAUSTED, BudgetExhausted, context_budget_of
from text2shacl.runtime.log import logger
from text2shacl.inference.calls.output import reader_failure
from text2shacl.inference.agent_io import (
    FORMAT_ERRORS,
    ask_json,
    json_reply,
)
from text2shacl.generation.sparql.inspection import (
    SPARQL_FORBIDDEN_FORMS,
    counts_without_distinct,
    inspect_sparql_query,
    required_focus_types,
    sparql_parse_error,
    semantic_query_issues,
)
from text2shacl.understanding.context.retrieval import evidence_incompleteness
from text2shacl.understanding.context.consultation import (
    Consultation,
    ContextCall,
    ContextRequestRejected,
    reference_table,
)
from text2shacl.workflows.state import (
    VALUE_DATATYPE_IRIS,
    ContextRetrievalRequest,
    OntologyContext,
)

# The vocabulary a query may name without the constraint's own evidence:
# typing, subclassing, and the datatypes comparisons, casts and datatype tests
# need — the ten of the VALUE_TYPE contract (xsd:anyURI too, never a
# six-datatype subset). Closed: no other term is "standard".
STANDARD_QUERY_IRIS = frozenset({str(RDF.type), str(RDFS.subClassOf), *VALUE_DATATYPE_IRIS.values()})
_SELECT = re.compile(r"\s*SELECT\s+DISTINCT\s+\$this\s+WHERE\s*\{", re.IGNORECASE)
_REQUEST_KEYS = {"additional_anchor_iris", "requested_max_hops", "reason_code", "context_needs", "detail"}
# The query rules every agent writing SHACL-SPARQL is given (one copy).
IMPLEMENTATION_CONTRACT = {
    "query_form": "SELECT DISTINCT $this WHERE { ... }",
    "row_meaning": "each result row reports that $this violates the constraint",
    "this_binding": "$this is pre-bound to each focus node of the target",
    "iris": "full IRIs in angle brackets only: no PREFIX, BASE or prefixed names",
    "forbidden_forms": list(SPARQL_FORBIDDEN_FORMS),
}
# Every preflight rejection is asked for again once (a backend failure never is).
PREFLIGHT_ERRORS = (*FORMAT_ERRORS, "foreign_constraint_id", "unverified_assumption", "invalid_select_form",
                    "prefixed_name", "forbidden_query_form", "query_parse_error", "unknown_supporting_fact",
                    "used_iris_mismatch", "unauthorized_iri",
                    "invalid_retrieval_request", "count_without_distinct", "target_type_test",
                    "query_inert", "dynamic_iri", "query_literals_accounted", "term_role_position")


class Rejected(Exception):
    """A reply that breaks the contract of its own output. ``problems``: every
    independent violation found in one pass, in check order (one by default)."""

    def __init__(self, error_type: str, message: str, problems: Optional[List[Tuple[str, str]]] = None):
        super().__init__(message)
        self.type = error_type
        self.problems = problems or [(error_type, message)]


class Problems:
    """The independent contract violations of one reply, collected in one pass,
    so the model gets them all at once instead of one per retry. Only checks
    that do not depend on each other are collected; a violation that makes the
    rest unreadable (no query, a query that does not parse) still stops at once.
    Order: the order in which they were checked (deterministic)."""

    def __init__(self):
        self.items: List[Tuple[str, str]] = []

    def add(self, error_type: str, message: str) -> None:
        if (error_type, message) not in self.items:
            self.items.append((error_type, message))

    def check(self, function, *args, **kwargs):
        """``function(*args, **kwargs)``, or None with its rejection(s) collected."""
        try:
            return function(*args, **kwargs)
        except Rejected as exc:
            for item in exc.problems:
                self.add(*item)
            return None

    def __bool__(self) -> bool:
        return bool(self.items)

    def raise_any(self) -> None:
        if not self.items:
            return
        if len(self.items) == 1:
            raise Rejected(*self.items[0])
        message = "this reply has several problems; fix them all in one reply:\n" + "\n".join(
            f"- {message}" for _, message in self.items)
        raise Rejected(self.items[0][0], message, list(self.items))


def strings(value, field: str) -> List[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise Rejected("invalid_schema", f"{field} must be a list of strings")
    return list(dict.fromkeys(value))


def optional_text(value, field: str, error_type: str = "invalid_schema") -> Optional[str]:
    if value is not None and not isinstance(value, str):
        raise Rejected(error_type, f"{field} must be a string or null")
    return value


# -- a Semantic IR as the synthesizers and the corrector present it -------------------

# What each construct of the Semantic IR means (SemanticExpression's contract),
# sent with every payload for the constructs it uses. The first four always apply.
_CONTRACT = {
    "values": "COMPARISON, VALUE_TYPE, VALUE_IN and STRING_FORM constrain only the values that exist on their "
              "path: with no value they hold. They never imply that a value exists.",
    "existence": "A value is required to exist only where a CARDINALITY with min_count >= 1 says so.",
    "path": "A path is its steps in order (a sequence path); a step with inverse true is walked backwards "
            "(^<p>). An empty path is the node the expression is about: the focus node ($this), or inside "
            "EVERY_VALUE the value being checked.",
    "equality": "Equality is RDF term equality (sameTerm): lexical form, datatype and language tag must all "
                "match; \"1\" and \"01\" as integers, or \"x\" and \"x\"^^xsd:string, are different terms.",
    "CARDINALITY": "The number of distinct values reached by the path is at least min_count and at most "
                   "max_count (each when present); no value counts as 0.",
    "VALUE_TYPE/CLASS": "Every value is an IRI or blank node with rdf:type class_iri or a subclass of it "
                        "(rdf:type/rdfs:subClassOf* in the data graph); a literal violates.",
    "VALUE_TYPE/DATATYPE": "Every value is a literal whose datatype is exactly the datatype's IRI (datatype_iris) "
                           "and whose lexical form is in that datatype's XSD 1.1 lexical space (ASCII digits; no "
                           "\"1_000\", no \"Infinity\": INF, -INF and NaN are the float/double specials; a date or "
                           "dateTime day must exist in its month). The datatypes are STRING (a plain literal without "
                           "language tag, or an xsd:string), INTEGER, DECIMAL, BOOLEAN, DATE, DATETIME, FLOAT, "
                           "DOUBLE (xsd:float and xsd:double are different datatypes), ANY_URI (an xsd:anyURI "
                           "literal, never an IRI node) and LANG_STRING (a language-tagged literal, never an "
                           "xsd:string).",
    "VALUE_TYPE/NODE_KIND": "Every value is an RDF term of the node kind, read from the term itself: IRI, "
                            "BLANK_NODE, LITERAL, BLANK_NODE_OR_IRI, BLANK_NODE_OR_LITERAL or IRI_OR_LITERAL "
                            "(isIRI / isBlank / isLiteral).",
    "VALUE_IN": "Every value is the same RDF term (sameTerm) as one of the listed RDF terms (literals or IRIs).",
    "REQUIRED_VALUE": "At least one value reached by the path is the same RDF term (sameTerm) as value (a "
                      "literal or an IRI); other values may occur beside it. No value, or no value that is "
                      "this term, is a violation.",
    "STRING_FORM": "Every value is not a blank node, and its string (STR) matches pattern (a regex search, "
                   "anchored only where the pattern anchors) and has a length of at least min_length and at "
                   "most max_length (each when present).",
    "COMPARISON/literal-order": "Every value v satisfies v <operator> literal; v must be comparable with the "
                                "literal (numbers with numbers, otherwise literals of the same datatype); an "
                                "incomparable value is a violation.",
    "COMPARISON/literal-equality": "'=': every value is sameTerm the literal. '!=': no value is sameTerm the "
                                   "literal.",
    "COMPARISON/path-order": "For every value a of path and every value b of right_path, a <operator> b: "
                             "universal over the Cartesian product, so either side without values makes it "
                             "hold; a pair that is not comparable (both numbers, or literals of one datatype) "
                             "is a violation.",
    "COMPARISON/path-equality": "For every value a of path and every value b of right_path: '=' is sameTerm(a, "
                                "b), which is not set equality ({1, 2} = {1, 2} fails on the pair 1, 2); '!=' "
                                "is not sameTerm(a, b), so the two value sets share no term.",
    "LOGICAL": "AND: every operand holds. OR: at least one holds. XOR: exactly one holds. NOT: its one "
               "operand does not hold.",
    "IF_THEN": "Violated exactly when condition holds and consequence does not.",
    "EVERY_VALUE": "Every value reached by path satisfies condition, evaluated on that value: inside condition, "
                   "paths start at the value and an empty path is the value itself. No value: it holds (it never "
                   "requires a value; only a CARDINALITY does).",
    "CLOSED": "The node (the focus, or inside EVERY_VALUE the value) has no outgoing property other than "
              "declared_properties and ignored_properties: an absent declared property is allowed, incoming triples "
              "do not count, a literal holds, and rdf:type is allowed only when it is listed.",
}


def _nodes(expression):
    yield expression
    for operand in expression.get("operands") or []:
        yield from _nodes(operand)
    for part in ("condition", "consequence"):
        if isinstance(expression.get(part), dict):
            yield from _nodes(expression[part])


def _construct(node) -> str:
    kind = node["kind"]
    if kind == "VALUE_TYPE":
        return f"VALUE_TYPE/{node['value_kind']}"
    if kind == "COMPARISON":
        side = "literal" if "right_literal" in node else "path"
        return f"COMPARISON/{side}-{'equality' if node['operator'] in ('=', '!=') else 'order'}"
    return kind


# The existence clause of an IR that uses REQUIRED_VALUE (any other keeps the
# general one, word for word).
_EXISTENCE_WITH_REQUIRED_VALUE = ("A value is required to exist only where a CARDINALITY with min_count >= 1 "
                                  "says so (some value) or a REQUIRED_VALUE does (its value, on its path).")


def semantic_contract(expression) -> List[str]:
    """The contract clauses for the constructs ``expression`` uses, in a fixed order."""
    used = {"values", "existence", "path", "equality"} | {_construct(node) for node in _nodes(expression)}
    clauses = dict(_CONTRACT)
    if "REQUIRED_VALUE" in used:
        clauses["existence"] = _EXISTENCE_WITH_REQUIRED_VALUE
    return [f"{key}: {text}" for key, text in clauses.items() if key in used]


def without_mentions(value):
    """The IR without mention ids: they point into the requirement text, which the model does not get."""
    if isinstance(value, dict):
        return {k: without_mentions(v) for k, v in value.items() if k not in ("mention_id", "mention_ids")}
    if isinstance(value, list):
        return [without_mentions(v) for v in value]
    return value


# -- the bounded context --------------------------------------------------------

def context_payload(context: OntologyContext) -> dict:
    """The context as the model sees it: entities (no annotations) and facts,
    with the expansion that found a fact when one did. Plain JSON data."""
    sources = {source["fact_id"]: {"profile": source["profile"], "via": source["via"],
                                   "identifier": source["identifier"]}
               for expansion in context.get("expansions") or [] for source in expansion["fact_sources"]}
    facts = []
    for fact in context["facts"]:
        entry = {key: fact[key] for key in ("fact_id", "kind", "subject", "predicate", "object", "expression")}
        if "value" in fact:
            entry["value"] = fact["value"]
        if fact["fact_id"] in sources:
            entry["source"] = sources[fact["fact_id"]]
        facts.append(entry)
    payload = {"entities": [{key: e[key] for key in ("iri", "qname", "kind")} for e in context["entities"]],
               "facts": facts}
    incomplete = evidence_incompleteness(context)  # A bounded retrieval says so (only then: else unchanged)
    if incomplete:
        payload["incomplete"] = incomplete
    return payload


class InconsistentTarget(ValueError):
    """A constraint's authority contradicts itself about its target or terms: its grounding input and its decided
    meaning."""


def decided_iris(meaning) -> set:
    """Every IRI a decided meaning (a SemanticConstraint) names: its focus, the
    entities its provenance lists (properties, classes, mentioned entities and
    properties, entity values) and its IRI values (supplementary ones included)."""
    if not meaning:
        return set()
    found = {meaning["focus"]["entity_iri"], *meaning.get("provenance", {}).get("entity_iris", ())}

    def visit(node):
        for value in [*(node.get("values") or []), *([node["value"]] if isinstance(node.get("value"), dict) else [])]:
            if "iri" in value:
                found.add(value["iri"])
        found.update(node.get("mentioned_entities") or ())
        found.update(node.get("mentioned_properties") or ())
        for key in ("path", "right_path"):
            for step in (node.get(key) or {}).get("steps", ()):
                found.add(step["property_iri"])
        if node.get("class_iri"):
            found.add(node["class_iri"])
        for key in ("condition", "consequence"):
            if isinstance(node.get(key), dict):
                visit(node[key])
        for operand in node.get("operands") or ():
            visit(operand)

    visit(meaning["expression"])
    return found


def named_in_text(iri: str, text: str) -> bool:
    """Whether ``text`` names ``iri``: the IRI itself, or its local name as a
    word ("Person"), or the local name's words ("PublishedWork": "published
    work"), case ignored."""
    if not text:
        return False
    if iri in text:
        return True
    local = re.split(r"[#/:]", iri.rstrip("#/"))[-1]
    if not local:
        return False
    words = " ".join(re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", local)) or local
    folded = text.casefold()
    return any(re.search(rf"(?<![\w]){re.escape(form.casefold())}(?![\w])", folded) for form in {local, words})


def decided_required_iris(meaning) -> set:
    """The IRIs an implementation of a decided meaning must name: the
    properties of its paths, the classes it tests, its IRI values and, for a
    COMPLEX_CONDITION, every mentioned property and every mentioned entity its
    condition text names (the focus is the target, written as the root's SHACL
    target). A mentioned entity the condition does not state — e.g. the class
    a mentioned property ranges over — is allowed, never required: requiring it
    would add a class test the meaning does not contain (data is validated
    without inference)."""
    if not meaning:
        return set()
    found = set()

    def visit(node):
        for value in [*(node.get("values") or []), *([node["value"]] if isinstance(node.get("value"), dict) else [])]:
            if "iri" in value:
                found.add(value["iri"])
        text = node.get("condition_text") or ""
        found.update(iri for iri in node.get("mentioned_entities") or () if named_in_text(iri, text))
        found.update(node.get("mentioned_properties") or ())
        for key in ("path", "right_path"):
            for step in (node.get(key) or {}).get("steps", ()):
                found.add(step["property_iri"])
        if node.get("class_iri"):
            found.add(node["class_iri"])
        for key in ("condition", "consequence"):
            if isinstance(node.get(key), dict):
                visit(node[key])
        for operand in node.get("operands") or ():
            visit(operand)

    visit(meaning["expression"])
    return found


# Verified facts that make two terms interchangeable in a query: a property
# walked through its inverse, or an equivalent property or class.
TERM_ALIAS_FACTS = ("INVERSE_OF", "EQUIVALENT_PROPERTY", "EQUIVALENT_CLASS")
# Vocabulary namespaces a query may name freely (typing, SHACL, XSD).
VOCABULARY_NAMESPACES = (str(RDF), str(RDFS), "http://www.w3.org/ns/shacl#", str(XSD))


def cited_aliases(facts, cited_fact_ids) -> Dict[str, set]:
    """Each term -> the terms a cited fact makes it interchangeable with."""
    cited, aliases = set(cited_fact_ids or ()), {}
    for fact in facts or ():
        if fact["fact_id"] in cited and fact["kind"] in TERM_ALIAS_FACTS and fact.get("object"):
            aliases.setdefault(fact["subject"], set()).add(fact["object"])
            aliases.setdefault(fact["object"], set()).add(fact["subject"])
    return aliases


def meaning_properties(meaning) -> set:
    """The properties a decided meaning uses: every step of every path, in
    either direction, and a COMPLEX_CONDITION's mentioned properties."""
    found = set()

    def visit(node):
        found.update(node.get("mentioned_properties") or ())
        for key in ("path", "right_path"):
            found.update(step["property_iri"] for step in (node.get(key) or {}).get("steps", ()))
        for key in ("condition", "consequence"):
            if isinstance(node.get(key), dict):
                visit(node[key])
        for operand in node.get("operands") or ():
            visit(operand)

    visit(meaning["expression"])
    return found


def cited_fact_ids(value) -> set:
    """Every fact id a decided meaning (or any part of it) cites."""
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("supporting_fact_ids", "fact_ids") and isinstance(item, list):
                found.update(item)
            else:
                found |= cited_fact_ids(item)
    elif isinstance(value, list):
        for item in value:
            found |= cited_fact_ids(item)
    return found


def uses_property(meaning, iri: str, facts) -> bool:
    """Whether a decided meaning uses the property ``iri``: directly (a path
    step in either direction, a mentioned property) or through an alias a fact
    it cites makes interchangeable with it (INVERSE_OF, EQUIVALENT_PROPERTY)."""
    used = meaning_properties(meaning)
    return iri in used or bool(cited_aliases(facts, cited_fact_ids(meaning)).get(iri, set()) & used)


def decided_term_gaps(named, meaning, target, extra_allowed=(), aliases=None) -> Tuple[set, set, set]:
    """An implementation's IRIs (``named``) against its decided meaning:
    (required, missing, foreign). ``missing``: terms the meaning involves that
    the query leaves out; ``foreign``: domain terms the query names outside the
    meaning, its target and ``extra_allowed`` (authorized terms). A term stands
    for a decided one only through a cited alias fact (``cited_aliases``)."""
    aliases = aliases or {}
    named = set(named)
    required = decided_required_iris(meaning) - {target}
    missing = {iri for iri in required if iri not in named and not aliases.get(iri, set()) & named}
    allowed = decided_iris(meaning) | {target} | set(extra_allowed)
    allowed |= {alias for iri in decided_iris(meaning) for alias in aliases.get(iri, ())}
    foreign = {iri for iri in named if iri not in allowed and not iri.startswith(VOCABULARY_NAMESPACES)
               and iri not in STANDARD_QUERY_IRIS}
    return required, missing, foreign


def authorized_term_iris(result) -> set:
    """The IRIs among a direct synthesis's ``authorized_terms``: exact terms its
    preflight admitted (from checked selections), recorded without their origin."""
    return {term["iri"] for term in (result or {}).get("authorized_terms") or () if "iri" in term}


# -- the reply ---------------------------------------------------------------------

def check_query(query, declared, fact_ids: List[str], authorized: set, facts: set,
                target_class: Optional[str] = None, *, accounted_texts=(), accounted_values=(),
                term_roles=None, implementation_constants=None) -> List[str]:
    """A GENERATED query against the contract: the SELECT form, full IRIs, the
    shared safety inspection and parser, real fact ids, used_iris exactly the
    query's IRIs, and every IRI ``authorized``. Then two rules of meaning every
    model-written query keeps:
    COUNT counts distinct terms (``COUNT(DISTINCT ...)``: joins multiply
    solutions, RDF values are sets), and ``$this`` is never required to be typed
    with the target class itself (``target_class``, for a class target: focus
    nodes typed only with a subclass would never be reported). Returns the used
    IRIs, sorted.

    A query that cannot be read (missing, wrong form, prefixed names, forbidden
    forms, unparseable) is rejected at once; past that, every other violation is
    collected and reported together."""
    if not isinstance(query, str) or not query.strip():
        raise Rejected("invalid_schema", "select_query must be a non-empty string")
    if not _SELECT.match(query):
        raise Rejected("invalid_select_form", "the query must be SELECT DISTINCT $this WHERE { ... }")
    inspection = inspect_sparql_query(query)
    if inspection["prefixed_names"]:
        raise Rejected("prefixed_name", "write every IRI in full, in angle brackets; no prefixed names")
    if inspection["forbidden"]:
        raise Rejected("forbidden_query_form", f"forbidden forms: {', '.join(inspection['forbidden'])}")
    error = sparql_parse_error(query)
    if error:
        raise Rejected("query_parse_error", error)
    problems = Problems()
    for code, detail in semantic_query_issues(query, accounted_texts=accounted_texts,
                                               accounted_values=accounted_values, term_roles=term_roles,
                                               implementation_constants=implementation_constants).items():
        problems.add(code, detail)
    unknown = [f for f in fact_ids if f not in facts]
    if unknown:
        problems.add("unknown_supporting_fact", f"no such fact in the context: {', '.join(unknown)}")
    actual = set(inspection["iris"])
    if actual != set(declared):
        problems.add("used_iris_mismatch", "used_iris must list exactly the query's IRIs; "
                     f"missing {sorted(actual - set(declared))}, extra {sorted(set(declared) - actual)}")
    problems.check(authorize, actual, authorized)
    if counts_without_distinct(query):
        problems.add("count_without_distinct", "every COUNT must be COUNT(DISTINCT ...): a plain COUNT counts query "
                     "solutions, and a join (an extra triple pattern qualifying the counted value) can repeat one "
                     "value in several solutions; what a constraint counts are distinct values")
    if target_class and target_class in required_focus_types(query):
        problems.add("target_type_test", f"do not require $this <{RDF.type}> <{target_class}>: $this is already "
                     f"each focus node of the target, which includes instances of its subclasses that are not typed "
                     f"with <{target_class}> itself; such a test would never report them")
    problems.raise_any()
    return sorted(actual)


def readable_query_iris(query) -> Optional[set]:
    """The IRIs of a query that parses, else None (for checks that need them even after a rejection)."""
    if not isinstance(query, str) or sparql_parse_error(query):
        return None
    return set(inspect_sparql_query(query)["iris"])


def authorize(iris, authorized: set) -> None:
    """Every IRI is authorized: a context fact naming one never makes it so."""
    strangers = sorted(iri for iri in iris if iri not in authorized)
    if strangers:
        raise Rejected("unauthorized_iri", f"IRIs outside allowed_iris: {', '.join(strangers)}")


def read_retrieval_request(request, constraint_id: str, anchors_allowed: set, reasons, max_hops: int,
                           registry: ConstraintRegistry) -> ContextRetrievalRequest:
    """A model's retrieval request as a ContextRetrievalRequest: anchors already
    in the context, known needs, profiles derived from the registry (never written)."""
    if not isinstance(request, dict) or set(request) != _REQUEST_KEYS:
        raise Rejected("invalid_retrieval_request", "retrieval_request has exactly the fields "
                       f"{', '.join(sorted(_REQUEST_KEYS))} (context profiles are derived, not written)")
    anchors = strings(request["additional_anchor_iris"], "additional_anchor_iris")
    strangers = [iri for iri in anchors if iri not in anchors_allowed]
    if not anchors or strangers:
        raise Rejected("invalid_retrieval_request", "anchors must be IRIs of context.entities"
                       + (f"; not: {', '.join(strangers)}" if strangers else ""))
    hops = request["requested_max_hops"]
    if not isinstance(hops, int) or isinstance(hops, bool) or not 1 <= hops <= max_hops:
        raise Rejected("invalid_retrieval_request", f"requested_max_hops must be 1 to {max_hops}")
    if request["reason_code"] not in reasons:
        raise Rejected("invalid_retrieval_request", f"reason_code must be one of {', '.join(reasons)}")
    needs = request["context_needs"]
    if not isinstance(needs, list) or not needs or any(need not in CONTEXT_NEEDS for need in needs):
        raise Rejected("invalid_retrieval_request", f"context_needs must be names from {', '.join(CONTEXT_NEEDS)}")
    needs = list(dict.fromkeys(needs))
    return {"constraint_id": constraint_id, "additional_anchor_iris": anchors, "requested_max_hops": hops,
            "reason_code": request["reason_code"], "context_needs": needs,
            "context_profiles": list(registry.context_profiles_for_needs(needs)),
            "detail": optional_text(request["detail"], "detail", "invalid_retrieval_request")}


FINAL_ATTEMPT_NOTE = ("No further context can be retrieved for this constraint: its context budget is spent. "
                      "RETRIEVE_MORE_CONTEXT is not accepted; decide with the evidence given.")


def final_attempt_section(final_attempt: bool) -> dict:
    """The payload section that tells a model its context budget is spent (nothing otherwise)."""
    return {"final_attempt": {"no_more_context": True, "note": FINAL_ATTEMPT_NOTE}} if final_attempt else {}


class Preflight:
    """Reads one reply: strict outcome keys, the constraint id, then the
    outcome's own reader (``generated``, ``retrieve_more_context``, ``failed``).
    Counts the attempts and keeps the code of each rejected reply."""

    outcome_keys: Dict[str, set] = {}
    # Fields an outcome may leave out (code derives or defaults them).
    optional_keys: Dict[str, set] = {}

    def __init__(self, constraint_id: str):
        self.constraint_id = constraint_id
        self.attempts = 0
        self.codes: List[str] = []

    def forbid_retrieval(self):
        """A final attempt: RETRIEVE_MORE_CONTEXT is no longer an outcome."""
        self.outcome_keys = {key: keys for key, keys in self.outcome_keys.items() if key != "RETRIEVE_MORE_CONTEXT"}
        return self

    def parse(self, reply):
        self.attempts += 1
        data, error = json_reply(reply)
        if error is None:
            try:
                return self.read(data), None
            except Rejected as exc:
                error = {"type": exc.type, "message": str(exc)}
            except BudgetExhausted:
                raise
            except Exception as exc:  # the reader guard: a rejected reply, recorded
                error = reader_failure(exc)
        self.codes.append(error["type"])
        return None, error

    def read(self, data) -> dict:
        status = data.get("status") if isinstance(data, dict) else None
        if status not in self.outcome_keys:
            raise Rejected("invalid_schema", f"status must be one of {', '.join(self.outcome_keys)}")
        if data.get("constraint_id") != self.constraint_id:
            raise Rejected("foreign_constraint_id", f"constraint_id must be {self.constraint_id!r}")
        given, required = set(data) - {"status", "constraint_id"}, self.outcome_keys[status]
        optional = self.optional_keys.get(status, set())
        if not required <= given <= required | optional:
            raise Rejected("invalid_schema", f"a {status} reply has exactly the fields "
                                             f"{', '.join(sorted(required))}"
                                             + (f" (optionally {', '.join(sorted(optional))})" if optional else ""))
        return getattr(self, status.lower())(data)


# The errors of a call that never gave a reply to read: an agent stops on them, and makes no result of them.
OPERATIONAL_ERRORS = ("backend", BUDGET_EXHAUSTED)


def consultation_for(port, requester: str, constraint_id, authorized, evidence, model, final_attempt: bool = False,
                     note: str = ""):
    """A decision's Ontology Context, or None: without a run's port, and on a final attempt, which is told no more
    context exists. The refs are built here, from what the decision already holds, and only here."""
    if port is None or final_attempt:
        return None
    return Consultation(port, requester, constraint_id, reference_table(authorized, evidence),
                        on_call=getattr(model, "record_context_call", None), role_note=note,
                        budget=context_budget_of(model))


def ask(model, messages, preflight: Preflight, format_retry_prompt, tag: str, retry_on=PREFLIGHT_ERRORS,
        consultation=None):
    """One model call, plus one after a rejected reply: ``(reply, error)``. With a ``consultation`` the model may first
    make its one Ontology Context request: the request runs, its response joins the messages, and the model decides
    (again one call, plus one after a rejected reply). A further request is ``context_limit_exceeded``, not retried. The
    preflight, and so everything an agent checks in a decision, is the same with and without context."""
    if consultation is None or not consultation.forms:
        return ask_json(model, messages, preflight.parse, format_retry_prompt, tag, retry_on=retry_on)

    def parse(content):
        try:
            call = consultation.read_reply(content)
        except ContextRequestRejected as exc:
            preflight.attempts += 1
            preflight.codes.append(exc.code)
            return None, {"type": exc.code, "message": str(exc)}
        if call is None:
            return preflight.parse(content)
        preflight.attempts += 1
        return call, None

    # Before the payload, which stays the last message of the input.
    offered = [*messages[:-1], HumanMessage(content=consultation.offer_text()), messages[-1]]
    value, error = ask_json(model, offered, parse, format_retry_prompt, tag,
                            retry_on=(*retry_on, ContextRequestRejected.code))
    if not isinstance(value, ContextCall):
        return value, error
    try:
        view = consultation.run(value)
    except BudgetExhausted as exc:  # less evidence, no failure: it decides with what it has, and nothing more is allowed
        preflight.codes.append(BUDGET_EXHAUSTED)
        logger.warn(f"[{tag}] Ontology Context unavailable: {exc}")
        view = consultation.unavailable(value, exc)
    except Exception as exc:  # no decision is made up without what the service could not give
        preflight.codes.append("context_failure")
        return None, {"type": "context_failure", "message": f"{type(exc).__name__}: {exc}"}
    else:
        logger.info(f"[{tag}] Ontology Context {value.request_type}: {view['response']['status']}")
    return ask_json(model, [*offered, AIMessage(content=value.raw), HumanMessage(content=consultation.view_text(view))],
                    parse, format_retry_prompt, tag, retry_on=retry_on, first_kind="CONSULTATION_FOLLOWUP")


def canonical_json(payload) -> str:
    """The payload exactly as the model receives it, and as it is hashed."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=1)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def model_id(model) -> str:
    """The model's own identifier when it exposes one as a string, else its class name."""
    for attribute in ("model_name", "model"):
        value = getattr(model, attribute, None)
        if isinstance(value, str) and value:
            return value
    return type(model).__name__


# -- the structured interpretation a direct synthesis (or its correction) declares ---------------------------
# What the query claims to implement — paths, quantification, existence,
# equality, vacuity — checked objectively (target, IRIs, structure); the critic
# reviews it against the decided meaning. Shared by the direct synthesizer and
# the corrector, so both are held to one schema.

INTERPRETATION_KEYS = {"semantic_summary", "target_iri", "path_bindings", "quantification", "existence_conditions",
                       "equality_semantics", "vacuity_semantics", "implementation_notes"}
QUANTIFIERS = ("FORALL", "EXISTS", "EXACTLY_N", "AT_LEAST_N", "AT_MOST_N", "AGGREGATE", "OTHER")
COUNTED = ("EXACTLY_N", "AT_LEAST_N", "AT_MOST_N")
EXISTENCE = ("MUST_EXIST", "MAY_BE_ABSENT", "UNCONSTRAINED")
EQUALITY = ("RDF_TERM", "SPARQL_VALUE", "IDENTITY_NOT_APPLICABLE", "OTHER")
VACUITY = ("VACUOUSLY_SATISFIED", "NO_VALUE_VIOLATES", "NOT_APPLICABLE", "OTHER")
# The closed values of an interpretation, with what each means: one copy, sent to every model that writes one.
INTERPRETATION_VOCABULARY = {
    "quantification": list(QUANTIFIERS), "existence": list(EXISTENCE), "equality": list(EQUALITY),
    "vacuity": list(VACUITY),
    "meanings": {
        "VACUOUSLY_SATISFIED": "a focus node with none of the relevant values conforms",
        "NO_VALUE_VIOLATES": "a focus node with none of the relevant values violates (e.g. \"at least one ...\")",
        "NOT_APPLICABLE": "whether values exist plays no part in the constraint (rare; not for \"at least one ...\")",
        "MUST_EXIST": "a value of the role must exist", "MAY_BE_ABSENT": "the role may have no value",
        "UNCONSTRAINED": "the constraint says nothing about the role's existence",
        "RDF_TERM": "equality is sameTerm", "SPARQL_VALUE": "equality or order is SPARQL value comparison",
        "IDENTITY_NOT_APPLICABLE": "no equality between values is involved",
        "OTHER": "none of these; say which in detail"},
    "roles": "every quantification and existence_conditions role is exactly \"target\" or the role name of one of "
             "path_bindings",
}


def _invalid_interpretation(message: str):
    raise Rejected("invalid_interpretation", f"interpretation: {message}")


def _interpretation_record(value, keys, where) -> dict:
    if not isinstance(value, dict) or set(value) != set(keys):
        _invalid_interpretation(f"{where} must be an object with exactly {', '.join(sorted(keys))}")
    return value


def _interpretation_choice(record, field, allowed, where) -> str:
    if record[field] not in allowed:
        _invalid_interpretation(f"{where}.{field} must be one of {', '.join(allowed)}")
    if record[field] == "OTHER" and not (isinstance(record.get("detail"), str) and record["detail"].strip()):
        _invalid_interpretation(f"{where}: OTHER needs a detail")
    optional_text(record.get("detail"), f"{where}.detail", "invalid_interpretation")
    return record[field]


def check_interpretation(value, *, target, authorized, used) -> dict:
    """A DirectSemanticInterpretation, by objective checks only (target, IRIs,
    structure): whether it is the decided meaning is not decidable here, and not
    attempted. ``used``: the IRIs the query uses; ``authorized``: the IRIs it
    may name.

    Every field is checked and every independent problem reported together; an
    entry that is not even the right object is reported once, without its
    inner checks (they would only repeat it)."""
    data = _interpretation_record(value, INTERPRETATION_KEYS, "interpretation")
    problems = Problems()
    if data["target_iri"] != target:
        problems.add("target_mismatch", f"the target is {target} and cannot be changed")
    if not isinstance(data["semantic_summary"], str) or not data["semantic_summary"].strip():
        problems.check(_invalid_interpretation, "semantic_summary must be a non-empty string")
    roles, iris = ["target"], set()
    if not isinstance(data["path_bindings"], list):
        problems.check(_invalid_interpretation, "path_bindings must be a list")
    for n, binding in enumerate(data["path_bindings"] if isinstance(data["path_bindings"], list) else ()):
        binding = problems.check(_interpretation_record, binding, {"role", "path", "meaning"}, f"path_bindings[{n}]")
        if binding is None:
            continue
        if not isinstance(binding["role"], str) or not binding["role"].strip() or binding["role"] in roles:
            problems.check(_invalid_interpretation, f"path_bindings[{n}].role must be a new, non-empty name")
        else:
            roles.append(binding["role"])
        if not isinstance(binding["meaning"], str) or not isinstance(binding["path"], list) or not binding["path"]:
            problems.check(_invalid_interpretation, f"path_bindings[{n}] needs a meaning and a non-empty path")
            continue
        for step in binding["path"]:
            step = problems.check(_interpretation_record, step, {"property_iri", "inverse"},
                                  f"path_bindings[{n}].path step")
            if step is None:
                continue
            if not isinstance(step["property_iri"], str) or not isinstance(step["inverse"], bool):
                problems.check(_invalid_interpretation,
                               f"path_bindings[{n}]: a step is a property_iri and an inverse flag")
                continue
            iris.add(step["property_iri"])
    try:
        authorize(iris, authorized)
    except Rejected as exc:
        problems.check(_invalid_interpretation, str(exc))
    if used is not None and iris - used:  # None: the query is unreadable, which is reported on its own
        problems.check(_invalid_interpretation,
                       f"path_bindings name IRIs the query does not use: {', '.join(sorted(iris - used))}")
    allowed_roles = ", ".join(repr(role) for role in roles)
    for field, keys, kinds in (("quantification", {"role", "kind", "n", "detail"}, QUANTIFIERS),
                               ("existence_conditions", {"role", "requirement", "detail"}, EXISTENCE)):
        if not isinstance(data[field], list) or (field == "quantification" and not data[field]):
            problems.check(_invalid_interpretation, f"{field} must be a list" + (
                " with at least one entry" if field == "quantification" else "") + " (a JSON array of objects, "
                "even with one entry)")
            continue
        for n, entry in enumerate(data[field]):
            entry = problems.check(_interpretation_record, entry, keys, f"{field}[{n}]")
            if entry is None:
                continue
            if entry["role"] not in roles:
                problems.check(_invalid_interpretation, f"{field}[{n}].role must be \"target\" or the role name of "
                                                        f"one of path_bindings ({allowed_roles}), not "
                                                        f"{entry['role']!r}")
            kind = problems.check(_interpretation_choice, entry, "kind" if "kind" in keys else "requirement", kinds,
                                  f"{field}[{n}]")
            count = entry.get("n")
            is_count = isinstance(count, int) and not isinstance(count, bool) and count >= 0
            if kind is not None and "n" in keys and (is_count if kind in COUNTED else count is None) is False:
                problems.check(_invalid_interpretation,
                               f"{field}[{n}].n is a count for {', '.join(COUNTED)} and null otherwise")
    for field, allowed in (("equality_semantics", EQUALITY), ("vacuity_semantics", VACUITY)):
        record = problems.check(_interpretation_record, data[field], {"kind", "detail"}, field)
        if record is not None:
            problems.check(_interpretation_choice, record, "kind", allowed, field)
    problems.check(strings, data["implementation_notes"], "implementation_notes")
    problems.raise_any()
    return coherent_existence(data)


def _required_witnesses(data) -> Dict[str, str]:
    """Role -> why a value of it must exist, from the interpretation's own claims: when a focus node with none of
    the relevant values violates (vacuity NO_VALUE_VIOLATES), a quantification that needs a witness on a role
    (EXISTS, or AT_LEAST_N / EXACTLY_N with n >= 1) needs that role's value, and the value of every role whose
    path that role's path extends (the witness is reached through them)."""
    if (data.get("vacuity_semantics") or {}).get("kind") != "NO_VALUE_VIOLATES":
        return {}
    paths = {b["role"]: [(s["property_iri"], s["inverse"]) for s in b["path"]] for b in data["path_bindings"]}
    required: Dict[str, str] = {}
    for entry in data["quantification"]:
        kind, count, role = entry["kind"], entry.get("n"), entry["role"]
        if role not in paths or not (kind == "EXISTS" or (kind in ("AT_LEAST_N", "EXACTLY_N") and count >= 1)):
            continue
        witness = paths[role]
        for other, path in paths.items():
            if path == witness[:len(path)]:
                required.setdefault(other, f"quantification {kind} on {role!r}")
    return required


def coherent_existence(data) -> dict:
    """The interpretation with its existence conditions consistent with its own quantification.

    An interpretation that says a witness must exist (``_required_witnesses``) cannot also say that the witness's
    roles may be absent: MAY_BE_ABSENT there is a contradiction (rejected, ``invalid_interpretation``; which
    claim was meant cannot be decided here). UNCONSTRAINED there ("says nothing about the role's existence") is
    implied to be MUST_EXIST by the interpretation itself: it is made explicit, and recorded in
    ``implementation_notes`` — never left for the critic to guess. Nothing else is touched; with any other
    vacuity no rule applies."""
    required = _required_witnesses(data)
    if not required:
        return data
    contradictions = [f"existence_conditions[{n}] says {e['role']!r} MAY_BE_ABSENT, but {required[e['role']]} "
                      f"needs it (vacuity NO_VALUE_VIOLATES): it must be MUST_EXIST"
                      for n, e in enumerate(data["existence_conditions"])
                      if e["role"] in required and e["requirement"] == "MAY_BE_ABSENT"]
    if contradictions:
        _invalid_interpretation("; ".join(contradictions))
    conditions, notes = [], []
    for entry in data["existence_conditions"]:
        if entry["role"] in required and entry["requirement"] == "UNCONSTRAINED":
            conditions.append({**entry, "requirement": "MUST_EXIST"})
            notes.append(f"Text2SHACL: existence of {entry['role']!r} UNCONSTRAINED -> MUST_EXIST, as "
                         f"{required[entry['role']]} with vacuity NO_VALUE_VIOLATES requires it")
        else:
            conditions.append(entry)
    if not notes:
        return data
    return {**data, "existence_conditions": conditions,
            "implementation_notes": list(data["implementation_notes"]) + notes}



def query_evidence(*, texts=(), values=(), meaning=None, context=None, value_iris=(), target=None, terms=(),
                   implementation=None):
    """Evidence available to a writer, never assertions from its new reply. ``terms``: the constraint's authorized
    terms, whose roles hold whatever a bounded context happened to keep. ``implementation``: the implementation
    constants of an already-fixed algorithm (``implementation_constants``), or None."""
    roles, accounted = {}, list(values)
    def role(iri, kind):
        if iri:
            roles.setdefault(iri, set()).add(kind)
    for term in terms:
        for kind in term.get('entity_types') or ():
            role(term['uri'], kind)
        if term.get('role') in ('property', 'class', 'individual'):
            role(term['uri'], term['role'])
    for entity in (context or {}).get('entities') or ():
        kind = entity.get('kind') or entity.get('entity_type')
        normalized = {'Class':'class', 'ObjectProperty':'property', 'DatatypeProperty':'property',
                      'AnnotationProperty':'property', 'Property':'property', 'NamedIndividual':'individual',
                      'Datatype':'datatype'}.get(kind, kind)
        if normalized in ('class', 'property', 'individual', 'datatype', 'object_property', 'datatype_property', 'annotation_property'):
            role(entity['iri'], normalized)
    for fact in (context or {}).get('facts') or ():
        for key in ('value', 'object'):
            if fact.get(key) is not None:
                accounted.append(fact[key])
    def visit(node):
        # A COMPLEX_CONDITION's text is the model's prose: it describes the meaning and authorizes no literal.
        # Its literals are its structured, validated ``values``.
        for key in ('min_count', 'max_count', 'min_length', 'max_length', 'pattern', 'right_literal', 'value', 'values'):
            if key in node:
                accounted.append(node[key])
        for key in ('path', 'right_path'):
            for step in (node.get(key) or {}).get('steps', ()):
                role(step['property_iri'], 'property')
        role(node.get('class_iri'), 'class')
        for iri in node.get('mentioned_properties') or ():
            role(iri, 'property')
        for value in [*(node.get('values') or []), *([node['value']] if isinstance(node.get('value'), dict) else [])]:
            role(value.get('iri'), 'individual')
        for child in node.get('operands') or ():
            visit(child)
        for key in ('condition', 'consequence'):
            if isinstance(node.get(key), dict):
                visit(node[key])
    text_values = list(texts)
    if meaning:
        visit(meaning.get('expression') or {})
        focus = meaning.get('focus') or {}
        role(focus.get('entity_iri'), {'CLASS':'class', 'NODE':'individual', 'SUBJECTS_OF':'property',
                                     'OBJECTS_OF':'property'}.get(focus.get('target_kind') or focus.get('kind'), 'class'))
    if target:
        role(target.get('iri'), {'CLASS':'class', 'NODE':'individual', 'SUBJECTS_OF':'property', 'OBJECTS_OF':'property'}[target['kind']])
    for iri in value_iris:
        roles[iri] = {'individual'}
    evidence = {'accounted_texts': text_values, 'accounted_values': accounted, 'term_roles': roles}
    if implementation:
        evidence['implementation_constants'] = implementation
    return evidence


# The check-digit algorithms whose implementation constants a Direct writer may use. Closed: an algorithm
# is fixed only when the requirement's own words name it (the admitted phrase or the constraint's source text — never
# the Grounder's condition prose); then the constants its SPARQL implementation needs are entailed by it, never by a
# model's choice. LUHN: digit positions from the right up to the ISO/IEC 7812 maximum of 19 digits, the doubling 2,
# the carry 9 (and 4, the largest digit doubled without carry), the decimal remainder 10, and the digit-string form.
# A constant compared directly with a data value is still a domain condition (``sparql_inspection``): no escape hatch.
CHECK_DIGIT_ALGORITHMS = {
    "LUHN": {"cue": re.compile(r"\bluhn\b", re.IGNORECASE), "numbers": tuple(range(0, 20)), "strings": ("^[0-9]+$",)},
}


def implementation_constants(grounding, texts=()) -> Optional[dict]:
    """The implementation constants of the algorithm a CHECK_DIGIT Direct contract fixes, or None: another feature,
    no algorithm named, or more than one named (nothing is fixed then — a writer never picks one)."""
    reason = (grounding or {}).get("reason") or {}
    if grounding is None or grounding.get("status") != "DIRECT_SYNTHESIS_REQUIRED" \
            or reason.get("feature") != "CHECK_DIGIT":
        return None
    words = [text for text in (reason.get("phrase"), *texts) if isinstance(text, str)]
    named = sorted(name for name, algorithm in CHECK_DIGIT_ALGORITHMS.items()
                   if any(algorithm["cue"].search(text) for text in words))
    if len(named) != 1:
        return None
    algorithm = CHECK_DIGIT_ALGORITHMS[named[0]]
    return {"algorithm": named[0], "numbers": list(algorithm["numbers"]), "strings": list(algorithm["strings"])}
