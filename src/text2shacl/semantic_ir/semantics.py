"""The Semantic IR's reference semantics, and discriminating witness cases built from it (offline only).

This library formerly lived at ``generation/semantic_validation.py`` as part
of the Semantic Oracle — the validator's former SEMANTIC_BEHAVIOR layer, which
ran every artifact on these cases at run time. The oracle is retired from the
workflow: nothing the workflow runs imports this module any more (a structural
test holds it). It remains the normative, executable semantics of the Semantic
IR for OFFLINE use: the compilers' differential tests (Core and SPARQL against
``holds``) and the semantic-fidelity evaluation (``evaluation/metrics/
semantic_fidelity``, which imports it as ``text2shacl.semantic_ir.semantics``).
It imports neither generator.

``holds`` evaluates a SemanticExpression on an rdflib graph exactly as
SemanticExpression documents it: leaf predicates universal over the existing
values (REQUIRED_VALUE aside: its term must be among them), path comparisons
over every pair, equality as sameTerm, XSD
comparability for orderings (an incomparable value is a violation), datatypes
well formed and kept apart by RDF identity (xsd:float is not xsd:double, a
language-tagged string is rdf:langString and never xsd:string, an xsd:anyURI is a
literal and never an IRI node), node kinds read from the RDF term itself,
EVERY_VALUE as the condition on each value (none: it holds), CLOSED as the node's
outgoing properties within the declared and ignored ones (rdf:type only when listed).
``generate_semantic_cases`` builds a few data graphs per leaf,
chosen to discriminate (empty, satisfying, violating, mixed, boundary), combines
them through the logical operators, places a condition's own cases on the values of
an EVERY_VALUE path (one value, a satisfying and a violating one, two satisfying
ones), and gives every case its expected outcome by ``holds``. ``KNOWN_ENGINE_DIVERGENCES`` lists, explicitly, where pySHACL or
rdflib is known to disagree with that meaning. ``execute_semantic_cases`` runs
an artifact on the cases (pySHACL, on copies).
"""

from __future__ import annotations

import itertools
import math
import operator as op
import re
import warnings
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Callable, Dict, FrozenSet, List, NotRequired, Optional, Tuple, TypedDict

from pyshacl import validate
from rdflib import RDF, RDFS, SH, XSD, BNode, Graph, Literal, URIRef

from text2shacl.text.literal_forms import xsd_lexically_valid
from text2shacl.shacl.target_specs import focus_membership_triples, focus_node
from text2shacl.workflows.state import (
    ImplementationKind,
    SemanticConstraint,
    SemanticExpression,
    SemanticLiteral,
    SemanticValue,
    VALUE_DATATYPE_IRIS,
    TargetSpec,
    is_iri_value,
    literal_datatype_iri,
)

CASE_NAMESPACE = "urn:text2shacl:case:"  # nominal identity of synthetic validation cases
# Fragments are written in a placeholder namespace; each case renames it to its own.
_LOCAL = CASE_NAMESPACE + "_/"
_FOCUS = URIRef(_LOCAL + "focus")
MAX_CASES = 48
# Bounds on what a meaning can make the case builder allocate: a witness needing more
# values, or a longer string, is not built, and the gap is a ``witness_limit`` limitation — a coverage limitation,
# never a semantic mismatch.
MAX_WITNESS_VALUES = 64
MAX_WITNESS_STRING = 4096
# Up to this many combinations of operand representatives are all enumerated; beyond it, one operand varies at a time.
MAX_COMBINATIONS = 27
# A case (one combination of operand fragments, or one fragment) holding more triples is not built: a witness_limit.
MAX_CASE_TRIPLES = 4096
_NUMERIC = frozenset(XSD[name] for name in (
    "integer", "decimal", "double", "float", "int", "long", "short", "byte", "nonNegativeInteger",
    "positiveInteger", "negativeInteger", "nonPositiveInteger", "unsignedInt", "unsignedLong",
    "unsignedShort", "unsignedByte"))
_ORDER: Dict[str, Callable] = {"<": op.lt, "<=": op.le, ">": op.gt, ">=": op.ge}


class SemanticValidationCase(TypedDict):
    case_id: str
    description: str
    # The focus node, typed with the target class, and what the case adds around it.
    data_graph: Graph
    focus_node: URIRef
    # What the IR says: does the focus node conform?
    expected_conforms: bool
    # The IR node the case varies ("$" for a combination at the root).
    expression_path: str
    # Value kinds an engine is known to mishandle (see KNOWN_ENGINE_DIVERGENCES).
    traits: FrozenSet[str]


class SemanticCaseSet(TypedDict):
    cases: List[SemanticValidationCase]
    # Where the cases cannot stand for the IR's meaning (e.g. a pattern whose
    # regex dialect the oracle cannot vouch for).
    limitations: List[Dict[str, str]]
    # The case bound (MAX_CASES) reached while every operand is still exercised (non-blocking; when an
    # operand is left untested it is a ``case_limit`` limitation instead).
    bounds: NotRequired[List[Dict[str, str]]]


# A known disagreement between an engine and the IR's meaning, recognised by
# the implementation it affects and a trait of the case's data. ``material``:
# the approximation is in the artifact itself (any engine would show it), not
# only in this engine.
KNOWN_ENGINE_DIVERGENCES: Tuple[Dict[str, object], ...] = (
    {"id": "pyshacl_core_date_vs_numeric_bound", "implementation": "CORE",
     "trait": "date_value_against_numeric_bound", "material": False,
     "detail": "pySHACL orders an xsd:date against a numeric sh:min*/sh:max* bound; SHACL makes it "
               "incomparable, hence a violation"},
    {"id": "pyshacl_core_date_vs_datetime_path", "implementation": "CORE",
     "trait": "date_against_datetime_path_pair", "material": False,
     "detail": "pySHACL's sh:lessThan / sh:lessThanOrEquals compare an xsd:date with an xsd:dateTime; "
               "they are distinct primitive types, hence incomparable"},
    # Found by this validator's own cases, and checked on pySHACL directly:
    {"id": "pyshacl_core_date_vs_datetime_bound", "implementation": "CORE",
     "trait": "date_value_against_datetime_bound", "material": False,
     "detail": "pySHACL orders an xsd:date value against an xsd:dateTime sh:maxInclusive/sh:maxExclusive "
               "bound; distinct primitive types, hence incomparable"},
    {"id": "pyshacl_core_iri_path_ordering", "implementation": "CORE",
     "trait": "iri_pair_in_path_ordering", "material": False,
     "detail": "pySHACL's sh:lessThan / sh:lessThanOrEquals order two IRIs by their strings; IRIs have no "
               "order, hence a violation"},
    {"id": "rdflib_normalized_ill_typed_boolean", "implementation": "SPARQL",
     "trait": "normalized_ill_typed_boolean", "material": False,
     "detail": "rdflib parses an ill-typed boolean such as \"maybe\" as \"false\" (only an ill_typed flag "
               "remains), so no SPARQL query can see it; pySHACL Core reads the flag"},
)
# "sparql_date_lexical_approximation" is retired (an impossible xsd:date such as 2026-13-01 accepted by SPARQL):
# no engine limitation — SPARQL's REGEX expresses the XSD day-of-month rule, and the compiler now writes it
# (``sparql_compilation._LEXICAL``). A query that still approximates a date fails the IR's cases like any other.


def known_divergence(implementation: ImplementationKind, traits) -> Optional[Dict[str, object]]:
    """The listed divergence a case with these traits could meet, if any: a candidate explanation of a mismatch,
    to be confirmed against the artifact's own operations by the caller. (The workflow's
    ``divergence_applies`` rule left with the Semantic Oracle; ``evaluation/metrics/semantic_fidelity`` has its own.)"""
    return next((d for d in KNOWN_ENGINE_DIVERGENCES
                 if d["implementation"] == implementation and d["trait"] in traits), None)


# -- the IR, evaluated -------------------------------------------------------------------

def semantic_term(value: SemanticValue):
    """A SemanticValue as the RDF term it denotes: an IRI as a URIRef, a literal
    exactly as written (a STRING is a plain literal)."""
    if is_iri_value(value):
        return URIRef(value["iri"])
    literal: SemanticLiteral = value
    datatype = literal_datatype_iri(literal["datatype"])
    return Literal(literal["lexical_form"], datatype=URIRef(datatype) if datatype else None, normalize=False)


def path_values(graph: Graph, node, path) -> set:
    """The values reached from ``node`` along a SemanticPath (the node itself for an empty path). A literal is never
    a subject, so a forward step from it reaches nothing; it can be an object, so an inverse step from it reaches the
    subjects having it as a value (``ex:title / ^ex:label`` through a shared literal)."""
    current = {node}
    for step in path["steps"]:
        prop = URIRef(step["property_iri"])
        current = {value for n in current
                   for value in (graph.subjects(prop, n) if step["inverse"]
                                 else () if isinstance(n, Literal) else graph.objects(n, prop))}
    return current


def same_term(a, b) -> bool:
    """RDF term equality: "1" and "01" as integers, or "x" and "x"^^xsd:string, differ."""
    if type(a) is not type(b):
        return False
    if isinstance(a, Literal):
        return str(a) == str(b) and a.datatype == b.datatype and a.language == b.language
    return a == b


def _datatype(term: Literal):
    if term.language is not None:
        return RDF.langString
    return term.datatype or XSD.string


def _comparable(a, b) -> bool:
    """XSD comparability: two well-typed literals, both numeric or of one datatype."""
    if not (isinstance(a, Literal) and isinstance(b, Literal)) or a.ill_typed or b.ill_typed:
        return False
    if _datatype(a) in _NUMERIC and _datatype(b) in _NUMERIC:
        return True
    return _datatype(a) == _datatype(b) and _datatype(a) != RDF.langString


def _ordered(a, operator: str, b) -> bool:
    if not _comparable(a, b):
        return False
    left, right = (str(a), str(b)) if _datatype(a) == XSD.string else (a.toPython(), b.toPython())
    try:
        return bool(_ORDER[operator](left, right))
    except TypeError:  # e.g. a naive and an aware dateTime
        return False


def _compared(a, operator: str, b) -> bool:
    if operator == "=":
        return same_term(a, b)
    if operator == "!=":
        return not same_term(a, b)
    return _ordered(a, operator, b)


def _is_instance(graph: Graph, value, class_iri: str) -> bool:
    if isinstance(value, Literal):
        return False
    target = URIRef(class_iri)
    return any(target in graph.transitive_objects(t, RDFS.subClassOf) for t in graph.objects(value, RDF.type))


# Not listed above, because no case holds one: rdflib reads a typed literal by Python conversion and so accepts
# lexical forms outside the XSD lexical space ("1_000"^^xsd:integer, "Infinity"^^xsd:float, " 12 ", "2026-W01-1"^^
# xsd:date, "2026-01-01"^^xsd:dateTime), and pySHACL's sh:datatype and rdflib-SPARQL's casts take that reading. The
# oracle follows XSD; the case builder writes only XSD lexical forms (or ones rdflib flags ill-typed).
def _has_datatype(value, datatype: str) -> bool:
    """A literal of the datatype (sh:datatype): STRING a plain or xsd:string literal without a language tag,
    LANG_STRING a language-tagged one (rdflib refuses a malformed tag on construction and parse); any other
    exactly the datatype IRI (1.5^^xsd:float is no xsd:double, "https://x"^^xsd:anyURI a literal and an IRI node no
    anyURI) and a lexical form in the XSD 1.1 lexical space (``xsd_lexically_valid``: "not-a-float"^^xsd:float, or
    "1_000"^^xsd:integer that Python would read, is ill-typed). A literal rdflib flags ill-typed is never one: its
    flag is what remains of a form rdflib replaced while parsing (it reads "maybe"^^xsd:boolean as "false")."""
    if not isinstance(value, Literal):
        return False
    if datatype == "STRING":
        return value.language is None and value.datatype in (None, XSD.string)
    if datatype == "LANG_STRING":
        return value.language is not None
    return value.language is None and value.datatype == URIRef(VALUE_DATATYPE_IRIS[datatype]) \
        and not value.ill_typed and xsd_lexically_valid(str(value), datatype)


# What each node kind admits, from the RDF term itself (SHACL 1.0 4.1.3), never from a SHACL IRI.
_NODE_KIND_TERMS = {"IRI": (URIRef,), "BLANK_NODE": (BNode,), "LITERAL": (Literal,),
                    "BLANK_NODE_OR_IRI": (BNode, URIRef), "BLANK_NODE_OR_LITERAL": (BNode, Literal),
                    "IRI_OR_LITERAL": (URIRef, Literal)}


def _has_node_kind(value, node_kind: str) -> bool:
    return isinstance(value, _NODE_KIND_TERMS[node_kind])


def _closed(graph: Graph, node, expression) -> bool:
    """No outgoing property of ``node`` outside the declared and the ignored ones (incoming ones do not count; a
    literal has none)."""
    allowed = {URIRef(p) for p in (*expression["declared_properties"], *expression["ignored_properties"])}
    return isinstance(node, Literal) or all(p in allowed for p in graph.predicates(node, None))


def _string_form(value, node) -> bool:
    if isinstance(value, BNode):
        return False
    text = str(value)
    return (("pattern" not in node or re.search(node["pattern"], text) is not None)
            and ("min_length" not in node or len(text) >= node["min_length"])
            and ("max_length" not in node or len(text) <= node["max_length"]))


def holds(expression: SemanticExpression, graph: Graph, focus) -> bool:
    """Whether ``focus`` satisfies ``expression`` in ``graph``, per SemanticExpression."""
    kind = expression["kind"]
    if kind == "LOGICAL":
        results = [holds(o, graph, focus) for o in expression["operands"]]
        return {"AND": all, "OR": any, "NOT": lambda r: not r[0], "XOR": lambda r: sum(r) == 1}[
            expression["operator"]](results)
    if kind == "IF_THEN":
        return not holds(expression["condition"], graph, focus) or holds(expression["consequence"], graph, focus)
    if kind == "CLOSED":
        return _closed(graph, focus, expression)
    values = path_values(graph, focus, expression["path"])
    if kind == "EVERY_VALUE":  # the condition on each value, walked from it; no value, it holds
        return all(holds(expression["condition"], graph, value) for value in values)
    if kind == "CARDINALITY":
        return expression.get("min_count", 0) <= len(values) <= expression.get("max_count", len(values))
    if kind == "VALUE_TYPE":
        if expression["value_kind"] == "CLASS":
            return all(_is_instance(graph, v, expression["class_iri"]) for v in values)
        if expression["value_kind"] == "NODE_KIND":
            return all(_has_node_kind(v, expression["node_kind"]) for v in values)
        return all(_has_datatype(v, expression["datatype"]) for v in values)
    if kind == "VALUE_IN":
        members = [semantic_term(m) for m in expression["values"]]
        return all(any(same_term(v, m) for m in members) for v in values)
    if kind == "REQUIRED_VALUE":  # existential: no value, or none that term, violates it
        required = semantic_term(expression["value"])
        return any(same_term(v, required) for v in values)
    if kind == "STRING_FORM":
        return all(_string_form(v, expression) for v in values)
    if kind == "COMPARISON":
        if "right_literal" in expression:
            bound = semantic_term(expression["right_literal"])
            return all(_compared(v, expression["operator"], bound) for v in values)
        rights = path_values(graph, focus, expression["right_path"])
        return all(_compared(a, expression["operator"], b) for a in values for b in rights)
    raise ValueError(f"no semantics for expression kind {kind!r}")


# -- regex: the portable subset -----------------------------------------------------------

class _WitnessTooLarge(Exception):
    """A witness the pattern needs is longer than MAX_WITNESS_STRING: never built."""


class _NotPortable(Exception):
    pass


# Escapes whose meaning XPath (SHACL's regex dialect) and Python share.
_CLASS_ESCAPES = {"d": "0", "D": "a", "w": "a", "W": "-", "s": " ", "S": "a"}
_LITERAL_ESCAPES = set(".\\-^$*+?()[]{}|/\"'")
_CANDIDATE_CHARS = "aAzZ09 _-.!~"


def _regex_example(pattern: str) -> str:
    """A string the pattern matches, if the pattern stays within the subset where
    XPath and Python regexes agree (literals, ., classes, \\d \\w \\s, groups,
    alternation, greedy quantifiers, anchors). Raises _NotPortable otherwise."""
    i = 0

    def peek(text):
        return pattern.startswith(text, i)

    def alternation():
        nonlocal i
        first = sequence()
        while peek("|"):
            i += 1
            sequence()
        return first

    risky = False  # the last atom was a group holding a quantifier or an alternation

    def sequence():
        nonlocal risky
        out, length = [], 0
        while i < len(pattern) and pattern[i] not in "|)":
            risky = False
            atom = single()
            if risky and i < len(pattern) and pattern[i] in "*+?{":
                # A quantified group that itself repeats or alternates backtracks exponentially ((a|a)+, (a+)+):
                # neither its example nor the strings tested against it are bounded.
                raise _NotPortable("a quantified group holding a quantifier or an alternation")
            count = quantifier()
            length += len(atom) * count  # the size is computed before the string is built
            if length > MAX_WITNESS_STRING:
                raise _WitnessTooLarge(f"its shortest match is longer than {MAX_WITNESS_STRING} characters")
            out.append(atom * count)
        return "".join(out)

    def single():
        nonlocal i
        c = pattern[i]
        i += 1
        if c in "^$":
            return ""
        if c == ".":
            return "a"
        if c == "(":
            nonlocal risky
            if peek("?"):
                raise _NotPortable("a group extension (?...)")
            start = i
            inner = alternation()
            if not peek(")"):
                raise _NotPortable("an unbalanced group")
            body = pattern[start:i]
            i += 1
            risky = any(mark in body for mark in "*+?{|")
            return inner
        if c == "[":
            return char_class()
        if c == "\\":
            if i >= len(pattern):
                raise _NotPortable("a trailing backslash")
            e = pattern[i]
            i += 1
            if e in _CLASS_ESCAPES:
                return _CLASS_ESCAPES[e]
            if e in _LITERAL_ESCAPES:
                return e
            raise _NotPortable(f"the escape \\{e}")
        if c in "*+?{}])":
            raise _NotPortable(f"a bare {c!r}")
        return c

    def char_class():
        nonlocal i
        start = i
        if peek("^"):
            i += 1
        if peek("]"):
            i += 1
        while i < len(pattern) and pattern[i] != "]":
            if pattern[i] == "[" or peek("-["):
                raise _NotPortable("a nested class or class subtraction")
            if pattern[i] == "\\":
                if i + 1 >= len(pattern) or (pattern[i + 1] not in _CLASS_ESCAPES
                                             and pattern[i + 1] not in _LITERAL_ESCAPES):
                    raise _NotPortable(f"the class escape {pattern[i:i + 2]!r}")
                i += 1
            i += 1
        if i >= len(pattern):
            raise _NotPortable("an unterminated class")
        body = pattern[start:i]
        i += 1
        literal_chars = [c for c in body if c not in "^-\\]"]
        try:
            return next(c for c in literal_chars + list(_CANDIDATE_CHARS) if re.fullmatch(f"[{body}]", c))
        except (re.error, StopIteration):
            raise _NotPortable(f"no example for the class [{body}]")

    def quantifier():
        nonlocal i
        if i < len(pattern) and pattern[i] in "*+?":
            low = {"*": 0, "+": 1, "?": 0}[pattern[i]]
            i += 1
        elif peek("{"):
            match = re.match(r"\{(\d+)(,(\d*))?\}", pattern[i:])
            if not match:
                raise _NotPortable("a malformed or {,m} quantifier")
            low = int(match.group(1))
            i += match.end()
        else:
            return 1
        if i < len(pattern) and pattern[i] in "?+":
            raise _NotPortable("a lazy or possessive quantifier")
        return low

    example = alternation()
    if i != len(pattern):
        raise _NotPortable("an unbalanced ')'")
    try:
        matched = re.search(pattern, example) is not None
    except re.error as exc:
        raise _NotPortable(f"not a valid regex: {exc}")
    if not matched:
        raise _NotPortable("the derived example does not match")
    return example


# -- fragments: what one IR node's cases add to the data ------------------------------------

class _Fragment(TypedDict):
    triples: FrozenSet[tuple]
    traits: FrozenSet[str]
    label: str
    expression_path: str


def _tag(at: str) -> str:
    return "root" if at == "$" else re.sub(r"[^A-Za-z0-9]+", "_", at[2:]).strip("_")


def _iri(local: str) -> URIRef:
    return URIRef(_LOCAL + local)


def _int(n) -> Literal:
    return Literal(str(n), datatype=XSD.integer, normalize=False)


def _typed(lexical: str, datatype) -> Literal:
    return Literal(lexical, datatype=datatype, normalize=False)


def _literal_ok(path) -> bool:
    """A literal can end the path: it is not empty and its last step is not inverse."""
    return bool(path["steps"]) and not path["steps"][-1]["inverse"]


def _chain(path, value, tag: str, k: int) -> List[tuple]:
    steps = path["steps"]
    nodes = [_FOCUS, *(_iri(f"{tag}-m{k}-{n}") for n in range(1, len(steps))), value]
    return [(nodes[n + 1], URIRef(s["property_iri"]), nodes[n]) if s["inverse"]
            else (nodes[n], URIRef(s["property_iri"]), nodes[n + 1]) for n, s in enumerate(steps)]


class _Builder:
    """Collects one leaf's fragments: values put on its path(s)."""

    def __init__(self, at: str):
        self.at, self.tag = at, _tag(at)
        self.fragments: List[_Fragment] = [self._fragment([], "no value", ())]
        self.chains = 0

    def _fragment(self, triples, label, traits) -> _Fragment:
        return {"triples": frozenset(triples), "traits": frozenset(traits), "label": label,
                "expression_path": self.at}

    def on(self, path, values) -> Optional[List[tuple]]:
        """The triples putting ``values`` on ``path``, or None if a literal cannot end it."""
        if not path["steps"] or (any(isinstance(v, Literal) for v in values) and not _literal_ok(path)):
            return None
        triples = []
        for value in values:
            self.chains += 1
            triples += _chain(path, value, self.tag, self.chains)
        return triples

    def add(self, label, triples, extra=(), traits=()):
        if triples is not None:
            self.fragments.append(self._fragment([*triples, *extra], label, traits))


def _outsider(literal: SemanticLiteral) -> Literal:
    """A value of the literal's datatype that is not the literal."""
    lexical, datatype = literal["lexical_form"], literal["datatype"]
    term = semantic_term(literal)
    candidates = {"INTEGER": ["999999", "-999999"], "DECIMAL": ["999999.5", "-999999.5"],
                  "BOOLEAN": ["false", "true"], "DATE": ["1900-01-01", "1901-01-01"],
                  "DATETIME": ["1900-01-01T00:00:00", "1901-01-01T00:00:00"]}.get(datatype, [])
    for candidate in candidates + [lexical + "-outsider"]:
        if candidate != lexical:
            return Literal(candidate, datatype=term.datatype, normalize=False)
    return Literal("outsider")


def _variant(literal: SemanticLiteral) -> Literal:
    """Another term with the same lexical meaning: not sameTerm, so not equal under the IR."""
    lexical, datatype = literal["lexical_form"], literal["datatype"]
    if datatype == "STRING":
        return _typed(lexical, XSD.string)
    if datatype == "INTEGER":
        return _typed(("-0" + lexical[1:]) if lexical.startswith("-") else "0" + lexical, XSD.integer)
    if datatype == "DECIMAL":
        return _typed(lexical + ("0" if "." in lexical else ".0"), XSD.decimal)
    if datatype == "BOOLEAN":
        return _typed({"true": "1", "false": "0"}.get(lexical, lexical), XSD.boolean)
    return Literal(lexical)  # a date or dateTime written as a plain string


def _range_values(literal: SemanticLiteral, limitations) -> List[Tuple[str, List, Tuple[str, ...]]]:
    """Values around a literal bound: below, at, above, incomparable, mixed."""
    lexical, datatype = literal["lexical_form"], literal["datatype"]
    try:
        if datatype in ("INTEGER", "DECIMAL"):
            bound = Decimal(lexical)
            if bound == bound.to_integral_value():
                below, at, above = (_int(int(bound) + d) for d in (-1, 0, 1))
            else:
                below, at, above = (_typed(str(bound + d), XSD.decimal) for d in (-1, 0, 1))
            return [("below the bound", [below]), ("at the bound", [at]), ("above the bound", [above]),
                    ("half above the bound", [_typed(str(bound + Decimal("0.5")), XSD.decimal)]),
                    ("a string", [Literal("abc")]),
                    ("a date against a numeric bound", [_typed("2026-01-01", XSD.date)],
                     ("date_value_against_numeric_bound",)),
                    ("below and above", [below, above])]
        if datatype == "DATE":
            day = date.fromisoformat(lexical)
            below, at, above = (_typed((day + timedelta(days=d)).isoformat(), XSD.date) for d in (-1, 0, 1))
            return [("the day before", [below]), ("the same day", [at]), ("the day after", [above]),
                    ("a dateTime that day", [_typed(f"{lexical}T00:00:00", XSD.dateTime)]),
                    ("a string", [Literal("x")]), ("before and after", [below, above])]
        if datatype == "DATETIME":
            moment = datetime.fromisoformat(lexical)
            below, at, above = (_typed((moment + timedelta(seconds=d)).isoformat(), XSD.dateTime)
                                for d in (-1, 0, 1))
            return [("a second before", [below]), ("the same instant", [at]), ("a second after", [above]),
                    ("a date", [_typed(moment.date().isoformat(), XSD.date)], ("date_value_against_datetime_bound",)),
                    ("a string", [Literal("x")]),
                    ("before and after", [below, above])]
        if datatype == "BOOLEAN":
            return [("true", [_typed("true", XSD.boolean)]), ("false", [_typed("false", XSD.boolean)]),
                    ("a string", [Literal("x")])]
        shorter = [("a shorter string", [Literal(lexical[:-1])])] if lexical else []
        return [("the same string", [Literal(lexical)]), ("a longer string", [Literal(lexical + "a")]), *shorter,
                ("the same xsd:string", [_typed(lexical, XSD.string)]), ("an integer", [_int(1)])]
    except (InvalidOperation, ValueError, OverflowError):  # no adjacent value (9999-12-31, 4300 digits): not tested
        limitations.append({"code": "unparsable_bound",
                            "detail": f"the bound {lexical[:40]!r} is not a {datatype} the oracle can order"})
        return [("a string", [Literal("x")])]


_GOOD = {"STRING": "text", "INTEGER": "12", "DECIMAL": "1.5", "BOOLEAN": "true", "DATE": "2026-01-01",
         "DATETIME": "2026-01-01T10:00:00", "FLOAT": "1.5", "DOUBLE": "1.5E0", "ANY_URI": "https://example.org/doc"}
# The nearest other datatype: FLOAT and DOUBLE each other's, ANY_URI the same URI as an xsd:string, LANG_STRING the
# same text as an xsd:string.
_WRONG = {"STRING": _int(1), "INTEGER": _typed("1.5", XSD.decimal), "DECIMAL": _int(1),
          "BOOLEAN": _int(1), "DATE": _typed("2026-01-01T10:00:00", XSD.dateTime),
          "DATETIME": _typed("2026-01-01", XSD.date), "FLOAT": _typed("1.5", XSD.double),
          "DOUBLE": _typed("1.5", XSD.float), "ANY_URI": _typed("https://example.org/doc", XSD.string),
          "LANG_STRING": _typed("text", XSD.string)}


def _datatype_values(datatype: str) -> List[Tuple[str, List, Tuple[str, ...]]]:
    iri = XSD.string if datatype == "STRING" else URIRef(VALUE_DATATYPE_IRIS[datatype])
    good = Literal(_GOOD[datatype]) if datatype == "STRING" else Literal("text", lang="es") \
        if datatype == "LANG_STRING" else _typed(_GOOD[datatype], iri)
    rows = [("a well-formed value", [good]), ("another datatype", [_WRONG[datatype]]),
            ("a plain string", [Literal("x")]), ("a language-tagged string", [Literal("x", lang="en")]),
            ("well-formed and another datatype", [good, _WRONG[datatype]])]
    if datatype == "STRING":
        rows.append(("an xsd:string", [_typed("text", XSD.string)]))
    if datatype in ("FLOAT", "DOUBLE"):  # a special value of the lexical space, well formed
        rows.append(("the special value INF", [_typed("INF", iri)]))
    if datatype == "ANY_URI":  # the URI as a plain string, and as an IRI node (no literal: never an xsd:anyURI)
        rows += [("the URI as a plain string", [Literal(_GOOD[datatype])]),
                 ("the URI as an IRI node", [URIRef(_GOOD[datatype])])]
    ill = {"INTEGER": [("1x", ())], "DECIMAL": [("abc", ())], "DATETIME": [("x", ())],
           "DATE": [("abc", ()), ("2026-13-01", ())], "FLOAT": [("abc", ())],
           "DOUBLE": [("abc", ())]}.get(datatype, [])
    rows += [(f"the ill-typed {lexical!r}", [_typed(lexical, iri)], traits) for lexical, traits in ill]
    if datatype == "BOOLEAN":  # as rdflib parses it from data: "false", flagged ill-typed
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = Literal("maybe", datatype=XSD.boolean)
        rows.append(("the ill-typed 'maybe', as rdflib parses it", [parsed], ("normalized_ill_typed_boolean",)))
    return rows


def _leaf_fragments(node: SemanticExpression, at: str, limitations) -> List[_Fragment]:
    built = _Builder(at)
    kind, path = node["kind"], node.get("path", {"steps": []})
    t = built.tag

    def values(rows, on=None):
        for row in rows:
            label, terms, traits = (*row, ()) if len(row) == 2 else row
            built.add(label, built.on(on or path, terms), traits=traits)

    if kind == "CARDINALITY":
        low, high = node.get("min_count"), node.get("max_count")
        counts = sorted({n for bound in (low, high) if bound is not None for n in (bound - 1, bound, bound + 1)
                         if n > 0})
        if counts and counts[-1] > MAX_WITNESS_VALUES:
            limitations.append({"code": "witness_limit",
                                "detail": f"{at}: a count above the {MAX_WITNESS_VALUES} witness values a case may hold "
                                          f"is not tested"})
            counts = [n for n in counts if n <= MAX_WITNESS_VALUES]
        values([(f"{n} distinct values", [_iri(f"{t}-v{j}") for j in range(n)]) for n in counts])
    elif kind == "VALUE_TYPE" and node["value_kind"] == "CLASS":
        cls = URIRef(node["class_iri"])
        sub, other = _iri(f"{t}-Sub"), _iri(f"{t}-Other")
        if not path["steps"]:  # the focus itself
            built.add("the focus is an instance", [(_FOCUS, RDF.type, cls)])
            built.add("the focus is a subclass instance", [(_FOCUS, RDF.type, sub), (sub, RDFS.subClassOf, cls)])
            built.add("the focus has another class", [(_FOCUS, RDF.type, other)])
        else:
            a, b = _iri(f"{t}-a"), _iri(f"{t}-b")
            built.add("an instance", built.on(path, [a]), [(a, RDF.type, cls)])
            built.add("a subclass instance", built.on(path, [a]), [(a, RDF.type, sub), (sub, RDFS.subClassOf, cls)])
            built.add("an instance of another class", built.on(path, [a]), [(a, RDF.type, other)])
            built.add("an untyped node", built.on(path, [a]))
            built.add("a literal", built.on(path, [Literal("x")]))
            built.add("an instance and another", built.on(path, [a, b]), [(a, RDF.type, cls), (b, RDF.type, other)])
    elif kind == "VALUE_TYPE" and node["value_kind"] == "NODE_KIND":
        i, b = _iri(f"{t}-i"), BNode(f"{t}b")
        values([("an IRI", [i]), ("a blank node", [b]), ("a plain literal", [Literal("x")]),
                ("a typed literal", [_int(1)]), ("a language-tagged literal", [Literal("x", lang="en")]),
                ("an xsd:anyURI literal", [_typed("https://example.org/doc", XSD.anyURI)]),
                ("an IRI and a literal", [i, Literal("x")]), ("an IRI and a blank node", [i, b]),
                ("a blank node and a literal", [b, Literal("x")])])
    elif kind == "VALUE_TYPE":
        values(_datatype_values(node["datatype"]) + [("an IRI", [_iri(f"{t}-i")]), ("a blank node", [BNode(f"{t}b")])])
    elif kind == "CLOSED":
        _closed_fragments(built, node, limitations)
    elif kind == "VALUE_IN":
        members = [semantic_term(v) for v in node["values"]]
        # Outsiders and variants come from the first literal member; with IRI
        # members only, the outsider is an IRI and no literal variant exists.
        literal = next((v for v in node["values"] if not is_iri_value(v)), None)
        iris = [m for m in members if isinstance(m, URIRef)]
        outsider = _outsider(literal) if literal else _iri(f"{t}-o")
        rows = [("a member", members[:1]), ("every member", members), ("a non-member", [outsider]),
                ("a member and a non-member", [members[0], outsider])]
        if literal:
            rows.append(("another term for a member", [_variant(literal)]))
        rows.append(("an IRI", [_iri(f"{t}-i")]))
        if iris:
            rows += [("an IRI member and another IRI", [iris[0], _iri(f"{t}-i")]),
                     ("an IRI member written as a string", [Literal(str(iris[0]))])]
        values(rows)
    elif kind == "REQUIRED_VALUE":
        required = semantic_term(node["value"])
        if is_iri_value(node["value"]):
            other = _iri(f"{t}-o")
            extra = [("the IRI written as a string", [Literal(str(required))])]
        else:
            other = _outsider(node["value"])
            extra = [("another term for it", [_variant(node["value"])]), ("an IRI", [_iri(f"{t}-i")])]
        values([("the required value", [required]), ("another value", [other]),
                ("the required value and another value", [required, other]), *extra])
    elif kind == "STRING_FORM":
        rows: List[tuple] = [("a blank node", [BNode(f"{t}b")]), ("an IRI", [_iri(f"{t}-i")])]
        example = "a"
        if "pattern" in node:
            try:
                example = _regex_example(node["pattern"])
                pattern_ok = True
            except _WitnessTooLarge as reason:
                limitations.append({"code": "witness_limit",
                                    "detail": f"{at}: the pattern's witness is not built ({reason}); its strings are "
                                              f"not tested"})
                pattern_ok = False
            except RecursionError:
                limitations.append({"code": "witness_unsupported_pattern",
                                    "detail": f"{at}: the pattern nests too deeply to derive a witness; its strings are "
                                              f"not tested"})
                pattern_ok = False
            except _NotPortable as reason:
                limitations.append({"code": "witness_unsupported_pattern",
                                    "detail": f"{at}: the pattern {node['pattern']!r} leaves the portable regex "
                                              f"subset ({reason}); its strings are not tested"})
                pattern_ok = False
            if not pattern_ok:
                values(rows[:1])
                return built.fragments
            misses = [s for s in ("", "!", example + "!", "!" + example, example[:-1], "~~~", "0", "a")
                      if re.search(node["pattern"], s) is None]
            rows += [("a matching string", [Literal(example)])]
            if misses:
                rows += [("a non-matching string", [Literal(misses[0])]),
                         ("a matching and a non-matching string", [Literal(example), Literal(misses[0])])]
        base = example or "a"
        lengths = sorted({n for key in ("min_length", "max_length") if key in node
                          for n in (node[key] - 1, node[key], node[key] + 1) if n >= 0})
        if lengths and lengths[-1] > MAX_WITNESS_STRING:
            limitations.append({"code": "witness_limit",
                                "detail": f"{at}: a string longer than the {MAX_WITNESS_STRING} characters a witness "
                                          f"may hold is not tested"})
            lengths = [n for n in lengths if n <= MAX_WITNESS_STRING]
        rows += [(f"a string of length {n}", [Literal((base * (n // len(base) + 1))[:n])]) for n in lengths]
        rows += [("an integer", [_int(123)])]
        values(rows)
    elif kind == "COMPARISON" and "right_literal" in node:
        literal = node["right_literal"]
        if node["operator"] in ("=", "!="):
            term = semantic_term(literal)
            values([("the literal", [term]), ("another term for it", [_variant(literal)]),
                    ("another value", [_outsider(literal)]), ("the literal and another value", [term, _outsider(literal)]),
                    ("an IRI", [_iri(f"{t}-i")])])
        else:
            values(_range_values(literal, limitations) + [("an IRI", [_iri(f"{t}-i")])])
    elif kind == "COMPARISON":
        _pair_fragments(built, node)
    else:
        raise ValueError(f"no cases for expression kind {kind!r}")
    return built.fragments


def _closed_fragments(built: _Builder, node: SemanticExpression, limitations):
    """The node's own outgoing properties: declared, ignored, unexpected (a property neither lists), rdf:type, and
    an incoming unexpected one (which closedness ignores)."""
    t = built.tag
    declared = [URIRef(p) for p in node["declared_properties"]]
    ignored = [URIRef(p) for p in node["ignored_properties"]]
    unexpected, value = _iri(f"{t}-unexpected"), _iri(f"{t}-v")
    if declared:
        built.add("one declared property", [(_FOCUS, declared[0], value)])
        if len(declared) > MAX_WITNESS_VALUES:
            limitations.append({"code": "witness_limit",
                                "detail": f"{built.at}: a node using all {len(declared)} declared properties is above "
                                          f"the {MAX_WITNESS_VALUES} witness values a case may hold; not tested"})
        else:
            built.add("every declared property", [(_FOCUS, p, _iri(f"{t}-v{k}")) for k, p in enumerate(declared)])
        built.add("a declared property twice, one a literal", [(_FOCUS, declared[0], value),
                                                               (_FOCUS, declared[0], Literal("x"))])
        built.add("a declared and an unexpected property", [(_FOCUS, declared[0], value), (_FOCUS, unexpected, value)])
    if ignored:
        built.add("an ignored property", [(_FOCUS, ignored[0], value)])
        built.add("an ignored and an unexpected property", [(_FOCUS, ignored[0], value), (_FOCUS, unexpected, value)])
    if declared and ignored:
        built.add("a declared and an ignored property", [(_FOCUS, declared[0], value), (_FOCUS, ignored[0], value)])
    built.add("an unexpected property", [(_FOCUS, unexpected, Literal("x"))])
    if RDF.type not in declared and RDF.type not in ignored:
        built.add("an rdf:type, neither declared nor ignored", [(_FOCUS, RDF.type, _iri(f"{t}-C"))])
    built.add("an incoming unexpected property", [(_iri(f"{t}-s"), unexpected, _FOCUS)])


def _pair_fragments(built: _Builder, node: SemanticExpression):
    """Path against path: either side empty, single and multiple pairs, mixed types."""
    left, right, t = node["path"], node["right_path"], built.tag
    x, y, z = (_iri(f"{t}-{n}") for n in "xyz")

    def pair(label, lefts, rights, traits=()):
        a, b = built.on(left, lefts), built.on(right, rights)
        if a is not None and b is not None:
            built.add(label, a + b, traits=traits)

    pair("left only", [x], [])
    pair("right only", [], [x])
    if node["operator"] in ("=", "!="):
        pair("one shared node", [x], [x])
        pair("two different nodes", [x], [y])
        pair("the same two nodes on both sides", [x, y], [x, y])
        pair("disjoint sets", [x], [y, z])
        pair("overlapping sets", [x, y], [y, z])
        pair("1 and 1.0 (different terms)", [_int(1)], [_typed("1.0", XSD.decimal)])
        pair("1 and 1", [_int(1)], [_int(1)])
        return
    pair("left only (number)", [_int(1)], [])
    pair("right only (number)", [], [_int(1)])
    for label, lefts, rights in (("1 and 2", [1], [2]), ("2 and 2", [2], [2]), ("3 and 2", [3], [2]),
                                 ("{1, 3} and 2", [1, 3], [2]), ("1 and {2, 3}", [1], [2, 3]),
                                 ("{1, 2} and {3, 4}", [1, 2], [3, 4]), ("{3, 4} and {1, 2}", [3, 4], [1, 2])):
        pair(label, [_int(n) for n in lefts], [_int(n) for n in rights])
    pair("a string and a number", [Literal("a")], [_int(2)])
    pair("two strings", [Literal("a")], [Literal("b")])
    pair("an IRI and a number", [x], [_int(2)])
    pair("two IRIs", [x], [y], ("iri_pair_in_path_ordering",))
    pair("two dates", [_typed("2026-01-01", XSD.date)], [_typed("2026-02-01", XSD.date)])
    pair("a date and a dateTime", [_typed("2026-01-01", XSD.date)], [_typed("2026-02-01T00:00:00", XSD.dateTime)],
         ("date_against_datetime_path_pair",))


# -- combining fragments through the logic -----------------------------------------------------

def _graph(triples, target: Optional[TargetSpec]) -> Graph:
    """The triples, with the focus made a focus node of ``target`` (None: a value inside an EVERY_VALUE, which
    is no focus node and gets no membership triple)."""
    graph = Graph()
    for triple in triples:
        graph.add(triple)
    if target is not None:
        for triple in focus_membership_triples(_FOCUS, target, graph):
            graph.add(triple)
    return graph


def _representatives(node, fragments: List[_Fragment], target: TargetSpec) -> List[_Fragment]:
    """Up to three trait-free fragments of an operand: one satisfying it, the
    empty one if it violates it, one non-empty violating it."""
    plain = [f for f in fragments if not f["traits"]]
    verdicts = [(f, holds(node, _graph(f["triples"], target), _FOCUS)) for f in plain]
    chosen = [next((f for f, ok in verdicts if ok), None),
              next((f for f, ok in verdicts if not ok and not f["triples"]), None),
              next((f for f, ok in verdicts if not ok and f["triples"]), None)]
    return [f for f in chosen if f is not None] or plain[:1]


def _fragments(node: SemanticExpression, at: str, target: Optional[TargetSpec], limitations,
               bounds: Optional[list] = None) -> List[_Fragment]:
    if node["kind"] == "LOGICAL":
        children = [(o, f"{at}.operands[{n}]") for n, o in enumerate(node["operands"])]
    elif node["kind"] == "IF_THEN":
        children = [(node["condition"], f"{at}.condition"), (node["consequence"], f"{at}.consequence")]
    elif node["kind"] == "EVERY_VALUE":
        return _every_value_fragments(node, at, limitations, bounds)
    else:
        return _leaf_fragments(node, at, limitations)
    child_fragments = [_fragments(child, path, target, limitations, bounds) for child, path in children]
    reps = [_representatives(child, fragments, target) for (child, _), fragments in zip(children, child_fragments)]
    base = frozenset().union(*(r[0]["triples"] for r in reps)) if reps else frozenset()

    # The size is computed, never enumerated; combinations are generated lazily and stop at MAX_CASES kept cases, so a
    # wide AND neither materializes its product nor builds cases it would discard. When the one-at-a-time
    # variations could exceed MAX_CASES they are generated breadth-first — every operand varied once before any operand
    # twice — so a binding bound drops the least informative cases first; each candidate keeps its index in the
    # original order, and a generation the bound did not stop is put back in that order (the same cases, labels and
    # order as without the bound).
    breadth_first = 1 + sum(len(r) - 1 for r in reps) > MAX_CASES
    offsets = list(itertools.accumulate((len(r) - 1 for r in reps), initial=1))

    def combinations():
        if math.prod(len(r) for r in reps) <= MAX_COMBINATIONS:
            yield from ((n, None, combo) for n, combo in enumerate(itertools.product(*reps)))
            return
        # every operand at its first representative, then one operand varied at a time
        yield 0, None, tuple(r[0] for r in reps)
        if breadth_first:
            for k in range(1, max(len(r) for r in reps)):
                for n, options in enumerate(reps):
                    if k < len(options):
                        yield offsets[n] + k - 1, n, tuple(options[k] if j == n else r[0] for j, r in enumerate(reps))
            return
        for n, options in enumerate(reps):
            for k, rep in enumerate(options[1:], 1):
                yield offsets[n] + k - 1, n, tuple(rep if j == n else r[0] for j, r in enumerate(reps))

    found, oversized, stopped, varied = {}, False, False, set()  # triples -> (original index, fragment)

    def keep(index, fragment):
        known = found.get(fragment["triples"])
        if known is None or index < known[0]:  # the case as its first occurrence in the original order names it
            found[fragment["triples"]] = (index, fragment)

    combined = math.prod(len(r) for r in reps) if math.prod(len(r) for r in reps) <= MAX_COMBINATIONS \
        else offsets[-1]
    for index, operand, combo in combinations():
        if len(found) >= MAX_CASES:
            stopped = True
            break
        if sum(len(f["triples"]) for f in combo) > MAX_CASE_TRIPLES:
            oversized = True
            continue
        triples = frozenset().union(*(f["triples"] for f in combo))
        if triples != base:  # A variation is coverage only when it changes the data
            varied |= {n for n, r in enumerate(reps) if combo[n] is not r[0]} if operand is None else {operand}
        keep(index, {"triples": triples, "traits": frozenset(), "label": " | ".join(f["label"] for f in combo),
                     "expression_path": at})
    # Every operand fragment alone (the others without values), traits included.
    for offset, fragment in enumerate(f for fragments in child_fragments for f in fragments):
        if len(found) >= MAX_CASES:
            stopped = True
            break
        if len(fragment["triples"]) > MAX_CASE_TRIPLES:
            oversized = True
            continue
        keep(combined + offset, fragment)
    entries = list(found.values())
    if not stopped:
        entries.sort(key=lambda entry: entry[0])
    unique = [fragment for _, fragment in entries]
    if oversized:
        limitations.append({"code": "witness_limit", "detail": f"{at}: a combination of more than {MAX_CASE_TRIPLES} "
                                                               f"witness triples is not built"})
    if stopped:  # The case bound left candidate cases unbuilt — never silently
        unvaried = [n for n, r in enumerate(reps) if len(r) > 1 and n not in varied]
        if unvaried:
            limitations.append({"code": "case_limit", "detail": f"{at}: the case bound ({MAX_CASES}) leaves "
                                                                f"{len(unvaried)} operand(s) with no case varying them "
                                                                f"(first: operands[{unvaried[0]}])"})
        elif bounds is not None:
            bounds.append({"code": "case_bound_reached", "detail": f"{at}: the case bound ({MAX_CASES}) was reached; "
                                                                   f"every operand is varied by some case"})
    return unique[:MAX_CASES]


# -- EVERY_VALUE: a condition's own cases, placed on the values of a path ------------------------------------------

class _ValueOption(TypedDict):
    """One value an EVERY_VALUE path may reach: ``term`` (``_FOCUS`` standing for a fresh node the triples
    describe), the triples around it (walked from it), and the condition's verdict on it alone."""
    label: str
    term: object
    triples: FrozenSet[tuple]
    traits: FrozenSet[str]
    source: str
    holds: bool


def _here_terms(node, at: str) -> List[Tuple[str, str, List, Tuple[str, ...]]]:
    """The terms the condition's tests of the value itself (VALUE_TYPE with an empty path, through LOGICAL and
    IF_THEN, not into a nested EVERY_VALUE) discriminate: (source, label, [term], traits). The value may be a
    literal or a blank node there, which a fragment anchored on a node cannot be."""
    kind, found = node["kind"], []
    if kind == "LOGICAL":
        for n, operand in enumerate(node["operands"]):
            found += _here_terms(operand, f"{at}.operands[{n}]")
    elif kind == "IF_THEN":
        found += _here_terms(node["condition"], f"{at}.condition") + _here_terms(node["consequence"], f"{at}.consequence")
    elif kind == "VALUE_TYPE" and not node["path"]["steps"] and node["value_kind"] == "DATATYPE":
        found += [(at, *((*row, ()) if len(row) == 2 else row)) for row in _datatype_values(node["datatype"])
                  if len(row[1]) == 1]
    elif kind == "VALUE_TYPE" and not node["path"]["steps"] and node["value_kind"] == "NODE_KIND":
        found += [(at, label, [term], ()) for label, term in (
            ("a blank node", BNode("evb")), ("a plain literal", Literal("x")), ("a typed literal", _int(1)),
            ("a language-tagged literal", Literal("x", lang="en")))]
    return found


def _relocated(triples, anchor, k: int):
    """A fragment's triples with ``_FOCUS`` replaced by ``anchor`` and every other local node made the k-th
    value's own (two values never share a node)."""
    def term(value):
        if value == _FOCUS:
            return anchor
        if isinstance(value, URIRef) and value.startswith(_LOCAL):
            return URIRef(f"{value}-e{k}")
        if isinstance(value, BNode):
            return BNode(f"{value}e{k}")
        return value
    return [tuple(term(v) for v in triple) for triple in triples]


def _every_value_fragments(node: SemanticExpression, at: str, limitations,
                           bounds: Optional[list] = None) -> List[_Fragment]:
    """No value; each discriminating value alone; a satisfying and a violating value together; two satisfying
    values from different tests of the condition together (a per-value OR is not an OR of universals)."""
    built = _Builder(at)
    condition, inner = node["condition"], f"{at}.condition"
    options: List[_ValueOption] = []
    oversized: List[str] = []
    for fragment in _fragments(condition, inner, None, limitations, bounds):
        options.append({"label": fragment["label"], "term": _FOCUS, "triples": fragment["triples"],
                        "traits": fragment["traits"], "source": fragment["expression_path"],
                        "holds": holds(condition, _graph(fragment["triples"], None), _FOCUS)})
    for source, label, terms, traits in _here_terms(condition, inner):
        options.append({"label": label, "term": terms[0], "triples": frozenset(), "traits": frozenset(traits),
                        "source": source, "holds": holds(condition, Graph(), terms[0])})

    def place(chosen, label):
        triples, traits = [], set()
        for k, option in enumerate(chosen):
            term = _iri(f"{built.tag}-e{k}") if option["term"] == _FOCUS else option["term"]
            chain = built.on(node["path"], [term])
            if chain is None:  # a literal cannot end this path (empty, or ending in an inverse step)
                return
            triples += chain + _relocated(option["triples"], term, k)
            traits |= option["traits"]
        if len(triples) > MAX_CASE_TRIPLES:
            oversized.append(label)
            return
        built.add(label, triples, traits=traits)

    # The pairs first: like a logical combination, the placements stop at MAX_CASES, and the pairs are what tells a
    # per-value condition from one decided once for all the values.
    satisfying = [o for o in options if o["holds"] and not o["traits"]]
    violating = [o for o in options if not o["holds"] and not o["traits"]]
    first_by_source: Dict[str, _ValueOption] = {}
    for option in satisfying:
        first_by_source.setdefault(option["source"], option)
    sources = list(first_by_source.values())
    if satisfying and violating:
        place([satisfying[0], violating[0]], f"two values: {satisfying[0]['label']} | {violating[0]['label']}")
    for a, b in itertools.combinations(sources[:4], 2):
        place([a, b], f"two values: {a['label']} | {b['label']}")
    if len(sources) < 2 and len(satisfying) >= 2:
        place(satisfying[:2], f"two values: {satisfying[0]['label']} | {satisfying[1]['label']}")
    singles = []  # where each option's own placement landed (its index among the placements), by option
    for option in options:
        before = len(built.fragments)
        place([option], f"one value: {option['label']}")
        singles.append(before if len(built.fragments) > before else None)
    if oversized:
        limitations.append({"code": "witness_limit", "detail": f"{at}: a value placement of more than "
                                                               f"{MAX_CASE_TRIPLES} witness triples is not built"})
    if len(built.fragments) > MAX_CASES:  # placements beyond the case bound — never silently
        lost = [n for n, index in enumerate(singles) if index is not None and index >= MAX_CASES]
        if lost:
            limitations.append({"code": "case_limit", "detail": f"{at}: the case bound ({MAX_CASES}) leaves "
                                                                f"{len(lost)} value option(s) with no case of their own"})
        elif bounds is not None:
            bounds.append({"code": "case_bound_reached", "detail": f"{at}: the case bound ({MAX_CASES}) was reached; "
                                                                   f"every value option has a case"})
    return built.fragments[:MAX_CASES]


def _rename(term, case_id: str):
    if isinstance(term, URIRef) and term.startswith(_LOCAL):
        return URIRef(f"{CASE_NAMESPACE}{case_id}/{term[len(_LOCAL):]}")
    if isinstance(term, BNode):
        return BNode(f"{case_id.replace('-', '')}{term}")
    return term


def generate_semantic_cases(constraint: SemanticConstraint, target: TargetSpec) -> SemanticCaseSet:
    """The discriminating cases of a grounded constraint, each with its expected
    outcome by ``holds``. Every case has its own node names and its focus is
    made a focus node of ``target`` (``focus_membership_triples``); the focus
    is the case's own node too, except for a NODE target, whose one focus node
    is the target IRI in every case."""
    limitations: List[Dict[str, str]] = []
    bounds: List[Dict[str, str]] = []  # The case bound reached without leaving an operand untested (non-blocking)
    expression = constraint["expression"]
    cases: List[SemanticValidationCase] = []
    for n, fragment in enumerate(_fragments(expression, "$", target, limitations, bounds)):
        case_id = f"case-{n:02d}"
        graph = Graph()
        focus = focus_node(target, _rename(_FOCUS, case_id))
        for triple in _graph(fragment["triples"], target):
            graph.add(tuple(focus if term == _FOCUS else _rename(term, case_id) for term in triple))
        cases.append({"case_id": case_id, "description": fragment["label"], "data_graph": graph,
                      "focus_node": focus, "expected_conforms": holds(expression, graph, focus),
                      "expression_path": fragment["expression_path"], "traits": fragment["traits"]})
    return {"cases": cases, "limitations": limitations, **({"bounds": bounds} if bounds else {})}


def _copy(graph: Graph) -> Graph:
    copy = Graph()
    copy += graph
    return copy


def execute_semantic_cases(cases: List[SemanticValidationCase], shapes_graph: Graph) -> Tuple[Dict[str, bool], Graph]:
    """Whether each case's focus conforms to the shapes, and the validation
    report: one pySHACL run over all cases together when each has its own
    focus node, one run per case when they share one (a NODE target).
    pySHACL gets copies: it adds triples to the graphs it reads. Raises
    whatever pySHACL raises."""
    shared = len({case["focus_node"] for case in cases}) < len(cases)
    groups = [[case] for case in cases] if shared else [cases]
    conforms, report = {}, Graph()
    for group in groups:
        data = Graph()
        for case in group:
            data += case["data_graph"]
        _, group_report, _ = validate(data, shacl_graph=_copy(shapes_graph))
        violating = set(group_report.objects(None, SH.focusNode))
        conforms.update((case["case_id"], case["focus_node"] not in violating) for case in group)
        report += group_report
    return conforms, report
