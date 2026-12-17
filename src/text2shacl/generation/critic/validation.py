"""What the constraint critic's answers are checked against, and how its cases run.

Pure and neutral (no agent is imported): reading a behavioural case and an
axis review against the verified evidence; materializing a case as an RDF
graph built by code — local nodes in a reserved namespace, literals exactly
as written, the focus typed with the authoritative target —; running the real
artifact on it with pySHACL; deciding the critique by code; the contract for
when a validated artifact counts as approved, for every generation mode; when
an artifact may be corrected; and re-deciding a critique, without a model, for
a corrected artifact (the same frozen cases and reviews).

APPROVED means "passed an independent semantic review and discriminating
behavioural cases", never "proven equivalent for every RDF graph".
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from typing import Dict, List, Optional, Tuple

from pyshacl import validate
from rdflib import RDF, RDFS, SH, Graph, Literal, URIRef

from text2shacl.text.comparators import (
    boundary_obligations,
    obligation_text,
)
from text2shacl.generation.sparql.compiler import artifact_query
from text2shacl.generation.direct_sparql.synthesis import decided_iris, decided_required_iris
from text2shacl.shacl.profiles import PROFILE_LAYER, PROFILE_TERMINAL, PROFILE_VIOLATION
from text2shacl.shacl.target_specs import (
    focus_membership_triples,
    focus_node,
    target_spec,
)
from text2shacl.workflows.state import (
    CASE_ROLES,
    CRITIC_AXES,
    IR_FREE_MODE,
    VALUE_DATATYPE_IRIS,
    CriticAxisReview,
    CriticBehavioralCase,
    CriticCaseResult,
    TargetSpec,
)

FOCUS = "focus"
CRITIC_NAMESPACE = "urn:text2shacl:critic:"  # nominal identity in Critic/Corrector payloads
# What approval needs from the cases (after materialization).
REQUIRED_ROLES = ("ABSENCE", "SATISFYING", "VIOLATING", "DISCRIMINATING")
MIN_CASES, MAX_CASES, MAX_TRIPLES = 3, 12, 40
# The 10 datatypes of the current IR (VALUE_DATATYPE_IRIS), never the six historical literal ones: a case
# holds data as data holds it (an xsd:float, an xsd:anyURI, a tagged rdf:langString).
CASE_DATATYPES = frozenset(VALUE_DATATYPE_IRIS.values())
LANG_STRING_IRI = VALUE_DATATYPE_IRIS["LANG_STRING"]
# Axes every constraint has; at most two of the others may be NOT_APPLICABLE.
NEVER_NOT_APPLICABLE = ("TARGET", "PATHS", "QUANTIFICATION", "EXISTENCE", "ADDED_CONDITIONS", "CONDITION_COVERAGE")

MAX_NOT_APPLICABLE = 5
IR_MODES = ("COMPILED_CORE", "COMPILED_SPARQL")
# The generation modes with no deterministic semantic oracle: STRUCTURALLY_VERIFIED at most, approved only by an
# approving critique of the exact artifact (a direct synthesis; an IR-free generation, ablation workflows only).
CRITIC_REVIEWED_MODES = ("SYNTHESIZED_FROM_REQUIREMENT", IR_FREE_MODE)
_LOCAL = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
_CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_LANGUAGE = re.compile(r"^[A-Za-z]{1,8}(-[A-Za-z0-9]{1,8})*$")
_NOT_PREDICATES = ("Class", "Datatype")


class CriticInputError(Exception):
    """A critic answer that breaks its contract (the agent asks once more)."""

    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.type = error_type


class CaseEvidence:
    """What a critic answer may rest on: the constraint text, the context's facts
    and entity kinds (evidence), the IRIs it may name (authorized terms) and
    those it may name as values only."""

    def __init__(self, text: str, context, authorized, meaning=None, values=()):
        self.text = " ".join(text.split())
        self.folded = _fold(self.text)
        self.facts = {fact["fact_id"] for fact in context["facts"]}
        self.kinds = {entity["iri"]: entity["kind"] for entity in context["entities"]}
        self.authorized = set(authorized)
        # IRIs a case may use as a value only (a triple's object, never its predicate or a class): supplementary
        # IRIs, kept apart from the ontology terms.
        self.values = set(values)
        # The decided meaning's boundary obligations (each threshold, with what it measures): each needs a BOUNDARY
        # case of its own kind.
        expression = (meaning or {}).get("expression")
        value_properties = [iri for iri, kind in self.kinds.items() if kind == "DatatypeProperty"]
        self.obligations = boundary_obligations(expression, value_properties) if expression else []
        # The classes a case may type a node with: the ones the decided meaning tests (its terms, its focus). A class
        # that is only a property's domain or range is evidence, never a condition; the focus's own typing is added
        # by code. None without a decided meaning (nothing to compare with).
        self.decided_types = (decided_required_iris(meaning) | {meaning["focus"]["entity_iri"]}) \
            if meaning and meaning.get("focus") else None
        # Every IRI the decided meaning names (its terms are authorized upstream; its IRI values are values).
        self.decided_iris = set(decided_iris(meaning)) if meaning else set()


def _fail(error_type: str, message: str):
    raise CriticInputError(error_type, message)


_EDGE_PUNCTUATION = " \t\n\"'`“”‘’.,;:!?()[]{}"


def _fold(text: str) -> str:
    """A text compared as a quote: whitespace collapsed, case ignored, no surrounding punctuation."""
    return " ".join(text.split()).casefold().strip(_EDGE_PUNCTUATION)


class _Errors:
    """The independent problems of one critic answer, reported together in a fixed order."""

    def __init__(self):
        self.items: List[Tuple[str, str]] = []

    def run(self, function, *args):
        try:
            return function(*args)
        except CriticInputError as exc:
            for item in getattr(exc, "problems", None) or [(exc.type, str(exc))]:
                if item not in self.items:
                    self.items.append(item)
            return None

    def add(self, error_type: str, message: str):
        if (error_type, message) not in self.items:
            self.items.append((error_type, message))

    def raise_any(self):
        if not self.items:
            return
        if len(self.items) == 1:
            _fail(*self.items[0])
        error = CriticInputError(self.items[0][0], "this reply has several problems; fix them all in one reply:\n"
                                 + "\n".join(f"- {message}" for _, message in self.items))
        error.problems = list(self.items)
        raise error


def _record(value, keys, where) -> dict:
    if not isinstance(value, dict) or set(value) != set(keys):
        _fail("invalid_schema", f"{where} must be an object with exactly {', '.join(sorted(keys))}")
    return value


def _fields(value, required, optional, where) -> dict:
    """An object with every ``required`` key and no key outside ``required | optional``."""
    if not isinstance(value, dict) or not set(required) <= set(value) <= set(required) | set(optional):
        _fail("invalid_schema", f"{where} must be an object with {', '.join(sorted(required))}"
                                + (f" (optionally {', '.join(sorted(optional))})" if optional else ""))
    return value


def _strings(value, where) -> List[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        _fail("invalid_schema", f"{where} must be a list of strings")
    return list(dict.fromkeys(value))


def read_citations(quotes, fact_ids, evidence: CaseEvidence, where) -> Tuple[List[str], List[str]]:
    """Quotes must be phrases of the constraint text; fact ids must exist."""
    quotes, fact_ids = _strings(quotes, f"{where}.requirement_quotes"), _strings(fact_ids, f"{where}.fact_ids")
    for quote in quotes:
        if not _fold(quote) or _fold(quote) not in evidence.folded:
            _fail("invalid_citation", f"{where}: {quote!r} is not a phrase of the constraint text (quote its exact "
                                      f"words; never a paraphrase, a formula or the decided meaning's wording)")
    unknown = [f for f in fact_ids if f not in evidence.facts]
    if unknown:
        _fail("invalid_citation", f"{where}: no such fact in the context: {', '.join(unknown)}")
    return quotes, fact_ids


def _authorize(iri, cited: List[str], evidence: CaseEvidence, where, predicate: bool, value: bool = False):
    if not isinstance(iri, str):
        _fail("invalid_case", f"{where}: an IRI must be a string")
    if value and iri in evidence.values:
        return  # a supplementary IRI, as the value it is
    if iri in evidence.values:
        _fail("unauthorized_iri", f"{where}: {iri} is a supplementary value: a value of a property, never a property "
                                  f"or a class")
    if iri not in evidence.authorized:
        _fail("unauthorized_iri", f"{where}: {iri} is not an authorized term (a context fact never authorizes one)")
    if predicate and iri not in (str(RDF.type), str(RDFS.subClassOf)) \
            and (evidence.kinds.get(iri) in _NOT_PREDICATES or iri in CASE_DATATYPES):
        _fail("unauthorized_iri", f"{where}: {iri} is not a property")


def _literal(value, where) -> dict:
    data = _record(value, {"lexical_form", "datatype_iri", "language"}, where)
    if not isinstance(data["lexical_form"], str):
        _fail("invalid_case", f"{where}: lexical_form must be a string")
    if data["datatype_iri"] is not None and data["language"] is not None:
        _fail("invalid_case", f"{where}: a literal has a datatype or a language tag, not both")
    if data["datatype_iri"] is not None and data["datatype_iri"] not in CASE_DATATYPES:
        _fail("invalid_case", f"{where}: datatype {data['datatype_iri']!r} is not one of "
                              f"{', '.join(sorted(CASE_DATATYPES))}")
    if data["datatype_iri"] == LANG_STRING_IRI:
        _fail("invalid_case", f"{where}: an rdf:langString literal is written with its language tag (\"language\"), "
                              f"never with a datatype")
    if data["language"] is not None and not (isinstance(data["language"], str) and _LANGUAGE.match(data["language"])):
        _fail("invalid_case", f"{where}: {data['language']!r} is not a language tag")
    return dict(data)


# The datatypes a case literal may name in the compact form, by name (the long form gives the IRI).
_CASE_DATATYPE_NAMES = dict(VALUE_DATATYPE_IRIS)


def _object(value, at: str) -> dict:
    """A case triple's object in the internal (long) form. The compact literal
    {"literal": "20", "datatype": "INTEGER"} (or "language": "en", or neither:
    a plain literal) is completed by code; the long form is accepted as is."""
    if isinstance(value, dict) and isinstance(value.get("literal"), str):
        compact = _fields(value, {"literal"}, {"datatype", "language"}, at)
        datatype, language = compact.get("datatype"), compact.get("language")
        if datatype is not None and datatype not in _CASE_DATATYPE_NAMES:
            _fail("invalid_case", f"{at}: datatype is one of {', '.join(_CASE_DATATYPE_NAMES)}")
        if datatype == "LANG_STRING":  # a tagged string: its language tag is the literal's form
            if language is None:
                _fail("invalid_case", f"{at}: a LANG_STRING literal needs its \"language\" tag")
            datatype = None
        return {"literal": _literal({"lexical_form": compact["literal"],
                                     "datatype_iri": _CASE_DATATYPE_NAMES[datatype] if datatype else None,
                                     "language": language}, f"{at}.literal")}
    if not isinstance(value, dict) or len(value) != 1 or set(value) - {"node", "iri", "literal"}:
        _fail("invalid_case", f"{at}: the object is exactly one of node, iri, literal")
    if "literal" in value:
        return {"literal": _literal(value["literal"], f"{at}.literal")}
    return dict(value)


def read_critic_case(raw, evidence: CaseEvidence, n: int, number: Optional[int] = None) -> CriticBehavioralCase:
    """One case. The model writes only what it decides: the data (triples), the
    expectation, a description, its roles and axes. What code knows is filled in
    by code: an omitted case_id is ``case-<n>``; citations are optional (the
    expectation rests on the decided meaning) and verified when given; the
    predicate "a" is rdf:type; a compact literal is completed."""
    where = f"cases[{n}]"
    data = _fields(raw, {"description", "expected", "roles", "triples", "axes"}, {"case_id", "citations"}, where)
    case_id = data.get("case_id", f"case-{number or n + 1}")
    if not isinstance(case_id, str) or not _CASE_ID.match(case_id):
        _fail("invalid_case", f"{where}: case_id must be letters, digits, _ or - (at most 32)")
    if not isinstance(data["description"], str) or not data["description"].strip():
        _fail("invalid_case", f"{where}: a description is needed")
    if data["expected"] not in ("SHOULD_CONFORM", "SHOULD_VIOLATE"):
        _fail("invalid_case", f"{where}: expected is SHOULD_CONFORM or SHOULD_VIOLATE")
    roles, axes = _strings(data["roles"], f"{where}.roles"), _strings(data["axes"], f"{where}.axes")
    if not roles or set(roles) - set(CASE_ROLES) or not axes or set(axes) - set(CRITIC_AXES):
        details = [f"{a} is a role, not an axis: put it in roles" for a in axes if a in CASE_ROLES] + \
                  [f"{r} is an axis, not a role: put it in axes" for r in roles if r in CRITIC_AXES]
        details += [f"{x!r} is neither a role nor an axis" for x in [*roles, *axes]
                    if x not in CASE_ROLES and x not in CRITIC_AXES]
        if not roles:
            details.append("roles must not be empty")
        if not axes:
            details.append("axes must not be empty")
        _fail("invalid_case", f"{where}: " + "; ".join(details) + f" (roles: {', '.join(CASE_ROLES)}; axes: "
                              f"{', '.join(CRITIC_AXES)})")
    # What the role names mean: a satisfying case conforms, a violating one does not.
    if ("SATISFYING" in roles and data["expected"] != "SHOULD_CONFORM") or \
            ("VIOLATING" in roles and data["expected"] != "SHOULD_VIOLATE"):
        _fail("invalid_case", f"{where}: a SATISFYING case should conform, a VIOLATING one should violate")
    citations = _fields(data.get("citations", {}), set(), {"requirement_quotes", "fact_ids"}, f"{where}.citations")
    quotes, fact_ids = read_citations(citations.get("requirement_quotes", []), citations.get("fact_ids", []),
                                      evidence, where)
    if not isinstance(data["triples"], list) or len(data["triples"]) > MAX_TRIPLES:
        _fail("invalid_case", f"{where}: triples is a list of at most {MAX_TRIPLES}")
    triples = []
    for k, triple in enumerate(data["triples"]):
        at = f"{where}.triples[{k}]"
        triple = _record(triple, {"subject", "predicate_iri", "object"}, at)
        if not isinstance(triple["subject"], str) or not _LOCAL.match(triple["subject"]):
            _fail("invalid_case", f"{at}: the subject is a local node name (letters, digits, _), never an IRI")
        predicate = str(RDF.type) if triple["predicate_iri"] == "a" else triple["predicate_iri"]
        _authorize(predicate, fact_ids, evidence, at, predicate=True)
        value = _object(triple["object"], at)
        if "node" in value and not (isinstance(value["node"], str) and _LOCAL.match(value["node"])):
            _fail("invalid_case", f"{at}: a node object is a local node name")
        if predicate == str(RDF.type) and "iri" in value and evidence.decided_types is not None \
                and value["iri"] not in evidence.decided_types:
            # Before its evidence: a type test the meaning does not make is removed, never cited.
            _fail("invalid_case", f"{at}: rdf:type {value['iri']} is a class test the decided meaning does not make: "
                                  f"remove this triple. Type a node only with a class the decided meaning tests; a "
                                  f"class that is only a property's domain or range is evidence, not a condition, and "
                                  f"Text2SHACL adds the focus's own typing")
        if "iri" in value:
            _authorize(value["iri"], fact_ids, evidence, at, predicate=False, value=predicate != str(RDF.type))
        triples.append({"subject": triple["subject"], "predicate_iri": predicate, "object": value})
    return {"case_id": case_id, "description": data["description"], "expected": data["expected"],
            "roles": roles, "triples": triples, "axes": axes,
            "citations": {"requirement_quotes": quotes, "fact_ids": fact_ids}}


def _numeric(value):
    try:
        return Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None


def _literal_values(case) -> set:
    values = set()
    for triple in case["triples"]:
        literal = triple["object"].get("literal")
        if literal is not None and _numeric(literal["lexical_form"]) is not None:
            values.add(_numeric(literal["lexical_form"]))
    return values


def _value_counts(case) -> set:
    counts: Dict[tuple, set] = {}
    for triple in case["triples"]:
        counts.setdefault((triple["subject"], triple["predicate_iri"]), set()).add(
            json.dumps(triple["object"], sort_keys=True))
    return {len(objects) for objects in counts.values()}


def covers(case, obligation) -> bool:
    """Whether a (valid) BOUNDARY case meets an obligation — only with evidence
    of the obligation's own kind: a VALUE obligation by a literal equal to the
    threshold, a COUNT obligation by some node with exactly that many values of
    one property (0: any case, zero values being its own data), EITHER by
    either. A literal 2 never meets a count of 2, nor two values a value of 2."""
    if "BOUNDARY" not in case["roles"]:
        return False
    n = obligation["threshold"]
    value = n in _literal_values(case)
    count = n == 0 or n in _value_counts(case)
    return {"VALUE": value, "COUNT": count}.get(obligation["kind"], value or count)


def missing_boundaries(cases, evidence: CaseEvidence) -> List[dict]:
    """The decided meaning's obligations no valid BOUNDARY case meets, in the meaning's order."""
    return [o for o in evidence.obligations if not any(covers(case, o) for case in cases)]


def boundary_message(missing: List[dict]) -> str:
    return ("the cases miss these boundary obligations of the decided meaning (each needs a case with role "
            "BOUNDARY, whose expected outcome follows the decided meaning):\n"
            + "\n".join(f"- {obligation_text(o)}" for o in missing))


def read_critic_cases(raw_cases, coverage, evidence: CaseEvidence,
                      kept: Optional[List[CriticBehavioralCase]] = None) -> List[CriticBehavioralCase]:
    """Every case, every independent problem reported together: each case's
    own, then the set's (unique ids, coverage, boundary obligations).

    ``kept``: valid cases of an earlier reply, kept as they are (a coverage
    repair): ``raw_cases`` are then only the additional ones, merged after them
    — a repeat of a kept case is dropped, a new id that is missing or taken is
    assigned — so a repair can add coverage but never remove it.

    When every case is valid and only boundary obligations are missing, the
    error carries the valid cases (``cases``) and the obligations
    (``missing``): the caller may keep those cases and ask only for more."""
    kept = list(kept or [])
    if not isinstance(raw_cases, list) or not 1 <= len(raw_cases) <= MAX_CASES - len(kept):
        _fail("invalid_case", f"cases is a list of 1 to {MAX_CASES - len(kept)} cases"
                              + (" (only the additional ones: the earlier cases are kept)" if kept else ""))
    errors = _Errors()
    added = []
    used_ids = {case["case_id"] for case in kept}
    signatures = {case_signature(case) for case in kept}
    for n, raw in enumerate(raw_cases):
        case = errors.run(read_critic_case, raw, evidence, n, len(kept) + n + 1)
        if case is None:
            added.append(None)
            continue
        if kept and case_signature(case) in signatures:
            continue  # the same data as a kept case: nothing new
        if kept and case["case_id"] in used_ids:
            number = len(kept) + n + 1
            while f"case-{number}" in used_ids:
                number += 1
            case = {**case, "case_id": f"case-{number}"}
        used_ids.add(case["case_id"])
        signatures.add(case_signature(case))
        added.append(case)
    cases = kept + added
    ids = [case["case_id"] for case in cases if case]
    if len(set(ids)) != len(ids):
        errors.add("invalid_case", "case ids must be unique")
    # coverage is derived from the roles; a claimed one (optional) must agree with them.
    claimed = errors.run(_strings, coverage, "coverage") if coverage is not None else None
    if claimed is not None and all(cases) \
            and set(claimed) - {role for case in cases for role in case["roles"]}:
        errors.add("invalid_case", "coverage may only list roles that some case has")
    valid = [case for case in cases if case]
    missing = missing_boundaries(valid, evidence)
    if missing:
        errors.add("missing_boundary_case", boundary_message(missing))
    if errors.items and all(cases) and all(t == "missing_boundary_case" for t, _ in errors.items):
        error = CriticInputError("missing_boundary_case", boundary_message(missing))
        error.cases, error.missing = valid, missing
        raise error
    errors.raise_any()
    return cases


# -- materialization and execution ------------------------------------------------

def _term(value, local):
    if "node" in value:
        return local(value["node"])
    if "iri" in value:
        return URIRef(value["iri"])
    literal = value["literal"]
    if literal["datatype_iri"]:
        return Literal(literal["lexical_form"], datatype=URIRef(literal["datatype_iri"]), normalize=False)
    if literal["language"]:
        return Literal(literal["lexical_form"], lang=literal["language"])
    return Literal(literal["lexical_form"])


def materialize_critic_case(case: CriticBehavioralCase, target: TargetSpec, namespace: str
                            ) -> Tuple[Optional[Graph], Optional[URIRef], Optional[str]]:
    """The case as a graph built by code: local nodes under
    ``<namespace><case_id>:`` (the focus: the target IRI itself for a NODE
    target), the focus made a focus node of the target
    (``focus_membership_triples``), literals
    exactly as written. (None, None, why) when a literal cannot be kept as
    written (ill-typed for its datatype): the case is then not counted."""
    focus = focus_node(target, URIRef(f"{namespace}{case['case_id']}:{FOCUS}"))

    def local(name):
        return focus if name == FOCUS else URIRef(f"{namespace}{case['case_id']}:{name}")

    graph = Graph()
    for triple in case["triples"]:
        obj = _term(triple["object"], local)
        if isinstance(obj, Literal) and (obj.ill_typed or str(obj) != triple["object"]["literal"]["lexical_form"]):
            return None, None, f"the literal {str(obj)!r}^^{obj.datatype} cannot be kept as written (ill-typed)"
        graph.add((local(triple["subject"]), URIRef(triple["predicate_iri"]), obj))
    for triple in focus_membership_triples(focus, target, graph):
        graph.add(triple)
    return graph, focus, None


def case_signature(case: CriticBehavioralCase) -> frozenset:
    """What a case's data is, independently of its id: for counting distinct cases."""
    return frozenset((t["subject"], t["predicate_iri"], tuple(sorted(
        (k, str(v)) for k, v in t["object"].items()))) for t in case["triples"])


def _copy(graph: Graph) -> Graph:
    copy = Graph()
    copy += graph
    return copy


def execute_critic_cases(cases: List[CriticBehavioralCase], artifact_graph: Graph, target: TargetSpec,
                         namespace: str) -> List[CriticCaseResult]:
    """Each case in its own data graph, run through pySHACL against the real
    artifact. pySHACL is given copies of both graphs (it adds triples to what
    it reads). No engine divergence is excused here: a mismatch is a mismatch."""
    results = []
    for case in cases:
        graph, focus, problem = materialize_critic_case(case, target, namespace)
        result: CriticCaseResult = {
            "case_id": case["case_id"], "description": case["description"], "expected": case["expected"],
            "actual": None, "passed": None, "materialized": graph is not None, "problem": problem,
            "roles": list(case["roles"]), "axes": list(case["axes"]),
            "data_triples": sorted(" ".join(t.n3() for t in triple) + " ." for triple in graph) if graph else []}
        if graph is not None:
            try:
                _, report, _ = validate(_copy(graph), shacl_graph=_copy(artifact_graph))
                violates = focus in set(report.objects(None, SH.focusNode))
                result["actual"] = "VIOLATES" if violates else "CONFORMS"
                result["passed"] = (result["actual"] == "CONFORMS") == (case["expected"] == "SHOULD_CONFORM")
            except Exception as exc:
                result["passed"], result["problem"] = False, f"pySHACL failed: {type(exc).__name__}: {exc}"
        results.append(result)
    return results


def behavioral_coverage(cases: List[CriticBehavioralCase], results: List[CriticCaseResult]) -> dict:
    """What the materialized cases cover, and whether it is enough to approve."""
    kept = [case for case, result in zip(cases, results) if result["materialized"]]
    roles = sorted({role for case in kept for role in case["roles"]}, key=CASE_ROLES.index)
    distinct = len({case_signature(case) for case in kept})
    conform = sum(case["expected"] == "SHOULD_CONFORM" for case in kept)
    missing = [role for role in REQUIRED_ROLES if role not in roles]
    return {"roles": roles, "distinct": distinct, "conform": conform, "violate": len(kept) - conform,
            "missing_roles": missing,
            "sufficient": not missing and distinct >= MIN_CASES and conform >= 1 and len(kept) - conform >= 1}


# -- axis reviews -------------------------------------------------------------------

# What a finding may never be — the Critic reviews implementation fidelity; it does not repair upstream
# interpretation decisions. Read deterministically from a review's own words, as narrowly as code can:
# * a route or admission decision (a generation mode or grounding status by its identifier, "Direct was
#   unnecessary", "representable as Core"): upstream route selection and Direct admission are fixed;
# * a replacement artifact (a SPARQL query or Turtle declarations): the Corrector repairs, the Critic diagnoses;
# * an IRI that is not an authorized term, a decided value or implementation vocabulary (RDF, RDFS, XSD, SHACL):
#   ontology linking is fixed, and context evidence never authorizes a term;
# * a TARGET MISMATCH when the implementation's own target is the fixed one: that would re-select the target.
# A natural-language semantic claim is never proven here: only these forms are refused.
OUT_OF_SCOPE = "out_of_scope_finding"
_ROUTE_DECISION = re.compile(
    r"\b(?:COMPILED_CORE|COMPILED_SPARQL|SYNTHESIZED_FROM_REQUIREMENT|HITL_DRAFT_FALLBACK|"
    r"DIRECT_SYNTHESIS_REQUIRED|SEMANTIC_GAP|NO_CONSTRAINT)\b"
    r"|\bDirect (?:synthesis )?(?:was|is) (?:unnecessary|not needed|not required)\b"
    r"|\b(?:representable|expressible|expressed) (?:as|in|with) (?:SHACL[- ])?Core\b", re.IGNORECASE)
_REPLACEMENT = re.compile(r"\bSELECT\b[^{}]*\bWHERE\s*\{|@prefix\b|\bPREFIX\s+[\w-]*:\s*<|\bsh:(?:select|sparql)\b",
                          re.IGNORECASE)
_DETAIL_IRI = re.compile(r"<([^<>\s]+)>|\b((?:https?|urn):[^\s<>\"'`(),;\[\]{}]+)")
_IMPLEMENTATION_NAMESPACES = ("http://www.w3.org/1999/02/22-rdf-syntax-ns#", "http://www.w3.org/2000/01/rdf-schema#",
                              "http://www.w3.org/2001/XMLSchema#", "http://www.w3.org/ns/shacl#")


def detail_iris(text: str) -> List[str]:
    """The IRIs a review's text names (in angle brackets or bare), trailing punctuation removed."""
    return [(bracketed or bare).rstrip(".:!?") for bracketed, bare in _DETAIL_IRI.findall(text or "")]


def finding_scope_problems(item: dict, evidence: CaseEvidence, target: Optional[dict],
                           implemented_target: Optional[str]) -> List[Tuple[str, str]]:
    """Why one axis review steps outside an implementation review, as (type, message) pairs."""
    where, verdict, detail = f"axes {item['axis']}", item["verdict"], item.get("detail") or ""
    problems = []
    allowed = evidence.authorized | evidence.values | evidence.decided_iris | CASE_DATATYPES
    foreign = sorted({iri for iri in detail_iris(detail) if iri not in allowed
                      and not iri.startswith(_IMPLEMENTATION_NAMESPACES)})
    if foreign:
        problems.append(("unauthorized_iri", f"{where}: {', '.join(foreign)} is no authorized term of this constraint: "
                                             f"the ontology links are fixed and context evidence authorizes nothing; "
                                             f"name only verified_evidence.allowed_iris"))
    if verdict in ("MISMATCH", "UNCLEAR"):
        if _ROUTE_DECISION.search(detail):
            problems.append((OUT_OF_SCOPE, f"{where}: the generation route and the Direct admission are fixed: "
                                           f"report how the implementation deviates from the decided meaning, never "
                                           f"which route should have been taken"))
        if _REPLACEMENT.search(detail):
            problems.append((OUT_OF_SCOPE, f"{where}: describe the defect, never a replacement implementation (the "
                                           f"Corrector repairs it)"))
    if item["axis"] == "TARGET" and verdict == "MISMATCH" and target and implemented_target == target.get("iri"):
        problems.append((OUT_OF_SCOPE, f"{where}: the target is fixed ({target['iri']}) and the implementation's "
                                       f"target is that one: a TARGET MISMATCH would re-select the target, which is "
                                       f"not this review's to decide"))
    return problems


def _read_axis_review(item, n, evidence: CaseEvidence, target: dict, seen: set,
                      implemented_target: Optional[str] = None) -> CriticAxisReview:
    where = f"axes[{n}]"
    data = _fields(item, {"axis", "verdict"}, {"requirement_quotes", "fact_ids", "detail"}, where)
    if data["axis"] not in CRITIC_AXES:
        _fail("invalid_axis_review", f"{where}: {data['axis']!r} is not an axis (axes: {', '.join(CRITIC_AXES)})")
    if data["axis"] in seen:
        _fail("invalid_axis_review", f"{where}: {data['axis']} is reviewed twice")
    seen.add(data["axis"])
    errors = _Errors()
    if data["verdict"] not in ("MATCH", "MISMATCH", "UNCLEAR", "NOT_APPLICABLE"):
        errors.add("invalid_axis_review", f"{where}: verdict is MATCH, MISMATCH, UNCLEAR or NOT_APPLICABLE")
    cited = errors.run(read_citations, data.get("requirement_quotes", []), data.get("fact_ids", []), evidence, where)
    quotes, fact_ids = cited if cited else ([], [])
    detail = data.get("detail")
    if detail is not None and not isinstance(detail, str):
        errors.add("invalid_schema", f"{where}: detail is a string or null")
        detail = None
    explained = bool((detail or "").strip())
    if data["verdict"] in ("MISMATCH", "UNCLEAR", "NOT_APPLICABLE") and not explained:
        errors.add("invalid_axis_review", f"{where}: {data['verdict']} needs a detail saying "
                   + ("exactly what in the interpretation differs from the decided meaning"
                      if data["verdict"] == "MISMATCH" else "why"))
    if data["verdict"] == "NOT_APPLICABLE" and data["axis"] in NEVER_NOT_APPLICABLE:
        errors.add("invalid_axis_review", f"{where}: {data['axis']} always applies")
    for problem in finding_scope_problems({"axis": data["axis"], "verdict": data["verdict"], "detail": detail},
                                          evidence, target, implemented_target):
        errors.add(*problem)
    errors.raise_any()
    return {"axis": data["axis"], "verdict": data["verdict"], "requirement_quotes": quotes, "fact_ids": fact_ids,
            "detail": detail, "evidence": ["DECIDED_MEANING", *(["REQUIREMENT_QUOTES"] if quotes else []),
                                           *(["ONTOLOGY_FACTS"] if fact_ids else [])]}


def read_axis_reviews(raw, evidence: CaseEvidence, target: dict,
                      implemented_target: Optional[str] = None) -> List[CriticAxisReview]:
    """Exactly one review per axis. The decided meaning is the reference (it is
    authoritative, and in the payload): a MATCH rests on it — and on the
    behavioural cases, which run independently — and needs no quotation. A
    MISMATCH, UNCLEAR or NOT_APPLICABLE states in ``detail`` what differs or
    why. requirement_quotes and fact_ids are optional evidence: when given they
    must be real (an exact phrase of the constraint, an existing fact), never
    invented. An inferred target still matches only by citing one of the
    facts it was inferred from. Every axis is read and every independent
    problem reported together; each review records the evidence it rests on.
    a review stepping outside the implementation (``finding_scope_problems``: a route decision, a
    replacement artifact, an unauthorized IRI, a re-selected target) is refused like any other invalid review —
    one retry, then CRITIC_OUTPUT_INVALID, which no correction ever acts on. ``implemented_target``: the target the
    implementation claims (its interpretation's, verified upstream)."""
    if not isinstance(raw, list):
        _fail("invalid_axis_review", f"axes must be a list reviewing exactly {', '.join(CRITIC_AXES)}")
    errors, seen = _Errors(), set()
    reviews = [errors.run(_read_axis_review, item, n, evidence, target, seen, implemented_target)
               for n, item in enumerate(raw)]
    missing = [axis for axis in CRITIC_AXES if axis not in seen]
    if missing:
        errors.add("invalid_axis_review", f"axes must review every axis exactly once; missing: {', '.join(missing)}")
    if sum(1 for r in reviews if r and r["verdict"] == "NOT_APPLICABLE") > MAX_NOT_APPLICABLE:
        errors.add("invalid_axis_review", f"at most {MAX_NOT_APPLICABLE} axes may be NOT_APPLICABLE")
    errors.raise_any()
    by_axis = {r["axis"]: r for r in reviews}
    return [by_axis[axis] for axis in CRITIC_AXES]


# -- the decision ---------------------------------------------------------------------

def decide_critique(reviews: List[CriticAxisReview], cases: List[CriticBehavioralCase],
                    results: List[CriticCaseResult]) -> Tuple[str, Optional[str], Optional[str], str]:
    """(status, category, reason_code, detail) once both phases answered
    validly. Priority: a semantic mismatch, then missing evidence, then a
    failing case, then thin coverage — so a corrector is never asked to patch
    a query whose meaning is wrong."""
    mismatched = [r["axis"] for r in reviews if r["verdict"] == "MISMATCH"]
    unclear = [r["axis"] for r in reviews if r["verdict"] == "UNCLEAR"]
    failing = [r["case_id"] for r in results if r["materialized"] and r["passed"] is False]
    coverage = behavioral_coverage(cases, results)
    if mismatched:
        return "REJECTED", "SEMANTIC_MISMATCH", "mismatching_axes", f"axes in MISMATCH: {', '.join(mismatched)}"
    if unclear:
        return "REJECTED", "INSUFFICIENT_EVIDENCE", "unclear_axes", f"axes left UNCLEAR: {', '.join(unclear)}"
    if failing:
        return "REJECTED", "IMPLEMENTATION_DEFECT", "failing_cases", f"cases not met: {', '.join(failing)}"
    if not coverage["sufficient"]:
        return ("REJECTED", "INSUFFICIENT_BEHAVIORAL_COVERAGE", "insufficient_coverage",
                f"materialized: {coverage['distinct']} distinct cases ({coverage['conform']} conform, "
                f"{coverage['violate']} violate); missing roles: {', '.join(coverage['missing_roles']) or 'none'}")
    return "APPROVED", None, None, f"{coverage['distinct']} distinct cases met; every axis MATCH or NOT_APPLICABLE"


def not_applicable_reason(validation) -> Optional[str]:
    """Why a validation gets no critique: only validated Direct contracts need one."""
    if validation.get("status") == "NOT_APPLICABLE":
        return "no_artifact"
    if validation.get("status") not in ("VALID", "VALID_WITH_WARNINGS"):
        return "artifact_not_validated"
    if validation.get("generation_mode") in IR_MODES:
        assurance = validation.get("assurance")
        return "compiled_from_ir" if assurance == "COMPILED_FROM_IR" else "ir_route_not_semantically_verified"
    if validation.get("generation_mode") in CRITIC_REVIEWED_MODES:
        if validation.get("assurance") == "STRUCTURALLY_VERIFIED":
            return None
    return "artifact_not_validated"


def is_approved(validation, critique=None) -> bool:
    """Compiled artifacts require deterministic compilation assurance; Direct requires an approved Critic verdict."""
    if not validation or validation.get("status") not in ("VALID", "VALID_WITH_WARNINGS"):
        return False
    mode, assurance = validation.get("generation_mode"), validation.get("assurance")
    if mode in ("COMPILED_CORE", "COMPILED_SPARQL"):
        return assurance == "COMPILED_FROM_IR"
    if mode in CRITIC_REVIEWED_MODES:
        return assurance == "STRUCTURALLY_VERIFIED" and (critique or {}).get("status") == "APPROVED"
    return False


# -- correction ------------------------------------------------------------------------

# Validator failures that are never repaired by editing a query: the artifact
# named what it may not, or does not belong where it claims to.
_SAFETY_OR_ORIGIN = {"sparql_forbidden_forms", "unauthorized_iri", "unauthorized_query_iri", "root_in_shape_namespace",
                     "origin_consistent", "generation_mode_consistent", "implementation_matches_plan",
                     "plan_selection_matches_mode", "target_matches_plan", "target_matches_origin",
                     "semantic_constraint_matches_grounding", "artifact_result_linkage"}
# A direct artifact whose decided meaning is a specific Semantic IR (the retired route fallback).
_DIRECT_NOT_ADMITTED = ("PLAN_CONSISTENCY", "direct_meaning_admitted")
# A direct artifact (a COMPLEX_CONDITION) checked against its decided meaning:
# the meaning's terms (left out, or replaced by others).
_DECIDED_TERM_FAILURES = {("PLAN_CONSISTENCY", "decided_terms_covered"), ("PLAN_CONSISTENCY", "decided_terms_only")}
# A SHACL-for-SHACL profile violated by a node the implementation generated
# (``text2shacl.shacl.profiles``): HOW the shapes are written, repairable. One about
# anything else would need another meaning: never corrected.
_PROFILE_FAILURE = (PROFILE_LAYER, PROFILE_VIOLATION)
_PROFILE_TERMINAL = (PROFILE_LAYER, PROFILE_TERMINAL)
_CRITIQUE_BLOCKS = {"INSUFFICIENT_EVIDENCE": "insufficient_evidence",
                    "INSUFFICIENT_BEHAVIORAL_COVERAGE": "insufficient_behavioral_coverage",
                    "CRITIC_OUTPUT_INVALID": "critic_output_invalid"}


def _failure_reason(validation) -> str:
    """Why an INVALID synthesized artifact is not a query to repair."""
    failed = [c for c in validation.get("checks") or [] if c["status"] == "FAIL"]
    if any(c["code"] in _SAFETY_OR_ORIGIN or c["layer"] in ("IRI_SAFETY", "PROVENANCE") for c in failed):
        return "non_correctable_safety_or_origin_failure"
    # A synthesizer's preflight already checks the SELECT form, the parser,
    # prefixes and used_iris, so a structural failure here is defence in depth
    # catching something else: resynthesis or a hard failure, not a patch.
    return "structural_failure_requires_resynthesis"


def correction_eligibility(validation, critique=None) -> Tuple[Optional[str], str]:
    """Return the admitted Direct correction route, or why correction is ineligible. Meaning, origin, safety and budget rules stay fixed."""
    if not validation or validation.get("status") == "NOT_APPLICABLE":
        return None, "no_artifact"
    mode, status = validation.get("generation_mode"), validation.get("status")
    failed = {(c["layer"], c["code"]) for c in validation.get("checks") or [] if c["status"] == "FAIL"}
    if _PROFILE_TERMINAL in failed:
        return None, "shacl_profile_non_repairable"
    if mode in ("COMPILED_CORE", "COMPILED_SPARQL"):  # never patched: a compiled artifact's failure is its route's stop
        return None, "compiled_artifact_hard_failure" if status == "INVALID" else "no_correction_needed"
    profile = "shacl_profile_violation" if failed == {_PROFILE_FAILURE} else None
    if mode == IR_FREE_MODE:
        return _ir_free_eligibility(validation, critique, failed, profile)
    if mode != "SYNTHESIZED_FROM_REQUIREMENT":
        return None, "artifact_not_synthesized"
    # The decided meaning is a specific Semantic IR — no admitted Direct contract (a Direct meaning
    # is a COMPLEX_CONDITION). Never repaired against that IR as if it were a structured route.
    if _DIRECT_NOT_ADMITTED in failed or validation.get("semantic_case_count"):
        return None, "direct_not_admitted"
    if status == "INVALID":
        # A COMPLEX_CONDITION: only the decided meaning's terms, which are known exactly, or a
        # profile (checked only once the critic approved it: its frozen cases are the regression suite).
        if failed and failed <= _DECIDED_TERM_FAILURES | {_PROFILE_FAILURE}:
            return "FROM_REQUIREMENT", profile or "decided_terms_mismatch"
        return None, _failure_reason(validation)
    route, reason = _critique_eligibility(critique)
    return ("FROM_REQUIREMENT", reason) if route else (None, reason)


def _critique_eligibility(critique) -> Tuple[Optional[str], str]:
    """Whether a critique of a validated artifact asks for a correction: (``"REVIEW"``, its reason) or (None, why not)."""
    if not critique:
        return None, "no_critique"
    if critique.get("status") == "APPROVED":
        return None, "no_correction_needed"
    if critique.get("status") == "RETRIEVE_MORE_CONTEXT":
        return None, "critique_requires_context"
    if critique.get("status") != "REJECTED":
        return None, "critique_not_applicable"
    category, reviews = critique.get("category"), critique.get("axis_reviews") or []
    if category not in ("IMPLEMENTATION_DEFECT", "SEMANTIC_MISMATCH"):
        return None, _CRITIQUE_BLOCKS.get(category, "critique_not_correctable")
    # Defence in depth: a full review, nothing left UNCLEAR (that needs evidence, not a repair), and an
    # implementation defect only when every axis matched.
    if len(reviews) != len(CRITIC_AXES) or any(r["verdict"] == "UNCLEAR" for r in reviews):
        return None, "interpretation_not_accepted"
    mismatched = any(r["verdict"] == "MISMATCH" for r in reviews)
    if mismatched != (category == "SEMANTIC_MISMATCH"):
        return None, "interpretation_not_accepted"
    if not critique.get("cases"):
        return None, "no_frozen_cases"
    return "REVIEW", "semantic_mismatch" if mismatched else "implementation_defect"


def _ir_free_eligibility(validation, critique, failed, profile) -> Tuple[Optional[str], str]:
    """The correction route of an IR-free artifact (``WITHOUT_IR``, ablation workflows only), or why there is none.
    The same rules as a direct synthesis, without a decided meaning: a safety or origin failure is never repaired (the
    artifact named what it may not, or is not its result's); any other validator failure (structure, SHACL-SHACL,
    provenance, a profile) is repaired by the IR-free generator against the same authority and feedback; a validated
    artifact is corrected only after a full, accepted critic review rejecting it as an implementation defect or a
    semantic mismatch (with frozen cases)."""
    if validation.get("status") == "INVALID":
        if any(code in _SAFETY_OR_ORIGIN or layer == "IRI_SAFETY" for layer, code in failed):
            return None, "non_correctable_safety_or_origin_failure"
        return "WITHOUT_IR", profile or "validation_failure"
    route, reason = _critique_eligibility(critique)
    return ("WITHOUT_IR", reason) if route else (None, reason)


def reevaluate_critique(critique, artifact, validation):
    """The critique of a corrected artifact, decided again by code: the same
    frozen cases (same ids, expectations, nodes) re-run on it, the same axis
    reviews reused — the query was never an input of either phase. No model,
    no new case, no context. A corrected artifact the validator does not pass
    gets no critique (NOT_APPLICABLE)."""
    if not critique.get("cases") or len(critique.get("axis_reviews") or []) != len(CRITIC_AXES):
        raise ValueError("only a critique with frozen cases and a full axis review can be re-evaluated")
    result = copy.deepcopy(critique)
    trace = result["trace"]
    query = artifact_query(artifact) or ""
    trace["reevaluated_query_sha256"] = hashlib.sha256(query.encode("utf-8")).hexdigest()
    reason = not_applicable_reason(validation)
    if reason:
        result.update(status="NOT_APPLICABLE", category=None, reason_code=reason, case_results=[],
                      detail="the corrected artifact did not pass the validator")
        return result
    namespace = f"{CRITIC_NAMESPACE}{trace['case_phase']['input_sha256'][:16]}:"
    results = execute_critic_cases(result["cases"], artifact["graph"],
                                   target_spec(result["target"]["kind"], result["target"]["iri"]), namespace)
    status, category, reason_code, detail = decide_critique(result["axis_reviews"], result["cases"], results)
    trace["execution_summary"] = {"executed": sum(r["actual"] is not None for r in results),
                                  "passed": sum(r["passed"] is True for r in results),
                                  "failed": sum(r["passed"] is False for r in results),
                                  "unmaterializable": sum(not r["materialized"] for r in results)}
    result.update(status=status, category=category, reason_code=reason_code, detail=detail, case_results=results,
                  retrieval_request=None)
    return result
