"""The semantic oracle for Grounder -> Semantic IR: normalization, equality and first-divergence diagnosis.

Test-side only (never imported by production). It compares an outcome of the Semantic Grounder (status + the
materialized Semantic IR of ``state.SemanticExpression``) with a hand-authored expected outcome, and says how they
differ. It depends on nothing in ``src/``: its tables of what the Grounder output contract can emit are its own, and a
suite check compares them with production (``ontology_semantic_grounder``), so a contract change shows up as a
deliberate test update, never as a silent oracle drift.

Equality is **normalized semantic equality**, never JSON equality, and only with the equivalences the IR contract
itself states:

* annotations are not meaning (``mention_ids``, ``supporting_fact_ids``, a step's ``mention_id``);
* AND is a set of conjuncts: nested ANDs flatten, order is irrelevant, a repeated conjunct counts once;
* OR / XOR operands are a set (both are commutative: "some" / "exactly one" of the operands);
* a CARDINALITY with both bounds is the conjunction of its two bounds; a STRING_FORM with several facets is the
  conjunction of its facets (``CARD(p,1,1) == AND(CARD(p,1), CARD(p,max 1))``);
* VALUE_IN values are a set;
* an INTEGER / DECIMAL literal is compared by value *within its datatype* ("5" == "5.0" only for the same datatype).

Kept distinct, always: AND vs OR vs XOR, NOT, IF_THEN (never lowered to OR(NOT a, b)), EVERY_VALUE vs a flattened
condition, inclusive vs exclusive bounds, min vs max, path order and direction, literal vs IRI, the datatype of a
literal, DATATYPE vs CLASS vs NODE_KIND. ``min_count 0`` is *kept* (it asserts nothing, and that is exactly what the
oracle must be able to report: divergence K). Where an expected meaning has several equally faithful IR forms, the
case lists them explicitly (``any_of``); the oracle proves no equivalence of its own.

Contract versions (``CONTRACTS``): ```` (prompt /5, what measured) and ```` (prompt /6, the default
now). Only the N rules read them; the expected meanings never change with the contract.

First divergence (``divergences`` / ``first_divergence``), in this priority order — the first material difference:

  N  the expected IR needs a construct or rule the Grounder output contract does not offer (a contract gap, not a
     reasoning failure): ``contract_gaps``
  M  malformed JSON / operational output failure (no outcome: backend, budget, malformed_json)
  F  unauthorized term (unauthorized_term error, or an IRI outside the authorized terms)
  L  schema-invalid output (any other Grounder error: invalid_schema, invalid_literal, invalid_logical_structure,...)
  A  wrong status (GROUNDED vs DIRECT_SYNTHESIS_REQUIRED vs SEMANTIC_GAP)
  P  target/focus misuse (the focus IRI used as a condition's class / value)
  O  context misuse (a conjunct that is another constraint's meaning, or a scope/context-only term)
  J  wrong logical structure (OR/XOR/NOT/IF_THEN/EVERY_VALUE present, missing, or of another kind)
  D  wrong path (same kind of test, another path: property, order or direction)
  E  wrong ontology term (an IRI value, or a gap's mention / role)
  G  wrong datatype / class / nodeKind
  H  wrong comparator / operator (inclusive vs exclusive, min vs max, < vs >)
  I  wrong threshold / value
  B  missing semantic component
  C  extra semantic component
  K  vacuous constraint (a ``min_count 0`` the meaning does not have)
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, FrozenSet, Iterable, List, Mapping, Optional, Tuple

TAXONOMY = {
    "A": "wrong status", "B": "missing semantic component", "C": "extra semantic component", "D": "wrong path",
    "E": "wrong ontology term", "F": "unauthorized term", "G": "wrong datatype/class/nodeKind",
    "H": "wrong comparator/operator", "I": "wrong threshold/value", "J": "wrong logical structure",
    "K": "vacuous constraint", "L": "schema-invalid output", "M": "malformed JSON / operational output failure",
    "N": "IR construct unavailable in the current Grounder contract", "O": "context misuse",
    "P": "target/focus misuse",
}
PRIORITY = "NMFLAPOJDEGHIBCK"
STATUSES = ("GROUNDED", "DIRECT_SYNTHESIS_REQUIRED", "SEMANTIC_GAP")
# Oracle-only expected status: the fragment states nothing checkable (an optional / permissive statement). The
# Grounder contract has no outcome for it; any non-vacuous IR is extra (C), a min_count 0 is vacuous (K).
NO_CONSTRAINT = "NO_CONSTRAINT"
OPERATIONAL = ("malformed_json", "backend", "budget_exhausted", "context_failure", "no_target")

# --- what the Grounder output contract can emit -------------------------------------------------------------------
# The oracle's own copies, one per contract version: the measurement ran against prompt /5;
# changed the contract deliberately. The oracle measures both, so the movement is the contract's, never an oracle
# drift; a suite check compares the tables with production (ontology_semantic_grounder).
GROUNDER_KINDS_STEP11 = frozenset({"CARDINALITY", "VALUE_TYPE", "VALUE_IN", "REQUIRED_VALUE", "COMPARISON",
                                   "STRING_FORM", "LOGICAL", "IF_THEN"})
GROUNDER_VALUE_KINDS_STEP11 = frozenset({"CLASS", "DATATYPE"})
GROUNDER_DATATYPES_STEP11 = frozenset({"STRING", "INTEGER", "DECIMAL", "BOOLEAN", "DATE", "DATETIME"})
GROUNDER_KINDS_STEP12 = GROUNDER_KINDS_STEP11 | {"EVERY_VALUE", "CLOSED"}
GROUNDER_VALUE_KINDS_STEP12 = frozenset({"CLASS", "DATATYPE", "NODE_KIND"})
GROUNDER_DATATYPES_STEP12 = GROUNDER_DATATYPES_STEP11 | {"FLOAT", "DOUBLE", "ANY_URI", "LANG_STRING"}
CONTRACTS = {
    "step11": {"kinds": GROUNDER_KINDS_STEP11, "value_kinds": GROUNDER_VALUE_KINDS_STEP11,
               "datatypes": GROUNDER_DATATYPES_STEP11, "derived_pattern": False, "root_lock_none": True,
               "structural": frozenset()},
    # Every IR kind, NODE_KIND and the datatypes; a pattern derived from a local phrase (with its
    # provenance); logical_operator None unspecified (only an explicit operator binds the root); rdf:type ignorable
    # by a CLOSED shape as structural vocabulary.
    "step12": {"kinds": GROUNDER_KINDS_STEP12, "value_kinds": GROUNDER_VALUE_KINDS_STEP12,
               "datatypes": GROUNDER_DATATYPES_STEP12, "derived_pattern": True, "root_lock_none": False,
               "structural": frozenset({"http://www.w3.org/1999/02/22-rdf-syntax-ns#type"})},
}
CONTRACT = "step12"  # the default: the contract production implements now
# Kept under their names: the current contract's tables.
GROUNDER_KINDS, GROUNDER_VALUE_KINDS, GROUNDER_DATATYPES = (GROUNDER_KINDS_STEP12, GROUNDER_VALUE_KINDS_STEP12,
                                                            GROUNDER_DATATYPES_STEP12)
# The root an AtomicConstraint's EXPLICIT logical operator demands (the reader's _REQUIRED_ROOT / check_root).
REQUIRED_ROOT = {"OR": ("LOGICAL", "OR"), "XOR": ("LOGICAL", "XOR"), "NOT": ("LOGICAL", "NOT"),
                 "IF_THEN": ("IF_THEN", None)}
_NUMBER_WORDS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_NUMBER_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "hundred": 100})


# --- normalization ---------------------------------------------------------------------------------------------

def norm_path(path: Any) -> Tuple[Tuple[str, bool], ...]:
    steps = path.get("steps", []) if isinstance(path, Mapping) else (path or [])
    return tuple((step["property_iri"], bool(step["inverse"])) for step in steps)


def norm_value(value: Mapping[str, Any]) -> Tuple:
    if "iri" in value:
        return ("iri", value["iri"])
    form, datatype = value["lexical_form"], value["datatype"]
    if datatype in ("INTEGER", "DECIMAL"):
        try:
            return ("lit", str(Decimal(form).normalize()), datatype)
        except InvalidOperation:
            pass
    return ("lit", form, datatype)


def nf(expression: Optional[Mapping[str, Any]]) -> FrozenSet[Tuple]:
    """The normal form of an expression: a frozenset of conjuncts (atoms and compound nodes)."""
    if expression is None:
        return frozenset()
    kind = expression["kind"]
    if kind == "LOGICAL" and expression["operator"] == "AND":
        return frozenset().union(*(nf(o) for o in expression["operands"]))
    if kind == "LOGICAL":
        operator = expression["operator"]
        if operator == "NOT":
            return frozenset({("NOT", nf(expression["operands"][0]))})
        return frozenset({(operator, frozenset(nf(o) for o in expression["operands"]))})
    if kind == "IF_THEN":
        return frozenset({("IF", nf(expression["condition"]), nf(expression["consequence"]))})
    if kind == "EVERY_VALUE":
        return frozenset({("EVERY", norm_path(expression["path"]), nf(expression["condition"]))})
    if kind == "CLOSED":
        return frozenset({("CLOSED", frozenset(expression["declared_properties"]),
                           frozenset(expression["ignored_properties"]))})
    path = norm_path(expression.get("path"))
    if kind == "CARDINALITY":
        return frozenset({("CARD", bound, path, expression[key]) for bound, key in (("min", "min_count"),
                                                                                    ("max", "max_count"))
                          if expression.get(key) is not None})
    if kind == "STRING_FORM":
        return frozenset({("SF", facet, path, expression[facet]) for facet in ("pattern", "min_length", "max_length")
                          if expression.get(facet) is not None})
    if kind == "VALUE_TYPE":
        value_kind = expression["value_kind"]
        field = {"CLASS": "class_iri", "DATATYPE": "datatype", "NODE_KIND": "node_kind"}[value_kind]
        return frozenset({("VT", path, value_kind, expression[field])})
    if kind == "VALUE_IN":
        return frozenset({("IN", path, frozenset(norm_value(v) for v in expression["values"]))})
    if kind == "REQUIRED_VALUE":
        return frozenset({("HAS", path, norm_value(expression["value"]))})
    if kind == "COMPARISON":
        right = (norm_value(expression["right_literal"]) if "right_literal" in expression
                 else ("path", norm_path(expression["right_path"])))
        return frozenset({("CMP", path, expression["operator"], right)})
    if kind == "COMPLEX_CONDITION":
        return frozenset({("COMPLEX",)})  # free text: never compared beyond its status
    raise ValueError(f"unknown IR kind {kind!r}")


def semantically_equal(expected: Optional[Mapping], actual: Optional[Mapping]) -> bool:
    return nf(expected) == nf(actual)


def expected_forms(expected: Mapping[str, Any]) -> List[Optional[Mapping]]:
    """The equally faithful IR forms of an expected outcome (``ir`` or ``any_of``)."""
    if "any_of" in expected:
        return list(expected["any_of"])
    return [expected.get("ir")]


# --- contract availability -------------------------------------------------------------------------------------

def _nodes(expression):
    if not isinstance(expression, Mapping):
        return
    yield expression
    for key in ("condition", "consequence"):
        yield from _nodes(expression.get(key))
    for operand in expression.get("operands") or ():
        yield from _nodes(operand)


def _numbers(text: str) -> set:
    found = set()
    for token in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])", text.replace(",", "")):
        found.add(Decimal(token))
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _NUMBER_WORDS:
            found.add(Decimal(_NUMBER_WORDS[word]))
    return found


def _written(value: Mapping[str, Any], text: str) -> bool:
    if value["datatype"] == "BOOLEAN":
        return True  # the contract lets a BOOLEAN be true/false without being written
    if value["datatype"] in ("INTEGER", "DECIMAL"):
        return Decimal(value["lexical_form"]) in _numbers(text)
    return value["lexical_form"] in text


def _mandated(form, operator) -> bool:
    """An explicit operator is met by the root, or by an EVERY_VALUE root's condition root."""
    node = form
    while True:
        if (node["kind"], node.get("operator") if node["kind"] == "LOGICAL" else None) == REQUIRED_ROOT[operator]:
            return True
        if node["kind"] != "EVERY_VALUE":
            return False
        node = node["condition"]


def contract_gaps(form: Optional[Mapping[str, Any]], case_input: Mapping[str, Any],
                  contract: str = CONTRACT) -> List[str]:
    """Why the Grounder output contract (``contract``: step11 or step12) cannot emit ``form`` for this input (empty:
    it can). ``case_input``: ``text``, ``source_requirement``, ``logical_operator`` and ``authorized`` (the authorized
    URIs)."""
    if form is None:
        return []
    table = CONTRACTS[contract]
    gaps: List[str] = []
    text = case_input["text"]
    requirement = case_input.get("source_requirement") or text
    authorized = set(case_input.get("authorized") or ())
    for node in _nodes(form):
        kind = node["kind"]
        if kind not in table["kinds"] and kind != "COMPLEX_CONDITION":
            gaps.append(f"KIND:{kind}")
        if kind == "VALUE_TYPE":
            if node["value_kind"] not in table["value_kinds"]:
                gaps.append(f"VALUE_KIND:{node['value_kind']}")
            elif node["value_kind"] == "DATATYPE" and node["datatype"] not in table["datatypes"]:
                gaps.append(f"DATATYPE:{node['datatype']}")
        if kind == "STRING_FORM" and node.get("pattern") is not None and not table["derived_pattern"] and not (
                node["pattern"] in text and node["pattern"] in requirement):
            gaps.append("RULE:DERIVED_PATTERN")
        literals = [node.get("right_literal"), node.get("value"), *(node.get("values") or [])]
        for literal in literals:
            if isinstance(literal, Mapping) and "lexical_form" in literal and not (
                    _written(literal, text) and _written(literal, requirement)):
                gaps.append("RULE:UNWRITTEN_LITERAL")
        for key in ("min_count", "max_count", "min_length", "max_length"):
            count = node.get(key)
            threshold = 0 if key.endswith("length") else 2
            if isinstance(count, int) and count >= threshold and not (
                    Decimal(count) in _numbers(text) and Decimal(count) in _numbers(requirement)):
                gaps.append("RULE:UNWRITTEN_COUNT")
        iris = [step["property_iri"] for key in ("path", "right_path") for step in (node.get(key) or {}).get("steps", ())]
        iris += [node["class_iri"]] if node.get("class_iri") else []
        iris += [v["iri"] for v in [node.get("value"), *(node.get("values") or [])] if isinstance(v, Mapping) and "iri" in v]
        iris += list(node.get("declared_properties") or [])
        iris += [i for i in node.get("ignored_properties") or [] if i not in table["structural"]]
        if authorized and any(iri not in authorized for iri in iris):
            gaps.append("RULE:UNAUTHORIZABLE_TERM")
    operator = case_input.get("logical_operator")
    root = (form["kind"], form.get("operator") if form["kind"] == "LOGICAL" else None)
    if form["kind"] != "COMPLEX_CONDITION":
        if operator is None and table["root_lock_none"] and (root[0] == "IF_THEN" or root[1] in ("OR", "XOR", "NOT")):
            gaps.append("RULE:ROOT_OPERATOR_LOCK")
        if operator is not None and (root != REQUIRED_ROOT[operator] if contract == "step11"
                                     else not _mandated(form, operator)):
            gaps.append("RULE:ROOT_OPERATOR_LOCK")
    return sorted(set(gaps))


def best_form(expected: Mapping[str, Any], case_input: Mapping[str, Any], contract: str = CONTRACT):
    """The expected form the contract can emit (fewest gaps; first on a tie) and its gaps."""
    forms = expected_forms(expected)
    scored = [(len(contract_gaps(f, case_input, contract)), n, f) for n, f in enumerate(forms)]
    _, _, form = min(scored, key=lambda s: (s[0], s[1]))
    return form, contract_gaps(form, case_input, contract)


# --- divergence ------------------------------------------------------------------------------------------------

def _slot(atom: Tuple) -> Tuple:
    """What kind of test a leaf atom is, without its path or value."""
    tag = atom[0]
    if tag in ("CARD", "SF"):
        return (tag, atom[1])
    if tag == "CMP":
        operator, right = atom[2], atom[3]
        side = "path" if right[0] == "path" else {"<": "upper", "<=": "upper", ">": "lower", ">=": "lower",
                                                  "=": "eq", "!=": "eq"}[operator]
        return (tag, side)
    return (tag,)


def _path_of(atom: Tuple):
    return atom[2] if atom[0] in ("CARD", "SF") else atom[1] if atom[0] in ("VT", "IN", "HAS", "CMP", "EVERY") else None


_COMPOUND = ("OR", "XOR", "NOT", "IF", "EVERY", "CLOSED", "COMPLEX")


def _iris_in(atom) -> set:
    found = set()
    if isinstance(atom, tuple):
        for part in atom:
            if isinstance(part, str) and part.startswith(("http://", "https://", "urn:")):
                found.add(part)
            elif isinstance(part, (tuple, frozenset)):
                for sub in part:
                    found |= _iris_in(sub if isinstance(sub, tuple) else (sub,))
    return found


def compare_sets(expected: FrozenSet, actual: FrozenSet, focus: Optional[str] = None,
                 siblings: FrozenSet = frozenset()) -> List[Tuple[str, str]]:
    """Every divergence (code, detail) between two normal forms."""
    found: List[Tuple[str, str]] = []
    missing, extra = set(expected - actual), set(actual - expected)
    # P: the focus IRI used as a condition's class or value
    for atom in sorted(extra, key=repr):
        if focus and ((atom[0] == "VT" and atom[2] == "CLASS" and atom[3] == focus)
                      or (atom[0] in ("HAS", "IN") and focus in _iris_in(atom))):
            found.append(("P", f"the focus {focus} is used as a condition term: {atom!r}"))
            extra.discard(atom)
    # O: another constraint's meaning (or a scope / context-only term) imported
    for atom in sorted(extra, key=repr):
        if atom in siblings:
            found.append(("O", f"another constraint's meaning: {atom!r}"))
            extra.discard(atom)
    # J: compound structure
    for atom in sorted(missing, key=repr):
        if atom[0] in _COMPOUND:
            twin = next((a for a in sorted(extra, key=repr) if a[0] == atom[0]
                         and (atom[0] != "EVERY" or a[1] == atom[1])), None)
            if twin is None:
                found.append(("J", f"expected {atom[0]} structure missing or flattened: {atom!r}"))
                missing.discard(atom)
                continue
            inner = _compare_compound(atom, twin, focus)
            found += inner or [("J", f"{atom[0]} differs")]
            missing.discard(atom)
            extra.discard(twin)
    for atom in sorted(extra, key=repr):
        if atom[0] in _COMPOUND:
            found.append(("J", f"unexpected {atom[0]} structure: {atom!r}"))
            extra.discard(atom)
    # leaves
    for atom in sorted(missing, key=repr):
        slot, path = _slot(atom), _path_of(atom)
        same = [a for a in sorted(extra, key=repr) if a[0] not in _COMPOUND and _slot(a) == slot]
        same_path = [a for a in same if _path_of(a) == path]
        if same_path:
            other = same_path[0]
            extra.discard(other)
            if atom[0] == "VT":
                code = "G"
            elif atom[0] == "CMP":
                code = "H" if atom[2] != other[2] else "I"
            elif atom[0] in ("HAS", "IN") and (_iris_in(atom) or _iris_in(other)) and _iris_in(atom) != _iris_in(other):
                code = "E"
            else:
                code = "I"
            found.append((code, f"expected {atom!r}, got {other!r}"))
            continue
        if same:
            other = same[0]
            extra.discard(other)
            found.append(("D", f"expected {atom!r} on another path: {other!r}"))
            continue
        # the opposite bound / another comparator side on the same path
        flipped = [a for a in sorted(extra, key=repr) if a[0] == atom[0] and a[0] in ("CARD", "CMP")
                   and _path_of(a) == path]
        if flipped:
            extra.discard(flipped[0])
            found.append(("H", f"expected {atom!r}, got {flipped[0]!r}"))
            continue
        found.append(("B", f"missing {atom!r}"))
    for atom in sorted(extra, key=repr):
        if atom[0] == "CARD" and atom[1] == "min" and atom[3] == 0:
            found.append(("K", f"vacuous {atom!r}"))
        else:
            found.append(("C", f"extra {atom!r}"))
    return found


def _compare_compound(expected: Tuple, actual: Tuple, focus) -> List[Tuple[str, str]]:
    tag = expected[0]
    if tag in ("OR", "XOR"):
        e, a = expected[1], actual[1]
        if len(e) != len(a):
            return [("J", f"{tag} has {len(a)} operands, expected {len(e)}")]
        pairs = []
        rest = list(a)
        for operand in sorted(e, key=repr):
            if operand in rest:
                rest.remove(operand)
            else:
                pairs.append(operand)
        out = []
        for operand, other in zip(sorted(pairs, key=repr), sorted(rest, key=repr)):
            out += compare_sets(operand, other, focus)
        return out
    if tag == "NOT":
        return compare_sets(expected[1], actual[1], focus)
    if tag == "IF":
        return compare_sets(expected[1], actual[1], focus) + compare_sets(expected[2], actual[2], focus)
    if tag == "EVERY":
        return compare_sets(expected[2], actual[2], focus)
    if tag == "CLOSED":
        return [("I", f"closed property lists differ: {expected!r} vs {actual!r}")]
    return []


def _gap_key(gap: Mapping[str, Any]) -> Tuple:
    return (gap["kind"], gap.get("mention_id"), gap.get("role"))


def divergences(expected: Mapping[str, Any], actual: Mapping[str, Any], case_input: Mapping[str, Any],
                contract: str = CONTRACT) -> List[Tuple[str, str]]:
    """Every divergence (code, detail) of ``actual`` from ``expected``, unsorted. ``actual``: ``status`` (one of
    STATUSES, or ``operational_failure`` with ``error_type``), ``expression`` (the materialized IR) and ``gaps``."""
    found: List[Tuple[str, str]] = []
    form, gaps = best_form(expected, case_input, contract)
    status, wanted = actual["status"], expected["status"]
    exact = status == wanted and (status != "GROUNDED" or any(
        semantically_equal(f, actual.get("expression")) for f in expected_forms(expected)))
    if gaps and not exact:
        found.append(("N", ", ".join(gaps)))
    if status == "operational_failure":
        error = actual.get("error_type")
        found.append(("M" if error in OPERATIONAL else "F" if error == "unauthorized_term" else "L",
                      f"no outcome: {error}"))
        return found
    if status != wanted and not (wanted == NO_CONSTRAINT and status == "GROUNDED"):
        found.append(("A", f"{status} instead of {wanted}"))
        return found
    if wanted == "SEMANTIC_GAP":
        e = {_gap_key(g) for g in expected.get("gaps") or []}
        a = {_gap_key(g) for g in actual.get("gaps") or []}
        if e and e != a:
            found.append(("E", f"gaps {sorted(a, key=repr)} instead of {sorted(e, key=repr)}"))
        return found
    if wanted == "DIRECT_SYNTHESIS_REQUIRED":
        return found
    siblings = frozenset().union(*(nf(s) for s in expected.get("sibling_meanings") or ())) if \
        expected.get("sibling_meanings") else frozenset()
    if wanted == NO_CONSTRAINT:
        return found + compare_sets(frozenset(), nf(actual.get("expression")), case_input.get("focus"), siblings)
    if exact:
        return found
    # the closest expected form (fewest divergences) is the one the diagnosis is about
    candidates = [compare_sets(nf(f), nf(actual.get("expression")), case_input.get("focus"), siblings)
                  for f in expected_forms(expected)]
    return found + min(candidates, key=len)


def first_divergence(expected, actual, case_input, contract: str = CONTRACT) -> Optional[str]:
    codes = [code for code, _ in divergences(expected, actual, case_input, contract)]
    return min(codes, key=PRIORITY.index) if codes else None


def is_vacuous(expression: Optional[Mapping]) -> bool:
    """Whether a materialized IR holds a min_count 0 anywhere."""
    return any(n.get("kind") == "CARDINALITY" and n.get("min_count") == 0 for n in _nodes(expression or {}))


def census_row(case_id: str, expected: Mapping, actual: Mapping, case_input: Mapping, tags: Iterable[str] = (),
               contract: str = CONTRACT):
    """One machine-readable census row (deliverable 45), under ``contract``."""
    found = divergences(expected, actual, case_input, contract)
    codes = sorted({c for c, _ in found}, key=PRIORITY.index)
    form, gaps = best_form(expected, case_input, contract)
    return {"case_id": case_id, "contract": contract, "expected_status": expected["status"],
            "actual_status": actual["status"],
            "actual_error": actual.get("error_type"),
            "expected_ir": form, "actual_ir": actual.get("expression"), "contract_gaps": gaps,
            "first_divergence": codes[0] if codes else None, "divergences": codes,
            "details": [d for _, d in found], "tags": sorted(set(tags))}
