"""The SPARQL compiler's pure core, and the SHACL-SPARQL wrapper every SPARQL route shares.

Neutral ground between agents: the planner asks it whether a meaning compiles
(``sparql_compilation_gap``: the compiler's capability, declared once in
``_uncompiled`` and read before anything is compiled), the SPARQL generator
compiles with it, and the generator and both synthesizers wrap their queries
with ``build_sparql_artifact`` (one root identity for all).

the route is chosen from the declaration, never from running the
compiler. ``compile_violation`` refuses what the declaration says it does not
compile (unsupported_semantic_expression, the same answer the planner got), and
a declared-supported construct it cannot write is a compiler defect
(internal_generation_error): a stop of the compiled route, never a reason to
synthesize. Every construct of a valid GROUNDED Semantic IR is declared compiled.

``compile_violation`` turns a Semantic IR node into a SPARQL group pattern V(e)
with one defining property:

    V(e) has a solution, with the focus variable (``$this``, pre-bound to a
    focus node; inside EVERY_VALUE, the variable of each value) bound to a
    node, exactly when that node violates e.

Satisfaction is never compiled separately: "e holds" is NOT EXISTS { V(e) }.
The semantics follow SemanticExpression: leaf predicates are universal over the
existing values (no value, no violation), path comparisons over every pair of
existing values, equality is sameTerm, and existence appears only where a
CARDINALITY says so (some value) or a REQUIRED_VALUE does (that term, reached
along its path). EVERY_VALUE is the condition on each value of its path, walked
from that value (none: it holds); CLOSED is the node's outgoing properties
within the declared and ignored ones (rdf:type only when listed); a datatype is
the exact datatype IRI and a lexical form in the XSD 1.1 lexical space that
rdflib reads (``_LEXICAL``), as the IR oracle defines it. No model, no agent,
no state.
"""

from __future__ import annotations

import copy
import re
from typing import List, Optional

from rdflib import RDF, RDFS, SH, XSD, Graph, Literal, URIRef

from text2shacl.shacl.target_specs import target_triple
from text2shacl.workflows.state import (
    VALUE_DATATYPE_IRIS,
    ConstraintArtifact,
    PlanningReason,
    TargetSpec,
    is_iri_value,
    literal_datatype_iri,
)

_RANGE_OPERATORS = ("<", "<=", ">", ">=")
_XSD = "http://www.w3.org/2001/XMLSchema#"
# Which values a literal bound can be compared with: numbers with numbers, a date
# only with dates, and so on — XSD comparability, as SHACL defines the range
# components (an incomparable value is a violation). rdflib-SPARQL alone would
# order "abc" against 18 instead of failing.
_COMPARABLE = {
    "INTEGER": "isNumeric({v})", "DECIMAL": "isNumeric({v})",
    "DATE": f"datatype({{v}}) = <{_XSD}date>", "DATETIME": f"datatype({{v}}) = <{_XSD}dateTime>",
    "BOOLEAN": f"datatype({{v}}) = <{_XSD}boolean>", "STRING": f"datatype({{v}}) = <{_XSD}string>",
}
# Whether a literal of the datatype is well formed, as the IR reference semantics reads sh:datatype (
# ``semantic_ir_semantics._has_datatype``): its lexical form in the XSD 1.1 lexical space
# (``text2shacl.text.literal_forms.xsd_lexically_valid``: ASCII digits, no "1_000", no "Infinity", a day that exists in its
# month, leap years by the proleptic Gregorian rule), and never a form rdflib cannot read (ill_typed: year 0000, a
# negative or five-digit year, 24:00:00). A REGEX over STR(v), never an rdflib cast (casts read Python's forms); where
# rdflib has a cast its failure is required too, which is its ill-typed reading. The datatype identity is checked by
# IRI beside it, so rdf:langString (a language-tagged literal), xsd:string and xsd:anyURI (any lexical form) need no
# more. One entry per value datatype (state.VALUE_DATATYPE_IRIS, the IRIs the Core lowering writes too). The patterns
# avoid backslashes ([.] for a dot): they are written into a SPARQL string as they are.
_DECIMAL = "[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)"
_FLOATING = f"(({_DECIMAL})([Ee][+-]?[0-9]+)?|[+-]?INF|NaN)"
# A year rdflib reads (0001-9999) and an existing day: 31-day months, 30-day months, February to the 28th, and the
# 29th of February in a leap year (the last two digits a non-zero multiple of 4, or 00 after a multiple of 4).
_YEAR = "(000[1-9]|00[1-9][0-9]|0[1-9][0-9]{2}|[1-9][0-9]{3})"
_LEAP_YEAR = "([0-9]{2}(0[48]|[2468][048]|[13579][26])|(0[48]|[2468][048]|[13579][26])00)"
_DAY = (f"({_YEAR}-((0[13578]|1[02])-(0[1-9]|[12][0-9]|3[01])|(0[469]|11)-(0[1-9]|[12][0-9]|30)"
        f"|02-(0[1-9]|1[0-9]|2[0-8]))|{_LEAP_YEAR}-02-29)")
_TIMEZONE = "(Z|[+-]((0[0-9]|1[0-3]):[0-5][0-9]|14:00))?"
_LEXICAL = {
    "INTEGER": "^[+-]?[0-9]+$", "DECIMAL": f"^{_DECIMAL}$", "FLOAT": f"^{_FLOATING}$", "DOUBLE": f"^{_FLOATING}$",
    "BOOLEAN": "^(true|false|1|0)$", "DATE": f"^{_DAY}{_TIMEZONE}$",
    "DATETIME": f"^{_DAY}T([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]([.][0-9]+)?{_TIMEZONE}$",
}
# The datatypes rdflib-SPARQL casts (xsd:date has no cast): a failed cast is rdflib's ill-typed reading.
_CASTS = ("INTEGER", "DECIMAL", "FLOAT", "DOUBLE", "DATETIME")


def _well_formed(datatype: str, value: str) -> str:
    """The SPARQL expression (an effective boolean, possibly an error) that the literal ``value`` has a lexical form
    of ``datatype``, as above; "true" for a datatype without a lexical rule."""
    if datatype not in _LEXICAL:
        return "true"
    test = f"REGEX(STR({value}), {_string(_LEXICAL[datatype])})"
    if datatype in _CASTS:
        test += f" && isLiteral({sparql_iri(VALUE_DATATYPE_IRIS[datatype])}(STR({value})))"
    return test


# What each node kind admits, from the RDF term itself (SHACL 1.0 4.1.3): the SPARQL test a value fails.
_NODE_KIND_FAILS = {"IRI": "!isIRI({v})", "BLANK_NODE": "!isBlank({v})", "LITERAL": "!isLiteral({v})",
                    "BLANK_NODE_OR_IRI": "isLiteral({v})", "BLANK_NODE_OR_LITERAL": "isIRI({v})",
                    "IRI_OR_LITERAL": "isBlank({v})"}
# The SemanticExpression kinds the compiler writes (every kind of a GROUNDED Semantic IR; COMPLEX_CONDITION is the
# direct synthesizer's, never planned).
_COMPILED_KINDS = frozenset({"CARDINALITY", "VALUE_TYPE", "VALUE_IN", "REQUIRED_VALUE", "STRING_FORM", "COMPARISON",
                             "LOGICAL", "IF_THEN", "EVERY_VALUE", "CLOSED"})
_IRI_FORBIDDEN = re.compile(r'[\s<>"{}|\\^`]')
_INDENT = "  "


class CompilationFailure(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.type = error_type


# -- terms ---------------------------------------------------------------------------

def sparql_iri(iri: str) -> str:
    if not isinstance(iri, str) or not iri or _IRI_FORBIDDEN.search(iri):
        raise CompilationFailure("query_compilation_error", f"{iri!r} cannot be written as a SPARQL IRI")
    return f"<{iri}>"


def _string(text: str) -> str:
    escaped = (text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
               .replace("\r", "\\r").replace("\t", "\\t"))
    return f'"{escaped}"'


def sparql_literal(literal) -> str:
    """A SemanticLiteral as a SPARQL term, typed exactly as the Core branch types it."""
    datatype = literal_datatype_iri(literal["datatype"])
    return _string(literal["lexical_form"]) + (f"^^{sparql_iri(datatype)}" if datatype else "")


def sparql_term(value) -> str:
    """A SemanticValue as a SPARQL term: an IRI as <...>, a literal as sparql_literal."""
    return sparql_iri(value["iri"]) if is_iri_value(value) else sparql_literal(value)


def sparql_path(path) -> str:
    """A SemanticPath in SPARQL property-path syntax: <p>, ^<p>, <p>/^<q>. The
    inverse operator binds tighter than the sequence, so no parentheses."""
    if not path["steps"]:
        raise CompilationFailure("query_compilation_error", "an empty path has no SPARQL form")
    return "/".join(("^" if step["inverse"] else "") + sparql_iri(step["property_iri"]) for step in path["steps"])


def _tag(at: str) -> str:
    """A variable suffix from an expression path: "$" -> root, "$.operands[1]" -> operands_1."""
    return "root" if at == "$" else re.sub(r"[^A-Za-z0-9]+", "_", at[2:]).strip("_")


def indent_lines(lines: List[str]) -> List[str]:
    return [_INDENT + line for line in lines]


def _exists(lines: List[str], negated: bool = False) -> List[str]:
    return [f"{'NOT ' if negated else ''}EXISTS {{", *indent_lines(lines), "}"]


# -- capability: what the compiler writes, declared once -------------------------------------

def _uncompiled(node, at: str) -> Optional[str]:
    """The compiler's own capability, declared once: what ``compile_violation`` does not write for this node (never
    its children), as "path: what", or None. Read by ``sparql_compilation_gap`` (the planner's question, before
    anything is compiled) and by ``compile_violation`` itself, so the two never disagree. Every kind of
    a GROUNDED Semantic IR is compiled; what remains is a value the IR names without the code-controlled IRI or test
    the compiler writes (a datatype or node kind added to the IR alone)."""
    kind = node.get("kind") if isinstance(node, dict) else None
    if kind not in _COMPILED_KINDS:
        return f"{at}: {kind}"
    if kind == "VALUE_TYPE" and node.get("value_kind") == "DATATYPE" and node.get("datatype") not in VALUE_DATATYPE_IRIS:
        return f"{at}: VALUE_TYPE DATATYPE {node.get('datatype')}"
    if kind == "VALUE_TYPE" and node.get("value_kind") == "NODE_KIND" and node.get("node_kind") not in _NODE_KIND_FAILS:
        return f"{at}: VALUE_TYPE NODE_KIND {node.get('node_kind')}"
    return None


def _children(node, at: str):
    kind = node.get("kind")
    found = [(o, f"{at}.operands[{n}]") for n, o in enumerate(node.get("operands") or ())]
    found += [(node[key], f"{at}.{key}") for key in ("condition", "consequence")
              if kind in ("IF_THEN", "EVERY_VALUE") and isinstance(node.get(key), dict)]
    return found


def sparql_compilation_gap(constraint) -> Optional[str]:
    """The deterministic SPARQL lowering's capability for a valid Semantic IR: None when the compiler declares every
    node (preorder, recursively) compiled, else the first one it does not, as "path: what". A declaration, read
    before execution: it never runs the compiler, so a compiler that fails on a construct it declares (a defect) is
    never mistaken for a capability gap. The structured non-Core route asks only this: compiled SPARQL
    when None, synthesis from the IR otherwise."""

    def walk(node, at):
        return _uncompiled(node, at) or next(
            (found for child, where in _children(node, at) for found in [walk(child, where)] if found), None)

    return walk(constraint["expression"], "$")


# -- V(e) ------------------------------------------------------------------------------

def compile_violation(node, at: str = "$", focus: str = "$this") -> List[str]:
    """The lines of a group graph pattern (without its braces) that has a solution exactly when ``focus`` (the
    pre-bound $this, or inside EVERY_VALUE the variable of one value) violates ``node``. Refuses what the declaration
    (``_uncompiled``) does not compile; a declared construct it cannot write is a defect."""
    gap = _uncompiled(node, at)
    if gap:
        raise CompilationFailure("unsupported_semantic_expression", f"no SPARQL compilation for {gap}")
    kind = node.get("kind")
    tag = _tag(at)

    def values():
        """The value nodes the leaf constrains: the path's values, or the focus itself."""
        if not node["path"]["steps"]:
            return [], focus
        return [f"{focus} {sparql_path(node['path'])} ?v_{tag} ."], f"?v_{tag}"

    if kind == "CARDINALITY":
        count = f"?c_{tag}"
        bounds = ([f"COALESCE({count}, 0) < {int(node['min_count'])}"] if "min_count" in node else []) + \
                 ([f"COALESCE({count}, 0) > {int(node['max_count'])}"] if "max_count" in node else [])
        if not bounds or not node["path"]["steps"]:
            raise CompilationFailure("unsupported_semantic_expression", f"{at}: a CARDINALITY needs a path and a bound")
        # OPTIONAL + COALESCE: a bare grouped sub-SELECT has no row (so no
        # violation) for a focus without values; this one counts it as 0.
        return [f"OPTIONAL {{ SELECT {focus} (COUNT(DISTINCT ?v_{tag}) AS {count}) "
                f"WHERE {{ {focus} {sparql_path(node['path'])} ?v_{tag} . }} GROUP BY {focus} }}",
                f"FILTER({' || '.join(bounds)})"]
    if kind == "VALUE_TYPE":
        lines, value = values()
        if node["value_kind"] == "CLASS":
            return lines + [f"FILTER NOT EXISTS {{ {value} {sparql_iri(str(RDF.type))}/{sparql_iri(str(RDFS.subClassOf))}* "
                            f"{sparql_iri(node['class_iri'])} . }}"]
        if node["value_kind"] == "NODE_KIND":  # the RDF term itself: an IRI, a blank node, a literal
            return lines + [f"FILTER({_NODE_KIND_FAILS[node['node_kind']].format(v=value)})"]
        datatype = node["datatype"]
        well_formed = _well_formed(datatype, value)
        return lines + [f"FILTER(!isLiteral({value}) || datatype({value}) != {sparql_iri(VALUE_DATATYPE_IRIS[datatype])} "
                        f"|| !COALESCE({well_formed}, false))"]
    if kind == "VALUE_IN":
        lines, value = values()
        members = " || ".join(f"sameTerm({value}, {sparql_term(v)})" for v in node["values"])
        return lines + [f"FILTER(!({members}))"]
    if kind == "REQUIRED_VALUE":  # violated when no value of the path is that term
        if not node["path"]["steps"]:
            raise CompilationFailure("unsupported_semantic_expression", f"{at}: a REQUIRED_VALUE needs a path")
        return [f"FILTER NOT EXISTS {{ {focus} {sparql_path(node['path'])} ?v_{tag} . "
                f"FILTER(sameTerm(?v_{tag}, {sparql_term(node['value'])})) }}"]
    if kind == "STRING_FORM":
        lines, value = values()
        failures = ([f"!REGEX(STR({value}), {_string(node['pattern'])})"] if "pattern" in node else []) + \
                   ([f"STRLEN(STR({value})) < {int(node['min_length'])}"] if "min_length" in node else []) + \
                   ([f"STRLEN(STR({value})) > {int(node['max_length'])}"] if "max_length" in node else [])
        if not failures:
            raise CompilationFailure("unsupported_semantic_expression", f"{at}: an empty STRING_FORM")
        return lines + [f"FILTER(isBlank({value}) || {' || '.join(failures)})"]
    if kind == "COMPARISON" and "right_literal" in node:
        lines, value = values()
        operator, literal = node["operator"], sparql_literal(node["right_literal"])
        if operator in _RANGE_OPERATORS:  # an incomparable value is a violation, as in Core
            comparable = _COMPARABLE[node["right_literal"]["datatype"]].format(v=value)
            return lines + [f"FILTER(!COALESCE({comparable} && {value} {operator} {literal}, false))"]
        if operator == "=":
            return lines + [f"FILTER(!sameTerm({value}, {literal}))"]
        if operator == "!=":
            return lines + [f"FILTER(sameTerm({value}, {literal}))"]
    if kind == "COMPARISON" and "right_path" in node:
        left, right = f"?l_{tag}", f"?r_{tag}"
        lines = [f"{focus} {sparql_path(node['path'])} {left} .", f"{focus} {sparql_path(node['right_path'])} {right} ."]
        operator = node["operator"]
        if operator in _RANGE_OPERATORS:  # comparable: both numbers, or two literals of one datatype
            comparable = (f"((isNumeric({left}) && isNumeric({right})) || "
                          f"(isLiteral({left}) && isLiteral({right}) && datatype({left}) = datatype({right})))")
            return lines + [f"FILTER(!COALESCE({comparable} && {left} {operator} {right}, false))"]
        if operator == "=":
            return lines + [f"FILTER(!sameTerm({left}, {right}))"]
        if operator == "!=":
            return lines + [f"FILTER(sameTerm({left}, {right}))"]
    if kind == "LOGICAL":
        operator, operands = node.get("operator"), node.get("operands") or []
        parts = [compile_violation(o, f"{at}.operands[{n}]", focus) for n, o in enumerate(operands)]
        if operator == "AND" and len(parts) >= 2:  # violated when any operand is
            lines = ["{", *indent_lines(parts[0]), "}"]
            for part in parts[1:]:
                lines += ["UNION", "{", *indent_lines(part), "}"]
            return lines
        if operator == "OR" and len(parts) >= 2:  # violated when every operand is
            joined = []
            for n, part in enumerate(parts):
                joined += (["&&"] if n else []) + _exists(part)
            return ["FILTER(", *indent_lines(joined), ")"]
        if operator == "NOT" and len(parts) == 1:  # violated when the operand holds
            return ["FILTER NOT EXISTS {", *indent_lines(parts[0]), "}"]
        if operator == "XOR" and len(parts) >= 2:  # violated unless exactly one operand holds
            joined = []
            for n, part in enumerate(parts):
                joined += (["+"] if n else []) + ["IF(", *indent_lines(_exists(part)), ", 0, 1)"]
            return ["FILTER((", *indent_lines(joined), ") != 1)"]
    if kind == "IF_THEN":  # violated when the condition holds and the consequence does not
        condition = compile_violation(node["condition"], f"{at}.condition", focus)
        consequence = compile_violation(node["consequence"], f"{at}.consequence", focus)
        return ["FILTER(", *indent_lines(_exists(condition, negated=True) + ["&&"] + _exists(consequence)), ")"]
    if kind == "EVERY_VALUE":  # violated when some value of the path violates the condition, walked from that value
        value = f"?e_{tag}"
        return [f"{focus} {sparql_path(node['path'])} {value} .",
                *compile_violation(node["condition"], f"{at}.condition", value)]
    if kind == "CLOSED":  # violated by an outgoing property neither declared nor ignored (rdf:type only when listed)
        allowed = [sparql_iri(iri) for iri in (*node["declared_properties"], *node["ignored_properties"])]
        lines = [f"{focus} ?p_{tag} ?o_{tag} ."]
        return lines + ([f"FILTER(?p_{tag} NOT IN ({', '.join(allowed)}))"] if allowed else [])
    # Declared compiled (``_uncompiled``) yet not written: a defect of this compiler, never a capability gap.
    raise CompilationFailure("internal_generation_error", f"{at}: a declared-compiled construct the compiler did not "
                                                         f"write: {node!r:.120}")


def build_sparql_artifact(constraint_id: str, target: TargetSpec, query: str, generation_mode: str,
                          planning_reasons: List[PlanningReason], shape_namespace: str, requirement: str,
                          shape_prefix: Optional[str] = None) -> ConstraintArtifact:
    """The SHACL-SPARQL wrapper around a query, whoever wrote it: the root node
    shape (the same identity for a compiled and a synthesized query), its
    target, and one sh:SPARQLConstraint. Nothing else enters the graph."""
    root = URIRef(f"{shape_namespace}{requirement}-{constraint_id}")
    node = URIRef(f"{root}-sparql")
    for iri in (root, node, target["iri"]):
        sparql_iri(str(iri))
    graph = Graph()
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add(target_triple(root, target))
    graph.add((root, SH.sparql, node))
    graph.add((node, RDF.type, SH.SPARQLConstraint))
    graph.add((node, SH.select, Literal(query, normalize=False)))
    graph.bind("sh", SH)
    graph.bind("xsd", XSD)
    if shape_prefix:
        graph.bind(shape_prefix, shape_namespace)
    return {
        "constraint_id": constraint_id,
        "implementation": "SPARQL",
        "generation_mode": generation_mode,
        "graph": graph,
        "root_shape_iri": str(root),
        # "$": the root constraint as a whole (for a synthesized query, not
        # necessarily a node of a Semantic IR).
        "shape_nodes": [{"expression_path": "$", "shape_iri": str(root), "role": "ROOT"}],
        "planning_reasons": copy.deepcopy(planning_reasons),
    }


def artifact_query(artifact: ConstraintArtifact) -> Optional[str]:
    """The sh:select of a SHACL-SPARQL artifact (None for a Core one)."""
    query = next(artifact["graph"].objects(None, SH.select), None)
    return str(query) if query is not None else None
