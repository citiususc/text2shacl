"""SHACL Core gold shapes -> Semantic IR, for diagnosis only (representability).

Not production code and not a parser Text2SHACL uses: a test-side reading of a SHACL Core graph into the Semantic IR
the structured route would need, so tests and the projection can ask "can the IR represent this?".
It keeps its own IRI <-> name tables (an oracle independent of production; a suite check compares them).

A shape is read as the conjunction of what it states about one node (the focus, or a value node):

* node-level parameters (sh:class / sh:datatype / sh:nodeKind -> VALUE_TYPE with an empty path; sh:closed true ->
  CLOSED; sh:not / sh:and / sh:or / sh:xone -> LOGICAL; sh:node -> the referenced shape, inlined; sh:property ->
  a property shape);
* a property shape: its path, then each component on the path's values (min/maxCount -> CARDINALITY, value types,
  sh:in -> VALUE_IN, sh:hasValue -> REQUIRED_VALUE, pattern/lengths -> STRING_FORM, ranges -> COMPARISON with a
  literal, lessThan / lessThanOrEquals / disjoint -> COMPARISON with a path), and the shape-valued parameters
  (sh:node, sh:not, sh:or,...) -> EVERY_VALUE over the path.

``features`` names the IR constructs the reading may use; ``BEFORE_STEP_10`` is the IR as it was before,
``AFTER_STEP_10`` adds NODE_KIND, CLOSED, EVERY_VALUE and the extended value datatypes. Anything else is reported
as a gap with a reason, never approximated: an unknown parameter, a path form the IR lacks, a literal it cannot
type. Non-validating annotations (sh:name, sh:description, sh:order, sh:message, sh:severity, sh:group) are
ignored; ``sh:closed false`` states nothing and is counted, not read.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF, XSD

SH = Namespace("http://www.w3.org/ns/shacl#")

LITERAL_DATATYPES = {None: "STRING", XSD.string: "STRING", XSD.integer: "INTEGER", XSD.decimal: "DECIMAL",
                     XSD.boolean: "BOOLEAN", XSD.date: "DATE", XSD.dateTime: "DATETIME"}
VALUE_DATATYPES_BEFORE = {XSD.string: "STRING", XSD.integer: "INTEGER", XSD.decimal: "DECIMAL",
                          XSD.boolean: "BOOLEAN", XSD.date: "DATE", XSD.dateTime: "DATETIME"}
VALUE_DATATYPES_AFTER = {**VALUE_DATATYPES_BEFORE, XSD.float: "FLOAT", XSD.double: "DOUBLE", XSD.anyURI: "ANY_URI",
                         RDF.langString: "LANG_STRING"}
NODE_KINDS = {SH.IRI: "IRI", SH.BlankNode: "BLANK_NODE", SH.Literal: "LITERAL", SH.BlankNodeOrIRI: "BLANK_NODE_OR_IRI",
              SH.BlankNodeOrLiteral: "BLANK_NODE_OR_LITERAL", SH.IRIOrLiteral: "IRI_OR_LITERAL"}

BEFORE_STEP_10 = frozenset()
AFTER_STEP_10 = frozenset({"NODE_KIND", "CLOSED", "EVERY_VALUE", "EXTENDED_DATATYPES"})

ANNOTATIONS = {SH.name, SH.description, SH.order, SH.message, SH.severity, SH.group}
TARGETS = {SH.targetClass, SH.targetNode, SH.targetSubjectsOf, SH.targetObjectsOf}
_RANGES = {SH.minInclusive: ">=", SH.minExclusive: ">", SH.maxInclusive: "<=", SH.maxExclusive: "<"}
_PATH_COMPARISONS = {SH.lessThan: "<", SH.lessThanOrEquals: "<=", SH.disjoint: "!="}
_LOGICAL = {SH["and"]: "AND", SH["or"]: "OR", SH.xone: "XOR"}
# The parameters a shape may carry, by where they are read; the rest of the sh: vocabulary is a gap.
_NODE_PARAMETERS = {SH["class"], SH.datatype, SH.nodeKind, SH.closed, SH.ignoredProperties, SH["not"], SH.node,
                    SH.property, *_LOGICAL}
_PROPERTY_PARAMETERS = {SH.path, SH.minCount, SH.maxCount, SH["class"], SH.datatype, SH.nodeKind, SH["in"],
                        SH.hasValue, SH.pattern, SH.minLength, SH.maxLength, *_RANGES, *_PATH_COMPARISONS,
                        SH["not"], SH.node, *_LOGICAL}


class Gap(Exception):
    """Something the IR (with the given features) cannot represent."""

    def __init__(self, family: str, detail: str):
        super().__init__(f"{family}: {detail}")
        self.family = family
        self.detail = detail


def _node(kind, **fields):
    return {"kind": kind, **fields, "mention_ids": [], "supporting_fact_ids": []}


def _conjunction(nodes):
    if not nodes:
        return None
    return nodes[0] if len(nodes) == 1 else _node("LOGICAL", operator="AND", operands=nodes)


class Reader:
    def __init__(self, graph: Graph, features=AFTER_STEP_10):
        self.graph = graph
        self.features = frozenset(features)
        self.closed_false = 0
        self.constructs: Counter = Counter()

    def need(self, feature, family, detail):
        if feature not in self.features:
            raise Gap(family, detail)

    def items(self, head, family):
        if head != RDF.nil and (head, RDF.first, None) not in self.graph:
            raise Gap("invalid_shacl", f"{family} is not a SHACL list")
        return list(Collection(self.graph, head))

    # -- terms ------------------------------------------------------------------------------------------------

    def literal(self, term, where):
        if not isinstance(term, Literal):
            raise Gap("value", f"{where}: {term!r} is not a literal")
        if term.language is not None or term.datatype not in LITERAL_DATATYPES:
            raise Gap("literal_datatype", f"{where}: literal datatype {term.datatype or '@' + term.language}")
        return {"lexical_form": str(term), "datatype": LITERAL_DATATYPES[term.datatype]}

    def value(self, term, where):
        if isinstance(term, URIRef):
            return {"iri": str(term)}
        if isinstance(term, BNode):
            raise Gap("value", f"{where}: a blank node value")
        return self.literal(term, where)

    def path(self, term):
        if isinstance(term, URIRef):
            return {"steps": [self.step(term, False)]}
        if (term, RDF.first, None) in self.graph:
            steps = []
            for member in self.items(term, "sh:path"):
                inner = self.path(member)["steps"]
                if len(inner) != 1:
                    raise Gap("path", "a nested sequence")
                steps += inner
            if len(steps) < 2:
                raise Gap("invalid_shacl", "a sequence path of fewer than two members")
            return {"steps": steps}
        inverse = self.graph.value(term, SH.inversePath)
        if inverse is not None and isinstance(inverse, URIRef):
            return {"steps": [self.step(inverse, True)]}
        forms = sorted(p.split("#")[-1] for p in self.graph.predicates(term))
        raise Gap("path", f"path form {', '.join(forms) or 'unknown'}")

    @staticmethod
    def step(iri, inverse):
        return {"property_iri": str(iri), "inverse": inverse, "mention_id": None, "supporting_fact_ids": []}

    # -- shapes ---------------------------------------------------------------------------------------------

    def parameters(self, shape, allowed):
        found = []
        for predicate, obj in sorted(self.graph.predicate_objects(shape)):
            if predicate == RDF.type or predicate in ANNOTATIONS or predicate in TARGETS:
                continue
            if not str(predicate).startswith(str(SH)):
                continue  # rdfs:label, owl:versionInfo... on a named shape: not SHACL
            if predicate not in allowed:
                raise Gap("unsupported_parameter", f"sh:{predicate.split('#')[-1]}")
            found.append((predicate, obj))
        return found

    def value_type(self, predicate, obj, path):
        if predicate == SH["class"]:
            self.constructs["class"] += 1
            return _node("VALUE_TYPE", path=path, value_kind="CLASS", class_iri=str(obj))
        if predicate == SH.datatype:
            self.constructs["datatype"] += 1
            if obj not in VALUE_DATATYPES_BEFORE:
                self.need("EXTENDED_DATATYPES", "datatype", f"datatype {obj}")
                if obj not in VALUE_DATATYPES_AFTER:
                    raise Gap("datatype", f"datatype {obj}")
            return _node("VALUE_TYPE", path=path, value_kind="DATATYPE", datatype=VALUE_DATATYPES_AFTER[obj])
        self.constructs["nodeKind"] += 1
        self.need("NODE_KIND", "nodeKind", "sh:nodeKind")
        if obj not in NODE_KINDS:
            raise Gap("invalid_shacl", f"node kind {obj}")
        return _node("VALUE_TYPE", path=path, value_kind="NODE_KIND", node_kind=NODE_KINDS[obj])

    def shape(self, shape) -> List[dict]:
        """What ``shape`` states about the node it is applied to, as a list of IR nodes (a conjunction)."""
        if (shape, SH.path, None) in self.graph:
            return self.property_shape(shape)
        parameters = self.parameters(shape, _NODE_PARAMETERS)
        if any(p == SH.ignoredProperties for p, _ in parameters) and not any(p == SH.closed for p, _ in parameters):
            raise Gap("invalid_shacl", "sh:ignoredProperties without sh:closed")
        return [node for predicate, obj in parameters for node in self.node_parameter(shape, predicate, obj)]

    def node_parameter(self, shape, predicate, obj) -> List[dict]:
        """One node-level parameter of ``shape``, as IR nodes."""
        if predicate in (SH["class"], SH.datatype, SH.nodeKind):
            return [self.value_type(predicate, obj, {"steps": []})]
        if predicate == SH.closed:
            return self.closed(shape, obj)
        if predicate == SH.ignoredProperties:
            return []  # read with sh:closed
        if predicate == SH.node:
            self.constructs["node"] += 1
            return self.shape(obj)
        if predicate == SH.property:
            self.constructs["property"] += 1
            return self.property_shape(obj)
        return [self.value_level(predicate, obj)]  # sh:not, sh:and, sh:or, sh:xone on the node itself

    def operand(self, shape):
        if isinstance(shape, URIRef) and (shape, None, None) not in self.graph:
            raise Gap("undefined_shape", f"{shape} is referred to but not defined")
        nodes = self.shape(shape)
        if not nodes:
            raise Gap("vacuous_operand", "a logical operand that states nothing")
        return _conjunction(nodes)

    def closed(self, shape, flag):
        self.constructs["closed"] += 1
        if not (isinstance(flag, Literal) and flag.datatype == XSD.boolean):
            raise Gap("invalid_shacl", "sh:closed is not a boolean")
        ignored_heads = list(self.graph.objects(shape, SH.ignoredProperties))
        if not flag.toPython():
            self.closed_false += 1
            return []
        self.need("CLOSED", "closed", "sh:closed true")
        if len(ignored_heads) > 1:
            raise Gap("invalid_shacl", f"{len(ignored_heads)} sh:ignoredProperties values")
        members = self.items(ignored_heads[0], "sh:ignoredProperties") if ignored_heads else []
        if any(not isinstance(member, URIRef) for member in members):
            raise Gap("invalid_shacl", "a non-IRI ignored property")
        ignored = [str(member) for member in members]
        declared = []
        for prop in self.graph.objects(shape, SH.property):
            path = self.graph.value(prop, SH.path)
            if isinstance(path, URIRef) and str(path) not in declared:
                declared.append(str(path))  # SHACL: only predicate paths are allowed by sh:closed
        declared = sorted(declared)
        ignored = [i for i in dict.fromkeys(ignored) if i not in declared]
        return [_node("CLOSED", declared_properties=declared, ignored_properties=ignored)]

    def property_shape(self, shape) -> List[dict]:
        parameters = self.parameters(shape, _PROPERTY_PARAMETERS)
        path = self.path(self.graph.value(shape, SH.path))
        nodes, counts, string_form, nested = [], {}, {}, []
        for predicate, obj in parameters:
            if predicate == SH.path:
                continue
            if predicate in (SH.minCount, SH.maxCount):
                self.constructs[predicate.split("#")[-1]] += 1
                counts["min_count" if predicate == SH.minCount else "max_count"] = int(obj)
            elif predicate in (SH["class"], SH.datatype, SH.nodeKind):
                nodes.append(self.value_type(predicate, obj, path))
            elif predicate == SH["in"]:
                self.constructs["in"] += 1
                values = [self.value(v, "sh:in") for v in self.items(obj, "sh:in")]
                nodes.append(_node("VALUE_IN", path=path, values=values))
            elif predicate == SH.hasValue:
                self.constructs["hasValue"] += 1
                nodes.append(_node("REQUIRED_VALUE", path=path, value=self.value(obj, "sh:hasValue")))
            elif predicate == SH.pattern:
                self.constructs["pattern"] += 1
                string_form["pattern"] = str(obj)
            elif predicate in (SH.minLength, SH.maxLength):
                self.constructs[predicate.split("#")[-1]] += 1
                string_form["min_length" if predicate == SH.minLength else "max_length"] = int(obj)
            elif predicate in _RANGES:
                self.constructs[predicate.split("#")[-1]] += 1
                nodes.append(_node("COMPARISON", path=path, operator=_RANGES[predicate],
                                   right_literal=self.literal(obj, f"sh:{predicate.split('#')[-1]}")))
            elif predicate in _PATH_COMPARISONS:
                self.constructs[predicate.split("#")[-1]] += 1
                if not isinstance(obj, URIRef):
                    raise Gap("invalid_shacl", "a comparison with a non-IRI property")
                nodes.append(_node("COMPARISON", path=path, operator=_PATH_COMPARISONS[predicate],
                                   right_path={"steps": [self.step(obj, False)]}))
            else:  # sh:not, sh:node, sh:and, sh:or, sh:xone on each value
                nested.append((predicate, obj))
        if counts:
            nodes.insert(0, _node("CARDINALITY", path=path, **counts))
        if string_form:
            nodes.append(_node("STRING_FORM", path=path, **string_form))
        for predicate, obj in nested:
            self.need("EVERY_VALUE", "value_shape", f"sh:{predicate.split('#')[-1]} on a property's values")
            if predicate == SH.node:
                self.constructs["node"] += 1
            nodes.append(_node("EVERY_VALUE", path=path, condition=self.value_level(predicate, obj)))
        return nodes

    def value_level(self, predicate, obj):
        if predicate == SH.node:
            return self.operand(obj)
        if predicate == SH["not"]:
            self.constructs["not"] += 1
            return _node("LOGICAL", operator="NOT", operands=[self.operand(obj)])
        self.constructs[_LOGICAL[predicate].lower()] += 1
        operands = [self.operand(member) for member in self.items(obj, f"sh:{predicate.split('#')[-1]}")]
        if len(operands) < 2:
            raise Gap("logical", f"{_LOGICAL[predicate]} of {len(operands)} operand(s)")
        return _node("LOGICAL", operator=_LOGICAL[predicate], operands=operands)


def target_shapes(graph: Graph) -> List:
    """The shapes with a target, in a stable order; with none, the node shapes no other shape refers to (a gold
    shape written without a target still states its constraints)."""
    shapes = {s for p in TARGETS for s in graph.subjects(p, None)}
    if not shapes:
        referred = {o for p in (SH.node, SH.property, SH["not"], SH.qualifiedValueShape) for o in graph.objects(None, p)}
        referred |= {o for p in _LOGICAL for head in graph.objects(None, p) for o in Collection(graph, head)}
        shapes = {s for s in graph.subjects(RDF.type, SH.NodeShape) if s not in referred}
    return sorted(shapes, key=str)


def constraint_units(graph: Graph, shape) -> List[Tuple[str, object]]:
    """The top-level constraints of a target shape: each sh:property, and each node-level parameter (sh:closed
    with its ignored properties counts once)."""
    units = []
    for predicate, obj in sorted(graph.predicate_objects(shape)):
        if predicate == RDF.type or predicate in ANNOTATIONS or predicate in TARGETS or predicate == SH.ignoredProperties:
            continue
        if not str(predicate).startswith(str(SH)):
            continue
        units.append((predicate.split("#")[-1], obj))
    return units


def read_unit(graph: Graph, shape, unit, features=AFTER_STEP_10) -> Tuple[Optional[dict], Optional[Gap], Reader]:
    """One top-level constraint of ``shape`` as IR (None when it states nothing), or the gap that stops it."""
    reader = Reader(graph, features)
    name, obj = unit
    try:
        return _conjunction(reader.node_parameter(shape, SH[name], obj)), None, reader
    except Gap as gap:
        return None, gap, reader


def read_shape(graph: Graph, shape, features=AFTER_STEP_10) -> Dict[str, object]:
    """Every unit of one target shape, read."""
    return {"shape": str(shape), "units": [(unit[0], *read_unit(graph, shape, unit, features)[:2])
                                           for unit in constraint_units(graph, shape)]}
