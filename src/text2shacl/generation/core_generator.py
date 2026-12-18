"""CoreGeneratorAgent: a Core plan, materialised as SHACL triples.

The planner decided everything — shapes, paths, components, datatype IRIs,
literal typing, comparison orientation, how IF_THEN is written. This module
only writes that plan as RDF, mechanically: no meaning is read, no model is
called, the registry is not consulted. An inconsistent plan is an error, never
repaired.

A sh:node (EVERY_VALUE) always points to a node shape: a property-shape
condition is attached to it by sh:property, as on the root. A CLOSED component
is written on a node shape only: sh:closed true, sh:ignoredProperties (an RDF
list, omitted when empty) and, for each declared property, a path-only property
shape on that same node shape (what sh:closed allows; no sh:minCount, nothing
else), recorded as a DECLARED_PROPERTY shape node.

Identity is deterministic. Every shape, and every list cell, gets an IRI built
from the shape namespace, the requirement, the constraint id and its position
in the plan ("<ns>R1-C1", "<ns>R1-C1-o0", "<ns>R1-C1-prop-c0-1"). The one
exception is the node of an inverse or sequence property path: SHACL defines
those as blank nodes (and pySHACL silently reads an IRI there as a predicate),
so they are blank nodes whose label is a digest of the IRI they would have had.
"""

from __future__ import annotations

import copy
import hashlib
import re
from typing import List, Optional

from rdflib import RDF, SH, XSD, BNode, Graph, Literal, URIRef

from text2shacl.runtime.log import logger
from text2shacl.workflows.base import Agent
from text2shacl.inference.agent_io import requirement_key
from text2shacl.shacl.target_specs import is_target_spec, target_triple
from text2shacl.workflows.state import (
    ArtifactGenerationError,
    ConstraintArtifact,
    WorkflowState,
)
from text2shacl.config.request_sections import generation_options

_COUNT_COMPONENTS = {"MIN_COUNT": SH.minCount, "MAX_COUNT": SH.maxCount,
                     "MIN_LENGTH": SH.minLength, "MAX_LENGTH": SH.maxLength}
_IRI_COMPONENTS = {"CLASS": SH["class"], "DATATYPE": SH.datatype, "NODE_KIND": SH.nodeKind, "LESS_THAN": SH.lessThan,
                   "LESS_THAN_OR_EQUALS": SH.lessThanOrEquals, "DISJOINT": SH.disjoint}
# Ranges compare literals only; sh:hasValue takes any RDF term (a CoreValue).
_LITERAL_COMPONENTS = {"MIN_INCLUSIVE": SH.minInclusive, "MIN_EXCLUSIVE": SH.minExclusive,
                       "MAX_INCLUSIVE": SH.maxInclusive, "MAX_EXCLUSIVE": SH.maxExclusive}
_VALUE_COMPONENTS = {"HAS_VALUE": SH.hasValue}
# PATTERN, IN, NOT, NODE and CLOSED are written by hand below; anything else is unsupported.
CORE_COMPONENTS = (*_COUNT_COMPONENTS, *_IRI_COMPONENTS, *_LITERAL_COMPONENTS, *_VALUE_COMPONENTS,
                   "PATTERN", "IN", "NOT", "NODE", "CLOSED")
_SHAPE_KINDS = ("PROPERTY", "NODE", "LOGICAL")
_LIST_OPERATORS = {"AND": SH["and"], "OR": SH["or"], "XONE": SH.xone}
_IRI_FORBIDDEN = re.compile(r'[\s<>"{}|\\^`]')
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


class GenerationFailure(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.type = error_type


class _Writer:
    """Writes one constraint's shapes into a graph, naming nodes by plan position."""

    def __init__(self, base: str):
        self.graph = Graph()
        self.base = base
        self.shape_nodes: List[dict] = []

    def iri(self, name: str) -> URIRef:
        if not _SCHEME.match(name) or _IRI_FORBIDDEN.search(name):
            raise GenerationFailure("invalid_iri", f"{name!r} is not a usable IRI")
        return URIRef(name)

    def path_bnode(self, name: str) -> BNode:
        """A property-path node: a blank node, labelled from the IRI it would have had."""
        return BNode("p" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:24])

    def rdf_list(self, items, cell_name, cell=None):
        """An RDF list written triple by triple, cells named cell_name(i)."""
        if not items:
            raise GenerationFailure("invalid_core_plan", f"an empty list at {cell_name(0)}")
        cell = cell or (lambda name: self.iri(name))
        nodes = [cell(cell_name(i)) for i in range(len(items))]
        for i, (node, item) in enumerate(zip(nodes, items)):
            self.graph.add((node, RDF.first, item))
            self.graph.add((node, RDF.rest, nodes[i + 1] if i + 1 < len(nodes) else RDF.nil))
        return nodes[0]

    # -- terms ------------------------------------------------------------------

    def literal(self, value, where) -> Literal:
        if not isinstance(value, dict) or not isinstance(value.get("lexical_form"), str) \
                or not (value.get("datatype_iri") is None or isinstance(value["datatype_iri"], str)):
            raise GenerationFailure("invalid_literal", f"{where}: {value!r} is not a CoreLiteral")
        if value["datatype_iri"] is None:
            return Literal(value["lexical_form"], normalize=False)
        return Literal(value["lexical_form"], datatype=self.iri(value["datatype_iri"]), normalize=False)

    def value(self, value, where):
        """A CoreValue as its RDF term: a CoreIriValue is a URIRef (checked like
        every IRI written), anything else must be a CoreLiteral."""
        if isinstance(value, dict) and "iri" in value:
            if set(value) != {"iri"} or not isinstance(value["iri"], str):
                raise GenerationFailure("invalid_core_plan", f"{where}: {value!r} is not a CoreValue")
            return self.iri(value["iri"])
        return self.literal(value, where)

    def path(self, plan, name):
        steps = plan.get("steps") if isinstance(plan, dict) else None
        if not steps:
            raise GenerationFailure("invalid_core_plan", f"{name}: a property shape needs a non-empty path")

        def step(s, step_name):
            if not isinstance(s, dict) or not isinstance(s.get("property_iri"), str) or not isinstance(s.get("inverse"), bool):
                raise GenerationFailure("invalid_core_plan", f"{step_name}: malformed path step {s!r}")
            prop = self.iri(s["property_iri"])
            if not s["inverse"]:
                return prop
            node = self.path_bnode(f"{step_name}-inverse")
            self.graph.add((node, SH.inversePath, prop))
            return node

        if len(steps) == 1:
            return step(steps[0], f"{name}-path")
        items = [step(s, f"{name}-path-{k}") for k, s in enumerate(steps)]
        return self.rdf_list(items, lambda i: f"{name}-path-{i}-cell", cell=self.path_bnode)

    # -- shapes -----------------------------------------------------------------

    def components(self, subject: URIRef, components, name: str, at: Optional[str] = None):
        """``at``: the expression path of the node shape ``subject`` is (None: a property shape, where a CLOSED
        component has no meaning)."""
        if not isinstance(components, list) or not components:
            raise GenerationFailure("invalid_core_plan", f"{name}: a shape needs at least one component")
        for j, component in enumerate(components):
            kind = component.get("component") if isinstance(component, dict) else None
            where = f"{name} component {j}"
            if kind in _COUNT_COMPONENTS:
                count = component.get("count")
                if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                    raise GenerationFailure("invalid_core_plan", f"{where}: {kind} needs a non-negative count")
                self.graph.add((subject, _COUNT_COMPONENTS[kind], Literal(count)))
            elif kind in _IRI_COMPONENTS:
                if not isinstance(component.get("iri"), str):
                    raise GenerationFailure("invalid_core_plan", f"{where}: {kind} needs an IRI")
                self.graph.add((subject, _IRI_COMPONENTS[kind], self.iri(component["iri"])))
            elif kind in _LITERAL_COMPONENTS:
                self.graph.add((subject, _LITERAL_COMPONENTS[kind], self.literal(component.get("literal"), where)))
            elif kind in _VALUE_COMPONENTS:
                self.graph.add((subject, _VALUE_COMPONENTS[kind], self.value(component.get("value"), where)))
            elif kind == "PATTERN":
                if not isinstance(component.get("pattern"), str):
                    raise GenerationFailure("invalid_core_plan", f"{where}: PATTERN needs a pattern")
                self.graph.add((subject, SH.pattern, Literal(component["pattern"], normalize=False)))
            elif kind == "IN":
                members = component.get("values")
                if not isinstance(members, list):
                    raise GenerationFailure("invalid_core_plan", f"{where}: IN needs a list of values")
                values = [self.value(v, where) for v in members]
                self.graph.add((subject, SH["in"], self.rdf_list(values, lambda i: f"{name}-c{j}-{i}")))
            elif kind == "NOT":
                nested = self.iri(f"{name}-c{j}")
                self.shape(component.get("shape"), nested, f"{name}-c{j}")
                self.graph.add((subject, SH["not"], nested))
            elif kind == "NODE":
                nested = self.iri(f"{name}-c{j}")
                self.node_shape(component.get("shape"), nested, f"{name}-c{j}")
                self.graph.add((subject, SH.node, nested))
            elif kind == "CLOSED":
                if at is None:
                    raise GenerationFailure("invalid_core_plan", f"{where}: CLOSED belongs on a node shape")
                self.closed(subject, component, f"{name}-c{j}", at)
            else:
                raise GenerationFailure("unsupported_core_component", f"{where}: unknown component {kind!r}")

    def closed(self, subject: URIRef, component, name: str, at: str):
        """sh:closed on the node shape ``subject``: its declared properties as path-only property shapes of that
        same shape (only predicate paths: sh:closed allows those), its ignored ones as sh:ignoredProperties."""
        declared, ignored = component.get("declared_properties"), component.get("ignored_properties")
        if not isinstance(declared, list) or not isinstance(ignored, list) \
                or not all(isinstance(p, str) for p in declared + ignored) \
                or len(set(declared + ignored)) != len(declared) + len(ignored):
            raise GenerationFailure("invalid_core_plan", f"{name}: CLOSED needs disjoint lists of distinct IRIs")
        self.graph.add((subject, SH.closed, Literal(True)))
        if ignored:
            self.graph.add((subject, SH.ignoredProperties,
                            self.rdf_list([self.iri(p) for p in ignored], lambda i: f"{name}-ignored-{i}")))
        for k, prop in enumerate(declared):
            shape = self.iri(f"{name}-declared-{k}")
            self.graph.add((subject, SH.property, shape))
            self.graph.add((shape, RDF.type, SH.PropertyShape))
            self.graph.add((shape, SH.path, self.iri(prop)))
            self.shape_nodes.append({"expression_path": at, "shape_iri": str(shape), "role": "DECLARED_PROPERTY"})

    def logical(self, subject: URIRef, plan, name: str):
        operator, operands = plan.get("operator"), plan.get("operands")
        if not isinstance(operands, list) or not operands:
            raise GenerationFailure("invalid_core_plan", f"{name}: a logical shape needs operands")
        if operator == "NOT":
            if len(operands) != 1:
                raise GenerationFailure("invalid_core_plan", f"{name}: NOT takes exactly one operand")
            nested = self.iri(f"{name}-o0")
            self.shape(operands[0], nested, f"{name}-o0")
            self.graph.add((subject, SH["not"], nested))
        elif operator in _LIST_OPERATORS:
            members = []
            for i, operand in enumerate(operands):
                members.append(self.iri(f"{name}-o{i}"))
                self.shape(operand, members[-1], f"{name}-o{i}")
            self.graph.add((subject, _LIST_OPERATORS[operator],
                            self.rdf_list(members, lambda i: f"{name}-{operator.lower()}-{i}")))
        else:
            raise GenerationFailure("invalid_core_plan", f"{name}: unknown logical operator {operator!r}")

    def shape(self, plan, iri: URIRef, name: str):
        """A standalone (nested or attached) shape for ``plan``, at ``iri``."""
        kind = plan.get("shape") if isinstance(plan, dict) else None
        if kind not in _SHAPE_KINDS:
            raise GenerationFailure("invalid_core_plan", f"{name}: unknown shape kind {kind!r}")
        self._map(plan, iri, kind)
        if kind == "PROPERTY":
            self.graph.add((iri, RDF.type, SH.PropertyShape))
            self.graph.add((iri, SH.path, self.path(plan.get("path"), name)))
            self.components(iri, plan.get("components"), name)
        else:
            self.graph.add((iri, RDF.type, SH.NodeShape))
            if kind == "NODE":
                self.components(iri, plan.get("components"), name, plan["expression_path"])
            else:
                self.logical(iri, plan, name)

    def apply(self, plan, node: URIRef, name: str, role: str):
        """``plan`` applied to the node shape ``node`` (the root, or a sh:node shape): a property shape attached
        by sh:property, a node plan's components on ``node`` itself, a logical operator on ``node``."""
        kind = plan.get("shape") if isinstance(plan, dict) else None
        if kind not in _SHAPE_KINDS:
            raise GenerationFailure("invalid_core_plan", f"{name}: unknown shape kind {kind!r}")
        self._map(plan, node, role)
        if kind == "PROPERTY":
            prop = self.iri(f"{name}-prop")
            self.graph.add((node, SH.property, prop))
            self.shape(plan, prop, f"{name}-prop")
        elif kind == "NODE":
            self.components(node, plan.get("components"), name, plan["expression_path"])
        else:
            self.logical(node, plan, name)

    def node_shape(self, plan, iri: URIRef, name: str):
        """The node shape a sh:node points to (SHACL: never a property shape), applying ``plan``."""
        self.graph.add((iri, RDF.type, SH.NodeShape))
        self.apply(plan, iri, name, "LOGICAL" if isinstance(plan, dict) and plan.get("shape") == "LOGICAL"
                   else "NODE")

    def root(self, plan, target) -> URIRef:
        """The target node shape; the plan's root is attached to it or applied on it."""
        root = self.iri(self.base)
        self.graph.add((root, RDF.type, SH.NodeShape))
        self.iri(target["iri"])  # a usable IRI, or GenerationFailure
        self.graph.add(target_triple(root, target))
        kind = plan.get("shape") if isinstance(plan, dict) else None
        if kind not in _SHAPE_KINDS:
            raise GenerationFailure("invalid_core_plan", f"unknown root shape kind {kind!r}")
        self.apply(plan, root, self.base, "ROOT")
        return root

    def _map(self, plan, iri, role):
        if not isinstance(plan.get("expression_path"), str):
            raise GenerationFailure("invalid_core_plan", f"{iri}: a shape without its expression_path")
        self.shape_nodes.append({"expression_path": plan["expression_path"], "shape_iri": str(iri), "role": role})


def generate_core_artifact(plan, shape_namespace: str, requirement: str,
                           shape_prefix: Optional[str] = None) -> ConstraintArtifact:
    """One CORE ``ConstraintPlan`` as a ``ConstraintArtifact``. Raises GenerationFailure."""
    if plan.get("implementation") != "CORE" or not isinstance(plan.get("core_plan"), dict):
        raise GenerationFailure("invalid_core_plan", "not a CORE plan with a core_plan")
    target = plan.get("target") or {}
    if not is_target_spec(target):
        raise GenerationFailure("invalid_core_plan", f"unsupported target {target!r}")
    writer = _Writer(f"{shape_namespace}{requirement}-{plan['constraint_id']}")
    root = writer.root(plan["core_plan"], target)
    writer.graph.bind("sh", SH)
    writer.graph.bind("xsd", XSD)
    if shape_prefix:
        writer.graph.bind(shape_prefix, shape_namespace)
    return {
        "constraint_id": plan["constraint_id"],
        "implementation": "CORE",
        "generation_mode": "COMPILED_CORE",
        "graph": writer.graph,
        "root_shape_iri": str(root),
        "shape_nodes": writer.shape_nodes,
        "planning_reasons": copy.deepcopy(plan["planning_reasons"]),
    }


class CoreGeneratorAgent(Agent[WorkflowState]):
    """CORE plans -> SHACL artifacts, mechanically. SKIPPED and SPARQL plans are
    left alone (not errors). Reads ``constraint_plans`` and, from the request,
    only the shape namespace, the shape prefix and the requirement's identity."""

    name = "core_generator"

    def __call__(self, state: WorkflowState) -> dict:
        results, request = state.get("constraint_plans"), state.get("request")
        if results is None or request is None:
            return self._failed("missing_input", "the state lacks constraint plans or the request", None)
        plans = [r["plan"] for r in results if r["status"] == "PLANNED" and r["plan"]["implementation"] == "CORE"]
        if not plans:
            return {"core_artifacts": []}
        generation = generation_options(request.options)
        namespace = generation.get("shape_namespace") or ""
        if not namespace:
            return self._failed("missing_shape_namespace",
                                "the request's generation options carry no shape_namespace", None)
        artifacts = []
        for plan in plans:
            try:
                artifacts.append(generate_core_artifact(plan, namespace, requirement_key(request),
                                                        generation.get("shape_prefix") or None))
            except GenerationFailure as failure:
                return self._failed(failure.type, str(failure), plan.get("constraint_id"))
            except Exception as exc:
                return self._failed("internal_generation_error", f"{type(exc).__name__}: {exc}",
                                    plan.get("constraint_id"))
            logger.info(f"[core] {plan['constraint_id']}: {len(artifacts[-1]['graph'])} triples, "
                        f"{len(artifacts[-1]['shape_nodes'])} shapes")
        return {"core_artifacts": artifacts}

    @staticmethod
    def _failed(error_type: str, message: str, constraint_id: Optional[str]) -> dict:
        error: ArtifactGenerationError = {"type": error_type, "message": message, "constraint_id": constraint_id}
        logger.warn(f"[core] failed ({constraint_id or 'all constraints'}): {error_type}: {message}")
        return {"core_artifacts": [], "core_generation_error": error}
