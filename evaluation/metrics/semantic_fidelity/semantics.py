"""The three semantic objects of the fidelity evaluation, run on witnesses (evaluation-only).

    R  reference semantics   executable SHACL (the gold, isolated), run by pySHACL
    I  Semantic IR semantics  ``semantic_validation.holds`` (the normative oracle), never the compiler
    A  artifact semantics     the generated SHACL (Core or SHACL-SPARQL), run by pySHACL

Every object answers the same question with one polarity: does the witness's focus node SATISFY the condition, or
VIOLATE it (UNASSESSABLE when it cannot be run)? The condition is evaluated on a controlled focus: a SHACL object has
every target removed and its roots targeted at the witness's focus (``sh:targetNode``), so a target difference never
hides the condition; targets are compared on their own (``fidelity.target_fidelity``). SHACL-SPARQL keeps its own
convention (the SELECT returns violations; pySHACL turns each row into a validation result), so a violation is always
"a validation result for the focus", whatever the technology.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Dict, Iterable, List, Optional

from pyshacl import validate
from rdflib import OWL, RDF, RDFS, SH, Graph, URIRef

from evaluation.metrics.semantic_fidelity import graphs
from text2shacl.semantic_ir.semantics import holds

SATISFIES, VIOLATES, UNASSESSABLE = "SATISFIES", "VIOLATES", "UNASSESSABLE"
ORACLE = "ORACLE"


class Semantics:
    """One semantic object. ``targets``: its TargetSpec list (None: no target to compare, e.g. NO_CONSTRAINT);
    ``implementation``: ORACLE, CORE or SPARQL (who runs it); ``witness_sources``: (expression, target) pairs the
    witness builder may read; ``vocabulary``: property and class IRIs it names."""

    kind = "ABSTRACT"
    implementation = ORACLE

    def __init__(self, label: str):
        self.label = label
        self.targets: Optional[List[dict]] = None
        self.witness_sources: List[tuple] = []
        self.witness_limitations: List[str] = []
        self.vocabulary: set = set()
        self.stats = {"executions": 0, "cache_hits": 0, "errors": 0}

    def outcome(self, witness) -> str:
        raise NotImplementedError


class IRSemantics(Semantics):
    kind = "IR"

    def __init__(self, expression: dict, target: Optional[dict], label: str = "I"):
        super().__init__(label)
        self.expression = expression
        self.targets = [dict(target)] if target else None
        self.witness_sources = [(expression, target)]
        self.vocabulary = expression_vocabulary(expression)
        self._cache: Dict[str, str] = {}

    def outcome(self, witness) -> str:
        key = witness["key"]
        if key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[key]
        self.stats["executions"] += 1
        try:
            result = SATISFIES if holds(self.expression, witness["graph"], witness["focus"]) else VIOLATES
        except Exception:  # noqa: BLE001 - an IR the oracle cannot evaluate is unassessable here, never a verdict
            self.stats["errors"] += 1
            result = UNASSESSABLE
        self._cache[key] = result
        return result


class NoConstraint(Semantics):
    """NO_CONSTRAINT: the interpretation imposes nothing, so every focus satisfies it."""

    kind = "NO_CONSTRAINT"

    def outcome(self, witness) -> str:
        return SATISFIES


class ShaclSemantics(Semantics):
    kind = "SHACL"

    def __init__(self, graph, roots: Optional[Iterable] = None, label: str = "A"):
        super().__init__(label)
        source = graphs.parse(graph)
        self.roots = sorted((URIRef(r) if isinstance(r, str) else r for r in roots), key=str) if roots is not None \
            else graphs.target_shapes(source)
        self.graph = graphs.isolate(source, self.roots)
        explicit = [t for root in self.roots for t in graphs.targets_of(self.graph, root)]
        self.targets = sorted({(t["kind"], t["iri"]): t for t in explicit}.values(),
                              key=lambda t: (t["kind"], t["iri"])) if explicit else []
        self.implementation = "SPARQL" if (None, SH.sparql, None) in self.graph else "CORE"
        self.predicates = frozenset(self.graph.predicates())
        self._condition = self._condition_graph()
        self._cache: Dict[str, str] = {}
        self.digest = hashlib.sha256("\n".join(graphs.ntriples(self.graph)).encode()).hexdigest()[:16]
        self.vocabulary = shacl_vocabulary(self.graph)
        self._read_witness_sources()

    def _condition_graph(self) -> Graph:
        """The shapes with every target removed (explicit, and implicit class targets), so that only the roots,
        targeted at a witness's focus, are evaluated."""
        out = Graph()
        # every subject here is part of a shape's meaning (``graphs.shape_closure``): a class typing on any of them is an
        # implicit target, whether or not the node is typed sh:NodeShape (a shape referred to from sh:or, ...)
        for s, p, o in self.graph:
            if p in graphs.TARGETS:
                continue
            if p == RDF.type and o in (RDFS.Class, OWL.Class):
                continue
            out.add((s, p, o))
        return out

    def _read_witness_sources(self):
        """The gold adapter's reading of each root, used only to build witnesses (never as the reference itself)."""
        from evaluation.metrics.semantic_fidelity import references  # the adapter lives with the reference reader
        for root in self.roots:
            expression, problem = references.structural_reading(self.graph, root)
            target = (graphs.targets_of(self.graph, root) or [None])[0]
            if expression is not None:
                self.witness_sources.append((expression, target))
            elif problem:
                self.witness_limitations.append(f"{root}: {problem}")

    def outcome(self, witness) -> str:
        key = witness["key"]
        if key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[key]
        self.stats["executions"] += 1
        shapes = Graph()
        shapes += self._condition
        for root in self.roots:
            shapes.add((root, SH.targetNode, witness["focus"]))
        data = Graph()
        data += witness["graph"]
        try:
            with graphs.quiet_engine():
                _, report, _ = validate(data, shacl_graph=shapes)
            focus_results = set(report.objects(None, SH.focusNode))
            result = VIOLATES if witness["focus"] in focus_results else SATISFIES
        except Exception:  # noqa: BLE001 - the engine cannot run this shapes graph: unassessable, never a mismatch
            self.stats["errors"] += 1
            result = UNASSESSABLE
        self._cache[key] = result
        return result


def ir_semantics(expression: dict, target: Optional[dict] = None, label: str = "I") -> IRSemantics:
    return IRSemantics(copy.deepcopy(expression), target, label)


def shacl_semantics(graph, roots: Optional[Iterable] = None, label: str = "A") -> ShaclSemantics:
    return ShaclSemantics(graph, roots, label)


def no_constraint(label: str = "I") -> NoConstraint:
    return NoConstraint(label)


def conjunction(members: List[IRSemantics], label: str = "I") -> IRSemantics:
    """AND of several IR objects (the joint interpretation of a gold unit Text2SHACL split over several constraints). The
    target is the members' common one; members with different targets have no common target (None)."""
    if len(members) == 1:
        return members[0]
    targets = {tuple(sorted(t.items())) for m in members for t in (m.targets or [])}
    target = dict(next(iter(targets))) if len(targets) == 1 and all(m.targets for m in members) else None
    expression = {"kind": "LOGICAL", "operator": "AND", "operands": [m.expression for m in members],
                  "mention_ids": [], "supporting_fact_ids": []}
    joint = IRSemantics(expression, target, label)
    joint.witness_sources = [source for m in members for source in m.witness_sources]
    return joint


def union(members: List[ShaclSemantics], label: str = "A") -> ShaclSemantics:
    """AND of several SHACL objects: their isolated graphs together, every root a root (a focus conforms when it
    conforms to each). Their named shapes must not collide (a constraint's shapes are named after it)."""
    if len(members) == 1:
        return members[0]
    graph = Graph()
    for member in members:
        graph += member.graph
    return ShaclSemantics(graph, roots=[root for member in members for root in member.roots], label=label)


# -- vocabulary ---------------------------------------------------------------------------------------------------

def expression_vocabulary(node) -> set:
    """Property and class IRIs an IR names (values and ignored properties excluded)."""
    out = set()
    if isinstance(node, dict):
        if "property_iri" in node:
            out.add(node["property_iri"])
        if node.get("value_kind") == "CLASS" and node.get("class_iri"):
            out.add(node["class_iri"])
        for key, value in node.items():
            if key not in ("values", "value", "right_literal", "ignored_properties"):
                out |= expression_vocabulary(value)
    elif isinstance(node, list):
        for value in node:
            out |= expression_vocabulary(value)
    return out


def path_properties(graph: Graph, path) -> set:
    """The property IRIs of a SHACL path (predicate, sequence, inverse, alternative, ...)."""
    if isinstance(path, URIRef):
        return {str(path)}
    out = set()
    for node in graphs.closure(graph, [path]):
        for p, o in graph.predicate_objects(node):
            if isinstance(o, URIRef) and p not in (RDF.rest,) and o != RDF.nil:
                out.add(str(o))
    return out


def shacl_vocabulary(graph: Graph) -> set:
    out = set()
    for path in graph.objects(None, SH.path):
        out |= path_properties(graph, path)
    for p in (SH.lessThan, SH.lessThanOrEquals, SH.equals, SH.disjoint):
        out |= {str(o) for o in graph.objects(None, p) if isinstance(o, URIRef)}
    out |= {str(o) for o in graph.objects(None, SH["class"]) if isinstance(o, URIRef)}
    return out
