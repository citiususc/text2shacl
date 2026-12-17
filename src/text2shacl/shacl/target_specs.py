"""SHACL targets: the one place that knows, per ``TargetSpec`` kind, how a
target is written on a root shape and what makes a node one of its focus nodes.

Every generator, validator and oracle goes through these helpers; none of them
names ``sh:targetClass`` (or any other target predicate) itself.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from rdflib import OWL, RDF, RDFS, SH, BNode, Graph, URIRef

from text2shacl.workflows.state import TARGET_KINDS, TargetSpec
from text2shacl.shacl.targets import TARGET_DECLARATIONS, TARGET_KIND_OF, TARGET_PREDICATES

# The kind -> predicate mapping is SHACL's, shared with the external input merge (``text2shacl.shacl.targets``).
_PREDICATES, _KINDS = TARGET_PREDICATES, TARGET_KIND_OF


# What a target's focus nodes are, by kind, for the models that implement or judge it.
TARGET_FOCUS_NODES = {
    "CLASS": "the instances of this class (sh:targetClass)",
    "NODE": "this resource itself, the one focus node (sh:targetNode); not the instances of anything",
    "SUBJECTS_OF": "the subjects of this property's triples (sh:targetSubjectsOf)",
    "OBJECTS_OF": "the objects of this property's triples (sh:targetObjectsOf)"}
# The critic's case contract for the node "focus", by kind (CLASS: as it always was).
CASE_FOCUS_RULES = {
    "CLASS": "the local node 'focus' is the instance of the target under test; its rdf:type is added for you",
    "NODE": "the local node 'focus' is the target node itself (the application writes it as the target IRI); "
            "add no rdf:type for it",
    "SUBJECTS_OF": "the local node 'focus' is a subject of the target property under test; unless a triple of yours "
                   "gives it a value of that property, the application adds one (to a fresh node)",
    "OBJECTS_OF": "the local node 'focus' is an object of the target property under test; unless a triple of yours "
                  "makes it a value of that property, the application adds one (from a fresh node)"}


def configured_target_fields(target) -> dict:
    """For a configured target (origin CONFIGURED), its kind and what its focus
    nodes are, to add to a payload's target; nothing for a target the Target
    Selector chose among the linked terms (always a class)."""
    if target.get("origin") != "CONFIGURED":
        return {}
    return {"kind": target["kind"], "focus_nodes": TARGET_FOCUS_NODES[target["kind"]]}


def target_spec(kind: str, iri: str) -> TargetSpec:
    """A checked ``TargetSpec``. Raises ValueError for an unknown kind or a non-IRI."""
    if kind not in TARGET_KINDS:
        raise ValueError(f"unknown target kind {kind!r}")
    if not isinstance(iri, str) or not iri:
        raise ValueError(f"a {kind} target needs an IRI, not {iri!r}")
    return {"kind": kind, "iri": iri}


def is_target_spec(value) -> bool:
    return (isinstance(value, dict) and value.get("kind") in TARGET_KINDS and isinstance(value.get("iri"), str)
            and bool(value["iri"]))


def shacl_target_predicate(kind: str) -> URIRef:
    """The SHACL target predicate of a kind: sh:targetClass, sh:targetNode,
    sh:targetSubjectsOf or sh:targetObjectsOf."""
    if kind not in _PREDICATES:
        raise ValueError(f"unknown target kind {kind!r}")
    return _PREDICATES[kind]


def target_predicate_name(kind: str) -> str:
    """The predicate of a kind as written in messages: "sh:targetClass", ..."""
    return "sh:" + str(shacl_target_predicate(kind))[len(str(SH)):]


def describe_target(target: TargetSpec) -> str:
    """A target for messages: "sh:targetClass http://...", ..."""
    return f"{target_predicate_name(target['kind'])} {target['iri']}"


def target_triple(root, target: TargetSpec):
    """The triple declaring ``target`` on ``root``."""
    return (root, shacl_target_predicate(target["kind"]), URIRef(target["iri"]))


def declared_targets(graph: Graph, root) -> List[Tuple[URIRef, object]]:
    """Every target declaration on ``root``: (predicate, object), of any kind."""
    return sorted(((p, o) for p in TARGET_DECLARATIONS for o in graph.objects(root, p)), key=str)


def root_target(graph: Graph, root) -> Optional[TargetSpec]:
    """``root``'s target when it declares exactly one, of a known kind, on an IRI; else None."""
    declared = declared_targets(graph, root)
    if len(declared) != 1:
        return None
    predicate, value = declared[0]
    if predicate not in _KINDS or not isinstance(value, URIRef):
        return None
    return {"kind": _KINDS[predicate], "iri": str(value)}


def focus_membership_triples(focus, target: TargetSpec, data: Optional[Graph] = None) -> list:
    """The triples that make ``focus`` a focus node of ``target``: CLASS, an
    rdf:type; NODE, none (the focus is the target IRI itself); SUBJECTS_OF /
    OBJECTS_OF P, one P triple with ``focus`` as its subject / object (a fresh
    blank node at the other end) — none when ``data`` already has one: a
    focus node of a property target is a node with a value of it, so a case
    can never have none."""
    kind, iri = target["kind"], URIRef(target["iri"])
    if kind == "CLASS":
        return [(focus, RDF.type, iri)]
    if kind == "NODE":
        return []
    if kind == "SUBJECTS_OF":
        return [] if data is not None and (focus, iri, None) in data else [(focus, iri, BNode())]
    if kind == "OBJECTS_OF":
        return [] if data is not None and (None, iri, focus) in data else [(BNode(), iri, focus)]
    raise ValueError(f"unknown target kind {kind!r}")


def focus_node(target: TargetSpec, local_focus):
    """The node a case's focus is: the target IRI itself for a NODE target,
    else ``local_focus`` (a node the case invents)."""
    return URIRef(target["iri"]) if target["kind"] == "NODE" else local_focus


# -- a configured target, checked against the ontology (before any model call) --------------------------------

_CLASS_TYPES = (OWL.Class, RDFS.Class)
_PROPERTY_TYPES = {OWL.ObjectProperty: "object_property", OWL.DatatypeProperty: "datatype_property",
                   OWL.AnnotationProperty: "annotation_property", RDF.Property: "property"}
# OWL property characteristics that only an object property can have.
_OBJECT_CHARACTERISTICS = (OWL.InverseFunctionalProperty, OWL.TransitiveProperty, OWL.SymmetricProperty,
                           OWL.AsymmetricProperty, OWL.ReflexiveProperty, OWL.IrreflexiveProperty)
# Where a term is used as a class, though not declared one.
_CLASS_USES = ((RDFS.domain, "object"), (RDFS.range, "object"), (RDFS.subClassOf, "subject"),
               (RDFS.subClassOf, "object"), (OWL.equivalentClass, "subject"), (OWL.equivalentClass, "object"))


class TargetConfigurationError(ValueError):
    """A configured target or property the ontology does not support: an
    invalid configuration, raised before any model is called."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field, self.detail = field, message


def _in_graph(graph: Graph, node: URIRef) -> bool:
    return (node, None, None) in graph or (None, node, None) in graph or (None, None, node) in graph


def _class_evidence(graph: Graph, node: URIRef) -> Tuple[bool, bool]:
    """(declared a class, used as one): rdf:type owl:Class / rdfs:Class; the
    object of an rdf:type, or a term of rdfs:domain, rdfs:range,
    rdfs:subClassOf or owl:equivalentClass."""
    types = set(graph.objects(node, RDF.type))
    declared = any(t in types for t in _CLASS_TYPES)
    used = (None, RDF.type, node) in graph or any(
        ((None, p, node) if side == "object" else (node, p, None)) in graph for p, side in _CLASS_USES)
    return declared, used


def property_types(graph: Graph, node: URIRef) -> set:
    """Every property type ``node`` is declared with, over all its rdf:types:
    object_property, datatype_property, annotation_property, property."""
    types = set(graph.objects(node, RDF.type))
    found = {name for rdf_type, name in _PROPERTY_TYPES.items() if rdf_type in types}
    if any(t in types for t in _OBJECT_CHARACTERISTICS):
        found.add("object_property")
    if OWL.FunctionalProperty in types:
        found.add("property")
    return found


def check_configured_class(graph: Graph, iri: str) -> List[str]:
    """A configured CLASS target against the ontology: accepted when declared a
    class or used as one (punning with a property is accepted); accepted with a
    warning when the IRI is in the ontology with neither; refused when absent,
    or declared only as a property. Returns the warnings."""
    node = URIRef(iri)
    if not _in_graph(graph, node):
        raise TargetConfigurationError("target.iri", f"{iri} is not in the ontology")
    declared, used = _class_evidence(graph, node)
    if declared or used:
        return []
    if property_types(graph, node) or (None, node, None) in graph:
        raise TargetConfigurationError("target.iri", f"{iri} is declared or used only as a property, not a class")
    return [f"target.iri: {iri} is in the ontology but neither declared nor used as a class"]


_SCHEMA_NAMESPACES = (str(RDF), str(RDFS), str(OWL))


def check_configured_node(graph: Graph, iri: str) -> List[str]:
    """A configured NODE target: refused when absent from the ontology;
    accepted, with a warning when it is also a class or a property (a schema
    term validated as a resource) or has no rdf:type."""
    node = URIRef(iri)
    if not _in_graph(graph, node):
        raise TargetConfigurationError("target.iri", f"{iri} is not in the ontology")
    declared, used = _class_evidence(graph, node)
    if declared or used or property_types(graph, node) or (None, node, None) in graph:
        return [f"target.iri: the node {iri} is also a schema term (a class or a property)"]
    if not [t for t in graph.objects(node, RDF.type) if not str(t).startswith(_SCHEMA_NAMESPACES)] \
            and (node, RDF.type, OWL.NamedIndividual) not in graph:
        return [f"target.iri: the node {iri} has no rdf:type"]
    return []


def check_configured_property_target(graph: Graph, iri: str, objects: bool) -> List[str]:
    """A configured SUBJECTS_OF / OBJECTS_OF target property: accepted when the
    ontology declares it a property or uses it as a predicate; refused when
    absent or a class and nothing else. OBJECTS_OF also refuses a property
    declared a datatype property and not an object one: its objects are
    literals, from which no path of a meaning can start. An annotation
    property is accepted with a warning."""
    field = "target.iri"
    node = URIRef(iri)
    if not _in_graph(graph, node):
        raise TargetConfigurationError(field, f"{iri} is not in the ontology")
    types = property_types(graph, node)
    if not types and (None, node, None) not in graph:
        raise TargetConfigurationError(field, f"{iri} is not a property (declared or used as a predicate)")
    if objects and "datatype_property" in types and "object_property" not in types:
        raise TargetConfigurationError(field, f"{iri} is a datatype property: the objects of its triples are "
                                              f"literals, which no constraint path can start from")
    if types == {"annotation_property"}:
        return [f"{field}: {iri} is an annotation property"]
    return []


def check_configured_target(graph: Graph, kind: str, iri: str) -> List[str]:
    """A configured target of any kind against the ontology: the warnings, or TargetConfigurationError."""
    if kind == "CLASS":
        return check_configured_class(graph, iri)
    if kind == "NODE":
        return check_configured_node(graph, iri)
    if kind in ("SUBJECTS_OF", "OBJECTS_OF"):
        return check_configured_property_target(graph, iri, objects=kind == "OBJECTS_OF")
    raise TargetConfigurationError("target.type", f"unknown target kind {kind!r}")


def check_configured_property(graph: Graph, iri: str, declared_type: Optional[str]) -> Tuple[str, str]:
    """A configured target property against the ontology: (its type, how that
    type was obtained — "explicit" or "derived"). Its types
    are read from all its rdf:types: one specific type is that type; only
    rdf:Property, or a predicate the ontology uses without typing it, is
    "property". Refused when absent, a class and nothing else, declared both an
    object and a datatype property without a configured type choosing one, or
    of a type other than the configured one (``property`` fits any)."""
    node = URIRef(iri)
    if not _in_graph(graph, node):
        raise TargetConfigurationError("target.property.iri", f"{iri} is not in the ontology")
    types = property_types(graph, node)
    used_as_predicate = (None, node, None) in graph
    if not types and not used_as_predicate:
        declared, used = _class_evidence(graph, node)
        what = "a class" if declared or used else "neither declared nor used as a property"
        raise TargetConfigurationError("target.property.iri", f"{iri} is {what}, not a property")
    specific = types - {"property"}
    if declared_type is not None:
        if declared_type != "property" and specific and declared_type not in specific:
            raise TargetConfigurationError(
                "target.property.type", f"{iri} is declared {' and '.join(sorted(specific))}, not {declared_type}")
        return declared_type, "explicit"
    if len(specific) > 1:
        raise TargetConfigurationError(
            "target.property.type", f"{iri} is declared {' and '.join(sorted(specific))}; configure which one")
    return (next(iter(specific)) if specific else "property"), "derived"
