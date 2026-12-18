"""SHACL target declarations and their stable target kinds."""

from __future__ import annotations

from rdflib import SH

TARGET_PREDICATES = {"CLASS": SH.targetClass, "NODE": SH.targetNode, "SUBJECTS_OF": SH.targetSubjectsOf,
                     "OBJECTS_OF": SH.targetObjectsOf}
TARGET_KIND_OF = {predicate: kind for kind, predicate in TARGET_PREDICATES.items()}
# Every way a shape can declare focus nodes, sh:target (SHACL-AF) included.
TARGET_DECLARATIONS = (*TARGET_PREDICATES.values(), SH.target)
