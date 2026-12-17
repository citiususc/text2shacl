"""Documentation the Document Composer may add to the final document, and where it comes from.

The Composer reads no requirement text, so under the default conventions the only source a label, a name, a
description or a comment can faithfully come from is the ontology's own metadata about the terms the shapes already
use: a NodeShape's target classes and a PropertyShape's path. ``documentation_sources`` collects that metadata for the
inventory's terms; ``unsupported_annotations`` keeps the plan's annotations that copy one of those literals and drops
(and reports) every other one. When the user gave composition instructions, they may ask for any documentation, and
nothing is filtered. Annotations never change what is validated either way.
"""
from __future__ import annotations

import copy
import re
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from rdflib import DCTERMS, Graph, Literal, RDFS, SKOS, URIRef
from rdflib.namespace import DC

MAX_LENGTH = 2000  # a longer literal cannot be an annotation (composition: at most 2000 characters); never truncated
SOURCES = ((RDFS.label, "rdfs:label"), (SKOS.prefLabel, "skos:prefLabel"), (RDFS.comment, "rdfs:comment"),
           (SKOS.definition, "skos:definition"), (DCTERMS.description, "dcterms:description"),
           (DC.description, "dc:description"))
UNSUPPORTED = "no_documentation_source"
_TARGET_CLASS = "http://www.w3.org/ns/shacl#targetClass"


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def documentation_terms(inventory: Mapping) -> List[str]:
    """The terms a plan may document: each constraint's target classes and its direct property shapes' IRI paths."""
    terms = set()
    for item in inventory.get("constraints") or ():
        terms.update(t["value"].strip("<>") for t in item["targets"] if t["predicate"] == _TARGET_CLASS)
        terms.update(p["path_iri"] for p in item["property_shapes"] if p.get("path_iri"))
    return sorted(terms)


def documentation_sources(ontology: Optional[Graph], terms: Iterable[str]) -> Dict[str, List[dict]]:
    """{term: [{source, value, language}]}: the ontology's labels, comments, definitions and descriptions of each term
    (non-blank literals of at most ``MAX_LENGTH`` characters), in a deterministic order."""
    found: Dict[str, List[dict]] = {}
    if ontology is None:
        return found
    for term in sorted(set(terms)):
        entries = sorted({(name, str(o), o.language) for predicate, name in SOURCES
                          for o in ontology.objects(URIRef(term), predicate)
                          if isinstance(o, Literal) and str(o).strip() and len(str(o)) <= MAX_LENGTH},
                         key=lambda e: (e[0], e[2] or "", e[1]))
        if entries:
            found[term] = [{"source": name, "value": value, "language": language} for name, value, language in entries]
    return found


def _subjects(inventory) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    targets = {c["key"]: [t["value"].strip("<>") for t in c["targets"] if t["predicate"] == _TARGET_CLASS]
               for c in inventory["constraints"]}
    paths = {p["handle"]: [p["path_iri"]] if p.get("path_iri") else []
             for c in inventory["constraints"] for p in c["property_shapes"]}
    return targets, paths


def unsupported_annotations(plan: Mapping, inventory: Mapping, documentation: Mapping[str, List[dict]]
                            ) -> Tuple[Mapping, List[dict]]:
    """(the plan without the annotations no documentation source supports, the dropped annotations and where they
    were). An annotation is supported when its text (whitespace aside) is one of the source literals of the shape's
    terms, with that literal's language tag or none. A malformed plan is returned unchanged: its validation reports
    it."""
    if not isinstance(plan, Mapping) or not isinstance(plan.get("node_shapes"), list):
        return plan, []
    targets, paths = _subjects(inventory)
    result, dropped = copy.deepcopy(dict(plan)), []

    def supported(terms):
        return {(_normal(e["value"]), e["language"]) for term in terms for e in documentation.get(term, ())}

    def keep(entry, terms, where):
        annotations = entry.get("annotations")
        if not isinstance(annotations, list):
            return
        allowed, kept = supported(terms), []
        for n, annotation in enumerate(annotations):
            if not isinstance(annotation, Mapping) or not isinstance(annotation.get("value"), str):
                kept.append(annotation)
                continue
            text, language = _normal(annotation["value"]), annotation.get("language")
            if (text, language) in allowed or (language is None and any(text == a for a, _ in allowed)):
                kept.append(annotation)
            else:
                dropped.append({"where": f"{where}.annotations.{n}", "predicate": annotation.get("predicate"),
                                "value": annotation["value"], "language": language, "reason": UNSUPPORTED})
        entry["annotations"] = kept

    for n, entry in enumerate(result["node_shapes"]):
        if not isinstance(entry, dict):
            continue
        keys = entry.get("constraints") if isinstance(entry.get("constraints"), list) else []
        keep(entry, sorted({t for k in keys if isinstance(k, str) for t in targets.get(k, ())}), f"node_shapes.{n}")
        for j, prop in enumerate(entry.get("property_shapes") if isinstance(entry.get("property_shapes"), list) else []):
            if isinstance(prop, dict):
                sources = prop.get("sources") if isinstance(prop.get("sources"), list) else []
                keep(prop, sorted({t for h in sources if isinstance(h, str) for t in paths.get(h, ())}),
                     f"node_shapes.{n}.property_shapes.{j}")
    return result, dropped


__all__ = ["documentation_terms", "documentation_sources", "unsupported_annotations", "UNSUPPORTED", "SOURCES"]
