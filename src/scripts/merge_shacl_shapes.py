"""
merge_shacl_shapes.py

Merge two SHACL TTL files (the Astrea baseline and the multi-agent generated
output) into a single TTL using one of two strategies.

Usage:
    python src/scripts/merge_shacl_shapes.py astrea.ttl generated.ttl --technique priority-llm
    python src/scripts/merge_shacl_shapes.py astrea.ttl generated.ttl --technique restrictive

Strategies
----------

priority-llm (default)
    The generated shapes are treated as the primary source of truth.
    Astrea shapes are used only as a fallback for paths/classes not covered
    by the generated output.

    For PropertyShapes (matched by sh:path):
      - Generated has shapes for a path  → use ONLY generated shapes
      - Generated has NO shapes for a path → use Astrea shapes as fallback

    For NodeShapes (matched by sh:targetClass):
      - Generated has shapes for a class  → use ONLY generated shapes
      - Generated has NO shapes for a class → use Astrea shapes as fallback

    Rationale: empirical evaluation showed that the LLM-generated shapes match
    the gold standard better than a symmetric merge. Astrea's automatically
    generated shapes introduce false positives that contaminate the merged
    output and lower precision significantly.

restrictive
    Symmetric merge that keeps the MOST RESTRICTIVE constraint from both
    sources for each property path / target class.

    Merging rules:
      sh:minCount, sh:minInclusive, sh:minExclusive, sh:minLength  → HIGHER wins
      sh:maxCount, sh:maxInclusive, sh:maxExclusive, sh:maxLength  → LOWER wins
      sh:closed, sh:uniqueLang                                      → True wins
      sh:in, sh:languageIn                                          → INTERSECTION
      sh:nodeKind                                                   → most specific wins
      sh:datatype, sh:class                                         → equal required, warn if different
      sh:pattern, sh:hasValue                                       → keep BOTH (ANDed)
      everything else                                               → prefer generated, dedupe

Output
------
    out/integrations/{technique}/{generated_stem}_{technique}.ttl
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF, SH, XSD

from Logger import Logger

logger = Logger()

# ---------------------------------------------------------------------------
# Paths — anchored to project root so the module works regardless of the
# working directory from which the process is launched.
# ---------------------------------------------------------------------------
_PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_INTEGRATIONS_DIR = os.path.join(_PROJECT_ROOT, "out", "integrations")


# ---------------------------------------------------------------------------
# Custom namespaces
# ---------------------------------------------------------------------------

ERA = Namespace("http://data.europa.eu/949/")


# ---------------------------------------------------------------------------
# Constraint classification (used by restrictive strategy)
# ---------------------------------------------------------------------------

_HIGHER_WINS: Set[URIRef] = {
    SH.minCount,
    SH.minInclusive,
    SH.minExclusive,
    SH.minLength,
}

_LOWER_WINS: Set[URIRef] = {
    SH.maxCount,
    SH.maxInclusive,
    SH.maxExclusive,
    SH.maxLength,
}

_TRUE_WINS: Set[URIRef] = {
    SH.closed,
    SH.uniqueLang,
}

_SET_INTERSECTION: Set[URIRef] = {
    SH["in"],
    SH.languageIn,
}

_EQUALITY_CHECK: Set[URIRef] = {
    SH.datatype,
    SH["class"],
}

_KEEP_ALL: Set[URIRef] = {
    SH.pattern,
    SH.hasValue,
}

_NODE_KIND_SPECIFICITY: Dict[URIRef, int] = {
    SH.BlankNodeOrIRI:     1,
    SH.BlankNodeOrLiteral: 1,
    SH.IRIOrLiteral:       1,
    SH.BlankNode:          2,
    SH.IRI:                2,
    SH.Literal:            2,
}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _sanitize_graph(g: Graph, source_label: str) -> Graph:
    """
    Remove triples that would prevent serialization:
      - Subject, predicate, or object is a URIRef with spaces or an invalid scheme.
      - Object is a Literal with value 'inf' typed as a numeric XSD type.
      - Object is a BNode heading an RDF list that contains invalid URIs.
    """
    import urllib.parse

    def _is_valid_uri(uri: str) -> bool:
        try:
            parsed = urllib.parse.urlparse(uri)
            return bool(parsed.scheme) and parsed.scheme in (
                "http", "https", "urn", "file", "ftp"
            ) and " " not in uri
        except Exception:
            return False

    _NUMERIC_XSD = {
        str(XSD.integer), str(XSD.int), str(XSD.long), str(XSD.short),
        str(XSD.decimal), str(XSD.float), str(XSD.double),
        str(XSD.nonNegativeInteger), str(XSD.positiveInteger),
    }

    to_remove = []

    for s, p, o in g:
        for node in (s, p):
            if isinstance(node, URIRef) and not _is_valid_uri(str(node)):
                logger.warn(f"{source_label}: removing triple with invalid URI in s/p: {node!r}")
                to_remove.append((s, p, o))
                break

        if (s, p, o) not in to_remove:
            if isinstance(o, URIRef) and not _is_valid_uri(str(o)):
                logger.warn(f"{source_label}: removing triple with invalid URI in o: {o!r}")
                to_remove.append((s, p, o))

            elif isinstance(o, Literal):
                if (
                    str(o).lower() in ("inf", "-inf", "infinity", "-infinity")
                    and str(o.datatype) in _NUMERIC_XSD
                ):
                    logger.warn(f"{source_label}: removing invalid literal {o!r}")
                    to_remove.append((s, p, o))

            elif isinstance(o, BNode):
                try:
                    items = list(Collection(g, o))
                    invalid_items = [
                        item for item in items
                        if isinstance(item, URIRef) and not _is_valid_uri(str(item))
                    ]
                    if invalid_items:
                        for bad in invalid_items:
                            logger.warn(
                                f"{source_label}: invalid URI inside RDF list "
                                f"(predicate {p}): {bad!r} — removing entire triple"
                            )
                        to_remove.append((s, p, o))
                except Exception:
                    pass

    for triple in to_remove:
        g.remove(triple)

    if to_remove:
        logger.info(f"{source_label}: removed {len(to_remove)} invalid triple(s).")

    return g


def _copy_shape(source: Graph, output: Graph, shape_uri: Any) -> None:
    """Copy all triples rooted at shape_uri into output, following blank nodes."""
    visited: Set[Any] = set()

    def _copy(subject: Any) -> None:
        if isinstance(subject, BNode) and subject in visited:
            return
        if isinstance(subject, BNode):
            visited.add(subject)
        for p, o in source.predicate_objects(subject):
            output.add((subject, p, o))
            if isinstance(o, BNode):
                _copy(o)

    _copy(shape_uri)


def _index_property_shapes(graph: Graph) -> Dict[URIRef, List[Any]]:
    """Return {sh:path → [shape_uri, ...]} for all PropertyShapes."""
    result: Dict[URIRef, List[Any]] = {}
    for shape in graph.subjects(RDF.type, SH.PropertyShape):
        path = graph.value(shape, SH.path)
        if path is None:
            continue
        if not isinstance(path, URIRef):
            logger.warn(f"Skipping shape {shape} — complex sh:path not supported: {path}")
            continue
        result.setdefault(path, []).append(shape)
    return result


def _index_node_shapes(graph: Graph) -> Dict[URIRef, List[Any]]:
    """Return {sh:targetClass → [shape_uri, ...]}."""
    result: Dict[URIRef, List[Any]] = {}
    for shape in graph.subjects(RDF.type, SH.NodeShape):
        for tc in graph.objects(shape, SH.targetClass):
            if isinstance(tc, URIRef):
                result.setdefault(tc, []).append(shape)
    return result


def _make_output_graph(astrea: Graph, generated: Graph) -> Graph:
    """Create output graph with merged prefix bindings (generated wins)."""
    output = Graph()
    for prefix, ns in generated.namespaces():
        output.bind(prefix, ns, override=True)
    for prefix, ns in astrea.namespaces():
        output.bind(prefix, ns, override=False)
    return output


# ---------------------------------------------------------------------------
# Strategy: priority-llm
# ---------------------------------------------------------------------------

class GeneratedFirstMerger:
    """
    Merge using priority-llm strategy.
    Generated shapes take priority; Astrea fills in uncovered paths/classes.
    """

    def __init__(self, astrea: Graph, generated: Graph):
        self.astrea    = astrea
        self.generated = generated
        self.output    = _make_output_graph(astrea, generated)

    def merge(self) -> Graph:
        prop_stats = self._merge_property_shapes()
        node_stats = self._merge_node_shapes()
        logger.info(f"PropertyShapes: {prop_stats}")
        logger.info(f"NodeShapes:     {node_stats}")
        return self.output

    def _merge_property_shapes(self) -> str:
        astrea_by_path    = _index_property_shapes(self.astrea)
        generated_by_path = _index_property_shapes(self.generated)
        all_paths = set(astrea_by_path) | set(generated_by_path)

        from_generated = from_astrea = paths_gen = paths_astrea = 0

        for path in all_paths:
            gen_shapes    = generated_by_path.get(path, [])
            astrea_shapes = astrea_by_path.get(path, [])

            if gen_shapes:
                for shape in gen_shapes:
                    _copy_shape(self.generated, self.output, shape)
                    from_generated += 1
                paths_gen += 1
            elif astrea_shapes:
                for shape in astrea_shapes:
                    _copy_shape(self.astrea, self.output, shape)
                    from_astrea += 1
                paths_astrea += 1

        return (
            f"{paths_gen} paths from generated ({from_generated} shapes), "
            f"{paths_astrea} paths from astrea fallback ({from_astrea} shapes) "
            f"(total {len(all_paths)} unique paths)"
        )

    def _merge_node_shapes(self) -> str:
        astrea_by_tc    = _index_node_shapes(self.astrea)
        generated_by_tc = _index_node_shapes(self.generated)
        all_tcs = set(astrea_by_tc) | set(generated_by_tc)

        from_generated = from_astrea = tcs_gen = tcs_astrea = 0

        for tc in all_tcs:
            gen_shapes    = generated_by_tc.get(tc, [])
            astrea_shapes = astrea_by_tc.get(tc, [])

            if gen_shapes:
                for shape in gen_shapes:
                    _copy_shape(self.generated, self.output, shape)
                    from_generated += 1
                tcs_gen += 1
            elif astrea_shapes:
                for shape in astrea_shapes:
                    _copy_shape(self.astrea, self.output, shape)
                    from_astrea += 1
                tcs_astrea += 1

        return (
            f"{tcs_gen} classes from generated ({from_generated} shapes), "
            f"{tcs_astrea} classes from astrea fallback ({from_astrea} shapes) "
            f"(total {len(all_tcs)} unique targetClasses)"
        )


# ---------------------------------------------------------------------------
# Strategy: restrictive
# ---------------------------------------------------------------------------

class RestrictiveMerger:
    """
    Merge using restrictive strategy.
    For each shared path/class, keeps the most restrictive constraint from both sources.
    """

    def __init__(self, astrea: Graph, generated: Graph):
        self.astrea    = astrea
        self.generated = generated
        self.output    = _make_output_graph(astrea, generated)

    def merge(self) -> Graph:
        prop_stats = self._merge_property_shapes()
        node_stats = self._merge_node_shapes()
        logger.info(f"PropertyShapes: {prop_stats}")
        logger.info(f"NodeShapes:     {node_stats}")
        return self.output

    # ---- Property shapes --------------------------------------------------

    def _merge_property_shapes(self) -> str:
        astrea_by_path    = _index_property_shapes(self.astrea)
        generated_by_path = _index_property_shapes(self.generated)
        all_paths = set(astrea_by_path) | set(generated_by_path)

        merged = copied_gen = copied_astrea = 0

        for path in all_paths:
            astrea_shapes = astrea_by_path.get(path, [])
            gen_shapes    = generated_by_path.get(path, [])

            if astrea_shapes and gen_shapes:
                self._merge_shape_group(astrea_shapes, gen_shapes)
                merged += 1
            elif gen_shapes:
                for shape in gen_shapes:
                    _copy_shape(self.generated, self.output, shape)
                    copied_gen += 1
            elif astrea_shapes:
                for shape in astrea_shapes:
                    _copy_shape(self.astrea, self.output, shape)
                    copied_astrea += 1

        return (
            f"{merged} merged, {copied_gen} from generated only, "
            f"{copied_astrea} from astrea only (total {len(all_paths)} unique paths)"
        )

    def _merge_shape_group(self, astrea_shapes: List[Any], gen_shapes: List[Any]) -> None:
        canonical = gen_shapes[0]
        path      = self.generated.value(canonical, SH.path)

        all_triples: List[Tuple[Any, Any, Graph]] = []
        for shape in gen_shapes:
            for p, o in self.generated.predicate_objects(shape):
                all_triples.append((p, o, self.generated))
        for shape in astrea_shapes:
            for p, o in self.astrea.predicate_objects(shape):
                all_triples.append((p, o, self.astrea))

        by_predicate: Dict[URIRef, List[Tuple[Any, Graph]]] = {}
        for p, o, g in all_triples:
            by_predicate.setdefault(p, []).append((o, g))

        self.output.add((canonical, RDF.type, SH.PropertyShape))
        self.output.add((canonical, SH.path, path))

        for predicate, values in by_predicate.items():
            if predicate in (RDF.type, SH.path):
                continue
            result = self._merge_constraint(predicate, values, canonical)
            if result is None:
                continue
            if isinstance(result, list):
                for v in result:
                    self.output.add((canonical, predicate, v))
            else:
                self.output.add((canonical, predicate, result))

    # ---- Node shapes -------------------------------------------------------

    def _merge_node_shapes(self) -> str:
        astrea_by_tc    = _index_node_shapes(self.astrea)
        generated_by_tc = _index_node_shapes(self.generated)
        all_tcs = set(astrea_by_tc) | set(generated_by_tc)

        merged = copied_gen = copied_astrea = 0

        for tc in all_tcs:
            astrea_shapes = astrea_by_tc.get(tc, [])
            gen_shapes    = generated_by_tc.get(tc, [])

            if astrea_shapes and gen_shapes:
                self._merge_node_shape_group(tc, astrea_shapes, gen_shapes)
                merged += 1
            elif gen_shapes:
                for shape in gen_shapes:
                    _copy_shape(self.generated, self.output, shape)
                    copied_gen += 1
            elif astrea_shapes:
                for shape in astrea_shapes:
                    _copy_shape(self.astrea, self.output, shape)
                    copied_astrea += 1

        return (
            f"{merged} merged, {copied_gen} from generated only, "
            f"{copied_astrea} from astrea only (total {len(all_tcs)} unique targetClasses)"
        )

    def _merge_node_shape_group(
        self,
        target_class: URIRef,
        astrea_shapes: List[Any],
        gen_shapes: List[Any],
    ) -> None:
        canonical = gen_shapes[0]

        all_triples: List[Tuple[Any, Any, Graph]] = []
        for shape in gen_shapes:
            for p, o in self.generated.predicate_objects(shape):
                all_triples.append((p, o, self.generated))
        for shape in astrea_shapes:
            for p, o in self.astrea.predicate_objects(shape):
                all_triples.append((p, o, self.astrea))

        by_predicate: Dict[URIRef, List[Tuple[Any, Graph]]] = {}
        for p, o, g in all_triples:
            by_predicate.setdefault(p, []).append((o, g))

        self.output.add((canonical, RDF.type, SH.NodeShape))
        self.output.add((canonical, SH.targetClass, target_class))

        for predicate, values in by_predicate.items():
            if predicate in (RDF.type, SH.targetClass):
                continue
            if predicate == SH.property:
                for v, _ in {(v, g) for v, g in values}:
                    self.output.add((canonical, predicate, v))
                continue
            result = self._merge_constraint(predicate, values, canonical)
            if result is None:
                continue
            if isinstance(result, list):
                for v in result:
                    self.output.add((canonical, predicate, v))
            else:
                self.output.add((canonical, predicate, result))

    # ---- Constraint merging ------------------------------------------------

    def _merge_constraint(
        self,
        predicate: URIRef,
        values: List[Tuple[Any, Graph]],
        shape_uri: Any,
    ) -> Optional[Any]:

        if predicate in _HIGHER_WINS:
            nums = [n for n in (_as_number(v) for v, _ in values) if n is not None]
            return Literal(max(nums)) if nums else None

        if predicate in _LOWER_WINS:
            nums = [n for n in (_as_number(v) for v, _ in values) if n is not None]
            return Literal(min(nums)) if nums else None

        if predicate in _TRUE_WINS:
            for v, _ in values:
                if isinstance(v, Literal) and bool(v):
                    return Literal(True)
            return Literal(False)

        if predicate in _SET_INTERSECTION:
            sets = []
            for v, g in values:
                members = _list_members(g, v)
                if members is not None:
                    sets.append(set(members))
            if not sets:
                return None
            intersection = sets[0]
            for s in sets[1:]:
                intersection &= s
            if not intersection:
                logger.warn(
                    f"{shape_uri} {predicate}: intersection is EMPTY — "
                    f"shape is unsatisfiable. Keeping first source."
                )
                intersection = sets[0]
            return _make_rdf_list(self.output, list(intersection))

        if predicate == SH.nodeKind:
            kinds = [v for v, _ in values if isinstance(v, URIRef)]
            if not kinds:
                return None
            return max(kinds, key=lambda k: _NODE_KIND_SPECIFICITY.get(k, -1))

        if predicate in _EQUALITY_CHECK:
            unique = {v for v, _ in values}
            if len(unique) > 1:
                logger.warn(
                    f"{shape_uri} {predicate}: conflicting values {unique}. "
                    f"Keeping from generated (first)."
                )
            return next(iter(unique))

        if predicate in _KEEP_ALL:
            return list({v for v, _ in values})

        # Default: prefer generated, dedupe
        seen: Set[Any] = set()
        unique: List[Any] = []
        for v, _ in values:
            if v not in seen:
                seen.add(v)
                unique.append(v)
        return unique[0] if len(unique) == 1 else unique


# ---------------------------------------------------------------------------
# Pure functions used by RestrictiveMerger
# ---------------------------------------------------------------------------

def _as_number(value: Any) -> Optional[float]:
    if isinstance(value, Literal):
        try:
            return float(value)
        except (ValueError, TypeError):
            return None
    return None


def _list_members(graph: Graph, head: Any) -> Optional[List[Any]]:
    if not isinstance(head, (BNode, URIRef)):
        return None
    try:
        return list(Collection(graph, head))
    except Exception:
        return None


def _make_rdf_list(output: Graph, items: List[Any]) -> BNode:
    head = BNode()
    Collection(output, head, items)
    return head


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

TECHNIQUES = {
    "priority-llm": GeneratedFirstMerger,
    "restrictive":  RestrictiveMerger,
}


def merge_shacl_files(
    astrea_path: str,
    generated_path: str,
    technique: str = "priority-llm",
) -> None:
    """
    Merge astrea_path and generated_path using the chosen strategy and write
    the result to out/integrations/{technique}/{stem}_{technique}.ttl.
    """
    if technique not in TECHNIQUES:
        raise ValueError(f"Unknown technique '{technique}'. Choose from: {list(TECHNIQUES)}")

    logger.info(f"Loading astrea shapes:    {astrea_path}")
    astrea = Graph()
    astrea.parse(astrea_path, format="turtle")
    logger.info(f"  {len(astrea)} triples loaded")

    logger.info(f"Loading generated shapes: {generated_path}")
    generated = Graph()
    generated.parse(generated_path, format="turtle")
    generated = _sanitize_graph(generated, generated_path)
    logger.info(f"  {len(generated)} triples loaded")

    logger.info(f"Merging ({technique} strategy)...")
    merger = TECHNIQUES[technique](astrea, generated)
    merged = merger.merge()

    generated_stem = os.path.splitext(os.path.basename(generated_path))[0]
    output_path = os.path.join(_INTEGRATIONS_DIR, technique, f"{generated_stem}_{technique}.ttl")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    logger.info(f"Writing output: {output_path}")
    merged.serialize(destination=output_path, format="turtle")
    logger.info(f"  {len(merged)} triples written")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge two SHACL TTL files using a configurable strategy.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Techniques:\n"
            "  priority-llm  Generated shapes take priority; Astrea fills in gaps (default)\n"
            "  restrictive   Symmetric merge keeping the most restrictive constraint\n"
            "\nExamples:\n"
            "  python src/scripts/merge_shacl_shapes.py astrea.ttl generated.ttl\n"
            "  python src/scripts/merge_shacl_shapes.py astrea.ttl generated.ttl --technique restrictive\n"
        ),
    )
    parser.add_argument("astrea",    help="Path to the Astrea baseline TTL file.")
    parser.add_argument("generated", help="Path to the generated SHACL TTL file.")
    parser.add_argument(
        "--technique", "-t",
        choices=list(TECHNIQUES),
        default="priority-llm",
        help="Merge strategy (default: priority-llm).",
    )
    args = parser.parse_args()

    merge_shacl_files(args.astrea, args.generated, args.technique)


if __name__ == "__main__":
    main()