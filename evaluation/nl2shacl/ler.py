"""LER — logical equivalence by containment in both directions (SHACL2FOL + a theorem prover).

The paper defines LER as the fraction of records proven equivalent among those
with a determined outcome; equivalence is containment in both directions,
translated to first-order logic with SHACL2FOL and discharged by an automated
theorem prover under a time budget; unsupported components and large
cardinalities leave an outcome undetermined, and coverage is reported. No
official implementation of LER has been published (not in the framework, the
LLM evaluation artifact, the benchmark site or the Zenodo record): this is a
PAPER_SPEC_RECONSTRUCTION built on SHACL2FOL as published.

    SHACL2FOL      github.com/paolo7/SHACL2FOL, tag paper_v2 (environment.REPOSITORY)
                   ``java -jar SHACL2FOL.jar c A B``: "Is the first shape graph
                   contained in the second?" — A ⊑ B, every data graph valid
                   against A is valid against B (UNSAT of A ∧ ¬B)
    Java           21+ (its bytecode), the pinned local runtime
    prover         Vampire 4.9 as vendored by SHACL2FOL (its README: "tested on
                   Vampire 4.9"), two strategies in order (``PROVER_STRATEGIES``),
                   each with ``--time_limit``:
                   1. ``saturation`` — no arguments, SHACL2FOL's shipped
                      config.properties: a refutation (Unsatisfiable) proves
                      A ⊑ B over all models, finite ones included;
                   2. ``fmb`` — ``--saturation_algorithm fmb``, the README's
                      setting "to look for finite models": a finite model is a
                      finite data graph valid against A and not against B.
                   Data graphs are finite, so NOT_CONTAINED needs a FINITE
                   counter-model: a saturation "Satisfiable" without one is
                   not taken as an answer (the next strategy runs). The first
                   strategy that decides, decides; the reference run on the
                   234 references (each against itself) showed saturation
                   proving in milliseconds what fmb cannot within 60 s, and
                   fmb is the one that finds counterexamples.

Outcomes per direction: CONTAINED, NOT_CONTAINED, UNKNOWN (and why), with the
strategy that decided and every attempt (its directory keeps SHACL2FOL's
config, the TPTP theory, stdout and stderr; SHACL2FOL does not print the
prover's own log, the theory replays it). Per record:

    EQUIVALENT      both directions CONTAINED
    NON_EQUIVALENT  a direction NOT_CONTAINED
    UNDETERMINED    otherwise, with the reason: unsupported_component (checked
                    BEFORE any prover call), parse_failure, translation_failure,
                    prover_inconclusive (Vampire's time limit or an incomplete
                    strategy), timeout (the wall-clock budget)

Shape names: SHACL2FOL names each shape's predicate after its IRI and loads
both shape graphs into one theory, so a shape IRI used on both sides (the
candidate reusing the reference's ``ex:PersonShape``) would merge two different
definitions and make the theory trivially unsatisfiable — a false
"contained". Each side's shape IRIs are therefore renamed into a namespace of
its own (``urn:text2shacl:ler:<side>:<sha1>``) before translation: wherever the IRI is
a shape (a subject carrying ``sh:`` predicates or typed as a shape, the object
of ``sh:node``/``sh:property``/``sh:qualifiedValueShape``/``sh:not``, a member
of an ``sh:and``/``sh:or``/``sh:xone`` list). Classes, properties and values
stay shared. Validation never depends on a shape's name, with one exception —
a shape that is also a class targets that class implicitly, which SHACL2FOL
does not translate: such a shape is unsupported (``implicit_class_target``).
The mapping is recorded.

Unsupported components: SHACL2FOL silently ignores ``sh:datatype``, the value
ranges, ``sh:minLength``/``sh:maxLength``, ``sh:pattern``/``sh:flags``,
``sh:languageIn``, ``sh:uniqueLang``, ``sh:lessThan`` and
``sh:lessThanOrEquals`` (its reader leaves them as TODO), never reads
``sh:xone`` or ``sh:qualifiedValueShapesDisjoint`` and does not read
SHACL-SPARQL. Proving containment while ignoring a constraint
would be wrong, so a shape using any of them — or any other ``sh:`` predicate
outside what its reader handles — is UNDETERMINED (unsupported_component).
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rdflib import Graph, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, SH

from evaluation.nl2shacl import environment as env
from evaluation.nl2shacl.official import full_document

EQUIVALENT, NON_EQUIVALENT, UNDETERMINED = "EQUIVALENT", "NON_EQUIVALENT", "UNDETERMINED"
CONTAINED, NOT_CONTAINED, UNKNOWN = "CONTAINED", "NOT_CONTAINED", "UNKNOWN"
# (name, Vampire arguments): SHACL2FOL's shipped default, then its README's finite-model setting.
PROVER_STRATEGIES = (("saturation", ""), ("fmb", "--saturation_algorithm fmb"))
_S = "http://www.w3.org/ns/shacl#"
# What SHACL2FOL's ShapeReader (paper_v2) translates: targets, the seven path forms and the constraints its
# ``convert_constraints`` encodes. Absent on purpose: ``xone`` (no reader at all), ``lessThan`` and
# ``lessThanOrEquals`` (TODO), ``qualifiedValueShapesDisjoint`` (never read).
SUPPORTED = {_S + n for n in (
    "targetNode", "targetClass", "targetSubjectsOf", "targetObjectsOf", "path", "inversePath", "alternativePath",
    "zeroOrMorePath", "oneOrMorePath", "zeroOrOnePath", "property", "node", "class", "nodeKind", "minCount",
    "maxCount", "equals", "disjoint", "not", "and", "or", "qualifiedValueShape", "qualifiedMinCount",
    "qualifiedMaxCount", "closed", "ignoredProperties", "hasValue", "in")}
# Metadata that never changes whether a graph conforms.
NON_VALIDATING = {_S + n for n in ("name", "description", "message", "order", "group", "severity")}
# Read by SHACL2FOL's reader and left untranslated (TODO in ShapeReader.convert_constraints): never provable.
SILENTLY_IGNORED = {_S + n for n in ("datatype", "minInclusive", "maxInclusive", "minExclusive", "maxExclusive",
                                     "minLength", "maxLength", "pattern", "flags", "languageIn", "uniqueLang",
                                     "lessThan", "lessThanOrEquals")}


SHAPE_REFERENCES = (SH.node, SH.property, SH.qualifiedValueShape, getattr(SH, "not"))
SHAPE_LISTS = (getattr(SH, "and"), getattr(SH, "or"), SH.xone)


def shape_nodes(graph: Graph) -> set:
    """Every node of ``graph`` that is a shape (see the module docstring)."""
    shapes = {s for s, p in graph.subject_predicates() if isinstance(p, URIRef) and str(p).startswith(_S)}
    shapes |= set(graph.subjects(RDF.type, SH.NodeShape)) | set(graph.subjects(RDF.type, SH.PropertyShape))
    for predicate in SHAPE_REFERENCES:
        shapes |= set(graph.objects(None, predicate))
    for predicate in SHAPE_LISTS:
        for head in graph.objects(None, predicate):
            shapes |= set(Collection(graph, head))
    return shapes


def unsupported_components(graph: Graph) -> List[str]:
    """The ``sh:`` predicates of ``graph`` SHACL2FOL cannot translate faithfully (sorted, local names), and
    ``implicit_class_target`` when a shape is also a class."""
    used = {str(p) for p in graph.predicates() if isinstance(p, URIRef) and str(p).startswith(_S)}
    found = sorted(p[len(_S):] for p in used - SUPPORTED - NON_VALIDATING)
    classes = set(graph.subjects(RDF.type, RDFS.Class)) | set(graph.subjects(RDF.type, OWL.Class))
    return found + (["implicit_class_target"] if shape_nodes(graph) & classes else [])


def separate_shapes(graph: Graph, side: str) -> Tuple[Graph, Dict[str, str]]:
    """``graph`` with its shape IRIs renamed into ``urn:text2shacl:ler:<side>:``, and the mapping (original -> new)."""
    shapes = shape_nodes(graph)
    mapping = {s: URIRef(f"urn:text2shacl:ler:{side}:{hashlib.sha1(str(s).encode()).hexdigest()[:16]}")
               for s in shapes if isinstance(s, URIRef)}
    list_nodes = set()
    for predicate in SHAPE_LISTS:
        for head in graph.objects(None, predicate):
            node = head
            while node and node != RDF.nil and node not in list_nodes:
                list_nodes.add(node)
                node = graph.value(node, RDF.rest)
    renamed = Graph()
    for prefix, namespace in graph.namespaces():
        renamed.bind(prefix, namespace, override=True)
    for s, p, o in graph:
        reference = p in SHAPE_REFERENCES or (p == RDF.first and s in list_nodes)
        renamed.add((mapping.get(s, s), p, mapping.get(o, o) if reference else o))
    return renamed, {str(k): str(v) for k, v in sorted(mapping.items())}


def prepare(text: str, side: str) -> Dict[str, Any]:
    """A shapes text ready for SHACL2FOL: ``{document, shape_mapping, unsupported}``, or ``{error}`` when it does
    not parse (the official standard prefixes prepended first, as every official evaluator does)."""
    try:
        graph = Graph().parse(data=full_document(text), format="turtle")
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    renamed, mapping = separate_shapes(graph, side)
    return {"document": renamed.serialize(format="turtle"), "shape_mapping": mapping,
            "unsupported": unsupported_components(graph)}


def _write_config(directory: Path, arguments: str, time_limit: int) -> None:
    (directory / "config.properties").write_text(
        "encodeUNA=false\ntptpPrefix=fof\ntptpOutputFile=./theory.tptp\n"
        f"proverPath={env.VAMPIRE}\nproverArguments={(arguments + ' ').lstrip()}--time_limit {int(time_limit)}\n",
        encoding="utf-8")


def _attempt(directory: Path, strategy: str, arguments: str, *, time_limit: int, timeout: int,
             java: Optional[Path]) -> Dict[str, Any]:
    """One SHACL2FOL containment call (``first.ttl`` in ``second.ttl``) under one prover strategy."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_config(directory, arguments, time_limit)
    command = [str(java or env.java_executable()), "-jar", str(env.SHACL2FOL_JAR), "c", "../first.ttl",
               "../second.ttl"]
    try:
        done = subprocess.run(command, cwd=str(directory), capture_output=True, text=True, timeout=timeout)
        stdout, stderr, code = done.stdout, done.stderr, done.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        code = None
    (directory / "stdout.txt").write_text(stdout, encoding="utf-8")
    (directory / "stderr.txt").write_text(stderr, encoding="utf-8")
    attempt = {"strategy": strategy, "arguments": arguments, "exit_code": code}
    if code is None:
        return {**attempt, "outcome": UNKNOWN, "reason": "timeout"}
    for line in stdout.splitlines():
        if line.startswith("Is the first shape graph contained in the second? "):
            answer = line.rsplit(" ", 1)[-1].strip()
            if answer == "true":
                return {**attempt, "outcome": CONTAINED, "reason": None}
            if answer == "false" and "There exists a FINITE data graph" in stdout:
                return {**attempt, "outcome": NOT_CONTAINED, "reason": None}
            if answer == "false":
                return {**attempt, "outcome": UNKNOWN, "reason": "no_finite_counter_model"}
    if "Failed to parse the output of the theorem prover" in stderr:
        return {**attempt, "outcome": UNKNOWN, "reason": "prover_inconclusive"}
    return {**attempt, "outcome": UNKNOWN, "reason": "translation_failure",
            "detail": (stderr.strip().splitlines() or [""])[-1][:300]}


def containment(first: str, second: str, directory: Path, *, time_limit: int, timeout: int,
                java: Optional[Path] = None) -> Dict[str, Any]:
    """Is ``first`` contained in ``second`` (complete Turtle documents, shape names already separated)? Each
    prover strategy in turn, in ``directory/<strategy>/``, until one decides; a translation failure stops
    (it does not depend on the prover)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "first.ttl").write_text(first, encoding="utf-8")
    (directory / "second.ttl").write_text(second, encoding="utf-8")
    attempts = []
    for strategy, arguments in PROVER_STRATEGIES:
        attempt = _attempt(directory / strategy, strategy, arguments, time_limit=time_limit, timeout=timeout,
                           java=java)
        attempts.append(attempt)
        if attempt["outcome"] != UNKNOWN or attempt["reason"] == "translation_failure":
            break
    last = attempts[-1]
    reasons = [a["reason"] for a in attempts]
    reason = None if last["outcome"] != UNKNOWN else (
        "translation_failure" if "translation_failure" in reasons else
        "timeout" if "timeout" in reasons else "prover_inconclusive")
    return {"outcome": last["outcome"], "reason": reason,
            "decided_by": last["strategy"] if last["outcome"] != UNKNOWN else None, "attempts": attempts}


def evaluate_record(record_id: str, reference: str, candidate: str, directory: Path, *, time_limit: int,
                    timeout: int) -> Dict[str, Any]:
    """One record's LER outcome (candidate ⊑ reference and reference ⊑ candidate)."""
    result: Dict[str, Any] = {"id": record_id, "prover": "vampire 4.9",
                              "prover_strategies": [{"name": n, "arguments": a} for n, a in PROVER_STRATEGIES],
                              "time_limit_seconds": time_limit, "timeout_seconds": timeout}
    prepared = {"reference": prepare(reference, "reference"), "candidate": prepare(candidate, "candidate")}
    for name, found in prepared.items():
        if "error" in found:
            return {**result, "outcome": UNDETERMINED, "reason": "parse_failure", "detail": f"{name}: {found['error']}",
                    "directions": {}}
    result["unsupported_components"] = {name: found["unsupported"] for name, found in prepared.items()}
    result["shape_mapping"] = {name: found["shape_mapping"] for name, found in prepared.items()}
    if prepared["reference"]["unsupported"] or prepared["candidate"]["unsupported"]:
        return {**result, "outcome": UNDETERMINED, "reason": "unsupported_component", "directions": {}}
    documents = {name: found["document"] for name, found in prepared.items()}
    directions = {
        "candidate_in_reference": containment(documents["candidate"], documents["reference"],
                                              Path(directory) / "candidate_in_reference", time_limit=time_limit,
                                              timeout=timeout),
        "reference_in_candidate": containment(documents["reference"], documents["candidate"],
                                              Path(directory) / "reference_in_candidate", time_limit=time_limit,
                                              timeout=timeout)}
    outcomes = [d["outcome"] for d in directions.values()]
    if all(o == CONTAINED for o in outcomes):
        outcome, reason = EQUIVALENT, None
    elif NOT_CONTAINED in outcomes:
        outcome, reason = NON_EQUIVALENT, None
    else:
        outcome = UNDETERMINED
        reasons = {d["reason"] for d in directions.values() if d["outcome"] == UNKNOWN}
        reason = next(r for r in ("translation_failure", "timeout", "prover_inconclusive") if r in reasons)
    return {**result, "outcome": outcome, "reason": reason,
            "directions": directions, "log_directory": str(directory)}
