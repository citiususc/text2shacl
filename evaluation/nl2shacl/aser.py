"""ASER — the semantic metric on a sampled data graph (the paper's ASER; ``SER`` in the framework's code).

The official procedure (``evaluators.evaluate_semantic_graph_equivalence``),
kept step by step:

1. the standard prefixes are prepended to both shapes (``official.full_document``);
2. ONE data graph G is generated from the REFERENCE shapes with RDFGraphGen
   (``generate_rdf(shape_file, out_file, scale, batch_size)``, the official
   defaults scale 10, batch 100);
3. G is validated against the reference and against the candidate with
   pySHACL (``validate(G, shacl_graph=<file>)``, defaults);
4. the violating focus nodes of each report are extracted with the official
   ``_extract_focus_nodes``;
5. the two sets are compared: equal -> equivalent.

What this adapter adds — reproducibility, never a different judgement:

* RDFGraphGen (and the official evaluator module, which imports it) run in the
  evaluation venv (``environment.EVAL_PYTHON``), through ``aser_worker``;
* RDFGraphGen is random (``random``, ``exrex``, set iteration) and numbers its
  nodes with a module-level counter. G is generated in a FRESH process per
  record, with ``random.seed(seed)`` and ``PYTHONHASHSEED=0``, and PERSISTED
  (``generated_graphs/<id>.ttl``): a re-evaluation or a resumed one reuses it,
  never regenerates it. The seed, scale and batch size are the run's frozen
  configuration;
* the outcome is recorded under both readings where they differ:
  ``official`` (the code: a generation failure excludes the record; a
  validation that raises counts as an empty violation set — a validation that
  exceeds its time budget is treated the same way, the official code having
  none) and ``paper`` (the
  text: only records whose graph could be generated AND validated count; a
  validation error is UNDETERMINED);
* SHACL-SPARQL is never discarded: pySHACL evaluates it; whether either side
  uses it is recorded, with any concrete error.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from rdflib import Graph
from rdflib.namespace import SH

from evaluation.nl2shacl import official
from evaluation.nl2shacl.environment import EVAL_PYTHON

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATION_TIMEOUT_SECONDS = 600
VALIDATION_TIMEOUT_SECONDS = 600
EQUIVALENT, NON_EQUIVALENT, UNDETERMINED = "EQUIVALENT", "NON_EQUIVALENT", "UNDETERMINED"


def uses_sparql(text: str) -> Optional[bool]:
    """Whether a shapes document uses SHACL-SPARQL (None when it does not parse)."""
    try:
        graph = Graph().parse(data=official.full_document(text), format="turtle")
    except Exception:
        return None
    return any(True for _ in graph.triples((None, SH.sparql, None))) or \
        any(True for _ in graph.triples((None, SH.select, None)))


def _worker(*args: str, timeout: int) -> subprocess.CompletedProcess:
    """``aser_worker`` in the evaluation venv, a fresh process (hash seed fixed, no bytecode written)."""
    command = [str(EVAL_PYTHON), "-B", "-m", "evaluation.nl2shacl.aser_worker", *args]
    environment = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "src")])}
    return subprocess.run(command, cwd=str(REPO_ROOT), env=environment, capture_output=True, text=True,
                          timeout=timeout)


def _last_line(done: subprocess.CompletedProcess, default: str) -> str:
    lines = (done.stderr or done.stdout or "").strip().splitlines()
    return (lines[-1] if lines else default)[:500]


def generate_graph(shapes_text: str, out_path: Path, *, scale: int, batch_size: int, seed: int,
                   timeout: int = GENERATION_TIMEOUT_SECONDS) -> Dict[str, Any]:
    """RDFGraphGen on ``shapes_text`` (a complete document) in a fresh process, seeded; the graph written to
    ``out_path``. ``{"status": "generated" | "failed" | "timeout", "detail"}``."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nl2shacl-aser-") as tmp:
        shape_file, partial = Path(tmp) / "reference_shacl.ttl", Path(tmp) / "graph.ttl"
        shape_file.write_text(shapes_text, encoding="utf-8")
        try:
            done = _worker("generate", str(shape_file), str(partial), str(scale), str(batch_size), str(seed),
                           timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "detail": f"RDFGraphGen took more than {timeout} s"}
        if done.returncode != 0 or not partial.is_file() or partial.stat().st_size == 0:
            return {"status": "failed", "detail": _last_line(done, "no output graph")}
        # The temporary directory may be on another filesystem (tmpfs): copy beside the target, then replace atomically.
        staged = out_path.with_name(out_path.name + ".partial")
        shutil.copyfile(partial, staged)
        os.replace(staged, out_path)
    return {"status": "generated", "detail": None}


def compare(graph_path: Path, reference: str, candidate: str, timeout: int = VALIDATION_TIMEOUT_SECONDS
            ) -> Dict[str, Any]:
    """The official validation of the graph against both complete documents and the focus-node extraction (in
    the worker): ``{data_triples, reference, candidate, reference_error, candidate_error}``."""
    with tempfile.TemporaryDirectory(prefix="nl2shacl-aser-") as tmp:
        reference_file, candidate_file = Path(tmp) / "reference.ttl", Path(tmp) / "candidate.ttl"
        reference_file.write_text(reference, encoding="utf-8")
        candidate_file.write_text(candidate, encoding="utf-8")
        try:
            done = _worker("compare", str(graph_path), str(reference_file), str(candidate_file), timeout=timeout)
        except subprocess.TimeoutExpired:
            message = f"validation took more than {timeout} s"
            return {"data_triples": None, "reference": [], "candidate": [], "reference_error": message,
                    "candidate_error": message}
    if done.returncode != 0:
        message = _last_line(done, "the comparison worker failed")
        return {"data_triples": None, "reference": [], "candidate": [], "reference_error": message,
                "candidate_error": message}
    return json.loads(done.stdout.strip().splitlines()[-1])


def evaluate_record(record_id: str, reference: str, candidate: str, graph_path: Path, *, scale: int,
                    batch_size: int, seed: int) -> Dict[str, Any]:
    """One record's ASER outcome. The data graph is ``graph_path`` when it exists (a resumed or repeated
    evaluation), else generated there first."""
    full_reference, full_candidate = official.full_document(reference), official.full_document(candidate)
    result: Dict[str, Any] = {"id": record_id, "graph": str(graph_path), "scale": scale, "batch_size": batch_size,
                              "seed": seed, "reference_uses_sparql": uses_sparql(reference),
                              "candidate_uses_sparql": uses_sparql(candidate)}
    graph_path = Path(graph_path)
    if graph_path.is_file():
        generation = {"status": "generated", "detail": None, "reused": True}
    else:
        generation = {**generate_graph(full_reference, graph_path, scale=scale, batch_size=batch_size, seed=seed),
                      "reused": False}
    result["generation"] = generation
    if generation["status"] != "generated":
        return {**result, "official": {"status": "failure", "equivalent": None},
                "paper": {"outcome": UNDETERMINED, "reason": f"graph_generation_{generation['status']}"},
                "outcome": UNDETERMINED}
    found = compare(graph_path, full_reference, full_candidate)
    reference_nodes, candidate_nodes = set(found["reference"]), set(found["candidate"])
    reference_error, candidate_error = found["reference_error"], found["candidate_error"]
    equivalent = reference_nodes == candidate_nodes
    result.update(data_triples=found["data_triples"], reference_violations=len(reference_nodes),
                  candidate_violations=len(candidate_nodes),
                  focus_nodes_only_in_reference=sorted(reference_nodes - candidate_nodes),
                  focus_nodes_only_in_candidate=sorted(candidate_nodes - reference_nodes),
                  reference_validation_error=reference_error, candidate_validation_error=candidate_error)
    result["official"] = {"status": "success", "equivalent": equivalent}
    if reference_error or candidate_error:
        result["paper"] = {"outcome": UNDETERMINED,
                           "reason": "reference_validation_failed" if reference_error else "candidate_validation_failed"}
    else:
        result["paper"] = {"outcome": EQUIVALENT if equivalent else NON_EQUIVALENT, "reason": None}
    result["outcome"] = EQUIVALENT if equivalent else NON_EQUIVALENT
    return result
