"""Evaluate one NL2SHACL run: the official pipeline, ASER, LER, every denominator, provenance — no model call.

    python -m evaluation.nl2shacl.evaluate --run-id <run> [--skip-ler] [--skip-aser]

The run's ``predictions.jsonl`` is evaluated as it is — Text2SHACL is an external
system for the framework (``attach_reference.py``, no cleanup): the official
``postprocess.py`` is for raw LLM text and none of its transformations is
applied (``POSTPROCESS_TRANSFORMATIONS`` classifies them; the audit keeps the
raw and the evaluated SHA-256 of every record). Benchmark metrics go under
``<run>/evaluation/``, Text2SHACL's operational metrics under ``<run>/text2shacl_metrics/``::

    evaluation/
      input/<subset>-dataset_<label>.jsonl                {"id", "output_shacl"} — the translator output
      processed-output/<subset>-dataset_<label>_processed.jsonl   official attach_reference.py
      official-eval/<subset>-dataset_<label>_eval.jsonl   official run_evaluation.py --run validity structural
                                                          (--normalize, as the published evaluation: config)
      official-logs/                  every official command, exit code, stdout, stderr; compute_metrics'
                                      eval-logs/ and metrics-output/ (per subset, and overall)
      validity/per_record.jsonl       the official validity, null outputs flagged
      structural/per_record.jsonl, structural/stats.json   the official result + complementary statistics
      semantic/aser/generated_graphs/<id>.ttl, semantic/aser/records/<id>.json, semantic/aser/per_record.jsonl
      semantic/ler/prover_logs/<id>/, semantic/ler/records/<id>.json, semantic/ler/per_record.jsonl
      postprocessing.json, postprocessing_audit.jsonl
      metrics/per_record.jsonl        every record's outcome on every metric
      metrics/overall.json            every metric over the evaluated ids, every denominator variant
      metrics/by_subset.json, metrics/by_subset.csv
      metrics/metrics_summary.csv     the official compute_metrics.py table (per subset + overall)
      metrics/metrics.json            all of it, with the consistency check against the official table
      evaluation_manifest.json        tools, settings, provenance, status
    text2shacl_metrics/
      per_record.jsonl, by_subset.json, summary.json      statuses, generation modes, HITL fallback,
                                                          corrections, calls, tokens (null when unreported),
                                                          latency

Gating, as the official pipeline: structural and semantic metrics are computed
only for records that pass all three validity stages; a null output is
``skipped`` by the official code. ASER and LER follow the same gate.

Every per-record step keeps its result on disk; re-running resumes (the
official scripts resume by id, ASER and LER skip records already evaluated —
ASER also reuses each persisted graph).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rdflib import Graph, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from rdflib.namespace import RDF, SH  # noqa: E402

from evaluation.nl2shacl import aser, environment as env, ler, official, telemetry  # noqa: E402
from evaluation.nl2shacl.dataset import DEFAULT_DATASET_ROOT  # noqa: E402
from evaluation.nl2shacl.provenance import METRICS  # noqa: E402
from text2shacl.runtime.persistence import records as persistence  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "nl2shacl"
SUBSET_ORDER = ("chemrof", "dbpedia", "dcat", "epo", "invoice", "snik")


class EvaluationError(Exception):
    """The run cannot be evaluated (incomplete, inconsistent, or an official script failed)."""


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _sha256(text: Optional[str]) -> Optional[str]:
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    temporary.replace(path)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)


def subset_of(record_id: str) -> str:
    return record_id.rsplit("-", 1)[0]


def _ordered_subsets(ids: Iterable[str]) -> List[str]:
    present = {subset_of(i) for i in ids}
    return [s for s in SUBSET_ORDER if s in present] + sorted(present - set(SUBSET_ORDER))


# -- the official pipeline ------------------------------------------------------------------------------

def _official(name: str, args: Sequence[Any], cwd: Path, log: Path) -> None:
    done = official.run_script(name, args, cwd, log)
    if done.returncode != 0:
        raise EvaluationError(f"official {name} failed (exit {done.returncode}); see {log}")


def run_official(evaluation: Path, predictions: Sequence[Mapping[str, Any]], label: str,
                 dataset_root: Path, normalize: bool) -> Dict[str, List[Dict[str, Any]]]:
    """attach_reference, run_evaluation (validity + structural) and compute_metrics, per subset and overall;
    the official eval records per subset."""
    logs = evaluation / "official-logs"
    by_subset: Dict[str, List[Mapping[str, Any]]] = {}
    for prediction in predictions:
        by_subset.setdefault(subset_of(prediction["id"]), []).append(prediction)
    records: Dict[str, List[Dict[str, Any]]] = {}
    for subset in _ordered_subsets(by_subset):
        stem = f"{subset}-dataset_{label}"
        source = evaluation / "input" / f"{stem}.jsonl"
        _write_jsonl(source, ({"id": p["id"], "output_shacl": p["output_shacl"]} for p in by_subset[subset]))
        processed = evaluation / "processed-output" / f"{stem}_processed.jsonl"
        if not processed.is_file():
            _official("attach_reference", ["--input", source, "--dataset-dir", dataset_root, "--subset",
                                           f"{subset}-dataset", "--output", processed], evaluation,
                      logs / f"attach_reference_{subset}.log")
        _official("run_evaluation", ["--input", processed, "--output_dir", evaluation / "official-eval", "--run",
                                     "validity", "structural", *(["--normalize"] if normalize else [])],
                  evaluation, logs / f"run_evaluation_{subset}.log")
        eval_path = evaluation / "official-eval" / f"{stem}_eval.jsonl"
        found = {r["id"]: r for r in _read_jsonl(eval_path)}
        wanted = [p["id"] for p in by_subset[subset]]
        if sorted(found) != sorted(wanted):
            raise EvaluationError(f"{eval_path}: ids differ from the predictions")
        records[subset] = [found[i] for i in wanted]
    overall = evaluation / "official-logs" / "overall-input" / f"overall-dataset_{label}_eval.jsonl"
    _write_jsonl(overall, (r for subset in records for r in records[subset]))
    _official("compute_metrics", ["--input", evaluation / "official-eval", "--output_dir",
                                  logs / "metrics-output", "--log_dir", logs / "eval-logs"], evaluation,
              logs / "compute_metrics.log")
    _official("compute_metrics", ["--input", overall.parent, "--output_dir", logs / "metrics-output-overall",
                                  "--log_dir", logs / "eval-logs-overall"], evaluation,
              logs / "compute_metrics_overall.log")
    return records


def official_csv(evaluation: Path) -> Dict[str, Dict[str, Any]]:
    """The official metrics_summary.csv rows by subset (``overall`` included), values as numbers or None."""
    rows = {}
    for directory in ("metrics-output", "metrics-output-overall"):
        path = evaluation / "official-logs" / directory / "metrics_summary.csv"
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows[row["subset"]] = {k: (None if v in ("", "None") else float(v) if k not in ("subset", "model")
                                           else v) for k, v in row.items()}
    return rows


# -- per-record views -----------------------------------------------------------------------------------

def fully_valid(record: Mapping[str, Any]) -> bool:
    validity = record.get("validity") or {}
    return bool(validity) and validity.get("validation_error") is None and record.get("status") == "evaluated"


def validity_view(record: Mapping[str, Any]) -> Dict[str, Any]:
    validity = record.get("validity") or {}
    error = validity.get("validation_error") or {}
    if record["status"] == "skipped":  # a null output (FAILED): a parse failure, never spec- or vocab-checked
        return {"id": record["id"], "status": record["status"], "null_output": True, "parsing_valid": False,
                "spec_valid": None, "vocab_valid": None, "failure_stage": 1, "failure_type": "NullOutput",
                "failure_details": "no output (FAILED): counted as a parse failure"}
    return {"id": record["id"], "status": record["status"], "null_output": False,
            "parsing_valid": validity.get("parsing_valid"), "spec_valid": validity.get("spec_valid"),
            "vocab_valid": validity.get("vocab_valid"), "failure_stage": error.get("failure_stage"),
            "failure_type": error.get("failure_type"),
            "failure_details": (str(error.get("details"))[:1000] if error.get("details") is not None else None)}


def _shape_statistics(text: Optional[str]) -> Optional[Dict[str, Any]]:
    """Counts over one shapes text, the official standard prefixes prepended (None when it does not parse)."""
    if text is None:
        return None
    try:
        graph = Graph().parse(data=official.full_document(text), format="turtle")
    except Exception:
        return None
    node_shapes = set(graph.subjects(RDF.type, SH.NodeShape)) | set(graph.subjects(SH.targetClass, None)) \
        | set(graph.subjects(SH.targetNode, None)) | set(graph.subjects(SH.targetSubjectsOf, None)) \
        | set(graph.subjects(SH.targetObjectsOf, None))
    property_shapes = set(graph.subjects(SH.path, None))
    components = Counter(str(p)[len(str(SH)):] for p in graph.predicates()
                         if isinstance(p, URIRef) and str(p).startswith(str(SH)))
    return {"triples": len(graph), "node_shapes": len(node_shapes), "property_shapes": len(property_shapes),
            "shacl_predicates": dict(sorted(components.items())),
            "uses_sparql": bool(components.get("sparql") or components.get("select")),
            "comment_lines": sum(1 for line in text.splitlines() if line.lstrip().startswith("#"))}


def structural_view(record: Mapping[str, Any]) -> Dict[str, Any]:
    structural = record.get("structural")
    scores = ((structural or {}).get("similarity") or {}).get("scores") or {}
    return {"id": record["id"], "evaluated": structural is not None,
            "status": (structural or {}).get("status"), "isomorphic": (structural or {}).get("isomorphic"),
            "precision": scores.get("precision"), "recall": scores.get("recall"), "f1_score": scores.get("f1_score"),
            "output": _shape_statistics(record.get("output_shacl")),
            "reference": _shape_statistics(record.get("reference_shacl"))}


def structural_stats(views: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    pairs = [v for v in views if v["output"] and v["reference"]]
    if not pairs:
        return {"records_with_both": 0}

    def mean(values):
        return round(sum(values) / len(values), 4) if values else None

    output_components, reference_components = Counter(), Counter()
    for v in pairs:
        output_components.update(v["output"]["shacl_predicates"].keys())
        reference_components.update(v["reference"]["shacl_predicates"].keys())
    return {"records_with_both": len(pairs),
            "mean_triples": {"output": mean([v["output"]["triples"] for v in pairs]),
                             "reference": mean([v["reference"]["triples"] for v in pairs])},
            "mean_property_shapes": {"output": mean([v["output"]["property_shapes"] for v in pairs]),
                                     "reference": mean([v["reference"]["property_shapes"] for v in pairs])},
            "outputs_larger_than_reference": sum(1 for v in pairs
                                                 if v["output"]["triples"] > v["reference"]["triples"]),
            "outputs_using_sparql": sum(1 for v in pairs if v["output"]["uses_sparql"]),
            "references_using_sparql": sum(1 for v in pairs if v["reference"]["uses_sparql"]),
            "records_with_output_comments": sum(1 for v in pairs if v["output"]["comment_lines"]),
            "component_presence": {"output": dict(sorted(output_components.items())),
                                   "reference": dict(sorted(reference_components.items()))}}


# The official postprocess.py (NL2SHACL-Translator) transformations, classified: A neutral format cleanup,
# B semantic transformation, C provider-specific (chat LLM) cleanup. None is applied to Text2SHACL's output: it is a
# complete Turtle document, evaluated as attach_reference.py passes an external system's output.
POSTPROCESS_TRANSFORMATIONS = [
    {"transformation": "strip leading/trailing whitespace", "class": "A", "applied": False,
     "why_not": "whitespace around a Turtle document never changes its graph; nothing to clean"},
    {"transformation": "remove a leading ```ttl / ```turtle / ``` fence and a trailing ``` fence", "class": "C",
     "applied": False, "why_not": "markdown fences are a chat model's wrapping; Text2SHACL emits no markdown"},
    {"transformation": "remove a leading word 'turtle'", "class": "C", "applied": False,
     "why_not": "a chat model's language tag; Text2SHACL emits none"},
    {"transformation": "rewrite markdown links [label](uri) -> uri anywhere in the text", "class": "B",
     "applied": False, "why_not": "rewrites any '[x](y)' in the document, literals included (an sh:pattern "
                                  "such as '[A-Z](\\d+)'): it can change the graph"},
]


def postprocessing_audit(raw: Optional[str], record: Mapping[str, Any]) -> Dict[str, Any]:
    """Text2SHACL's raw output (``cases/<id>/shapes.ttl``, None for a FAILED case) vs the output evaluated:
    ``identical``, ``isomorphic`` (other text, the same graph) or ``different``. No transformation is applied,
    so every record is expected ``identical``."""
    evaluated = record.get("output_shacl")
    raw_sha, evaluated_sha = _sha256(raw), _sha256(evaluated)
    if raw_sha == evaluated_sha:
        comparison = "identical"
    else:
        try:
            comparison = "isomorphic" if raw is not None and evaluated is not None and isomorphic(
                Graph().parse(data=official.full_document(evaluated), format="turtle"),
                Graph().parse(data=official.full_document(raw), format="turtle")) else "different"
        except Exception:
            comparison = "different"
    return {"id": record["id"], "transformations_applied": [], "raw_output_sha256": raw_sha,
            "evaluated_output_sha256": evaluated_sha, "comparison": comparison}


def _raw_output(run_directory: Path, record_id: str) -> Optional[str]:
    path = run_directory / "cases" / record_id / "shapes.ttl"
    return path.read_text(encoding="utf-8") if path.is_file() else None


# -- ASER and LER ---------------------------------------------------------------------------------------

def _per_record(directory: Path, record_id: str, compute) -> Dict[str, Any]:
    path = directory / "records" / f"{record_id}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    result = compute()
    _write_json(path, result)
    return result


def run_aser(evaluation: Path, records: Sequence[Mapping[str, Any]], settings: Mapping[str, Any]) -> List[Dict]:
    directory = evaluation / "semantic" / "aser"
    rows = []
    for record in records:
        if not fully_valid(record):
            rows.append({"id": record["id"], "outcome": None, "not_run": "not_fully_valid", "official": None,
                         "paper": None})
            continue
        rows.append(_per_record(directory, record["id"], lambda r=record: aser.evaluate_record(
            r["id"], r["reference_shacl"], r["output_shacl"], directory / "generated_graphs" / f"{r['id']}.ttl",
            scale=settings["scale"], batch_size=settings["batch_size"], seed=settings["seed"])))
    _write_jsonl(directory / "per_record.jsonl", rows)
    return rows


def run_ler(evaluation: Path, records: Sequence[Mapping[str, Any]], settings: Mapping[str, Any]) -> List[Dict]:
    directory = evaluation / "semantic" / "ler"
    rows = []
    for record in records:
        if not fully_valid(record):
            rows.append({"id": record["id"], "outcome": None, "not_run": "not_fully_valid"})
            continue
        rows.append(_per_record(directory, record["id"], lambda r=record: ler.evaluate_record(
            r["id"], r["reference_shacl"], r["output_shacl"], directory / "prover_logs" / r["id"],
            time_limit=settings["prover_time_limit_seconds"], timeout=settings["process_timeout_seconds"])))
    _write_jsonl(directory / "per_record.jsonl", rows)
    return rows


# -- aggregation ----------------------------------------------------------------------------------------

def run_constraint_match(evaluation: Path, flat_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Experimental constraint-level structural matching; outside official metrics."""
    from evaluation.metrics.structural.atoms.atoms import from_text
    from evaluation.metrics.structural.atoms.compare import compare
    from evaluation.metrics.structural.atoms.aggregate import aggregate as aggregate_constraints

    def document(text):
        return from_text(official.full_document(text) if text is not None else None)

    rows = [{"id": r["id"], "subset": subset_of(r["id"]), "stage": "delivered",
             **compare(document(r.get("reference_shacl")), document(r.get("output_shacl")))}
            for r in flat_records]
    summary = {"provenance": METRICS["gold_constraint_match"], **aggregate_constraints(rows, "subset")}
    _write_jsonl(evaluation / "constraint_match" / "per_record.jsonl", rows)
    _write_json(evaluation / "constraint_match" / "summary.json", summary)
    return summary


def _rate(numerator: int, denominator: int) -> Dict[str, Any]:
    return {"value": (numerator / denominator) if denominator else None, "numerator": numerator,
            "denominator": denominator}


def aggregate(records: Sequence[Mapping[str, Any]], aser_rows: Optional[Sequence[Mapping[str, Any]]] = None,
              ler_rows: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Every metric over ``records`` (official eval records), each with numerator and denominator, under every
    denominator variant (``provenance.METRICS``)."""
    n = len(records)
    null = sum(1 for r in records if r.get("status") == "skipped")
    types = Counter(((r.get("validity") or {}).get("validation_error") or {}).get("failure_type")
                    for r in records if r.get("validity") is not None)
    parse_errors, spec_errors, vocab_errors = types.get("SyntaxError", 0), \
        types.get("MetaSyntaxError", 0) + types.get("StructuralError", 0), types.get("LinterError", 0)
    vocab_valid = types.get(None, 0)
    # The one RDF-VR: parseable outputs / N. A null output (FAILED) is a parse failure — never skipped, never
    # out of the denominator, never RDF-valid; it never reaches the spec or vocabulary stage.
    n_rdf = n - parse_errors - null
    n_spec = vocab_valid + vocab_errors
    structural = [r["structural"] for r in records if (r.get("structural") or {}).get("status") == "success"]
    iso = sum(1 for s in structural if s.get("isomorphic"))
    f1 = [s.get("similarity", {}).get("scores", {}).get("f1_score") for s in structural]
    f1 = [x for x in f1 if x is not None]
    metrics: Dict[str, Any] = {
        "N": n, "null_outputs": null, "parse_errors": parse_errors, "spec_errors": spec_errors,
        "vocab_errors": vocab_errors, "N_valid": vocab_valid,
        "RDF_VR": {"canonical": _rate(n_rdf, n)},
        "Spec_VR": {"canonical": _rate(n_spec, n_rdf), "site": _rate(n_spec, n)},
        "Vocab_VR": {"canonical": _rate(vocab_valid, n_spec), "official_code": _rate(vocab_valid, n_spec),
                     "site": _rate(vocab_valid, n)},
        "EMR": {"canonical": _rate(iso, len(structural)), "official_code": _rate(iso, len(structural)),
                "paper_text": _rate(iso, n)},
        "PMS": {"canonical": {"value": sum(f1) / len(f1) if f1 else None, "sum": sum(f1), "denominator": len(f1)},
                "official_code": {"value": sum(f1) / len(f1) if f1 else None, "sum": sum(f1),
                                  "denominator": len(f1)},
                "paper_text": {"value": sum(f1) / n if n else None, "sum": sum(f1), "denominator": n}},
    }
    if aser_rows is not None:
        evaluated = [a for a in aser_rows if a.get("official")]
        success = [a for a in evaluated if a["official"]["status"] == "success"]
        equivalent = sum(1 for a in success if a["official"]["equivalent"])
        determined = [a for a in evaluated if a["paper"]["outcome"] in ("EQUIVALENT", "NON_EQUIVALENT")]
        paper_equivalent = sum(1 for a in determined if a["paper"]["outcome"] == "EQUIVALENT")
        metrics["ASER_counts"] = {
            "equivalent": equivalent, "non_equivalent": len(success) - equivalent,
            # a graph was generated, but a validation raised: the paper's UNDETERMINED (the code counts it)
            "undetermined_paper": sum(1 for a in success if a["paper"]["outcome"] == "UNDETERMINED"),
            "failed_evaluation": len(evaluated) - len(success),
            "not_evaluated": sum(1 for a in aser_rows if not a.get("official"))}
        metrics["ASER"] = {"canonical": _rate(equivalent, len(success)),
                           "official_code": _rate(equivalent, len(success)),
                           "paper_text": _rate(paper_equivalent, len(determined)),
                           "figure_caption_and_site": _rate(equivalent, n),
                           "coverage": {"run": len(evaluated), "graph_generated": len(success),
                                        "determined_paper": len(determined), "N": n},
                           "undetermined_reasons": dict(Counter(a["paper"]["reason"] for a in evaluated
                                                                if a["paper"]["outcome"] == "UNDETERMINED")),
                           "candidates_using_sparql": sum(1 for a in evaluated if a.get("candidate_uses_sparql")),
                           "validation_errors": sum(1 for a in evaluated if a.get("candidate_validation_error")
                                                    or a.get("reference_validation_error"))}
    if ler_rows is not None:
        run = [r for r in ler_rows if r.get("outcome")]
        determined = [r for r in run if r["outcome"] in ("EQUIVALENT", "NON_EQUIVALENT")]
        equivalent = sum(1 for r in determined if r["outcome"] == "EQUIVALENT")
        failed = {"parse_failure", "translation_failure"}
        metrics["LER_counts"] = {
            "equivalent": equivalent, "non_equivalent": len(determined) - equivalent,
            "undetermined": sum(1 for r in run if r["outcome"] == "UNDETERMINED" and r.get("reason") not in failed),
            "failed_evaluation": sum(1 for r in run if r["outcome"] == "UNDETERMINED" and r.get("reason") in failed),
            "not_evaluated": sum(1 for r in ler_rows if not r.get("outcome"))}
        metrics["LER"] = {"canonical": _rate(equivalent, len(determined)),
                          "paper_text": _rate(equivalent, len(determined)),
                          "figure_caption": _rate(equivalent, n),
                          "coverage": {"run": len(run), "determined": len(determined), "N": n,
                                       "rate": (len(determined) / n) if n else None},
                          "undetermined_reasons": dict(Counter(r["reason"] for r in run
                                                               if r["outcome"] == "UNDETERMINED"))}
    return metrics


def check_against_official(ours: Mapping[str, Any], official_row: Mapping[str, Any]) -> List[str]:
    """Where this evaluation differs from the official CSV (should be nowhere). The official code skips a null
    output (it stays in N as RDF-valid, outside the spec stage's failures); its RDF-VR and Spec-VR are therefore
    recomputed from our counts with that corner case for the comparison only — never reported as a metric."""
    n, parse_errors = ours["N"], ours["parse_errors"]
    n_spec = ours["N_valid"] + ours["vocab_errors"]
    pairs = {"RDF_VR": (n - parse_errors) / n if n else None,
             "Spec_VR": n_spec / (n - parse_errors) if n - parse_errors else None,
             "Vocab_VR": ours["Vocab_VR"]["canonical"]["value"], "EMR": ours["EMR"]["official_code"]["value"],
             "PMS": ours["PMS"]["official_code"]["value"]}
    problems = []
    for key, value in pairs.items():
        theirs = official_row.get(key)
        if (value is None) != (theirs is None) or (value is not None and abs(value - theirs) > 1e-9):
            problems.append(f"{key}: ours {value}, official {theirs}")
    if int(official_row.get("N") or 0) != n:
        problems.append(f"N: ours {n}, official {official_row.get('N')}")
    return problems


# -- the evaluation -------------------------------------------------------------------------------------

def record_metrics(record: Mapping[str, Any], aser_row: Optional[Mapping[str, Any]],
                   ler_row: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """One record's outcome on every metric (``metrics/per_record.jsonl``)."""
    validity = validity_view(record)
    structural = record.get("structural") or {}
    scores = (structural.get("similarity") or {}).get("scores") or {}
    return {"id": record["id"], "subset": subset_of(record["id"]), "null_output": validity["null_output"],
            "parsing_valid": validity["parsing_valid"], "spec_valid": validity["spec_valid"],
            "vocab_valid": validity["vocab_valid"], "failure_type": validity["failure_type"],
            "emr": None if structural.get("status") != "success" else bool(structural.get("isomorphic")),
            "pms_f1": scores.get("f1_score") if structural.get("status") == "success" else None,
            "aser_official": (aser_row or {}).get("official"), "aser_paper": (aser_row or {}).get("paper"),
            "ler": None if not ler_row or not ler_row.get("outcome") else
            {"outcome": ler_row["outcome"], "reason": ler_row.get("reason")}}


def text2shacl_metrics(run_directory: Path, results: Mapping[str, Mapping[str, Any]], ids: Sequence[str]) -> Dict:
    """``<run>/text2shacl_metrics/``: Text2SHACL's operational metrics per record, per subset and over the ids."""
    records = []
    for record_id in ids:
        case = run_directory / "cases" / record_id
        details = persistence.load_case_details(str(case)) if (case / "result.json").is_file() else {}
        records.append(telemetry.text2shacl_record(results[record_id], details))
    directory = run_directory / "text2shacl_metrics"
    _write_jsonl(directory / "per_record.jsonl", records)
    by_subset = {s: telemetry.aggregate(r for r in records if r["subset"] == s) for s in _ordered_subsets(ids)}
    summary = telemetry.aggregate(records)
    _write_json(directory / "by_subset.json", by_subset)
    _write_json(directory / "summary.json", summary)
    return {"summary": summary, "by_subset": by_subset}


def evaluate(run_directory: Path, *, dataset_root: Path = DEFAULT_DATASET_ROOT, skip_aser: bool = False,
             skip_ler: bool = False, skip_constraint_match: bool = False) -> Dict[str, Any]:
    """Evaluate a completed run (see the module docstring); the metrics (``metrics/metrics.json``)."""
    # Absolute: the official scripts run with their cwd inside the run, so a relative path would not resolve there.
    run_directory, dataset_root = Path(run_directory).resolve(), Path(dataset_root).resolve()
    manifest = json.loads((run_directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dry_run") or manifest.get("status") != "completed":
        raise EvaluationError(f"{run_directory}: the run is not completed (status {manifest.get('status')})")
    predictions = _read_jsonl(run_directory / "predictions.jsonl")
    results = {r["id"]: r for r in _read_jsonl(run_directory / "results.jsonl")}
    selected = manifest["ids"]["selected"]
    ids = [p["id"] for p in predictions]
    if len(ids) != len(set(ids)):
        raise EvaluationError(f"duplicate ids in predictions.jsonl: {sorted(i for i in set(ids) if ids.count(i) > 1)}")
    if ids != selected or sorted(results) != sorted(selected):
        raise EvaluationError("predictions/results do not hold exactly the selected ids, in order")
    if any(p["output_shacl"] == "" for p in predictions):
        raise EvaluationError("an empty-string prediction (a FAILED case must be null)")
    label = manifest["system"]["label"]
    benchmark = manifest["config"]["normalized"]["benchmark"]
    evaluation = run_directory / "evaluation"
    evaluation.mkdir(exist_ok=True)
    started = _timestamp()
    official_records = run_official(evaluation, predictions, label, dataset_root,
                                    benchmark["structural"]["normalize_rdf_lists"])
    flat = [r for subset in official_records for r in official_records[subset]]
    _write_jsonl(evaluation / "validity" / "per_record.jsonl", (validity_view(r) for r in flat))
    views = [structural_view(r) for r in flat]
    _write_jsonl(evaluation / "structural" / "per_record.jsonl", views)
    _write_json(evaluation / "structural" / "stats.json",
                {"global": structural_stats(views),
                 "by_subset": {s: structural_stats([v for v in views if subset_of(v["id"]) == s])
                               for s in official_records}})
    audit = [postprocessing_audit(_raw_output(run_directory, r["id"]), r) for r in flat]
    _write_jsonl(evaluation / "postprocessing_audit.jsonl", audit)
    _write_json(evaluation / "postprocessing.json", {
        "official_script": "NL2SHACL-Translator/postprocess.py (for raw LLM output)",
        "path_used": "NL2SHACL-Translator/attach_reference.py (external systems: no cleanup)",
        "transformations": POSTPROCESS_TRANSFORMATIONS, "applied": [],
        "comparisons": dict(Counter(a["comparison"] for a in audit))})
    aser_rows = None if skip_aser else run_aser(evaluation, flat, benchmark["aser"])
    ler_rows = None if skip_ler else run_ler(evaluation, flat, benchmark["ler"])
    constraint_match = None if skip_constraint_match else run_constraint_match(evaluation, flat)
    aser_by_id = {r["id"]: r for r in aser_rows or []}
    ler_by_id = {r["id"]: r for r in ler_rows or []}
    _write_jsonl(evaluation / "metrics" / "per_record.jsonl",
                 (record_metrics(r, aser_by_id.get(r["id"]), ler_by_id.get(r["id"])) for r in flat))

    def part(rows, subset):
        return None if rows is None else [r for r in rows if subset_of(r["id"]) == subset]

    by_subset = {s: aggregate(official_records[s], part(aser_rows, s), part(ler_rows, s)) for s in official_records}
    overall = aggregate(flat, aser_rows, ler_rows)  # recomputed over every record, never a mean of subsets
    csv_rows = official_csv(evaluation)
    consistency = {s: check_against_official(by_subset[s], csv_rows[s]) for s in by_subset}
    consistency["overall"] = check_against_official(overall, csv_rows["overall"])
    identity = {"run_id": manifest["run_id"], "system_label": label, "protocol": manifest["protocol"],
                "input_protocol": manifest["input_protocol"], "config_sha256": manifest["config"]["file_sha256"],
                "evaluated_ids": len(flat)}
    _write_json(evaluation / "metrics" / "overall.json", {**identity, "metrics": overall})
    _write_json(evaluation / "metrics" / "by_subset.json", {**identity, "metrics": by_subset})
    _write_subset_csv(evaluation / "metrics" / "by_subset.csv", by_subset, overall)
    _write_official_table(evaluation / "metrics" / "metrics_summary.csv", evaluation)
    operational = text2shacl_metrics(run_directory, results, ids)
    metrics = {**identity, "global": overall, "by_subset": by_subset, "official_csv": csv_rows,
               "official_consistency": consistency,
               "postprocessing_comparisons": dict(Counter(a["comparison"] for a in audit)),
               "text2shacl": operational["summary"], "provenance": METRICS,
               "gold_constraint_match": constraint_match}
    _write_json(evaluation / "metrics" / "metrics.json", metrics)
    _write_json(evaluation / "evaluation_manifest.json", {
        "run_id": manifest["run_id"], "started_at": started, "finished_at": _timestamp(),
        "status": "completed" if not any(consistency.values()) else "completed_with_inconsistencies",
        "skipped": {"aser": skip_aser, "ler": skip_ler, "constraint_match": skip_constraint_match},
        "settings": {"structural": benchmark["structural"], "aser": benchmark["aser"], "ler": benchmark["ler"]},
        "postprocessing": "none applied (attach_reference.py; see postprocessing.json)",
        "environment": env.probe(), "text2shacl": env.text2shacl_state(), "provenance": METRICS,
        "ler_prover_strategies": [{"name": n, "arguments": a} for n, a in ler.PROVER_STRATEGIES]})
    return metrics


def _write_official_table(path: Path, evaluation: Path) -> None:
    """The official compute_metrics.py tables (per subset, then overall) as one CSV, rows as written."""
    lines: List[str] = []
    for directory in ("metrics-output", "metrics-output-overall"):
        rows = (evaluation / "official-logs" / directory / "metrics_summary.csv").read_text(encoding="utf-8")
        rows = rows.splitlines()
        lines += rows if not lines else rows[1:]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_subset_csv(path: Path, by_subset: Mapping[str, Mapping[str, Any]], overall: Mapping[str, Any]) -> None:
    columns = ["subset", "N", "null_outputs", "N_valid", "RDF_VR", "Spec_VR", "Vocab_VR", "EMR", "PMS",
               "ASER", "ASER_paper", "ASER_over_N", "ASER_equivalent", "ASER_non_equivalent", "ASER_undetermined",
               "ASER_failed", "LER", "LER_over_N", "LER_coverage", "LER_equivalent", "LER_non_equivalent",
               "LER_undetermined", "LER_failed"]

    def value(metric, variant="canonical"):
        found = (metric or {}).get(variant) or {}
        return "" if found.get("value") is None else f"{found['value']:.4f}"

    def count(m, metric, key):
        return "" if m.get(metric) is None else m[metric][key]

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for name, m in [*by_subset.items(), ("overall", overall)]:
            writer.writerow([name, m["N"], m["null_outputs"], m["N_valid"], value(m["RDF_VR"]), value(m["Spec_VR"]),
                             value(m["Vocab_VR"]), value(m["EMR"]), value(m["PMS"]), value(m.get("ASER")),
                             value(m.get("ASER"), "paper_text"), value(m.get("ASER"), "figure_caption_and_site"),
                             count(m, "ASER_counts", "equivalent"), count(m, "ASER_counts", "non_equivalent"),
                             count(m, "ASER_counts", "undetermined_paper"), count(m, "ASER_counts", "failed_evaluation"),
                             value(m.get("LER")), value(m.get("LER"), "figure_caption"),
                             "" if not m.get("LER") or m["LER"]["coverage"]["rate"] is None
                             else f"{m['LER']['coverage']['rate']:.4f}",
                             count(m, "LER_counts", "equivalent"), count(m, "LER_counts", "non_equivalent"),
                             count(m, "LER_counts", "undetermined"), count(m, "LER_counts", "failed_evaluation")])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.nl2shacl.evaluate",
                                     description="Evaluate a completed NL2SHACL run (no model call).")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--skip-aser", action="store_true")
    parser.add_argument("--skip-ler", action="store_true")
    parser.add_argument("--skip-constraint-match", action="store_true")
    args = parser.parse_args(argv)
    try:
        metrics = evaluate(args.output_dir / args.run_id, dataset_root=args.dataset_root, skip_aser=args.skip_aser,
                           skip_ler=args.skip_ler, skip_constraint_match=args.skip_constraint_match)
    except EvaluationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    g = metrics["global"]

    def show(metric, variant="canonical"):
        found = (metric or {}).get(variant) or {}
        return "n/a" if found.get("value") is None else \
            f"{found['value']:.4f} ({found.get('numerator', found.get('sum'))}/{found['denominator']})"

    print(f"N={g['N']} null={g['null_outputs']} RDF-VR {show(g['RDF_VR'])} Spec-VR {show(g['Spec_VR'])} "
          f"Vocab-VR {show(g['Vocab_VR'])} EMR {show(g['EMR'])} PMS {show(g['PMS'])} "
          f"ASER {show(g.get('ASER'))} LER {show(g.get('LER'))}")
    if any(metrics["official_consistency"].values()):
        print(f"WARNING: differs from the official CSV: {metrics['official_consistency']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
