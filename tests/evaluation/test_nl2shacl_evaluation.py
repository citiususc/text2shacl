"""The NL2SHACL evaluation: ASER and LER on fixtures, every denominator, the official scripts, the audit.

Needs the evaluation toolchain (``python -m evaluation.nl2shacl.setup --install``): the evaluation
venv (RDFGraphGen), the local Java 21 and SHACL2FOL. No model; the external checkouts are never modified.

    python tests/evaluation/test_nl2shacl_evaluation.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from evaluation.nl2shacl import aser, evaluate, ler, official, telemetry  # noqa: E402
from evaluation.nl2shacl.config import load_benchmark_config  # noqa: E402
from evaluation.nl2shacl.dataset import DEFAULT_DATASET_ROOT  # noqa: E402
from evaluation.nl2shacl.environment import REPOSITORY  # noqa: E402

# The snippet-mode profile is an offline test fixture (the canonical profile is evaluation/nl2shacl/nl2shacl.yaml).
SNIPPET_CONFIG = Path(REPO) / "tests" / "fixtures" / "configurations" / "nl2shacl-snippet.yaml"

CHECKS = []
TMP = Path(tempfile.mkdtemp(prefix="text2shacl-nl2shacl-evaluation-"))
P = "@prefix ex: <http://example.org/ns#> .\n@prefix sh: <http://www.w3.org/ns/shacl#> .\n"


def shape(body, name="ex:S", target="ex:Person"):
    return f"{P}{name} a sh:NodeShape ; sh:targetClass {target} ; sh:property [ sh:path ex:knows ; {body} ] .\n"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def main():
    try:
        official_checks()
        aggregation_checks()
        audit_checks()
        ler_checks()
        aser_checks()
        telemetry_checks()
        end_to_end_checks()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    for name in ("dataset", "framework", "shacl2fol"):
        status = subprocess.run(["git", "-C", str(REPOSITORY[name].path), "status", "--porcelain"],
                                capture_output=True, text=True).stdout
        check(f"the external {name} checkout is untouched", status == "")
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def official_checks():
    source = (official.SHAPES_EVALUATION / "evaluators.py").read_text(encoding="utf-8")
    check("STANDARD_PREFIXES is the official evaluator's text, verbatim", official.STANDARD_PREFIXES_SOURCE in source)
    check("full_document prepends exactly those prefixes", official.full_document("X").startswith(
        "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix xsd:") and official.full_document("X").endswith("\n\nX"))


def _record(i, status="evaluated", failure=None, structural=None):
    validity = None if status == "skipped" else {"validation_error": None if failure is None else
                                                 {"failure_type": failure, "failure_stage": 1}}
    return {"id": f"x-{i}", "status": status, "validity": validity, "structural": structural, "semantic": None,
            "output_shacl": None, "reference_shacl": None}


def _struct(iso, f1):
    return {"status": "success", "isomorphic": iso, "similarity": {"scores": {"f1_score": f1}}}


RECORDS = ([_record(0, "skipped"), _record(1, failure="SyntaxError"), _record(2, failure="MetaSyntaxError"),
            _record(3, failure="LinterError")]
           + [_record(4 + k, structural=_struct(k < 3, f)) for k, f in enumerate((1.0, 1.0, 1.0, 0.5, 0.25, 0.0))])


def aggregation_checks():
    m = evaluate.aggregate(RECORDS)

    def r(metric, variant):
        found = m[metric][variant]
        return found["numerator"], found["denominator"]

    check(f"RDF-VR: one value, parseable / N, a null output a parse failure ({r('RDF_VR', 'canonical')}); no "
          f"second RDF-VR", r("RDF_VR", "canonical") == (8, 10) and set(m["RDF_VR"]) == {"canonical"})
    check("Spec-VR: over the RDF-parseable outputs, the null never reaches it (7/8); the site's 1/N (7/10)",
          r("Spec_VR", "canonical") == (7, 8) and r("Spec_VR", "site") == (7, 10)
          and "official_code" not in m["Spec_VR"])
    valid = [_record(100 + k, structural=_struct(True, 1.0)) for k in range(230)]
    nulls = [_record(400 + k, "skipped") for k in range(4)]
    big = evaluate.aggregate(valid + nulls)
    check("230 parseable + 4 null -> RDF-VR = 230/234; the nulls never reach Spec-VR (230/230) or Vocab-VR (230/230)",
          (big["RDF_VR"]["canonical"]["numerator"], big["RDF_VR"]["canonical"]["denominator"]) == (230, 234)
          and (big["Spec_VR"]["canonical"]["numerator"], big["Spec_VR"]["canonical"]["denominator"]) == (230, 230)
          and (big["Vocab_VR"]["canonical"]["numerator"], big["Vocab_VR"]["canonical"]["denominator"]) == (230, 230)
          and big["null_outputs"] == 4)
    small = evaluate.aggregate([_record(1, structural=_struct(True, 1.0)), _record(2, structural=_struct(False, 0.5)),
                                _record(3, "skipped")])
    check("2 valid + 1 null -> RDF-VR = 2/3", (small["RDF_VR"]["canonical"]["numerator"],
                                              small["RDF_VR"]["canonical"]["denominator"]) == (2, 3))
    view = evaluate.validity_view({"id": "x", "status": "skipped", "validity": None})
    check("a null output is an RDF failure (parsing_valid false), never spec- or vocab-checked",
          view["null_output"] and view["parsing_valid"] is False and view["spec_valid"] is None
          and view["vocab_valid"] is None and view["failure_type"] == "NullOutput")
    check("Vocab-VR: 6/7 (stage-conditional), site 6/10", r("Vocab_VR", "canonical") == (6, 7)
          and r("Vocab_VR", "site") == (6, 10))
    check("EMR: over N_valid (3/6) and, the paper text, over N (3/10)", r("EMR", "official_code") == (3, 6)
          and r("EMR", "paper_text") == (3, 10))
    check("PMS: the mean F1 over N_valid (3.75/6) and over N (3.75/10)",
          abs(m["PMS"]["official_code"]["value"] - 3.75 / 6) < 1e-12 and m["PMS"]["paper_text"]["denominator"] == 10)
    aser_rows = [{"id": "a", "official": {"status": "success", "equivalent": True},
                  "paper": {"outcome": "EQUIVALENT", "reason": None}},
                 {"id": "b", "official": {"status": "success", "equivalent": False},
                  "paper": {"outcome": "NON_EQUIVALENT", "reason": None}},
                 {"id": "c", "official": {"status": "success", "equivalent": True},
                  "paper": {"outcome": "UNDETERMINED", "reason": "candidate_validation_failed"},
                  "candidate_validation_error": "boom"},
                 {"id": "d", "official": {"status": "failure", "equivalent": None},
                  "paper": {"outcome": "UNDETERMINED", "reason": "graph_generation_failed"}},
                 {"id": "e", "outcome": None, "not_run": "not_fully_valid", "official": None, "paper": None}]
    ler_rows = [{"id": "a", "outcome": "EQUIVALENT"}, {"id": "b", "outcome": "NON_EQUIVALENT"},
                {"id": "c", "outcome": "UNDETERMINED", "reason": "unsupported_component"},
                {"id": "d", "outcome": None, "not_run": "not_fully_valid"}]
    m = evaluate.aggregate(RECORDS, aser_rows, ler_rows)
    check("ASER: official code over generated graphs (2/3), paper text over generated AND validated (1/2), "
          "figure caption / site over N (2/10)", r("ASER", "official_code") == (2, 3)
          and r("ASER", "paper_text") == (1, 2) and r("ASER", "figure_caption_and_site") == (2, 10)
          and m["ASER"]["coverage"] == {"run": 4, "graph_generated": 3, "determined_paper": 2, "N": 10})
    check("LER: over determined outcomes (1/2), the caption's N (1/10), coverage 2/10, reasons counted",
          r("LER", "canonical") == (1, 2) and r("LER", "figure_caption") == (1, 10)
          and m["LER"]["coverage"]["determined"] == 2 and m["LER"]["undetermined_reasons"]
          == {"unsupported_component": 1})
    # The official compute_metrics.py on the same records: our official_code variant must equal it.
    directory = TMP / "official-metrics"
    directory.mkdir()
    (directory / "x-dataset_fixture_eval.jsonl").write_text("".join(json.dumps(x) + "\n" for x in RECORDS))
    done = official.run_script("compute_metrics", ["--input", directory, "--output_dir", TMP / "metrics-out",
                                                   "--log_dir", TMP / "logs-out"], TMP, TMP / "compute.log")
    import csv

    with open(TMP / "metrics-out" / "metrics_summary.csv") as handle:
        row = {k: (float(v) if k not in ("subset", "model") and v not in ("", "None") else v)
               for k, v in next(csv.DictReader(handle)).items()}
    check(f"the official compute_metrics.py agrees with our counts (its null corner case recomputed for the check "
          f"only, never reported) (exit {done.returncode})",
          done.returncode == 0 and evaluate.check_against_official(evaluate.aggregate(RECORDS), row)
          == [])
    small, large = RECORDS[:2], RECORDS[2:]
    subset_values = [evaluate.aggregate(part)["RDF_VR"]["canonical"]["value"] for part in (small, large)]
    pooled = evaluate.aggregate(RECORDS)["RDF_VR"]["canonical"]["value"]
    check(f"global = recomputed over all records ({pooled}), not the mean of subset values "
          f"({sum(subset_values) / 2})", pooled == 0.8 and abs(sum(subset_values) / 2 - pooled) > 0.1)
    tampered = {**row, "EMR": 0.9}
    check("a disagreement with the official CSV is reported",
          evaluate.check_against_official(evaluate.aggregate(RECORDS), tampered) != [])


def audit_checks():
    record = {"id": "x-1", "output_shacl": shape("sh:minCount 1")}
    digest = hashlib.sha256(record["output_shacl"].encode()).hexdigest()
    check("post-processing audit: nothing applied, raw and evaluated SHA-256 kept, identical",
          evaluate.postprocessing_audit(record["output_shacl"], record) == {
              "id": "x-1", "transformations_applied": [], "raw_output_sha256": digest,
              "evaluated_output_sha256": digest, "comparison": "identical"})
    check("a different text with the same graph is detected as isomorphic, another graph as different",
          evaluate.postprocessing_audit("# a comment\n" + record["output_shacl"], record)["comparison"] == "isomorphic"
          and evaluate.postprocessing_audit(shape("sh:minCount 2"), record)["comparison"] == "different")
    classes = {t["class"] for t in evaluate.POSTPROCESS_TRANSFORMATIONS}
    source = (official.TRANSLATOR / "postprocess.py").read_text()
    check("the official postprocess.py transformations are classified A/B/C and none is applied",
          classes == {"A", "B", "C"} and not any(t["applied"] for t in evaluate.POSTPROCESS_TRANSFORMATIONS)
          and "re.sub(r'\\[([^\\]]+)\\]\\(([^)]+)\\)'" in source and '```ttl' in source)
    view = evaluate.structural_view({"id": "x", "structural": None,
                                     "output_shacl": "# comment one\n#two\n" + shape("sh:minCount 1"),
                                     "reference_shacl": shape("sh:minCount 1")})
    check("structural statistics: triples, shapes, components; comments counted, not compared",
          view["output"]["comment_lines"] == 2 and view["output"]["triples"] == view["reference"]["triples"]
          and view["output"]["shacl_predicates"] == view["reference"]["shacl_predicates"]
          and view["output"]["property_shapes"] == 1 and not view["evaluated"])


def ler_checks():
    settings = {"time_limit": 60, "timeout": 300}
    weak, strong = shape("sh:minCount 1"), shape("sh:minCount 2")
    result = ler.evaluate_record("f-1", weak, strong, TMP / "ler" / "f-1", **settings)
    directions = {k: v["outcome"] for k, v in result["directions"].items()}
    check(f"LER: minCount 2 vs 1 -> NON_EQUIVALENT, candidate ⊑ reference proven ({directions})",
          result["outcome"] == "NON_EQUIVALENT" and directions == {"candidate_in_reference": "CONTAINED",
                                                                   "reference_in_candidate": "NOT_CONTAINED"})
    check("the counterexample comes from a finite model (fmb), the proof from saturation",
          result["directions"]["reference_in_candidate"]["decided_by"] == "fmb"
          and result["directions"]["candidate_in_reference"]["decided_by"] == "saturation")
    renamed = P + ("ex:Other a sh:NodeShape ; sh:targetClass ex:Person ; sh:property ex:P .\n"
                   "ex:P a sh:PropertyShape ; sh:path ex:knows ; sh:minCount 1 .\n")
    result = ler.evaluate_record("f-2", weak, renamed, TMP / "ler" / "f-2", **settings)
    check("LER: the same constraint under other shape names (named property shape) -> EQUIVALENT",
          result["outcome"] == "EQUIVALENT")
    result = ler.evaluate_record("f-3", weak, weak, TMP / "ler" / "f-3", **settings)
    mapping = result["shape_mapping"]
    check("a shape IRI shared by both sides is separated (else one theory merges them): EQUIVALENT, mapped apart",
          result["outcome"] == "EQUIVALENT" and set(mapping["reference"].values()).isdisjoint(
              mapping["candidate"].values()) and "http://example.org/ns#S" in mapping["reference"])
    logs = TMP / "ler" / "f-3" / "candidate_in_reference"
    check("prover logs persisted: inputs, config, TPTP theory, stdout/stderr per strategy",
          {"first.ttl", "second.ttl"} <= {p.name for p in logs.iterdir()}
          and {"config.properties", "theory.tptp", "stdout.txt", "stderr.txt"}
          <= {p.name for p in (logs / "saturation").iterdir()})
    for label, candidate, component in (
            ("sh:datatype", shape("sh:datatype <http://www.w3.org/2001/XMLSchema#string>"), "datatype"),
            ("sh:pattern", shape('sh:pattern "^a"'), "pattern"),
            ("sh:xone", P + "ex:S a sh:NodeShape ; sh:targetClass ex:P ; sh:xone ( [ sh:class ex:A ] "
                            "[ sh:class ex:B ] ) .\n", "xone"),
            ("sh:lessThan", shape("sh:lessThan ex:other"), "lessThan"),
            ("SHACL-SPARQL", P + 'ex:S a sh:NodeShape ; sh:targetClass ex:P ; sh:sparql [ sh:select "SELECT $this '
                                 'WHERE { }" ] .\n', "sparql"),
            ("an implicit class target", P + "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
                                             "ex:Person a sh:NodeShape, rdfs:Class ; sh:property [ sh:path ex:knows ; "
                                             "sh:minCount 1 ] .\n", "implicit_class_target")):
        directory = TMP / "ler" / f"u-{component}"
        result = ler.evaluate_record("u", weak, candidate, directory, **settings)
        check(f"LER: {label} is unsupported by SHACL2FOL -> UNDETERMINED before any prover call",
              result["outcome"] == "UNDETERMINED" and result["reason"] == "unsupported_component"
              and component in result["unsupported_components"]["candidate"] and not directory.exists())
    result = ler.evaluate_record("slow", weak, strong, TMP / "ler" / "slow", time_limit=60, timeout=0.001)
    check(f"LER: a direction over its wall-clock budget -> UNKNOWN (timeout) -> UNDETERMINED ({result['reason']})",
          result["outcome"] == "UNDETERMINED" and result["reason"] == "timeout"
          and result["directions"]["candidate_in_reference"]["attempts"][0]["reason"] == "timeout")
    result = ler.evaluate_record("p", weak, "this is not turtle", TMP / "ler" / "p", **settings)
    check("LER: an unparsable candidate -> UNDETERMINED (parse_failure)", result["outcome"] == "UNDETERMINED"
          and result["reason"] == "parse_failure")
    broken = P + ("ex:S a sh:NodeShape ; sh:targetClass ex:P ; sh:closed true ; sh:ignoredProperties ex:notAList ;"
                  " sh:property [ sh:path ex:knows ; sh:minCount 1 ] .\n")
    result = ler.evaluate_record("t", weak, broken, TMP / "ler" / "t", **settings)
    check(f"LER: a shape SHACL2FOL fails to translate -> UNDETERMINED (translation_failure: {result['reason']})",
          result["outcome"] == "UNDETERMINED" and result["reason"] == "translation_failure")


def aser_checks():
    settings = {"scale": 5, "batch_size": 100, "seed": 7}
    reference = shape("sh:minCount 1")
    a, b = TMP / "aser" / "g1.ttl", TMP / "aser" / "g2.ttl"
    first = aser.generate_graph(official.full_document(reference), a, **settings)
    second = aser.generate_graph(official.full_document(reference), b, **settings)
    check("ASER: RDFGraphGen in a fresh seeded process — the same seed, the same graph bytes",
          first["status"] == second["status"] == "generated" and a.read_bytes() == b.read_bytes())
    graph = TMP / "aser" / "same.ttl"
    result = aser.evaluate_record("s", reference, reference, graph, **settings)
    check("ASER: identical shapes -> EQUIVALENT (official and paper readings)", result["outcome"] == "EQUIVALENT"
          and result["official"] == {"status": "success", "equivalent": True}
          and result["paper"]["outcome"] == "EQUIVALENT" and not result["generation"]["reused"])
    again = aser.evaluate_record("s", reference, reference, graph, **settings)
    check("the persisted graph is reused, never regenerated", again["generation"]["reused"]
          and again["outcome"] == "EQUIVALENT")
    result = aser.evaluate_record("n", reference, shape("sh:maxCount 0"), TMP / "aser" / "n.ttl", **settings)
    check(f"ASER: a contradicting candidate -> NON_EQUIVALENT ({result['candidate_violations']} vs "
          f"{result['reference_violations']} violating focus nodes)", result["outcome"] == "NON_EQUIVALENT"
          and result["focus_nodes_only_in_candidate"])
    sparql = P + ('ex:S a sh:NodeShape ; sh:targetClass ex:Person ; sh:sparql [ a sh:SPARQLConstraint ; '
                  'sh:select "SELECT $this WHERE { FILTER NOT EXISTS { $this <http://example.org/ns#knows> ?x } }" ] .\n')
    result = aser.evaluate_record("q", reference, sparql, TMP / "aser" / "q.ttl", **settings)
    check(f"ASER: a SHACL-SPARQL candidate is evaluated, not discarded ({result['outcome']})",
          result["candidate_uses_sparql"] and result["official"]["status"] == "success"
          and result["candidate_validation_error"] is None and result["outcome"] == "EQUIVALENT")
    erroring = sparql.replace("<http://example.org/ns#knows>", "ex:knows")  # no sh:prefixes: pySHACL raises
    result = aser.evaluate_record("e", reference, erroring, TMP / "aser" / "e.ttl", **settings)
    check("ASER: a candidate whose validation raises — official code: an empty violation set (here 'equivalent'); "
          "paper reading: UNDETERMINED, the error recorded",
          result["official"] == {"status": "success", "equivalent": True}
          and result["paper"] == {"outcome": "UNDETERMINED", "reason": "candidate_validation_failed"}
          and "prefix" in result["candidate_validation_error"])
    result = aser.evaluate_record("x", "this is not turtle", reference, TMP / "aser" / "x.ttl", **settings)
    check("ASER: no graph generated -> official failure (excluded), paper UNDETERMINED",
          result["official"] == {"status": "failure", "equivalent": None}
          and result["paper"]["outcome"] == "UNDETERMINED" and not (TMP / "aser" / "x.ttl").exists())


def telemetry_checks():
    events = TMP / "events.jsonl"
    rows = [{"record": "run", "status": "completed", "started_at": "2026-10-16T00:00:00Z",
             "finished_at": "2026-10-16T00:00:04Z"},
            {"record": "step", "action": "DECOMPOSE", "attempts": [
                {"role": "decomposer", "status": "reply", "duration_ms": 1000.0,
                 "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}]},
            {"record": "step", "action": "CORRECT", "attempts": [
                {"role": "corrector", "status": "reply", "duration_ms": 500.0,
                 "usage": {"input_tokens": 2, "output_tokens": 2, "total_tokens": 4}}]},
            {"record": "step", "action": "HITL_DRAFT_FALLBACK", "attempts": [
                {"role": "direct_synthesizer", "status": "reply", "duration_ms": 250.0,
                 "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}]}]
    events.write_text("".join(json.dumps(r) + "\n" for r in rows))
    trace = telemetry.summarize(events)
    check("telemetry, a normal traced run: calls and tokens by role, latency, wall time",
          trace["model_calls"] == 3 and trace["total_tokens"] == 21 and trace["by_role"]["decomposer"]["calls"] == 1
          and trace["by_role"]["corrector"]["latency_seconds"] == 0.5 and trace["wall_seconds"] == 4.0)
    check("telemetry: HITL_DRAFT_FALLBACK calls are Text2SHACL calls — counted in the total and on their own",
          trace["hitl_fallback_calls"] == 1 and trace["by_role"]["direct_synthesizer"]["calls"] == 1)
    summary_events = TMP / "events-summary.jsonl"
    summary_events.write_text("".join(json.dumps(r) + "\n" for r in [
        {"record": "run", "status": "completed"},
        {"record": "step", "action": "DECOMPOSE", "agent_id": "decomposer", "llm_calls": 2},
        {"record": "step", "action": "VALIDATE", "agent_id": "validator", "llm_calls": 0},
        {"record": "step", "action": "HITL_DRAFT_FALLBACK", "agent_id": "hitl", "llm_calls": 1}]))
    summarized = telemetry.summarize(summary_events)
    check("telemetry of a SUMMARY trace (no attempts): calls from llm_calls, tokens null — never 0 calls, never 0 tokens",
          summarized["model_calls"] == 3 and summarized["total_tokens"] is None
          and summarized["attempts_without_usage"] == 3 and summarized["hitl_fallback_calls"] == 1)
    details = {"contributions": [{"constraint_id": "C1", "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT",
                                  "selected_version": {"version": 2, "of": 2, "corrected": True}},
                                 {"constraint_id": "C2", "generation_mode": "COMPILED_CORE"}],
               "recovery": {"attempts": [{"mechanism": "CORRECT_FROM_REQUIREMENT"}, {"mechanism": "RETRY_ROUTE"}],
                            "document_rounds": 1},
               "hitl_drafts": [{"constraint_id": "C3"}]}
    result = {"id": "x-1", "subset": "x", "status": "REVIEW_REQUIRED", "valid": False, "review_required": True,
              "artifact_valid": True, "document_complete": False, "duration_seconds": 9.5, "telemetry": trace}
    record = telemetry.text2shacl_record(result, details)
    check("Text2SHACL record: generation modes, implementation (MIXED), selected version, corrections, recoveries, "
          "HITL fallback", record["implementation"] == "MIXED" and record["selected_versions"][0]["version"] == 2
          and record["correction_count"] == 1 and record["recovery_count"] == 3 and record["hitl_draft_fallback"]
          and record["total_tokens"] == 21 and record["latency_seconds"] == 9.5)
    untraced = telemetry.text2shacl_record({"id": "x-2", "subset": "x", "status": "FAILED", "duration_seconds": 1.0,
                                       "error": {"type": "X"}, "telemetry": {"available": False}}, {})
    check("Text2SHACL record without a trace: calls and tokens null, never zero",
          untraced["model_calls"] is None and untraced["total_tokens"] is None and untraced["implementation"] is None)
    summary = telemetry.aggregate([record, untraced])
    check("Text2SHACL aggregate: status, fallback and implementation rates over every case; costs over the traced one",
          summary["REVIEW_REQUIRED"] == {"count": 1, "rate": 0.5, "of": 2} and summary["FAILED"]["count"] == 1
          and summary["hitl_fallback"]["count"] == 1 and summary["mixed"]["count"] == 1
          and summary["model_calls"]["n"] == 1 and summary["total_tokens"]["mean"] == 21
          and summary["exceptions"]["count"] == 1)
    check("telemetry: no trace -> unavailable", telemetry.summarize(TMP / "missing.jsonl") == {"available": False})


def end_to_end_checks():
    """A completed run of three records (one null) through evaluate(): the official scripts, ASER, LER."""
    config = load_benchmark_config(SNIPPET_CONFIG)  # the frozen snippet-mode configuration
    run = TMP / "runs" / "e2e"
    ids = ["dcat-1", "dcat-2", "epo-1"]
    references = {i: (DEFAULT_DATASET_ROOT / f"{i.rsplit('-', 1)[0]}-dataset" / "shacl" / f"{i}.ttl").read_text()
                  for i in ids}
    outputs = {"dcat-1": references["dcat-1"], "dcat-2": None, "epo-1": references["epo-1"]}
    for i in ids:
        (run / "cases" / i).mkdir(parents=True)
        if outputs[i] is not None:
            (run / "cases" / i / "shapes.ttl").write_text(outputs[i])  # the run document
    (run / "predictions.jsonl").write_text("".join(json.dumps({"id": i, "output_shacl": outputs[i]}) + "\n"
                                                   for i in ids))
    (run / "results.jsonl").write_text("".join(json.dumps({
        "id": i, "status": {"dcat-1": "READY", "dcat-2": "FAILED", "epo-1": "REVIEW_REQUIRED"}[i],
        "review_required": i == "epo-1", "duration_seconds": 1.0,
        "output_shacl_sha256": hashlib.sha256(outputs[i].encode()).hexdigest() if outputs[i] else None,
        "telemetry": {"available": False}}) + "\n" for i in ids))
    (run / "manifest.json").write_text(json.dumps({
        "run_id": "e2e", "dry_run": False, "status": "completed", "ids": {"selected": ids},
        "system": {"label": "fixture"}, "protocol": "paper", "input_protocol": "paper",
        "config": {"file_sha256": config.file_sha256, "normalized": config.normalized()}}))
    metrics = evaluate.evaluate(run)
    g = metrics["global"]
    evaluation = run / "evaluation"
    check("evaluate: the official scripts' results agree with ours, per subset and overall",
          not any(metrics["official_consistency"].values()) and set(metrics["official_csv"]) == {"dcat", "epo",
                                                                                                 "overall"})
    validity = {v["id"]: v for v in (json.loads(line) for line in
                                     (evaluation / "validity" / "per_record.jsonl").read_text().splitlines())}
    check("evaluate: READY valid -> RDF pass, REVIEW_REQUIRED valid -> RDF pass, FAILED/null -> RDF fail",
          validity["dcat-1"]["parsing_valid"] is True and validity["epo-1"]["parsing_valid"] is True
          and validity["dcat-2"]["parsing_valid"] is False and validity["dcat-2"]["spec_valid"] is None)
    check(f"evaluate: 2 valid + 1 null -> the single RDF-VR = {g['RDF_VR']['canonical']['numerator']}/"
          f"{g['RDF_VR']['canonical']['denominator']}", g["null_outputs"] == 1 and set(g["RDF_VR"]) == {"canonical"}
          and (g["RDF_VR"]["canonical"]["numerator"], g["RDF_VR"]["canonical"]["denominator"]) == (2, 3))
    processed = [json.loads(line) for line in (evaluation / "processed-output" /
                                               "dcat-dataset_fixture_processed.jsonl").read_text().splitlines()]
    inputs = [json.loads(line) for line in (evaluation / "input" / "dcat-dataset_fixture.jsonl").read_text().splitlines()]
    check("evaluate: the null is never turned into \"\" (input and processed files keep null)",
          [r["output_shacl"] for r in inputs if r["id"] == "dcat-2"] == [None]
          and [r["output_shacl"] for r in processed if r["id"] == "dcat-2"] == [None])
    check("evaluate: a reference against itself is isomorphic and ASER-equivalent",
          g["EMR"]["official_code"]["numerator"] == 2 and g["ASER"]["official_code"]["numerator"] == 2)
    check("evaluate: LER runs on the valid records only (2), each EQUIVALENT or UNDETERMINED with a reason",
          g["LER"]["coverage"]["run"] == 2)
    check("evaluate: post-processing audit — none applied, raw = evaluated for every record",
          metrics["postprocessing_comparisons"] == {"identical": 3})
    layout = ["input/dcat-dataset_fixture.jsonl", "processed-output/dcat-dataset_fixture_processed.jsonl",
              "official-eval/dcat-dataset_fixture_eval.jsonl", "official-logs/run_evaluation_dcat.log",
              "official-logs/metrics-output/metrics_summary.csv", "validity/per_record.jsonl",
              "structural/per_record.jsonl", "structural/stats.json", "semantic/aser/per_record.jsonl",
              "semantic/ler/per_record.jsonl", "postprocessing.json", "postprocessing_audit.jsonl",
              "metrics/per_record.jsonl", "metrics/overall.json", "metrics/by_subset.json", "metrics/by_subset.csv",
              "metrics/metrics_summary.csv", "metrics/metrics.json", "evaluation_manifest.json",
              "../text2shacl_metrics/per_record.jsonl", "../text2shacl_metrics/by_subset.json", "../text2shacl_metrics/summary.json"]
    missing = [p for p in layout if not (evaluation / p).is_file()]
    check(f"evaluate: the documented layout ({missing or 'complete'})", not missing
          and any((evaluation / "semantic" / "aser" / "generated_graphs").iterdir()))
    log = (evaluation / "official-logs" / "run_evaluation_dcat.log").read_text()
    check("the official run_evaluation ran with --normalize (the published evaluation's setting)",
          "--normalize" in log.splitlines()[0])
    check("evaluate: benchmark and Text2SHACL metrics kept apart; Text2SHACL counts FAILED over every case",
          metrics["text2shacl"]["FAILED"] == {"count": 1, "rate": 0.3333, "of": 3} and "text2shacl" not in metrics["global"])
    before = (evaluation / "semantic" / "aser" / "per_record.jsonl").read_bytes()
    again = evaluate.evaluate(run)
    check("evaluate again (resume): the same metrics, per-record results reused",
          again["global"] == metrics["global"]
          and (evaluation / "semantic" / "aser" / "per_record.jsonl").read_bytes() == before)
    predictions = (run / "predictions.jsonl").read_text()
    (run / "predictions.jsonl").write_text(predictions + predictions.splitlines()[0] + "\n")
    try:
        evaluate.evaluate(run)
        refused = None
    except evaluate.EvaluationError as exc:
        refused = str(exc)
    check(f"evaluate refuses duplicate ids ({refused})", refused and "duplicate" in refused)


if __name__ == "__main__":
    sys.exit(main())
