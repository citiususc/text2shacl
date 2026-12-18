"""The NL2SHACL runner: protocol selection, the frozen config, the gold barrier, outputs, resume — no model.

Every run uses a fake system registered through Text2SHACL's public registry and
built by ``create_system(name, run_config)`` (its ``from_run_config``), from a
copy of the frozen benchmark configuration that differs only in the system
name; runs write to a temporary directory. The real dataset is read (its input
files only); the external repositories are never modified.

    python tests/evaluation/test_nl2shacl_runner.py
"""
from tests.support.paths import ROOT as TEST_ROOT
from text2shacl.runtime.persistence.state_store import resolve_run

import hashlib
import json
import signal
import time
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from evaluation.nl2shacl import barrier  # noqa: E402
from evaluation.nl2shacl import runner as runner_module  # noqa: E402
from evaluation.nl2shacl.dataset import DEFAULT_DATASET_ROOT, load_dataset  # noqa: E402
from evaluation.nl2shacl.provenance import METRICS  # noqa: E402

# The snippet-mode profile is an offline test fixture (the canonical profile is evaluation/nl2shacl/nl2shacl.yaml).
SNIPPET_CONFIG = Path(REPO) / "tests" / "fixtures" / "configurations" / "nl2shacl-snippet.yaml"
from evaluation.nl2shacl.runner import (  # noqa: E402
    PILOTS,
    RunDirectoryError,
    RunError,
    RunOptions,
    SelectionError,
    compact,
    execute_run,
    main as runner_main,
    prepare_run,
    select_ids,
)
from text2shacl.workflows import (  # noqa: E402
    GenerationResult,
    InvalidRequest,
    TranslationWorkflow,
    register_system,
    unregister_system,
)

CHECKS = []
TMP = Path(tempfile.mkdtemp(prefix="text2shacl-nl2shacl-runner-"))
FAKE = "test_nl2shacl_runner_fake"
DATASET = load_dataset()
BY_DESCRIPTION = {case.description: case.case_id for case in DATASET.cases}
BEHAVIOUR = {}   # case id -> what the fake does; "ready" otherwise
CALLS = []       # case ids, in call order
BUILT = []       # the run configurations the fake was built from
SHAPE = "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix ex: <http://example.org/ns#> .\nex:S a sh:NodeShape .\n"
GOLD = DEFAULT_DATASET_ROOT / "dcat-dataset" / "shacl" / "dcat-1.ttl"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def raises(error, build):
    try:
        build()
    except error as exc:
        return str(exc) or type(exc).__name__
    except Exception as exc:  # the wrong error is a failure, reported
        return None if not isinstance(exc, error) else str(exc)
    return None


class FakeSystem(TranslationWorkflow):
    name = FAKE

    def __init__(self, run_config=None, trace_config=None, run_id_factory=None):
        self.run_config, self.trace_config, self.run_id_factory = run_config, trace_config, run_id_factory

    @classmethod
    def from_run_config(cls, run_config, *, models=None, run_id_factory=None, trace_config=None, **_):
        BUILT.append(run_config)
        return cls(run_config, trace_config, run_id_factory)

    def preflight(self, request):
        if BEHAVIOUR.get(BY_DESCRIPTION[request.constraint]) == "invalid":
            raise InvalidRequest("input.ontology", "refused by the fake")

    def generate(self, request):
        case_id = BY_DESCRIPTION[request.constraint]
        CALLS.append(case_id)
        behaviour = BEHAVIOUR.get(case_id, "ready")
        if behaviour == "raise":
            raise RuntimeError("the fake broke")
        if behaviour == "interrupt":
            raise KeyboardInterrupt
        if behaviour == "hang":
            try:
                time.sleep(30)
            except Exception:  # a client swallowing every Exception must not swallow the guard
                pass
            return GenerationResult(shape=SHAPE, valid=True, status="READY", details={})
        if behaviour == "gold":
            open(GOLD).close()
        if behaviour == "failed":
            return GenerationResult(shape="", valid=False, status="FAILED", details={"system_error": None})
        if behaviour == "review":
            return GenerationResult(shape=SHAPE, valid=False, status="REVIEW_REQUIRED", artifact_valid=True,
                                    review_reasons=[{"code": "X"}], details={"contributions": [
                                        {"constraint_id": "C1", "status": "REVIEW_REQUIRED", "included": True}]})
        if behaviour == "trace":
            trace = Path(self.trace_config.run_directory)
            trace.mkdir(parents=True, exist_ok=True)
            rows = [{"record": "run", "status": "completed", "started_at": "2026-10-16T00:00:00.000Z",
                     "finished_at": "2026-10-16T00:00:02.500Z", "system_error": None},
                    {"record": "step", "action": "DECOMPOSE", "attempts": [
                        {"role": "decomposer", "status": "reply", "duration_ms": 1000.0,
                         "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}]},
                    {"record": "step", "action": "EXPAND_CONTEXT", "stage": "GROUNDING", "attempts": []},
                    {"record": "step", "action": "CORRECT", "attempts": [
                        {"role": "corrector", "status": "reply", "duration_ms": 500.0},
                        {"role": "corrector", "status": "reply", "duration_ms": 250.0,
                         "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}}]},
                    {"record": "step", "action": "HITL_DRAFT_FALLBACK", "attempts": [
                        {"role": "direct_synthesizer", "status": "reply", "duration_ms": 100.0,
                         "usage": {"input_tokens": 4, "output_tokens": 4, "total_tokens": 8}}]}]
            (trace / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return GenerationResult(shape=SHAPE, valid=True, status="READY", document_complete=True, artifact_valid=True,
                                details={"contributions": [{"constraint_id": "C1", "status": "READY",
                                                            "included": True}]})


def fake_config(directory: Path, name="fake.yaml", edit=None) -> Path:
    text = SNIPPET_CONFIG.read_text(encoding="utf-8").replace("name: full", f"name: {FAKE}", 1)
    text = edit(text) if edit else text
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def options(run_id, config, **values):
    return RunOptions(run_id=run_id, config_path=config, output_dir=TMP / "runs", models={}, **values)


def reset(**behaviour):
    BEHAVIOUR.clear()
    BEHAVIOUR.update(behaviour)
    CALLS.clear()
    BUILT.clear()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    register_system(FAKE, FakeSystem)
    config = fake_config(TMP)
    try:
        selection_checks()
        planning_checks(config)
        dry_run_checks(config)
        outcome_checks(config)
        timeout_checks(config)
        resume_checks(config)
        identity_checks(config)
        cli_checks(config)
    finally:
        unregister_system(FAKE)
        shutil.rmtree(TMP, ignore_errors=True)
    for name in ("dataset", "framework"):
        status = subprocess.run(["git", "-C", str(runner_module.env.REPOSITORY[name].path), "status", "--porcelain"],
                                capture_output=True, text=True).stdout
        check(f"the external {name} checkout is untouched", status == "")
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


def selection_checks():
    paper, every = select_ids(DATASET, "paper"), select_ids(DATASET, "all")
    holdouts = DATASET.one_shot_ids("paper")
    check(f"protocol paper: 234 ids, the 240 minus the six one-shot hold-outs {list(holdouts)}",
          len(paper) == 234 and len(every) == 240 and set(every) - set(paper) == set(holdouts)
          and holdouts == ("chemrof-74", "dbpedia-10", "dcat-20", "epo-50", "invoice-79", "snik-8"))
    check("the ids keep the dataset's order", list(paper) == [i for i in DATASET.raw_ids() if i in set(paper)])
    message = raises(SelectionError, lambda: select_ids(DATASET, "paper", case_ids=["dcat-20"]))
    check(f"a hold-out id is refused under protocol paper ({message})", message and "hold-out" in message)
    check("protocol all accepts it", select_ids(DATASET, "all", case_ids=["dcat-20"]) == ("dcat-20",))
    check("--subset narrows, in order", select_ids(DATASET, "paper", subsets=["snik"]) ==
          tuple(f"snik-{n}" for n in range(1, 8)))
    check("--limit takes the first N", select_ids(DATASET, "paper", limit=3) == paper[:3])
    check("duplicates: an id requested twice (and again through a pilot) is selected once",
          select_ids(DATASET, "paper", case_ids=["snik-7", "snik-7"], pilot="pilot-6").count("snik-7") == 1)
    for bad, kwargs in (("unknown subset", {"subsets": ["nope"]}), ("unknown id", {"case_ids": ["dcat-999"]}),
                        ("id outside the subsets", {"subsets": ["snik"], "case_ids": ["dcat-1"]})):
        check(f"{bad} -> SelectionError", raises(SelectionError, lambda: select_ids(DATASET, "paper", **kwargs)))
    pilot6, pilot18 = (select_ids(DATASET, "paper", pilot=p) for p in ("pilot-6", "pilot-18"))
    per_subset = {s: sum(1 for i in pilot18 if DATASET.subset_of(i) == s) for s in
                  ("chemrof", "dbpedia", "dcat", "epo", "invoice", "snik")}
    check(f"pilot-6: one per subset, the fixed ids ({list(pilot6)})", sorted(pilot6) == sorted(PILOTS["pilot-6"])
          and len({DATASET.subset_of(i) for i in pilot6}) == 6)
    check(f"pilot-18: three per subset ({per_subset}), no hold-out, pilot-6 included",
          set(per_subset.values()) == {3} and not set(pilot18) & set(holdouts) and set(pilot6) <= set(pilot18))


def planning_checks(config):
    reset()
    prepared = prepare_run(options("plan", config, case_ids=("dbpedia-1", "dcat-1")))
    check("prepare builds each case's system through create_system(name, run_config) (from_run_config)",
          len(BUILT) == 2 and all(c.system.name == FAKE for c in BUILT) and not CALLS)
    dbpedia, dcat = prepared.cases
    run_config = dbpedia.run_config
    check("the case RunConfig is the frozen text2shacl section: gpt-oss-120b, temperature 0, critic_cases 5000",
          {s.model for s in run_config.agent_models.values()} == {"gpt-oss-120b"}
          and {s.temperature for s in run_config.agent_models.values()} == {0.0}
          and run_config.agent_models["critic_cases"].max_new_tokens == 5000
          and run_config.agent_models["corrector"].max_new_tokens == 3000
          and run_config.system.recovery_max_retries == 5 and run_config.tracing.mode == "SUMMARY"
          and run_config.validation.generic_shacl_for_shacl
          and not run_config.validation.custom_shacl_for_shacl)
    check("the request is build_generation_request(run_config): the description, the adapted ontology, no hidden "
          "channel", dbpedia.request.constraint == DATASET.cases[[c.case_id for c in DATASET.cases].index(
              "dbpedia-1")].description and dbpedia.request.domain_context is None
          and dbpedia.request.shacl_generation_guidance is None and dict(dbpedia.request.options) == {})
    audit = dbpedia.adapted.audit.ontology
    check(f"input protocol paper: DBpedia's domain/range withheld ({len(audit.withheld_fields)} fields)",
          audit.input_protocol == "paper" and {f.field for f in audit.withheld_fields} == {"domain", "range"}
          and "rdf-schema#domain" not in dbpedia.request.ontology and "rdfs:domain" not in dbpedia.request.ontology
          and "rdf-schema#range" not in dbpedia.request.ontology and "rdfs:range" not in dbpedia.request.ontology)
    check("input protocol paper: the record's published prefixes (the official filter, the empty prefix dropped) "
          "reach the request, for rendering only", dcat.request.prefixes == dict(dcat.adapted.audit.prefixes.exposed)
          and dcat.request.prefixes.get("skos") == "http://www.w3.org/2004/02/skos/core#"
          and "" not in dcat.request.prefixes and dcat.adapted.audit.prefixes.dropped[0][0] == "")
    native = prepare_run(options("plan-native", config, case_ids=("dbpedia-1",), input_protocol="text2shacl-native"))
    check("input protocol text2shacl-native: nothing withheld, no prefixes",
          not native.cases[0].adapted.audit.ontology.withheld_fields and native.cases[0].request.prefixes == {})
    check("no reference information was opened while planning", barrier.refused_opens() == ())


def dry_run_checks(config):
    reset()
    first = execute_run(prepare_run(options("dry-1", config, dry_run=True)))
    second = execute_run(prepare_run(options("dry-2", config, dry_run=True)))
    a, b = (TMP / "runs" / r / "dry_run.json" for r in ("dry-1", "dry-2"))
    check("dry run: no generate call", not CALLS and first.status == second.status == "dry_run")
    check("dry run: deterministic — two dry runs write identical plans", a.read_bytes() == b.read_bytes())
    plan = json.loads(a.read_text())
    check("dry run: the plan has 234 cases, no timestamp, no run id",
          len(plan["cases"]) == 234 and "dry-1" not in a.read_text() and "started_at" not in plan)
    manifest = json.loads((TMP / "runs" / "dry-1" / "manifest.json").read_text())
    check("manifest: one-shot zero-shot, hold-outs not exposed",
          manifest["one_shot"] == {"mode": "zero-shot", "one_shot_holdout": True,
                                   "one_shot_exposed_to_translator": False,
                                   "hidden_channels": {"domain_context": None, "shacl_generation_guidance": None}})
    check("manifest: 240 raw ids, 6 hold-outs, 234 evaluated, the selection",
          manifest["ids"]["counts"] == {"raw": 240, "one_shot_holdouts": 6, "evaluation": 234, "selected": 234})
    check("manifest: config path, bytes, sha256 and normalized form",
          {"path", "file_bytes", "file_sha256", "normalized_sha256", "normalized"} <= set(manifest["config"]))
    probe = manifest["environment"]["probe"]
    check("manifest: Text2SHACL git state, repositories, java, vampire, shacl2fol, rdf-graph-gen, python",
          {"git_head", "dirty", "tracked_diff_sha256", "untracked_sha256"} <= set(manifest["environment"]["text2shacl"])
          and set(probe["repositories"]) == {"dataset", "framework", "llm-eval", "shacl2fol"}
          and {"java", "vampire", "shacl2fol", "rdf_graph_gen", "python"} <= set(probe))
    check("manifest: seeds and metric provenance", manifest["seeds"]["aser"]["seed"] == 20261016
          and manifest["metric_provenance"] == METRICS and manifest["metric_provenance"]["ler"]["provenance"]
          == "PAPER_SPEC_RECONSTRUCTION")
    leftovers = [p.name for p in (TMP / "runs" / "dry-1").rglob("*") if p.name.endswith((".tmp", ".partial"))]
    inputs = [json.loads(p.read_text()) for p in (TMP / "runs" / "dry-1" / "cases").rglob("*.json")]
    check("atomic writes: no temporary file is left", not leftovers)
    check("no gold-derived metadata before evaluation: no record label in any request or audit, no target set "
          "from it", all("label" not in record and record.get("target") is None for record in inputs
                         if "constraint" in record) and all("label" not in record for record in inputs))
    check("dry run cannot be resumed", raises(ValueError, lambda: options("dry-1", config, dry_run=True,
                                                                         resume=True)))


def timeout_checks(config):
    reset(**{"chemrof-1": "hang"})
    start = time.monotonic()
    summary = execute_run(prepare_run(options("timeout", config, case_ids=("chemrof-1", "chemrof-2"),
                                              case_timeout_seconds=0.5)))
    results = {r["id"]: r for r in jsonl(TMP / "runs" / "timeout" / "results.jsonl")}
    manifest = json.loads((TMP / "runs" / "timeout" / "manifest.json").read_text())
    check("case timeout: a hanging case is stopped (BaseException, not swallowed), FAILED with CaseTimeout, "
          "the run goes on", results["chemrof-1"]["status"] == "FAILED"
          and results["chemrof-1"]["error"]["type"] == "CaseTimeout" and results["chemrof-2"]["status"] == "READY"
          and summary.status == "completed" and time.monotonic() - start < 20
          and manifest["harness"]["case_timeout_seconds"] == 0.5)
    check("case timeout: the alarm is disarmed after the case", signal.getitimer(signal.ITIMER_REAL)[0] == 0.0)
    raises(ValueError, lambda: options("bad", config, case_timeout_seconds=0))


def outcome_checks(config):
    reset(**{"chemrof-1": "failed", "chemrof-2": "raise", "chemrof-3": "review", "chemrof-4": "gold",
             "chemrof-5": "trace", "chemrof-6": "invalid"})
    summary = execute_run(prepare_run(options("outcomes", config, case_ids=tuple(f"chemrof-{n}"
                                                                                for n in range(1, 8)))))
    directory = TMP / "runs" / "outcomes"
    predictions = {p["id"]: p["output_shacl"] for p in jsonl(directory / "predictions.jsonl")}
    results = {r["id"]: r for r in jsonl(directory / "results.jsonl")}
    check("predictions.jsonl has exactly {id, output_shacl}, each id once, in order",
          [list(p) for p in jsonl(directory / "predictions.jsonl")] == [["id", "output_shacl"]] * 7
          and list(predictions) == [f"chemrof-{n}" for n in range(1, 8)])
    check("FAILED result -> output_shacl null (never \"\")", predictions["chemrof-1"] is None
          and results["chemrof-1"]["status"] == "FAILED")
    check("generate raised -> FAILED, null, the error recorded, the run goes on",
          predictions["chemrof-2"] is None and results["chemrof-2"]["error"]["type"] == "RuntimeError"
          and summary.status == "completed")
    check("REVIEW_REQUIRED -> the shape is kept, review fields recorded",
          predictions["chemrof-3"] == SHAPE and results["chemrof-3"]["review_required"]
          and results["chemrof-3"]["review_reasons"] == [{"code": "X"}]
          and results["chemrof-3"]["contributions"][0]["status"] == "REVIEW_REQUIRED")
    manifest = json.loads((directory / "manifest.json").read_text())
    check("the gold barrier refuses a system opening a reference shape: FAILED with GoldAccessError, null, "
          "recorded in the manifest", predictions["chemrof-4"] is None
          and results["chemrof-4"]["error"]["type"] == "GoldAccessError"
          and any(p.endswith("dcat-1.ttl") for p in manifest["gold_barrier"]["refused_opens"]))
    telemetry = results["chemrof-5"]["telemetry"]
    check(f"telemetry from the case trace: calls (the HITL fallback's included), context rounds, wall time "
          f"({telemetry.get('model_calls')} calls)", telemetry["available"] and telemetry["model_calls"] == 4
          and telemetry["hitl_fallback_calls"] == 1 and telemetry["corrector_calls"] == 2
          and telemetry["context_rounds"] == 1 and telemetry["wall_seconds"] == 2.5)
    check("telemetry: a call without reported usage makes the token totals null, never an invented number "
          "(the reported part kept apart)", telemetry["total_tokens"] is None
          and telemetry["tokens_reported"]["total_tokens"] == 26 and telemetry["attempts_without_usage"] == 1
          and telemetry["by_role"]["decomposer"]["total_tokens"] == 15
          and telemetry["by_role"]["corrector"]["total_tokens"] is None)
    check("a preflight refusal -> FAILED without a generate call", "chemrof-6" not in CALLS
          and results["chemrof-6"]["error"]["type"] == "InvalidRequest" and predictions["chemrof-6"] is None)
    check("READY -> the shape and its sha256", predictions["chemrof-7"] == SHAPE
          and results["chemrof-7"]["valid"] and results["chemrof-7"]["output_shacl_sha256"]
          == runner_module._sha256(SHAPE))
    check("results carry Text2SHACL's own fields", {"status", "valid", "review_required", "artifact_valid",
                                               "document_complete", "review_reasons", "contributions",
                                               "system_error", "error", "duration_seconds", "telemetry",
                                               "request_sha256", "system_label"} <= set(results["chemrof-7"]))
    case = directory / "cases" / "chemrof-7"
    names = {p.name for p in case.iterdir()}
    # The fake generation has no call log: trace/model_calls.jsonl is covered by tests/integration/persistence/test_run_records.py.
    # The fake generation records no understanding or generation state: those two phase records do not apply.
    check("per case (standard level from tracing SUMMARY): request, configuration, manifest, the applicable "
          "phase record (composition), shapes.ttl and result; no details.json, prediction.json, audit.json or ontology copy",
          {"details", "shapes.ttl", "result.json"} <= names
          and {p.name for p in (case / "details").iterdir()}
          == {"request.json", "config.json", "manifest.json", "composition.json"}
          and not names & {"details.json", "prediction.json", "audit.json", "ontology.ttl"}
          and not (directory / "cases" / "chemrof-1" / "shapes.ttl").exists())
    request = json.loads((case / "details" / "request.json").read_text())
    ontology = directory / request["ontology"]["ref"]
    check("the case's request references the run's single ontology copy by path and SHA-256",
          ontology.is_file() and ontology.parent == directory / "ontologies"
          and hashlib.sha256(ontology.read_bytes()).hexdigest() == request["ontology"]["sha256"]
          and request["adaptation_audit"]["ontology_sha256"] == request["ontology"]["sha256"])
    result_record = json.loads((case / "result.json").read_text())
    check("result.json records its persistence format and level, and the shape by hash",
          result_record["scope"] == "single" and "format" not in result_record and "level" not in result_record
          and result_record["shape"]["sha256"] == runner_module._sha256(SHAPE))
    check("the manifest records the cases' level, and no private record format",
          manifest["persistence"] == {"level": "standard"})
    check(f"counts by status in the manifest ({manifest['counts']})", manifest["status"] == "completed"
          and manifest["counts"]["READY"] == 2 and manifest["counts"]["FAILED"] == 4
          and manifest["counts"]["REVIEW_REQUIRED"] == 1)
    # A tampered case is caught when compacting.
    (case / "shapes.ttl").write_text(SHAPE + "#")
    check("compact refuses a shapes.ttl that disagrees with its result",
          raises(RunError, lambda: compact(directory, [f"chemrof-{n}" for n in range(1, 8)])))


def resume_checks(config):
    ids = tuple(f"snik-{n}" for n in range(1, 6))
    reset(**{"snik-3": "interrupt"})
    try:
        execute_run(prepare_run(options("resume", config, case_ids=ids)))
        interrupted = False
    except KeyboardInterrupt:
        interrupted = True
    directory = TMP / "runs" / "resume"
    manifest = json.loads((directory / "manifest.json").read_text())
    check("an interruption is recorded with its case; no compacted file is written",
          interrupted and manifest["status"] == "interrupted" and manifest["interruption"]["case_id"] == "snik-3"
          and not (directory / "predictions.jsonl").exists())
    message = raises(RunDirectoryError, lambda: prepare_run(options("resume", config, case_ids=ids)))
    check(f"a non-empty run directory is refused without --resume ({message})", message)
    reset()
    summary = execute_run(prepare_run(options("resume", config, case_ids=ids, resume=True)))
    check(f"--resume runs only the incomplete cases ({CALLS})", CALLS == ["snik-3", "snik-4", "snik-5"]
          and summary.resumed_complete == 2 and summary.status == "completed")
    check("the incomplete case's directory is kept under abandoned/", (resolve_run(directory).state_dir / "abandoned" / "snik-3-1").is_dir() and not (directory / "abandoned").exists())
    predictions = jsonl(directory / "predictions.jsonl")
    check("after resume: each id exactly once, in order", [p["id"] for p in predictions] == list(ids))
    manifest = json.loads((directory / "manifest.json").read_text())
    check("the manifest records the resume", manifest["status"] == "completed" and len(manifest["resumed"]) == 1
          and manifest["resumed"][0]["already_complete"] == 2 and "abandoned" not in manifest["resumed"][0]
          and json.loads((resolve_run(directory).state_dir / "abandoned_references.json").read_text())["abandoned"] == ["snik-3"])


def identity_checks(config):
    ids = ("snik-1", "snik-2")
    reset()
    execute_run(prepare_run(options("identity", config, case_ids=ids)))
    other = fake_config(TMP, "other.yaml", lambda t: t.replace("seed: 20261016", "seed: 1"))
    for label, opts in (("another configuration", options("identity", other, case_ids=ids, resume=True)),
                        ("another protocol", options("identity", config, case_ids=ids, resume=True, protocol="all")),
                        ("another input protocol", options("identity", config, case_ids=ids, resume=True,
                                                           input_protocol="text2shacl-native")),
                        ("another selection", options("identity", config, case_ids=("snik-1",), resume=True))):
        message = raises(RunDirectoryError, lambda: prepare_run(opts))
        check(f"--resume refuses {label} ({message})", message and "differs" in message)
    comment = fake_config(TMP, "comment.yaml", lambda t: "# another comment\n" + t)
    message = raises(RunDirectoryError, lambda: prepare_run(options("identity", comment, case_ids=ids,
                                                                    resume=True)))
    check("--resume refuses a configuration whose bytes differ, even with the same normalized form",
          message and "config" in message)
    reset()
    summary = execute_run(prepare_run(options("identity", config, case_ids=ids, resume=True)))
    check("--resume with the same identity and nothing left: no call, completed", not CALLS
          and summary.status == "completed")


def cli_checks(config):
    code = runner_main(["--run-id", "cli-dry", "--config", str(config), "--output-dir", str(TMP / "runs"),
                        "--dry-run", "--pilot", "pilot-6"])
    check("CLI --dry-run --pilot pilot-6: exit 0, six cases planned", code == 0 and len(json.loads(
        (TMP / "runs" / "cli-dry" / "dry_run.json").read_text())["cases"]) == 6)
    code = runner_main(["--run-id", "cli-bad", "--config", str(config), "--output-dir", str(TMP / "runs"),
                        "--dry-run", "--case-id", "snik-8"])
    check("CLI: a hold-out under protocol paper -> exit 2, nothing written", code == 2
          and not (TMP / "runs" / "cli-bad").exists())


if __name__ == "__main__":
    sys.exit(main())
