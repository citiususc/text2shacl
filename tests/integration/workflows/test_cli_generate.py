"""``text2shacl generate``: a run configuration in, a reproducible run directory out.

Every model is scripted (the system suite's kits); no network, no real model.

    python tests/integration/workflows/test_cli_generate.py
"""
from tests.support.private_run import private_run

import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

import yaml  # noqa: E402

import text2shacl.cli as cli  # noqa: E402
import text2shacl.inference.models as inference_models  # noqa: E402
from text2shacl.config import AGENT_ROLES, RunConfigError, load_run_config  # noqa: E402
from text2shacl.runtime.runs import EXIT_CONFIGURATION, EXIT_INVALID, EXIT_VALID, execute_run  # noqa: E402
from text2shacl.runtime.persistence.records import load_case_details  # noqa: E402
from tests.support.workflow import CORE, ONTOLOGY, Run  # noqa: E402

CHECKS = []
TMP = tempfile.mkdtemp(prefix="text2shacl-generate-")
CREDENTIALS = ("DATABRICKS_BASE_URL", "DATABRICKS_TOKEN")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def config_file(name, **blocks):
    document = {"input": {"constraint": CORE["text"], "ontology": ONTOLOGY},
                "inference": {"backend": "databricks", "model": "gpt-oss-120b"}}
    for key, value in blocks.items():
        document[key] = {**document.get(key, {}), **value}
    path = os.path.join(TMP, "configs", f"{name}.yaml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle)
    return path


def scripted(*kits, grounder=None):
    return Run(*(kits or (CORE,)), grounder=grounder).models


def run(name, models=None, **blocks):
    config = load_run_config(config_file(name, **blocks), overrides={"output.run_id": name})
    return execute_run(config, models=models if models is not None else scripted(), cwd=TMP)


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


SHAPE = "@prefix sh: <http://www.w3.org/ns/shacl#> . <urn:s> a sh:NodeShape ; sh:targetClass <urn:C> .\n"


def refused(name, **blocks):
    """(the configuration error's path, whether a run directory exists, whether a model was called)."""
    models = scripted()
    path = None
    try:
        config = load_run_config(config_file(name, **blocks), overrides={"output.run_id": name})
        execute_run(config, models=models, cwd=TMP)
    except RunConfigError as exc:
        path = exc.path
    return path, os.path.exists(os.path.join(TMP, "runs", name)), any(m.calls for m in models.values())


def preflight_failures():
    """Exit 2 semantics: everything checkable before the generation starts fails before the run directory is
    created and before any model is called."""
    os.makedirs(os.path.join(TMP, "configs"), exist_ok=True)
    for name, content in (("bad.ttl", "this is not turtle ."), ("empty.ttl", "@prefix ex: <urn:ex#> ."),
                          ("shapes.ttl", SHAPE)):
        with open(os.path.join(TMP, "configs", name), "w", encoding="utf-8") as handle:
            handle.write(content)
    lib = "http://example.org/lib#"
    cases = (
        ("ontology-malformed", {"input": {"ontology": "ex:Book a"}}, "input.ontology"),
        ("target-absent", {"target": {"iri": lib + "Novel", "type": "class"}}, "target.iri"),
        ("target-property-as-class", {"target": {"iri": lib + "author", "type": "class"}}, "target.iri"),
        ("objects-of-datatype", {"target": {"iri": lib + "pages", "type": "objects_of"}}, "target.iri"),
        ("subjects-of-class", {"target": {"iri": lib + "Book", "type": "subjects_of"}}, "target.iri"),
        ("node-absent", {"target": {"iri": lib + "b99", "type": "node"}}, "target.iri"),
        ("property-absent", {"target": {"property": {"iri": lib + "editor"}}}, "target.property.iri"),
        ("property-wrong-type", {"target": {"property": {"iri": lib + "pages", "type": "object_property"}}},
         "target.property.type"),
        ("profile-missing", {"validation": {"custom_shacl_for_shacl": ["nope.ttl"]}},
         "validation.custom_shacl_for_shacl[0]"),
        ("profile-malformed", {"validation": {"custom_shacl_for_shacl": ["bad.ttl"]}},
         "validation.custom_shacl_for_shacl[0]"),
        ("profile-no-shape", {"validation": {"custom_shacl_for_shacl": ["empty.ttl"]}},
         "validation.custom_shacl_for_shacl[0]"),
        # The baseline/merge mechanism is retired: its section is an unknown key of generation (strict loader).
        ("baseline-retired", {"generation": {"baseline": {"enabled": True, "file": "bad.ttl"}}}, "generation"),
        ("backend-invalid", {"inference": {"backend": "openai"}}, "inference.backend"),
        ("capture-without-full", {"tracing": {"capture_model_io": True}}, "tracing.capture_model_io"),
    )
    for name, blocks, field in cases:
        path, created, called = refused(name, **blocks)
        check(f"preflight failure ({name}): RunConfigError at {field}, no run directory, no model called",
              path == field and not created and not called)
    config = load_run_config(config_file("hf-missing", inference={"backend": "hugging_face",
                                                                  "model": "example-org/not-downloaded"}),
                             overrides={"output.run_id": "hf-missing"})
    try:
        execute_run(config, cwd=TMP)
        path = None
    except RunConfigError as exc:
        path = exc.path
    check("a Hugging Face model not available locally: RunConfigError (inference.agents.<role>), no run directory, "
          "never downloaded",
          path is not None and path.startswith("inference.agents.")
          and not os.path.exists(os.path.join(TMP, "runs", "hf-missing")))


def main():
    # Empty, not absent: an empty credential counts as missing, and `text2shacl generate` loads a .env without ever
    # overriding a variable already set — so a developer's own .env (real credentials, a deployment profile)
    # can never reach these checks.
    saved = {key: os.environ.get(key) for key in (*CREDENTIALS, "TEXT2SHACL_DEPLOYMENT_PROFILE")}
    os.environ.update({key: "" for key in saved})
    try:
        checks()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(TMP, ignore_errors=True)
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def checks():
    # -- a valid run --------------------------------------------------------------------------------------------
    outcome = run("valid-summary")
    directory = outcome.run_directory
    files = sorted(os.path.relpath(os.path.join(root, f), directory) for root, _, fs in os.walk(directory) for f in fs)
    check("a valid run: exit 0 and the run directory runs/<run_id>/ under the working directory",
          outcome.exit_code == EXIT_VALID and outcome.valid and directory == os.path.join(TMP, "runs", "valid-summary"))
    directory = private_run(directory)
    files = sorted(os.path.relpath(os.path.join(root, f), directory) for root, _, fs in os.walk(directory) for f in fs)
    check(f"the private run directory's files: {files}",
          {"resolved_config.json", "request.json", "result.json", "shapes.ttl", "manifest.json",
           os.path.join("trace", "events.jsonl"), os.path.join("trace", "graph.json")} <= set(files)
          and os.path.join("trace", "model_io.jsonl") not in files)
    shape = open(os.path.join(directory, "shapes.ttl"), encoding="utf-8").read()
    check("shapes.ttl is the system's document", shape == outcome.result.shape and "sh:NodeShape" in shape)
    resolved = read_json(os.path.join(directory, "resolved_config.json"))
    # The shapes' namespace is never derived from the ontology: Text2SHACL's own default, recorded as such.
    check("resolved_config: effective values, their sources and the derived values (with how)",
          resolved["run_id"] == "valid-summary" and resolved["inference"]["agents"]["grounder"]["model"]
          == "gpt-oss-120b" and resolved["sources"]["output.run_id"] == "cli"
          and resolved["derived"]["shape_namespace"] == {"value": "urn:text2shacl:generated-shapes:",
                                                         "derivation": "default"}
          and resolved["derived"]["shape_prefix"] == {"value": "shape", "derivation": "default"})
    request = read_json(os.path.join(directory, "request.json"))
    check("request.json: the semantic request, the ontology by reference and hash (not its content)",
          request["constraint"] == CORE["text"] and request["ontology"]["format"] == "turtle"
          and request["ontology"]["sha256"] == hashlib.sha256(ONTOLOGY.encode()).hexdigest()
          and ONTOLOGY not in json.dumps(request))
    result = read_json(os.path.join(directory, "result.json"))
    details = load_case_details(directory)
    check("result.json: valid, the system's verdict, the profile validation (generic SHACL-for-SHACL) and details "
          "(rebuilt from the run's records)",
          result["valid"] and result["generated_valid"] and result["final_valid"]
          and [p["profile_id"] for p in result["validation_profiles"]] == ["generic:shacl-shacl.ttl"]
          and details["document_profile_validation"]["status"] == "PASS"
          and not {"baseline_enabled", "merge_enabled", "merge_strategy"} & set(result)
          and details["document_complete"])
    manifest = read_json(os.path.join(directory, "manifest.json"))
    outputs = {item["path"]: item["sha256"] for item in manifest["outputs"]}
    check("manifest.json: the SHA-256 of every output file (verified) and of the run configuration",
          set(outputs) == set(files) - {"manifest.json"}
          and all(outputs[path] == sha(os.path.join(directory, path)) for path in outputs)
          and manifest["inputs"][0]["role"] == "run_config" and manifest["status"] == "valid")
    events = jsonl(os.path.join(directory, "trace", "events.jsonl"))
    check("trace/events.jsonl: a run record, one record per step, the end record; SUMMARY keeps no step content",
          events[0]["record"] == "run" and events[-1]["record"] == "end"
          and events[-1]["steps"] == sum(e["record"] == "step" for e in events)
          and all("input" not in e for e in events if e["record"] == "step")
          and events[0]["run_id"] == "valid-summary")
    secrets = json.dumps([resolved, request, result, manifest])
    check("no secret in any run file", "fake-token" not in secrets and "Bearer" not in secrets)

    # -- tracing modes ------------------------------------------------------------------------------------------
    outcome = run("full-io", tracing={"mode": "FULL", "capture_model_io": True})
    trace = os.path.join(private_run(outcome.run_directory), "trace")
    calls = jsonl(os.path.join(trace, "model_io.jsonl"))
    steps = [e for e in jsonl(os.path.join(trace, "events.jsonl")) if e["record"] == "step"]
    refs = [a["model_io_ref"] for s in steps for a in s["attempts"] if "model_io_ref" in a]
    check(f"FULL + capture_model_io: trace/model_io.jsonl, one line per model call ({len(calls)}), referenced from "
          f"the steps",
          len(calls) == 6 and refs == [f"model_io.jsonl#{n}" for n in range(1, 7)]
          and all("messages" in c and "response" in c for c in calls) and all("input" in s for s in steps))
    outcome = run("off", tracing={"mode": "OFF"})
    check("tracing OFF: no trace directory at all, the run files still written",
          not os.path.exists(os.path.join(outcome.run_directory, "trace"))
          and os.path.isfile(os.path.join(private_run(outcome.run_directory), "manifest.json")))

    # -- invalid runs: complete-only -----------------------------------------------------------------------------
    bad = {"status": "NOT_A_STATUS"}
    outcome = run("invalid", models=scripted(grounder=[bad, bad]))
    # an unusable grounding no longer leaves no document: R4 gives a real Shape to review.
    check("an unusable grounding: exit 1, valid false, a real document to review, result.json says why",
          outcome.exit_code == EXIT_INVALID and not outcome.valid and outcome.status == "REVIEW_REQUIRED"
          and "sh:path" in open(os.path.join(private_run(outcome.run_directory), "shapes.ttl")).read()
          and load_case_details(outcome.run_directory)["operational_failures"])
    profile = os.path.join(TMP, "configs", "rules", "labels.ttl")
    os.makedirs(os.path.dirname(profile), exist_ok=True)
    with open(profile, "w") as handle:
        handle.write("@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
                     "<urn:rules#Labelled> a sh:NodeShape ; sh:targetClass sh:NodeShape ;\n"
                     "  sh:property [ sh:path rdfs:label ; sh:minCount 1 ] .\n")
    outcome = run("profile", validation={"custom_shacl_for_shacl": ["rules/labels.ttl"]},
                  system={"recovery": {"max_retries": 0}})
    result = read_json(os.path.join(private_run(outcome.run_directory), "result.json"))
    details = load_case_details(outcome.run_directory)
    # The only constraint is GROUNDED and its compiled route ran: its failure is final on that route, and no
    # HITL draft (R3/R4) is read from the words in its place, so there is no document to review: FAILED.
    check("a custom SHACL-for-SHACL profile (path relative to the YAML) the compiled artifact violates, no recovery "
          "budget: part of the generation, the constraint fails it, the run is not valid (exit 1); its GROUNDED "
          "structured route's failure is final — no draft in its place, FAILED with the profile violation recorded",
          outcome.exit_code == EXIT_INVALID and outcome.status == "FAILED"
          and result["status"] == "FAILED" and result["constraints"][0]["status"] == "FAILED"
          and not details.get("hitl_drafts")
          and [p["profile_id"] for p in result["validation_profiles"]] == ["generic:shacl-shacl.ttl",
                                                                          "custom[0]:labels.ttl"]
          and details["failures"][0]["constraint_id"] == "C1"
          and details["integration_report"]["entries"][0]["validation_status"] == "INVALID")
    outcome = run("no-profiles", validation={"generic_shacl_for_shacl": False})
    result = read_json(os.path.join(private_run(outcome.run_directory), "result.json"))
    details = load_case_details(outcome.run_directory)
    check("generic_shacl_for_shacl false and no custom profile: no profile at all (the internal invariants still "
          "run: the final validation)",
          outcome.valid and result["validation_profiles"] == []
          and details["document_profile_validation"] is None
          and details["final_validation"]["status"] == "VALID")

    # -- a configured target ----------------------------------------------------------------------------------
    outcome = run("target-class", target={"iri": "http://example.org/lib#Book", "type": "class",
                                          "property": {"iri": "http://example.org/lib#author"}})
    request = read_json(os.path.join(private_run(outcome.run_directory), "request.json"))
    resolved = read_json(os.path.join(private_run(outcome.run_directory), "resolved_config.json"))
    check("a configured class target and property: valid; request.json carries them, resolved_config the derived "
          "property type and no warning",
          outcome.exit_code == EXIT_VALID and request["target"] == {
              "iri": "http://example.org/lib#Book", "kind": "CLASS", "property_iri": "http://example.org/lib#author",
              "property_type": None}
          and resolved["derived"]["target_property_type"] == {"value": "object_property", "derivation": "derived"}
          and resolved["warnings"] == [] and resolved["target"]["kind"] == "CLASS")
    preflight_failures()

    # -- configuration errors: nothing written, no model called --------------------------------------------------
    taken = os.path.join(TMP, "runs", "taken")
    os.makedirs(taken)
    open(os.path.join(taken, "keep.txt"), "w").close()
    models = scripted()
    try:
        run("taken", models=models)
        error = None
    except RunConfigError as exc:
        error = exc.path
    check("an existing, non-empty run directory: invalid configuration, nothing overwritten, no model called",
          error == "output.run_id" and os.listdir(taken) == ["keep.txt"]
          and not any(m.calls for m in models.values()))
    path = config_file("no-credentials")
    code = None
    try:
        cli.main(["generate", "--config", path, "--run-id", "no-credentials"])
    except SystemExit as exc:
        code = exc.code
    check("text2shacl generate without Databricks credentials: exit 2 before any model call, nothing written",
          code == EXIT_CONFIGURATION and not os.path.exists(os.path.join(os.getcwd(), "runs", "no-credentials")))
    code = None
    try:
        cli.main(["generate", "--config", os.path.join(TMP, "missing.yaml")])
    except SystemExit as exc:
        code = exc.code
    check("text2shacl generate with a missing configuration file: exit 2", code == EXIT_CONFIGURATION)

    # -- environment precedence --------------------------------------------------------------------------------
    work = os.path.join(TMP, "work")
    os.makedirs(work)
    # Virtual files exercise precedence without opening any.env file (safety contract).
    from io import StringIO
    from pathlib import Path
    from unittest.mock import patch
    from dotenv import dotenv_values
    env_file = os.path.join(TMP, "credentials.env")
    virtual = {os.path.realpath(os.path.join(work, ".env")): "TEXT2SHACL_T_B=standard\nTEXT2SHACL_T_C=standard\n",
               os.path.realpath(env_file): "TEXT2SHACL_T_A=file\nTEXT2SHACL_T_B=file\n"}
    def virtual_load(dotenv_path, override):
        assert override is False
        for key, value in dotenv_values(stream=StringIO(virtual[str(dotenv_path)])).items():
            os.environ.setdefault(key, value)
        return True
    os.environ["TEXT2SHACL_T_A"] = "process"
    cwd = os.getcwd()
    os.chdir(work)
    try:
        with patch.object(Path, 'is_file', lambda path: str(path) in virtual), \
                patch.object(cli, 'load_dotenv', virtual_load):
            loaded = cli.load_run_environment(env_file)
    finally:
        os.chdir(cwd)
    values = {key: os.environ.pop(key, None) for key in ("TEXT2SHACL_T_A", "TEXT2SHACL_T_B", "TEXT2SHACL_T_C")}
    check("environment precedence: process > --env-file > .env; no file overrides what is already set",
          values == {"TEXT2SHACL_T_A": "process", "TEXT2SHACL_T_B": "file", "TEXT2SHACL_T_C": "standard"}
          and [str(p) for p in loaded] == [os.path.realpath(env_file), os.path.realpath(os.path.join(work, ".env"))])

    # -- TEXT2SHACL_DEPLOYMENT_PROFILE never restricts text2shacl generate -------------------------------------------------
    os.environ["TEXT2SHACL_DEPLOYMENT_PROFILE"] = "public"
    built, models = [], scripted()
    original_build, original_check = inference_models.build_chat_model, inference_models.check_model_available
    inference_models.check_model_available = lambda backend, model: None
    inference_models.build_chat_model = lambda **kwargs: built.append(kwargs) or models[kwargs["role"]]
    try:
        config = load_run_config(config_file("hf-public", inference={"backend": "hugging_face",
                                                                     "model": "openai/gpt-oss-20b"}),
                                 overrides={"output.run_id": "hf-public"})
        outcome = execute_run(config, cwd=TMP)
    finally:
        inference_models.build_chat_model, inference_models.check_model_available = original_build, original_check
    check("TEXT2SHACL_DEPLOYMENT_PROFILE=public: an explicit hugging_face run is built and runs (the deployment policy "
          "belongs to the API/UI); every role built with backend hugging_face",
          outcome.valid and {k["backend"] for k in built} == {"hugging_face"}
          # the Document Composer's on-demand role is built at the document's composition
          and sorted(k["role"] for k in built) == sorted([*AGENT_ROLES, "document_composer"])
          and os.environ["TEXT2SHACL_DEPLOYMENT_PROFILE"] == "public")
    # (frontend/ retired): the frontend helper, the old split marker, is gone; the whole CLI module is checked.
    check("text2shacl generate never writes TEXT2SHACL_DEPLOYMENT_PROFILE",
          "TEXT2SHACL_DEPLOYMENT_PROFILE" not in open(cli.__file__).read())


if __name__ == "__main__":
    main()
