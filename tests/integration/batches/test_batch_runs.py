"""Batch runs (``input.batch: true``) through ``text2shacl generate --config``: the JSONL, independent and combined.

Every model is scripted (the system suite's kits), shared by the batch's items in JSONL order; no network, no
real model.

    python tests/integration/batches/test_batch_runs.py
"""
from tests.support.private_run import private_run
from tests.support.paths import ROOT as TEST_ROOT

import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import yaml  # noqa: E402
from rdflib import Graph, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from rdflib.namespace import SH  # noqa: E402

import text2shacl.cli as cli  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.config import RunConfigError, load_run_config  # noqa: E402
from text2shacl.runtime.runs import EXIT_CONFIGURATION, EXIT_INVALID, EXIT_VALID, execute_run  # noqa: E402
from text2shacl.runtime.persistence.records import load_case_details  # noqa: E402
from tests.support.composer_models import PlanComposer  # noqa: E402
from tests.support.workflow import (  # noqa: E402
    BOOK,
    CLASS,
    CORE,
    DATATYPE,
    ONTOLOGY,
    AGE_IRIS,
    DIRECT,
    EXISTS_QUERY,
    SELECTOR_ROLE,
    KitLinker,
    KitMentions,
    Run,
    ScriptedModel,
    SelectorModel,
    cases,
    correction,
    direct,
    grounded,
    review,
    step,
)

CHECKS = []
TMP = tempfile.mkdtemp(prefix="text2shacl-batch-")
CREDENTIALS = ("DATABRICKS_BASE_URL", "DATABRICKS_TOKEN")
EX = "http://example.org/lib#"
BAD = {"status": "NOT_A_STATUS"}
# A second valid Core constraint on the same target (ex:Book), another path (ex:pages).
PAGES = {"text": "Every Book must have pages.",
         "links": (("Book", "CLASS", BOOK, CLASS), ("pages", "PROPERTY", EX + "pages", DATATYPE)),
         "ground": grounded(lambda m: {"kind": "CARDINALITY", "path": [step(m, "pages")], "min_count": 1})}
SHAPES = ("@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <http://example.org/lib#> .\n"
          "@prefix b: <urn:base#> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n")


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)
    return path


def read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def read_json(path):
    return json.loads(read(path))


def jsonl(path):
    return [json.loads(line) for line in read(path).splitlines() if line.strip()]


def batch_config(name, mode, lines, *, files=None, **blocks):
    """runs-dir/<name>/run.yaml, its JSONL at batch/items.jsonl (``lines``: dicts, or raw strings), and ``files``
    (relative to the configuration's directory). The shared ontology is inline unless ``input`` says otherwise."""
    base = os.path.join(TMP, "cases", name)
    for relative, content in (files or {}).items():
        write(os.path.join(base, relative), content)
    write(os.path.join(base, "batch", "items.jsonl"),
          "\n".join(line if isinstance(line, str) else json.dumps(line) for line in lines) + "\n")
    document = {"input": {"batch": True, "batch_mode": mode, "constraints_file": "batch/items.jsonl",
                          "ontology": ONTOLOGY},
                "inference": {"backend": "databricks", "model": "gpt-oss-120b"}}
    for key, value in blocks.items():
        document[key] = {**document.get(key, {}), **value}
    return write(os.path.join(base, "run.yaml"), yaml.safe_dump(document))


def load(name, mode, lines, **kwargs):
    return load_run_config(batch_config(name, mode, lines, **kwargs), overrides={"output.run_id": name})


def refused(name, mode, lines, **kwargs):
    """The RunConfigError's path (None when it loads)."""
    try:
        load(name, mode, lines, **kwargs)
    except RunConfigError as exc:
        return exc.path
    return None


def models_for(*items):
    """The models of a batch, scripted item by item in JSONL order: each item a tuple of kits (its AtomicConstraints),
    "fail" (a Decomposer answering nonsense twice: a genuine stop, nothing detected, since the way an item ends
    with no SHACL), "unusable" (a grounder answering nonsense twice: its Shape comes from a fallback) or None (an item
    that never starts: no reply)."""
    models = {role: ScriptedModel() for role in (*system_module.MODEL_ROLES, system_module.HITL_DRAFT_ROLE)}
    models[SELECTOR_ROLE], links = SelectorModel(), {}
    for kits in items:
        if kits is None:
            continue
        run = Run(CORE, grounder=[BAD, BAD]) if kits == "unusable" else Run(CORE, grounder=[]) if kits == "fail" else Run(*kits)
        if kits == "fail":
            run.models["decomposer"].replies[:] = ["not json", "not json"]
        links.update(run.linker.links)
        for role, model in run.models.items():
            models[role].replies += model.replies
    models["ontology_mention_extractor"], models["ontology_linker"] = KitMentions(links), KitLinker(links)
    # the Document Composer's model, scripted as a model following the default guidance
    # would answer (tests/support/composer_models.py); the batch composes its one shapes.ttl with it.
    models["document_composer"] = PlanComposer()
    return models


def execute(name, mode, lines, items, **kwargs):
    config = load(name, mode, lines, **kwargs)
    models = models_for(*items)
    outcome = execute_run(config, models=models, cwd=TMP)
    return outcome, models


def item(outcome, item_id):
    return next(i for i in outcome.items if i.id == item_id)


def composed_of(document, internal, iri_map):
    from tests.integration.workflows.test_hitl_result import composed_of as composed
    return composed(document, internal, iri_map)


def turtle(path):
    text = read(path)
    return Graph().parse(data=text, format="turtle") if text.strip() else Graph()


def paths(graph):
    return {p for p in graph.objects(None, SH.path) if isinstance(p, URIRef)}


def unused(models):
    return {role: len(m.replies) for role, m in models.items() if m.replies}


def main():
    # Empty, not absent: an empty credential counts as missing, and `text2shacl generate` loads a .env without ever
    # overriding a variable already set — so a developer's own .env (real credentials, a deployment profile)
    # can never reach these checks.
    saved = {key: os.environ.get(key) for key in (*CREDENTIALS, "TEXT2SHACL_DEPLOYMENT_PROFILE")}
    os.environ.update({key: "" for key in saved})
    try:
        configuration()
        templates()
        independent()
        combined()
        combined_scope_recovery()
        combined_exhausted_owner()
        capability()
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


# -- the configuration and the JSONL ---------------------------------------------------------------------------

ONE = [{"id": "a", "constraint": CORE["text"]}]


def configuration():
    single = write(os.path.join(TMP, "cases", "single", "run.yaml"), yaml.safe_dump(
        {"input": {"constraint": CORE["text"], "ontology": ONTOLOGY},
         "inference": {"backend": "databricks", "model": "gpt-oss-120b"}}))
    config = load_run_config(single)
    check("input.batch omitted: false — the single run, unchanged (no items, no batch mode)",
          not config.input.batch and config.input.items == () and config.input.batch_mode is None
          and config.input.constraint.content == CORE["text"])
    for label, blocks, path in (
            ("batch false with constraints_file", {"input": {"batch": False, "constraint": CORE["text"]}},
             "input.constraints_file"),
            ("batch false with batch_mode", {"input": {"batch": False, "constraint": CORE["text"],
                                                       "constraints_file": None}}, "input.batch_mode"),
            ("batch true without batch_mode", {"input": {"batch_mode": None}}, "input.batch_mode"),
            ("batch true without constraints_file", {"input": {"constraints_file": None}}, "input.constraints_file"),
            ("batch true with an inline constraint", {"input": {"constraint": CORE["text"]}}, "input.constraint"),
            ("batch true with a constraint_file", {"input": {"constraint_file": "c.txt"}}, "input.constraint_file"),
            ("an unknown batch_mode", {"input": {"batch_mode": "parallel"}}, "input.batch_mode"),
            ("a combined batch without a shared ontology", {"input": {"ontology": None}}, "input.ontology")):
        mode = "combined" if "combined" in label else "independent"
        check(f"{label}: a configuration error at {path}", refused(f"cfg-{len(CHECKS)}", mode, ONE, **blocks) == path)
    config = load("cfg-ok", "independent", ONE)
    check("batch true: batch_mode and constraints_file, the items read (a batch item is one top-level constraint)",
          config.input.batch and config.input.batch_mode == "independent" and [i.id for i in config.input.items]
          == ["a"] and config.input.constraint is None)

    for label, lines, path in (
            ("a malformed line", [json.dumps(ONE[0]), "{not json"], "input.constraints_file:2"),
            ("a line that is not an object", ["[1, 2]"], "input.constraints_file:1"),
            ("an unknown field (an operational setting per item)",
             [{"id": "a", "constraint": "x", "inference": {"model": "m"}}], "input.constraints_file:1"),
            ("a missing id", [{"constraint": "x"}], "input.constraints_file:1.id"),
            ("an empty id", [{"id": " ", "constraint": "x"}], "input.constraints_file:1.id"),
            ("a repeated id", [ONE[0], "", {"id": "a", "constraint": "y"}], "input.constraints_file:3.id"),
            ("a missing constraint", [{"id": "a"}], "input.constraints_file:1.constraint"),
            ("an empty constraint", [{"id": "a", "constraint": ""}], "input.constraints_file:1.constraint"),
            ("an empty batch (blank lines only)", ["", "  "], "input.constraints_file")):
        check(f"JSONL, {label}: the batch cannot start — {path} (the line number is the file's)",
              refused(f"jsonl-{len(CHECKS)}", "independent", lines) == path)
    path = batch_config("jsonl-cli", "independent", ["{broken"])
    code = None
    try:
        cli.main(["generate", "--config", path, "--run-id", "jsonl-cli"])
    except SystemExit as exc:
        code = exc.code
    check("a global JSONL error through text2shacl generate: exit 2, no run directory",
          code == EXIT_CONFIGURATION and not os.path.exists(os.path.join(os.getcwd(), "runs", "jsonl-cli")))

    other = ONTOLOGY + "ex:Journal a owl:Class ; rdfs:label \"Journal\" .\n"
    config = load("paths", "independent", [
        "", {"id": "a", "constraint": CORE["text"], "ontology_file": "onto/other.ttl",
             "domain_context_file": "ctx.md", "supplementary_values": [],
             "target": {"iri": EX + "Book", "type": "class"}},
        {"id": "b", "constraint": CORE["text"]}],
        files={"batch/onto/other.ttl": other, "batch/ctx.md": "Library loans.", "onto/other.ttl": "not used"},
        input={"domain_context": "Shared context.",
               "supplementary_values": [{"value": "x", "rdf_term_kind": "LITERAL"}]},
        target={"iri": EX + "Person", "type": "class"})
    a, b = config.input.items
    check("paths in the JSONL resolve against the JSONL file's directory (never the YAML's); blank lines skipped, "
          "line numbers kept",
          a.ontology.path == os.path.join(TMP, "cases", "paths", "batch", "onto", "other.ttl")
          and a.ontology.content == other and (a.line, b.line) == (2, 3))
    check("precedence: the item's own value over the shared one — its ontology, domain context; its target "
          "replaces the shared target; its supplementary_values list replaces the shared one (even empty)",
          a.domain_context.content == "Library loans." and a.target.iri == EX + "Book" and a.supplementary_values == ()
          and a.origins == {"ontology": "item", "domain_context": "item", "shacl_generation_guidance": "none",
                            "supplementary_values": "item", "target": "item"})
    check("an item without its own values: the shared ones (ontology, context, values, target)",
          b.ontology.content == ONTOLOGY and b.domain_context.content == "Shared context."
          and [v.value for v in b.supplementary_values] == ["x"] and b.target.iri == EX + "Person"
          and set(b.origins.values()) == {"shared", "none"})

    config = load("item-errors", "independent", [
        {"id": "a", "constraint": "x", "ontology_file": "missing.ttl"},
        {"id": "c", "constraint": "x"}], files={"batch/base.ttl": SHAPES}, input={"ontology": None})
    errors = {i.id: i.error for i in config.input.items}
    check("an item's own input that cannot be used stops only that item: a missing ontology_file, "
          "no ontology at all (none shared) — the batch still loads",
          errors["a"][0] == "input.constraints_file:1.ontology_file"
          and errors["c"][0] == "input.constraints_file:2.ontology")

    for field_name, value in (("ontology", ONTOLOGY), ("ontology_file", "o.ttl")):
        check(f"combined: an item's {field_name} is not allowed (one shared ontology) — the batch "
              f"cannot start", refused(f"forbid-{field_name}", "combined", [
                  ONE[0], {"id": "b", "constraint": "x", field_name: value}]) == f"input.constraints_file:2.{field_name}")

    config = load("unsafe", "independent", [{"id": "../../escape", "constraint": "x"},
                                            {"id": "a/b", "constraint": "x"}, {"id": "a-b", "constraint": "x"},
                                            {"id": "..", "constraint": "x"}])
    safe = [i.safe_id for i in config.input.items]
    check(f"unsafe ids: a filesystem-safe directory name, deterministic and distinct, the id itself kept ({safe})",
          all("/" not in s and "\\" not in s and ".." not in s and s not in (".", "") for s in safe)
          and len(set(safe)) == 4 and config.input.items[0].id == "../../escape"
          and safe[0].startswith("escape-") and safe[3].startswith("item-"))


# -- the shipped templates ------------------------------------------------------------------------------------------

def templates():
    # The shipped batch examples live in examples/batch (YAML + their own JSONL) and run on
    # examples/data as shipped; copied to a temporary tree with the same layout so the swapped case can be written.
    examples = os.path.join(TMP, "examples", "batch")
    for name in ("independent.yaml", "combined.yaml", "independent.jsonl", "combined.jsonl"):
        write(os.path.join(examples, name), read(os.path.join(REPO, "examples", "batch", name)))
    for name in os.listdir(os.path.join(REPO, "examples", "data")):
        write(os.path.join(TMP, "examples", "data", name), read(os.path.join(REPO, "examples", "data", name)))
    o = "http://example.org/smoke/library#"

    def preflight(config):
        """Each item's preflight (its ontology, target, property) against its effective inputs: the names it errs."""
        from text2shacl.workflows import create_system
        from text2shacl.config import build_item_request

        failed = []
        for entry in config.input.items:
            try:
                create_system(config.system.name, config).preflight(build_item_request(config, entry))
            except Exception as exc:  # noqa: BLE001 — reported by name
                failed.append((entry.id, str(exc)))
        return failed

    independent = load_run_config(os.path.join(examples, "independent.yaml"))
    items = {i.id: i for i in independent.input.items}
    check("the independent template and its own JSONL: five items, none in error, each item's preflight passes "
          "against its effective ontology",
          list(items) == ["i001", "i002", "i003", "i004", "i005"] and not any(i.error for i in items.values())
          and not preflight(independent))
    check("the independent example demonstrates every override safely: no override (i001), its own ontology "
          "(i002), its own target and property (i003), its own supplementary values (i004), its own "
          "context and guidance (i005)",
          set(items["i001"].origins.values()) <= {"shared", "none"}
          and items["i002"].origins["ontology"] == "item" and items["i005"].origins["ontology"] == "shared"
          and items["i003"].target.property_iri == o + "isbn" and items["i003"].origins["target"] == "item"
          and items["i004"].origins["supplementary_values"] == "item"
          and items["i005"].origins["domain_context"]
          == items["i005"].origins["shacl_generation_guidance"] == "item"
)
    combined = load_run_config(os.path.join(examples, "combined.yaml"))
    lines = [json.loads(line) for line in read(os.path.join(examples, "combined.jsonl"))
             .splitlines() if line.strip()]
    check("the combined template and its own JSONL: five items, no ontology / ontology_file in any "
          "line, every item on the one shared ontology, each item's preflight passes",
          [i.id for i in combined.input.items] == ["c001", "c002", "c003", "c004", "c005"]
          and not any(k in line for line in lines for k in ("ontology", "ontology_file"))
          and all(i.origins["ontology"] == "shared"
                  for i in combined.input.items)
          and not any(i.error for i in combined.input.items) and not preflight(combined)
)
    swapped = write(os.path.join(examples, "swapped.yaml"), read(os.path.join(examples, "combined.yaml"))
                    .replace("constraints_file: combined.jsonl", "constraints_file: independent.jsonl"))
    try:
        load_run_config(swapped)
        path = None
    except RunConfigError as exc:
        path = exc.path
    check("the independent JSONL is not a combined one: its per-item ontology is refused there (line 2)",
          path == "input.constraints_file:2.ontology_file")


# -- independent --------------------------------------------------------------------------------------------

def independent():
    other = ONTOLOGY + "ex:Journal a owl:Class ; rdfs:label \"Journal\" .\n"
    outcome, models = execute("independent", "independent", [
        {"id": "a", "constraint": CORE["text"]},
        {"id": "b", "constraint": CORE["text"], "ontology_file": "other.ttl"},
        {"id": "c", "constraint": CORE["text"]},
        {"id": "d/../d", "constraint": CORE["text"], "ontology_file": "missing.ttl"},
        {"id": "e", "constraint": CORE["text"], "target": {"iri": EX + "Nowhere", "type": "class"}}],
        [(CORE,), (CORE,), "fail", None, None],
        files={"batch/other.ttl": other})
    root = private_run(outcome.run_directory)
    status = {i.id: i.status for i in outcome.items}
    check("independent: each item its own generation and status — a and b READY, c FAILED (no usable SHACL: nothing "
          "was decomposed), d and e FAILED before starting (preflight); one item's failure leaves "
          "the others as they are; every scripted reply used exactly",
          status == {"a": "READY", "b": "READY", "c": "FAILED", "d/../d": "FAILED", "e": "FAILED"}
          and [i.preflight_failed for i in outcome.items] == [False, False, False, True, True]
          and outcome.status == "REVIEW_REQUIRED" and unused(models) == {})
    check("exit 1 when an item is not valid", outcome.exit_code == EXIT_INVALID and not outcome.valid)
    summary = read_json(os.path.join(root, "summary.json"))
    check("summary.json: the counts and every item's status and directory",
          (summary["total"], summary["ready"], summary["review_required"], summary["failed"]) == (5, 2, 0, 3)
          and (summary["valid"], summary["invalid"], summary["preflight_failed"]) == (2, 3, 2)
          and [s["id"] for s in summary["items"]] == ["a", "b", "c", "d/../d", "e"])
    files = set(os.listdir(root))
    check("the run directory: resolved_config, batch_request, summary, result, manifest, items/ — no root "
          "shapes.ttl (independent items are never combined)",
          {"resolved_config.json", "batch_request.json", "summary.json", "result.json", "manifest.json",
           "items"} <= files and "shapes.ttl" not in files)
    d = item(outcome, "d/../d")
    check("an unsafe id's directory stays under items/",
          os.path.dirname(os.path.realpath(private_run(d.directory))) == os.path.realpath(os.path.join(root, "items"))
          and os.path.isfile(os.path.join(private_run(d.directory), "result.json")))
    # (PERSISTENCE_AND_TELEMETRY_CONTRACT): no document -> no shapes.ttl (never an empty stand-in).
    check("a preflight-failed item: its result.json says where (the JSONL field, the target), no shapes.ttl",
          read_json(os.path.join(private_run(d.directory), "result.json"))["error"]["field"] == "input.constraints_file:4.ontology_file"
          and read_json(os.path.join(private_run(item(outcome, "e").directory), "result.json"))["error"]["field"] == "target.iri"
          and not os.path.exists(os.path.join(private_run(d.directory), "shapes.ttl")))
    a, b, c = (item(outcome, x) for x in "abc")
    a_doc, b_doc = turtle(os.path.join(private_run(a.directory), "shapes.ttl")), turtle(os.path.join(private_run(b.directory), "shapes.ttl"))
    # The baseline-merge checks on a_doc/b_doc retired with the baseline; each item's document still parses.
    check("a and b: each its own non-empty, parseable shapes.ttl", len(a_doc) > 0 and len(b_doc) > 0)
    request_a, request_b = (read_json(os.path.join(private_run(i.directory), "request.json")) for i in (a, b))
    check("each item's request.json: its id, its line and its effective ontology (b's own, by hash)",
          (request_a["id"], request_a["line"], request_b["id"]) == ("a", 1, "b")
          and request_a["ontology"]["sha256"] != request_b["ontology"]["sha256"])
    check("c invalid: complete-only on its own — no shapes.ttl (no document), its failures in its result.json",
          not os.path.exists(os.path.join(private_run(c.directory), "shapes.ttl"))
          and read_json(os.path.join(private_run(c.directory), "result.json"))["details"]["system_error"])
    traces = {x.id: jsonl(os.path.join(private_run(x.directory), "trace", "events.jsonl")) for x in (a, b, c)}
    check("each item's trace in its own directory, its own run id (<run>.<safe id>: a valid execution id, no ':'), "
          "its own recovery record",
          all(events[0]["run_id"] == f"independent.{item(outcome, x).safe_id}" for x, events in traces.items())
          and len({events[0]["run_id"] for events in traces.values()}) == 3)
    batch_request = read_json(os.path.join(root, "batch_request.json"))
    check("batch_request.json: each item's effective inputs by reference and hash, where each came from — never "
          "the ontology's content",
          batch_request["items"][1]["origins"]["ontology"] == "item"
          and ONTOLOGY not in json.dumps(batch_request))
    manifest = read_json(os.path.join(root, "manifest.json"))
    outputs = {o["path"] for o in manifest["outputs"]}
    check("manifest.json: every output, the items' included", os.path.join("items", a.safe_id, "shapes.ttl") in outputs
          and "summary.json" in outputs and manifest["status"] == "invalid")

    outcome, _ = execute("independent-ok", "independent", [{"id": "x", "constraint": CORE["text"]},
                                                           {"id": "y", "constraint": PAGES["text"]}],
                         [(CORE,), (PAGES,)])
    check("every item valid: exit 0", outcome.exit_code == EXIT_VALID and outcome.valid)
    outcome, _ = execute("one-item-split", "independent", [{"id": "x", "constraint": f"{CORE['text']} "
                                                                                   f"{PAGES['text']}"}],
                         [(CORE, PAGES)])
    entries = outcome.items[0].result.details["integration_report"]["entries"]
    check("one item whose constraint the Decomposer splits into two AtomicConstraints: still ONE item, one "
          "generation (AtomicConstraints are not a batch)",
          len(outcome.items) == 1 and [e["constraint_id"] for e in entries] == ["C1", "C2"] and outcome.valid)


# -- combined ------------------------------------------------------------------------------------------------

ONE_SHAPE_PER_CLASS = (
    "@prefix sh: <http://www.w3.org/ns/shacl#> .\n"
    "<urn:rules#OneShapePerClass> a sh:NodeShape ; sh:targetObjectsOf sh:targetClass ;\n"
    "  sh:sparql [ sh:message \"two shapes target this class\" ; sh:select \"\"\"\n"
    "    SELECT $this WHERE { ?a <http://www.w3.org/ns/shacl#targetClass> $this .\n"
    "      ?b <http://www.w3.org/ns/shacl#targetClass> $this . FILTER (?a != ?b) }\"\"\" ] .\n")
AB = [{"id": "a", "constraint": CORE["text"]}, {"id": "b", "constraint": PAGES["text"]}]




def combined():
    outcome, models = execute("combined", "combined", AB, [(CORE,), (PAGES,)])
    root = private_run(outcome.run_directory)
    final = outcome.combined
    check("combined: every item valid, the document integrated, validated, merged once, validated again — "
          "COMPLETE, exit 0", final["status"] == "COMPLETE" and final["generated_valid"] and final["final_valid"]
          and outcome.exit_code == EXIT_VALID and unused(models) == {})
    generated, merged = turtle(os.path.join(root, "generated_shapes.ttl")), turtle(os.path.join(root, "shapes.ttl"))
    targets = final["integration"]["targets"]
    check("integration by exact target: both items' roots under CLASS ex:Book, each with its own paths — a "
          "conjunction, nothing chosen",
          [t["target"] for t in targets] == [[f"CLASS <{EX}Book>"]] and [r["item"] for r in targets[0]["roots"]]
          == ["a", "b"] and [r["paths"] for r in targets[0]["roots"]] == [[f"<{EX}author>"], [f"<{EX}pages>"]])
    check("combined graph contains exactly the items' own paths", paths(generated) == {URIRef(EX + "author"), URIRef(EX + "pages")})
    events = jsonl(os.path.join(root, "trace", "events.jsonl"))
    check("combined trace contains integration and final validation", any(e["record"] == "integration" for e in events)
          and any(e["record"] == "validation" for e in events) and events[-1]["record"] == "end")
    result = read_json(os.path.join(root, "result.json"))
    check("result.json records the combined verdict", result["combined"] and result["valid"])


    reversed_outcome, _ = execute("combined-reversed", "combined", list(reversed(AB)), [(PAGES,), (CORE,)])
    rroot = private_run(reversed_outcome.run_directory)
    check("order independence: [a, b] and [b, a] give isomorphic generated and final documents and the same "
          "integration",
          isomorphic(generated, turtle(os.path.join(rroot, "generated_shapes.ttl")))
          and isomorphic(merged, turtle(os.path.join(rroot, "shapes.ttl")))
          and reversed_outcome.combined["integration"] == final["integration"])

    outcome, _ = execute("combined-failure", "combined", AB, [(CORE,), "fail"])
    root = private_run(outcome.run_directory)
    shapes = read(os.path.join(root, "shapes.ttl"))
    check("one item FAILED: no accepted combined document (no combined checks, no merge, exit 1); shapes.ttl is the "
          "review document — item a (READY) exactly, a header naming item b, only usable contributions retained",
          outcome.exit_code == EXIT_INVALID and outcome.status == "REVIEW_REQUIRED" and not outcome.document_complete
          and read(os.path.join(root, "generated_shapes.ttl")) == ""
          and outcome.combined["terminal"] == {"reason": "item_not_ready", "items": ["b"]}
          and item(outcome, "a").status == "READY" and item(outcome, "b").status == "FAILED"
          and "# No usable SHACL proposal for: item_b" in shapes
          and any(g["contributions"] == ["a/C1"] for g in outcome.combined["document_composition"]["groups"])
          # item a's own document, composed (public IRIs), nothing else
          and composed_of(Graph().parse(data=shapes, format="turtle"),
                          Graph().parse(data=item(outcome, "a").result.shape, format="turtle"),
                          outcome.combined["document_composition"]["iri_map"])
          and outcome.combined["included_items"] == ["a"])

    outcome, _ = execute("combined-interaction", "combined", AB, [(CORE,), (PAGES,)],
                         files={"rules.ttl": ONE_SHAPE_PER_CLASS},
                         validation={"custom_shacl_for_shacl": ["rules.ttl"]})
    final = outcome.combined
    events = jsonl(os.path.join(private_run(outcome.run_directory), "trace", "events.jsonl"))
    check("a violation only the combined document has, owned by no single item (two items' shapes on one class, "
          "a custom profile): a document interaction — terminal, no recovery, not accepted; both READY items kept "
          "for review, the document-level reason recorded",
          all(i.status == "READY" for i in outcome.items) and final["terminal"]["reason"] == "document_interaction"
          and final["document_rounds"] == 0 and not any(e["record"] == "recovery" for e in events)
          and not outcome.valid and outcome.status == "REVIEW_REQUIRED" and outcome.document_complete
          and [(r["stage"], r["code"]) for r in final["review_reasons"]] == [("COMBINED_DOCUMENT",
                                                                              "document_interaction")]
          and read(os.path.join(private_run(outcome.run_directory), "shapes.ttl")) != "")

    outcome, _ = execute("combined-own-documents", "combined", AB, [(CORE,), (PAGES,)])
    final_text = read(os.path.join(private_run(outcome.run_directory), "shapes.ttl"))
    check("combined: the integrated document is the final one (no merge record) — the same graph "
          "composed, shapes.ttl adding "
          "comments (READY header, a block per NodeShape naming its item constraints)",
          outcome.valid and outcome.status == "READY"
          and composed_of(Graph().parse(data=final_text, format="turtle"),
                          turtle(os.path.join(private_run(outcome.run_directory), "generated_shapes.ttl")),
                          outcome.combined["document_composition"]["iri_map"])
          and "# Text2SHACL status: READY" in final_text and "Constraints:" not in final_text
          and any(sorted(g["contributions"]) == ["a/C1", "b/C1"]
                  for g in outcome.combined["document_composition"]["groups"]))


# -- combined: unique-owner recovery, end to end ---------------------------------------------------------------

# Both items target Book; only a uses SPARQL. The pages branch gives the restrictive
# SO-R: item a is a Direct artifact (SYNTHESIZED_FROM_REQUIREMENT, Critic-approved), so its profile repair
# retired with the Oracle (its regression authority); the owner/budget/round mechanics under test are the same.
RECOVERY_PAGES = PAGES
RECOVERY_ITEMS = [{"id": "a", "constraint": DIRECT["text"]},
                  {"id": "b", "constraint": RECOVERY_PAGES["text"]}]
ONE_LINE_QUERY = EXISTS_QUERY  # one line: " WHERE" on the select line, what the layout rules report
CORRECTED_QUERY = EXISTS_QUERY.replace("$this WHERE {", "$this\nWHERE {", 1)
assert " WHERE" in ONE_LINE_QUERY and " WHERE" not in CORRECTED_QUERY
QUERY_IRIS = AGE_IRIS
SH_IRI = str(SH)


def query_layout_rule(name, condition="", *, layout=True):
    """Report sh:select on a's query node, the correction's repairable surface."""
    return (SHAPES + f'<urn:rules#{name}> a sh:NodeShape ; sh:targetObjectsOf sh:sparql ;\n'
            '  sh:property [ sh:path sh:select ; sh:sparql [ sh:select """\n'
            '    SELECT $this ?path ?value WHERE { $this $PATH ?value .\n'
            f'    ?root <{SH_IRI}targetClass> ?c ; <{SH_IRI}sparql> $this .\n'
            + ('    FILTER(CONTAINS(STR(?value), " WHERE"))\n' if layout else '')
            + condition + ' }""" ] ] .\n')


def recovery_models(*, repair=True):
    models = models_for((DIRECT,), (RECOVERY_PAGES,))
    models["direct_synthesizer"].replies.append(direct(ONE_LINE_QUERY, "C1"))
    models["critic_cases"].replies.append(cases("C1"))
    models["critic_review"].replies.append(review("C1"))
    if repair:
        models["corrector"].replies.append(correction(CORRECTED_QUERY, QUERY_IRIS))
    return models


def correction_only(models, *items):
    """Exactly one Direct synthesis, one Critic (cases + review) and one correction; no IR synthesis, no reroute."""
    return (len(models["direct_synthesizer"].calls) == 1
            and len(models["critic_cases"].calls) == len(models["critic_review"].calls) == 1
            and len(models["corrector"].calls) == 1
            and all(not i.result.details["implementation_fallbacks"] for i in items)
            and all(a[1] != "REROUTE_TO_DIRECT" for i in items for a in attempts(private_run(i.directory)))
            and all(a["from_generation_mode"] == "SYNTHESIZED_FROM_REQUIREMENT"
                    for i in items for a in i.result.details["recovery"]["attempts"]))


def attempts(directory):
    return [(a["index"], a["mechanism"], a["originating_check"], a["outcome"])
            for a in load_case_details(directory)["recovery"]["attempts"]]




# -- combined: a restrictive conjunction that cannot hold --------------------------------------------------------



# -- guidance in a batch -------------------------------------------------------------------------------------



# -- the combined capability, checked generically ---------------------------------------------------------------

def capability():
    import ast

    from text2shacl.workflows import (
        CombinedBatchCapable,
        GenerationResult,
        TranslationWorkflow,
        register_system,
        supports_capability,
        unregister_system,
    )

    class IndependentOnly(TranslationWorkflow):
        """A system with ``generate`` only: no combined capability."""

        name = "independent_only_for_tests"

        @classmethod
        def from_run_config(cls, run_config, **build):
            return cls()

        def generate(self, request):
            return GenerationResult(shape="", valid=False, details={"seen": request.constraint_number})

    register_system(IndependentOnly.name, IndependentOnly)
    try:
        check("the capability is read from the registered class: ontology_grounded has it, the other does not",
              supports_capability("full", CombinedBatchCapable)
              and not supports_capability(IndependentOnly.name, CombinedBatchCapable))
        outcome = execute_run(load("cap-independent", "independent", AB, system={"name": IndependentOnly.name}),
                              models={}, cwd=TMP)
        check("a system without the combined capability runs an independent batch (each item through generate)",
              [i.status for i in outcome.items] == ["FAILED", "FAILED"] and outcome.exit_code == EXIT_INVALID)
        path, created = None, False
        try:
            execute_run(load("cap-combined", "combined", AB, system={"name": IndependentOnly.name}), models={},
                        cwd=TMP)
        except RunConfigError as exc:
            path = exc.path
        created = os.path.exists(os.path.join(TMP, "runs", "cap-combined"))
        check("... and a combined one is refused before it starts: a clear capability error (exit 2), no run "
              "directory", path == "input.batch_mode" and not created)
    finally:
        unregister_system(IndependentOnly.name)
    source = read(os.path.join(REPO, "src", "text2shacl", "runtime/batch_runs.py"))
    imported = {node.module for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)}
    check(f"batch_runs imports nothing from the full workflow and names no system ({sorted(imported)})",
          not any("workflows.full" in (m or "") for m in imported) and "workflows.full" not in source
          and "FullWorkflow" not in source
          and "generate_with_state\")" not in source and "hasattr(" not in source)


# -- combined: unique-owner recovery BEFORE the merge, and an owner with no budget left ----------------------------

# Another root on a's target exists only after integration.
COMBINED_LAYOUT = query_layout_rule("CombinedLayout",
    f'    ?o <{SH_IRI}targetClass> ?c . FILTER (?o != ?root)\n')
# First repair the local layout, spending the only unit. The separate combined-only
# rule then still fails, with no recovery budget left for that same owner.
EXHAUSTING = query_layout_rule("LocalLayout") + query_layout_rule("SparqlAlone",
    f'    ?o <{SH_IRI}targetClass> ?c . FILTER (?o != ?root)\n', layout=False)


def recovery_dirs(directory):
    trace = os.path.join(directory, "trace")
    return sorted(d for d in os.listdir(trace) if d.startswith("recovery-")) if os.path.isdir(trace) else []


def combined_scope_recovery():
    models = recovery_models()
    config = load("scope-recovery", "combined", RECOVERY_ITEMS,
                  files={"rules.ttl": COMBINED_LAYOUT}, validation={"custom_shacl_for_shacl": ["rules.ttl"]})
    outcome = execute_run(config, models=models, cwd=TMP)
    events = jsonl(os.path.join(private_run(outcome.run_directory), "trace", "events.jsonl"))
    validations = [(e["scope"], e["status"]) for e in events if e["record"] == "validation"]
    first = next(e for e in events if e["record"] == "validation")
    a, b = item(outcome, "a"), item(outcome, "b")
    check("COMBINED scope, before any merge: the integrated document fails through a's root alone (owned by (a, C1)); "
          "a recovers (one unit), the document is rebuilt and the pipeline goes on: validated, merged once, "
          "validated, COMPLETE",
          validations == [("COMBINED", "INVALID"), ("COMBINED", "VALID")]
          and {json.dumps(v["owner"], sort_keys=True) for v in first["violations"]}
          == {json.dumps({"constraint": "C1", "item": "a"}, sort_keys=True)}
          and [e["record"] for e in events].count("integration") == 2
          and outcome.combined["recoveries"] == [{"round": 1, "item": "a", "constraints": ["C1"],
                                                  "scope": "COMBINED", "outcome": "VALID"}]
          and outcome.valid and outcome.exit_code == EXIT_VALID
          and outcome.combined["status"] == "COMPLETE" and outcome.combined["document_rounds"] == 1)
    check("... only the owner was recovered: a spent one unit, b none, b never resumed; every reply used once",
          attempts(private_run(a.directory)) == [(1, "CORRECT_FROM_REQUIREMENT", "SHACL_PROFILE", "CORRECTED")]
          and attempts(private_run(b.directory)) == [] and recovery_dirs(private_run(b.directory)) == [] and recovery_dirs(private_run(a.directory))
          == ["recovery-1"] and unused(models) == {} and correction_only(models, a, b))

    check("COMBINED recovery: the Direct artifact's own route only (FROM_REQUIREMENT), no IR synthesis or REROUTE_TO_DIRECT",
          correction_only(models, a, b))
    generated = turtle(os.path.join(private_run(outcome.run_directory), "generated_shapes.ttl"))
    merged = turtle(os.path.join(private_run(outcome.run_directory), "shapes.ttl"))

    check("recovery rebuilds the current item documents and keeps the corrected query",
          isomorphic(generated, Graph().parse(data=a.result.shape, format="turtle")
                     + Graph().parse(data=b.result.shape, format="turtle"))
          and [str(q) for q in merged.objects(None, SH.select)] == [CORRECTED_QUERY])


def combined_exhausted_owner():
    models = recovery_models()
    config = load("exhausted", "combined", RECOVERY_ITEMS, files={"rules.ttl": EXHAUSTING},
                  validation={"custom_shacl_for_shacl": ["rules.ttl"]}, system={"recovery": {"max_retries": 1}})
    outcome = execute_run(config, models=models, cwd=TMP)
    a, b = item(outcome, "a"), item(outcome, "b")
    events = jsonl(os.path.join(private_run(outcome.run_directory), "trace", "events.jsonl"))
    first = next(e for e in events if e["record"] == "validation")
    check("before the combined stage: max_retries 1, item a valid after spending its one unit (a correction), "
          "item b valid with none spent",
          (a.status, b.status) == ("READY", "READY")
          and attempts(private_run(a.directory)) == [(1, "CORRECT_FROM_REQUIREMENT", "SHACL_PROFILE", "CORRECTED")]
          and attempts(private_run(b.directory)) == [])
    check("the integrated document then fails through a's root alone (owned by (a, C1), COMBINED scope)",
          first["scope"] == "COMBINED" and first["status"] == "INVALID"
          and {json.dumps(v["owner"], sort_keys=True) for v in first["violations"]}
          == {json.dumps({"constraint": "C1", "item": "a"}, sort_keys=True)})
    final = outcome.combined
    check("exhausted owner: the Direct artifact's own route only (FROM_REQUIREMENT), no IR synthesis or REROUTE_TO_DIRECT",
          correction_only(models, a, b))
    check("C1 has no budget left: no further attempt (still exactly one), no budget borrowed from b (none spent, never "
          "resumed), no other constraint chosen — terminal not_recoverable naming (a, C1); one round, no loop",
          attempts(private_run(a.directory)) == [(1, "CORRECT_FROM_REQUIREMENT", "SHACL_PROFILE", "CORRECTED")]
          and attempts(private_run(b.directory)) == [] and recovery_dirs(private_run(a.directory)) == recovery_dirs(private_run(b.directory)) == []
          and {k: final["terminal"][k] for k in ("reason", "items", "constraints")}
          == {"reason": "not_recoverable", "items": ["a"], "constraints": ["C1"]}
          and "no recovery budget left" in final["terminal"]["detail"]
          and final["recoveries"] == [{"round": 1, "item": "a", "constraints": ["C1"], "scope": "COMBINED",
                                       "outcome": "NOT_RECOVERABLE"}]
          and [e["record"] for e in events].count("integration") == 1
          and [e["record"] for e in events].count("recovery") == 1
          and final["document_rounds"] == 1)
    check("... the combined result is not accepted: exit 1, no generated document, no merge, every reply used once "
          "(no extra model call); shapes.ttl is the review document of the items' usable SHACL",
          not outcome.valid and outcome.exit_code == EXIT_INVALID and final["status"] == "INCOMPLETE"
          and outcome.status == "REVIEW_REQUIRED"
          and read(os.path.join(private_run(outcome.run_directory), "shapes.ttl")) != ""
          and read(os.path.join(private_run(outcome.run_directory), "generated_shapes.ttl")) == ""
          and unused(models) == {} and correction_only(models, a, b))


if __name__ == "__main__":
    main()
