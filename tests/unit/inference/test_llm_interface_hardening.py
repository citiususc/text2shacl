"""LLM FREEDOM-SURFACE HARDENING B: what a model reply
can no longer do. B1: a pathological or ill-typed reply never escapes its reader (shared decoder + reader guard). B5: the
validator's work stays bounded whatever a meaning asks for. B2: values are anchored to the requirement, never to model
prose. B3: semantic gap identities are content-derived. B4: interpretation options are described by code.

    python tests/unit/inference/test_llm_interface_hardening.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast
import contextlib
import copy
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = TEST_ROOT

try:  # absent before B1: every check of it fails instead of the suite not loading
    import text2shacl.inference.calls.output as model_output  # noqa: E402
except ImportError:
    import types
    model_output = types.SimpleNamespace()
import tests.support.workflow as s  # noqa: E402
import tests.unit.understanding.test_ontology_semantic_grounder as gt  # noqa: E402
from text2shacl.understanding.requirement_decomposer import parse_decomposition  # noqa: E402
from text2shacl.inference.agent_io import ask_json, json_reply  # noqa: E402
from text2shacl.generation.direct_sparql.synthesis import Preflight, Rejected  # noqa: E402
from text2shacl.understanding.context.consultation import _json_object  # noqa: E402
from text2shacl.understanding.linking.mention_extractor import MentionExtractionOutputError, parse_mention_extraction  # noqa: E402
from text2shacl.understanding.grounding.grounder import ground_constraint  # noqa: E402
from tests.support.workflow import (  # noqa: E402
    CORE,
    DIRECT,
    EXISTS_QUERY,
    UNIVERSAL_QUERY,
    Run,
    ScriptedModel,
    cases,
    direct,
    review,
)

CHECKS = []
DEEP = "[" * 100000 + "]" * 100000
DEEP_OBJECT = '{"a":' * 3000 + "1" + "}" * 3000
BIG_INT = '{"status": ' + "1" * 5000 + "}"


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def raised(function):
    try:
        function()
    except BaseException as exc:  # noqa: BLE001 - the point is which exception
        return exc
    return None


def quiet(function):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return function()


def decode(text, **kwargs):
    decoder = getattr(model_output, "decode_model_json", None)
    if decoder is None:
        return None, {"type": "missing", "cause": "missing"}
    return decoder(text, **kwargs)


def cause(text, **kwargs):
    try:
        value, error = decode(text, **kwargs)
    except BaseException as exc:  # noqa: BLE001
        return f"RAISED {type(exc).__name__}"
    return error and (error["type"], error.get("cause"))


def nested(depth):
    return "[" * depth + "]" * depth


class Retry:
    """A format-retry prompt stand-in: the problem as one human message."""

    def format_messages(self, problem):
        return [{"role": "user", "content": problem}]


# -- B1: the shared decoder ----------------------------------------------------------------------------------------

def b1_decoder():
    limit, depth = getattr(model_output, "MAX_MODEL_REPLY_CHARS", None), getattr(model_output, "MAX_MODEL_JSON_DEPTH", None)
    check("B1 decoder: the limits are 262144 characters and depth 64", (limit, depth) == (262144, 64))
    check("B1 decoder: deep arrays and objects are malformed_json TOO_DEEP, never a RecursionError",
          cause(DEEP) == ("malformed_json", "TOO_DEEP") and cause(DEEP_OBJECT) == ("malformed_json", "TOO_DEEP"))
    check("B1 decoder: depth 64 decodes, depth 65 does not (brackets inside strings do not count)",
          decode(nested(64))[1] is None and cause(nested(65)) == ("malformed_json", "TOO_DEEP")
          and decode(json.dumps({"text": "[" * 500}))[1] is None)
    check("B1 decoder: a 5000-digit integer, NaN, Infinity, -Infinity and 1e999 are NUMBER, never a ValueError",
          all(cause(text) == ("malformed_json", "NUMBER")
              for text in (BIG_INT, "1" * 5000, '{"a": NaN}', '[Infinity]', '[-Infinity]', '[1e999]')))
    check("B1 decoder: a lone surrogate, escaped or raw, is UNICODE; a valid surrogate pair decodes",
          cause('{"a": "\\ud800"}') == ("malformed_json", "UNICODE") and cause('["\ud800"]') == ("malformed_json", "UNICODE")
          and decode('["\\ud83d\\ude00"]')[0] == ["\U0001F600"])
    check("B1 decoder: a repeated key is DUPLICATE_KEY",
          cause('{"a": 1, "a": 2}') == ("malformed_json", "DUPLICATE_KEY"))
    big = json.dumps({"text": "x" * 262200})
    check("B1 decoder: a reply over 262144 characters is TOO_LARGE; exactly 262144 decodes",
          cause(big) == ("malformed_json", "TOO_LARGE")
          and decode(json.dumps({"t": "x" * (262144 - 10)}))[1] is None)
    check("B1 decoder: no width limit: a 1001-value list within the size limit decodes",
          decode(json.dumps(list(range(1001))))[0] == list(range(1001)))
    check("B1 decoder: syntax errors and cut-off replies keep their kind (SYNTAX / TRUNCATED); not text is NOT_TEXT",
          cause('{"a": }') == ("malformed_json", "SYNTAX") and cause('{"a": [1, 2') == ("malformed_json", "TRUNCATED")
          and cause(42) == ("malformed_json", "NOT_TEXT"))
    check("B1 decoder: a code fence is accepted only when the caller allows it",
          decode("```json\n{\"a\": 1}\n```", allow_fence=True)[0] == {"a": 1}
          and cause("```json\n{\"a\": 1}\n```") == ("malformed_json", "SYNTAX"))
    check("B1 decoder: ordinary JSON is unchanged (types, unicode, floats, nesting)",
          decode('{"a": [1, 2.5, "café", null, true, {"b": -3}]}')[0] == {"a": [1, 2.5, "café", None, True, {"b": -3}]})
    check("B1 json_reply / _json_object: never raise on pathological replies",
          all(raised(lambda t=t: json_reply(t)) is None and raised(lambda t=t: _json_object(t)) is None
              for t in (DEEP, BIG_INT, '{"a": "\\ud800"}')))
    check("B1 json_reply: a pathological reply is malformed_json (the existing retry class)",
          all(raised(lambda t=t: json_reply(t)) is None and json_reply(t)[1]["type"] == "malformed_json"
              for t in (DEEP, BIG_INT)))


# -- B1: the reader guard -------------------------------------------------------------------------------------------

def b1_guard():
    def breaking(_content):
        raise TypeError("unhashable type: 'list'")
    model = ScriptedModel("{}", "{}")
    outcome = raised(lambda: quiet(lambda: ask_json(ScriptedModel("{}", "{}"), [], breaking, Retry(), "t")))
    value, error = (None, {"type": type(outcome).__name__}) if outcome else quiet(
        lambda: ask_json(model, [], breaking, Retry(), "t"))
    check("B1 guard: a reader exception in ask_json is invalid_schema READER_EXCEPTION, retried once (2 calls)",
          value is None and (error or {}).get("type") == "invalid_schema"
          and error.get("cause") == "READER_EXCEPTION" and len(model.calls) == 2)

    class Probe(Preflight):
        outcome_keys = {"DONE": {"x"}}

        def done(self, data):
            return {"status": "DONE", "x": data["x"]["y"]}  # a str has no ["y"]: TypeError

    probe = Probe("C1")
    outcome = raised(lambda: Probe("C1").parse(json.dumps({"status": "DONE", "constraint_id": "C1", "x": "str"})))
    value, error = (None, {"type": type(outcome).__name__}) if outcome else probe.parse(json.dumps({"status": "DONE", "constraint_id": "C1", "x": "str"}))
    check("B1 guard: a Preflight reader exception is invalid_schema and recorded in the preflight codes",
          value is None and (error or {}).get("type") == "invalid_schema" and probe.codes == ["invalid_schema"])
    probe = Probe("C1")
    check("B1 guard: a declared Rejected keeps its own type (not rewritten)",
          probe.parse(json.dumps({"status": "NOPE", "constraint_id": "C1"}))[1]["type"] == "invalid_schema"
          and isinstance(Rejected("x", "y"), Exception))
    model = ScriptedModel(DEEP, DEEP)
    outcome = raised(lambda: quiet(lambda: ask_json(model, [], json_reply, Retry(), "t")))
    value, error = (None, {"type": str(outcome)}) if outcome else quiet(
        lambda: ask_json(ScriptedModel(DEEP, DEEP), [], json_reply, Retry(), "t"))
    check("B1 guard: a deep reply through ask_json is malformed_json after the one format retry (2 calls)",
          value is None and error["type"] == "malformed_json" and len(model.calls) == 2)


# -- B1: every reader, shallow and pathological ---------------------------------------------------------------------

GROUNDER_BREAKERS = {
    "kind: []": {"status": "GROUNDED", "expression": {"kind": [], "path": []}},
    "fact_ids: [{}]": {"status": "GROUNDED", "expression": {**gt.cardinality(), "fact_ids": [{}]}},
    "status: []": {"status": [], "expression": gt.cardinality()},
    "5000-digit INTEGER literal": None,
    "500 nested regex groups (written)": None,
}


def _grounder_reply(label):
    if label == "5000-digit INTEGER literal":
        return ('{"status": "GROUNDED", "expression": {"kind": "COMPARISON", "path": [{"property": "A2"}], '
                '"operator": ">=", "literal": {"text": "' + "9" * 5000 + '", "datatype": "INTEGER"}}}')
    return GROUNDER_BREAKERS[label]


PATTERN = "(" * 500 + "a" + ")" * 500
PATTERN_TEXT = f"Every Book must have an author matching {PATTERN}."


def b1_readers():
    for label in GROUNDER_BREAKERS:
        if label.startswith("500"):
            value = gt.grounding_input(PATTERN_TEXT, gt.term("Book", "CLASS", gt.BOOK, gt.CLASS),
                                       gt.term("author", "PROPERTY", gt.AUTHOR, gt.DATATYPE))
            reply = {"status": "GROUNDED", "expression": {"kind": "STRING_FORM", "path": [{"property": "A2"}],
                                                          "pattern": PATTERN}}
        else:
            value, reply = gt.BASIC, _grounder_reply(label)
        model = gt.Script(reply, reply)
        outcome = raised(lambda: ground_constraint(value, model=model))
        execution = None if outcome else ground_constraint(value, model=gt.Script(reply, reply))
        model = model if outcome else gt.Script(reply, reply)
        if not outcome:
            ground_constraint(value, model=model)
        check(f"B1 Grounder reader: {label} is a rejected reply (retried), never an exception",
              outcome is None and execution.error is not None and len(model.calls) == 2
              and execution.error["type"] in ("invalid_schema", "invalid_literal", "malformed_json", "invalid_fact_reference",
                                              "invalid_logical_structure"))
    for name, text in (("deep", DEEP), ("5000-digit integer", BIG_INT)):
        model = gt.Script(text, text)
        outcome = raised(lambda: ground_constraint(gt.BASIC, model=model))
        check(f"B1 Grounder reader: a {name} reply is malformed_json, retried once",
              outcome is None and ground_constraint(gt.BASIC, model=gt.Script(text, text)).error["type"] == "malformed_json"
              and len(model.calls) == 2)
    for name, text in (("deep", DEEP), ("5000-digit integer", BIG_INT), ("kind list", '{"constraints": [{"text": [], '
                                                                                   '"logical_operator": []}]}')):
        outcome = raised(lambda t=text: parse_decomposition(t, requirement="Every Book must have an author."))
        check(f"B1 Decomposer reader: a {name} reply is an error value, never an exception", outcome is None)
    import tests.unit.understanding.test_ontology_linker_agent as la
    from text2shacl.understanding.linking.agent import LinkerModelOutputError, build_linker_request, parse_linker_response
    request = build_linker_request(la.mention(), la.CREATOR_AUTHOR, scope_text=la.SCOPE)
    for name, text in (("deep", DEEP), ("5000-digit integer", BIG_INT),
                       ("outcome list", json.dumps({**la.linked("K2"), "outcome": []})),
                       ("candidate_ref dict", json.dumps({**la.linked("K2"), "candidate_ref": {}}))):
        outcome = raised(lambda t=text: parse_linker_response(t, request))
        check(f"B1 Linker reader: a {name} reply is a LinkerModelOutputError", isinstance(outcome, LinkerModelOutputError))
    for name, text in (("deep", DEEP), ("5000-digit integer", BIG_INT),
                       ("kind list", json.dumps({"mentions": [{"text": "Book", "start": 6, "end": 10,
                                                               "expected_kind": []}]}))):
        outcome = raised(lambda t=text: parse_mention_extraction(t, "Every Book", constraint_id="C1"))
        check(f"B1 mention reader: a {name} reply is a MentionExtractionOutputError",
              isinstance(outcome, MentionExtractionOutputError))
    import tests.support.target_selection as ts
    from text2shacl.understanding.target_selection.selector import TargetSelectorOutputError, select_target
    result = ts.linking("Every Book or Loan must have an author.", ts.term("Book", "CLASS", gt.BOOK, gt.CLASS),
                        ts.term("Loan", "CLASS", s.LOAN, gt.CLASS))
    for name, text in (("deep", DEEP), ("5000-digit integer", BIG_INT),
                       ("target_ref list", json.dumps({"target_ref": [], "no_target_reason": None, "rationale": "r"}))):
        outcome = raised(lambda t=text: select_target(result, scope_text="Every Book or Loan must have an author.",
                                                      model=ts.Model(t)))
        check(f"B1 Target Selector reader: a {name} reply is a TargetSelectorOutputError",
              isinstance(outcome, TargetSelectorOutputError))


def _run(run):
    try:
        quiet(run.go)
    except BaseException as exc:  # noqa: BLE001
        return f"RUN ABORTED: {type(exc).__name__}"
    return None


def _details(run):
    return json.dumps(run.result.details, default=str)


def b1_pipeline():
    run = Run(CORE)
    run.models["decomposer"].replies = [DEEP, DEEP]
    aborted = _run(run)
    check("B1 e2e decomposer: deep JSON twice -> a result with a malformed_json decomposition error, 2 calls",
          aborted is None and (run.state.get("system_error") or {}).get("type") == "malformed_json"
          and run.calls("decomposer") == 2)
    run = Run(CORE)
    run.models["decomposer"].replies = [BIG_INT, {"constraints": [{"text": CORE["text"], "logical_operator": None}]}]
    aborted = _run(run)
    check("B1 e2e decomposer: a 5000-digit integer, then a valid reply -> the run goes on (READY)",
          aborted is None and run.result.status == "READY" and run.calls("decomposer") == 2)
    for name, bad in (("deep", DEEP), ("5000-digit integer", BIG_INT)):
        run = Run(CORE, grounder=[lambda m, b=bad: b, CORE["ground"]("C1")])
        aborted = _run(run)
        check(f"B1 e2e grounder with a consultation offered: {name} then valid -> retried, READY",
              aborted is None and run.result.status == "READY" and run.calls("grounder") == 2)
    run = Run(DIRECT).script("direct_synthesizer", DEEP, direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
    aborted = _run(run)
    check("B1 e2e direct synthesizer: deep then valid -> GENERATED after 2 calls, no internal error",
          aborted is None and run.result.valid and run.calls("direct_synthesizer") == 2
          and "internal_synthesizer_error" not in _details(run))
    run = Run(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", DEEP, cases("C1")).script("critic_review", review("C1"))
    aborted = _run(run)
    check("B1 e2e critic cases: deep then valid -> approved after 2 calls", aborted is None and run.result.valid
          and run.calls("critic_cases") == 2 and "internal_critic_error" not in _details(run))
    run = Run(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", BIG_INT, review("C1"))
    aborted = _run(run)
    check("B1 e2e critic review: a 5000-digit integer then valid -> approved after 2 calls",
          aborted is None and run.result.valid and run.calls("critic_review") == 2)
    run = Run(DIRECT).script("direct_synthesizer", direct(UNIVERSAL_QUERY, "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1")) \
        .script("corrector", DEEP, DEEP, DEEP, DEEP, DEEP, DEEP, DEEP, DEEP, DEEP, DEEP)
    aborted = _run(run)
    check("B1 e2e corrector: deep replies are malformed_json, retried, never internal_corrector_error",
          aborted is None and run.calls("corrector") >= 2 and "internal_corrector_error" not in _details(run))
    run = Run(CORE)
    run.models[s.SELECTOR_ROLE] = ScriptedModel(DEEP)
    aborted = _run(run)
    check("B1 e2e Target Selector: a deep reply is contained (T-table), the run finishes", aborted is None)


# -- B1: fuzz of every reader (T9b) ---------------------------------------------------------------------------------

MUTANTS = (None, True, 0, -1, 1.5, "x", "", [], {}, [{}], [[]], [None], {"kind": []})


def _paths(value, prefix=()):
    yield prefix
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _paths(item, prefix + (key,))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _paths(item, prefix + (index,))


def _replace(value, path, new):
    if not path:
        return new
    value = copy.deepcopy(value)
    target = value
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = new
    return value


def mutations(valid):
    for path in _paths(valid):
        if not path:
            continue
        for new in MUTANTS:
            yield path, json.dumps(_replace(valid, path, new))


def b1_fuzz():
    escapes = []
    valid = {"status": "GROUNDED", "expression": {"kind": "LOGICAL", "operator": "AND", "operands": [
        {**gt.cardinality(), "fact_ids": []},
        {"kind": "COMPARISON", "path": [{"property": "A2", "inverse": False}], "operator": ">=",
         "literal": {"text": "1", "datatype": "INTEGER"}}]}}
    for path, text in mutations(valid):
        outcome = raised(lambda t=text: ground_constraint(gt.BASIC, model=gt.Script(t, t)))
        if outcome is not None:
            escapes.append(("grounder", path, type(outcome).__name__))
    gap = {"status": "SEMANTIC_GAP", "gaps": [{"kind": "MISSING_VALUE", "phrase": "author",
                                                "parameter": {"datatype": "INTEGER"},
                                                "proposed_value": {"text": "1", "datatype": "INTEGER", "fact_ids": [],
                                                                   "context_quote": None}, "detail": "d"}]}
    for path, text in mutations(gap):
        outcome = raised(lambda t=text: ground_constraint(gt.BASIC, model=gt.Script(t, t)))
        if outcome is not None:
            escapes.append(("grounder gap", path, type(outcome).__name__))
    decomposition = {"constraints": [{"text": "Every Book must have an author.", "logical_operator": None,
                                      "source_text": "Every Book must have an author."}],
                     "excluded_statements": [{"text": "Every Book", "reason": "NO_CONSTRAINT"}]}
    for path, text in mutations(decomposition):
        outcome = raised(lambda t=text: parse_decomposition(t, requirement="Every Book must have an author."))
        if outcome is not None:
            escapes.append(("decomposer", path, type(outcome).__name__))
    import tests.unit.understanding.test_ontology_linker_agent as la
    from text2shacl.understanding.linking.agent import LinkerModelOutputError, build_linker_request, parse_linker_response
    request = build_linker_request(la.mention(), la.CREATOR_AUTHOR, scope_text=la.SCOPE)
    for path, text in mutations(la.linked("K2")):
        outcome = raised(lambda t=text: parse_linker_response(t, request))
        if outcome is not None and not isinstance(outcome, LinkerModelOutputError):
            escapes.append(("linker", path, type(outcome).__name__))
    mentions = {"mentions": [{"text": "Book", "start": 6, "end": 10, "expected_kind": "CLASS"}]}
    for path, text in mutations(mentions):
        outcome = raised(lambda t=text: parse_mention_extraction(t, "Every Book", constraint_id="C1"))
        if outcome is not None and not isinstance(outcome, MentionExtractionOutputError):
            escapes.append(("mention", path, type(outcome).__name__))
    check(f"B1 fuzz (T9b): no single-field type mutation of a valid reply escapes a reader "
          f"({len(escapes)} escape(s): {escapes[:4]})", not escapes)


# -- B1: static guard (T10) -----------------------------------------------------------------------------------------

# json.loads sites that never read a model reply: an HTTP request body, a run configuration line, a file of
# supplementary values, a packaged prompt, a local JSON-LD ontology file and an ontology-store manifest (2026-12-03);
# the vector index's own manifest / rows / texts files, written by Text2SHACL (2026-12-04,; text2shacl.ontology.embeddings).
# read_jsonl decodes framework-written JSONL record envelopes, never a raw model reply.
# The HTTP service (2026-12-09): its database rows, job payloads, persisted run records and checkpoints, trace files
# and the administrator's ontology manifest are written by the framework or the administrator; reviews.resolve
# decodes a person's typed HITL answer. The trace recorder's _publish round-trips its own record. None is a model
# reply. (The retired api/http.py entry is gone with that module.)
NOT_MODEL_CONTENT = {("runtime/persistence/records.py", "read_jsonl"), ("config/loader.py", None),
                     ("ontology/manifest.py", "load_ontology_manifest"), ("runtime/tracing/recorder.py", "_publish"),
                     ("service/events.py", "finish_segment"), ("service/events.py", "read"),
                     ("service/events.py", "terminal_seq"), ("service/events.py", "add_following"),
                     ("service/executor.py", "payload"),
                     ("service/executor.py", "run"), ("service/manager.py", "recovered_stop"),
                     ("service/results.py", "items"), ("service/results.py", "phase"), ("service/results.py", "result"),
                     ("service/reviews.py", "pending"), ("service/reviews.py", "resolve"),
                     ("understanding/grounding/supplementary_values.py", None),
                     ("composition/review_agent.py", "__init__"),
                     ("ontology/loader.py", None), ("ontology/store.py", None),
                     ("ontology/embeddings/vector_index.py", "_load"),
                     # a demonstrations configuration file (few_shot), read once at load: no model content
                     ("inference/demonstrations.py", "load_demonstrations"),
                     # a distributed vector index's own manifest, checked before it is installed
                     ("ontology/embeddings/vector_index.py", "import_vector_index"),
                     # run records written by the framework: the private store and the public export
                     ("runtime/persistence/readers.py", "read_object"),
                     ("runtime/persistence/publication.py", "publish"),
                     # the service's own job payload, a person's typed answer and its own batch result
                     ("service/executor.py", "_run"),
                     # the terminal progress view: a detached copy (dumps then loads) of the framework's own trace
                     # events, handed to the progress observer; it never reads a model reply
                     ("runtime/progress.py", "_detached")}
# Every reader of a model reply, which must decode through the shared decoder.
READERS = {"inference/agent_io.py": "json_reply",
           "understanding/context/consultation.py": "_json_object",
           "understanding/linking/agent.py": "_reply_object", "understanding/linking/mention_extractor.py": "_reply_object",
           "understanding/target_selection/selector.py": "parse_target_selector_response",
           "understanding/grounding/grounder.py": "parse", "understanding/linking/decision.py": "best_effort_link"}


def _functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _calls(node, name):
    return [c for c in ast.walk(node) if isinstance(c, ast.Call) and (
        isinstance(c.func, ast.Attribute) and c.func.attr == name or isinstance(c.func, ast.Name) and c.func.id == name)]


def b1_static():
    root = REPO / "src" / "text2shacl"
    offenders = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if relative == "inference/calls/output.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        loads = [c for c in _calls(tree, "loads") if isinstance(c.func, ast.Attribute)
                 and isinstance(c.func.value, ast.Name) and c.func.value.id == "json"]
        loads += [c for c in ast.walk(tree) if isinstance(c, ast.ImportFrom) and c.module == "json"
                  and any(a.name == "loads" for a in c.names)]
        if not loads:
            continue
        owners = {fn.name for fn in _functions(tree) for c in loads if c in list(ast.walk(fn))}
        allowed = (relative, None) in NOT_MODEL_CONTENT or all((relative, o) in NOT_MODEL_CONTENT for o in owners) and owners
        if not allowed:
            offenders.append(f"{relative}:{sorted(owners)}")
    check(f"B1 static (T10): json.loads reads model content only inside decode_model_json ({offenders})", not offenders)
    missing = []
    for relative, function in READERS.items():
        tree = ast.parse((root / relative).read_text(encoding="utf-8"))
        found = [fn for fn in _functions(tree) if fn.name == function]
        if not found or not any(_calls(fn, "decode_model_json") for fn in found):
            missing.append(f"{relative}:{function}")
    check(f"B1 static (T10): every model-reply reader decodes through decode_model_json ({missing})", not missing)


# -- B5: the validator's work is bounded ---------------------------------------------------------------------------

def b5_validator():
    import itertools
    import time
    import tests.unit.generation.test_constraint_validator as v
    import text2shacl.semantic_ir.semantics as sv
    limit_values = getattr(sv, "MAX_WITNESS_VALUES", None)
    limit_string = getattr(sv, "MAX_WITNESS_STRING", None)
    check("B5: the witness limits are 64 values and 4096 characters", (limit_values, limit_string) == (64, 4096))

    consumed = []

    class Counting:
        """itertools as the case builder sees it, counting every product tuple it yields."""

        def __getattr__(self, name):
            return getattr(itertools, name)

        @staticmethod
        def product(*iterables, **kwargs):
            for item in itertools.product(*iterables, **kwargs):
                consumed.append(1)
                yield item

    original, sv.itertools = sv.itertools, Counting()
    try:
        wide = v.node("LOGICAL", operator="AND", operands=[v.card(f"p{n}", low=1) for n in range(9)])
        started = time.perf_counter()
        cases = sv.generate_semantic_cases(v.semantic(wide), v.BOOK_TARGET)
        elapsed = time.perf_counter() - started
    finally:
        sv.itertools = original
    check(f"B5: an AND of 9 operands never enumerates its product ({len(consumed)} tuples, {elapsed:.1f}s); "
          f"cases are still built", not consumed and cases["cases"])
    small = v.node("LOGICAL", operator="AND", operands=[v.card("p", low=1), v.card("q", low=1)])
    consumed.clear()
    sv.itertools = Counting()
    try:
        small_cases = sv.generate_semantic_cases(v.semantic(small), v.BOOK_TARGET)["cases"]
    finally:
        sv.itertools = original
    check(f"B5: a small product (<= 27) is still enumerated in full, as before ({len(consumed)} tuples)",
          0 < len(consumed) <= 27 and small_cases)

    def witness(expression):
        try:
            result = sv.generate_semantic_cases(v.semantic(expression), v.BOOK_TARGET)
        except BaseException as exc:  # noqa: BLE001 - RED before B5: the allocation itself
            return {"cases": [], "limitations": []}, [f"RAISED {type(exc).__name__}"]
        return result, [l["code"] for l in result["limitations"]]

    result, codes = witness(v.card("p", low=63))
    check("B5: min_count 63 needs 64 witness values: built, no limitation",
          not codes and any(len(c["data_graph"]) >= 64 for c in result["cases"]))
    result, codes = witness(v.card("p", low=64))
    check("B5: min_count 64 needs 65 witness values: a witness_limit limitation, no 65-value case",
          codes == ["witness_limit"] and all(len(c["data_graph"]) < 65 + 5 for c in result["cases"]))
    started = time.perf_counter()
    result, codes = witness(v.card("p", low=10 ** 9))
    check("B5: min_count 10^9 is bounded (no allocation): a limitation, fast",
          codes == ["witness_limit"] and time.perf_counter() - started < 5)
    string = lambda **bounds: v.node("STRING_FORM", path=v.path("p"), **bounds)  # noqa: E731
    result, codes = witness(string(max_length=4095))
    longest = max((len(str(o)) for c in result["cases"] for _, _, o in c["data_graph"]), default=0)
    check("B5: max_length 4095 needs a 4096-character witness: built, no limitation", not codes and longest == 4096)
    result, codes = witness(string(max_length=4096))
    longest = max((len(str(o)) for c in result["cases"] for _, _, o in c["data_graph"]), default=0)
    check("B5: max_length 4096 needs a 4097-character witness: a witness_limit limitation, nothing longer than 4096",
          codes == ["witness_limit"] and longest <= 4096)
    started = time.perf_counter()
    result, codes = witness(string(min_length=10 ** 8))
    check("B5: min_length 10^8 is bounded: a limitation, fast", codes == ["witness_limit"]
          and time.perf_counter() - started < 5)
    report, _ = witness(v.card("p", low=10 ** 9))
    check("B5: a witness limitation is a coverage limitation, never a semantic mismatch: its cases still have expected "
          "outcomes from the IR", all("expected_conforms" in c for c in report["cases"]))


def b5_pipeline():
    text = "Every Book must have at least 100 authors."
    kit = {"text": text, "links": (("Book", "CLASS", s.BOOK, s.CLASS), ("authors", "PROPERTY", s.AUTHOR, s.OBJECT)),
           "ground": s.grounded(lambda m: {"kind": "CARDINALITY", "path": [s.step(m, "author")], "min_count": 100})}
    run = Run(kit)
    aborted = _run(run)
    validate = [e for e in run.events("validate")] if not aborted else []
    item = next(c for c in run.result.details["contributions"] if c["constraint_id"] == "C1") if aborted is None else {}
    check("B5 e2e: witness limits are offline only; an exactly regenerated cardinality is approved",
          aborted is None and [e["outcome"] for e in validate][:1] == ["VALID"]
          and run.result.status == "READY" and item.get("generation_mode") == "COMPILED_CORE"
          and run.entry("C1").get("assurance") == "COMPILED_FROM_IR")

# -- B2: values are anchored to the requirement --------------------------------------------------------------------

def _with_requirement(text, requirement, *terms):
    """A grounding input whose constraint text (the Decomposer's) differs from its source requirement."""
    from text2shacl.understanding.grounding.grounding_input import build_constraint_grounding_input
    from text2shacl.understanding.target_selection.result import constraint_target_selection
    from text2shacl.understanding.target_selection.selector import select_target
    import tests.support.target_selection as ts
    result = ts.linking(text, *terms)
    selection = constraint_target_selection("C1", select_target(result, scope_text=text, model=ts.Model(ts.pick("T1"))))
    constraint = {"constraint_id": "C1", "source_requirement": requirement, "text": text, "logical_operator": None}
    return build_constraint_grounding_input(constraint=constraint, linking_result=result, target_selection=selection,
                                            configured_terms=list(selection["configured_terms"]))


BOOK_TERM = lambda: gt.term("Book", "CLASS", gt.BOOK, gt.CLASS)  # noqa: E731


def _grounded(value, reply, **kwargs):
    model = gt.Script(reply, reply)
    execution = ground_constraint(value, model=model, **kwargs)
    return execution, (execution.error or {}).get("type")


def b2_grounder():
    authors = lambda text: gt.term("authors", "PROPERTY", gt.AUTHOR, gt.OBJECT)  # noqa: E731
    card = lambda n: gt.grounded(gt.cardinality(minimum=n))  # noqa: E731
    value = _with_requirement("Every Book must have at least ten authors.", "Every Book must have authors.",
                              BOOK_TERM(), authors(None))
    check("B2a: a count the Decomposer wrote in words but the requirement never states is refused (invalid_literal)",
          _grounded(value, card(10))[1] == "invalid_literal")
    value = _with_requirement("Every Book must have at least 10 authors.", "Every Book must have authors.",
                              BOOK_TERM(), authors(None))
    check("B2a: the same count in digits is refused", _grounded(value, card(10))[1] == "invalid_literal")
    value = _with_requirement("Every Book must have at least 10 authors.", "Every Book must have at least ten authors.",
                              BOOK_TERM(), authors(None))
    check("B2a: a paraphrase of a written value (ten -> 10) is accepted", _grounded(value, card(10))[1] is None)
    value = _with_requirement("Every Book must have at least 1 author.", "Every Book must have an author.",
                              BOOK_TERM(), gt.term("author", "PROPERTY", gt.AUTHOR, gt.OBJECT))
    check("B2a: 'an author' -> 'at least 1 author' stays free (counts 0 and 1 need no writing)",
          _grounded(value, card(1))[1] is None)
    pages = gt.term("pages", "PROPERTY", gt.PAGES, gt.DATATYPE)
    compare = lambda n: gt.grounded({"kind": "COMPARISON", "path": [{"property": "A2"}], "operator": "<=",  # noqa: E731
                                     "literal": {"text": n, "datatype": "INTEGER"}})
    value = _with_requirement("Every Book must have at most 10 pages.", "Every Book must have between 1 and 10 pages.",
                              BOOK_TERM(), pages)
    check("B2a: a split of 'between 1 and 10' keeps its written bound (10 accepted)", _grounded(value, compare("10"))[1] is None)
    value = _with_requirement("Every Book must have at most 100 pages.", "Every Book must have few pages.",
                              BOOK_TERM(), pages)
    check("B2a: a literal only the Decomposer wrote (100) is refused", _grounded(value, compare("100"))[1] == "invalid_literal")
    check("B2a: an explicit human / configured value (a resolved value) still authorizes it",
          _grounded(value, compare("100"), resolved_values=[{"lexical_form": "100", "datatype": "INTEGER"}])[1] is None)
    string = gt.grounded({"kind": "VALUE_IN", "path": [{"property": "A2"}],
                          "values": [{"text": "draft", "datatype": "STRING"}]})
    status = gt.term("status", "PROPERTY", gt.PAGES, gt.DATATYPE)
    value = _with_requirement("Every Book must have the status draft.", "Every Book must have a status.",
                              BOOK_TERM(), status)
    check("B2a: a string literal only the Decomposer wrote is refused", _grounded(value, string)[1] == "invalid_literal")
    value = _with_requirement("Every Book must have the status draft.", "A Book's status must be draft.",
                              BOOK_TERM(), status)
    check("B2a: a string the requirement writes is accepted", _grounded(value, string)[1] is None)


def b2_complex_condition():
    from text2shacl.generation.sparql.inspection import semantic_query_issues
    from text2shacl.generation.direct_sparql.synthesis import query_evidence
    query = f"SELECT $this WHERE {{ $this <{gt.PAGES}> ?p . FILTER(?p < 100) }}"
    condition = {"kind": "COMPLEX_CONDITION", "condition_text": "Book pages must be at least 100",
                 "mentioned_properties": [gt.PAGES], "mentioned_entities": []}

    def issues(requirement, node):
        evidence = query_evidence(texts=(requirement,), meaning={"expression": node})
        return semantic_query_issues(query, **evidence)
    check("B2c: COMPLEX_CONDITION prose stating 100 does not authorize the literal 100 in a query",
          "query_literals_accounted" in issues("Every Book must have pages.", condition))
    listed = {**condition, "values": [{"lexical_form": "100", "datatype": "INTEGER"}]}
    check("B2c: a structured, validated value of the meaning does authorize it",
          "query_literals_accounted" not in issues("Every Book must have pages.", listed))
    check("B2c: the requirement writing 100 authorizes it", "query_literals_accounted" not in issues(
        "Every Book must have at least 100 pages.", condition))
    # DIRECT names its unrepresentable feature, stated by the constraint's own words.
    unique = gt.grounding_input("Every Book must have an author unique across all books.", BOOK_TERM(),
                                gt.term("author", "PROPERTY", gt.AUTHOR, gt.OBJECT))
    check("B2c: COMPLEX_CONDITION prose stays free: a condition stating an unwritten number is still a valid reading",
          _grounded(unique, {"status": "DIRECT_SYNTHESIS_REQUIRED", "reason_code": "unsupported_semantics",
                             "unrepresentable": {"feature": "CROSS_NODE_COMPARISON",
                                                 "phrase": "unique across all books"},
                             "detail": "d", "expression": {"kind": "COMPLEX_CONDITION",
                                                             "condition": "the book has at least 100 authors",
                                                             "mentioned_properties": ["A2"]}})[1] is None)


def b2_context_supported():
    from text2shacl.understanding.grounding.grounder import resolve_gap_value

    def source(text, datatype, quote, context=None):
        gap = {"proposed_value": {"text": text, "datatype": datatype, "fact_ids": [], "context_quote": quote}}
        return resolve_gap_value(gap, domain_context=context if context is not None else quote)[1]
    check("B2d: 10 is not supported by a quote holding 1000", source("10", "INTEGER", "The warehouse has 1000 shelves.")
          == "MODEL_INFERENCE")
    check("B2d: 10 is supported by a quote holding 10", source("10", "INTEGER", "The warehouse has 10 shelves.")
          == "CONTEXT_SUPPORTED")
    check("B2d: 10 is supported by 10.0 (numbers compare by value); -10 is not supported by 10, nor 10 by -10",
          source("10", "INTEGER", "a limit of 10.0 units") == "CONTEXT_SUPPORTED"
          and source("-10", "INTEGER", "a limit of 10 units") == "MODEL_INFERENCE"
          and source("10", "INTEGER", "a limit of -10 units") == "MODEL_INFERENCE")
    check("B2d: 2.5 is supported by 2.5, not by 12.5", source("2.5", "DECIMAL", "rated 2.5 stars") == "CONTEXT_SUPPORTED"
          and source("2.5", "DECIMAL", "rated 12.5 stars") == "MODEL_INFERENCE")
    check("B2d: a string needs a whole-word occurrence: 'draft' not in 'drafts', but in 'a draft copy'",
          source("draft", "STRING", "all drafts") == "MODEL_INFERENCE"
          and source("draft", "STRING", "a draft copy") == "CONTEXT_SUPPORTED")
    check("B2d: a quote absent from the domain context supports nothing",
          source("10", "INTEGER", "has 10 shelves", context="something else") == "MODEL_INFERENCE")


def b2_decomposer():
    import text2shacl.understanding.requirement_decomposer as d
    from text2shacl.understanding.requirement_decomposer import RequirementDecomposerAgent
    check("B2e: the bounds are 64 constraints and 16 classification calls",
          (getattr(d, "MAX_DECOMPOSED_CONSTRAINTS", None), getattr(d, "MAX_UNCOVERED_CLASSIFICATIONS", None)) == (64, 16))
    import itertools
    import string
    words = ["".join(w) for w in itertools.product(string.ascii_lowercase, repeat=3)]
    # Lexically distinct sentences: each is uncovered by the others (token coverage below one half).
    sentences = [f"Every record must contain {words[3 * n]} {words[3 * n + 1]} {words[3 * n + 2]}." for n in range(66)]
    requirement = " ".join(sentences)
    replies = [{"constraints": [{"text": sentences[0], "logical_operator": None}]}]
    replies += [{"constraints": [{"text": sentence, "logical_operator": None}]} for sentence in sentences[1:]]
    model = ScriptedModel(*replies)
    request = s.GenerationRequest(constraint=requirement, ontology=s.ONTOLOGY)
    result = quiet(lambda: RequirementDecomposerAgent(model)({"request": request}))
    constraints, unresolved = result.get("constraints") or [], result.get("unresolved_candidates") or []
    check(f"B2e: one constraint + 65 uncovered sentences -> at most 16 classification calls and 64 constraints "
          f"({len(model.calls) - 1} calls, {len(constraints)} constraints, {len(unresolved)} unresolved)",
          len(model.calls) - 1 <= 16 and len(constraints) <= 64 and len(constraints) + len(unresolved) == 66)
    check("B2e: every constraint has its origin (DECOMPOSITION or UNCOVERED_SENTENCE)",
          constraints and constraints[0].get("origin") == "DECOMPOSITION"
          and all(c.get("origin") == "UNCOVERED_SENTENCE" for c in constraints[1:]))
    many = {"constraints": [{"text": sentence, "logical_operator": None} for sentence in sentences[:65]]}
    pairs, error = parse_decomposition(json.dumps(many), requirement=requirement)
    check("B2e: a main reply of 65 constraints is invalid_schema (retried)", (error or {}).get("type") == "invalid_schema")
    pairs, error = parse_decomposition(json.dumps({"constraints": many["constraints"][:64]}), requirement=requirement)
    check("B2e: 64 constraints are accepted", error is None and len(pairs) == 64)


# -- B3: content-derived gap identity -------------------------------------------------------------------------------

LONG = "the adequate minimum number of printed pages required for every single edition of the book in the catalogue"


def _gaps(value, reply, **kwargs):
    execution = ground_constraint(value, model=gt.Script(reply, reply), **kwargs)
    return (execution.outcome or {}).get("gaps") or [], execution


def _value_gap(phrase, datatype="INTEGER", text="100"):
    return {"kind": "MISSING_VALUE", "phrase": phrase, "parameter": {"datatype": datatype},
            "proposed_value": {"text": text, "datatype": datatype, "fact_ids": [], "context_quote": None}, "detail": "d"}


def b3_identity():
    from text2shacl.understanding.grounding.semantic_completion import gap_fingerprint, gap_id, validate_semantic_gap
    text = f"Every Book must have {LONG} alpha and {LONG} omega."
    value = gt.grounding_input(text, BOOK_TERM(), gt.term("pages", "PROPERTY", gt.PAGES, gt.DATATYPE))
    alpha, omega = _value_gap(LONG + " alpha"), _value_gap(LONG + " omega")
    gaps, _ = _gaps(value, {"status": "SEMANTIC_GAP", "gaps": [alpha, omega]})
    first, _ = _gaps(value, {"status": "SEMANTIC_GAP", "gaps": [alpha]})
    second, _ = _gaps(value, {"status": "SEMANTIC_GAP", "gaps": [omega]})
    check("B3: two phrases sharing their first 80 characters, each alone in its reading, get distinct gap ids and "
          "fingerprints (a clarification of one can never select the other)",
          len(first) == len(second) == 1 and first[0]["gap_id"] != second[0]["gap_id"]
          and gap_fingerprint(first[0]) != gap_fingerprint(second[0]))
    swapped, _ = _gaps(value, {"status": "SEMANTIC_GAP", "gaps": [omega, alpha]})
    check("B3: the same gaps in another order keep their ids (no position in the identity)",
          len(gaps) == 2 and {g["phrase"]: (g["gap_id"], gap_fingerprint(g)) for g in gaps}
          == {g["phrase"]: (g["gap_id"], gap_fingerprint(g)) for g in swapped}
          and {g["phrase"]: g["gap_id"] for g in first} == {g["phrase"]: g["gap_id"] for g in gaps if g in gaps[:1]})
    again, _ = _gaps(value, {"status": "SEMANTIC_GAP", "gaps": [alpha, omega]})
    check("B3: the same gap reconstructed by another reading has the same id",
          [g["gap_id"] for g in again] == [g["gap_id"] for g in gaps])
    def keyed():
        try:
            return (gap_id("C1", "MISSING_TERM", phrase="code", role="property")
                    != gap_id("C1", "MISSING_TERM", phrase="code", role="class")
                    and gap_id("C1", "MISSING_VALUE", phrase="code", parameter={"datatype": "INTEGER"})
                    != gap_id("C1", "MISSING_VALUE", phrase="code", parameter={"datatype": "STRING"}))
        except TypeError:  # RED before B3: no such keys
            return False
    check("B3: the same phrase in another role or datatype is another gap", keyed())
    check("B3: a mention gap keeps its mention identity", gap_id("C1", "MISSING_TERM", mention_id="C1.M2")
          == "G:C1:MISSING_TERM:C1.M2")
    tampered = {**gaps[0], "gap_id": gaps[1]["gap_id"]} if len(gaps) == 2 else {}
    check("B3: validate_semantic_gap recomputes the id: a gap carrying another gap's id is refused",
          len(gaps) == 2 and raised(lambda: validate_semantic_gap(gaps[0], constraint_text=text)) is None
          and isinstance(raised(lambda: validate_semantic_gap(tampered, constraint_text=text)), ValueError))
    dup, _ = _gaps(value, {"status": "SEMANTIC_GAP", "gaps": [alpha, dict(alpha)]})
    check("B3: the same question twice in one reply is one gap", len(dup) == 1)


def b3_consolidated():
    from text2shacl.understanding.grounding.grounder import grounding_evidence
    age = gt.EX + "age"
    # Every alternative is a reading of the constraint's own words, so they state the bounds read here.
    value = gt.grounding_input("Every Book must have at most one author and no age.", BOOK_TERM(),
                               gt.term("author", "PROPERTY", gt.AUTHOR, gt.OBJECT),
                               gt.term("age", "PROPERTY", age, gt.DATATYPE))
    evidence = grounding_evidence({"entities": [gt.entity(gt.BOOK, "Class"), gt.entity(gt.AUTHOR, "ObjectProperty"),
                                                gt.entity(age, "DatatypeProperty")],
                                   "facts": [gt.fact("C1.F1", "DOMAIN", gt.AUTHOR, gt.BOOK),
                                             gt.fact("C1.F2", "DOMAIN", age, gt.PERSON)]})
    card = lambda ref, **bounds: {"kind": "CARDINALITY", "path": [{"property": ref}], **bounds}  # noqa: E731
    ambiguous = lambda *expressions: {"kind": "AMBIGUOUS_INTERPRETATION", "detail": "d",  # noqa: E731
                                      "alternatives": [{"summary": f"s{n}", "expression": e}
                                                       for n, e in enumerate(expressions)]}
    reply = {"status": "SEMANTIC_GAP", "gaps": [
        ambiguous(card("A2", min_count=1), card("A2", max_count=1)),   # stays ambiguous
        ambiguous(card("A2", min_count=1), card("A3", min_count=1)),   # age's domain is Person: settles on author
        ambiguous(card("A2", max_count=0), card("A3", max_count=0))]}  # settles on another reading
    gaps, execution = _gaps(value, reply, evidence=evidence)
    ids = [g["gap_id"] for g in gaps]
    check(f"B3: a reported ambiguity and the code-consolidated one never share an id ({len(gaps)} gaps, "
          f"{len(set(ids))} ids, error {execution.error})", len(gaps) == 2 and len(set(ids)) == 2)


def b3_pipeline():
    import dataclasses
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    from text2shacl.workflows.base import SemanticClarificationInput
    from text2shacl.understanding.grounding.semantic_completion import gap_id
    text = f"Every Book must have {LONG} alpha and {LONG} omega pages."
    links = (("pages", "PROPERTY", s.PAGES, s.DATATYPE),)
    alpha = gap_id("C1", "MISSING_VALUE", phrase=LONG + " alpha", **(
        {"parameter": {"datatype": "INTEGER"}} if "parameter" in gap_id.__code__.co_varnames else {}))
    # A person answered the alpha gap (its id selects it); the reading now reports only the omega gap.
    run = Run(p.book(text, *links), grounder=[{"status": "SEMANTIC_GAP", "gaps": [_value_gap(LONG + " omega", text="200")]},
                                              lambda m: p.compared(m, "200")])
    run.request = dataclasses.replace(run.request, semantic_clarifications=(SemanticClarificationInput(
        kind="VALUE", selector={"gap_id": alpha}, answer={"lexical_form": "100", "datatype": "INTEGER"},
        constraint_id="C1"),))
    aborted = _run(run)
    second = gt.json.loads(run.models["grounder"].calls[1][1]["content"][len("INPUT\n"):]) \
        if not aborted and len(run.models["grounder"].calls) > 1 else {}
    resolved = [v.get("lexical_form") for v in second.get("resolved_values") or []]
    check(f"B3 e2e: an answer selecting the alpha gap by id is never applied to the omega gap of a later reading "
          f"(resolved for the next reading: {resolved})", aborted is None and "100" not in resolved)


# -- B4: interpretation options are described by code ---------------------------------------------------------------

def b4_options():
    import tests.integration.workflows.test_generalized_hitl as h
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    from text2shacl.runtime.human_interaction import semantic_gap_interaction
    code = s.EX + "code"

    def misleading(messages):
        prop = p.property_ref(messages)
        # The summaries are swapped: the first says "inverse" over the forward reading.
        return {"status": "SEMANTIC_GAP", "gaps": [{"kind": "AMBIGUOUS_INTERPRETATION", "detail": "direction",
                "alternatives": [{"summary": "inverse (each code points to a Book)", "expression": {
                    "kind": "CARDINALITY", "min_count": 1, "path": [{"property": prop, "inverse": False}]}},
                                 {"summary": "forward", "expression": {"kind": "CARDINALITY", "min_count": 1,
                                                                       "path": [{"property": prop, "inverse": True}]}}]}]}
    kit = p.book("Every Book must have a code.", ("code", "PROPERTY", code, s.DATATYPE))
    run = quiet(lambda: h.hitl(Run(kit, ontology=p.EXTRA, grounder=[misleading])))
    request = h.pending(run) or {}
    options = request.get("options") or []
    labels = [o.get("label") or "" for o in options]
    check(f"B4: each choose_interpretation option is labelled by code from its bound expression ({labels})",
          request.get("request_type") == "choose_interpretation" and len(options) == 2
          and "CARDINALITY" in labels[0] and "code" in labels[0] and "^" not in labels[0]
          and "^" in labels[1] and "inverse" not in labels[0])
    check("B4: the model's summary is only supplementary wording (in description, marked as the model's)",
          [o.get("description") for o in options] == ["Model wording: inverse (each code points to a Book)",
                                                      "Model wording: forward"])
    bindings = (run.state.get("pending_interaction") or {}).get("bindings") or {}
    gap = next((g for g in run.state.get("semantic_gaps") or [] if g["kind"] == "AMBIGUOUS_INTERPRETATION"), None)
    check("B4: H1 is bound to the forward expression whatever its summary says (binding by code)",
          gap is not None and bindings.get("H1", {}).get("expression_sha256")
          == gap["alternatives"][0]["expression_sha256"]
          and gap["alternatives"][0]["expression"]["path"]["steps"][0]["inverse"] is False)
    again = quiet(lambda: h.hitl(Run(kit, ontology=p.EXTRA, grounder=[misleading])))
    check("B4: the same interpretation is described the same way (deterministic)",
          [o["label"] for o in (h.pending(again) or {}).get("options") or []] == labels)
    if gap is not None:
        bare = dict(gap, alternatives=[dict(a, summary="x") for a in gap["alternatives"]])
        built = semantic_gap_interaction("run-x", 1, {"constraint_id": "C1", "text": "Every Book must have a code."},
                                         bare)
        check("B4: an uninformative summary leaves the option understandable (the label is the code's)",
              [o["label"] for o in built["request"]["options"]] == labels)
    result, final = quiet(lambda: run.system.resume_with_interaction(run.state, {
        "interaction_id": request["interaction_id"], "action": "select", "option_id": "H1", "note": None}))
    meaning = next((g["semantic_constraint"] for g in final.get("semantic_groundings") or [] if g["semantic_constraint"]),
                   None)
    check("B4: selecting H1 applies exactly its structured interpretation (forward), not the summary's",
          meaning is not None and meaning["expression"]["path"]["steps"][0]["inverse"] is False)


# -- tests added by the mutation campaign (each kills a mutant that survived the first run) -------------------------

def mutation_gaps():
    reply = {"status": "GROUNDED", "expression": gt.cardinality(), "immaterial_mentions": [{}]}
    model = gt.Script(reply, reply)
    outcome = raised(lambda: ground_constraint(gt.BASIC, model=model))
    check("M: a Grounder reply whose only defect reaches the reader guard (immaterial_mentions: [{}]) is invalid_schema "
          "READER_EXCEPTION, retried", outcome is None and len(model.calls) == 2 and ground_constraint(
              gt.BASIC, model=gt.Script(reply, reply)).error["type"] == "invalid_schema")
    import tests.support.target_selection as ts
    from text2shacl.understanding.target_selection.selector import TargetSelectorOutputError, select_target
    result = ts.linking("Every Book or Loan must have an author.", ts.term("Book", "CLASS", gt.BOOK, gt.CLASS),
                        ts.term("Loan", "CLASS", s.LOAN, gt.CLASS))
    reply = json.dumps({"target_ref": None, "no_target_reason": "ambiguous_focus", "rationale": "r", "best_ref": []})
    outcome = raised(lambda: select_target(result, scope_text="Every Book or Loan must have an author.",
                                           model=ts.Model(reply)))
    check("M: a Target Selector reply with best_ref: [] is a TargetSelectorOutputError (decorator guard), not a "
          f"{type(outcome).__name__}", isinstance(outcome, TargetSelectorOutputError))
    import itertools
    import string
    from text2shacl.understanding.requirement_decomposer import RequirementDecomposerAgent
    words = ["".join(w) for w in itertools.product(string.ascii_lowercase, repeat=3)]
    sentences = [f"Every record must contain {words[3 * n]} {words[3 * n + 1]} {words[3 * n + 2]}." for n in range(70)]
    main = {"constraints": [{"text": sentence, "logical_operator": None} for sentence in sentences[:60]]}
    classified = [{"constraints": [{"text": sentence, "logical_operator": None}]} for sentence in sentences[60:]]
    model = ScriptedModel(main, *classified)
    request = s.GenerationRequest(constraint=" ".join(sentences), ontology=s.ONTOLOGY)
    out = quiet(lambda: RequirementDecomposerAgent(model)({"request": request}))
    check(f"M: 60 constraints then 10 uncovered sentences: the accumulated list stops at 64 "
          f"({len(out['constraints'])} constraints, {len(out['unresolved_candidates'])} unresolved)",
          len(out["constraints"]) == 64 and len(out["unresolved_candidates"]) == 6)
    from text2shacl.understanding.grounding.semantic_completion import gap_fingerprint
    card = lambda **bounds: {"kind": "CARDINALITY", "path": [{"property": "A2"}], **bounds}  # noqa: E731
    first = {"kind": "AMBIGUOUS_INTERPRETATION", "detail": "d", "alternatives": [
        {"summary": "a", "expression": card(min_count=1)}, {"summary": "b", "expression": card(max_count=1)}]}
    swapped = dict(first, alternatives=list(reversed(first["alternatives"])))
    bounded = gt.grounding_input("Every Book must have at most one author.", BOOK_TERM(),
                                 gt.term("author", "PROPERTY", gt.AUTHOR, gt.OBJECT))  # The bound is stated
    one, _ = _gaps(bounded, {"status": "SEMANTIC_GAP", "gaps": [first]})
    two, _ = _gaps(bounded, {"status": "SEMANTIC_GAP", "gaps": [swapped]})
    check("M: the same ambiguity with its alternatives in another order is the same gap (same id) but another "
          "presentation (another fingerprint: a pending answer to the other order is stale)",
          len(one) == len(two) == 1 and one[0]["gap_id"] == two[0]["gap_id"]
          and gap_fingerprint(one[0]) != gap_fingerprint(two[0]))


# -- review of HARDENING B: one regression per confirmed BLOCKER / MAJOR / MINOR -------------------

def _timed(function, seconds=5):
    import signal
    import time

    def alarm(*_):
        raise TimeoutError("too slow")
    previous = signal.signal(signal.SIGALRM, alarm)
    signal.alarm(seconds)
    started = time.perf_counter()
    try:
        return function(), time.perf_counter() - started, None
    except BaseException as exc:  # noqa: BLE001
        return None, time.perf_counter() - started, exc
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def review_findings():
    import tests.unit.generation.test_constraint_validator as v
    import text2shacl.semantic_ir.semantics as sv
    string = lambda pattern: v.node("STRING_FORM", path=v.path("p"), pattern=pattern)  # noqa: E731

    def cases(expression):
        return _timed(lambda: sv.generate_semantic_cases(v.semantic(expression), v.BOOK_TARGET))
    for label, pattern in (("a{5000}", "a{5000}"), ("a{100000000}", "a{100000000}"), ("^((a|a)+){25}$", "^((a|a)+){25}$"),
                           ("333 nested groups", "(" * 333 + "a" + ")" * 333)):
        result, elapsed, exc = cases(string(pattern))
        longest = max((len(str(o)) for c in (result or {}).get("cases", []) for _, _, o in c["data_graph"]), default=0)
        check(f"(BLOCKER): the regex witness for{label} is bounded: a limitation, no exception, fast ({(type(exc).__name__ if exc else 'ok')},{elapsed:.1f}s, longest{longest})",
              exc is None and result["limitations"] and longest <= sv.MAX_WITNESS_STRING)
    result, elapsed, exc = cases(string("[A-Z]{3}-[0-9]+"))
    check("a portable pattern is still tested (no limitation)", exc is None and not result["limitations"])
    # measured as bounded WORK, not wall time: the former 5 s alarm failed on an idle machine (6.7 s) and
    # passed or failed with the load. The work of building a wide AND's cases is counted deterministically (Python
    # and C function calls, sys.setprofile) at two widths: it must grow linearly with the operands (ratio <= 5 for 4x
    # the operands; quadratic work gives ~16, removing the MAX_CASES stop gives 6.5) and stay under a per-operand
    # bound (~6 450 calls per operand today; 12 700 without the stop). The 2600-operand AND is still built, with a
    # generous safety alarm against a hang (not a metric).
    def work(width):
        constraint = v.semantic(v.node("LOGICAL", operator="AND",
                                       operands=[v.card(f"p{n}", low=1) for n in range(width)]))
        calls = [0]

        def count(frame, event, arg):
            if event in ("call", "c_call"):
                calls[0] += 1
        sys.setprofile(count)
        try:
            built = sv.generate_semantic_cases(constraint, v.BOOK_TARGET)
        finally:
            sys.setprofile(None)
        return calls[0], built
    small, _ = work(325)
    large, built = work(1300)
    check(f'(BLOCKER): the work of a wide AND grows linearly with its operands ({large}/{small} calls for 1300/325 operands, ratio{large / small:.2f} <= 5)', large / small <= 5)
    check(f'bounded work per operand ({large / 1300:.0f} calls per operand <= 9000)', large / 1300 <= 9000
          and len(built["cases"]) <= sv.MAX_CASES)
    wide = v.node("LOGICAL", operator="AND", operands=[v.card(f"p{n}", low=1) for n in range(2600)])
    result, elapsed, exc = _timed(lambda: sv.generate_semantic_cases(v.semantic(wide), v.BOOK_TARGET), seconds=120)
    check(f"(BLOCKER): a 2600-operand AND builds at most MAX_CASES cases without error ({(type(exc).__name__ if exc else 'ok')},{elapsed:.1f}s, safety alarm 120 s)",
          exc is None and len(result["cases"]) <= sv.MAX_CASES)
    heavy = v.node("LOGICAL", operator="AND", operands=[v.card(f"p{n}", low=63) for n in range(80)])
    result, elapsed, exc = cases(heavy)
    biggest = max((len(c["data_graph"]) for c in (result or {}).get("cases", [])), default=0)
    check(f'no case holds more than MAX_CASE_TRIPLES triples; the skipped ones are a limitation (biggest{biggest})',
          exc is None and biggest <= getattr(sv, "MAX_CASE_TRIPLES", 0) + 64
          and "witness_limit" in [l["code"] for l in result["limitations"]])
    for label, expression in (("min_count of 4300 nines", v.card("p", low=int("9" * 4300))),
                              ("DATE bound 9999-12-31", v.node("COMPARISON", path=v.path("p"), operator="<",
                                                                right_literal={"lexical_form": "9999-12-31",
                                                                               "datatype": "DATE"})),
                              ("DATE bound 0001-01-01", v.node("COMPARISON", path=v.path("p"), operator=">",
                                                                right_literal={"lexical_form": "0001-01-01",
                                                                               "datatype": "DATE"}))):
        result, elapsed, exc = cases(expression)
        check(f"a{label} is a limitation, never an exception ({(type(exc).__name__ if exc else 'ok')})",
              exc is None and result["limitations"])

    from text2shacl.generation.sparql.inspection import semantic_query_issues
    # is corrected in its own block below (numeric_authority_checks): magnitude authorizes nothing.

    pages = gt.term("pages", "PROPERTY", gt.PAGES, gt.DATATYPE)
    required = lambda text: gt.grounded({"kind": "COMPARISON", "path": [{"property": "A2"}], "operator": "=",  # noqa: E731
                                         "literal": {"text": text, "datatype": "INTEGER"}})
    value = _with_requirement("Every Book must have +10 pages.", "Every Book must have -10 pages.", BOOK_TERM(), pages)
    check("a signed value is a different value (-10 in the requirement never authorizes 10)",
          _grounded(value, required("10"))[1] == "invalid_literal")
    value = _with_requirement("Every Book must have code 1,000 pages.", "Every Book must have code 1,000 pages.",
                              BOOK_TERM(), pages)
    check("a grouped number authorizes its value (1000), never a fragment of it (1)",
          _grounded(value, required("1"))[1] == "invalid_literal" and _grounded(value, required("1000"))[1] is None)

    from text2shacl.understanding.grounding.grounder import resolve_gap_value

    def source(text, quote):
        gap = {"proposed_value": {"text": text, "datatype": "INTEGER", "fact_ids": [], "context_quote": quote}}
        return resolve_gap_value(gap, domain_context=quote)[1]
    check("'10x', '1,000' and a date never support a partial number; '10e3' supports 10000",
          source("10", "10x shelves") == source("1", "1,000 shelves") == source("10", "on 2026-10-03")
          == "MODEL_INFERENCE" and source("10000", "10e3 shelves") == "CONTEXT_SUPPORTED")

    from text2shacl.generation.direct_sparql.synthesis import query_evidence
    evidence = query_evidence(texts=("Every Book must have an author.",))
    query = f"SELECT $this WHERE {{ $this <{gt.AUTHOR}> ?v . }} GROUP BY $this HAVING (COUNT(DISTINCT ?v) < 100)"
    check("the requirement alone does not account for 100", "query_literals_accounted"
          in semantic_query_issues(query, **evidence))
    import inspect
    import text2shacl.generation.direct_sparql.synthesizer as ds
    import text2shacl.generation.hitl_draft_fallback as hd
    check("the direct synthesizer's and the draft's literal evidence never include the constraint text",
          all("texts=(constraint[\"text\"]" not in inspect.getsource(m) for m in (ds, hd)))

    from text2shacl.understanding.grounding.semantic_completion import gap_id
    outcome = raised(lambda: gap_id("C1", "MISSING_VALUE", phrase="x" * 5000))
    check("a code-built gap id over a constraint longer than 1000 characters never raises", outcome is None)

    from text2shacl.runtime.human_interaction import semantic_gap_interaction
    from text2shacl.understanding.grounding.semantic_completion import expression_sha256

    def alternative(n, expression):
        return {"alternative_id": f"I{n}", "summary": "same", "expression": expression,
                "expression_sha256": expression_sha256(expression)}

    def card_on(iri, **bounds):
        return {"kind": "CARDINALITY", "path": {"steps": [{"property_iri": iri, "inverse": False, "mention_id": None,
                                                          "supporting_fact_ids": []}]}, **bounds}
    gap = {"kind": "AMBIGUOUS_INTERPRETATION", "detail": None,
           "alternatives": [alternative(1, card_on("http://one.example/value", min_count=1)),
                            alternative(2, card_on("http://two.example/value", min_count=1))]}
    labels = [o["label"] for o in semantic_gap_interaction("r", 1, {"constraint_id": "C1", "text": "t"}, gap)["request"]["options"]]
    check(f'two properties with the same local name give distinguishable options ({labels})', len(set(labels)) == 2)
    check("... by their full IRIs (readable), not only by a digest",
          "<http://one.example/value>" in labels[0] and "<http://two.example/value>" in labels[1])
    many = lambda last: {"kind": "LOGICAL", "operator": "AND",  # noqa: E731
                         "operands": [card_on(f"http://example.org/p{n}", min_count=1) for n in range(15)]
                         + [card_on("http://example.org/last", min_count=last)]}
    gap = {"kind": "AMBIGUOUS_INTERPRETATION", "detail": None,
           "alternatives": [alternative(1, many(1)), alternative(2, many(2))]}
    labels = [o["label"] for o in semantic_gap_interaction("r", 1, {"constraint_id": "C1", "text": "t"}, gap)["request"]["options"]]
    check("two long interpretations differing only at the end stay distinguishable within 500 characters",
          len(set(labels)) == 2 and all(len(l) <= 500 for l in labels))

    import tests.unit.understanding.test_ontology_linker_agent as la
    from text2shacl.understanding.linking.agent import LinkerModelOutputError, build_linker_request, parse_linker_response
    request = build_linker_request(la.mention(), la.CREATOR_AUTHOR, scope_text=la.SCOPE)
    for label, mapping in (("a lone surrogate", {**la.linked("K2"), "rationale": "\ud800"}),
                           ("a 262145-character rationale", {**la.linked("K2"), "rationale": "x" * 262145})):
        check(f"a mapping reply with{label} meets the decoder's limits (refused)",
              isinstance(raised(lambda m=mapping: parse_linker_response(m, request)), LinkerModelOutputError))
    check("an ordinary mapping reply is still accepted", parse_linker_response(la.linked("K1"), request)
          .candidate_ref == "K1")


def review_retirement():
    """an open gap displaced by another one on the same phrase (another parameter) is disclosed (UNSETTLED_GAP),
    never silently dropped. The branch is reached with an earlier gap still open and the completion rounds spent."""
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    from text2shacl.understanding.grounding.semantic_completion import MAX_COMPLETION_ROUNDS, semantic_gap_id
    links = (("code", "PROPERTY", s.EX + "code", s.DATATYPE),)
    run = Run(p.book("Every Book must have an adequate code.", *links), ontology=p.EXTRA,
              grounder=[p.value_gap("code", text="abc", datatype="STRING"), p.has_property])
    aborted = _run(run)

    def gap(datatype, text):
        value = {"gap_id": None, "constraint_id": "C1", "kind": "MISSING_VALUE", "mention_id": None, "phrase": "code",
                 "role": None, "nominated": [], "parameter": {"datatype": datatype}, "alternatives": [], "detail": "d",
                 "proposed_value": {"text": text, "datatype": datatype, "fact_ids": [], "context_quote": None}}
        value["gap_id"] = semantic_gap_id(value)
        return value
    if aborted:
        check(f'setup ({aborted})', False)
        return
    old, new = gap("INTEGER", "100"), gap("STRING", "abc")
    state = dict(run.state)
    grounding = dict(next(g for g in state["semantic_groundings"] if g["constraint_id"] == "C1"),
                     status="SEMANTIC_GAP", gaps=[new], semantic_constraint=None)
    state.update(semantic_gaps=[old], semantic_groundings=[grounding], semantic_assumptions=[],
                 completion_rounds={"C1": MAX_COMPLETION_ROUNDS})
    system = run.system
    system._settle_targets = lambda current, config: {}  # this branch only
    update = system._resolve_semantic_gaps(state, {"configurable": {
        "agents": system._agents(state["request"], None, state["run_id"]), "recorder": None, "budget": None}})
    unsettled = [a for a in update.get("semantic_assumptions") or [] if a["basis"].get("origin") == "UNSETTLED_GAP"]
    check(f'the open INTEGER gap displaced by a STRING gap on the same phrase is disclosed as UNSETTLED_GAP ({len(unsettled)})', len(unsettled) == 1 and unsettled[0]["gap_id"] == old["gap_id"])


def review_booleans():
    """a boolean only the Decomposer's paraphrase writes is disclosed as an UNWRITTEN_BOOLEAN assumption."""
    import dataclasses
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    text = "Every Book must have the code true."
    links = (("code", "PROPERTY", s.EX + "code", s.DATATYPE),)

    def reading(messages):
        return {"status": "GROUNDED", "expression": {"kind": "REQUIRED_VALUE", "path": [{"property": p.property_ref(messages)}],
                                                     "value": {"text": "true", "datatype": "BOOLEAN"}}}
    run = Run(p.book(text, *links), ontology=p.EXTRA, grounder=[reading])
    run.request = dataclasses.replace(run.request, constraint="Every Book must have a code.")
    aborted = _run(run)
    origins = [a["basis"].get("origin") for a in run.state.get("semantic_assumptions") or []] if not aborted else []
    check(f"a boolean written only in the Decomposer's text is disclosed (UNWRITTEN_BOOLEAN), never READY ({origins},{(run.result.status if not aborted else aborted)})",
          aborted is None and "UNWRITTEN_BOOLEAN" in origins and run.result.status != "READY")


def review_query_evidence():
    """the direct synthesizer's and the HITL draft's literal evidence is the requirement, never the paraphrase."""
    import dataclasses
    import tests.integration.workflows.test_semantic_completion_pipeline as p
    import text2shacl.generation.direct_sparql.synthesizer as ds
    import text2shacl.generation.hitl_draft_fallback as hd
    captured = []

    def capturing(original):
        def query_evidence(**kwargs):
            captured.append(tuple(kwargs.get("texts") or ()))
            return original(**kwargs)
        return query_evidence
    paraphrase = "Every Book must have at least one author whose age is over 18; younger authors are allowed. Really."
    saved = ds.query_evidence, hd.query_evidence
    ds.query_evidence, hd.query_evidence = capturing(saved[0]), capturing(saved[1])
    try:
        run = Run({**DIRECT, "text": paraphrase}).script("direct_synthesizer", direct(EXISTS_QUERY, "C1")) \
            .script("critic_cases", cases("C1")).script("critic_review", review("C1"))
        run.request = dataclasses.replace(run.request, constraint=DIRECT["text"])
        _run(run)
        direct_texts = list(captured)
        captured.clear()
        failing = Run(p.book("Every Book must have a code. Indeed.", ("code", "PROPERTY", s.EX + "code", s.DATATYPE)),
                      ontology=p.EXTRA, grounder=[p.value_gap("code"), p.value_gap("code", text="7")])
        failing.request = dataclasses.replace(failing.request, constraint="Every Book must have a code.")
        _run(failing)
        draft_texts = list(captured) if failing.calls("hitl_draft_fallback") else None
    finally:
        ds.query_evidence, hd.query_evidence = saved
    check(f'direct synthesis reads literals from the requirement only ({direct_texts[:1]})',
          direct_texts and all(paraphrase not in t and DIRECT["text"] in t for t in direct_texts))
    check(f'the HITL draft reads literals from the requirement only ({draft_texts})',
          draft_texts is None or all("Every Book must have a code. Indeed." not in t for t in draft_texts))


# -- numeric magnitude grants no authority (contract correction after HARDENING B) -----------------------------

def numeric_authority_checks():
    from text2shacl.generation.sparql.inspection import semantic_query_issues
    from text2shacl.generation.direct_sparql.synthesis import query_evidence
    filtered = lambda c: f"SELECT $this WHERE {{ $this <{gt.PAGES}> ?v . FILTER(?v < {c}) }}"  # noqa: E731
    counted = lambda c: (f"SELECT $this WHERE {{ OPTIONAL {{ $this <{gt.AUTHOR}> ?v }} }} GROUP BY $this "  # noqa: E731
                         f"HAVING (COUNT(DISTINCT ?v) < {c})")

    def refused(query, **evidence):
        return "query_literals_accounted" in semantic_query_issues(query, **evidence)
    for constant in ("0", "1", "-1", "0.5", "-0.2"):
        check(f'an unsupported{constant} is refused (magnitude authorizes nothing)', refused(filtered(constant)))
    check("a typed small constant is refused too", refused(filtered(f'"-1"^^<{s.XSD}integer>'))
          and refused(filtered(f'"0"^^<{s.XSD}int>')))
    for constant, text in (("0", "at least 0 pages"), ("1", "at most 1 page"), ("-1", "a balance above -1"),
                           ("0.5", "a ratio below 0.5"), ("-0.2", "a delta below -0.2")):
        check(f'{constant} written in the requirement ({text!r}) is accepted',
              not refused(filtered(constant), accounted_texts=[text]))
    check("a number word in the requirement authorizes its value ('at most one page' -> 1)",
          not refused(filtered("1"), accounted_texts=["Every Book has at most one page."]))
    check("signs are values: -1 written never authorizes 1, nor 1 written -1",
          refused(filtered("1"), accounted_texts=["above -1"]) and refused(filtered("-1"), accounted_texts=["above 1"]))
    check("'1,000' and a date authorize neither 1 nor 0", refused(filtered("1"), accounted_texts=["1,000 pages"])
          and refused(filtered("0"), accounted_texts=["1,000 pages"]) and refused(filtered("1"), accounted_texts=["on 2026-01-01"]))
    check("a human or configured value authorizes it", not refused(filtered("0.5"), accounted_values=["0.5"]))
    requirement = "Every Book must have an author."
    meaning = {"expression": {"kind": "CARDINALITY", "path": {"steps": [{"property_iri": gt.AUTHOR, "inverse": False}]},
                              "min_count": 1}}
    check("'an author' -> the validated meaning's min_count 1 authorizes 1 (structured provenance)",
          not refused(counted("1"), **query_evidence(texts=(requirement,), meaning=meaning)))
    check("... and without that meaning the same 1 is refused (not its magnitude)",
          refused(counted("1"), **query_evidence(texts=(requirement,))))
    at_most = {"expression": {"kind": "CARDINALITY", "path": {"steps": [{"property_iri": gt.AUTHOR, "inverse": False}]},
                              "max_count": 1}}
    check("'at most one author' -> max_count 1 authorizes 1",
          not refused(counted("2").replace("< 2", "> 1"), **query_evidence(texts=("At most one author.",), meaning=at_most)))
    prose = {"expression": {"kind": "COMPLEX_CONDITION", "condition_text": "a ratio below 0.5",
                            "mentioned_properties": [gt.PAGES], "mentioned_entities": []}}
    check("COMPLEX_CONDITION prose never authorizes a small number",
          refused(filtered("0.5"), **query_evidence(texts=("Every Book has a ratio.",), meaning=prose)))


def numeric_regression_checks():
    """focused One regression per confirmed MAJOR, and the leading-dot MINOR."""
    from text2shacl.generation.sparql.inspection import semantic_query_issues
    XSD = s.XSD

    def refused(query, **evidence):
        return "query_literals_accounted" in semantic_query_issues(query, **evidence)
    sub = lambda tail: (f"SELECT $this WHERE {{ {{ SELECT $this WHERE {{ $this <{gt.PAGES}> ?v }} {tail} }} }}")  # noqa: E731
    check("an unwritten OFFSET or LIMIT is a number like any other (refused)",
          refused(sub("OFFSET 1")) and refused(sub("LIMIT 2")))
    check("a written one is accepted; an implicit default needs nothing",
          not refused(sub("LIMIT 2"), accounted_texts=["the first 2 pages"]) and not refused(sub("")))
    regex = lambda flags: (f'SELECT $this WHERE {{ $this <{gt.PAGES}> ?v . '  # noqa: E731
                           f'FILTER(REGEX(STR(?v), "A", {flags})) }}')
    check("a REGEX flags expression is visited (its unwritten 1 is refused); a literal flag stays exempt",
          refused(regex('IF(?v < 1, "i", "")'), accounted_values=["A"]) and not refused(regex('"i"'), accounted_values=["A"]))
    signed = f"SELECT $this WHERE {{ $this <{gt.PAGES}> ?v . FILTER(?v < -(+1)) }}"
    check("a chain of unary signs is folded whole: -(+1) is -1, never supplied by a written 1",
          refused(signed, accounted_texts=["above 1"]) and not refused(signed, accounted_texts=["above -1"]))
    typed = f'SELECT $this WHERE {{ $this <{gt.PAGES}> ?v . FILTER(?v < -"1"^^<{XSD}int>) }}'
    check("... for every numeric datatype (-\"1\"^^xsd:int is -1)",
          refused(typed, accounted_texts=["above 1"]) and not refused(typed, accounted_texts=["above -1"]))
    cast = lambda value: (f'SELECT $this WHERE {{ $this <{gt.PAGES}> ?v . '  # noqa: E731
                          f'FILTER(?v < <{XSD}decimal>("{value}")) }}')
    check("a numeric string (a cast's argument) follows the numeric rules: '-1' and '1,000' never supply 1",
          refused(cast("1"), accounted_texts=["above -1"]) and refused(cast("1"), accounted_texts=["1,000 pages"])
          and refused(cast("0"), accounted_texts=["below 0.5"]) and not refused(cast("1"), accounted_texts=["at most 1"]))
    from text2shacl.text.number_words import numeric_tokens
    check("a leading-dot fraction is a number (.5 is 0.5, -.5 is -0.5)",
          [str(t) for t in numeric_tokens("below .5 and above -.5")] == ["0.5", "-0.5"]
          and not refused(f"SELECT $this WHERE {{ $this <{gt.PAGES}> ?v . FILTER(?v < 0.5) }}",
                          accounted_texts=["below .5"]))



def main():
    b1_decoder()
    b1_guard()
    b1_readers()
    b1_pipeline()
    b1_fuzz()
    b1_static()
    b5_validator()
    b5_pipeline()
    b2_grounder()
    b2_complex_condition()
    b2_context_supported()
    b2_decomposer()
    b3_identity()
    b3_consolidated()
    b3_pipeline()
    b4_options()
    mutation_gaps()
    review_findings()
    review_retirement()
    review_booleans()
    review_query_evidence()
    numeric_authority_checks()
    numeric_regression_checks()
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
