"""``text2shacl generate`` / ``resume`` at a terminal: live progress on standard error and, in ``hitl`` mode, the run's
questions asked there and answered through the persisted resume path. Real pseudo-terminals (``pty``) and pipes drive
the commands in a subprocess (``tests/support/cli_terminal_driver.py``); every model is scripted, no network.

    python tests/integration/workflows/test_cli_terminal.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import contextlib
import io
import json
import os
import pty
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time

REPO = str(TEST_ROOT)
DRIVER = os.path.join(REPO, "tests", "support", "cli_terminal_driver.py")

import tests.integration.workflows.test_generalized_hitl as g  # noqa: E402
import tests.integration.workflows.test_review_sensitivity as rs  # noqa: E402
import tests.integration.workflows.test_semantic_completion_pipeline as p  # noqa: E402
import tests.support.workflow as s  # noqa: E402
from tests.support.private_run import private_run  # noqa: E402
from tests.support.workflow import EX, Run  # noqa: E402

from text2shacl.cli_terminal import (  # noqa: E402
    DATATYPES, ProgressPrinter, Style, Terminal, answer_keys, printable, read_answer, show_question, suspended_hint)
from text2shacl.runtime import progress  # noqa: E402
from text2shacl.runtime.human_interaction import (  # noqa: E402
    InteractionRefused, check_interaction_response, validate_interaction_response)
from text2shacl.workflows.full.workflow import FullWorkflow as System  # noqa: E402

CHECKS = []
TMP = tempfile.mkdtemp(prefix="text2shacl-cli-terminal-")
ESC = "\x1b["


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def environment(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "TERM")}
    env.update(PYTHONPATH=os.pathsep.join([os.path.join(REPO, "src"), REPO]), PYTHONDONTWRITEBYTECODE="1",
               TEXT2SHACL_ONTOLOGY_EMBEDDINGS="off", TERM="xterm")
    env.update({k: v for k, v in extra.items() if v is not None})
    return env


def work_dir(name):
    path = os.path.join(TMP, name)
    os.makedirs(path)
    return path


def at_terminal(scenario, work, args, answers=(), env=None, timeout=240):
    """Run the driver with stdin, stdout and stderr on one pseudo-terminal. ``answers``: (what the output must show
    first, what to type then); a byte string types control characters (Ctrl+C, Ctrl+D). Returns (output, exit code)."""
    pid, fd = pty.fork()
    if pid == 0:  # the child: the command, on the terminal's slave side
        # As a terminal's foreground job, Ctrl+C interrupts it, even when this runner was itself started in the
        # background (a non-interactive shell starts background jobs with SIGINT ignored, and exec keeps that).
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        os.execve(sys.executable, [sys.executable, DRIVER, scenario, work, *args], environment(**(env or {})))
    out, pending, deadline = b"", list(answers), time.time() + timeout
    while time.time() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if fd in ready:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
        if pending:
            marker, typed = pending[0]
            text = out.decode("utf-8", "replace")
            if text.count(marker) >= pending_count(answers, pending):
                os.write(fd, typed if isinstance(typed, bytes) else (typed + "\n").encode())
                pending.pop(0)
    else:
        os.kill(pid, 9)
    _, status = os.waitpid(pid, 0)
    os.close(fd)
    return out.decode("utf-8", "replace").replace("\r\n", "\n"), os.waitstatus_to_exitcode(status)


def plain(text):
    """``text`` without its ANSI styles."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def pending_count(answers, pending):
    """How many times the next answer's marker must have been shown: once more than the earlier answers with it."""
    done = list(answers)[:len(answers) - len(pending)]
    return 1 + sum(1 for marker, _ in done if marker == pending[0][0])


def in_pipes(scenario, work, args, env=None, timeout=240):
    """Run the driver on pipes: stdin open and never written (a read would block until the timeout)."""
    process = subprocess.Popen([sys.executable, DRIVER, scenario, work, *args], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment(**(env or {})))
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        out, err = process.communicate()
        return out.decode(), err.decode(), "timeout"
    return out.decode(), err.decode(), process.returncode


def generate(work, *extra):
    return ["generate", "--config", os.path.join(work, "run.yaml"), *extra]


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def files(directory):
    return sorted(os.path.relpath(os.path.join(root, name), directory)
                  for root, _, names in os.walk(directory) for name in names)


# -- the question, answer by answer (real requests from the workflow, the real validation) ------------------------------

def scripted(*lines):
    queue, prompts = list(lines), []

    def read(prompt):
        prompts.append(prompt)
        if not queue:
            raise EOFError
        return queue.pop(0)
    return read, prompts


def answered(request, *lines):
    written = []
    read, prompts = scripted(*lines)
    return read_answer(request, read, written.append, Style(False)), written, prompts


def question_checks():
    target = g.hitl(Run(p.kit("Must have pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE)), grounder=[]))
    term = g.hitl(Run(g.term_kit(), ontology=p.EXTRA, grounder=[p.contact_gap("C1.M2")]))
    value = g.hitl(Run(g.value_kit(), grounder=[p.value_gap("adequate")]))
    reading = g.hitl(Run(p.book("Every Book must be linked by a code.", ("code", "PROPERTY", EX + "code", s.DATATYPE)),
                         ontology=p.EXTRA, grounder=[g._ambiguous]))
    review = rs.mention_hitl()
    runs = {"choose_target": target, "clarify_term": term, "provide_value": value, "choose_interpretation": reading,
            "confirm_review": review}
    check("the five question types come from real runs",
          all(g.pending(run)["request_type"] == kind for kind, run in runs.items()))

    def accepted(run, response):
        try:
            return check_interaction_response(run.state, response)
        except InteractionRefused as exc:
            return exc.code

    response, _, _ = answered(g.pending(target), "1", "")
    decision = accepted(target, response)
    check("choose_target: a number selects that option (its option_id), the real check accepts it",
          response == {"interaction_id": g.pending(target)["interaction_id"], "action": "select",
                       "option_id": g.pending(target)["options"][0]["option_id"], "note": None}
          and decision["action"] == "select" and decision["ref"] is not None)
    response, _, prompts = answered(g.pending(term), "t", EX + "age", "property", "n", "the contact is an age")
    check("clarify_term: t gives a typed term (IRI, role), with a note; accepted",
          response["action"] == "provide" and response["supplied"] == {"term": {"iri": EX + "age", "role": "property"}}
          and response["note"] == "the contact is an age" and accepted(term, response)["action"] == "provide"
          and any("Role" in prompt for prompt in prompts))
    response, _, _ = answered(g.pending(term), "t", EX + "elsewhere", "property", "y", "")
    check("  ... a term outside the ontology says so (external true)",
          response["supplied"]["term"].get("external") is True and validate_interaction_response(response))
    response, _, _ = answered(g.pending(value), "v", "integer", "250", "")
    check("provide_value: v gives a typed value (datatype, lexical form); accepted",
          response["supplied"] == {"value": {"lexical_form": "250", "datatype": "INTEGER"}}
          and accepted(value, response)["action"] == "provide")
    response, _, _ = answered(g.pending(reading), "2", "")
    check("choose_interpretation: a number selects that reading; accepted",
          response["option_id"] == g.pending(reading)["options"][1]["option_id"]
          and accepted(reading, response)["action"] == "select")
    response, _, _ = answered(g.pending(review), "c", "")
    check("confirm_review: c confirms the proposal; accepted", response["action"] == "confirm"
          and accepted(review, response)["action"] == "confirm")
    declines = {kind: accepted(run, answered(g.pending(run), "d", "")[0]) for kind, run in runs.items()
                if "decline" in g.pending(run)["allowed_actions"]}
    check("decline (d) wherever it is offered; accepted", declines and all(
        isinstance(d, dict) and d["action"] == "decline" for d in declines.values()))

    keys = {kind: [key for key, _ in answer_keys(g.pending(run))] for kind, run in runs.items()}
    check("only the offered answers have a key: confirm only at the review checkpoint, a term only where a term is "
          "accepted, a value only where a value is",
          keys["confirm_review"].count("c") == 1 and all("c" not in k for kind, k in keys.items() if kind != "confirm_review")
          and "t" in keys["clarify_term"] and "v" not in keys["clarify_term"]
          and "v" in keys["provide_value"] and "t" not in keys["provide_value"]
          and not any(key in keys["choose_interpretation"] for key in ("t", "v", "c")))
    response, written, _ = answered(g.pending(target), "x", "9", "v", "1", "")
    check("an answer not offered (unknown key, option out of range, a value where none is accepted) is explained and "
          "asked again", response["action"] == "select" and sum("Not an offered answer" in w for w in written) == 3)
    read, _ = scripted("1")
    try:
        read_answer(g.pending(target), read, lambda line: None, Style(False))
        ended = False
    except EOFError:
        ended = True
    check("end of input while answering is EOFError (the caller keeps the run suspended)", ended)

    lexical = {"STRING": "abc", "INTEGER": "-12", "DECIMAL": "1.5", "BOOLEAN": "true", "DATE": "2026-01-31",
               "DATETIME": "2026-01-31T10:00:00"}
    valid = []
    for datatype in DATATYPES:
        response, _, _ = answered(g.pending(value), "v", datatype.lower(), lexical[datatype], "")
        valid.append(validate_interaction_response(response) is response)
    check("every value datatype (STRING, INTEGER, DECIMAL, BOOLEAN, DATE, DATETIME) builds a valid typed answer",
          all(valid) and len(valid) == 6)

    def refusal(response):
        try:
            validate_interaction_response(response)
        except InteractionRefused as exc:
            return exc.code
        return None
    check("a value its datatype does not admit is refused by the real validation (asked again by the CLI)",
          refusal(answered(g.pending(value), "v", "INTEGER", "many", "")[0]) == "invalid_response"
          and refusal(answered(g.pending(value), "v", "NUMBER", "5", "")[0]) == "invalid_response")
    check("a term role outside class/property/individual is refused",
          refusal(answered(g.pending(term), "t", EX + "age", "attribute", "n", "")[0]) == "invalid_response")
    check("a note longer than 2000 characters is refused", refusal(answered(g.pending(target), "1", "x" * 2001)[0])
          == "invalid_response" and refusal(answered(g.pending(target), "1", "x" * 2000)[0]) is None)


def hardening_checks():
    """What comes from files and models cannot drive the terminal; typed answers keep what was typed."""
    target = g.hitl(Run(p.kit("Must have pages.", ("pages", "PROPERTY", s.PAGES, s.DATATYPE)), grounder=[]))
    value = g.hitl(Run(g.value_kit(), grounder=[p.value_gap("adequate")]))
    hostile = "Book\x1b]0;title\x07\x1b[2J\u202eevil\nfake line"
    request = dict(g.pending(target), options=[dict(g.pending(target)["options"][0], label=hostile)])
    request["evidence"] = dict(request["evidence"], constraint_text="Every \x1b[31mBook\x1b[0m")
    out = _Tty()
    terminal = Terminal(stdin=_Tty(), stdout=_Tty(), stderr=out, environ={})
    show_question(terminal.write, terminal.style, request)
    text = out.getvalue()
    own = {match for match in __import__("re").findall(r"\x1b\[[0-9;]*m", text)}
    check("control characters from labels and texts are escaped on the terminal (no OSC, no cursor control, no bidi "
          "override, no injected line), the module's own styles kept", "\x1b]" not in text and "\x1b[2J" not in text
          and "\u202e" not in text and "\\x1b]0;title\\x07" in text and "\\u202e" in text and "\\x0afake line" in text
          and "\x1b[31mBook" not in text and "\\x1b[31mBook" in text
          and own <= {f"\x1b[{code}m" for code in (0, 1, 2, 31, 32, 33, 36)})
    check("  ... and without colour no escape sequence is written at all",
          "\x1b" not in printable(Style(True).bold("x") + hostile, False))
    response, _, _ = answered(g.pending(value), "v", "string", "  two words  ", "")
    check("a STRING value keeps its spaces exactly as typed", response["supplied"]["value"]["lexical_form"] == "  two words  ")
    response, _, _ = answered(g.pending(value), "v", "integer", " 250 ", "")
    check("  ... other datatypes ignore surrounding spaces", response["supplied"]["value"]["lexical_form"] == "250")
    response, written, _ = answered(g.pending(target), "\u00b2", "9" * 40, "1", "")
    check("a non-ASCII digit or an overlong number is asked again, never an error",
          response["action"] == "select" and sum("Not an offered answer" in w for w in written) == 2)
    lines = []
    suspended_hint(lines.append, Style(False), "/tmp/a run; rm -rf x", item="item 1")
    check("the printed resume command quotes the directory and the item",
          any("text2shacl resume '/tmp/a run; rm -rf x' --answer answer.json --item 'item 1'" in line for line in lines))
    check("an empty NO_COLOR keeps colour (no-color.org: only a non-empty value disables it)",
          Terminal(stdout=_Tty(), stderr=_Tty(), environ={"NO_COLOR": ""}).style.enabled)


# -- progress: what is shown, and that it changes nothing ----------------------------------------------------------------

class _Tty(io.StringIO):
    def isatty(self):
        return True


def stream_checks():
    plain = Terminal(stdin=io.StringIO(), stdout=io.StringIO(), stderr=io.StringIO(), environ={})
    check("no terminal: no progress, no questions, no colour", not plain.progress and not plain.interactive
          and not plain.style.enabled)
    piped = Terminal(stdin=_Tty(), stdout=io.StringIO(), stderr=_Tty(), environ={})
    check("standard output not a terminal (captured): no progress, no questions", not piped.progress
          and not piped.interactive)
    shown = Terminal(stdin=io.StringIO(), stdout=_Tty(), stderr=_Tty(), environ={})
    check("standard output and error terminals: progress; input not a terminal: no questions", shown.progress
          and not shown.interactive and shown.style.enabled)
    check("all three terminals: questions too", Terminal(stdin=_Tty(), stdout=_Tty(), stderr=_Tty(), environ={}).interactive)
    check("NO_COLOR (any value) or TERM=dumb: no colour", not Terminal(stdout=_Tty(), stderr=_Tty(),
                                                                       environ={"NO_COLOR": "1"}).style.enabled
          and not Terminal(stdout=_Tty(), stderr=_Tty(), environ={"TERM": "dumb"}).style.enabled)
    check("--verbose without a terminal: progress, still no colour and no questions",
          Terminal(verbose=True, stdin=io.StringIO(), stdout=io.StringIO(), stderr=io.StringIO(), environ={}).progress
          and not Terminal(verbose=True, stdin=io.StringIO(), stdout=io.StringIO(), stderr=io.StringIO(),
                           environ={}).interactive)


def _run_core(observer=None):
    run = Run(s.CORE)
    system = System(run.config, models=run.models, run_id_factory=lambda: run.run_id,
                    ontology_linker_runner_factory=s.builds(run.linker))
    with progress.observing(observer) if observer is not None else contextlib.nullcontext():
        result, state = system.generate_with_state(run.request)
    events = [{k: v for k, v in e.items() if k != "duration_ms"} for e in state["execution_trace"]]
    return result, events, {role: len(model.calls) for role, model in run.models.items() if hasattr(model, "calls")}


def observer_checks():
    views = []
    plain, observed, failing = _run_core(), _run_core(views.append), _run_core(lambda view: 1 / 0)

    def exits(view):
        raise SystemExit(3)

    def interrupts(view):
        raise KeyboardInterrupt
    exiting = _run_core(exits)
    try:
        _run_core(interrupts)
        interrupted = False
    except KeyboardInterrupt:
        interrupted = True
    check("an observer raising SystemExit is detached like any failure; Ctrl+C during a progress line still "
          "interrupts the run", (exiting[0].status, exiting[1], exiting[2]) == (plain[0].status, plain[1], plain[2])
          and interrupted)
    check("an observed run is the run: same status, shapes, events and model calls (and a failing observer is "
          "detached without changing it)", all(
              (r.status, r.shape, events, calls) == (plain[0].status, plain[0].shape, plain[1], plain[2])
              for r, events, calls in (observed, failing)))
    seen = [e["node"] for view in views for e in view["events"]]
    check("the observer sees every step, in order, as the steps are made", seen == [e["node"] for e in plain[1]])
    decompose = next(view for view in views if any(e["node"] == "decompose" for e in view["events"]))
    link = next(view for view in views if view.get("links"))
    check("  ... with the constraint texts, and each mention's link (IRI) or outcome",
          decompose["constraints"] == [{"constraint_id": "C1", "text": s.CORE["text"]}]
          and {m["uri"] for m in link["links"]["C1"]} == {s.BOOK, s.AUTHOR})
    lines = []
    printer = ProgressPrinter(lines.append, Style(False), verbose=False)
    for view in views:
        printer(view)
    text = "\n".join(lines)
    check("the printer: the three phases, the constraint, its links, target, route, validation and the document",
          all(word in text for word in ("Understanding", "Generation", "Composition", s.CORE["text"], "linked:",
                                        "target:", "route: SHACL Core", "validation: VALID", "document validation"))
          and "no_constraints" not in text and "sha256" not in text and "D:target" not in text)
    verbose = []
    printer = ProgressPrinter(verbose.append, Style(False), verbose=True)
    for view in views:
        printer(view)
    check("  ... --verbose adds each step's technical line (node, outcome, duration, model calls)",
          any(line.startswith("  · #1 decompose") and "model call" in line for line in verbose)
          and len(verbose) > len(lines))
    check("the views are detached copies: changing them changes nothing", (views[0]["events"].clear() or True)
          and _run_core()[1] == plain[1])
    check("without an observer nothing is published", not progress.active())


# -- the commands -------------------------------------------------------------------------------------------------------

def terminal_question_checks():
    work = work_dir("target-select")
    out, code = at_terminal("target", work, generate(work, "--run-id", "fixed"), [("Your answer:", "1"), ("Note", "")])
    out = plain(out)
    directory = os.path.join(work, "out")
    check("hitl at a terminal: the question is asked when the run suspends, with its constraint, reason and options",
          "Question HI:fixed:1" in out and "ambiguous_focus" in out and "Book (http://example.org/lib#Book)" in out
          and "decline: Text2SHACL decides automatically" in out)
    check("  ... the progress came first, while the run worked (before the question, before any answer)",
          -1 < out.find("Understanding") < out.find("linked:") < out.find("Question"))
    check("  ... the answer continues the run through the persisted resume: answer applied, a verdict, no question "
          "left, its state consumed", "answer applied: select" in out and code == 1
          and os.path.exists(os.path.join(directory, "result.json"))
          and not os.path.exists(os.path.join(directory, "interaction_request.json"))
          and any(name.startswith("consumed-") for name in os.listdir(private_run(directory))))
    check("  ... the summary is printed as ever", "Status:  REVIEW_REQUIRED" in out and "Run:     fixed" in out)

    via_json = work_dir("target-json")
    out_json, err_json, first = in_pipes("target", via_json, generate(via_json, "--run-id", "fixed"))
    answer_file = os.path.join(via_json, "answer.json")
    with open(answer_file, "w", encoding="utf-8") as handle:
        json.dump({"interaction_id": "HI:fixed:1", "action": "select", "option_id": "H1", "note": None}, handle)
    out_resume, _, second = in_pipes("target", via_json, ["resume", os.path.join(via_json, "out"), "--answer", answer_file])
    same = os.path.join(via_json, "out")
    check("the same answer through answer.json and text2shacl resume: the same verdict and the same shapes",
          (first, second) == (3, 1) and read_json(os.path.join(directory, "result.json"))["status"]
          == read_json(os.path.join(same, "result.json"))["status"]
          and open(os.path.join(directory, "shapes.ttl")).read() == open(os.path.join(same, "shapes.ttl")).read())

    def model_calls(run_directory):
        history = read_json(os.path.join(private_run(run_directory), "result.json"))
        return history.get("constraints"), len(open(os.path.join(private_run(run_directory), "trace",
                                                                    "model_calls.jsonl")).read().splitlines()) \
            if os.path.exists(os.path.join(private_run(run_directory), "trace", "model_calls.jsonl")) else None
    check("  ... and the same records (constraints, and no extra model call)", model_calls(directory) == model_calls(same))

    work = work_dir("value")
    out, code = at_terminal("value", work, generate(work), [
        ("Your answer:", "v"), ("Datatype", "integer"), ("Value:", "plenty"), ("Note", ""),
        ("Your answer:", "v"), ("Datatype", "INTEGER"), ("Value:", "250"), ("Note", "from the specification")])
    shapes = open(os.path.join(work, "out", "shapes.ttl")).read() if os.path.exists(os.path.join(work, "out", "shapes.ttl")) else ""
    check("provide_value at a terminal: a value refused by the validation is explained and asked again, nothing "
          "consumed; the valid one completes the run (READY, the person's value in the shapes)",
          "Not accepted (invalid_response)" in out and out.count("Your answer:") == 2 and code == 0
          and "Status:  READY" in out and "250" in shapes)

    work = work_dir("interrupt")
    out, code = at_terminal("target", work, generate(work, "--run-id", "fixed"), [("Your answer:", b"\x03")])
    directory = os.path.join(work, "out")
    request = read_json(os.path.join(directory, "interaction_request.json")) \
        if os.path.exists(os.path.join(directory, "interaction_request.json")) else {}
    check("Ctrl+C at the question: exit 3, the run stays suspended (its request kept, nothing consumed), with the "
          "command to answer it later", code == 3 and request.get("interaction_id") == "HI:fixed:1"
          and not any(n.startswith("consumed-") for n in os.listdir(private_run(directory)))
          and "No answer given: the run stays suspended." in out
          and f"text2shacl resume {directory} --answer answer.json" in out and "Phase:   SUSPENDED" in out)
    answer_file = os.path.join(work, "answer.json")
    with open(answer_file, "w", encoding="utf-8") as handle:
        json.dump({"interaction_id": "HI:fixed:1", "action": "decline", "option_id": None, "note": None}, handle)
    out, code = at_terminal("target", work, ["resume", directory, "--answer", answer_file])
    out = plain(out)
    check("  ... then text2shacl resume --answer answers it, at a terminal too, and never asks a question itself",
          code == 1 and "Your answer:" not in out and "answer applied: decline" in out and "Status:" in out)
    _, err, code = in_pipes("target", work, ["resume", directory, "--answer", answer_file])
    check("  ... a replayed answer is refused (interaction state already consumed)", code == 2
          and "no_pending_interaction" in err or "interaction_consumed" in err)

    work = work_dir("eof")
    out, code = at_terminal("target", work, generate(work), [("Your answer:", b"\x04")])
    directory = os.path.join(work, "out")
    check("end of input (Ctrl+D) at the question: exit 3, suspended, nothing consumed", code == 3
          and os.path.exists(os.path.join(directory, "interaction_request.json"))
          and not any(n.startswith("consumed-") for n in os.listdir(private_run(directory))))

    work = work_dir("pipes")
    out, err, code = in_pipes("target", work, generate(work, "--run-id", "fixed"))
    check("no terminal: as before — exit 3, the request file, no question, standard input never read, nothing on "
          "standard error", code == 3 and "Phase:   SUSPENDED" in out and "Question" not in out + err
          and err == "" and os.path.exists(os.path.join(work, "out", "interaction_request.json"))
          and "[INFO]" in out and ESC not in out)

    work = work_dir("automatic")
    out, code = at_terminal("target", work, generate(work), env={"T2S_MODE": "default"})
    check("the default mode is automatic: the same ambiguity asks nothing at a terminal", code == 1
          and "Your answer:" not in out and "Status:  REVIEW_REQUIRED" in out)

    work = work_dir("batch")
    out, code = at_terminal("batch", work, generate(work, "--run-id", "batch"), [
        ("Your answer:", "1"), ("Note", ""), ("Your answer:", "2"), ("Note", "")])
    summary = read_json(os.path.join(private_run(os.path.join(work, "out")), "summary.json"))
    statuses = {item["id"]: item["status"] for item in summary["items"]}
    check("an independent batch at a terminal: each suspended item's question, labelled with its item, answered for "
          "that item only", "item asks" in out and "item asks-too" in out and out.count("Your answer:") == 2
          and "SUSPENDED" not in statuses.values() and statuses["goes-on"] == "READY" and code in (0, 1)
          and "suspended" not in summary)


def progress_command_checks():
    work = work_dir("core-terminal")
    out, code = at_terminal("core", work, generate(work, "--run-id", "fixed"))
    check("a run at a terminal shows its phases and steps, then the summary", code == 0 and all(
        word in out for word in ("Text2SHACL 2.0.0", "Understanding", "Generation", "Composition", "route: SHACL Core",
                                 "Finished", "Status:  READY")) and ESC in out)
    check("  ... the run's raw INFO log lines are not shown by default", "[INFO]" not in out)
    work = work_dir("core-nocolor")
    out, _ = at_terminal("core", work, generate(work), env={"NO_COLOR": "1"})
    check("NO_COLOR: the same progress, no colour", "Understanding" in out and ESC not in out)
    work = work_dir("core-verbose")
    out, _ = at_terminal("core", work, generate(work, "--verbose"))
    check("--verbose at a terminal: technical lines and the run's log", "· #1 decompose" in out and "[INFO]" in out)
    work = work_dir("core-verbose-pipes")
    out, err, code = in_pipes("core", work, generate(work, "--verbose"))
    check("--verbose without a terminal: progress and log on standard error, standard output keeps only the summary",
          code == 0 and "Understanding" in err and "[INFO]" in err and "[INFO]" not in out and "Status:  READY" in out
          and "Understanding" not in out and ESC not in err)
    for level in ("OFF", "SUMMARY", "FULL"):
        shown, piped = work_dir(f"files-{level}-terminal"), work_dir(f"files-{level}-pipes")
        _, first = at_terminal("core", shown, generate(shown, "--run-id", "fixed", "--verbose"), env={"T2S_TRACE": level})
        _, _, second = in_pipes("core", piped, generate(piped, "--run-id", "fixed"), env={"T2S_TRACE": level})
        public = (files(os.path.join(shown, "out")), files(os.path.join(piped, "out")))
        private = (files(private_run(os.path.join(shown, "out"))), files(private_run(os.path.join(piped, "out"))))
        check(f"tracing {level}: the run writes the same files with or without terminal progress and --verbose",
              first == second == 0 and public[0] == public[1] and private[0] == private[1])


def main():
    question_checks()
    hardening_checks()
    stream_checks()
    observer_checks()
    terminal_question_checks()
    progress_command_checks()
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n{len(CHECKS)} checks, {'all passed' if all(CHECKS) else f'{CHECKS.count(False)} FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
