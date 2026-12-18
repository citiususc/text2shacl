"""What ``text2shacl generate`` and ``text2shacl resume`` show a person at a terminal.

Progress: while a run works, each workflow step it completes is described on standard error, from the step's own
records (``text2shacl.runtime.progress``): no extra model call, no summary written by a model, nothing invented. It is
shown when standard output and standard error are both terminals, or with ``--verbose`` (which adds technical detail:
step names, durations, model calls, and the run's existing log lines). Otherwise the commands print exactly what they
printed before. Colour only on a terminal, never with a non-empty ``NO_COLOR``. Text that comes from files or
models is written with its control characters escaped.

Questions: a ``hitl`` run of ``text2shacl generate`` whose standard input, output and error are all terminals asks its
questions there when it suspends. An answer is built from what the question offers, checked by the same validation as
``text2shacl resume`` and applied through that same persisted path: a refused answer is explained and asked again, and
nothing is consumed. End of input or Ctrl+C at a question leaves the run suspended, to be answered later with
``text2shacl resume <run_dir> --answer answer.json``.
"""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, TextIO

# The refusals that concern the answer itself (asked again); any other refusal stops the questions.
ANSWER_REFUSALS = ("invalid_response", "action_not_allowed", "unknown_option")
DATATYPES = ("STRING", "INTEGER", "DECIMAL", "BOOLEAN", "DATE", "DATETIME")
ROLES = ("class", "property", "individual")

_UNDERSTANDING = {"decompose", "link_ontology", "select_ontology_target", "initial_context", "ground",
                  "resolve_semantic_gaps", "expand_grounding_context", "retrieve_requirement_context",
                  "ir_free_authority"}
_GENERATION = {"plan", "plan_strategy", "generate_core", "generate_compiled_sparql", "direct_synthesis",
               "generate_ir_free", "validate", "criticise", "correct", "revalidate_corrected",
               "reevaluate_corrected_critiques", "validate_profiles", "fallback_routes", "expand_direct_context",
               "expand_critic_context"}
_COMPOSITION = {"integrate", "serialize", "validate_document", "validate_document_profiles", "hitl_draft_fallback",
                "finalize"}
_ROUTES = {"CORE": "SHACL Core", "SPARQL": "compiled SHACL-SPARQL", "COMPILED_SPARQL": "compiled SHACL-SPARQL",
           "DIRECT": "direct SPARQL synthesis", "DIRECT_SPARQL": "direct SPARQL synthesis"}
_QUIET = ("no_constraints", "not_applicable", "NOT_APPLICABLE", "no_profiles")


def _isatty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError, OSError):
        return False


class Style:
    """Discreet ANSI styles, or none."""

    def __init__(self, enabled: bool):
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text): return self._wrap("1", text)
    def dim(self, text): return self._wrap("2", text)
    def good(self, text): return self._wrap("32", text)
    def warn(self, text): return self._wrap("33", text)
    def bad(self, text): return self._wrap("31", text)
    def accent(self, text): return self._wrap("36", text)


def colour_enabled(stream, environ: Mapping[str, str]) -> bool:
    """On a terminal, unless NO_COLOR is set to a non-empty value (https://no-color.org/) or TERM is dumb."""
    return _isatty(stream) and not environ.get("NO_COLOR") and environ.get("TERM") != "dumb"


# The only escape sequences this module writes (Style), and what is never written as it is: control characters
# (C0, DEL, C1) and bidirectional controls. Requirement texts, labels, IRIs and messages come from files and models.
_OWN_STYLE = re.compile(r"\x1b\[(?:0|1|2|31|32|33|36)m")
_UNSAFE = re.compile("[\x00-\x08\x0a-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def _escaped(text: str) -> str:
    return _UNSAFE.sub(lambda m: f"\\x{ord(m.group()):02x}" if ord(m.group()) < 0x100 else f"\\u{ord(m.group()):04x}", text)


def safe(value: Any) -> Any:
    """``value`` (a string, or the strings inside mappings and lists) with its control characters escaped: what comes
    from files and models is made safe before it is formatted, so only this module's styles reach the terminal."""
    if isinstance(value, str):
        return _escaped(value)
    if isinstance(value, Mapping):
        return {key: safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    return value


def printable(line: str, styled: bool) -> str:
    """``line`` safe to write to a terminal: every control character escaped (shown as \\xNN or \\uNNNN), except, when
    styling is on, the styles of ``Style`` itself."""
    if not styled:
        return _escaped(line)
    out, position = [], 0
    for match in _OWN_STYLE.finditer(line):
        out.append(_escaped(line[position:match.start()]))
        out.append(match.group())
        position = match.end()
    out.append(_escaped(line[position:]))
    return "".join(out)


class Terminal:
    """The streams of one command and what they allow: progress, colour, questions."""

    def __init__(self, *, verbose: bool = False, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None,
                 stderr: Optional[TextIO] = None, environ: Optional[Mapping[str, str]] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.stdin = stdin if stdin is not None else sys.stdin
        self.stdout = stdout if stdout is not None else sys.stdout
        self.stderr = stderr if stderr is not None else sys.stderr
        environ = os.environ if environ is None else environ
        self.verbose = bool(verbose)
        self.terminal = _isatty(self.stdout) and _isatty(self.stderr)
        self.progress = self.terminal or self.verbose
        self.interactive = self.terminal and _isatty(self.stdin)
        self.style = Style(colour_enabled(self.stderr, environ))
        self.clock = clock
        self.started = clock()
        self._printer = ProgressPrinter(self.write, self.style, verbose=self.verbose)

    def write(self, line: str = "") -> None:
        self.stderr.write(printable(line, self.style.enabled) + "\n")
        self.stderr.flush()

    # -- progress ------------------------------------------------------------------------------------------------

    def start(self, config) -> None:
        if not self.progress:
            return
        from text2shacl import __version__
        s, system, inference, given = self.style, config.system, config.inference, config.input
        retrieval = "hybrid" if getattr(config.ontology_linker, "hybrid", None) is not None else "lexical"
        self.write(s.bold(f"Text2SHACL {__version__}") + s.dim(
            f" · workflow {system.name} · interaction {system.interaction_mode}"
            f" · model {safe(str(inference.model))} ({inference.backend}) · retrieval {retrieval} · trace {config.tracing.mode}"))
        if given.batch:
            source = getattr(given.constraints_file, "path", None) or "inline"
            self.write(f"Batch:       {safe(str(source))} ({given.batch_mode})")
        elif given.constraint is not None:
            self.write(f"Requirement: {safe(_clip(given.constraint.content, 300))}")
        if given.ontology is not None:
            self.write(f"Ontology:    {safe(str(given.ontology.path or given.ontology_filename or given.ontology.source))}")

    @contextlib.contextmanager
    def watching(self) -> Iterator[None]:
        """Around a run: progress on standard error, and the run's log lines on standard error too (only warnings and
        errors unless verbose); nothing changes when progress is off."""
        if not self.progress:
            yield
            return
        from text2shacl.runtime import progress
        from text2shacl.runtime.log import logger
        with progress.observing(self._printer), logger.at_verbosity(2 if self.verbose else 1), \
                contextlib.redirect_stdout(self.stderr):
            yield

    def finished(self, outcome) -> None:
        if not self.progress:
            return
        s = self.style
        elapsed = self.clock() - self.started
        status = "SUSPENDED" if getattr(outcome, "interaction", None) else getattr(outcome, "status", None) or "—"
        paint = s.good if status == "READY" else s.bad if status == "FAILED" else s.warn
        line = f"{s.bold('Finished')} {paint(status)} in {elapsed:.1f} s"
        if self.verbose:
            details = getattr(getattr(outcome, "result", None), "details", None) or {}
            if isinstance(details.get("model_call_log"), list):
                line += s.dim(f" · {len(details['model_call_log'])} model call(s) recorded")
        self.write(line)

    # -- questions -----------------------------------------------------------------------------------------------

    def ask(self, request: Mapping[str, Any], item: Optional[str] = None) -> Dict[str, Any]:
        """One answer to ``request``, built from what it offers. Raises EOFError (end of input) or KeyboardInterrupt."""
        show_question(self.write, self.style, request, item=item)
        return read_answer(request, self._read, self.write, self.style)

    def _read(self, prompt: str) -> str:
        self.stderr.write(prompt)
        self.stderr.flush()
        line = self.stdin.readline()
        if line == "":
            raise EOFError
        return line.rstrip("\r\n")


# -- progress lines -------------------------------------------------------------------------------------------------

def _clip(text: Any, limit: int = 160) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _compact(iri: Optional[str], prefixes: Mapping[str, str]) -> str:
    if not iri:
        return "—"
    best = max(((p, ns) for p, ns in (prefixes or {}).items() if isinstance(ns, str) and ns and iri.startswith(ns)),
               key=lambda item: len(item[1]), default=None)
    return f"{best[0]}:{iri[len(best[1]):]}" if best else f"<{iri}>"


class ProgressPrinter:
    """Turns each step view (``text2shacl.runtime.progress``) into lines for a person."""

    def __init__(self, write: Callable[[str], None], style: Style, *, verbose: bool):
        self.write, self.style, self.verbose = write, style, verbose
        self.run_id: Optional[str] = None
        self.phase: Optional[str] = None

    def __call__(self, view: Mapping[str, Any]) -> None:
        s, view = self.style, safe(view)
        if view.get("run_id") != self.run_id:
            if self.run_id is not None:
                self.write(s.bold(f"Run {view.get('run_id')}"))
            self.run_id, self.phase = view.get("run_id"), None
        for event in view.get("events") or []:
            self._phase(event.get("node"))
            if self.verbose:
                self.write(s.dim(_technical(event)))
            for line in self._lines(event, view):
                self.write(line)
        error = view.get("system_error")
        if error and not view.get("events"):
            self.write(s.bad(f"  stopped: {error.get('type')}: {_clip(error.get('message'))}"))

    def _phase(self, node: Optional[str]) -> None:
        phase = "Understanding" if node in _UNDERSTANDING else "Generation" if node in _GENERATION \
            else "Composition" if node in _COMPOSITION else None
        if phase and phase != self.phase:
            self.phase = phase
            self.write(self.style.bold(self.style.accent(phase)))

    def _lines(self, event: Mapping[str, Any], view: Mapping[str, Any]) -> List[str]:
        s, node, outcome = self.style, event.get("node"), str(event.get("outcome"))
        prov = event.get("provenance") if isinstance(event.get("provenance"), Mapping) else {}
        cids = list(event.get("constraint_ids") or [])
        prefixes = view.get("prefixes") or {}
        if outcome in _QUIET or outcome.startswith("no_constraint"):
            return []
        if outcome in ("operational_failure", "system_error"):
            what = " ".join(cids) or "run"
            return [s.bad(f"  {what}  {node.replace('_', ' ')} failed" +
                          (f" ({event.get('error_type')})" if event.get("error_type") else ""))]
        each = lambda text, paint=lambda x: x: [f"  {s.bold(cid)}  {paint(text)}" for cid in cids] or [f"  {text}"]
        if node == "decompose":
            found = view.get("constraints")
            lines = [f"  Decomposed the requirement into {len(found)} constraint(s)" if isinstance(found, list)
                     else f"  Decomposed the requirement: {outcome}"]
            for c in view.get("constraints") or []:
                lines.append(f"  {s.bold(c.get('constraint_id'))}  {_clip(c.get('text'))}")
            if view.get("excluded_statements"):
                lines.append(s.dim(f"  {view['excluded_statements']} statement(s) excluded (no constraint to validate)"))
            return lines
        if node == "link_ontology":
            lines = []
            for cid in cids:
                mentions = (view.get("links") or {}).get(cid)
                if mentions is None:
                    continue
                parts = [f"{m['text']} → {_compact(m['uri'], prefixes)}" if m.get("uri")
                         else s.warn(f"{m['text']} → {m.get('outcome') or 'unresolved'}") for m in mentions]
                lines.append(f"  {s.bold(cid)}  linked: " + (", ".join(parts) if parts else s.dim("no mentions")))
            return lines
        if node == "select_ontology_target":
            target = (view.get("targets") or {})
            out = []
            for cid in cids:
                t = target.get(cid) or {}
                out.append(f"  {s.bold(cid)}  target: {_compact(t['uri'], prefixes)}" if t.get("uri")
                           else f"  {s.bold(cid)}  " + s.warn(f"no target ({t.get('reason') or prov.get('none_reason') or outcome})"))
            return out
        if node == "initial_context":
            return each(f"ontology context {outcome}: {prov.get('entities')} entities, {prov.get('facts')} facts") \
                if self.verbose else []
        if node == "ground":
            if outcome == "GROUNDED":
                return each(f"grounded: {prov.get('root_kind') or 'Semantic IR'}", s.good)
            if outcome == "DIRECT_SYNTHESIS_REQUIRED":
                return each(f"outside the Semantic IR: direct synthesis ({prov.get('direct_feature') or 'admitted'})")
            if outcome == "RETRIEVE_MORE_CONTEXT":
                return each("asks for more ontology context", s.dim)
            if outcome == "SEMANTIC_GAP":
                return each(f"semantic gap: {', '.join(prov.get('gap_kinds') or []) or outcome}", s.warn)
            if outcome == "NO_CONSTRAINT":
                return each("states no constraint to validate", s.dim)
            return each(f"grounding: {outcome}")
        if node in ("expand_grounding_context", "expand_direct_context", "expand_critic_context"):
            return each(f"more ontology context: +{prov.get('new_entities', 0)} entities, +{prov.get('new_facts', 0)} facts"
                        if outcome == "expanded" else f"context: {outcome.replace('_', ' ')}", s.dim)
        if node == "resolve_semantic_gaps":
            return each(f"automatic assumption ({prov.get('decision') or outcome}, {prov.get('strategy') or 'best effort'})",
                        s.warn)
        if node == "plan":
            if outcome == "PLANNED":
                return each(f"route: {_ROUTES.get(str(prov.get('selection') or prov.get('implementation')), prov.get('selection') or prov.get('implementation') or outcome)}")
            return each(f"not planned ({prov.get('skip_reason') or outcome})", s.dim)
        if node in ("generate_core", "generate_compiled_sparql", "direct_synthesis", "generate_ir_free"):
            label = {"generate_core": "SHACL Core shape generated", "generate_compiled_sparql": "SHACL-SPARQL compiled",
                     "direct_synthesis": "SPARQL synthesized", "generate_ir_free": "SHACL generated"}[node]
            if outcome in ("artifact", "GENERATED"):
                return each(label)
            if outcome == "RETRIEVE_MORE_CONTEXT":
                return each("generator asks for more ontology context", s.dim)
            return each(f"{label.split(' ')[0]} generation: {outcome}", s.bad if outcome == "FAILED" else lambda x: x)
        if node in ("validate", "revalidate_corrected"):
            word = "validation" if node == "validate" else "revalidation"
            codes = prov.get("failing_codes") or []
            return each(f"{word}: {outcome}" + (f" ({', '.join(map(str, codes[:3]))})" if codes else ""),
                        s.good if outcome == "VALID" else s.bad)
        if node in ("criticise", "reevaluate_corrected_critiques"):
            if outcome == "RETRIEVE_MORE_CONTEXT":
                return each("critic asks for more ontology context", s.dim)
            word = "critic" if node == "criticise" else "critic after correction"
            return each(f"{word}: {outcome}", s.good if outcome == "APPROVED" else s.warn)
        if node == "correct":
            if outcome == "CORRECTED":
                return each(f"corrected (round {prov.get('correction_round') or 1})")
            return each(f"correction: {outcome}", s.bad if outcome == "FAILED" else lambda x: x)
        if node in ("validate_profiles", "validate_document_profiles"):
            return [f"  profile validation: {s.good(outcome) if outcome == 'PASS' else s.warn(outcome)}"]
        if node == "fallback_routes":
            return [s.warn(f"  fallback: {outcome.replace('_', ' ')}")]
        if node == "hitl_draft_fallback":
            return [s.warn(f"  draft fallback: {outcome.replace('_', ' ')}")] \
                if outcome not in ("disabled_by_workflow",) else []
        if node == "integrate":
            return [f"  document integrated: {s.good(outcome) if outcome == 'COMPLETE' else s.warn(outcome)}"]
        if node == "serialize":
            return ["  document serialized"] if outcome == "SERIALIZED" else [f"  serialization: {outcome}"]
        if node == "validate_document":
            return [f"  document validation: {s.good(outcome) if outcome == 'VALID' else s.bad(outcome)}"]
        if node == "resume_with_interaction":
            return [s.accent(f"  answer applied: {outcome}" + (f" ({prov.get('interaction_id')})" if prov.get('interaction_id') else ""))]
        if node == "finalize":
            return [f"  {outcome.replace('_', ' ')}"]
        return []


def _technical(event: Mapping[str, Any]) -> str:
    prov = event.get("provenance") if isinstance(event.get("provenance"), Mapping) else {}
    model = prov.get("model") if isinstance(prov.get("model"), Mapping) else {}
    parts = [f"  · #{event.get('seq')} {event.get('node')}"]
    if event.get("stage"):
        parts.append(f"[{event['stage']}]")
    if event.get("constraint_ids"):
        parts.append(",".join(event["constraint_ids"]))
    parts.append(f"→ {event.get('outcome')}")
    extra = []
    if event.get("duration_ms") is not None:
        extra.append(f"{event['duration_ms']:.0f} ms")
    if model.get("model_calls"):
        extra.append(f"{model['model_calls']} model call(s)")
    if model.get("format_retries"):
        extra.append(f"{model['format_retries']} format retry(ies)")
    if event.get("error_type"):
        extra.append(f"error {event['error_type']}")
    return " ".join(parts) + (f" ({', '.join(extra)})" if extra else "")


# -- questions --------------------------------------------------------------------------------------------------------

def show_question(write: Callable[[str], None], s: Style, request: Mapping[str, Any], item: Optional[str] = None) -> None:
    request, item = safe(request), safe(item)
    evidence = request.get("evidence") or {}
    write("")
    write(s.bold(s.accent("Question")) + f" {request.get('interaction_id')}" + (f" · item {item}" if item else "")
          + s.dim(f" · {request.get('constraint_id')} · {request.get('stage')} · {request.get('request_type')}"
                  f" ({request.get('reason_code')})"))
    write(f"  Constraint: {_clip(evidence.get('constraint_text'), 400)}")
    if evidence.get("detail"):
        write(f"  Why: {_clip(evidence.get('detail'), 600)}")
    artifact = evidence.get("artifact") if isinstance(evidence.get("artifact"), Mapping) else None
    if artifact:
        write(s.dim(f"  In the document ({artifact.get('composition')}, {artifact.get('localization')}):"))
        for fragment in artifact.get("fragments") or []:
            write(f"    {fragment.get('label')}" + (s.dim(" (truncated)") if fragment.get("truncated") else ""))
            for line in str(fragment.get("text") or "").splitlines()[:20]:
                write(s.dim(f"      {line}"))
    options = request.get("options") or []
    if options:
        write("  Options:")
        for n, option in enumerate(options, 1):
            description = f" — {_clip(option.get('description'), 300)}" if option.get("description") else ""
            write(f"    {s.bold(str(n))}  {option.get('label')}{s.dim(description)}")
    write("  Answers:")
    for key, text in answer_keys(request):
        write(f"    {s.bold(key):<4} {text}")


def answer_keys(request: Mapping[str, Any]) -> List[tuple]:
    actions, accepts, options = request.get("allowed_actions") or [], request.get("accepts") or [], request.get("options") or []
    keys = []
    if "select" in actions and options:
        keys.append(("1" if len(options) == 1 else f"1-{len(options)}", "select that option"))
    if "provide" in actions:
        if "term" in accepts:
            keys.append(("t", "provide a term (its IRI and role)"))
        if "value" in accepts:
            keys.append(("v", "provide a value (" + ", ".join(DATATYPES) + ")"))
    if "confirm" in actions:
        keys.append(("c", "confirm Text2SHACL's proposal"))
    if "decline" in actions:
        keys.append(("d", "decline: Text2SHACL decides automatically"))
    return keys


def read_answer(request: Mapping[str, Any], read: Callable[[str], str], write: Callable[[str], None],
                s: Style) -> Dict[str, Any]:
    """The answer a person gives to ``request``, with only what it allows. Re-asks an answer it offers no key for."""
    actions, accepts, options = request.get("allowed_actions") or [], request.get("accepts") or [], request.get("options") or []
    while True:
        choice = read("  Your answer: ").strip().lower()
        response: Dict[str, Any] = {"interaction_id": request["interaction_id"], "option_id": None, "note": None}
        if re.fullmatch(r"[0-9]{1,4}", choice) and "select" in actions and 1 <= int(choice) <= len(options):
            response.update(action="select", option_id=options[int(choice) - 1]["option_id"])
        elif choice == "t" and "provide" in actions and "term" in accepts:
            iri = read("  Term IRI: ").strip()
            role = read(f"  Role ({'/'.join(ROLES)}): ").strip().lower()
            term = {"iri": iri, "role": role}
            if read("  Is it outside the ontology? [y/N]: ").strip().lower() in ("y", "yes"):
                term["external"] = True
            response.update(action="provide", supplied={"term": term})
        elif choice == "v" and "provide" in actions and "value" in accepts:
            datatype = read(f"  Datatype ({'/'.join(DATATYPES)}): ").strip().upper()
            lexical = read("  Value: ")  # as typed: a STRING keeps its spaces
            lexical = lexical if datatype == "STRING" else lexical.strip()
            response.update(action="provide", supplied={"value": {"lexical_form": lexical, "datatype": datatype}})
        elif choice == "c" and "confirm" in actions:
            response.update(action="confirm")
        elif choice == "d" and "decline" in actions:
            response.update(action="decline")
        else:
            write(s.warn("  Not an offered answer: " + ", ".join(key for key, _ in answer_keys(request))))
            continue
        note = read("  Note (optional, Enter to skip): ").strip()
        response["note"] = note or None
        return response


def suspended_hint(write: Callable[[str], None], s: Style, directory: str, *, item: Optional[str] = None,
                   item_directory: Optional[str] = None) -> None:
    """What a person needs to answer a suspended run later, with the commands that exist."""
    from text2shacl.runtime.runs import INTERACTION_REQUEST_FILE
    write("")
    write(s.warn("No answer given: the run stays suspended."))
    write(f"  Question:     {safe(os.path.join(item_directory or directory, INTERACTION_REQUEST_FILE))}")
    write(f"  Answer later: text2shacl resume {safe(shlex.quote(directory))} --answer answer.json"
          + (f" --item {safe(shlex.quote(item))}" if item else ""))


__all__ = ["ANSWER_REFUSALS", "ProgressPrinter", "Terminal", "answer_keys", "read_answer", "show_question"]
