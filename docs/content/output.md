# Output and tracing

A run writes its public files to its run directory (`runs/<run_id>/` by default, or `output.output_dir`). How much
it writes is set by `tracing.mode`:

| `tracing.mode` | Files |
|---|---|
| `OFF` | `result.json`, and `shapes.ttl` when the run produced a usable document |
| `SUMMARY` (default) | the above, plus `details/manifest.json`, `details/request.json`, `details/config.json`, `details/understanding.json`, `details/generation.json`, `details/composition.json` |
| `FULL` | the above, plus `trace/model_calls.jsonl`, `trace/execution_trace.jsonl`, `trace/events.jsonl`, `trace/graph.json` and `trace/artifacts/` |
| `FULL` with `capture_model_io: true` | the above, plus `trace/model_io.jsonl` |

The run directory holds only these public files. What the runtime needs to continue a run (checkpoints, locks,
the serialized configuration, interaction bindings, consumed answers) is kept privately, outside the run directory,
for as long as the run may need it: under `$TEXT2SHACL_PROVIDER_STATE_DIR/runtime` when that variable is set,
otherwise under `$XDG_STATE_HOME/text2shacl/runtime` (by default `~/.local/state/text2shacl/runtime`). Copying or
archiving a run directory therefore never copies that state, and a copy cannot be resumed in place of the original.
Nothing in that store is deleted automatically.

!!! note "Before sharing run files"
    With `SUMMARY` or `FULL`, the run files record what the run did in detail and can include local information,
    such as file paths in the messages of recorded exceptions. Review them before you share or publish a run
    directory.

## Terminal output

`text2shacl generate` and `text2shacl resume` print the run identifier, the run directory and a summary of the
result on standard output (for an item of a batch, `resume --item` prints the item, its status and its directory).
Error messages are printed as they are.

When standard output and standard error are both a terminal, the command also reports the progress of the run on
standard error as it advances: the phases and the steps that actually take part, the constraints, the linked ontology
terms and targets, the interpretation, the route of each constraint, generation, the checks, correction and
composition, and the answers given to [human-in-the-loop](hitl.md) questions. Of the run's log, only warnings and
errors are shown then. For example, for one requirement over a small library ontology:

```text
Text2SHACL 2.0.0 · workflow full · interaction automatic · model gpt-oss-120b (databricks) · retrieval hybrid · trace OFF
Requirement: Every Book must have an author.
Ontology:    ontology.ttl
Understanding
  Decomposed the requirement into 1 constraint(s)
  C1  Every Book must have an author.
  C1  linked: Book → ex:Book, author → ex:author
  C1  target: ex:Book
  C1  grounded: CARDINALITY
Generation
  C1  route: SHACL Core
  C1  SHACL Core shape generated
  C1  validation: VALID
Composition
  document integrated: COMPLETE
  document serialized
  document validation: VALID
Finished READY in … s
```

`--verbose` shows the progress with or without a terminal, and adds a technical line for each step (its sequence
number, step, stage, constraints, outcome, duration, model calls and retries) and the run's informational log
messages, all on standard error; standard output keeps the summary. Colours are used only in a terminal, and never
when the `NO_COLOR` environment variable is set to a non-empty value or `TERM` is `dumb`. Text that comes from the
requirement, the ontology or a model is shown with its control characters escaped. When the output is not a terminal and
`--verbose` is not given, the command prints what it printed before this progress report existed: the run's log
messages and the summary, on standard output.

The progress is built from what the run records as it advances: it makes no additional model call, shows nothing the
run did not decide, never shows credentials, prompts or model replies, and changes neither the run nor its files.
What the terminal shows is independent of `tracing.mode`, which sets only the files written to the run directory, and
it does not change what a status means: `READY` still does not imply semantic equivalence with the requirement.

## `result.json`

The concise result of the run, at every level:

| Field | Meaning |
|---|---|
| `scope` | `single`, `batch_item` (an item of a batch) or `batch` (the batch itself) |
| `run_id`, `id` | the run, and the item of a batch |
| `status` | `READY`, `REVIEW_REQUIRED` or `FAILED` |
| `valid` | `true` exactly when the status is `READY` |
| `artifact_valid` | the document is structurally usable SHACL (`null` without a document); never a statement about meaning |
| `document_complete` | every required constraint has a usable contribution in the document |
| `review_required`, `review_reasons` | whether a person must review the result, and why |
| `constraints` | each constraint's status, inclusion in the document and review reasons |
| `reviews`, `review_presentations`, `assumptions` | the open reviews, how they are presented, and the recorded assumptions |
| `failures`, `document_diagnostics` | the constraints that failed and why; findings about the whole document (such as cardinality conflicts) |
| `warnings`, `error` | configuration warnings, and the error of a run that failed as a whole (its type and code) |
| `shape` | `null`, or the path, SHA-256 and size of `shapes.ttl` |

Fields are present when the run recorded them; nothing is invented for a run that did not reach a phase. There is
no `result.json` while a run is suspended, paused or cancelled: only a finished run has a verdict.

## Details (`SUMMARY` and `FULL`)

- `details/manifest.json` identifies the run: workflow, version, start and end times, duration, and the usage
  aggregates (logical model calls, physical provider attempts, input, output and total tokens, where the provider
  reported them). It lists every public file of the run with its SHA-256 and size.
- `details/request.json` is what was asked: the requirement, the ontology (its file name, format and SHA-256, not its
  content), the domain context, guidance, supplementary values, clarifications and target.
- `details/config.json` is the effective configuration after defaults (every role's backend, model, temperature,
  token limit, timeouts, retries and chat template profile, the rate limit, the tracing level).
- `details/understanding.json`, `details/generation.json` and `details/composition.json` hold the records of each
  phase: constraints, links, targets, Semantic IR and gaps; plans, artifacts and their checks; assembly, the
  uncertainty policy's decisions and the document's validation.

## Traces (`FULL`)

- `trace/model_calls.jsonl`: one record per logical model call (agent role, model, token usage, duration, the
  provider's retry and wait metadata, chat template profile) and per refusal. A provider retry is a physical attempt
  of the same logical call, not a new call.
- `trace/execution_trace.jsonl` and `trace/events.jsonl`: the execution events of the workflow, in their own order.
- `trace/graph.json`: the workflow graph.
- `trace/artifacts/`: intermediate RDF and SPARQL bodies, by content hash.

!!! warning "Model input and output"
    `trace/model_io.jsonl` holds every prompt and every reply exactly as exchanged with the models, which can include
    the requirement, the domain context and ontology excerpts. It is written only when `tracing.mode` is `FULL` and
    `tracing.capture_model_io` is `true` in the configuration (default `false`): it is never written implicitly.
    Handle it as sensitive data. The HTTP service never captures or exposes it. Do not confuse it with the
    structured records of `details/` and the other files of `trace/`, which do not depend on this option.

## Pending questions and batches

- A run suspended for a person writes `interaction_request.json` (the question, see
  [Human-in-the-loop](hitl.md)) and no `result.json` yet, at every tracing level. The file disappears once the
  answer has been accepted.
- A batch directory has a batch-level `result.json` (`scope: batch`) that is rewritten after each item: until the
  batch is finished it has `terminal: false` and an `execution_phase` instead of a status, so it shows the progress
  of a running batch. Each item has its own subdirectory under `items/` with that item's files. With `SUMMARY` or
  `FULL` the batch also has `details/manifest.json`, `details/request.json` and `details/config.json`.
- A combined batch writes the composed `shapes.ttl` (and, with `SUMMARY` or `FULL`, `details/composition.json`) at
  batch level only, once the batch is finished; its items have no `shapes.ttl` of their own.
