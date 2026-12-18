# Generating SHACL

## A single requirement

```bash
text2shacl generate --config examples/single/minimal.yaml
text2shacl generate --config my-run.yaml --env-file secrets.env --run-id library-01 --output-dir out/library-01
```

| Option | Meaning |
|---|---|
| `--config FILE` | the run configuration (required) |
| `--env-file FILE` | a credentials file, read after the process environment and before `./.env` |
| `--run-id ID` | overrides `output.run_id` |
| `--output-dir DIR` | overrides `output.output_dir`, the run directory |
| `--system NAME` | overrides `system.name`, the workflow (`full`, `few_shot` or an ablation) |
| `--verbose` | shows the progress with technical detail and the run's log messages on standard error, also without a terminal ([Terminal output](output.md#terminal-output)) |

The run directory defaults to `runs/<run_id>/` under the current directory. A non-empty run directory is refused,
never overwritten. What the directory contains depends on the tracing level: see [Output and tracing](output.md).
The command prints the run identifier, the run directory and a summary of the result; in a terminal, it also reports
the progress of the run by phase ([Terminal output](output.md#terminal-output)). In `hitl` mode, an interactive
terminal asks the run's questions directly ([Human-in-the-loop](hitl.md#interactive-terminal)).

The exit status says how the run ended:

| Exit | Meaning |
|---|---|
| 0 | valid |
| 1 | executed, but not valid |
| 2 | invalid configuration, or a failed preflight (no model was called) |
| 3 | suspended, waiting for a person (`hitl`, see [Human-in-the-loop](hitl.md)) |
| 4 | interrupted at a safe point: a run budget (`budgets`) was exhausted, or the run was paused or cancelled |

Before any model call, a preflight checks the configuration, the inputs, the ontology, a configured target and the
models of the nine agent roles built for every run; a configuration error therefore costs nothing. The four roles
built only when a run needs them (see [Configuration](configuration.md#models-and-agent-roles)) are checked when they
are built.

## Batches

A batch reads its requirements from a JSONL file, one `{"id": ..., "constraint": ...}` object per line:

```bash
text2shacl generate --config examples/batch/independent.yaml   # one result per requirement
text2shacl generate --config examples/batch/combined.yaml      # one composed document for all requirements
```

- **Independent** (`batch_mode: independent`): each item is its own run, with its own result, in a subdirectory of
  the batch directory. An item may override the shared ontology, target, domain context, generation guidance,
  supplementary values and clarifications; the operational settings (models, retries, recovery, tracing, output)
  are shared. An item may suspend in `hitl` mode.
- **Combined** (`batch_mode: combined`): each item is generated and validated on its own, then the validated shapes
  are integrated into one document, composed and validated once. All items share one ontology, and the batch always
  runs in `automatic` mode. It is complete-only: if any item fails terminally, the final document is not valid and
  is empty, and every item's diagnostics are kept.

The batch directory holds a batch-level `result.json`, updated after each item, and each item's own files.

!!! note "Interrupted combined batches"
    The document phase of a combined batch has no checkpoint of its own: if it is interrupted, resuming it is
    refused (`document_phase_not_resumable`); the item records are kept.

## Continuing a run

`text2shacl resume RUN_DIRECTORY --answer ANSWER.json [--item ITEM] [--verbose]` continues a run suspended for a
person; it always needs an answer file and never asks a question itself. In a terminal it shows the progress of the
continued run, as `generate` does. See [Human-in-the-loop](hitl.md).

## From Python and over HTTP

The same runs can be started from Python ([Python library](python.md)) or through the HTTP service
([HTTP API](http-api.md)).
