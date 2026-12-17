# Python library

Text2SHACL is used from Python through the same functions as the command-line tool; there is no separate API
layer. A run configuration is loaded (or parsed) first, then executed by the runtime.

```python
from text2shacl.config import load_run_config
from text2shacl.runtime.runs import execute_run

config = load_run_config("examples/single/minimal.yaml")   # RunConfigError if it is not valid
outcome = execute_run(config)
print(outcome.status, outcome.exit_code, outcome.run_directory)
```

- `load_run_config(path)` reads a YAML run configuration with the same strict checks as the command-line tool
  (relative paths are resolved against the file); `parse_run_config` builds one from a mapping.
- `execute_run(config)` runs it and writes its run directory, exactly as `text2shacl generate` does. A batch
  configuration (`input.batch: true`) runs as a batch. A configuration or preflight failure raises `RunConfigError`
  before the run directory is created and before any model is called.

The returned outcome holds:

| Attribute | Meaning |
|---|---|
| `status` | `READY`, `REVIEW_REQUIRED` or `FAILED`; `None` while the run waits for a person |
| `valid` | `True` exactly when the status is `READY` |
| `document_complete` | every required constraint has a usable contribution in the document |
| `constraints` | each top-level constraint's outcome (status, whether it is included, review reasons) |
| `result` | the generation result: `shape` (the Turtle document, `""` when there is none), `status`, `review_required`, `artifact_valid`, `review_reasons` |
| `suspended`, `interaction` | the run waits for a person, and the question it asks ([Human-in-the-loop](hitl.md)) |
| `interrupted`, `interruption` | the run stopped at a safe point (a budget was exhausted, or it was paused or cancelled) |
| `exit_code` | 0 valid, 1 not valid, 3 suspended, 4 interrupted (as the command-line tool) |
| `run_id`, `run_directory` | where the run's files are |

A suspended run continues with its answer, as `text2shacl resume` does:

```python
from text2shacl.runtime.runs import resume_run

answer = {"interaction_id": outcome.interaction["interaction_id"], "action": "decline", "option_id": None, "note": None}
outcome = resume_run(outcome.run_directory, answer)
```

A batch is executed by `execute_run` too (or `text2shacl.runtime.batch_runs.execute_batch`); its outcome lists
each item's result and, for a combined batch, the composed document. An interrupted batch continues with
`text2shacl.runtime.batch_runs.resume_batch`.

## Workflows without a run directory

`text2shacl.workflows.create_system(name, config)` builds a workflow, and its `generate(request)` returns the
generation result in memory: there is no run directory, no tracing files and no checkpoint, so nothing can be resumed
(the shared ontology store and embedding cache are still used and may be updated). A run that would ask a person raises `RunSuspended` instead of returning a result. This is
how the evaluation adapters and the tests drive a workflow; an application normally uses `execute_run`, which adds
the run directory, the tracing levels, human-in-the-loop resumption and the exit status.

```python
from text2shacl.config import build_generation_request, load_run_config
from text2shacl.workflows import create_system

config = load_run_config("examples/single/minimal.yaml")
system = create_system(config.system.name, config)
system.preflight(build_generation_request(config))   # every check that needs no model call
result = system.generate(build_generation_request(config))
print(result.status, result.shape)
```
