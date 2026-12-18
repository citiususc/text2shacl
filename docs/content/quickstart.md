# Quickstart

This page runs the smallest example of the repository: one requirement over a small library ontology, with the
default workflow (`full`) and a Databricks model.

## 1. Credentials

Credentials never go in a configuration file. Copy `.env.example` to `.env` and set the two Databricks variables
(or export them in the shell):

```bash
cp .env.example .env
# edit .env: DATABRICKS_BASE_URL=..., DATABRICKS_TOKEN=...
```

Keep `.env` private; it is ignored by Git. See [Configuration](configuration.md#credentials-and-env-files) for the
order in which variables are read.

## 2. The configuration

`examples/single/minimal.yaml` names the requirement, the ontology and the model; every other key takes its default:

```yaml
input:
  constraint_file: ../data/requirement.txt   # "Every book must have exactly one ISBN."
  ontology_file: ../data/library.ttl         # a small OWL ontology (Book, Person, isbn, ...)

inference:
  backend: databricks
  model: gpt-oss-120b
```

The model is always given explicitly: use the name your provider serves it under. Paths are relative to the
configuration file.

## 3. Run it

```bash
text2shacl generate --config examples/single/minimal.yaml
```

The command prints the run identifier, its directory and a summary of the result. In a terminal, it also shows the
progress of the run phase by phase while it advances; `--verbose` adds technical detail (see
[Output and tracing](output.md#terminal-output)).

By default the Ontology Linker also uses vector retrieval: the first run over an ontology builds its vector index
with the Databricks embedding endpoint `databricks-qwen3-embedding-0-6b` and stores it for later runs (see
[Ontologies](ontologies.md)). Without access to that endpoint, run with exact and lexical retrieval only:

```bash
TEXT2SHACL_ONTOLOGY_EMBEDDINGS=off text2shacl generate --config examples/single/minimal.yaml
```

## 4. The result

The run writes a directory, `runs/<run_id>/` under the current directory:

- `result.json`: the status (`READY`, `REVIEW_REQUIRED` or `FAILED`), each constraint's route and outcome, and the
  reviews and assumptions;
- `shapes.ttl`: the SHACL document, when the run produced a usable one;
- `details/`: the configuration, the request and the records of each phase (the default tracing level, `SUMMARY`).

The exit status says how the run ended: 0 valid, 1 executed but not valid, 2 invalid configuration or failed
preflight (no model was called), 3 waiting for a person, 4 interrupted (for example, a budget was exhausted). See [Output and tracing](output.md) for every file.

## Next steps

- `examples/single/advanced.yaml` lists every configuration key with its default and allowed values.
- `examples/batch/` holds two batch configurations ([Generating SHACL](generating.md#batches)).
- [Human-in-the-loop](hitl.md) shows how a run can ask a person and continue.
