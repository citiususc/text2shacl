# Configuration

A run is described by one YAML file, the *run configuration*. The loader is strict: an unknown key, a wrong type or a
value out of range is a configuration error (exit status 2) before any model is called. Input paths are relative to the
configuration file; `output.output_dir` is relative to the current directory. `examples/single/minimal.yaml` shows the smallest valid configuration;
`examples/single/advanced.yaml` lists every key with its default, its allowed values and a comment. Each run writes
every effective value, after defaults, to its configuration record (see [Output and tracing](output.md)).

## Sections

| Section | What it sets |
|---|---|
| `system` | the workflow (`name`), `interaction_mode` (`automatic` or `hitl`), `review_sensitivity` (0.0–1.0), Ontology Context rounds (`context_rounds`), correction attempts (`recovery.max_retries`, default 5) and, for `few_shot`, the demonstrations |
| `input` | the requirement (`constraint` or `constraint_file`), the ontology (`ontology` or `ontology_file`), optional domain context, SHACL generation guidance, supplementary values and semantic clarifications; batch settings (`batch`, `batch_mode`, `constraints_file`) |
| `target` | an optional, authoritative target (`iri`, `type`: `class`, `node`, `subjects_of`, `objects_of`) and anchoring property |
| `generation` | the namespace and prefix of the generated shapes, extra prefixes |
| `inference` | `backend` (`databricks` or `hugging_face`) and `model` (both required), temperature, token limit, timeouts, provider retries, a preventive rate limit, chat template profile, and per-role overrides (`agents`) |
| `ontology_linker` | the semantic (vector) channel, the hybrid retrieval parameters, Ontology Context for the Linker |
| `ontology_context` | Ontology Context for the agents after the Linker |
| `budgets` | limits on logical model calls and Ontology Context requests, per run and per constraint |
| `validation` | the packaged SHACL-for-SHACL profile and extra custom profiles (validation only) |
| `tracing` | `mode` (`OFF`, `SUMMARY`, `FULL`) and `capture_model_io` ([Output and tracing](output.md)) |
| `output` | `run_id` and `output_dir` (the run directory; never overwritten) |

An inline value and a file for the same input may both be given: the inline value wins and the shadowed file is
recorded (its path, and its SHA-256 when it exists). The domain context informs interpretation but never authorizes a term absent from the
ontology; the SHACL generation guidance says how meanings are implemented and organized, never what they mean.

## Models and agent roles

Every language-model call belongs to one of 13 agent roles. Nine are built for every run (`decomposer`,
`ontology_mention_extractor`, `ontology_linker`, `ontology_target_selector`, `grounder`, `direct_synthesizer`,
`critic_cases`, `critic_review`, `corrector`); four only when a run needs them (`review_agent`, `guidance_resolver`,
`planner`, `document_composer`). `inference.agents.<role>` overrides, field by field, the backend, model,
temperature, `max_new_tokens`, `model_timeout_seconds`, retries and chat template profile of one role; everything
else is inherited from `inference`. A role that changes backend must also name its model.

- The temperature defaults to 0.0, which does not make results deterministic.
- `max_new_tokens` defaults to 3,000 per call, and 5,000 for `critic_cases` and `document_composer`; a global value
  applies to every role without its own.
- `inference.retries` are technical retries of the provider call (connection errors, timeouts, HTTP 429 and 5xx).
  They never correct a model's output; the correction loop of Generation is `system.recovery.max_retries`.
- `inference.rate_limit` is an optional preventive quota shared by every role and process of the same scope
  (Databricks only).

## Environment variables

`.env.example` lists the variables a run reads:

| Variable | Purpose |
|---|---|
| `DATABRICKS_BASE_URL`, `DATABRICKS_TOKEN` | the Databricks endpoint (`inference.backend: databricks`) |
| `HF_TOKEN` (or `HUGGINGFACEHUB_API_TOKEN`) | gated Hugging Face models (`inference.backend: hugging_face`) |
| `TORCH_DTYPE` | the dtype of local Hugging Face models (`auto`, `float16`, `bfloat16`, `float32`) |
| `TEXT2SHACL_ONTOLOGY_STORE` | where prepared ontologies and vector indexes are stored (default `~/.cache/text2shacl/ontology_store`) |
| `TEXT2SHACL_EMBEDDING_CACHE` | the embedding cache (default `~/.cache/text2shacl/embedding_cache`) |
| `TEXT2SHACL_PROVIDER_STATE_DIR` | directory of the shared rate-limit state (default `~/.cache/text2shacl/provider_state`); the private state of runs goes under its `runtime/` (default `~/.local/state/text2shacl/runtime`, see [Output](output.md)) |
| `TEXT2SHACL_ONTOLOGY_EMBEDDINGS` | `off` disables the vector channel of the persistent index (ablations, offline use); it does not apply to `ontology_linker.semantic.source: in_run` |

Two more are read by the HTTP service: `TEXT2SHACL_DEPLOYMENT_PROFILE` (`local`, the default, or `public`, which
refuses local Hugging Face inference), and `WEB_CONCURRENCY` / `UVICORN_WORKERS`, which must be unset or `1` (the
service runs one process).

Never commit a `.env` file. The HTTP service does not load `.env` files; give it its credentials through the process
environment.

## Credentials and `.env` files

`text2shacl generate` and `text2shacl resume` take their credentials, in this order, from:

1. the process environment;
2. `--env-file FILE`, when given (it must exist; `generate` only);
3. `./.env` in the current directory, or else the `.env` two directories above the installed `text2shacl` package
   (in a source checkout, the repository root).

A file never overrides a variable that is already set. The HTTP service loads no `.env` file.

## Chat template profiles

The agents build their prompts with several consecutive system messages. Some models' chat templates accept only
one, at the beginning (Qwen3.5-122B-A10B on Databricks answers HTTP 400 "System message must be at the beginning").
`inference.chat_template_profile` sets how every request's messages are submitted, on both backends (`databricks`,
`hugging_face`; never for embeddings), for every call of an agent (first calls, consultations, corrections and
format retries alike):

| Value | Messages submitted |
|---|---|
| `auto` (default) | the profile registered for the agent's effective backend and model, else `multi_system` |
| `multi_system` | exactly as built: no transformation |
| `single_system` | the system messages at the start merged into one, their texts joined by a blank line (`\n\n`) in order; every other message unchanged |

`single_system` never moves, drops or rewrites anything else: a system message after a user or assistant message is
refused before the provider is contacted, and so is, when two or more leading system messages must be merged, one
whose content is not text. User and
assistant turns are never merged. A configuration without the key behaves as `auto`.

`auto` resolves, in order: an explicit profile, the exact model id, the model family, then `multi_system`. Ids are
compared after the backend's normalization (on Databricks `qwen35-122b-a10b`, `databricks-qwen35-122b-a10b` and
`system.ai.qwen35-122b-a10b` are the same model) and families are anchored patterns, never substrings. The registry
(`src/text2shacl/inference/chat_template.py`) holds only verified entries:

| Backend | Model or family | Profile |
|---|---|---|
| databricks | `qwen35-122b-a10b` (exact) | `single_system` |
| databricks | `meta-llama-3-3-70b-instruct` (exact) | `multi_system` |
| databricks | GPT-OSS (`gpt-oss-<N>b`) | `multi_system` |
| any | anything else (other Qwen models and every `hugging_face` model included) | `multi_system` |

A model is added with one entry in `_EXACT` (backend and normalized id) or one `FamilyRule` in `_FAMILIES`, once its
template has been verified; the same model may need different profiles on different backends.

The value is global and per agent; an agent without its own inherits the global one, and `auto` follows the agent's
own backend and model:

```yaml
inference:
  backend: databricks
  model: qwen35-122b-a10b
  chat_template_profile: auto        # single_system for this model
  agents:
    grounder:
      chat_template_profile: multi_system
```

```yaml
inference:
  backend: hugging_face
  model: Qwen/Qwen3-Next-80B-A3B-Instruct
  chat_template_profile: single_system   # no hugging_face entry is registered: set it explicitly when needed
```

When a provider (HTTP 400/422 naming the chat template) or a local tokenizer template reports that it refuses the
message structure, the call fails with `ChatTemplateCompatibilityError`: it names the model, the configured and
effective profiles, the profile to configure and the provider's own text. It is not transient, so no provider retry
is spent on it, and the profile is never switched automatically. Any other HTTP 400 stays the provider error it was;
429, 5xx and network errors are retried as before.

Traceability: every model call in the trace records `chat_template_profile` (configured, effective, how it was
chosen, whether the messages were transformed, and the original and submitted message counts). With
`tracing.mode: FULL` and `capture_model_io: true`, a transformed request also keeps `submitted_messages` (exactly
what the provider or the tokenizer template received) next to the original `messages`; an untransformed one is not
duplicated. The effective configuration (`details/config.json`, with `SUMMARY` or `FULL`) records the configured
profiles and every role's effective one. In
NL2SHACL-Bench runs every role's effective profile is part of the run identity: `--resume` refuses a run whose
profiles differ. A manifest written before profiles existed matches only a run in which every role is
`multi_system` (its requests were exactly those); every other identity check (configuration hashes, dataset and
framework commits, protocols, selection) is unchanged.

## Tracing

`tracing.mode` and `tracing.capture_model_io` set how much of a run is written out; they are described with the
output layout in [Output and tracing](output.md).
