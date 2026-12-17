# Workflow variants

A run's workflow is `system.name` in the run configuration (or `text2shacl generate --system NAME`). Six are
registered; `full` is the default.

| Name | What it is |
|---|---|
| `full` | The complete method: Understanding, Generation, Composition (see [Architecture](architecture.md)). Zero-shot; it refuses demonstrations. |
| `few_shot` | `full` with one solved example (a *demonstration*) given to each LLM agent that has a demonstration contract. |
| `without_decomposer` | The requirement is handled as one unit, without the Requirement Decomposer; everything else as `full`. |
| `without_semantic_ir` | Decomposer, Linker, Target Selector and Ontology Context are kept; no Semantic Grounder, Semantic IR, compilation or IR planning. An LLM strategy planner (Core or SPARQL) and an LLM generator produce the shapes, which then go through Generation's validation and correction as in `full`. |
| `without_understanding` | No Understanding phase: the whole requirement, a deterministic retrieval of the ontology for it, the LLM generator, then validation and correction. |
| `without_correction` | `full` without the whole Validator–Critic–Corrector cycle (the Generation Validator, Critic, Corrector and their recovery loop). Generated artifacts are admitted by the cross-cutting safety checks alone. |

`few_shot` and the ablations are automatic only (a `hitl` request is refused); only `full` offers
[human-in-the-loop](hitl.md) runs. Each ablation records its identity and what it removed in its result.

## Demonstrations (`few_shot`)

```yaml
system:
  name: few_shot
  demonstrations:
    file: my-demonstrations.json   # relative to the run configuration
    set: library                   # the set to use (one set per ontology)
```

A demonstrations file has the format `text2shacl-demonstrations/2`: a JSON object with `format`, `status`,
`description` and `sets`. Each set (one per ontology) has `ontology`, `demonstrations` and `omitted`.

- A **demonstration** belongs to one agent and one call purpose. It has the fields `id`, `agent`, `prompt_version`,
  `purpose`, `source_case_id`, `user`, `assistant`, `decisions`, `ambiguities` and `status`, plus `agent_input`
  (the input its demonstrated call was given) exactly when the agent's reader needs it: the Semantic Grounder's
  demonstrations require it, and every other agent's refuse it. `user` and `assistant`
  are exactly what that agent sends and accepts for the example's input: the message its own builder renders and a
  reply its own reader accepts. A set holds at most one demonstration per agent and purpose.
- **`omitted`** names the agents the set deliberately gives no demonstration, each with the reason. Those agents run
  zero-shot, and the result says so and why (`details.few_shot`).

A demonstration is given as one earlier exchange (user, then assistant) after the agent's system instructions, under
a header saying it is an example of another requirement, never evidence or authorization. Its terms authorize
nothing. A missing set, a file that does not load or validate, a demonstration for an agent without a demonstration
contract, or one for another prompt version is a configuration error, never a silent zero-shot. The result records
which demonstrations were used (identity and hash, never their text).

The 32 demonstrations used in the published NL2SHACL-Bench campaigns are in
`evaluation/nl2shacl/nl2shacl-demonstrations.json`, one set per benchmark ontology. They come from the six records the
benchmark holds out for this purpose. They are part of the benchmark configuration, not of the installed package.
