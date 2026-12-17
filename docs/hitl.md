# Human-in-the-loop

By default a run is `automatic`: it never waits for a person, and every decision it could not settle on its own is
part of the final result as a *review* or an *assumption*. With `system.interaction_mode: hitl` a run may instead
stop at a few bounded points, ask one question, and continue with the answer.

A person *informs*; the components still decide. An answer is checked like any other evidence before it is used:
the Ontology Linker admits terms, the Target Selector decides targets and the Semantic Grounder interprets values and
readings. A note attached to an answer is recorded but decides nothing.

## Where a run can ask

| Stage | Request type | When |
|---|---|---|
| `TARGET_SELECTION` | `choose_target` | the Target Selector left a real choice among its candidate classes, or found no linked class (the question may then offer a declared domain, or none, and accepts a typed term) |
| `GROUNDING` | `clarify_term` | a mention has no admitted ontology term (`MISSING_TERM`) |
| `GROUNDING` | `provide_value` | a value the constraint needs is missing (`MISSING_VALUE`) |
| `GROUNDING` | `choose_interpretation` | the requirement admits several readings (`AMBIGUOUS_INTERPRETATION`) |
| `REVIEW` | `confirm_review` | a final review checkpoint over an admitted review of the composed result: a term mapping, a target selection, a value assumption or an unrepresented mention |

A semantic gap is asked only when the run's `review_sensitivity` would not let Text2SHACL assume the answer itself.
The limits are fixed: one pending question at a time, at most three questions per constraint, and the same decision
is never asked twice. Answering does not reset any budget.

## Interactive terminal

<span class="t2s-planned">final release</span> When `text2shacl generate` runs in an interactive terminal with `system.interaction_mode: hitl`, the question is asked
in the terminal: its context, the real options it offers and, where the question accepts one, a typed input. The
answer is validated as described below, and the run then continues automatically; no answer file has to be written by
hand. The same limits apply (one pending question, at most three per constraint, no budget reset), and the workflows
and batch modes that offer `hitl` do not change. When the run is not interactive (a script, a pipeline, a terminal
without input), it suspends exactly as described in the next sections. The Python library and the HTTP API keep
their own contracts.

## The question

Today, and in every non-interactive run, a suspended run exits with status 3, writes no result yet, and writes
`interaction_request.json` in its run directory:

```json
{
  "interaction_id": "HI:<run_id>:1",
  "run_id": "<run_id>",
  "constraint_id": "C1",
  "stage": "TARGET_SELECTION",
  "request_type": "choose_target",
  "reason_code": "ambiguous_focus",
  "allowed_actions": ["select", "decline"],
  "options": [{"option_id": "H1", "label": "...", "description": "..."}],
  "evidence": {"constraint_text": "...", "detail": "..."}
}
```

The options are bound by the run to its own identifiers: an answer can only name an option (`H1`, `H2`, ...), never
change what it stands for.

## The answer

In a non-interactive run, the answer is given as a file to `text2shacl resume`. An answer is a JSON object with exactly the fields `interaction_id`, `action`, `option_id` and `note`, plus
`supplied` with `provide`:

| Action | Meaning | Fields |
|---|---|---|
| `select` | choose an offered option | `option_id` |
| `confirm` | confirm Text2SHACL's own decision (final review checkpoint only) | — |
| `provide` | give a typed answer | `supplied`: one `term` (`iri`, `role`: `class`, `property` or `individual`, optional `external`) or one `value` (`lexical_form`, `datatype`: `STRING`, `INTEGER`, `DECIMAL`, `BOOLEAN`, `DATE`, `DATETIME`) |
| `decline` | "I don't know": the decision goes back to Text2SHACL, and the run continues automatically | — |

`note` is always present: `null`, or text of at most 2,000 characters. Only the actions listed in
`allowed_actions` are accepted.

```bash
cat > answer.json <<'JSON'
{"interaction_id": "HI:<run_id>:1", "action": "select", "option_id": "H1", "note": null}
JSON
text2shacl resume runs/<run_id> --answer answer.json
text2shacl resume runs/<batch_run_id> --answer answer.json --item <item id>   # an item of an independent batch
```

`text2shacl resume` always needs `--answer`: it continues a suspended run; it does not restart an interrupted one. An
answer is validated before it is applied, and a suspended state is consumed exactly once: a repeated or stale answer
is refused, and the run stays as it was.

## Limits

- Only the `full` workflow offers `hitl`; `few_shot` and the ablations are automatic only.
- A combined batch is always automatic. In an independent batch, each item may suspend on its own.
- Over HTTP, the same questions are listed by `GET /runs/{id}/reviews` and answered by
  `POST /runs/{id}/reviews/{interaction}/resolve` ([HTTP API](http-api.md)).
