# Introduction

Text2SHACL is an ontology-guided framework that translates data requirements written in natural language into
[SHACL](https://www.w3.org/TR/shacl/) shapes. Given a requirement and a domain ontology (OWL or RDFS), it decomposes
the requirement into atomic constraints, grounds each one in the ontology's vocabulary, implements it as SHACL Core
or SHACL-SPARQL, checks it, and composes one SHACL document with an explicit status and the decisions a person should
review.

Language models interpret the requirement within fixed bounds: structured prompts with explicit criteria and reply
formats, candidate terms retrieved from the ontology instead of free-form IRIs, code checks on every reply, and
rule-based compilation wherever the meaning allows it.

!!! note "What a status means"
    Every run ends `READY`, `REVIEW_REQUIRED` or `FAILED`. `READY` means that every *applicable automatic check*
    passed and nothing was left for review. It does not certify that the shapes express what the author of the
    requirement meant: formal validity is not semantic equivalence.

!!! note "Review draft"
    This documentation describes the intended 2.0.0 release. Passages marked <span class="t2s-planned">final release</span> describe behaviour of that
    release that this copy does not implement yet; commands without that mark work in this copy. Installation from
    PyPI and the public address of this site become available when the release is published.

## How it works

The default workflow, `full`, runs three phases, described in detail in [Architecture](architecture.md):

- **Understanding** interprets the requirement against the ontology. The *Requirement Decomposer* splits it into
  atomic constraints, the *Ontology Linker* maps each mention to an ontology term (exact, lexical and vector
  retrieval), the *Target Selector* chooses what each constraint validates, and the *Semantic Grounder* writes each
  constraint in a semantic intermediate representation (Semantic IR). Missing information becomes an explicit
  assumption or review, never a silent guess.
- **Generation** implements each constraint. The *Constraint Planner* chooses SHACL Core or compiled SHACL-SPARQL for
  what the Semantic IR represents; a *Direct SPARQL Synthesizer* handles admitted conditions outside it. A *Constraint
  Validator*, a *Constraint Critic* (for synthesized queries) and a bounded correction loop check and repair each
  artifact.
- **Composition** assembles the approved artifacts into one document, validates it as a whole, applies the
  uncertainty policy that decides the status, and lets a *Document Composer* organize the shapes when a deterministic
  check finds the result equivalent.

Five more workflows are registered for controlled comparisons: `few_shot` and four ablations
([Workflow variants](workflows.md)). In `hitl` mode a run can stop with a question for a person and continue with the
answer ([Human-in-the-loop](hitl.md)); <span class="t2s-planned">final release</span> in an interactive terminal, the question is asked directly.

## Where to go next

- [Installation](installation.md) and [Quickstart](quickstart.md): install the package and run the first example.
- [Configuration](configuration.md), [Ontologies](ontologies.md), [Generating SHACL](generating.md) and
  [Output and tracing](output.md): what a run takes and what it writes.
- [Python library](python.md) and [HTTP API](http-api.md): Text2SHACL from code or as a service.
- [Evaluation](evaluation.md): the NL2SHACL-Bench protocol and how to reproduce it.

Text2SHACL is research software developed at CiTIUS – Universidade de Santiago de Compostela. Its source code is
released under the Apache License 2.0. See [Citation](citation.md) for its authors, how to cite it and its licence.

<div class="t2s-partners" markdown>
![CiTIUS](assets/logos/citius_logo_positive.png)
![Universidade de Santiago de Compostela](assets/logos/usc_logo.png){ .t2s-usc }
</div>
