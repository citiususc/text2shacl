# Architecture

This page describes the architecture of the `full` workflow, the complete method. The other
[workflow variants](workflows.md) remove or replace parts of it; not every variant runs every component described
here. The figures are the reference diagrams of the method (select a figure to open its PDF at full size).

A running example is used throughout. The ontology defines the classes `ex:Employee` and `ex:Department` and the
properties `ex:employeeId`, `ex:salary`, `ex:worksFor` (from an employee to a department) and `ex:salaryLimit`. The
requirement is:

> Every employee must have exactly one employee ID, and their salary must not exceed the salary limit of their
> department.

## System overview

<figure class="t2s-figure" markdown>
[![Text2SHACL system overview: a natural-language requirement and an OWL/RDFS ontology enter three phases, Understanding, Generation and Composition, with optional human interaction; the output is a Turtle SHACL document with a status, assumptions and reviews.](assets/figures/architecture/system_overview.svg)](assets/figures/architecture/system_overview.pdf)
<figcaption markdown="span">System overview. Open the [PDF](assets/figures/architecture/system_overview.pdf) at full size.</figcaption>
</figure>

Text2SHACL translates a domain requirement written in natural language into SHACL. Its inputs are the requirement and
a domain ontology (OWL or RDFS); configuration, domain context and human interaction are optional. The ontology
provides the vocabulary and the relations of the knowledge graph the shapes will validate.

Language models interpret the requirement within predefined bounds:

- each prompt states the task, its criteria and a structured reply format, and lists the options the model may
  choose from;
- every reply is checked by code before it is used;
- ontology terms are retrieved as candidates for the model to choose from, never written freely;
- whatever can be compiled by rules is compiled by rules.

The work is organized in three phases. **Understanding** interprets the requirement, **Generation** implements and
verifies each constraint, and **Composition** assembles the document, applies the uncertainty policy and records the
state. A phase can revisit an earlier decision when it needs to. The diagrams distinguish LLM components from code
components, shared decisions, normal and conditional flows, and queries to the ontology.

The output is a SHACL document in Turtle and a status, `READY`, `REVIEW_REQUIRED` or `FAILED`, with the
assumptions made and the reviews left to a person. In `hitl` mode a person can be asked to confirm, correct or answer
"I don't know" at bounded points ([Human-in-the-loop](hitl.md)).

In the example, Text2SHACL finds two constraints: **C1**, a cardinality on the employee ID, and **C2**, a comparison
between an employee's salary and the salary limit of the employee's department.

## Understanding

<figure class="t2s-figure" markdown>
[![The Understanding phase: Requirement Decomposer, Ontology Linker, Target Selector, Ontology Context and Semantic Grounder, followed by semantic gap resolution; the output is a Semantic IR per constraint.](assets/figures/architecture/understanding.svg)](assets/figures/architecture/understanding.pdf)
<figcaption markdown="span">Understanding. Open the [PDF](assets/figures/architecture/understanding.pdf) at full size.</figcaption>
</figure>

Understanding interprets the requirement with the ontology and expresses each constraint in a **Semantic IR**, an
intermediate representation independent of SHACL. Keeping meaning separate from syntax lets the later phases compile
it by rules.

1. **Requirement Decomposer** (LLM). It splits the requirement into constraints that can each be validated on their
   own. Alternatives and conditions stay together, the subject is repeated when a part needs it, and statements
   without a condition to validate are identified and excluded. Code checks the split: every sentence of the
   requirement must be covered by one constraint (its declared source fragment, or its text) or one excluded
   statement holding at least half of the sentence's distinct content words (a heuristic, not a proof of
   completeness). Each uncovered sentence gets one more classification call, within fixed limits on classifications
   and constraints, and what remains uncovered goes to review. Each constraint inherits the scope of the
   requirement.
   *Example:* C1 "Every employee must have exactly one employee ID." and C2 "Every employee's salary must not exceed
   the salary limit of their department."
2. **Ontology Linker** (LLM with retrieval). A term catalog holds the ontology's IRIs, types, names and descriptions.
   The model extracts the mentions of each constraint and the type each should have; code checks that each mention
   occurs in the text. Candidates are retrieved by exact name, by lexical similarity (normalized Levenshtein) and,
   optionally, by vector similarity over the terms' names, descriptions and relations, and the rankings are fused
   with Reciprocal Rank Fusion, exact matches first. The model then selects a candidate, or abstains, on the
   evidence; code checks the candidate, the evidence and the type. Selected terms become *authorized* for the
   components downstream (configured terms are authorized too; a target derived by a fallback rule below is recorded
   with its derivation).
   *Example:* in C2, "employee" and "department" are classes, "salary" and "salary limit" properties. For "salary
   limit", `ex:salary` is a candidate by similarity and `ex:salaryLimit` an exact match ranked first; the model
   selects `ex:salaryLimit`, which is authorized.
3. **Target Selector** (LLM). It identifies the nodes each constraint validates, typically a class. A target set by
   the user or inherited from the requirement is used as is; otherwise the model chooses among the linked classes,
   and rule-based fallbacks apply with a recorded assumption (such as the unique declared domain of an authorized
   property, or every subject of `rdf:type` as a last resort).
   *Example:* the target of C1 and C2 is `ex:Employee`, not `ex:Department`.
4. **Ontology Context**. Agents never receive the whole ontology. They ask bounded questions about the terms they
   work with: domains, ranges, hierarchies, inverses and connecting paths, with limits on the number of requests and
   results. Something discovered through Ontology Context is not authorized by that alone: the Linker must admit it.
   *Example:* in C2, `ex:worksFor` connects an employee to a department through its domain and range.
5. **Semantic Grounder** (LLM). It chooses the IR types (cardinality, value type, comparison, logical operators,
   paths, ...) and their fields from the evidence, the target, the links and the context. Code checks the structure,
   the authorized terms and the evidence for conditions and values; an unusable reply is retried once with the
   problem stated. The Grounder may also report missing information, a condition outside the IR's expressivity
   (such as some aggregations), or that there is nothing to validate.
   *Example:* C1 becomes a `CARDINALITY` on the path `ex:employeeId` with minimum 1 and maximum 1, with the evidence
   "exactly one".

**Semantic gap resolution.** When a constraint cannot be grounded completely, Text2SHACL revisits linking, context
or interpretation, for up to three rounds by default, or asks a person in `hitl` mode. Resolution is not guaranteed.
*Example:* in C2 the mention "their department" leaves a `MISSING_TERM`. `ex:worksFor` is found as a candidate, the
Linker selects and authorizes it, and a contextual assumption is recorded (it is not an exact match). Grounding is
repeated, and C2 becomes a `COMPARISON` whose left side is `ex:salary`, operator `<=`, and right side the path
`ex:worksFor/ex:salaryLimit`.

The output of Understanding is, for each constraint, a Semantic IR, a complex condition admitted for direct
synthesis, missing information, or nothing to validate.

## Generation

<figure class="t2s-figure" markdown>
[![The Generation phase: the Constraint Planner routes each constraint to the SHACL Core generator, the SPARQL compiler or the Direct SPARQL Synthesizer; the Constraint Validator, the Constraint Critic and correction check and repair each artifact.](assets/figures/architecture/generation.svg)](assets/figures/architecture/generation.pdf)
<figcaption markdown="span">Generation. Open the [PDF](assets/figures/architecture/generation.pdf) at full size.</figcaption>
</figure>

1. **Constraint Planner** (code). It decides whether the IR can be expressed in SHACL Core with the supported
   constructs; if not, it is compiled to SHACL-SPARQL. Core is the default route; only when the user's generation
   guidance expresses a route preference is a model consulted, and it may choose only among admissible routes.
   *Example:* C1 is a SHACL Core cardinality. C2 cannot use `sh:lessThanOrEquals`, which needs a single property on
   its right side while here it is a path of two properties, so C2 goes to the SPARQL compiler.
2. **Implementation.**
    - The *SHACL Core generator* builds node and property shapes from the plan: a cardinality becomes `sh:minCount`
      and `sh:maxCount`, a conjunction `sh:and`, and so on.
    - The *SPARQL compiler* builds the graph patterns, paths and filters of a violation, turns the logic of a
      violation into its query form (an `AND` of conditions to satisfy becomes a `UNION` of violations), and wraps
      it in `sh:sparql` / `sh:select` with `SELECT DISTINCT $this`. No language model is involved.
    - The *Direct SPARQL Synthesizer* (LLM) is used only for an interpreted condition outside the IR that the planner
      admits (certain aggregations, for example). The model writes the query and states what it means, using the
      target, the authorized terms, the context and the interpretation; a preflight checks parsing, safety and IRIs
      before the query is wrapped.

    *Example:* C1 gets `ex:employeeId` with `sh:minCount 1` and `sh:maxCount 1`. For C2 the compiled query is, in a
    simplified form for comparable numeric values,
    `SELECT DISTINCT $this WHERE { $this ex:salary ?s . $this ex:worksFor/ex:salaryLimit ?limit . FILTER(?s > ?limit) }`;
    the query actually generated also reports pairs of values that cannot be compared.
3. **Constraint Validator** (code). It checks each artifact: SHACL-for-SHACL, RDF structure and paths, targets,
   SPARQL safety, authorized terms, consistency with the plan, and the provenance of each contribution. SPARQL
   safety means a single `SELECT` of `$this`, no update, remote or graph access (`SERVICE`, `LOAD`, `INSERT`,
   `GRAPH`, ...), no `MINUS` or `VALUES`, no IRI built at run time, and only authorized IRIs. These checks do not
   prove that a shape means what the requirement says.
   *Example:* C1 and C2 pass.
4. **Constraint Critic** (LLM and code), only for queries written by the Direct SPARQL Synthesizer. From the
   interpretation established in Understanding, and without seeing the query or its stated meaning, a model proposes
   behaviour cases; code builds the RDF graphs, validates them with the query and compares the expected and observed
   violations. A second model call compares the Synthesizer's stated meaning with the interpretation, without seeing
   the query or the test results. The verdict requires agreement and enough diversity of cases. This is an internal
   check, not an evaluation against a gold standard.

**Correction and approval.** A shape is approved once every applicable check passes. Only directly synthesized
artifacts are corrected by a language model, which must keep their meaning, target and terms; checks are repeated,
reusing the cases and expected results when they exist. Correction is bounded (`system.recovery.max_retries`, 5 by
default). A failure that remains is reported to Composition, never turned into an approval.

## Composition

<figure class="t2s-figure" markdown>
[![The Composition phase: assembly with the Final Document Validator, the uncertainty policy that sets the status, and the Document Composer with its conservative fallback.](assets/figures/architecture/composition.svg)](assets/figures/architecture/composition.pdf)
<figcaption markdown="span">Composition. Open the [PDF](assets/figures/architecture/composition.pdf) at full size.</figcaption>
</figure>

1. **Assembly.** The approved shapes are integrated into one graph and serialized in Turtle. The *Final Document
   Validator* checks the document as a whole: SHACL-for-SHACL, targets, references, SPARQL safety, serialization
   round-trip and digest, and the ownership of every contribution. An eligible document defect can be repaired
   through generation, within the existing limits. Simple cardinality conflicts (such as `sh:minCount 3` and
   `sh:maxCount 1` on the same target and path) are detected and reported for a person to review; they do not
   change the document, its validation or the status, and no satisfiability check is made.
   *Example:* C1 and C2 give two node shapes on `ex:Employee`, and no conflict is found.
   When the result is incomplete, an eligible constraint may get a *last-resort draft* (LLM and code): a model
   proposes a provisional implementation that keeps the meaning already decided, and code admits it only after the
   structural, safety, target and authorized-term checks. A review proposal is then built from the approved shapes
   and the admitted drafts. A draft that was not approved is never `READY`.
2. **Uncertainty policy.** *Assumptions* are provisional decisions that are recorded; *reviews* need a person's
   inspection. Unresolved constraints, unapproved drafts and missing evidence always require review; whether other
   decisions do depends on `system.review_sensitivity` (1.0 by default: every admitted uncertainty is a review).
   *Example:* the contextual assumption on `ex:worksFor` in C2; with a review sensitivity of 0.0 it is accepted
   without review.
   The status follows: `READY` when the result is complete, approved, valid and has no blocking review;
   `REVIEW_REQUIRED` when the output is usable but needs review; `FAILED` when there is no usable output. A valid
   document is not proof of semantic equivalence with the requirement.
3. **Document Composer** (LLM and code). A model proposes the names, groups and descriptions of the shapes as a plan;
   rules group only shapes with the same target and status. Code checks that every contribution appears exactly
   once and that structure, targets and SPARQL are preserved, with a conservative equivalence check; otherwise the
   document is kept as assembled. A rejected plan is retried once; a proposal is not always accepted.
   *Example:* C1 and C2 are grouped into `shape:EmployeeShape`, with the cardinality and the comparison.

The result records the status, the assumptions and the reviews, linked to the shapes they concern when possible.
