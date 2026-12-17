"""SHACL profiles, document validation and recovery on retained routes."""

import hashlib
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


from text2shacl.workflows import FullWorkflow  # noqa: E402
from text2shacl.shacl.profiles import effective_profiles  # noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflowConfig  # noqa: E402
from text2shacl.runtime.tracing import TraceConfig  # noqa: E402
from tests.support.workflow import (  # noqa: E402
    CORE,
    EXISTS_QUERY,
    DIRECT,
    SPARQL,
    Run,
    cases,
    correction,
    direct,
    inspect_sparql_query,
    review,
    sent_payload,
)


# SO-R: generated-node profile repair remains tested through the admitted Direct contract.
SYNTH = DIRECT
COMPARISON_QUERY = EXISTS_QUERY.replace("SELECT DISTINCT $this WHERE", "SELECT DISTINCT $this\nWHERE")
synthesized = direct

CHECKS = []
SH_ = "@prefix sh: <http://www.w3.org/ns/shacl#> .\n"
# Layout rules a query's text controls: HOW, never WHAT.
MULTILINE = SH_ + ('<urn:rules#Layout> a sh:NodeShape ; sh:targetClass sh:SPARQLConstraint ;\n'
                   '  sh:property [ sh:path sh:select ; sh:pattern "^SELECT DISTINCT \\\\$this\\nWHERE" ] .\n')
ONE_LINE = SH_ + ('<urn:rules#OneLine> a sh:NodeShape ; sh:targetClass sh:SPARQLConstraint ;\n'
                  '  sh:property [ sh:path sh:select ; sh:pattern "^SELECT DISTINCT \\\\$this WHERE" ] .\n')
# About a domain term the decided meaning names: not repairable without changing WHAT.
FOREIGN_TARGET = SH_ + ('<urn:rules#TargetNs> a sh:NodeShape ; sh:targetObjectsOf sh:targetClass ;\n'
                        '  sh:pattern "^urn:other:" .\n')
# Across shapes: no two property shapes on one path (judged on Text2SHACL's IRI-named shapes only).
UNIQUE_PATH = SH_ + ('<urn:rules#UniquePath> a sh:NodeShape ; sh:targetSubjectsOf sh:path ;\n'
                     '  sh:sparql [ a sh:SPARQLConstraint ; sh:message "another property shape uses this path" ;\n'
                     '    sh:select """SELECT $this WHERE { FILTER(STRSTARTS(STR($this), "http://example.org/shapes/")) '
                     '$this <http://www.w3.org/ns/shacl#path> ?p . ?other <http://www.w3.org/ns/shacl#path> ?p . '
                     'FILTER(?other != $this) }""" ] .\n')
# On the SPARQL wrapper code builds on every route (the root node shape): no model can change it.
LABELLED_ROOT = SH_ + ('@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n'
                       '<urn:rules#Labelled> a sh:NodeShape ; sh:targetSubjectsOf sh:sparql ;\n'
                       '  sh:property [ sh:path rdfs:label ; sh:minCount 1 ] .\n')
SMALL_MIN = SH_ + ('<urn:rules#SmallMin> a sh:NodeShape ; sh:targetSubjectsOf sh:minCount ;\n'
                   '  sh:property [ sh:path sh:minCount ; sh:maxInclusive 10 ] .\n')
TWO_PER_CLASS = SH_ + ('<urn:rules#OnePerClass> a sh:NodeShape ; sh:targetSubjectsOf sh:targetClass ;\n'
                       '  sh:sparql [ a sh:SPARQLConstraint ; sh:message "another shape targets this class" ;\n'
                       '    sh:select """SELECT $this WHERE { $this <http://www.w3.org/ns/shacl#targetClass> ?c . '
                       '?other <http://www.w3.org/ns/shacl#targetClass> ?c . FILTER(?other != $this) }""" ] .\n')
BASE = ("@prefix ex: <http://example.org/lib#> . @prefix sh: <http://www.w3.org/ns/shacl#> .\n"
        "<urn:base#BookShape> a sh:NodeShape ; sh:targetClass ex:Book ;\n"
        "  sh:property [ sh:path ex:author ; sh:maxCount 3 ] .\n"
        "<urn:base#PersonShape> a sh:NodeShape ; sh:targetClass ex:Person ;\n"
        "  sh:property [ sh:path ex:age ; sh:minCount 1 ] .\n")
# In scope (Book/author), so imported by restrictive — and too strict for SMALL_MIN.
STRICT_BASE = BASE.replace("sh:path ex:author ; sh:maxCount 3", "sh:path ex:author ; sh:minCount 50")
# Book/author as an IRI-named shape (Astrea style): a second property shape on the generated path once merged.
NAMED_BASE = ("@prefix ex: <http://example.org/lib#> . @prefix sh: <http://www.w3.org/ns/shacl#> .\n"
              "<urn:base#BookShape> a sh:NodeShape ; sh:targetClass ex:Book ; sh:property <urn:base#BookAuthor> .\n"
              "<urn:base#BookAuthor> a sh:PropertyShape ; sh:path ex:author ; sh:maxCount 9 .\n")
# Loan/startDate: the guidance for the SPARQL synthesizer and the corrector of the comparison.
LOAN_BASE = ("@prefix ex: <http://example.org/lib#> . @prefix sh: <http://www.w3.org/ns/shacl#> .\n"
             "<urn:base#LoanShape> a sh:NodeShape ; sh:targetClass ex:Loan ;\n"
             "  sh:property [ sh:path ex:startDate ; sh:maxCount 1 ] , [ sh:path ex:fine ; sh:minCount 1 ] .\n")
IRIS = inspect_sparql_query(COMPARISON_QUERY)["iris"]
ONE_LINE_QUERY = COMPARISON_QUERY.replace("SELECT DISTINCT $this\nWHERE", "SELECT DISTINCT $this WHERE")
def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def profiles(*custom, generic=True):
    return effective_profiles(generic, [(f"rules/p{n}.ttl", text, hashlib.sha256(text.encode()).hexdigest())
                                        for n, text in enumerate(custom)])




def go(run, validation_profiles=(), budget=5, synth=None, trace=None):
    run.system = FullWorkflow(
        FullWorkflowConfig(recovery_max_retries=budget), models=run.models,
        run_id_factory=lambda: "run-fixed", validation_profiles=validation_profiles,
        trace_config=trace, ontology_linker_runner_factory=run.linker_factory)
    if synth:
        for cid in synth:
            run.script("critic_cases", cases(cid)).script("critic_review", review(cid))
        run.result = run.system.generate(run.request)
    else:
        run.result = run.system.generate(run.request)
    return run.result


def attempts(run):
    return [(a["index"], a["mechanism"], a["originating_check"], a["outcome"])
            for a in run.details["recovery"]["attempts"]]


def outcomes(run, node):
    return [e["outcome"] for e in run.events(node)]


def for_review(result, complete=True):
    # ``complete=False`` where C2 is the Loan path comparison with no approved artifact: R4 abstains on it (its
    # bounded domain, tests/integration/workflows/test_fallback_admission.py B), so C2 has no contribution.
    """Not accepted automatically (valid false, never READY), yet the best structurally usable document is kept for
    human review (REVIEW_REQUIRED); a profile or merge finding never makes the SHACL structurally unusable."""
    return (not result.valid and result.status == "REVIEW_REQUIRED" and bool(result.shape)
            and result.artifact_valid is True and result.document_complete is complete)


def main():
    shacl_for_shacl()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


# -- F1 ---------------------------------------------------------------------------------------------------------

def shacl_for_shacl():
    run = Run(CORE)
    result = go(run, profiles())
    check("generic profile on: every approved artifact and the Text2SHACL document pass it; valid; the profile listed",
          result.valid and outcomes(run, "validate_profiles") == ["PASS"]
          and run.details["document_profile_validation"]["status"] == "PASS"
          and [p["profile_id"] for p in run.details["validation_profiles"]] == ["generic:shacl-shacl.ttl"])
    run = Run(CORE)
    result = go(run, profiles(generic=False))
    check("no profile (generic off, none custom): no profile step at all — the internal invariants (meta-validation, "
          "final validation) still run; valid",
          result.valid and outcomes(run, "validate_profiles") == ["no_profiles"]
          and run.details["document_profile_validation"] is None
          and run.details["final_validation"]["status"] == "VALID")
    run = Run(CORE)
    go(run, profiles(MULTILINE, ONE_LINE))
    check("custom profiles come after the generic one, each named by its position and file",
          [p["profile_id"] for p in run.details["validation_profiles"]]
          == ["generic:shacl-shacl.ttl", "custom[0]:p0.ttl", "custom[1]:p1.ttl"])

    # A repairable violation of a synthesized artifact: corrected, the full route again, the profile again.
    run = Run(CORE, SYNTH).script("direct_synthesizer", synthesized(ONE_LINE_QUERY, "C2")) \
        .script("corrector", correction(COMPARISON_QUERY, IRIS))
    result = go(run, profiles(MULTILINE), synth=["C2"])
    sent = sent_payload(run.models["corrector"].calls[0])
    check("a synthesized artifact violates a custom profile through a node it generated: repairable — the Corrector "
          "(FROM_REQUIREMENT) repairs it, then the full revalidation and the same profiles again: valid",
          result.valid and outcomes(run, "validate_profiles") == ["PASS", "FAIL", "PASS"]
          and outcomes(run, "revalidate_corrected")[-1] == "VALID"
          and attempts(run) == [(1, "CORRECT_FROM_REQUIREMENT", "SHACL_PROFILE", "CORRECTED")] and not run.unused())
    findings = sent["shacl_profile_findings"]
    check("the correction receives the same decided meaning, the profile, the check, the failing focus node and its "
          "fragment, the artifact in force (and a note: HOW, never WHAT)",
          sent["decided_meaning"]["semantic_constraint"]["expression"]["kind"] == "COMPLEX_CONDITION"
          and sent["current_query"] == ONE_LINE_QUERY and findings["profile_ids"][-1] == "custom[0]:p0.ttl"
          and findings["violations"][0]["focus_node"].endswith("R1-C2-sparql")
          and findings["violations"][0]["component"].endswith("PatternConstraintComponent")
          and any("select" in line for line in findings["violations"][0]["fragment"])
          and "never WHAT" in findings["note"] and "profile_violation" in sent["issue_codes"])
    attempt = run.details["recovery"]["attempts"][0]
    check("the attempt records the profile and the failing focus node (originating_check SHACL_PROFILE)",
          attempt["profile"] == {"scope": "ARTIFACT", "profile_ids": ["custom[0]:p0.ttl"],
                                 "focus_nodes": ["http://example.org/shapes/R1-C2-sparql"]})

    for budget, script, trail in (
            (0, [], []),
            (1, [correction(ONE_LINE_QUERY.replace("WHERE {", "WHERE  {", 1), IRIS)],
             [(1, "CORRECT_FROM_REQUIREMENT", "SHACL_PROFILE", "CORRECTED")])):
        run = Run(CORE, SYNTH).script("direct_synthesizer", synthesized(ONE_LINE_QUERY, "C2"))
        run.script("corrector", *script)
        result = go(run, profiles(MULTILINE), budget=budget, synth=["C2"])
        check(f"budget {budget}: the profile keeps failing, the recovery stops at the budget (no attempt "
              f"{budget + 1}); C1 approved but complete-only: valid false, kept for review",
              for_review(result, complete=False) and attempts(run) == trail
              and run.entry("C1")["status"] == "APPROVED_NOT_EMITTED" and not run.unused())

    run = Run(CORE, SYNTH).script("direct_synthesizer", synthesized(ONE_LINE_QUERY, "C2")) \
        .script("corrector", correction(COMPARISON_QUERY.replace('> "18"', '>= "18"'), IRIS))
    result = go(run, profiles(MULTILINE), budget=1, synth=["C2"])
    check("a profile never authorizes a change of WHAT: a correction that satisfies the layout but flips the "
          "comparison is caught by the full revalidation (the Critic's frozen cases); never emitted",
          for_review(result, complete=False) and outcomes(run, "revalidate_corrected")[-1] == "VALID"
          and run.entry("C2")["validation_status"] == "VALID" and not run.entry("C2")["approved"]
          and run.entry("C2")["critique_status"] == "REJECTED" and not run.unused())

    # A deterministically compiled artifact is never patched; Nor is its GROUNDED meaning handed to the
    # direct synthesizer — the compiled route's failure is the diagnosis.
    run = Run(SPARQL)
    result = go(run, profiles(ONE_LINE))
    check("a compiled SPARQL artifact fails a profile: never corrected, never rerouted to the direct synthesizer — "
          "nothing spent, terminal: its own route's failure (COMPILED_SPARQL, validation_failed); FAILED",
          result.status == "FAILED" and not result.valid and attempts(run) == []
          and outcomes(run, "validate_profiles") == ["FAIL"]
          and (run.entry("C1")["status"], run.entry("C1")["reason_code"], run.entry("C1")["generation_mode"])
          == ("NOT_APPROVED", "validation_failed", "COMPILED_SPARQL")
          and run.calls("direct_synthesizer") == 0 and run.calls("corrector") == 0 and not run.unused())

    run = Run(CORE)
    result = go(run, profiles(FOREIGN_TARGET))
    # The only constraint is GROUNDED and its Core route ran: its failure is final, no HITL draft replaces it.
    check("a violation about a domain term (the target class the decided meaning names): non-repairable — no "
          "correction, no fallback, no draft, nothing spent; FAILED with the profile's own reason",
          result.status == "FAILED" and not result.valid and outcomes(run, "validate_profiles") == ["FAIL_NON_REPAIRABLE"]
          and attempts(run) == [] and run.details["implementation_fallbacks"] == []
          and not run.details.get("hitl_drafts") and run.models["hitl_draft_fallback"].calls == []
          and run.entry("C1")["generation_mode"] == "COMPILED_CORE" and not run.entry("C1")["approved"])

    run = Run(CORE, SYNTH).script("direct_synthesizer", synthesized(COMPARISON_QUERY, "C2"))
    result = go(run, profiles(LABELLED_ROOT), synth=["C2"])
    check("a violation of the SPARQL wrapper (the root code builds the same on every route; a model writes only "
          "the query): non-repairable — no correction, no fallback, nothing spent",
          for_review(result, complete=False) and attempts(run) == []
          and "FAIL_NON_REPAIRABLE" in outcomes(run, "validate_profiles") and run.calls("corrector") == 0
          and not run.unused())

    refusal = {"status": "FAILED", "constraint_id": "C1", "reason_code": "semantics_not_implementable", "detail": "x"}
    run = Run(DIRECT).script("direct_synthesizer", direct(EXISTS_QUERY.replace(
        "SELECT DISTINCT $this WHERE", "SELECT DISTINCT $this\nWHERE"), "C1")) \
        .script("critic_cases", cases("C1")).script("critic_review", review("C1")).script("corrector", refusal)
    result = go(run, profiles(ONE_LINE))
    check("a decided COMPLEX_CONDITION, approved by the critic, then a profile fails: the Corrector (SHACL_PROFILE, "
          "frozen cases) declares no implementation of the same meaning satisfies it — terminal, no further attempt",
          not result.valid and attempts(run) == [(1, "CORRECT_FROM_REQUIREMENT", "SHACL_PROFILE", "FAILED")]
          and sent_payload(run.models["corrector"].calls[0])["correction_kind"] == "SHACL_PROFILE"
          and not run.unused())

    run = Run(CORE, CORE, grounder=[CORE["ground"]("C1"), CORE["ground"]("C2")])
    result = go(run, profiles(TWO_PER_CLASS), budget=0)
    check("a rule across shapes, checked on the Text2SHACL document: each violation attributed to the constraint whose "
          "shapes hold it (C1, C2); no budget: terminal, kept for review",
          for_review(result) and outcomes(run, "validate_profiles") == ["PASS", "PASS"]
          and run.details["document_profile_validation"]["owners"] == {"C1": 1, "C2": 1}
          and outcomes(run, "validate_document_profiles") == ["terminal"])

    with tempfile.TemporaryDirectory() as directory:
        run = Run(CORE, SYNTH).script("direct_synthesizer", synthesized(ONE_LINE_QUERY, "C2")) \
            .script("corrector", correction(COMPARISON_QUERY, IRIS))
        go(run, profiles(MULTILINE), synth=["C2"],
           trace=TraceConfig(level="SUMMARY", run_directory=directory, layout="run"))
        with open(os.path.join(directory, "events.jsonl"), encoding="utf-8") as handle:
            steps = [json.loads(line) for line in handle if '"record": "step"' in line]
    recovered = [s["recovery"] for s in steps if s["recovery"]]
    check("F5 SUMMARY trace: the profile steps, and the recovery step tagged SHACL_PROFILE with its index, the "
          "profile and the focus node; the one budget (no other counter)",
          [s["outcome"] for s in steps if s["technical_node"] == "validate_profiles"] == ["PASS", "FAIL", "PASS"]
          and recovered == [{"index": 1, "max_retries": 5, "mechanism": "CORRECT_FROM_REQUIREMENT",
                             "reason_code": "shacl_profile_violation", "originating_check": "SHACL_PROFILE",
                             "profile": {"scope": "ARTIFACT", "profile_ids": ["custom[0]:p0.ttl"],
                                         "focus_nodes": ["http://example.org/shapes/R1-C2-sparql"]}}])


# -- F2 ---------------------------------------------------------------------------------------------------------



# -- F3 ---------------------------------------------------------------------------------------------------------


if __name__ == "__main__":
    main()
