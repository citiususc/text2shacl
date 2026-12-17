"""NO_CONSTRAINT is a successful outcome, and a CLOSED grounding is stale when a link that built its
requirement-property inventory is superseded.

    python tests/unit/understanding/test_grounder_contract_followup.py

Model-free: scripted runs over the system suite's kits (``test_ontology_grounded_system.Run``) and state-level link
revisions (``FullWorkflow._link_changed``) over real grounding inputs and groundings.

  A  NO_CONSTRAINT product semantics: all / single / mixed, no fallback, no review without an independent reason,
     genuine failure still FAILED, the Decomposer-exclusion case unchanged.
  B  CLOSED dependencies: supporting link superseded (another URI, no_link, same URI), unrelated / other requirement /
     other target links, several dependents, supporting-link provenance.
  M  mutations.
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import sys
import traceback
from contextlib import ExitStack
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

import tests.support.workflow as s  # noqa: E402
from tests.support.target_selection import Model, linking, pick, term  # noqa: E402

import text2shacl.understanding.grounding.grounder as grounder  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.workflows.full.workflow import FullWorkflow as System  # noqa: E402
from text2shacl.understanding.grounding.grounding_input import build_constraint_grounding_input  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

EX = "http://example.org/"
CLASS, DATATYPE = ["class"], ["datatype_property"]
CHECKS, FAILED = [], []
QUIET = [False]


def check(name, condition):
    where = None
    if callable(condition):
        try:
            condition = condition()
        except Exception as exc:  # noqa: BLE001 — RED: what the contract does not do yet
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            where = f"{type(exc).__name__}: {exc} @ {os.path.relpath(frame.filename, REPO)}:{frame.lineno}"
            condition = False
    CHECKS.append(bool(condition))
    if not condition:
        FAILED.append((name, where))
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}" + (f"\n     {where}" if where else ""))


# --- A: NO_CONSTRAINT product semantics ---------------------------------------------------------------------------

def permission(phrase):
    return lambda cid: (lambda m: {"status": "NO_CONSTRAINT", "reason_code": "PERMISSION_ONLY", "phrase": phrase,
                                   "detail": "a permission"})


MAY_PAGES = {"text": "Every Book may have pages.",
             "links": (("Book", "CLASS", s.BOOK, CLASS), ("pages", "PROPERTY", s.PAGES, DATATYPE)),
             "ground": permission("may have pages")}
MAY_AUTHOR = {"text": "Every Book may have an author.",
              "links": (("Book", "CLASS", s.BOOK, CLASS), ("author", "PROPERTY", s.AUTHOR, ["object_property"])),
              "ground": permission("may have an author")}
RUNS = {}


def run_of(name, *kits, **kwargs):
    if name not in RUNS:
        run = s.Run(*kits, **kwargs)
        run.go()
        RUNS[name] = run
    return RUNS[name]


def drafts(run):
    return run.state.get("hitl_drafts") or []


def group_a():
    def all_inert():
        run = run_of("all", MAY_PAGES, MAY_AUTHOR)
        report = run.details["integration_report"]
        return (run.result.status == "READY" and run.result.valid and not run.result.review_required
                and run.details["completion"]["outcome"] == "NO_CONSTRAINTS_TO_ENFORCE"
                and report["no_constraint_ids"] == ["C1", "C2"] and report["expected_constraint_ids"] == []
                and run.details["integration_status"] == "COMPLETE")
    check("A1 every atomic constraint NO_CONSTRAINT: READY (valid), completion NO_CONSTRAINTS_TO_ENFORCE — never "
          "FAILED", all_inert)

    def empty_document():
        from rdflib import Graph
        run = run_of("all", MAY_PAGES, MAY_AUTHOR)
        return (len(Graph().parse(data=run.result.shape, format="turtle")) == 0
                and "NO_CONSTRAINTS_TO_ENFORCE" in run.result.shape)
    check("A1b its document is an empty, parseable SHACL graph whose header says why (NO_CONSTRAINTS_TO_ENFORCE)",
          empty_document)

    def single():
        run = run_of("single", MAY_PAGES)
        return run.result.status == "READY" and run.result.valid and run.details["completion"]["coverage"]["C1"][
            "status"] == "NO_CONSTRAINT"
    check("A2 a single NO_CONSTRAINT constraint: READY, not FAILED", single)

    def mixed():
        from rdflib import Graph, URIRef
        run = run_of("mixed", s.CORE, MAY_PAGES)
        graph = Graph().parse(data=run.result.shape, format="turtle")
        entries = {e["constraint_id"]: e for e in run.details["integration_report"]["entries"]}
        return (run.result.status == "READY" and entries["C1"]["status"] == "INCLUDED"
                and entries["C2"]["status"] == "NO_CONSTRAINT" and entries["C2"]["root_shape_iri"] is None
                and set(graph.objects(None, URIRef("http://www.w3.org/ns/shacl#path"))) == {URIRef(s.AUTHOR)}
                and run.details["completion"]["outcome"] == "COMPLETE")
    check("A3 mixed GROUNDED + NO_CONSTRAINT: READY, the document holds only C1's executable shape", mixed)

    def mixed_provenance():
        run = run_of("mixed", s.CORE, MAY_PAGES)
        return "NO_CONSTRAINT" in run.result.shape and {c["constraint_id"]: c["status"] for c in
                                                       run.details["contributions"]}["C2"] == "NO_CONSTRAINT"
    check("A3b the NO_CONSTRAINT provenance stays visible (its contribution status, the document header)",
          mixed_provenance)
    check("A4 NO_CONSTRAINT triggers no fallback: no HITL draft, no draft call, no plan for it",
          lambda: all(not drafts(r) and r.calls(system_module.HITL_DRAFT_ROLE) == 0
                      and not any(p["constraint_id"] == "C2" for p in r.state.get("constraint_plans") or [])
                      for r in (run_of("all", MAY_PAGES, MAY_AUTHOR), run_of("mixed", s.CORE, MAY_PAGES))))
    check("A5 NO_CONSTRAINT creates no REVIEW_REQUIRED: no review reason, contribution status NO_CONSTRAINT",
          lambda: all(not r.result.review_required and not r.result.review_reasons
                      and all(not c["review_reasons"] for c in r.details["contributions"])
                      for r in (run_of("all", MAY_PAGES, MAY_AUTHOR), run_of("single", MAY_PAGES))))

    def genuine():
        broken = {"text": "Every Book must have an author.",
                  "links": (("Book", "CLASS", s.BOOK, CLASS), ("author", "PROPERTY", s.AUTHOR, ["object_property"])),
                  "ground": lambda cid: "not json"}
        run = s.Run(MAY_PAGES, broken, grounder=[permission("may have pages")("C1"), "not json", "not json"])
        run.models[system_module.HITL_DRAFT_ROLE].replies += [RuntimeError("down")] * 4
        run.go()
        coverage = run.details["completion"]["coverage"]["C2"]
        return (run.result.status == "REVIEW_REQUIRED" and not run.result.valid
                and coverage["status"] != "NO_CONSTRAINT" and coverage.get("mode") == "BEST_EFFORT"
                and run.details["completion"]["outcome"] != "NO_CONSTRAINTS_TO_ENFORCE")
    check("A6 a genuine failure beside a NO_CONSTRAINT stays a failure: never READY, never counted as nothing to "
          "enforce — only its own best-effort recovery (REVIEW_REQUIRED) may cover it", genuine)

    def all_failed():
        broken = {"text": "Every Book must have an author.",
                  "links": (("Book", "CLASS", s.BOOK, CLASS), ("author", "PROPERTY", s.AUTHOR, ["object_property"])),
                  "ground": lambda cid: "not json"}
        run = s.Run(broken, grounder=["not json", "not json"])
        run.models[system_module.HITL_DRAFT_ROLE].replies += [RuntimeError("down")] * 4
        with mock.patch.object(system_module, "r4_reading", lambda source: (None, "R4 off in this test")):
            run.go()
        return (run.result.status == "FAILED" and not run.result.shape
                and run.details["completion"]["coverage"]["C1"]["status"] != "NO_CONSTRAINT"
                and run.details["completion"]["outcome"] != "NO_CONSTRAINTS_TO_ENFORCE")
    check("A6b a run whose only constraint genuinely fails is still FAILED, with no document, never covered as "
          "nothing to enforce", all_failed)

    def excluded():
        run = s.Run(MAY_PAGES)
        run.models["decomposer"].replies[:] = [{"constraints": [], "excluded_statements": [
            {"text": "Every Book may have pages.", "reason": "NOT_SHACL_EXPRESSIBLE"}]}]
        run.models["grounder"].replies[:] = []
        run.go()
        return run.result.status == "FAILED" and run.details["completion"]["outcome"] == "NO_EXPRESSIBLE_CONSTRAINT"
    def assumed():
        kit = {"text": "Pages may be given.", "links": (("Pages", "PROPERTY", s.PAGES, DATATYPE),),
               "ground": permission("may be given")}
        run = run_of("assumed", kit)
        return (run.result.status == "REVIEW_REQUIRED" and run.result.artifact_valid is True and run.result.shape
                and run.details["completion"]["outcome"] == "NO_CONSTRAINTS_TO_ENFORCE"
                and any(r["code"] == "semantic_assumption" for r in run.result.review_reasons))
    check("A8 all NO_CONSTRAINT with an independent uncertainty (a TARGET assumption): REVIEW_REQUIRED with the empty "
          "document and the reason — never FAILED", assumed)
    check("A7 the Decomposer-exclusion case keeps its own semantics (no constraint detected): FAILED, "
          "NO_EXPRESSIBLE_CONSTRAINT — unchanged", excluded)


# --- B: CLOSED dependencies -------------------------------------------------------------------------------------------

REQ = ("A Material must have a name and a colour. A Material may have at most one mass. A Tool must have a code. "
       "The Material data model is strictly closed.")
TEXTS = {"C1": "A Material must have a name and a colour.", "C2": "A Material may have at most one mass.",
         "C3": "A Tool must have a code.", "C4": "The Material data model is strictly closed."}
OTHER_REQ = "A Material must have a colour."


def _linkings():
    return {
        "C1": linking(TEXTS["C1"], term("Material", "CLASS", EX + "Material", CLASS),
                      term("name", "PROPERTY", EX + "name", DATATYPE), term("colour", "PROPERTY", None), cid="C1"),
        "C2": linking(TEXTS["C2"], term("Material", "CLASS", EX + "Material", CLASS),
                      term("mass", "PROPERTY", EX + "mass", DATATYPE), cid="C2"),
        "C3": linking(TEXTS["C3"], term("Tool", "CLASS", EX + "Tool", CLASS),
                      term("code", "PROPERTY", EX + "code", DATATYPE), cid="C3"),
        "C4": linking(TEXTS["C4"], term("Material", "CLASS", EX + "Material", CLASS), cid="C4"),
        "C5": linking("The Material shape is closed.", term("Material", "CLASS", EX + "Material", CLASS), cid="C5"),
        "C6": linking(OTHER_REQ, term("Material", "CLASS", EX + "Material", CLASS),
                      term("colour", "PROPERTY", EX + "colour", DATATYPE), cid="C6"),
    }


def closed_state(dependents=("C4",)):
    """C1 (name) and C2 (mass) on Material, C3 (code) on Tool, the closed constraint(s) C4 (and C5) on Material, and C6
    of another requirement: each CLOSED grounded by the real reader over the inventory the orchestrator builds."""
    linkings = _linkings()
    texts = {**TEXTS, "C5": "The Material shape is closed.", "C6": OTHER_REQ}
    constraints = [{"constraint_id": cid, "source_requirement": OTHER_REQ if cid == "C6" else REQ, "text": texts[cid],
                    "logical_operator": None} for cid in ("C1", "C2", "C3", "C4", "C5", "C6")]
    if "C5" in dependents:
        constraints[4]["source_requirement"] = REQ + " The Material shape is closed."
        for c in constraints[:4]:
            c["source_requirement"] = REQ + " The Material shape is closed."
    selections = [constraint_target_selection(cid, select_target(linkings[cid], scope_text=texts[cid],
                                                                 model=Model(pick("T1"))))
                  for cid in ("C1", "C2", "C3", "C4", "C5", "C6")]
    state = {"constraints": constraints, "ontology_linking_results": list(linkings.values()),
             "ontology_target_selections": selections, "ontology_contexts": [],
             "constraint_grounding_inputs": [], "semantic_groundings": []}
    for cid in dependents:
        properties = system_module._requirement_properties(state, cid)
        constraint = next(c for c in constraints if c["constraint_id"] == cid)
        value = build_constraint_grounding_input(constraint=constraint, linking_result=linkings[cid],
                                                 target_selection=next(x for x in selections
                                                                       if x["constraint_id"] == cid),
                                                 requirement_properties=properties)
        refs = [f"R{n}" for n in range(1, len({p["property_iri"] for p in properties}) + 1)]

        class Script:
            def invoke(self, messages):
                return json.dumps({"status": "GROUNDED", "expression": {"kind": "CLOSED", "declared_properties": refs,
                                                                        "ignored_properties": ["S1"]}})
        execution = grounder.ground_constraint(value, model=Script())
        assert execution.outcome, execution.error
        state["constraint_grounding_inputs"].append(value)
        state["semantic_groundings"].append({"constraint_id": cid, "status": "GROUNDED",
                                             "semantic_constraint": execution.outcome["semantic_constraint"],
                                             "registry_classification": None, "retrieval_request": None,
                                             "reason": None})
        state["ontology_contexts"].append({"constraint_id": cid})
    return state


def revised(state, cid, mention_id, uri, types=DATATYPE):
    """``cid``'s linking with ``mention_id``'s link superseded by a new revision (``uri`` None: no_link)."""
    before = next(r for r in state["ontology_linking_results"] if r["constraint_id"] == cid)
    after = copy.deepcopy(before)
    for n, link in enumerate(after["links"]):
        if link["mention_id"] == mention_id:
            revision = link["revision"] + 1
            after["links"][n] = {**link, "link_id": f"L:{mention_id}#{revision}", "revision": revision,
                                 "outcome": "linked" if uri else "no_link", "uri": uri,
                                 "entity_types": list(types) if uri else [], "supersedes": link["link_id"]}
    return after


def changed(state, cid, mention_id, uri, types=DATATYPE):
    update = System._link_changed(None, state, cid, revised(state, cid, mention_id, uri, types), source="link_revision")
    return {**state, **update}


def grounded_ids(state):
    return {g["constraint_id"] for g in state.get("semantic_groundings") or []}


def inventory(state, cid):
    return [p["property_iri"] for p in system_module._requirement_properties(state, cid)]


def group_b():
    def superseded():
        state = closed_state()
        after = changed(state, "C2", "C2.M2", EX + "weight")
        return ("C4" not in grounded_ids(after)
                and "C4" not in {g["constraint_id"] for g in after["constraint_grounding_inputs"]}
                and inventory(after, "C4") == [EX + "name", EX + "weight"])
    check("B1 a supporting sibling link superseded (mass -> weight): the CLOSED grounding and its input are dropped; "
          "the rebuilt inventory holds weight, not mass", superseded)

    def no_link():
        state = closed_state()
        after = changed(state, "C2", "C2.M2", None)
        return "C4" not in grounded_ids(after) and inventory(after, "C4") == [EX + "name"]
    check("B2 a supporting link becomes no_link: the CLOSED grounding is dropped; the rebuilt inventory has no mass",
          no_link)

    def unrelated():
        state = closed_state()
        after = changed(state, "C3", "C3.M2", EX + "serial")  # the Tool's property: never Material evidence
        return "C4" in grounded_ids(after)
    check("B3/B5 a link of a same-requirement constraint on another target (Tool) changes: the Material CLOSED "
          "grounding stands", unrelated)

    def other_requirement():
        state = closed_state()
        after = changed(state, "C6", "C6.M2", EX + "hue")  # another requirement's property
        return "C4" in grounded_ids(after) and EX + "colour" not in inventory(state, "C4")
    check("B4 a link of another requirement changes: the CLOSED grounding stands (it was never its evidence)",
          other_requirement)

    def several():
        state = closed_state(("C4", "C5"))
        after = changed(state, "C1", "C1.M2", EX + "label")
        return not {"C4", "C5"} & grounded_ids(after)
    check("B6 one supporting link, two CLOSED dependents: both are dropped", several)

    def same_uri():
        state = closed_state()
        after = changed(state, "C2", "C2.M2", EX + "mass")
        return ("C4" not in grounded_ids(after)
                and [p["link_id"] for p in system_module._requirement_properties(after, "C4")]
                == ["L:C1.M2#1", "L:C2.M2#2"])
    check("B7 the same URI under a new link id: as a local selection's anchors (/9), what was built from the old "
          "id is rebuilt — the CLOSED grounding is dropped and the new inventory cites the new link", same_uri)

    def provenance():
        state = closed_state()
        meaning = state["semantic_groundings"][0]["semantic_constraint"]
        value = state["constraint_grounding_inputs"][0]
        cited = {(p["property_iri"], p["link_id"]) for p in meaning["provenance"]["requirement_properties"]}
        stripped = copy.deepcopy(meaning)
        stripped["provenance"].pop("requirement_properties")
        forged = copy.deepcopy(meaning)
        forged["provenance"]["requirement_properties"][0]["link_id"] = "L:C2.M2#9"
        return (cited == {(EX + "name", "L:C1.M2#1"), (EX + "mass", "L:C2.M2#1")}
                and grounder.unauthorized_terms(meaning, value) == []
                and grounder.unauthorized_terms(stripped, value) != []
                and grounder.unauthorized_terms(forged, value) != [])
    check("B8 a CLOSED grounding records the supporting link of every inventory property; one without that "
          "provenance (or citing a link its input does not hold) fails the post-grounding authority check", provenance)

    def addition():
        state = closed_state()
        after = changed(state, "C1", "C1.M3", EX + "colour")  # an unresolved sibling property becomes linked
        return "C4" not in grounded_ids(after) and inventory(after, "C4") == [EX + "name", EX + "colour", EX + "mass"]
    check("B11 a same-target sibling property becomes linked (no_link -> colour): the CLOSED grounding is stale (its "
          "inventory gains colour) and is dropped", addition)

    def moved():
        state = closed_state()
        after = changed(state, "C2", "C2.M1", EX + "Tool", CLASS)  # C2's focus link: its target is decided again
        return "C4" not in grounded_ids(after) and inventory(after, "C4") == [EX + "name"]
    check("B12 a sibling's target link changes (its selection is decided again): the CLOSED grounding resting on its "
          "properties is dropped", moved)

    def log():
        state = closed_state(("C4", "C5"))
        after = changed(state, "C1", "C1.M2", EX + "label")
        return after["link_revision_log"][-1].get("dependents") == ["C4", "C5"]
    check("B9 the revision record names the CLOSED dependents it invalidated", log)

    def own_unaffected():
        state = closed_state()
        after = changed(state, "C1", "C1.M2", EX + "label")
        return "C1" not in grounded_ids(state) and next(
            r for r in after["ontology_linking_results"] if r["constraint_id"] == "C1")["links"][1]["uri"] == EX + "label"
    check("B10 the revised constraint itself follows its usual rule (its link replaced, no rewrite of other records)",
          own_unaffected)


# --- M: mutations ----------------------------------------------------------------------------------------------------

GROUPS = {"A": group_a, "B": group_b}


def caught(groups, patches):
    before, fails = len(CHECKS), len(FAILED)
    QUIET[0] = True
    RUNS.clear()
    try:
        with ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch())
            for name in groups:
                GROUPS[name]()
    finally:
        QUIET[0] = False
        RUNS.clear()
    results = CHECKS[before:]
    del CHECKS[before:]
    del FAILED[fails:]
    return results.count(False) > 0


def mutation_checks():
    import tests.support.grounder_contract_followup_mutations as m
    found = []
    for name, groups, patches in m.MUTATIONS:
        found.append(caught(groups, patches))
        check(f"M mutation caught: {name}", found[-1])
    check(f"M {sum(found)}/{len(found)} mutations caught (>= 13 required)", len(found) >= 13 and all(found))


def main(argv):
    for name, group in GROUPS.items():
        check(f"{name}0 group {name} runs", lambda g=group: g() is None)
    if "--no-mutations" not in argv:
        mutation_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}"
          + (f" ({len(FAILED)} failing)" if FAILED else ""))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
