"""The requirement-level scope mention ``R.M1`` as a linked mention owned by its requirement.

A constraint that inherits its requirement's opening frame carries the requirement-level mention ``R.M1``
(``ontology_mention_extractor.inherited_scope_mentions``). The Ontology Linker links it ONCE per requirement, through
the same retrieval and decision boundary as a local mention, into a ``RequirementLinkingResult`` keyed by the
requirement (``requirement_ref``), never into a ``ConstraintLinkingResult``. The constraints that inherit the scope see
that one active decision through an accessor (``scope_links``), never through a copy.

A1  R.M1 is linked through the normal Linker contract (its scope text: the requirement).
A2  linked once, shared by the siblings that inherit it (one decision, one model call, no per-constraint copy).
A3  two requirements' R.M1 never overwrite each other (identity = requirement_ref + mention id; the active-link index
    is keyed by owner).
A4  provenance survives: requirement, scope span, mention text, decision, evidence.
A5  revising the requirement link is seen by every dependent constraint; a selection citing the superseded link is
    invalidated, no other.
A6  a choose_target binding may name a requirement-owned link by ownership, only for a constraint that inherits it.
A7  R.M1 without candidates is a deterministic no_link, never a failure.
A8  the scope link is never a condition term: not in the grounding input, not an authorized term.
T   the Target Selector receives the linked scope evidence and decides with it.

Real catalog, indexes, Linker boundary and runner; fake mention / linker models. No real model, no network.

    python tests/unit/understanding/test_requirement_scope_links.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

import text2shacl.understanding.linking.result as linking_result_module  # noqa: E402
import text2shacl.understanding.linking.scope_links as scope_module  # noqa: E402
import text2shacl.understanding.target_selection.result as selection_module  # noqa: E402
from text2shacl.runtime.human_interaction import InteractionRefused, validate_pending_interaction  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.linking.node import OntologyLinkerAgent  # noqa: E402
from text2shacl.understanding.target_selection.node import (  # noqa: E402
    OntologyTargetSelectorAgent,
)
from text2shacl.understanding.requirement_decomposer import (  # noqa: E402
    atomic_constraints,
    attach_inherited_scopes,
)
from text2shacl.workflows.state import WorkflowState  # noqa: E402
from text2shacl.workflows.full.system_state import FullWorkflowState  # noqa: E402
from text2shacl.understanding.grounding.grounding_input import (  # noqa: E402
    GroundingInputError,
    authorized_uris,
    build_constraint_grounding_input,
    validate_constraint_grounding_input,
)
from text2shacl.understanding.linking.decision import finalize_link_selection  # noqa: E402
from text2shacl.understanding.linking.result import (  # noqa: E402
    LinkingResultError,
    validate_constraint_linking_result,
)
from text2shacl.understanding.linking.runner import RetrievalPolicy, build_constraint_linking_runner  # noqa: E402
from text2shacl.understanding.linking.mention_extractor import inherited_scope_mentions  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

CHECKS = []
EX = "http://example.org/chem#"
ONTOLOGY = """@prefix ex: <http://example.org/chem#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:ChemicalMixture a owl:Class ; rdfs:label "chemical mixture"@en .
ex:ChemicalRole a owl:Class ; rdfs:label "chemical role"@en .
ex:Invoice a owl:Class ; rdfs:label "invoice"@en .
ex:iupacName a owl:DatatypeProperty ; rdfs:label "IUPAC name"@en ; rdfs:domain ex:ChemicalMixture .
ex:formula a owl:DatatypeProperty ; rdfs:label "formula"@en .
ex:name a owl:DatatypeProperty ; rdfs:label "name"@en .
ex:total a owl:DatatypeProperty ; rdfs:label "total"@en .
"""
REF = {"snapshot_id": "snap-chem-1", "filename": "chem.ttl", "format": "turtle"}
POLICY = RetrievalPolicy(lexical_limit=5, lexical_min_score=0.0, semantic_limit=None, semantic_min_score=None)

MIXTURE = ("When defining a chemical mixture, every chemical mixture must have a name. It must have at most one "
           "IUPAC name. Its formula is required. The record must have a name.")
MIXTURE_CONSTRAINTS = [("Every chemical mixture must have a name.", None), ("It must have at most one IUPAC name.", None),
                       ("Its formula is required.", None), ("The record must have a name.", None)]
INVOICE = "When defining an invoice, it must have a total."
INVOICE_CONSTRAINTS = [("It must have a total.", None)]
GADGET = "When defining a qwxz gadget, it must have a name."
GADGET_CONSTRAINTS = [("It must have a name.", None)]

# The local mentions a mention model answers, per constraint text.
TERMS = {"Every chemical mixture must have a name.": [("chemical mixture", "CLASS"), ("name", "PROPERTY")],
         "It must have at most one IUPAC name.": [("IUPAC name", "PROPERTY")],
         "Its formula is required.": [("formula", "PROPERTY")],
         "The record must have a name.": [("record", "UNKNOWN"), ("name", "PROPERTY")],
         "It must have a total.": [("total", "PROPERTY")],
         "It must have a name.": [("name", "PROPERTY")]}
CHOICE = {"chemical mixture": EX + "ChemicalMixture", "name": EX + "name", "IUPAC name": EX + "iupacName",
          "formula": EX + "formula", "total": EX + "total", "invoice": EX + "Invoice"}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def safe(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - the check inspects the exception
        return exc


def api(name, module=linking_result_module):
    """A entry point, or a stand-in that fails as a check (never an import error)."""
    found = getattr(module, name, None)
    if found is not None:
        return found

    def missing(*args, **kwargs):
        raise NotImplementedError(f"{module.__name__}.{name} does not exist")
    return missing


def scopes(constraint, records):
    """``scope_links`` of ``constraint``, or () when it fails (the check then fails on the value)."""
    found = safe(api("scope_links", scope_module), constraint, records)
    return found if isinstance(found, tuple) else ()


def payload(messages):
    content = messages[-1]["content"]
    return json.loads(content[content.rindex("INPUT\n") + len("INPUT\n"):])


class MentionModel:
    def invoke(self, messages):
        text = payload(messages)["scope_text"]
        return json.dumps({"mentions": [{"text": t, "start": text.index(t), "end": text.index(t) + len(t),
                                         "expected_kind": k} for t, k in TERMS[text]]})


class LinkerModel:
    """Decides by mention text (CHOICE); records every call's payload. ``choice`` overrides CHOICE."""

    def __init__(self, choice=None, fail_on=None):
        self.choice, self.fail_on, self.calls = dict(CHOICE, **(choice or {})), fail_on, []

    def invoke(self, messages):
        data = payload(messages)
        self.calls.append(data)
        if self.fail_on and data["mention"]["mention_id"] == self.fail_on:
            raise RuntimeError("model backend down")
        uri = self.choice.get(data["mention"]["text"])
        ref = next((c["candidate_ref"] for c in data["candidates"] if c["uri"] == uri), None)
        if ref is None:
            return json.dumps({"outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
                               "rationale": "no candidate fits"})
        return json.dumps({"outcome": "linked", "candidate_ref": ref, "no_link_reason": None, "rationale": "it fits"})

    def scope_calls(self):
        return [c for c in self.calls if c["mention"]["mention_id"].startswith("R.")]


def graph():
    return Graph().parse(data=ONTOLOGY, format="turtle")


def runner(linker=None, execution_id="run-scope", policy=POLICY):
    return build_constraint_linking_runner(graph(), execution_id=execution_id, ontology_ref=REF,
                                           mention_model=MentionModel(), linker_model=linker or LinkerModel(),
                                           retrieval=policy)


def constraints_of(requirement, pairs, first=1):
    found = atomic_constraints(requirement, pairs)
    attach_inherited_scopes(requirement, found)
    for n, constraint in enumerate(found, first):
        constraint["constraint_id"] = f"C{n}"
    return found


def by_id(items):
    return {item["constraint_id"]: item for item in items}


def config(agent, selector=None):
    agents = {"ontology_linker": agent}
    if selector is not None:
        agents["ontology_target_selector"] = selector
    return {"configurable": {"agents": agents, "recorder": None}}


def system():
    return system_module.FullWorkflow(models={"default": None})


def linked_state(constraints, linker=None, policy=POLICY):
    """The update of the real Linker node over ``constraints`` (one real runner), merged into a fresh state."""
    linker = linker or LinkerModel()
    agent = OntologyLinkerAgent(runner(linker, policy=policy))
    state = {"constraints": constraints, "execution_trace": [], "constraint_execution_failures": [],
             "ontology_graph": graph(), "run_id": "run-scope"}
    update = system()._link_ontology(state, config(agent))
    return {**state, **update}, linker, agent


def main() -> int:
    a1_a2_checks()
    a3_checks()
    a4_checks()
    a5_checks()
    a6_checks()
    a7_checks()
    a8_checks()
    target_selector_checks()
    state_checks()
    identity_checks()
    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    return 0 if ok else 1


# -- A1 / A2 -----------------------------------------------------------------------------------------------------------

def a1_a2_checks():
    constraints = constraints_of(MIXTURE, MIXTURE_CONSTRAINTS)
    cs = by_id(constraints)
    check("setup: C1 restates the frame (no inherited scope); C2, C3, C4 inherit 'a chemical mixture'",
          "inherited_scope" not in cs["C1"] and all("inherited_scope" in cs[c] for c in ("C2", "C3", "C4")))

    inputs = safe(api("requirement_linking_inputs", scope_module), constraints)
    one = inputs[0] if isinstance(inputs, tuple) and inputs else None
    check("A2 the siblings' shared scope is ONE requirement-linking input with ONE mention, R.M1 'chemical mixture'",
          isinstance(inputs, tuple) and len(inputs) == 1
          and [m["mention_id"] for m in one.mentions] == ["R.M1"] and one.mentions[0]["text"] == "chemical mixture"
          and one.scope_text == MIXTURE)
    check("A2 the input names its requirement by requirement_ref (derived from the requirement text, not a guess)",
          one is not None and one.requirement_ref == safe(api("requirement_ref"), MIXTURE)
          and isinstance(one.requirement_ref, str) and one.requirement_ref.startswith("R:"))

    linker = LinkerModel()
    result = safe(getattr(runner(linker), "link_requirement", api("link_requirement", object)), one) \
        if one is not None else None
    links = result.get("links") if isinstance(result, dict) else None
    check("A1 R.M1 is linked by the Ontology Linker: one active link L:R.M1#1 -> ex:ChemicalMixture",
          bool(links) and links[0]["link_id"] == "L:R.M1#1" and links[0]["uri"] == EX + "ChemicalMixture"
          and links[0]["status"] == "active" and links[0]["outcome"] == "linked")
    check("A1 through the normal contract: model_selection by ontology_linker, the URI among its candidates",
          isinstance(result, dict) and result["decisions"][0]["decided_by"]["component"] == "ontology_linker"
          and result["decisions"][0]["decided_by"]["method"] == "model_selection"
          and EX + "ChemicalMixture" in result["decisions"][0]["candidate_uris"])
    calls = linker.scope_calls()
    check("A1 the Linker reads R.M1 in its own scope: the requirement text, the mention's requirement span",
          len(calls) == 1 and calls[0]["mention"]["scope_text"] == MIXTURE
          and MIXTURE[calls[0]["mention"]["span"]["start"]:calls[0]["mention"]["span"]["end"]] == "chemical mixture")
    check("A1 the requirement linking result is valid against the requirement",
          isinstance(result, dict)
          and not isinstance(safe(api("validate_requirement_linking_result"), result, scope_text=MIXTURE), Exception))
    if isinstance(result, dict):
        local = copy.deepcopy(result)
        local["mentions"][0] = {**local["mentions"][0], "mention_id": "C2.M1", "text_scope": "constraint",
                                "scope_ref": "C2"}
        check("A1 a requirement linking result holds requirement mentions only (a C<n>.M<k> is refused)",
              isinstance(safe(api("validate_requirement_linking_result"), local, scope_text=MIXTURE), LinkingResultError))
    else:
        check("A1 a requirement linking result holds requirement mentions only (a C<n>.M<k> is refused)", False)

    # The node: once per requirement, whatever the number of siblings.
    state, linker, _ = linked_state(constraints)
    records = state.get("requirement_linking_results") or []
    check("A2 the Linker node links the shared scope ONCE: one R.M1 model call for three inheriting siblings",
          len(linker.scope_calls()) == 1)
    check("A2 one requirement-level record, keyed by requirement_ref; no linking error",
          len(records) == 1 and records[0].get("requirement_ref") == safe(api("requirement_ref"), MIXTURE)
          and not state.get("requirement_linking_errors") and not state.get("system_error"))
    check("A2 (mutation 10) no constraint's ConstraintLinkingResult holds R.M1 (no false constraint ownership)",
          state.get("ontology_linking_results")
          and "R.M" not in json.dumps(state["ontology_linking_results"])
          and all(not isinstance(safe(validate_constraint_linking_result, r, scope_text=cs[r["constraint_id"]]["text"]),
                                  Exception) for r in state["ontology_linking_results"]))
    if records:
        forged = copy.deepcopy(by_id(state["ontology_linking_results"])["C2"])
        for field in ("mentions", "decisions", "links"):
            forged[field].append(copy.deepcopy(records[0][field][0]))
        # In span order, so that only ownership can refuse it.
        triples = sorted(zip(forged["mentions"], forged["decisions"], forged["links"]),
                         key=lambda t: (t[0]["span"]["start"], t[0]["span"]["end"]))
        forged["mentions"], forged["decisions"], forged["links"] = (list(x) for x in zip(*triples))
        forged["evidence"] = sorted(forged["evidence"] + [e for e in records[0]["evidence"]
                                                          if e not in forged["evidence"]],
                                    key=lambda e: (e["evidence_id"].rsplit(":", 1)[0], int(e["evidence_id"].rsplit(":", 1)[1])))
        refused = safe(validate_constraint_linking_result, forged, scope_text=cs["C2"]["text"])
    else:
        refused = None
    check("A2 (mutation 10) the requirement's mention, decision and link copied whole into C2's linking result are "
          "refused (a scope link has no constraint owner)", isinstance(refused, LinkingResultError))
    seen = {cid: safe(api("scope_links", scope_module), cs[cid], records) for cid in ("C2", "C3", "C4")}
    ids = {cid: [(s["link"]["link_id"], s["link"]["uri"]) for s in v] if isinstance(v, tuple) else v
           for cid, v in seen.items()}
    check("A2 every inheriting sibling observes the same one active decision (L:R.M1#1 -> ChemicalMixture)",
          all(v == [("L:R.M1#1", EX + "ChemicalMixture")] for v in ids.values()))
    check("A2 (mutation 9) a constraint that does not inherit the scope gets no scope link (C1)",
          safe(api("scope_links", scope_module), cs["C1"], records) == ())
    again = system()._link_ontology(state, config(OntologyLinkerAgent(runner(linker))))
    check("A2 linking again keeps the requirement's decision: no second R.M1 call, the same record",
          len(linker.scope_calls()) == 1
          and again.get("requirement_linking_results", records) == records)


# -- A3 ----------------------------------------------------------------------------------------------------------------

def a3_checks():
    mixture = constraints_of(MIXTURE, MIXTURE_CONSTRAINTS)
    invoice = constraints_of(INVOICE, INVOICE_CONSTRAINTS, first=5)
    both = mixture + invoice
    inputs = safe(api("requirement_linking_inputs", scope_module), both)
    check("A3 two requirements give two inputs, each with its own R.M1 and its own requirement_ref",
          isinstance(inputs, tuple) and len(inputs) == 2
          and len({i.requirement_ref for i in inputs}) == 2
          and sorted(i.mentions[0]["text"] for i in inputs) == ["chemical mixture", "invoice"])
    state, linker, _ = linked_state(both)
    records = state.get("requirement_linking_results") or []
    check("A3 the node keeps both requirement records (neither overwrote the other): two records, two URIs",
          len(records) == 2 and sorted(r["links"][0]["uri"] for r in records)
          == [EX + "ChemicalMixture", EX + "Invoice"])
    c5 = by_id(both)["C5"]
    check("A3 a constraint sees its own requirement's R.M1 (C5 -> ex:Invoice), never the other's",
          [s["link"]["uri"] for s in scopes(c5, records)] == [EX + "Invoice"])
    index = safe(api("active_links"), state.get("ontology_linking_results") or [], records)
    keys = sorted(index) if hasattr(index, "keys") else []
    scope_keys = [k for k in keys if isinstance(k, tuple) and k[1] == "L:R.M1#1"]
    check("A3 the run-wide active-link index is keyed by (owner, link_id): both L:R.M1#1 present, distinct owners",
          len(scope_keys) == 2 and len({k[0] for k in scope_keys}) == 2
          and {index[k]["uri"] for k in scope_keys} == {EX + "ChemicalMixture", EX + "Invoice"})
    if len(records) == 2:
        clash = copy.deepcopy(records[1])
        clash["requirement_ref"] = records[0]["requirement_ref"]
        check("A3 two records claiming one requirement are refused, never silently merged",
              isinstance(safe(api("active_links"), [], [records[0], clash]), LinkingResultError))
    else:
        check("A3 two records claiming one requirement are refused, never silently merged", False)
    tampered = copy.deepcopy(c5)
    tampered["source_requirement"] = MIXTURE
    check("A3 a constraint is matched to its requirement record by its own source_requirement, never by mention id",
          isinstance(safe(api("scope_links", scope_module), tampered, records), Exception)
          or safe(api("scope_links", scope_module), tampered, records) != safe(api("scope_links", scope_module), c5, records))
    reasons = safe(system_module._completion_reasons, {**state, "link_revision_log": [], "semantic_assumptions": []})
    check("A3 the completion audit reads the owner-keyed index without error over two requirements",
          isinstance(reasons, list))


# -- A4 ----------------------------------------------------------------------------------------------------------------

def a4_checks():
    constraints = constraints_of(MIXTURE, MIXTURE_CONSTRAINTS)
    state, _, _ = linked_state(constraints)
    records = state.get("requirement_linking_results") or []
    c3 = by_id(constraints)["C3"]
    found = safe(api("scope_links", scope_module), c3, records)
    scope = found[0] if isinstance(found, tuple) and found else {}
    mention, link = scope.get("mention") or {}, scope.get("link") or {}
    frame = c3["inherited_scope"]["span"]
    check("A4 the scope link names its requirement (requirement_ref of C3's source_requirement)",
          scope.get("requirement_ref") == safe(api("requirement_ref"), c3["source_requirement"]))
    check("A4 the mention keeps its provenance: R.M1, text 'chemical mixture', requirement scope, a span over the "
          "requirement inside the inherited scope's span",
          mention.get("mention_id") == "R.M1" and mention.get("text") == "chemical mixture"
          and mention.get("text_scope") == "requirement" and mention.get("scope_ref") == "R"
          and frame["start"] <= mention["span"]["start"] < mention["span"]["end"] <= frame["end"]
          and MIXTURE[mention["span"]["start"]:mention["span"]["end"]] == "chemical mixture")
    record = records[0] if records else {"decisions": [], "evidence": []}
    decision = next((d for d in record["decisions"] if d["decision_id"] == link.get("decision_id")), None)
    held = {e["evidence_id"] for e in record["evidence"]}
    check("A4 the link cites its decision, kept in the requirement record with its evidence (every cited id held)",
          decision is not None and decision["mention_id"] == "R.M1" and decision["uri"] == link.get("uri")
          and decision["evidence_ids"] and set(decision["evidence_ids"]) <= held)
    check("A4 scope_links returns copies: changing one changes neither the record nor a sibling's view",
          bool(scope) and _independent(by_id(constraints), records))


def _independent(cs, records):
    first = api("scope_links", scope_module)(cs["C2"], records)
    first[0]["link"]["uri"] = "http://example.org/other"
    return (api("scope_links", scope_module)(cs["C3"], records)[0]["link"]["uri"] == EX + "ChemicalMixture"
            and records[0]["links"][0]["uri"] == EX + "ChemicalMixture")


# -- A5 ----------------------------------------------------------------------------------------------------------------

def _revision(record, uri, requirement=MIXTURE):
    """A revision-2 selection of R.M1 to ``uri`` (None: no_link) through the Linker's own boundary."""
    from text2shacl.ontology.retrieval.combination import combine_candidate_retrievals
    from text2shacl.ontology.retrieval.candidates import EXACT_NORMALIZATION_VERSION, ExactRetrieval
    mention = record["mentions"][0]
    candidates = [{"mention_id": "R.M1", "uri": u, "entity_types": ["class"], "display": {"qname": None, "label": None},
                   "retrieval_evidence": [{"method": "exact", "score": 1.0, "matched_text": mention["text"],
                                           "matched_source": "annotation", "evidence_id": None,
                                           "method_version": EXACT_NORMALIZATION_VERSION}]}
                  for u in sorted({EX + "ChemicalMixture", EX + "ChemicalRole"})]
    combined = combine_candidate_retrievals([ExactRetrieval(
        {"mention_id": "R.M1", "methods_run": [{"method": "exact", "truncated": False}], "candidates": candidates},
        (), ())])
    proposal = ({"outcome": "linked", "uri": uri, "evidence_ids": [], "rationale": "revised", "no_link_reason": None}
                if uri else {"outcome": "no_link", "uri": None, "evidence_ids": [], "rationale": "revised",
                             "no_link_reason": "no_suitable_candidate"})
    return finalize_link_selection(mention, combined, proposal, scope_text=requirement, decision_id="D:link:R.M1#2",
                                   revision=2, supersedes="L:R.M1#1", decision_method="linker_revision")


def a5_checks():
    constraints = constraints_of(MIXTURE, MIXTURE_CONSTRAINTS)
    cs = by_id(constraints)
    state, _, _ = linked_state(constraints)
    records = state.get("requirement_linking_results") or []
    record = records[0] if records else None
    supersede = api("supersede_requirement_link")
    revised = safe(supersede, record, _revision(record, EX + "ChemicalRole"), scope_text=MIXTURE) if record else None
    ok = isinstance(revised, dict)
    check("A5 the requirement link is superseded in its one record: L:R.M1#2 -> ChemicalRole, supersedes #1",
          ok and revised["links"][0]["link_id"] == "L:R.M1#2" and revised["links"][0]["supersedes"] == "L:R.M1#1"
          and revised["links"][0]["uri"] == EX + "ChemicalRole" and record["links"][0]["link_id"] == "L:R.M1#1")
    check("A5 a stale revision (not the active base) is refused, the record unchanged",
          ok and isinstance(safe(supersede, revised, _revision(record, EX + "ChemicalMixture"), scope_text=MIXTURE),
                            LinkingResultError))

    # Selections: C3 cites the scope link (as a selection or a person would), C2 has no target, C4 is configured.
    # the Selector now reads the scope link, so a no-target selection of an inheriting
    # constraint is a dependent too (the new link can change it); a configured one never moves.
    selections = []
    target_term = {"role": "target", "uri": EX + "ChemicalRole", "scope": {"type": "constraint", "constraint_id": "C4"},
                   "config_path": "input.target.iri", "evidence_id": "ev:run-scope:1"}
    for cid in ("C2", "C3", "C4"):
        linking = by_id(state["ontology_linking_results"])[cid]
        configured = {"configured_terms": [target_term], "configured_target_kind": "CLASS"} if cid == "C4" else {}
        selections.append(constraint_target_selection(cid, select_target(linking, scope_text=cs[cid]["text"], model=None,
                                                                         **configured)))
    cited = copy.deepcopy(selections[1])
    cited["selection"].update({"target": {"kind": "CLASS", "uri": EX + "ChemicalMixture"}, "source": "link",
                               "link_ids": ["L:R.M1#1"], "none_reason": None, "configured_term": None})
    cited["decision"].update({"target_uri": EX + "ChemicalMixture", "target_kind": "CLASS",
                              "from_link_ids": ["L:R.M1#1"], "from_configured": False})
    current = {**state, "ontology_target_selections": [selections[0], cited, selections[2]],
               "ontology_contexts": [{"constraint_id": c} for c in ("C2", "C3", "C4")]}
    update = safe(getattr(system_module, "_scope_link_update", api("_scope_link_update", system_module)),
                  current, revised) if ok else None
    after = {**current, **update} if isinstance(update, dict) else {}
    after_records = after.get("requirement_linking_results") or []
    views = {cid: [s["link"]["link_id"] for s in scopes(cs[cid], after_records)]
             for cid in ("C2", "C3", "C4")}
    check("A5 every dependent constraint observes the updated active decision (L:R.M1#2), no stale #1 anywhere",
          views == {"C2": ["L:R.M1#2"], "C3": ["L:R.M1#2"], "C4": ["L:R.M1#2"]}
          and "L:R.M1#1\"" not in json.dumps(after_records).replace("\"supersedes\": \"L:R.M1#1\"", ""))
    check("A5 one record still: the revision replaced the requirement's record, it did not add a second",
          len(after_records) == 1)
    kept = [s["constraint_id"] for s in after.get("ontology_target_selections") or []]
    contexts = [c["constraint_id"] for c in after.get("ontology_contexts") or []]
    check("A5 the selection that cited the superseded scope link (C3) is invalidated, with what rested on it, and so is "
          "C2's no-target selection (the Selector reads the scope link); C4 (configured) keeps its own",
          kept == ["C4"] and contexts == ["C4"])
    check("A5 no constraint linking result changed (no per-constraint copy to refresh)",
          after.get("ontology_linking_results", state["ontology_linking_results"]) == state["ontology_linking_results"])


# -- A6 ----------------------------------------------------------------------------------------------------------------

def _choose(cid, binding):
    return {"request": {"interaction_id": "HI:run-scope:1", "run_id": "run-scope", "constraint_id": cid,
                        "stage": "TARGET_SELECTION", "request_type": "choose_target", "reason_code": "not_mentioned",
                        "allowed_actions": ["select", "decline"],
                        "options": [{"option_id": "H1", "label": "chemical mixture", "description": "class"}],
                        "evidence": {"constraint_text": "It must have at most one IUPAC name.", "detail": None}},
            "bindings": {"H1": binding}}


def a6_checks():
    check("A6 a choose_target option may bind a requirement-owned link (L:R.M1#1): accepted by ownership, not "
          "refused as 'not a link of C2'",
          not isinstance(safe(validate_pending_interaction, _choose("C2", "L:R.M1#1")), Exception))
    check("A6 a local link of another constraint is still refused (L:C3.M1#1 for C2)",
          isinstance(safe(validate_pending_interaction, _choose("C2", "L:C3.M1#1")), InteractionRefused))
    check("A6 a local link of the constraint is still accepted (L:C2.M1#1 for C2)",
          not isinstance(safe(validate_pending_interaction, _choose("C2", "L:C2.M1#1")), Exception))
    constraints = constraints_of(MIXTURE, MIXTURE_CONSTRAINTS)
    state, _, _ = linked_state(constraints)
    applies = api("scope_link_applies", scope_module)
    records = state.get("requirement_linking_results") or []
    cs = by_id(constraints)
    check("A6 a requirement-owned binding applies only to a constraint that inherits that scope: C2 yes, C1 no",
          safe(applies, cs["C2"], records, "L:R.M1#1") is True and safe(applies, cs["C1"], records, "L:R.M1#1") is False)
    check("A6 a binding to a superseded or unknown scope link applies to nobody (L:R.M1#9)",
          safe(applies, cs["C2"], records, "L:R.M1#9") is False)


# -- A7 ----------------------------------------------------------------------------------------------------------------

def a7_checks():
    constraints = constraints_of(GADGET, GADGET_CONSTRAINTS)
    check("setup: C1 inherits 'a qwxz gadget'; its R.M1 has no candidate in the ontology",
          [m["text"] for m in inherited_scope_mentions(constraints[0])] == ["qwxz gadget"])
    # The retention (lexical min_score 0.0): every mention gets its nearest lexical names; none fits.
    state, linker, _ = linked_state(constraints)
    records = state.get("requirement_linking_results") or []
    link = records[0]["links"][0] if records else {}
    check("A7 R.M1 whose candidates do not fit is the Linker's no_link (no_suitable_candidate), a decision",
          link.get("outcome") == "no_link" and link.get("uri") is None and len(linker.scope_calls()) == 1
          and records[0]["decisions"][0]["no_link_reason"] == "no_suitable_candidate"
          and records[0]["decisions"][0]["candidate_uris"])
    check("A7 no failure: no system error, no linking error, no stopped constraint; the constraint is linked locally",
          not state.get("system_error") and not state.get("requirement_linking_errors")
          and not state.get("constraint_execution_failures") and len(state.get("ontology_linking_results") or []) == 1)
    check("A7 the constraint sees the no_link decision as its scope link (a decision, not a gap)",
          [s["link"]["outcome"] for s in scopes(constraints[0], records)] == ["no_link"])
    strict = RetrievalPolicy(lexical_limit=5, lexical_min_score=0.9, semantic_limit=None, semantic_min_score=None)
    state, linker, _ = linked_state(constraints, policy=strict)
    records = state.get("requirement_linking_results") or []
    decision = records[0]["decisions"][0] if records else {}
    check("A7 with no candidate at all, R.M1 is the deterministic no_link (deterministic_no_candidates), no model call",
          decision.get("outcome") == "no_link" and not linker.scope_calls()
          and decision["decided_by"]["method"] == "deterministic_no_candidates" and not state.get("system_error"))
    events = [e for e in state.get("execution_trace") or [] if e["outcome"] == "requirement_scope"]
    check("A7 the requirement's trace step names no constraint, even with ONE inheriting constraint: "
          "a trace consumer cannot count it as that constraint's linking",
          len(events) == 1 and events[0]["constraint_ids"] == [] and events[0]["node"] == "link_ontology")
    sys.path.insert(0, REPO)
    # The retired report's step attribution lives on in the persisted-trace reader (same function).
    from evaluation.metrics.semantic_fidelity import persisted
    step = {"constraint_id": None, "constraint_ids": [], "action": "LINK_ONTOLOGY", "outcome": "requirement_scope",
            "output": records[0] if records else {}}
    check("A7 the persisted-trace reader attributes a requirement-level step to no constraint",
          persisted.step_constraint(step) is None)
    failing = LinkerModel(fail_on="R.M1")
    mixture = constraints_of(MIXTURE, MIXTURE_CONSTRAINTS)
    broken, _, _ = linked_state(mixture, failing)
    errors = broken.get("requirement_linking_errors") or []
    failed_events = [e for e in broken.get("execution_trace") or [] if e["outcome"] == "requirement_scope_failure"]
    check("A7 a Linker failure on R.M1 is the requirement's linking error (nothing decided), never a system error and "
          "never a stopped constraint; the constraints keep their local links",
          len(errors) == 1 and errors[0].get("requirement_ref") == safe(api("requirement_ref"), MIXTURE)
          and not broken.get("requirement_linking_results") and not broken.get("system_error")
          and not broken.get("constraint_execution_failures") and len(broken.get("ontology_linking_results") or []) == 4
          and len(failed_events) == 1 and failed_events[0]["constraint_ids"] == []
          and not any(e["outcome"] == "operational_failure" for e in broken.get("execution_trace") or []))


# -- A8 ----------------------------------------------------------------------------------------------------------------

def a8_checks():
    constraints = constraints_of(MIXTURE, MIXTURE_CONSTRAINTS)
    cs = by_id(constraints)
    state, _, _ = linked_state(constraints)
    c2 = cs["C2"]
    linking = by_id(state["ontology_linking_results"])["C2"]
    selection = constraint_target_selection("C2", select_target(linking, scope_text=c2["text"], model=None))
    grounding = safe(build_constraint_grounding_input, constraint=c2, linking_result=linking,
                     target_selection=selection, configured_terms=[])
    check("A8 the grounding input of C2 holds no requirement mention or scope link (R.M1 is not a condition term)",
          isinstance(grounding, dict) and "R.M" not in json.dumps(grounding))
    check("A8 the linked scope class is not an authorized grounding term of C2 (ChemicalMixture not authorized)",
          isinstance(grounding, dict) and EX + "ChemicalMixture" not in authorized_uris(grounding))
    records = state.get("requirement_linking_results") or []
    if isinstance(grounding, dict) and records:
        forged = copy.deepcopy(grounding)
        forged["mentions"].append(copy.deepcopy(records[0]["mentions"][0]))
        forged["links"].append(copy.deepcopy(records[0]["links"][0]))
        check("A8 a scope link forced into the grounding input is refused",
              isinstance(safe(validate_constraint_grounding_input, forged), GroundingInputError))
    else:
        check("A8 a scope link forced into the grounding input is refused", False)


# -- T: Target Selector visibility -------------------------------------------------------------------------------------

def target_selector_checks():
    constraints = constraints_of(MIXTURE, MIXTURE_CONSTRAINTS)
    cs = by_id(constraints)
    state, _, _ = linked_state(constraints)
    records = state.get("requirement_linking_results") or []
    seen = []

    def selector(selection_input):
        seen.append(selection_input)
        return select_target(selection_input.linking_result, scope_text=selection_input.scope_text, model=None,
                             inherited_scope=selection_input.inherited_scope, scope_links=selection_input.scope_links)

    view = system_module._view(state, "C2")
    with_scope = OntologyTargetSelectorAgent(selector)(view)
    without = OntologyTargetSelectorAgent(selector)({k: v for k, v in view.items()
                                                     if k != "requirement_linking_results"})
    scope_links = getattr(seen[0], "scope_links", None) if seen else None
    check("T the Target Selector input carries the linked scope evidence: R.M1 with its active link",
          isinstance(scope_links, tuple) and [(s["mention"]["mention_id"], s["link"]["link_id"], s["link"]["uri"])
                                               for s in scope_links] == [("R.M1", "L:R.M1#1", EX + "ChemicalMixture")])
    check("T the scope mentions are still there, beside the links",
          bool(seen) and [m["mention_id"] for m in seen[0].scope_mentions] == ["R.M1"])
    # select_target reads the scope evidence. With it, C2 ("It must have at most one IUPAC
    # name.") takes the linked scope class by the inherited-scope rule; without the requirement record, no target.
    targets = [((u.get("ontology_target_selections") or [{}])[0].get("selection") or {}).get("target")
               for u in (with_scope, without)]
    check("T the decision reads the linked scope evidence: ChemicalMixture with it, no target without it",
          targets == [{"kind": "CLASS", "uri": EX + "ChemicalMixture"}, None])
    builder = selection_module.constraint_target_selection_input
    linking = by_id(state["ontology_linking_results"])["C1"]
    built = safe(builder, cs["C1"], linking, records)
    check("T a constraint that does not inherit the scope receives no scope link (C1)",
          not isinstance(built, Exception) and tuple(getattr(built, "scope_links", ("missing",))) == ())


# -- the state -----------------------------------------------------------------------------------------------------------

def state_checks():
    annotations = WorkflowState.__annotations__
    check("state: requirement_linking_results and requirement_linking_errors are agent-state fields, outside the "
          "per-constraint keyed lists (_KEYED) and the per-constraint pipeline records",
          {"requirement_linking_results", "requirement_linking_errors"} <= set(annotations)
          and not {"requirement_linking_results", "requirement_linking_errors"} & set(system_module._KEYED)
          and not {"requirement_linking_results", "requirement_linking_errors"} & set(system_module._PIPELINE_RECORDS)
          and {"requirement_linking_results", "requirement_linking_errors"}
          <= set(FullWorkflowState.__annotations__))


# -- I: requirement identity: content identity is instance identity within a state -------------------------------------
#
# ``requirement_ref`` is derived from the requirement text. That is the requirement's instance identity because a state
# holds exactly one requirement instance: a GenerationRequest carries one requirement (``constraint: str``), the run's
# state is built fresh from that one request (``FullWorkflow._generate``), the Decomposer is the only
# writer of ``constraints`` (``system._decompose``) and writes the request's own text as every constraint's
# ``source_requirement`` (``atomic_constraints(requirement, ...)``, decomposition and uncovered-sentence classification
# alike), and a batch keeps one state per item (``batch_runs``: ``runs[item.id]``), combined batches and their recovery
# included. Two requirement instances with identical text are two requests, two runs, two states: they never share an
# owner, whatever their requirement_ref.

def identity_checks():
    import dataclasses
    import re as _re
    from langchain_core.messages import AIMessage
    from text2shacl.workflows.base import GenerationRequest
    from text2shacl.understanding.requirement_decomposer import RequirementDecomposerAgent

    fields = {f.name: f.type for f in dataclasses.fields(GenerationRequest)}
    check("I1 a GenerationRequest carries ONE requirement: a single text field (constraint: str), no list of "
          "requirements", fields.get("constraint") in (str, "str")
          and not any("requirements" in name for name in fields))

    class Replies:
        def __init__(self, *replies):
            self.replies = list(replies)

        def invoke(self, messages):
            return AIMessage(content=self.replies.pop(0), response_metadata={"finish_reason": "stop"})

    def reply(text, source):
        return json.dumps({"constraints": [{"text": text, "logical_operator": None, "source_text": source}]})

    requirement = "When defining an invoice, it must have a total. It must have a date."
    # The first reply leaves the second sentence uncovered: the Decomposer classifies it with a second call.
    agent = RequirementDecomposerAgent(Replies(reply("It must have a total.", "When defining an invoice, it must have a total."),
                                               reply("It must have a date.", "It must have a date.")))
    constraints = agent({"request": GenerationRequest(constraint=requirement, ontology="")})["constraints"]
    check("I2 every constraint of a run carries the request's own text as source_requirement, the uncovered-sentence "
          "classification included (one requirement instance per state)",
          [c["text"] for c in constraints] == ["It must have a total.", "It must have a date."]
          and {c.get("origin") for c in constraints} == {"DECOMPOSITION", "UNCOVERED_SENTENCE"}
          and all(c["source_requirement"] == requirement for c in constraints))
    inputs = safe(api("requirement_linking_inputs", scope_module), constraints)
    check("I2 so a decomposed state yields at most one requirement-linking input, the request's requirement",
          isinstance(inputs, tuple) and len(inputs) == 1 and inputs[0].scope_text == requirement
          and inputs[0].requirement_ref == safe(api("requirement_ref"), requirement))

    writers = []
    for root, _, files in os.walk(os.path.join(REPO, "src", "text2shacl")):
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(root, name)
                text = open(path, encoding="utf-8").read()
                # A key written with a value that is not a read of the constraint's own field.
                if any(not value.startswith("self.constraint") for value in
                       _re.findall(r"[\"']source_requirement[\"']\s*:\s*(\S+)", text)):
                    writers.append(os.path.relpath(path, os.path.join(REPO, "src", "text2shacl")))
    check("I3 the Decomposer is the only production writer of source_requirement (an AtomicConstraint field)",
          writers == ["understanding/requirement_decomposer.py"])
    system_source = open(os.path.join(REPO, "src", "text2shacl", "workflows/full/workflow.py"),
                         encoding="utf-8").read()
    generate = system_source[system_source.index("    def _generate(self"):system_source.index("    def _prepare(self")]
    check("I3 each run's state is built fresh from its one request: no requirement linking record is carried in",
          '"request": effective' in generate and "requirement_linking_results" not in generate)
    batch_source = open(os.path.join(REPO, "src", "text2shacl", "runtime/batch_runs.py"), encoding="utf-8").read()
    check("I4 a batch keeps one state per item (combined batches too): identical-text items never share a state",
          "runs[item.id] = _ItemRun(system, state, trace)" in batch_source
          and "requirement_linking" not in batch_source)

    # Two instances with identical text: two states, two owners in fact, whatever their requirement_ref.
    first = constraints_of(MIXTURE, MIXTURE_CONSTRAINTS)
    second = constraints_of(MIXTURE, MIXTURE_CONSTRAINTS)
    state_a, _, _ = linked_state(first)
    state_b, _, _ = linked_state(second, LinkerModel(choice={"chemical mixture": EX + "ChemicalRole"}))
    a, b = state_a.get("requirement_linking_results") or [], state_b.get("requirement_linking_results") or []
    check("I5 two identical-text requirement instances (two runs) keep independent records: the same requirement_ref, "
          "different decisions, neither state holding the other's",
          len(a) == len(b) == 1 and a[0]["requirement_ref"] == b[0]["requirement_ref"]
          and a[0]["links"][0]["uri"] == EX + "ChemicalMixture" and b[0]["links"][0]["uri"] == EX + "ChemicalRole"
          and a[0] is not b[0])
    c2 = by_id(first)["C2"]
    check("I5 each run's constraints read only their own run's scope link",
          [s["link"]["uri"] for s in scopes(c2, a)] == [EX + "ChemicalMixture"]
          and [s["link"]["uri"] for s in scopes(by_id(second)["C2"], b)] == [EX + "ChemicalRole"])
    check("I5 putting both records in ONE state is refused (two records of one owner), never one silently kept",
          isinstance(safe(api("active_links"), [], a + b), LinkingResultError)
          and isinstance(safe(api("scope_links", scope_module), c2, a + b), LinkingResultError))


if __name__ == "__main__":
    sys.exit(main())
