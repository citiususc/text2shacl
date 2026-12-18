"""The best-effort target strategies T4 and T2 never create ontology URI authority.

T4 reads the constraint's subject words against the ontology catalog (and, failing that, the declared domains of its
linked properties). That reading is evidence of WHICH class the constraint is about; it is never authority for a URI.
A target URI comes only from an authorized source: an active local EntityLink of the constraint (the Ontology Linker's,
a Linker-admitted human term included), an applicable requirement-level ScopeLink (R.M1), or the configuration (which
outranks every best effort). So T4 may only REUSE the exact URI of one of the Selector's own offered candidates, citing
it; otherwise it abstains.

A1  an unauthorized lexical catalog match is rejected (T4 abstains; the ladder goes on).
A2  an active local link to the exact URI is reused, cited as the selection's link.
A3  an applicable scope link (R.M1) to the exact URI is reused, cited and held.
A4  a scope link of the same requirement does not authorize a constraint that does not inherit the scope.
A5  a configured target outranks T4: best effort does not run.
A6  a different authorized URI is never substituted for the lexical result.
A7  provenance names the authority (link / scope link); the TARGET assumption stays (strategy T4).
V   defense in depth: the orchestrator refuses a best-effort target of a link-reusing strategy (T1, T1b, T3, T4) that
    does not cite an authorized link of the constraint.
N   normal selection unchanged: the inherited-scope rule, model selection, configuration.

T2 is an ontology-structural inference, kept as one: an active authorized property EntityLink of the constraint plus
the ontology's explicit, unique named ``rdfs:domain`` of that property derive the target class. The record states that
derivation (``derivation``: the property link, the property, the domain) and it is checked — the link against the
constraint's links, the axiom against the graph. Without both, T2 abstains.

D1  an unlinked property derives no target.
D2  an active linked property with a unique rdfs:domain derives that class.
D3  the record names the derivation: property link, property URI, domain; a policy check says it.
D4  revising the supporting property link drops the T2 target.
D5  several domains derive nothing.
D6  a derivation naming a property whose domain is not the target is refused.
D7  the TARGET assumption stays (strategy T2).
D8  a T2 target without its derivation (the former record) is refused by the orchestrator.

Real catalog; hand-built linking results; no model.

    python tests/unit/understanding/test_target_fallback_authority.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.understanding.linking.result import requirement_ref  # noqa: E402
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import (  # noqa: E402
    TargetSelectorInputError,
    assumed_target_selection,
    select_target,
)

CHECKS = []
EX = "http://example.org/inv#"
ONTOLOGY = """@prefix ex: <http://example.org/inv#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Invoice a owl:Class ; rdfs:label "invoice"@en .
ex:InvoiceRecord a owl:Class ; rdfs:label "invoice record"@en .
ex:total a owl:DatatypeProperty ; rdfs:label "total"@en ; rdfs:domain ex:Invoice .
ex:amount a owl:DatatypeProperty ; rdfs:label "amount"@en ; rdfs:domain ex:Invoice , ex:InvoiceRecord .
ex:note a owl:DatatypeProperty ; rdfs:label "note"@en .
"""
REQUIREMENT = "When defining an invoice record, the invoice must have a total."
TEXT = "The invoice must have a total."
SCOPE = {"text": "an invoice record", "span": {"start": REQUIREMENT.index("an invoice record"),
                                               "end": REQUIREMENT.index("an invoice record") + len("an invoice record")}}
BEFORE_T4 = ("T1", "T1b", "T2", "T3")  # isolate T4: the strategies before it are spent


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def safe(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        return exc


def graph():
    return Graph().parse(data=ONTOLOGY, format="turtle")


def linking(*terms, text=TEXT):
    """A ConstraintLinkingResult of C1 with (mention text, kind, uri or None, types) terms."""
    mentions, links, decisions = [], [], []
    for n, (word, kind, uri, types) in enumerate(terms, 1):
        mid, start = f"C1.M{n}", text.index(word)
        mentions.append({"mention_id": mid, "text": word, "expected_kind": kind, "text_scope": "constraint",
                         "scope_ref": "C1", "span": {"start": start, "end": start + len(word)}})
        links.append({"link_id": f"L:{mid}#1", "mention_id": mid, "revision": 1, "outcome": "linked" if uri else "no_link",
                      "uri": uri, "entity_types": list(types) if uri else [], "decision_id": f"D:link:{mid}#1",
                      "status": "active", "supersedes": None})
    return {"constraint_id": "C1", "mentions": mentions, "links": links, "decisions": decisions, "evidence": []}


def scope_link(uri):
    start = REQUIREMENT.index("invoice record")
    mention = {"mention_id": "R.M1", "text": "invoice record", "expected_kind": "CLASS", "text_scope": "requirement",
               "scope_ref": "R", "span": {"start": start, "end": start + len("invoice record")}}
    link = {"link_id": "L:R.M1#1", "mention_id": "R.M1", "revision": 1, "outcome": "linked", "uri": uri,
            "entity_types": ["class"], "decision_id": "D:link:R.M1#1", "status": "active", "supersedes": None}
    return {"requirement_ref": requirement_ref(REQUIREMENT), "mention": mention, "link": link}


def t4(linking_result, **extra):
    return safe(assumed_target_selection, linking_result, scope_text=TEXT, graph=graph(), strategies_tried=BEFORE_T4,
                **extra)


def target_of(found):
    return found[0].selection["target"] if isinstance(found, tuple) and found[0] is not None else None


def main() -> int:
    a_checks()
    system_checks()
    normal_checks()
    t2_checks()
    passed = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if passed else 'FAILED'}")
    return 0 if passed else 1


def a_checks():
    found = t4(linking())
    check("A1 an unauthorized lexical catalog match ('The invoice' ~ ex:Invoice, no link, no scope, no configuration): "
          "T4 abstains", isinstance(found, tuple) and found[1] != "T4"
          and (target_of(found) or {}).get("uri") != EX + "Invoice")
    check("A1 ... and the ladder goes on to its next strategy (the typed-nodes fallback), never an invented class",
          isinstance(found, tuple) and found[1] == "GLOBAL_TYPED_NODES_FALLBACK")

    local = linking(("invoice", "CLASS", EX + "Invoice", ("class",)))
    found = t4(local)
    check("A2 an active local link to the exact URI: T4 reuses ex:Invoice", isinstance(found, tuple)
          and found[1] == "T4" and target_of(found) == {"kind": "CLASS", "uri": EX + "Invoice"})
    check("A2 ... citing that link as its authority (source link, L:C1.M1#1)",
          isinstance(found, tuple) and found[0] is not None and found[0].selection["source"] == "link"
          and found[0].selection["link_ids"] == ["L:C1.M1#1"] and found[0].decision["from_link_ids"] == ["L:C1.M1#1"])

    scoped = t4(linking(), inherited_scope=SCOPE, scope_links=(scope_link(EX + "Invoice"),))
    check("A3 an applicable scope link R.M1 -> ex:Invoice: T4 reuses ex:Invoice",
          isinstance(scoped, tuple) and scoped[1] == "T4" and target_of(scoped) == {"kind": "CLASS", "uri": EX + "Invoice"})
    check("A3 ... citing L:R.M1#1 and holding the scope link (the requirement's authority)",
          isinstance(scoped, tuple) and scoped[0] is not None and scoped[0].selection["link_ids"] == ["L:R.M1#1"]
          and [s["link"]["link_id"] for s in scoped[0].scope_links] == ["L:R.M1#1"])

    check("A4 scope links without the constraint's inherited scope are refused (no authority for a non-inheriting "
          "constraint)", isinstance(t4(linking(), scope_links=(scope_link(EX + "Invoice"),)), TargetSelectorInputError))

    other = t4(linking(("invoice", "CLASS", EX + "InvoiceRecord", ("class",))))
    check("A6 the lexical result is ex:Invoice and the only authorized class is ex:InvoiceRecord: T4 does not substitute "
          "it (abstains)", isinstance(other, tuple) and other[1] != "T4")
    other = t4(linking(), inherited_scope=SCOPE, scope_links=(scope_link(EX + "InvoiceRecord"),))
    check("A6 ... nor an applicable scope link to another URI", isinstance(other, tuple) and other[1] != "T4")


def _state(linking_result, *, inherits, scope=None, configured=None, text=TEXT):
    constraint = {"constraint_id": "C1", "source_requirement": REQUIREMENT, "text": text, "logical_operator": None,
                  "origin": "DECOMPOSITION", **({"inherited_scope": SCOPE} if inherits else {})}
    previous = constraint_target_selection("C1", configured if configured is not None else select_target(
        copy.deepcopy(_valid(linking_result)), scope_text=text, model=None))
    records = []
    if scope is not None:
        link = scope_link(scope)
        records = [{"requirement_ref": link["requirement_ref"], "mentions": [link["mention"]],
                    "decisions": [], "links": [link["link"]], "evidence": []}]
    return {"run_id": "run-t4", "constraints": [constraint], "ontology_linking_results": [linking_result],
            "ontology_target_selections": [previous], "ontology_graph": graph(), "requirement_linking_results": records,
            "target_strategies_tried": {"C1": list(BEFORE_T4)}, "semantic_assumptions": [], "execution_trace": []}


def _valid(linking_result):
    """The same result with the LinkDecisions the validator asks for (one per mention)."""
    result = copy.deepcopy(linking_result)
    result["decisions"] = [{"decision_id": link["decision_id"], "decision_type": "link",
                            "decided_by": {"component": "ontology_linker", "method": "model_selection",
                                           "model_call_ref": None},
                            "evidence_ids": [], "policy_checks": [], "rationale": None, "status": "accepted",
                            "mention_id": link["mention_id"], "outcome": link["outcome"], "uri": link["uri"],
                            "candidate_uris": [link["uri"]] if link["uri"] else [],
                            "no_link_reason": None if link["uri"] else "no_suitable_candidate"}
                           for link in result["links"]]
    return result


def _system():
    return system_module.FullWorkflow(models={"default": None})


def system_checks():
    system = _system()
    state = _state(_valid(linking()), inherits=True, scope=EX + "Invoice")
    # The requirement's record: scope_links reads it whole (mention + link per index).
    update = safe(system._automatic_target, state, "C1")
    selection = ((update.get("ontology_target_selections") or [{}])[0].get("selection")
                 if isinstance(update, dict) else None) or {}
    assumption = [a for a in (update or {}).get("semantic_assumptions") or [] if a["kind"] == "TARGET"] \
        if isinstance(update, dict) else []
    check("A3/A7 (orchestrator) an inheriting constraint's T4 reuses its scope link: ex:Invoice citing L:R.M1#1",
          selection.get("target") == {"kind": "CLASS", "uri": EX + "Invoice"} and selection.get("link_ids") == ["L:R.M1#1"])
    check("A7 (mutation 8) T4 stays best effort: a TARGET assumption, strategy T4, though the URI is authorized",
          [(a["decision"]["target"]["strategy"], a["decision"]["target"]["iri"]) for a in assumption]
          == [("T4", EX + "Invoice")])

    state = _state(_valid(linking()), inherits=False, scope=EX + "Invoice")
    update = safe(system._automatic_target, state, "C1")
    selection = ((update.get("ontology_target_selections") or [{}])[0].get("selection")
                 if isinstance(update, dict) else None) or {}
    check("A4 (orchestrator) the same requirement's R.M1 -> ex:Invoice does not authorize a constraint that does not "
          "inherit the scope: no ex:Invoice target", isinstance(update, dict)
          and (selection.get("target") or {}).get("uri") != EX + "Invoice")

    term = {"role": "target", "uri": EX + "Invoice", "scope": {"type": "requirement"}, "config_path": "input.target.iri",
            "evidence_id": "ev:run-t4:1"}
    configured = select_target(_valid(linking()), scope_text=TEXT, model=None, configured_terms=[term],
                               configured_target_kind="CLASS")
    state = _state(_valid(linking()), inherits=False, configured=configured)
    update = safe(system._automatic_target, state, "C1")
    check("A5 a configured target outranks best effort: T4 does not run (no update, no assumption)", update == {})

    # V: an unauthorized T4 result (the former behaviour) is refused by the orchestrator, whatever produced it.
    from text2shacl.understanding.target_selection.selector import _result

    def former_t4(linking_result, **kwargs):
        result = _result("C1", "D:target:C1#2", "automatic_best_effort", None, "Semantic completion target strategy T4.",
                         target=("CLASS", EX + "Invoice"), linking_result=linking_result, configured_terms=())
        return result, "T4", "ONTOLOGY_SUPPORTED", [*BEFORE_T4, "T4"]

    original = system_module.assumed_target_selection
    system_module.assumed_target_selection = former_t4
    try:
        state = _state(_valid(linking()), inherits=False)
        update = safe(system._automatic_target, state, "C1")
    finally:
        system_module.assumed_target_selection = original
    selection = ((update.get("ontology_target_selections") or [{}])[0].get("selection")
                 if isinstance(update, dict) and update.get("ontology_target_selections") else None) or {}
    check("V (mutation 7) the orchestrator refuses a T4 target that cites no authorized link (no ex:Invoice admitted)",
          isinstance(update, dict) and (selection.get("target") or {}).get("uri") != EX + "Invoice"
          and not any(a["kind"] == "TARGET" for a in update.get("semantic_assumptions") or []))

    # V2: a T4 target citing a scope link that does not apply to this constraint (it does not inherit the scope).
    def foreign_scope_t4(linking_result, **kwargs):
        result = _result("C1", "D:target:C1#2", "automatic_best_effort", None, "Semantic completion target strategy T4.",
                         target=("CLASS", EX + "Invoice"), link=type("L", (), {"link_id": "L:R.M1#1"})(),
                         linking_result=linking_result, configured_terms=(), scopes=(scope_link(EX + "Invoice"),))
        return result, "T4", "ONTOLOGY_SUPPORTED", [*BEFORE_T4, "T4"]

    system_module.assumed_target_selection = foreign_scope_t4
    try:
        state = _state(_valid(linking()), inherits=False, scope=EX + "Invoice")
        update = safe(system._automatic_target, state, "C1")
    finally:
        system_module.assumed_target_selection = original
    selection = ((update.get("ontology_target_selections") or [{}])[0].get("selection")
                 if isinstance(update, dict) and update.get("ontology_target_selections") else None) or {}
    check("V (mutation 9) the orchestrator refuses a T4 target citing a scope link not in force for this constraint "
          "(it does not inherit the scope), whatever the producer held", isinstance(update, dict)
          and (selection.get("target") or {}).get("uri") != EX + "Invoice")


def normal_checks():
    scoped = select_target(_it(), scope_text="It must have a total.", model=None, inherited_scope=SCOPE,
                           scope_links=(scope_link(EX + "Invoice"),))
    check("N the inherited-scope rule is unchanged: 'It must have a total.' -> ex:Invoice, deterministic_inherited_scope",
          scoped.selection["target"] == {"kind": "CLASS", "uri": EX + "Invoice"}
          and scoped.decision["decided_by"]["method"] == "deterministic_inherited_scope")


def _it():
    text = "It must have a total."
    start = text.index("total")
    return _valid({"constraint_id": "C1", "evidence": [], "decisions": [],
                   "mentions": [{"mention_id": "C1.M1", "text": "total", "expected_kind": "PROPERTY",
                                 "text_scope": "constraint", "scope_ref": "C1", "span": {"start": start, "end": start + 5}}],
                   "links": [{"link_id": "L:C1.M1#1", "mention_id": "C1.M1", "revision": 1, "outcome": "linked",
                              "uri": EX + "total", "entity_types": ["datatype_property"],
                              "decision_id": "D:link:C1.M1#1", "status": "active", "supersedes": None}]})


# -- T2: authorized property link + explicit unique rdfs:domain -------------------------------------------------------

T2_TEXT = "Each one must have a total, an amount and a note."
BEFORE_T2 = ("T1", "T1b")


def t2_linking(*terms):
    return _valid(linking(*terms, text=T2_TEXT))


def t2(linking_result):
    return safe(assumed_target_selection, linking_result, scope_text=T2_TEXT, graph=graph(), strategies_tried=BEFORE_T2)


def t2_checks():
    from text2shacl.workflows.full.workflow import FullWorkflow
    from text2shacl.understanding.linking.decision import _completion_revision
    from text2shacl.understanding.target_selection.result import TargetSelectionRecordError, validate_best_effort_authority
    from text2shacl.understanding.target_selection.selector import _result

    unlinked = t2(t2_linking(("total", "PROPERTY", None, ())))
    check("D1 an unlinked property derives no target (T2 abstains; no ex:Invoice)",
          isinstance(unlinked, tuple) and unlinked[1] != "T2" and (target_of(unlinked) or {}).get("uri") != EX + "Invoice")
    total = t2_linking(("total", "PROPERTY", EX + "total", ("datatype_property",)))
    found = t2(total)
    check("D2 an active linked property (total) with a unique rdfs:domain derives that class: T2, CLASS ex:Invoice",
          isinstance(found, tuple) and found[1] == "T2" and target_of(found) == {"kind": "CLASS", "uri": EX + "Invoice"})
    record = constraint_target_selection("C1", found[0]) if isinstance(found, tuple) and found[0] else None
    check("D3 the record names the derivation: the property link L:C1.M1#1, its URI and the domain",
          isinstance(record, dict) and record.get("derivation") == {
              "kind": "rdfs_domain", "property_link_id": "L:C1.M1#1", "property_uri": EX + "total",
              "domain_uri": EX + "Invoice"})
    check("D3 ... and the decision says it passed the derivation check (policy rdfs_domain_derivation)",
          isinstance(record, dict) and {"rule_id": "rdfs_domain_derivation", "passed": True}
          in record["decision"]["policy_checks"])
    check("D3 the derivation is valid against the constraint's links and the graph",
          isinstance(record, dict) and not isinstance(safe(validate_best_effort_authority, record, strategy="T2",
                                                          linking_result=total, graph=graph()), Exception))

    several = t2(t2_linking(("amount", "PROPERTY", EX + "amount", ("datatype_property",))))
    check("D5 a property with several domains derives nothing (no forced target)",
          isinstance(several, tuple) and several[1] != "T2")

    if isinstance(record, dict):
        note = t2_linking(("total", "PROPERTY", EX + "total", ("datatype_property",)),
                          ("note", "PROPERTY", EX + "note", ("datatype_property",)))
        forged = copy.deepcopy(record)
        forged.setdefault("derivation", {}).update({"property_link_id": "L:C1.M2#1", "property_uri": EX + "note"})
        check("D6 a derivation naming a property whose domain is not the target (note) is refused",
              isinstance(safe(validate_best_effort_authority, forged, strategy="T2", linking_result=note, graph=graph()),
                         TargetSelectionRecordError))
        forged = copy.deepcopy(record)
        forged.setdefault("derivation", {})["domain_uri"] = EX + "InvoiceRecord"
        forged["selection"]["target"]["uri"] = EX + "InvoiceRecord"
        forged["decision"]["target_uri"] = EX + "InvoiceRecord"
        check("D6 ... nor a derivation whose domain the property does not declare (total -> InvoiceRecord)",
              isinstance(safe(validate_best_effort_authority, forged, strategy="T2", linking_result=total, graph=graph()),
                         TargetSelectionRecordError))
        stale = t2_linking(("total", "PROPERTY", None, ()))
        check("D6 ... nor one whose property link is not an active linked link of the constraint",
              isinstance(safe(validate_best_effort_authority, record, strategy="T2", linking_result=stale, graph=graph()),
                         TargetSelectionRecordError))
    else:
        check("D6 a derivation naming a property whose domain is not the target (note) is refused", False)

    # D7, D8: the orchestrator.
    system = _system()
    state = _state(total, inherits=False, text=T2_TEXT)
    state["target_strategies_tried"] = {"C1": list(BEFORE_T2)}
    update = safe(system._automatic_target, state, "C1")
    selection = ((update.get("ontology_target_selections") or [{}])[0] if isinstance(update, dict) else {}) or {}
    check("D7 the orchestrator admits the T2 target with its derivation, and the TARGET assumption stays (T2)",
          (selection.get("selection") or {}).get("target") == {"kind": "CLASS", "uri": EX + "Invoice"}
          and selection.get("derivation", {}).get("property_link_id") == "L:C1.M1#1"
          and [a["decision"]["target"]["strategy"] for a in (update or {}).get("semantic_assumptions") or []
               if a["kind"] == "TARGET"] == ["T2"])

    if selection.get("selection"):
        revised = _completion_revision(total, scope_text=T2_TEXT, mention_id="C1.M1", phrase=None, uri=EX + "amount",
                                       role="property", graph=graph(), method="linker_revision")
        after = {**state, **update}
        dropped = safe(FullWorkflow._link_changed, None, after, "C1", revised, source="link_revision")
        check("D4 revising the supporting property link drops the T2 target (the Selector decides again)",
              isinstance(dropped, dict)
              and not [x for x in dropped.get("ontology_target_selections", [selection]) if x["constraint_id"] == "C1"])
    else:
        check("D4 revising the supporting property link drops the T2 target", False)

    def former_t2(linking_result, **kwargs):
        result = _result("C1", "D:target:C1#2", "automatic_best_effort", None, "Semantic completion target strategy T2.",
                         target=("CLASS", EX + "Invoice"), linking_result=linking_result, configured_terms=())
        return result, "T2", "ONTOLOGY_SUPPORTED", [*BEFORE_T2, "T2"]

    original = system_module.assumed_target_selection
    system_module.assumed_target_selection = former_t2
    try:
        update = safe(system._automatic_target, state, "C1")
    finally:
        system_module.assumed_target_selection = original
    selection = ((update.get("ontology_target_selections") or [{}])[0].get("selection")
                 if isinstance(update, dict) and update.get("ontology_target_selections") else None) or {}
    check("D8 a T2 target without its derivation (the former record) is refused by the orchestrator",
          isinstance(update, dict) and (selection.get("target") or {}).get("uri") != EX + "Invoice"
          and not any(a["kind"] == "TARGET" for a in update.get("semantic_assumptions") or []))


if __name__ == "__main__":
    sys.exit(main())
