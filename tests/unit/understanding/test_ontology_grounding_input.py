"""The Grounder's canonical input (``text2shacl.understanding.grounding.grounding_input``): one constraint's
AtomicConstraint, its mentions and active links (never a candidate, decision or evidence of linking), its target
selection (the one source of the focus, any kind, or none) and the configured property terms that apply to it —
and the authorization view: a URI is usable only from an active linked EntityLink or an applicable ConfiguredTerm;
a context fact, a candidate or a no_link mention authorizes nothing. Also the run's configured terms projected
from a real request (target and property, distinct ids, requirement scope).

Records come from the real ``select_target`` (fake models) and contract-valid linking results; nothing is a model
call.

    python tests/unit/understanding/test_ontology_grounding_input.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import dataclasses
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from tests.support.target_selection import (  # noqa: E402
    AUTHOR,
    BOOK,
    CLASS,
    EX,
    PERSON,
    PROPERTY,
    Model,
    configured,
    linking,
    none,
    pick,
    term,
)

from text2shacl.understanding.grounding.grounding_input import (  # noqa: E402
    COMPOSITE_OPERATORS,
    GroundingInputError,
    authorized_terms,
    authorized_uris,
    build_constraint_grounding_input,
    is_authorized,
    validate_constraint_grounding_input,
)
from text2shacl.understanding.target_selection.result import constraint_target_selection  # noqa: E402
from text2shacl.understanding.target_selection.selector import select_target  # noqa: E402

CHECKS = []
SCOPE = "Every Book must have an author."
BOOK1 = EX + "Book1"
LINKED = linking(SCOPE, term("Book", "CLASS", BOOK, CLASS), term("author", "PROPERTY", AUTHOR, PROPERTY))
TARGET_TERM = configured("target", BOOK1, n=1)
PROPERTY_TERM = configured("property", AUTHOR, n=2)


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def constraint(cid="C1", text=SCOPE, operator=None):
    return {"constraint_id": cid, "source_requirement": text, "text": text, "logical_operator": operator}


def textual(result=LINKED, ref="T1"):
    return constraint_target_selection(result["constraint_id"], select_target(result, scope_text=SCOPE,
                                                                                model=Model(pick(ref))))


def configured_selection(terms, kind, result=LINKED):
    return constraint_target_selection(result["constraint_id"], select_target(
        result, scope_text=SCOPE, model=None, configured_terms=list(terms), configured_target_kind=kind))


def build(selection=None, terms=(), result=LINKED, item=None):
    return build_constraint_grounding_input(constraint=item or constraint(), linking_result=result,
                                            target_selection=selection or textual(result), configured_terms=terms)


def refused(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except GroundingInputError as exc:
        return exc.field
    return None


def edited(value, edit):
    value = copy.deepcopy(value)
    edit(value)
    return value


def keys_of(value):
    """Every key at every level of a JSON value."""
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in keys_of(v)}
    if isinstance(value, list):
        return {k for v in value for k in keys_of(v)}
    return set()


def main():
    textual_checks()
    configured_checks()
    property_checks()
    projection_checks()
    no_target_checks()
    authorization_checks()
    refusal_checks()
    record_checks()
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


# -- the shapes ----------------------------------------------------------------------------------------------

def textual_checks():
    value = build()
    check("textual target: the constraint, its mentions and active links as the linking result holds them, the "
          "target selection (Book via its link), no property term",
          value["constraint_id"] == "C1" and value["constraint"] == constraint()
          and value["mentions"] == LINKED["mentions"] and value["links"] == LINKED["links"]
          and value["target_selection"]["selection"]["target"] == {"kind": "CLASS", "uri": BOOK}
          and value["target_selection"]["selection"]["link_ids"] == ["L:C1.M1#1"] and value["property_terms"] == [])
    check("textual: both linked terms authorized (Book, author), each by its link, with its mention and types",
          authorized_terms(value) == [
              {"uri": BOOK, "source": "link", "ref": "L:C1.M1#1", "mention_id": "C1.M1", "entity_types": CLASS,
               "role": None},
              {"uri": AUTHOR, "source": "link", "ref": "L:C1.M2#1", "mention_id": "C1.M2",
               "entity_types": PROPERTY, "role": None}]
          and authorized_uris(value) == sorted([BOOK, AUTHOR]))
    check("no candidates: no LinkDecision, candidate URI, retrieval signal or evidence of linking in the input",
          not {"decisions", "evidence", "candidate_uris", "candidates", "retrieval_signals"} & keys_of(value))


def configured_checks():
    selection = configured_selection([TARGET_TERM], "NODE")
    value = build(selection, terms=[TARGET_TERM])
    check("configured NODE target ex:Book1, named by no mention: valid, its kind kept (NODE), authorized by its "
          "configured term — the one the selection keeps, not copied again",
          value["target_selection"]["selection"]["target"] == {"kind": "NODE", "uri": BOOK1}
          and is_authorized(value, BOOK1) and value["property_terms"] == []
          and [t for t in authorized_terms(value) if t["source"] == "configured"]
          == [{"uri": BOOK1, "source": "configured", "ref": TARGET_TERM["evidence_id"], "mention_id": None,
               "entity_types": [], "role": "target"}]
          and value["target_selection"]["configured_terms"] == [TARGET_TERM])
    for kind in ("CLASS", "SUBJECTS_OF", "OBJECTS_OF"):
        check(f"configured {kind}: the kind reaches the input intact",
              build(configured_selection([TARGET_TERM], kind), terms=[TARGET_TERM])["target_selection"]["selection"]
              ["target"]["kind"] == kind)


def property_checks():
    only_book = linking(SCOPE, term("Book", "CLASS", BOOK, CLASS))
    value = build(textual(only_book), terms=[PROPERTY_TERM], result=only_book)
    check("configured property ex:author, named by no mention: authorized as a configured property term, never "
          "a target (the target stays Book) and never a mention",
          value["property_terms"] == [PROPERTY_TERM] and is_authorized(value, AUTHOR)
          and value["target_selection"]["selection"]["target"]["uri"] == BOOK
          and [m["text"] for m in value["mentions"]] == ["Book"]
          and [t["role"] for t in authorized_terms(value) if t["uri"] == AUTHOR] == ["property"])
    both = build(configured_selection([TARGET_TERM, PROPERTY_TERM], "NODE"), terms=[TARGET_TERM, PROPERTY_TERM])
    selection = both["target_selection"]
    check("configured target and property together: distinct ids and roles, both requirement-scoped; the "
          "selection cites only the target, the input keeps the property apart",
          selection["selection"]["configured_term"] == TARGET_TERM["evidence_id"]
          and selection["configured_terms"] == [TARGET_TERM] and both["property_terms"] == [PROPERTY_TERM]
          and TARGET_TERM["evidence_id"] != PROPERTY_TERM["evidence_id"]
          and [(t["role"], t["ref"]) for t in authorized_terms(both) if t["source"] == "configured"]
          == [("target", TARGET_TERM["evidence_id"]), ("property", PROPERTY_TERM["evidence_id"])])
    scoped = configured("property", AUTHOR, n=3, scope={"type": "constraint", "constraint_id": "C1"})
    other = configured("property", PERSON, n=4, scope={"type": "constraint", "constraint_id": "C2"})
    value = build(terms=[other, scoped, PROPERTY_TERM])
    check("only the property terms that apply to the constraint are kept (requirement, or this constraint), in "
          "evidence-id order — another constraint's is not",
          [t["evidence_id"] for t in value["property_terms"]] == [PROPERTY_TERM["evidence_id"], scoped["evidence_id"]])


def projection_checks():
    from text2shacl.workflows.base import GenerationRequest, RequestedTarget
    from text2shacl.understanding.configured_terms import (
        configured_target_kind,
        configured_terms,
    )
    from text2shacl.understanding.target_selection.factory import (
        configured_target_terms,
    )

    request = GenerationRequest(constraint=SCOPE, ontology="", target=RequestedTarget(
        iri=BOOK1, kind="NODE", property_iri=AUTHOR, property_type="object_property"))
    target, prop = configured_terms(request, "run-A")
    check("the request projected: a target term and a property term, distinct deterministic ids (one sequence "
          "per role in the run's configuration namespace), both requirement-scoped, honest config paths",
          target == {"role": "target", "uri": BOOK1, "scope": {"type": "requirement"}, "config_path": "request.target",
                     "evidence_id": "ev:run-A.configuration:1"}
          and prop == {"role": "property", "uri": AUTHOR, "scope": {"type": "requirement"},
                       "config_path": "request.target.property_iri", "evidence_id": "ev:run-A.configuration:2"}
          and configured_terms(request, "run-A") == (target, prop) and configured_target_kind(request) == "NODE")
    only = dataclasses.replace(request, target=RequestedTarget(property_iri=AUTHOR))
    check("a property alone: its term keeps its own id (…:2), no target term, no kind; no RequestedTarget: nothing",
          [t["evidence_id"] for t in configured_terms(only, "run-A")] == ["ev:run-A.configuration:2"]
          and configured_target_kind(only) is None
          and configured_terms(dataclasses.replace(request, target=None), "run-A") == ())
    check("the Target Selector's configured-term projection unchanged: the target term alone (the property is "
          "never handed to it) and the kind",
          configured_target_terms(request, "run-A") == ((target,), "NODE"))
    linked = linking(SCOPE, term("Book", "CLASS", BOOK, CLASS), term("author", "PROPERTY", AUTHOR, PROPERTY))
    terms = configured_terms(request, "run-A")
    selection = constraint_target_selection("C1", select_target(linked, scope_text=SCOPE, model=None,
                                                                configured_terms=[target],
                                                                configured_target_kind="NODE"))
    value = build(selection, terms=terms, result=linked)
    check("the projected terms make a valid input: the target the selection's, the property the input's own",
          value["property_terms"] == [prop] and value["target_selection"]["configured_terms"] == [target])


def no_target_checks():
    unlinked = linking(SCOPE, term("Book", "CLASS", None), term("author", "PROPERTY", AUTHOR, PROPERTY))
    deterministic = constraint_target_selection("C1", select_target(unlinked, scope_text=SCOPE, model=None))
    value = build(deterministic, result=unlinked)
    check("no target (no_linked_class_term): valid, the selection's none_reason kept, no focus invented",
          value["target_selection"]["selection"]["target"] is None
          and value["target_selection"]["selection"]["none_reason"] == "no_linked_class_term"
          and authorized_uris(value) == [AUTHOR])
    declined = constraint_target_selection("C1", select_target(LINKED, scope_text=SCOPE,
                                                               model=Model(none("not_mentioned"))))
    check("no target (the model's not_mentioned): valid, the linked terms still authorized, no focus",
          build(declined)["target_selection"]["selection"]["none_reason"] == "not_mentioned"
          and authorized_uris(build(declined)) == sorted([BOOK, AUTHOR]))
    check("a no_link mention stays in the input (a decision) but is never authorized",
          [link["outcome"] for link in value["links"]] == ["no_link", "linked"]
          and [t["mention_id"] for t in authorized_terms(value)] == ["C1.M2"])


# -- authorization -------------------------------------------------------------------------------------------

def authorization_checks():
    value = build()
    context = {"facts": [{"fact_id": "C1.F1", "kind": "DOMAIN", "subject": AUTHOR, "object": PERSON}],
               "entities": [{"iri": PERSON, "qname": "ex:Person", "kind": "Class"}]}
    try:
        build_constraint_grounding_input(constraint=constraint(), linking_result=LINKED, target_selection=textual(),
                                         context=context)
        takes_context = True
    except TypeError:
        takes_context = False
    check("context does not authorize: a URI only in a context fixture (Person) is not authorized; the builder "
          "takes no context and the input holds none",
          not takes_context and not is_authorized(value, PERSON)
          and refused(validate_constraint_grounding_input, {**value, "context": context}) == "grounding_input")
    candidates = copy.deepcopy(LINKED)
    candidates["decisions"][0]["candidate_uris"] = [BOOK, PERSON]  # Person a candidate of 'Book', not linked
    value = build(textual(candidates), result=candidates)
    check("a candidate does not authorize: Person, a candidate of 'Book' never linked, is in no authorized term "
          "and nowhere in the input",
          not is_authorized(value, PERSON) and PERSON not in json.dumps(value))
    punned = linking(SCOPE, term("Book", "CLASS", BOOK, ["class", "object_property"]),
                     term("author", "PROPERTY", AUTHOR, PROPERTY))
    check("punning: a link with several entity types keeps them all",
          authorized_terms(build(textual(punned), result=punned))[0]["entity_types"] == ["class", "object_property"])
    unresolved = edited(build(), lambda v: v["links"][0].update(candidates=[PERSON]))
    with_candidates = edited(build(), lambda v: v.update(candidates={"C1.M1": [BOOK, PERSON]}))
    check("an unresolved mention with a candidate list for the Grounder to choose from cannot be expressed: "
          "refused (exact keys)",
          refused(validate_constraint_grounding_input, unresolved) == "links[0]"
          and refused(validate_constraint_grounding_input, with_candidates) == "grounding_input")
    check("authorization reads only a valid input",
          refused(authorized_terms, edited(build(), lambda v: v["links"].pop())) == "links")


# -- refusals ------------------------------------------------------------------------------------------------

def refusal_checks():
    c2 = linking(SCOPE, term("Book", "CLASS", BOOK, CLASS), cid="C2")
    check("wrong constraint: the C1 linking result with a C2 target selection -> refused",
          refused(build, textual(c2)) == "target_selection.constraint_id")
    foreign = textual(linking(SCOPE, term("Book", "CLASS", PERSON, CLASS), term("author", "PROPERTY", AUTHOR,
                                                                                  PROPERTY)))
    check("a target citing a link the input does not hold to its URI (another result's L:C1.M1#1 -> Person) -> "
          "refused",
          refused(build, foreign) == "target_selection.selection.link_ids[0]")
    other_link = edited(textual(), lambda v: (v["selection"].update(link_ids=["L:C1.M2#1"]),
                                              v["decision"].update(from_link_ids=["L:C1.M2#1"])))
    check("the target must resolve to the links it cites: citing author's link for Book -> refused, though another "
          "mention links Book",
          refused(build, other_link) == "target_selection.selection.link_ids[0]")
    value = build(terms=[PROPERTY_TERM])
    wrong_scope = {**PROPERTY_TERM, "scope": {"type": "constraint", "constraint_id": "C2"}}
    check("a property term scoped to C2 in C1's input -> refused (scope)",
          refused(validate_constraint_grounding_input, edited(value, lambda v: v.update(property_terms=[wrong_scope])))
          == "property_terms[0].scope")
    check("a target ConfiguredTerm in the property slot -> refused (role)",
          refused(validate_constraint_grounding_input, edited(value, lambda v: v.update(property_terms=[TARGET_TERM])))
          == "property_terms[0].role")
    twin = {**PROPERTY_TERM, "uri": PERSON}
    selection = configured_selection([TARGET_TERM], "NODE")
    check("one id, two contents: the run's terms naming one id twice -> refused; a property term reusing the "
          "target's id -> refused",
          refused(build, terms=[PROPERTY_TERM, twin]) == "property_terms[1].evidence_id"
          and refused(validate_constraint_grounding_input, build(), configured_terms=[PROPERTY_TERM, twin])
          == "configured_terms"
          and refused(validate_constraint_grounding_input, edited(
              build(selection, terms=[TARGET_TERM]),
              lambda v: v.update(property_terms=[{**PROPERTY_TERM, "evidence_id": TARGET_TERM["evidence_id"]}])))
          == "property_terms[0].evidence_id")
    check("source configured without its provenance (the selection's term removed) -> refused",
          refused(validate_constraint_grounding_input,
                  edited(build(selection, terms=[TARGET_TERM]),
                         lambda v: v["target_selection"].update(configured_terms=[])))
          == "target_selection.selection.configured_term")
    check("against the run's terms: an applicable property left out, or an applicable configured target the "
          "selection does not cite -> refused",
          refused(validate_constraint_grounding_input, build(), configured_terms=[PROPERTY_TERM]) == "property_terms"
          and refused(build, terms=[TARGET_TERM]) == "target_selection")
    check("against the linking result: mentions or links other than the result's -> refused",
          refused(validate_constraint_grounding_input, build(), linking_result=linking(
              SCOPE, term("Book", "CLASS", BOOK, CLASS))) == "mentions")
    check("the AtomicConstraint: another id, an unknown operator, a text the spans are not over -> refused",
          refused(validate_constraint_grounding_input, edited(build(), lambda v: v["constraint"].update(
              constraint_id="C2"))) == "constraint_id"
          and refused(build, item=constraint(operator="AND")) == "constraint.logical_operator"
          and refused(build, item=constraint(text="Every Loan must have a date.")) is not None)


# -- the record ----------------------------------------------------------------------------------------------

def record_checks():
    selection = configured_selection([TARGET_TERM, PROPERTY_TERM], "NODE")
    value = build(selection, terms=[TARGET_TERM, PROPERTY_TERM])
    check("plain JSON: a round trip validates to the same input",
          validate_constraint_grounding_input(json.loads(json.dumps(value))) == value)
    check("deterministic: the run's terms in another order -> the same input",
          build(selection, terms=[PROPERTY_TERM, TARGET_TERM]) == value)
    inputs = (copy.deepcopy(LINKED), copy.deepcopy(selection), [copy.deepcopy(TARGET_TERM),
                                                                copy.deepcopy(PROPERTY_TERM)], constraint())
    item = constraint()
    terms = [TARGET_TERM, PROPERTY_TERM]
    built = build_constraint_grounding_input(constraint=item, linking_result=LINKED, target_selection=selection,
                                             configured_terms=terms)
    built["links"][0]["uri"] = PERSON
    built["property_terms"][0]["uri"] = PERSON
    check("no input changed, and the input shares nothing with them",
          (LINKED, selection, terms, item) == inputs)
    forbidden = {"target_identification", "target_identifications", "selected_candidate",
                 "target_mention_id", "target_entity_iri", "configured_target", "configured_property",
                 "selected_by", "candidates"}
    check("no removed shape: no identification, candidate, target mention/entity or separate configured field, at "
          "any level (the input and its authorized terms)",
          not forbidden & (keys_of(value) | keys_of(authorized_terms(value))) and ".T" not in json.dumps(value)
          and ".P\"" not in json.dumps(value))
    from text2shacl.workflows.state import COMPOSITE_OPERATORS as STATE_OPERATORS
    check("the AtomicConstraint's operators are the state's", COMPOSITE_OPERATORS == tuple(STATE_OPERATORS))
    code = ("import sys, text2shacl.understanding.grounding.grounding_input\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('langgraph', 'langchain_core', 'openai') "
            "or m.startswith(('text2shacl.config', 'text2shacl.inference.providers', 'text2shacl.inference.context', 'text2shacl.inference.models', 'text2shacl.inference.policy', 'text2shacl.inference.rate_limit', 'text2shacl.workflows', "
            "'text2shacl.ontology_linking_comparison'))))")

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "PYTHONDONTWRITEBYTECODE": "1"})
    check("isolation: imports no LangGraph, system, state, inference, Grounder, Target Identifier or comparator",
          done.returncode == 0 and done.stdout.strip() == "[]")


if __name__ == "__main__":
    sys.exit(main())
