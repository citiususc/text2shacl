"""The uncertainty policy: whether an admitted semantic uncertainty is an internal ASSUMPTION or a REVIEW.

Review admission (``semantic_reviews.admit_reviews``) decides what is an unresolved, material, user-relevant issue of the
final artifact. This module decides, for each such issue, whether Text2SHACL may keep its decision autonomously under the
run's ``review_sensitivity`` (an ASSUMPTION, kept internal) or must ask a person (a REVIEW). In order:

1. **Admissibility** (``assumability``): a closed list of reasons an issue can never be assumed, whatever the
   sensitivity — a missing semantic constraint, an unsettled gap, an unverified draft, a decision with no evidence, a
   decision the ontology contradicts, anything that is not Text2SHACL's own recorded decision. Such an issue stays a REVIEW.
2. **Risk** (``assess``): three ordinal factors read from recorded evidence only — evidence deficiency, ambiguity,
   semantic impact — each 0, 1 or 2 points. ``risk = (points + 1) / 7``: every admitted issue has a risk above 0 (it is
   not a fully justified decision, or admission would not have produced it), the highest is 1. The factors weigh the
   same: no data calibrates them yet. **The risk is a heuristic ordering, not a probability of error.**
3. **Threshold** (``outcome``): REVIEW when ``risk > 1 - review_sensitivity`` (exact rational arithmetic; a tie is an
   ASSUMPTION). Sensitivity 1.0 keeps every admitted issue a REVIEW (the behavior before this policy); 0.0 assumes every
   admissible one. For the same evidence, a higher sensitivity never yields fewer Reviews.
4. **Delegation**: a person who answered "I don't know" (``declined_interaction``) delegated the decision: an admissible
   issue is then an ASSUMPTION (``USER_DELEGATED``) at any sensitivity; an inadmissible one stays a REVIEW.

Everything here is a pure function of its inputs: the same evidence, the same assessment, always.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional

POLICY_VERSION = "uncertainty-policy/3"
ASSUMPTION, REVIEW = "ASSUMPTION", "REVIEW"
OUTCOMES = (ASSUMPTION, REVIEW)
DEFAULT_REVIEW_SENSITIVITY = 1.0
RISK_DENOMINATOR = 7  # (0..6 points) + 1

EVIDENCE_LEVELS = ("STRONG", "MODERATE", "WEAK")  # deficiency points 0, 1, 2
AMBIGUITY_LEVELS = ("NONE", "LOW", "HIGH")         # points 0, 1, 2
IMPACT_LEVELS = ("LOW", "MEDIUM", "HIGH")          # points 0, 1, 2

# Why an issue can never be assumed (checked before any risk).
NOT_ASSUMABLE = ("NOT_A_DECISION", "MISSING_SEMANTICS", "UNSETTLED_GAP", "UNVERIFIED_DRAFT", "NO_EVIDENCE",
                 "CONTRADICTED_BY_ONTOLOGY", "UNCLASSIFIED", "VACUOUS_TARGET")
# Why an outcome was reached.
REASONS = ("WITHIN_SENSITIVITY", "ABOVE_SENSITIVITY", "NOT_ASSUMABLE", "USER_DELEGATED")

_SH = "http://www.w3.org/ns/shacl#"
_TARGET_PREDICATES = {_SH + p for p in ("targetClass", "targetNode", "targetSubjectsOf", "targetObjectsOf")}
_RDFS_DOMAIN = "http://www.w3.org/2000/01/rdf-schema#domain"
_RDFS_SUBCLASS = "http://www.w3.org/2000/01/rdf-schema#subClassOf"
_RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
_STANDARD_FALLBACK_TERMS = {"http://www.w3.org/1999/02/22-rdf-syntax-ns#value",
                            "http://www.w3.org/2000/01/rdf-schema#Resource"}


def validate_review_sensitivity(value: Any, where: str = "review_sensitivity") -> float:
    """``value`` as a float in [0, 1], or ValueError: a number (never a bool), finite, within the bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number between 0.0 and 1.0, not {value!r}")
    number = float(value)
    if not 0.0 <= number <= 1.0:  # also rejects NaN
        raise ValueError(f"{where} must be between 0.0 and 1.0, not {value!r}")
    return number


def threshold(sensitivity: float) -> Fraction:
    """``1 - sensitivity`` exactly (the decimal the user wrote, not its binary approximation)."""
    return 1 - Fraction(str(validate_review_sensitivity(sensitivity)))


def _normal(text: Optional[str]) -> str:
    return re.sub(r"[\W_]+", " ", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text or "")).strip().lower()


def _local(iri: str) -> str:
    return re.split(r"[#/]", iri.rstrip("#/"))[-1] if iri else ""


class Ontology:
    """The few ontology facts the policy reads, from an rdflib Graph (or none)."""

    def __init__(self, graph=None):
        self.graph = graph

    def _objects(self, iri, predicate) -> List[str]:
        if self.graph is None or not iri:
            return []
        from rdflib import URIRef
        return sorted(str(o) for o in self.graph.objects(URIRef(iri), URIRef(predicate)) if isinstance(o, URIRef))

    def labels(self, iri) -> List[str]:
        if self.graph is None or not iri:
            return []
        from rdflib import Literal, URIRef
        return sorted(str(o) for o in self.graph.objects(URIRef(iri), URIRef(_RDFS_LABEL)) if isinstance(o, Literal))

    def domains(self, iri) -> List[str]:
        return self._objects(iri, _RDFS_DOMAIN)

    def superclasses(self, iri) -> set:
        """``iri`` and every class it is (transitively) an rdfs:subClassOf."""
        seen, stack = set(), [iri]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self._objects(current, _RDFS_SUBCLASS))
        return seen


def _label_match(mention: Optional[str], iri: str, ontology: Ontology) -> bool:
    """The mention, normalized (case, separators, camel case), is exactly one of the term's labels or its local name."""
    text = _normal(mention)
    return bool(text) and text in {_normal(label) for label in ontology.labels(iri)} | {_normal(_local(iri))}


def _domain_fit(iri: str, targets: Iterable[str], ontology: Ontology) -> Optional[bool]:
    """Whether a property's declared rdfs:domain admits the shape's target classes: True (some target is, or is a
    subclass of, a declared domain), False (a domain is declared and no target fits: contradicting evidence), None (no
    declared domain, or no target class: no evidence either way)."""
    domains, targets = set(ontology.domains(iri)), [t for t in targets if t]
    if not domains or not targets:
        return None
    return any(ontology.superclasses(t) & domains for t in targets)


def _shift(level: int, by: int) -> int:
    return max(0, min(2, level - by))


def assumability(issue: Mapping[str, Any]) -> Optional[str]:
    """None when the issue may be assumed, else its NOT_ASSUMABLE code. ``issue``: see ``assess``."""
    kind, params = issue["kind"], issue["params"]
    if issue.get("source_kind") != "ASSUMPTION":
        return "NOT_A_DECISION"  # a draft, an open gap, a configured target's vacuity, an implementation doubt, a reason
    if (issue.get("contribution") or "APPROVED_ARTIFACT") != "APPROVED_ARTIFACT":
        return "UNVERIFIED_DRAFT"
    if kind == "UNREPRESENTED_MENTION":
        return "MISSING_SEMANTICS"
    if kind == "OTHER":
        return "UNCLASSIFIED"
    if kind == "INTERPRETATION" and params.get("reason") != "AUTOMATIC_ALTERNATIVE":
        return "UNSETTLED_GAP" if params.get("reason") == "UNSETTLED_GAP" else "UNVERIFIED_DRAFT"
    if kind == "TERM_MAPPING":
        if params.get("selection_basis") == "DRAFT_FALLBACK":
            return "UNVERIFIED_DRAFT"
        if params.get("source") == "AUTOMATIC_FALLBACK" or params.get("standard_fallback") \
                or (params.get("selected_term") or {}).get("iri") in _STANDARD_FALLBACK_TERMS:
            return "NO_EVIDENCE"
    if kind == "TARGET_SELECTION" and params.get("strategy") in ("GLOBAL_TYPED_NODES_FALLBACK", "UNRESOLVED_TARGET"):
        return "NO_EVIDENCE"
    if kind == "TARGET_SELECTION" and issue.get("vacuous_existence"):
        # Policy /3 (text2shacl.shacl.vacuity): the target already guarantees the value the constraint requires, so the
        # validation Text2SHACL chose cannot detect what the text asks for. Only a person can establish the population.
        return "VACUOUS_TARGET"
    if kind == "VALUE_ASSUMPTION" and params.get("value_basis") == "DRAFT_VALUE":
        return "UNVERIFIED_DRAFT"
    if kind not in ("TERM_MAPPING", "TARGET_SELECTION", "VALUE_ASSUMPTION", "INTERPRETATION"):
        return "UNCLASSIFIED"
    return None


_TERM_BASE = {("LINKER_DEGRADED_EXACT_LABEL", "ONTOLOGY_SUPPORTED"): 0, ("NOMINATION_REVISION", "CONTEXT_SUPPORTED"): 1,
              ("BEST_EFFORT", "ONTOLOGY_SUPPORTED"): 1, ("BEST_EFFORT", "CONTEXT_SUPPORTED"): 1}
_TARGET_BASE = {"T2": 0, "T1": 1, "T1b": 1, "T3": 2, "T4": 2}


def _evidence(issue, ontology, notes) -> Optional[int]:
    """Evidence deficiency points (0 strong .. 2 weak), or None when the ontology contradicts the decision."""
    kind, params = issue["kind"], issue["params"]
    if kind == "TERM_MAPPING":
        iri = params["selected_term"]["iri"]
        level = _TERM_BASE.get((params.get("selection_basis"), params.get("source")), 2)
        notes.append(f"basis {params.get('selection_basis')} / {params.get('source')}: {EVIDENCE_LEVELS[level]}")
        mention = (params.get("mention") or {}).get("text")
        if mention and _label_match(mention, iri, ontology):
            level = _shift(level, 1)
            notes.append("the mention is exactly a label of the term")
        if params.get("role") == "property":
            fit = _domain_fit(iri, issue.get("target_classes") or (), ontology)
            if fit is False:
                notes.append("the property's declared domain admits none of the shape's targets")
                return None
            if fit:
                level = _shift(level, 1)
                notes.append("the property's declared domain admits the shape's target")
        return level
    if kind == "TARGET_SELECTION":
        level = _TARGET_BASE.get(params.get("strategy"), 2)
        notes.append(f"strategy {params.get('strategy')}: {EVIDENCE_LEVELS[level]}")
        return level
    if kind == "VALUE_ASSUMPTION":
        if params.get("value_basis") == "UNWRITTEN_BOOLEAN":
            notes.append("a Boolean the text states without writing it: MODERATE")
            return 1
        level = 1 if params.get("evidence") else 2
        notes.append("a value the text leaves open, " + ("cited ontology facts: MODERATE" if level == 1 else
                                                         "no cited fact: WEAK"))
        return level
    notes.append("a reading chosen automatically among several: WEAK")
    return 2


def _ambiguity(issue, ontology, notes) -> int:
    kind, params = issue["kind"], issue["params"]
    if kind == "TERM_MAPPING":
        if "alternatives_considered" in issue:
            count = issue["alternatives_considered"]
            level = 0 if count == 0 else 1 if count == 1 else 2
            notes.append(f"{count} other candidate term(s) considered")
            return level
        notes.append("no record of the candidates considered: LOW (conservative)")
        return 1
    if kind == "TARGET_SELECTION":
        # Policy /2: the request's other constraints are evidence of the focus too. When none of them targets the
        # selected focus, each focus they do target is a competing candidate (a requirement usually constrains one
        # focus; a class named inside a nested condition, "the buyer of the agreement", is easily taken as its own).
        competing = int(issue.get("competing_targets") or 0)
        if params.get("strategy") == "T2":
            if not competing:
                notes.append("the single declared domain of a linked property: NONE")
                return 0
            count = 1
            notes.append("the single declared domain of a linked property")
        else:
            count = issue.get("candidate_classes")
            if count is None:
                notes.append("no record of the candidate classes: HIGH (conservative)")
                return 2
            notes.append(f"{count} linked class(es)")
        if competing:
            notes.append(f"the request's other constraints target {competing} other focus(es), never this one")
            count = max(count, 1) + competing
        return 0 if count <= 1 else 1 if count == 2 else 2
    if kind == "VALUE_ASSUMPTION":
        if params.get("value_basis") == "UNWRITTEN_BOOLEAN":
            notes.append("a Boolean: LOW")
            return 1
        notes.append("a value the text leaves open: HIGH")
        return 2
    notes.append("several readings: HIGH")
    return 2


def _impact(issue, notes) -> int:
    kind = issue["kind"]
    predicates = set(issue.get("anchor_predicates") or ())
    if kind == "TARGET_SELECTION" or predicates & _TARGET_PREDICATES:
        level = 2
        notes.append("decides which nodes a shape validates: HIGH")
    elif kind == "INTERPRETATION":
        level = 2
        notes.append("decides the reading of the whole constraint: HIGH")
    else:
        level = 1
        notes.append("changes which graphs conform to one constraint: MEDIUM")
    dependents = int(issue.get("dependent_constraints") or 0)
    if dependents > 0 and level < 2:
        level += 1
        notes.append(f"{dependents} other constraint(s) use the same decision: raised one level")
    return level


def assess(issue: Mapping[str, Any], *, ontology=None) -> Dict[str, Any]:
    """The policy's assessment of one admitted issue (no sensitivity yet).

    ``issue``: {kind, params, source_kind, contribution ("APPROVED_ARTIFACT" | "HITL_DRAFT" | "NOT_GENERATED"),
    target_classes (the included shape's target classes), anchor_predicates (IRIs of the anchors' predicates),
    dependent_constraints (how many other included constraints use the same term), alternatives_considered (a TERM
    best effort's recorded candidate count), candidate_classes (a TARGET's linked classes), competing_targets (policy
    /2: the foci of the request's other included constraints, when none is the selected one), vacuous_existence
    (policy /3: the target's existence requirements its own targets make vacuous), delegated (bool)}.
    Absent optional fields are missing evidence: the rules then take the conservative level they document.
    Returns {assumable, not_assumable, evidence, ambiguity, impact, points, risk (str fraction), risk_value, notes}."""
    ontology = ontology if isinstance(ontology, Ontology) else Ontology(ontology)
    notes: List[str] = []
    blocked = assumability(issue)
    record: Dict[str, Any] = {"policy_version": POLICY_VERSION, "assumable": blocked is None, "not_assumable": blocked,
                              "evidence": None, "ambiguity": None, "impact": None, "points": None, "risk": None,
                              "risk_value": None, "notes": notes}
    if blocked is not None:
        return record
    deficiency = _evidence(issue, ontology, notes)
    if deficiency is None:
        record.update(assumable=False, not_assumable="CONTRADICTED_BY_ONTOLOGY")
        return record
    ambiguity, impact = _ambiguity(issue, ontology, notes), _impact(issue, notes)
    points = deficiency + ambiguity + impact
    risk = Fraction(points + 1, RISK_DENOMINATOR)
    record.update(evidence=EVIDENCE_LEVELS[deficiency], ambiguity=AMBIGUITY_LEVELS[ambiguity],
                  impact=IMPACT_LEVELS[impact], points=points, risk=f"{risk.numerator}/{risk.denominator}",
                  risk_value=round(float(risk), 4))
    return record


def outcome(assessment: Mapping[str, Any], sensitivity: float, *, delegated: bool = False) -> Dict[str, Any]:
    """{outcome, reason, review_sensitivity, threshold}: REVIEW when not assumable, or when ``risk > 1 - sensitivity``
    (not delegated); ASSUMPTION otherwise."""
    limit = threshold(sensitivity)
    base = {"review_sensitivity": float(sensitivity), "threshold": f"{limit.numerator}/{limit.denominator}"}
    if not assessment["assumable"]:
        return {"outcome": REVIEW, "reason": "NOT_ASSUMABLE", **base}
    if delegated:
        return {"outcome": ASSUMPTION, "reason": "USER_DELEGATED", **base}
    numerator, denominator = (int(x) for x in assessment["risk"].split("/"))
    if Fraction(numerator, denominator) > limit:
        return {"outcome": REVIEW, "reason": "ABOVE_SENSITIVITY", **base}
    return {"outcome": ASSUMPTION, "reason": "WITHIN_SENSITIVITY", **base}


def policy_issue(review: Mapping[str, Any], *, bases: Mapping[str, Mapping[str, Any]],
                 linking: Optional[Mapping[str, Any]], graphs: Mapping[str, Any]) -> Dict[str, Any]:
    """The policy's input for one admitted Review-shaped record ({constraint_id, kind, params, source_kind, anchors,
    assumption_ids, materiality}), from the records the run (or a persisted run) holds: ``bases`` (assumption id -> its
    ``basis``), ``linking`` (the constraint's linking result) and ``graphs`` (constraint id -> its included graph, as
    composed for the document). The same builder serves finalization and the offline evaluation."""
    from rdflib import URIRef
    cid, kind, params = review["constraint_id"], review["kind"], review["params"]
    basis = next((bases.get(i) for i in review.get("assumption_ids") or () if bases.get(i) is not None), {}) or {}
    graph = graphs.get(cid)
    targets = sorted({str(o) for o in graph.objects(None, URIRef(_SH + "targetClass"))
                      if isinstance(o, URIRef)}) if graph is not None else []
    issue: Dict[str, Any] = {
        "constraint_id": cid, "kind": kind, "params": params, "source_kind": review.get("source_kind"),
        "contribution": (review.get("materiality") or {}).get("contribution"),
        "target_classes": targets,
        "anchor_predicates": sorted({a["predicate"] for a in review.get("anchors") or () if a.get("predicate")}),
        "delegated": bool(params.get("declined_interaction") or basis.get("declined_interaction")),
    }
    if kind == "TERM_MAPPING":
        iri = (params.get("selected_term") or {}).get("iri")
        node = URIRef(iri) if iri else None
        issue["dependent_constraints"] = sum(
            1 for other, g in graphs.items()
            if other != cid and node is not None and ((node, None, None) in g or (None, None, node) in g))
        if "alternatives" in basis:
            issue["alternatives_considered"] = len(basis["alternatives"])
        elif basis.get("origin") == "BEST_EFFORT_TERM":
            issue["alternatives_considered"] = 0  # the best effort records its considered list only when not empty
    if kind == "TARGET_SELECTION":
        own = {l["uri"] for l in (linking or {}).get("links") or ()
               if l.get("outcome") == "linked" and l.get("status", "active") == "active"
               and "class" in (l.get("entity_types") or ())}
        if linking is not None:
            issue["candidate_classes"] = len(own)
        # Policy /2: the foci the request's other included constraints target. When the selected focus is one of them,
        # the request agrees with it (0); otherwise each of them not already among the constraint's own linked classes
        # is a competing candidate focus.
        selected = (params.get("target") or {}).get("iri")
        foci = {str(o) for other, g in graphs.items() if other != cid and g is not None
                for p in _TARGET_PREDICATES for o in g.objects(None, URIRef(p)) if isinstance(o, URIRef)}
        issue["competing_targets"] = 0 if not foci or selected in foci else len(foci - own - {selected})
        # Policy /3: existence requirements the shape's own targets make vacuous (targetSubjectsOf P with P required).
        from text2shacl.shacl.vacuity import vacuous_existence
        issue["vacuous_existence"] = len(vacuous_existence(graph)) if graph is not None else 0
    return issue


def prospective_issue(request_type: str, *, constraint_id: str, candidates: int, role: Optional[str] = None
                      ) -> Dict[str, Any]:
    """The issue a HITL question at a decision point stands for, before Text2SHACL has decided anything: the decision it
    would take if nobody answered, with the weakest admissible evidence (conservative: nothing is known yet of what the
    automatic completion would find) and the question's own candidates. ``request_type``: choose_target, clarify_term,
    provide_value or choose_interpretation; ``candidates``: the options the question would offer. A term or target
    question with no candidate has no admissible automatic decision: it is NOT assumable (always asked)."""
    base = {"constraint_id": constraint_id, "source_kind": "ASSUMPTION", "contribution": "APPROVED_ARTIFACT",
            "prospective": True}
    if request_type == "clarify_term":
        if candidates < 1:
            return {**base, "kind": "OTHER", "params": {}}
        return {**base, "kind": "TERM_MAPPING", "alternatives_considered": candidates - 1,
                "params": {"selected_term": {"iri": "", "label": None}, "role": role or "property",
                           "selection_basis": "BEST_EFFORT", "source": "MODEL_INFERENCE"},
                "anchor_predicates": [_SH + ("targetClass" if role == "class" else "path")]}
    if request_type == "choose_target":
        if candidates < 1:
            return {**base, "kind": "OTHER", "params": {}}
        return {**base, "kind": "TARGET_SELECTION", "candidate_classes": candidates,
                "params": {"target": {"kind": "CLASS", "iri": "", "label": None}, "strategy": "T4",
                           "source": "AUTOMATIC_FALLBACK"}, "anchor_predicates": [_SH + "targetClass"]}
    if request_type == "provide_value":
        return {**base, "kind": "VALUE_ASSUMPTION", "params": {"value_basis": "RESOLVED_GAP_VALUE",
                                                               "source": "MODEL_INFERENCE"}}
    return {**base, "kind": "INTERPRETATION", "params": {"reason": "AUTOMATIC_ALTERNATIVE", "source": "MODEL_INFERENCE"}}


def asks(issue: Mapping[str, Any], sensitivity: float) -> bool:
    """Whether a HITL run asks a person about ``issue``: exactly when the policy makes it a REVIEW."""
    return decide(issue, sensitivity)["outcome"] == REVIEW


def decide(issue: Mapping[str, Any], sensitivity: float, *, ontology=None) -> Dict[str, Any]:
    """``assess`` then ``outcome``: the whole policy record of one issue."""
    assessment = assess(issue, ontology=ontology)
    return {**assessment, **outcome(assessment, sensitivity, delegated=bool(issue.get("delegated")))}


__all__ = ["POLICY_VERSION", "ASSUMPTION", "REVIEW", "OUTCOMES", "DEFAULT_REVIEW_SENSITIVITY", "NOT_ASSUMABLE", "REASONS",
           "EVIDENCE_LEVELS", "AMBIGUITY_LEVELS", "IMPACT_LEVELS", "Ontology", "validate_review_sensitivity",
           "threshold", "assumability", "assess", "outcome", "decide", "policy_issue", "prospective_issue", "asks"]
