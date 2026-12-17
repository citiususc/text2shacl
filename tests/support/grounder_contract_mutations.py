"""The mutations: each one reintroduces a regression the contract removed, at one production point,
and ``test_grounder_contract`` must catch it (a check of the named groups fails while it is applied).

    MUTATIONS = [(name, groups, patch_factory),...]   # patch_factory() -> a context manager

Test-side only: production never reads this module. Every patch is undone on exit.
"""

import contextlib
import copy
import re
from unittest import mock

import text2shacl.understanding.grounding.grounding_input as input_module
import text2shacl.understanding.grounding.grounder as grounder
from text2shacl.composition import integrator as integrator_module

ALWAYS = re.compile(r"")
NEVER = re.compile(r"(?!)")
G = grounder._Reader


def attr(target, name, value):
    return lambda: mock.patch.object(target, name, value)


def wrap(target, name, after):
    """``target.name`` replaced by the original followed by ``after(self, result, *args, **kwargs)``."""
    original = getattr(target, name)

    def patched(self, *args, **kwargs):
        return after(self, original(self, *args, **kwargs), *args, **kwargs)
    return lambda: mock.patch.object(target, name, patched)


def several(*factories):
    @contextlib.contextmanager
    def patch():
        with contextlib.ExitStack() as stack:
            for factory in factories:
                stack.enter_context(factory())
            yield
    return patch


# --- the mutated behaviours -----------------------------------------------------------------------------------------

def _old_root(self, expression):
    """The root rule: no operator forbids a logical root."""
    operator = self.constraint["logical_operator"]
    root = (expression["kind"], expression.get("operator") if expression["kind"] == "LOGICAL" else None)
    if operator is None and (root[0] == "IF_THEN" or root[1] in ("OR", "XOR", "NOT")):
        raise grounder._Invalid("invalid_logical_structure", "no operator, no logical root")
    if operator is not None and root != grounder._REQUIRED_ROOT[operator]:
        raise grounder._Invalid("invalid_logical_structure", "root")


def _old_root_xor_only(self, expression):
    if self.constraint["logical_operator"] is None and expression.get("operator") == "XOR":
        raise grounder._Invalid("invalid_logical_structure", "no operator, no XOR root")
    return ORIGINAL_CHECK_ROOT(self, expression)


ORIGINAL_CHECK_ROOT = G.check_root


def _sibling_literals(self, result, *args, **kwargs):
    """Literals read from the whole requirement (the paraphrase no longer anchors them)."""
    self.text = self.requirement = " ".join(str(self.constraint["source_requirement"]).split())
    return result


def _reversed_subjects_of(self, path, *args, **kwargs):
    if self.target["kind"] == "SUBJECTS_OF" and path["steps"] and kwargs.get("from_focus", True):
        path["steps"][0]["inverse"] = path["steps"][0]["property_iri"] == self.target["uri"] or path["steps"][0][
            "inverse"]
    return path


def _target_property_path(self, path, *args, **kwargs):
    if self.target["kind"] == "SUBJECTS_OF" and path["steps"]:
        path["steps"][0]["property_iri"] = self.target["uri"]
    return path


def _node_kind_as_any_uri(self, node, *args, **kwargs):
    for item in grounder._nodes(node) if node else ():
        if item.get("value_kind") == "NODE_KIND" and item["node_kind"] == "IRI":
            item.pop("node_kind")
            item.update(value_kind="DATATYPE", datatype="ANY_URI")
    return node


def _flatten_every_value(self, node, *args, **kwargs):
    if node and node.get("kind") == "EVERY_VALUE" and node["condition"].get("kind") == "LOGICAL":
        steps = node["path"]["steps"]
        inner = copy.deepcopy(node["condition"])
        for operand in inner["operands"]:
            operand["path"] = {"steps": copy.deepcopy(steps) + operand["path"]["steps"]}
        return inner
    return node


def _any_pattern(self, pattern, source, where):
    return pattern.strip()


def _requirement_phrase(self, phrase):
    wanted = " ".join(str(phrase).split()).casefold()
    return bool(wanted) and any(wanted in t.casefold() for t in (*self.local, self.constraint["source_requirement"]))


def _direct_without_missing_term_guard(self, feature, phrase, immaterial):
    if not self.local_phrase(phrase) or not grounder._FEATURE_CUES[feature].search(phrase):
        raise grounder._Invalid("inadmissible_outcome", "DIRECT")


def _value_bypass(self, value, where, paths):
    if isinstance(value, dict) and set(value) == {"term"} and value["term"] in self.terms:
        term = self.terms[value["term"]]
        return {"iri": term.uri}, term
    return ORIGINAL_VALUE(self, value, where, paths)


ORIGINAL_VALUE = G.value
ORIGINAL_MEANING_IRIS = grounder.meaning_iris


def _iris_without_values(meaning):
    found = ORIGINAL_MEANING_IRIS(meaning)
    found["values"] = []
    return found


def _closed_any_iri(self, data, where, used):
    return {key: [grounder.STRUCTURAL_TERMS.get(r, self.requirement_refs.get(r, r)) for r in data[key]]
            for key in ("declared_properties", "ignored_properties")}


ORIGINAL_UNAUTHORIZED = grounder.unauthorized_terms


def _unauthorized_without_closed(meaning, grounding_input):
    stripped = copy.deepcopy(meaning)
    for node in grounder._nodes(stripped["expression"]):
        if node.get("kind") == "CLOSED":
            node["declared_properties"], node["ignored_properties"] = [], []
    return ORIGINAL_UNAUTHORIZED(stripped, grounding_input)


ORIGINAL_EVIDENCE = input_module.requirement_property_evidence


def _evidence_with_sibling_text(constraint_id, **kwargs):
    texts = {c["constraint_id"]: c["text"] for c in kwargs["constraints"]}
    return [{**entry, "text": texts[entry["constraint_id"]]} for entry in ORIGINAL_EVIDENCE(constraint_id, **kwargs)]


ORIGINAL_OUTCOME = integrator_module._Constraint.outcome


def _no_constraint_as_missing(self):
    status, reason = ORIGINAL_OUTCOME(self)
    return ("NO_ARTIFACT", "not_processed") if status == "NO_CONSTRAINT" else (status, reason)


def _inventory_in_conditions(self, ref, where):
    if isinstance(ref, str) and ref in self.requirement_refs:
        return grounder._Term(ref, self.requirement_refs[ref], (), (), ("datatype_property",), (), None, True)
    return ORIGINAL_TERM(self, ref, where)


ORIGINAL_TERM = G.term


def _unauthorized_without_focus_gate(meaning, grounding_input):
    """The authority rule: every authorized term usable anywhere, the focus URI included."""
    authorized = set(input_module.authorized_uris(grounding_input))
    return sorted({iri for where, iris in grounder.meaning_iris(meaning).items() if where != "focus"
                   for iri in iris} - authorized)


# --- the list -------------------------------------------------------------------------------------------------------

MUTATIONS = [
    ("1 restore sibling datatype leakage (no local datatype cue)", "B",
     attr(grounder, "_DATATYPE_CUES", {k: ALWAYS for k in grounder._DATATYPE_CUES})),
    ("2 allow sibling numeric leakage (literals read from the whole requirement)", "B",
     wrap(G, "__init__", _sibling_literals)),
    ("3 logical_operator None rejects NOT again", "A", attr(G, "check_root", _old_root)),
    ("4 logical_operator None rejects XOR again", "A", attr(G, "check_root", _old_root_xor_only)),
    ("5 an explicit IF_THEN may become AND (root not enforced)", "A",
     attr(grounder, "_mandated_root", lambda expression, operator: expression)),
    ("6 restore the automatic minCount 0 (canonicalization off)", "C",
     attr(grounder, "_canonical_counts", lambda low, high: {k: v for k, v in (("min_count", low), ("max_count", high))
                                                            if v is not None})),
    ("7 restore the automatic minCount 1 existence (existence cue always found)", "BC",
     attr(grounder, "_EXISTENCE", ALWAYS)),
    ("8 retain a redundant minCount 0 beside maxCount", "C",
     attr(grounder, "_canonical_counts", lambda low, high: {k: v for k, v in (("min_count", low), ("max_count", high))
                                                            if v is not None and not (k == "min_count" and v == 0
                                                                                      and high is None)})),
    ("9 convert a SUBJECTS_OF path to inverse", "D", wrap(G, "path", _reversed_subjects_of)),
    ("10 use the target property instead of the condition property", "D", wrap(G, "path", _target_property_path)),
    ("11 conflate nodeKind IRI with the anyURI datatype", "E", wrap(G, "expression", _node_kind_as_any_uri)),
    ("12 remove EVERY_VALUE nesting (flatten to whole-path tests)", "E", wrap(G, "expression", _flatten_every_value)),
    ("13 allow an arbitrary regex with no provenance", "G", attr(G, "pattern", _any_pattern)),
    ("14 let sibling text authorize a regex (phrase read in the requirement)", "G",
     attr(G, "local_phrase", _requirement_phrase)),
    ("15 allow DIRECT for a missing term", "H", attr(G, "admit_direct", _direct_without_missing_term_guard)),
    ("16 allow DIRECT for a representable NODE_KIND (feature cue always found)", "H",
     attr(grounder, "_FEATURE_CUES", {k: ALWAYS for k in grounder._FEATURE_CUES})),
    ("17 allow the target URI as a class without independent authority", "I",
     attr(grounder, "condition_authorized_uris",
          lambda gi: {t["uri"] for t in input_module.authorized_terms(gi)})),
    ("18 allow the target URI as hasValue without authority", "I",
     several(attr(G, "value", _value_bypass), attr(grounder, "meaning_iris", _iris_without_values))),
    ("19 allow a CLOSED property without authorized provenance", "F",
     several(attr(G, "closed", _closed_any_iri), attr(grounder, "unauthorized_terms", _unauthorized_without_closed))),
    ("20 let CLOSED evidence import sibling semantics (sibling text in the inventory)", "F",
     attr(input_module, "requirement_property_evidence", _evidence_with_sibling_text)),
    ("21 treat closed false / an open shape as a meaningful constraint (OPEN_SHAPE refused)", "F",
     attr(grounder, "NO_CONSTRAINT_REASONS", ("PERMISSION_ONLY",))),
    ("22 the model-facing kind list diverges from the reader / IR (EVERY_VALUE dropped from the prompt)", "P",
     attr(grounder, "SEMANTIC_GROUNDER_INSTRUCTIONS", grounder.SEMANTIC_GROUNDER_INSTRUCTIONS.replace("EVERY_VALUE",
                                                                                                    "EACH_VALUE"))),
    ("23 NO_CONSTRAINT falls into fallback / failure (integration treats it as missing)", "C",
     attr(integrator_module._Constraint, "outcome", _no_constraint_as_missing)),
    # architecture-specific
    ("24 an inventory (R) property usable in a condition", "F", attr(G, "term", _inventory_in_conditions)),
    ("25 NO_CONSTRAINT admitted beside an obligation or a bound (restriction cues off)", "C",
     attr(grounder, "_RESTRICTION", ())),
    ("26 an IF_THEN the text does not state is accepted (conditional cue always found)", "A",
     attr(grounder, "_LOGICAL_CUES", {**grounder._LOGICAL_CUES, "IF_THEN": ALWAYS})),
    ("27 a sibling's upper bound leaks (at-most-one cue always found)", "B", attr(grounder, "_AT_MOST_ONE", ALWAYS)),
    ("28 the post-grounding check forgets the focus / condition split (Step 11's unauthorized_terms)", "I",
     attr(grounder, "unauthorized_terms", _unauthorized_without_focus_gate)),
    ("29 the constraint's source span is not local evidence (text only)", "B",
     attr(grounder, "local_semantic_evidence", lambda constraint: [" ".join(constraint["text"].split())])),
]
