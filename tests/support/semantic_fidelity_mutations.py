"""The mutations: each reintroduces one way of conflating, weakening or corrupting the fidelity evaluation
(or the semantic oracle under it), and ``test_semantic_fidelity`` must catch it — a check of the named groups
fails while it is applied.

    MUTATIONS = [(name, groups, patch_factory),...]   # patch_factory() -> a context manager

Test-side only: neither production nor the evaluator reads this module. Every patch is undone on exit.
"""

import contextlib
import operator as op
from unittest import mock

from rdflib import Literal, URIRef

from evaluation.metrics.semantic_fidelity import fidelity, references, semantics, witnesses
from text2shacl.semantic_ir import semantics as oracle

ORIGINAL_EVALUATE = fidelity.evaluate
ORIGINAL_COMPARE = fidelity.compare
ORIGINAL_CLASSIFY = fidelity.classify
ORIGINAL_WITNESS_SET = witnesses.witness_set
ORIGINAL_GENERIC = witnesses._generic
ORIGINAL_SHACL_OUTCOME = semantics.ShaclSemantics.outcome
ORIGINAL_SHACL_INIT = semantics.ShaclSemantics.__init__
ORIGINAL_HOLDS = semantics.holds
ORIGINAL_SUMMARIZE = fidelity.summarize


def attr(target, name, value):
    return lambda: mock.patch.object(target, name, value)


def several(*factories):
    @contextlib.contextmanager
    def patch():
        with contextlib.ExitStack() as stack:
            for factory in factories:
                stack.enter_context(factory())
            yield
    return patch


def evaluate_then(edit):
    """``fidelity.evaluate`` whose result is edited after the fact (the mutation is in how dimensions are kept)."""
    def mutated(**kwargs):
        result = ORIGINAL_EVALUATE(**kwargs)
        edit(result, kwargs)
        result["diagnostic_class"] = ORIGINAL_CLASSIFY(result["nl_to_ir"]["status"], result["ir_to_shacl"]["status"],
                                                       result["end_to_end"]["status"])
        return result
    return attr(fidelity, "evaluate", mutated)


def evaluate_with(**overrides):
    def mutated(**kwargs):
        kwargs.update({k: (v(kwargs) if callable(v) else v) for k, v in overrides.items()})
        return ORIGINAL_EVALUATE(**kwargs)
    return attr(fidelity, "evaluate", mutated)


def _collapse(result, _):
    result["nl_to_ir"] = result["ir_to_shacl"] = dict(result["end_to_end"])


def _r_a_as_implementation(result, _):
    if result["ir_to_shacl"]["status"] in ("PASS", "FAIL"):
        result["ir_to_shacl"] = dict(result["end_to_end"])


def _target_blamed_on_compiler(result, _):
    if result["target_fidelity"]["upstream"] == "TARGET_MISMATCH":
        result["ir_to_shacl"] = {**result["ir_to_shacl"], "status": "FAIL", "reason": "TARGET_MISMATCH"}


def _gap_fails_implementation(result, kwargs):
    if kwargs.get("outcome") == "SEMANTIC_GAP":
        result["ir_to_shacl"] = {**result["ir_to_shacl"], "status": "FAIL", "reason": "SEMANTIC_MISMATCH"}


def _no_constraint_success(result, kwargs):
    if kwargs.get("outcome") == "NO_CONSTRAINT":
        result["nl_to_ir"] = {**result["nl_to_ir"], "status": "PASS", "reason": None}


def accidental_is_success(nl, impl, e2e):
    return "FULL_MATCH" if e2e == "PASS" else ORIGINAL_CLASSIFY(nl, impl, e2e)


def structural_compare(left, right, ws, mode="EQUIVALENT"):
    """IR compared as JSON, SHACL compared as its triples: structure instead of semantics."""
    import json
    if isinstance(left, semantics.IRSemantics) and isinstance(right, semantics.IRSemantics):
        same = json.dumps(left.expression, sort_keys=True) == json.dumps(right.expression, sort_keys=True)
    elif isinstance(left, semantics.ShaclSemantics) and isinstance(right, semantics.ShaclSemantics):
        same = left.digest == right.digest
    else:
        return ORIGINAL_COMPARE(left, right, ws, mode)
    result = ORIGINAL_COMPARE(left, left, ws, mode)
    if not same:
        result.update(status="MISMATCH", mismatches=1)
    return result


def only_roles(*kept, generic=True):
    allowed = generic

    def mutated(roles, generic=True):
        return ORIGINAL_WITNESS_SET({k: v for k, v in roles.items() if k in kept}, allowed and generic)
    return attr(witnesses, "witness_set", mutated)


def inverted_sparql(self, witness):
    result = ORIGINAL_SHACL_OUTCOME(self, witness)
    if self.implementation == "SPARQL":
        return {"SATISFIES": "VIOLATES", "VIOLATES": "SATISFIES"}.get(result, result)
    return result


def all_roots(self, graph, roots=None, label="A"):
    ORIGINAL_SHACL_INIT(self, graph, None, label)  # the roots ignored: every target shape of the document


def old_path_values(graph, node, path):
    current = {node}
    for step in path["steps"]:
        prop = URIRef(step["property_iri"])
        current = {value for n in current if not isinstance(n, Literal)
                   for value in (graph.subjects(prop, n) if step["inverse"] else graph.objects(n, prop))}
    return current


def swapped_path_values(graph, node, path):
    current = {node}
    for step in path["steps"]:
        prop = URIRef(step["property_iri"])
        current = {value for n in current
                   for value in (graph.objects(n, prop) if step["inverse"] and not isinstance(n, Literal)
                                 else graph.subjects(prop, n) if not step["inverse"] else ())}
    return current


def and_as_or(expression, graph, focus):
    def flip(node):
        if isinstance(node, dict):
            node = {k: flip(v) for k, v in node.items()}
            if node.get("kind") == "LOGICAL" and node.get("operator") == "AND":
                node["operator"] = "OR"
            return node
        if isinstance(node, list):
            return [flip(v) for v in node]
        return node
    return ORIGINAL_HOLDS(flip(expression), graph, focus)


def total_denominator(results):
    out = ORIGINAL_SUMMARIZE(results)
    for dimension in ("nl_to_ir", "ir_to_shacl", "end_to_end"):
        out[dimension]["denominator"] = len(results)
    return out


def own_targets_outcome(self, witness):
    """The SHACL object run with its own targets, the witness's focus never targeted (no controlled focus)."""
    from pyshacl import validate
    from rdflib import SH, Graph
    data = Graph()
    data += witness["graph"]
    shapes = Graph()
    shapes += self.graph
    try:
        _, report, _ = validate(data, shacl_graph=shapes)
    except Exception:  # noqa: BLE001
        return "UNASSESSABLE"
    return "VIOLATES" if witness["focus"] in set(report.objects(None, SH.focusNode)) else "SATISFIES"


def first_linking_match(ir, units, exclude=()):
    """Linking evidence from the first matching unit, ambiguity ignored."""
    from evaluation.metrics.semantic_fidelity import references as refs
    props = refs.ir_anchors(ir.expression) - {refs.CLOSED, refs.FOCUS_TYPE}
    if len(props) != 1:
        return None
    p = next(iter(props))
    for unit in units:
        anchors = unit["anchors"]
        if unit["unit_id"] in exclude or not unit["assessable"] or len(anchors) != 1 or anchors == {p}:
            continue
        q = next(iter(anchors))
        probe = refs.substituted(unit, q, p)
        if ORIGINAL_COMPARE(probe, ir, ORIGINAL_WITNESS_SET({"REFERENCE": probe, "IR": ir}))["status"] == "MATCH":
            return {"unit_id": unit["unit_id"], "gold_property": q, "ir_property": p}
    return None


def value_following_isolate(graph, roots):
    """Isolation by plain reachability: a value (sh:class naming a shape IRI) pulls that shape in."""
    from rdflib import Graph
    out = Graph()
    for node in witnesses.graphs.closure(graph, roots):
        for p, o in graph.predicate_objects(node):
            out.add((node, p, o))
    return out


def divergence_by_trait_only(shacl_side, witness):
    return bool(fidelity.known_divergence(shacl_side.implementation, witness["traits"]))


def nested_targets_kept(self):
    from rdflib import OWL, RDF, RDFS, SH, Graph
    out = Graph()
    shapes = set(self.graph.subjects(RDF.type, SH.NodeShape)) | set(self.roots)
    for s, p, o in self.graph:
        if p in semantics.graphs.TARGETS or (p == RDF.type and o in (RDFS.Class, OWL.Class) and s in shapes):
            continue
        out.add((s, p, o))
    return out


def canonical_rewriting_literals(graph, focus):
    import re
    text = "\n".join(sorted(" ".join("<FOCUS>" if t == focus else t.n3() for t in triple) for triple in graph))
    return re.sub(r"urn:text2shacl:case:case-\d+/", "urn:text2shacl:case:W/", text)


def production_imports_gold():
    import sys
    main = sys.modules.get("__main__")
    if hasattr(main, "_imports"):  # the suite running as a script
        suite = main
    else:
        import tests.evaluation.test_semantic_fidelity as suite
    original = suite._imports

    # Inject into the current semantic oracle module so M22 remains load-bearing.
    def mutated(path):
        found = original(path)
        return found | {"evaluation.metrics.semantic_fidelity.references"} if path.endswith("semantic_ir/semantics.py") else found
    return mock.patch.object(suite, "_imports", mutated)


MUTATIONS = [
    ("1 NL->IR and IR->SHACL collapsed into one metric", "DEC", evaluate_then(_collapse)),
    ("2 R<->A used as implementation fidelity", "DEC", evaluate_then(_r_a_as_implementation)),
    ("3 accidental R=A (R!=I, I!=A) counted as full success", "DEC", attr(fidelity, "classify", accidental_is_success)),
    ("4/5 IR compared as JSON and SHACL as triples (structure, not semantics)", "DEC",
     attr(fidelity, "compare", structural_compare)),
    ("6 witnesses generated only from the IR", "DEC", only_roles("IR", generic=False)),
    ("7 reference-derived witnesses omitted", "DEC W", only_roles("IR", "ARTIFACT")),
    ("8 SPARQL violation polarity inverted", "DEC", attr(semantics.ShaclSemantics, "outcome", inverted_sparql)),
    ("9 target mismatch ignored", "DEC", attr(fidelity, "target_fidelity", lambda a, b: fidelity.TARGET_MATCH)),
    ("10 target mismatch classified as a compiler error", "DEC", evaluate_then(_target_blamed_on_compiler)),
    ("11 Direct evaluated as a structured IR constraint", "DEC",
     evaluate_with(outcome=lambda k: "GROUNDED" if k["outcome"] == "DIRECT" else k["outcome"])),
    ("12 GAP counted as an IR->SHACL failure", "DEC", evaluate_then(_gap_fails_implementation)),
    ("13 individual IR compared against the integrated document (siblings included)", "DEC",
     attr(semantics.ShaclSemantics, "__init__", all_roots)),
    ("14 malformed gold treated as a usable reference", "U", attr(references, "malformation", lambda g, i: None)),
    ("15 inverse path from a literal returns no incoming values", "P DEC", attr(oracle, "path_values", old_path_values)),
    ("16 forward/inverse path steps swapped", "P", attr(oracle, "path_values", swapped_path_values)),
    ("17 comparator > treated as >=", "DEC", attr(oracle, "_ORDER", {**oracle._ORDER, ">": op.ge})),
    ("18 AND treated as OR", "DEC S", attr(semantics, "holds", and_as_or)),
    ("19 NO_CONSTRAINT always counted a success", "DEC", evaluate_then(_no_constraint_success)),
    ("20 HITL fallback treated as a structured implementation", "DEC",
     attr(fidelity, "IR_IMPLEMENTING_MODES", (*fidelity.IR_IMPLEMENTING_MODES, "HITL_DRAFT_FALLBACK"))),
    ("21 unassessable cases included in the denominator", "U", attr(fidelity, "summarize", total_denominator)),
    ("22 production importing the evaluator / gold adapter", "H", production_imports_gold),
    ("23 a shared gold unit judged as a per-constraint equivalence", "DEC", evaluate_with(shared=False)),
    ("24 every mismatch excused as a known engine divergence", "DEC",
     attr(fidelity, "known_divergence", lambda impl, traits: {"id": "any"})),
    ("25 SHACL objects run on their own targets (no controlled focus)", "DEC",
     attr(semantics.ShaclSemantics, "outcome", own_targets_outcome)),
    ("26 no generic boundary witnesses (no literal junction, no class x node kind)", "W S",
     attr(witnesses, "_generic", lambda paths, start: ORIGINAL_GENERIC([], start))),
    ("27 witnesses not deduplicated", "W", attr(witnesses.graphs, "canonical", lambda graph, focus: str(id(graph)))),
    ("28 linking evidence from an ambiguous substitution (first of several matching units)", "DEC",
     attr(fidelity, "linking_evidence", first_linking_match)),
    ("30 a listed engine divergence excused by its trait alone (the SHACL side need not use the operation)", "X",
     attr(fidelity, "_divergence_applies", divergence_by_trait_only)),
    ("31 a nested shape that is also a class keeps its implicit target", "X",
     attr(semantics.ShaclSemantics, "_condition_graph", nested_targets_kept)),
    ("32 canonical keys rewrite literal lexical forms", "X", attr(witnesses.graphs, "canonical",
                                                                 canonical_rewriting_literals)),
    ("29 reference isolation follows values (sh:class naming a shape pulls the whole shape in)", "DEC",
     attr(witnesses.graphs, "isolate", value_following_isolate)),
]


def run(groups, checks, failed, quiet):
    """Each mutation applied in turn: its groups run quietly; it is caught when one of their checks fails (or a group
    raises). The checks and failures it adds are removed: only the verdict is reported."""
    for name, letters, factory in MUTATIONS:
        names = letters.split()
        start, failures = len(checks), len(failed)
        quiet[0] = True
        crashed = False
        try:
            with factory():
                for letter in names:
                    try:
                        groups[letter]()
                    except Exception:  # noqa: BLE001 — a group that cannot run under the mutation caught it
                        crashed = True
        finally:
            quiet[0] = False
        caught = crashed or not all(checks[start:])
        del checks[start:]
        del failed[failures:]
        yield name, names, caught
