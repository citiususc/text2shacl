"""The mutations: each reintroduces one way final artifact selection or integration assembly could degrade an
approved artifact, cross-link two constraints, lose provenance or reroute, and ``test_final_selection_integration`` must catch
it — a check of the named groups fails (or a group cannot run) while it is applied.

    MUTATIONS = [(name, groups, patch_factory),...]   # patch_factory() -> a context manager

Test-side only: production never reads this module. Every patch is undone on exit.
"""

import contextlib
import hashlib
from pathlib import Path
from unittest import mock

from rdflib import RDF, RDFS, BNode, Literal, URIRef
from rdflib.namespace import SH

import text2shacl.composition.integrator as integrator_module
import text2shacl.generation.artifact_lineage as lineage_module
import text2shacl.composition.review_records as review_module
from text2shacl.workflows.full import workflow as system_module

ORIGINAL = {"contributions": review_module.contributions, "approved_ids": review_module.approved_ids,
            "standardize": integrator_module.standardize_apart, "integrate": integrator_module.integrate,
            "undrafted": system_module._undrafted, "strict": review_module._strict, "index": integrator_module._index,
            "effective": integrator_module.effective_artifact, "read_text": Path.read_text}


def attr(target, name, value):
    return lambda: mock.patch.object(target, name, value)


def several(*patches):
    def patch():
        stack = contextlib.ExitStack()
        for factory in patches:
            stack.enter_context(factory())
        return stack
    return patch


def everywhere(name, value):
    """A function replaced in every production module that imported it (integrator, review, system)."""
    return several(*(attr(module, name, value) for module in (integrator_module, review_module, system_module)
                     if hasattr(module, name)))


# -- selection defects -------------------------------------------------------------------------------------------------

def _drafted(state):
    return {d["constraint_id"] for d in state.get("hitl_drafts") or [] if d.get("status") == "DRAFTED"}


def _latest_wins(state, document_owners=None):
    """The latest artifact (a draft, when there is one) is always the contribution."""
    items = ORIGINAL["contributions"](state, document_owners)
    drafts = {d["constraint_id"]: d for d in state.get("hitl_drafts") or [] if d.get("status") == "DRAFTED"}
    for item in items:
        if item["constraint_id"] in drafts:
            draft = drafts[item["constraint_id"]]
            item.update(status="REVIEW_REQUIRED", artifact=draft["artifact"], generation_mode=draft["generation_mode"],
                        root_shape_iri=draft["artifact"]["root_shape_iri"])
    return items


def _approved_without(predicate):
    def approved_ids(state):
        return {cid for cid in ORIGINAL["approved_ids"](state) if not predicate(state, cid)}
    return approved_ids


def _floor_rejects(state, cid):
    """The historical BUG-1 mechanism: the completion floor re-judges an approved artifact after approval."""
    generated = integrator_module.generated_artifacts(state)
    artifact = generated.get(cid)
    return artifact is not None and not review_module.faithfulness_floor(artifact)


def _failed_correction(state, cid):
    return any(c["constraint_id"] == cid and c.get("status") == "FAILED" for c in state.get("constraint_corrections") or [])


def _compiled_with_draft(state, cid):
    generated = integrator_module.generated_artifacts(state)
    return cid in _drafted(state) and (generated.get(cid) or {}).get("generation_mode", "").startswith("COMPILED")


def _incomplete(state, cid):
    return ((state.get("integration_result") or {}).get("status")) == "INCOMPLETE"


def _approval_ignored(state):
    generated = integrator_module.generated_artifacts(state)
    return set(generated) | {c["constraint_id"] for c in state.get("constraint_corrections") or [] if c.get("artifact")}


def _correction_always_approved(state):
    return ORIGINAL["approved_ids"](state) | {c["constraint_id"] for c in state.get("constraint_corrections") or []
                                             if c.get("artifact")}


def _successor_ignored(generated, correction=None):
    return generated


def _sibling_clears(state, document_owners=None):
    items = ORIGINAL["contributions"](state, document_owners)
    if any(i["status"] == "FAILED" for i in items):
        for item in items:
            item.update(status="FAILED", artifact=None)
    return items


def _order_dependent(state, document_owners=None):
    """A draft wins when its constraint's validation record happens to sit at an odd position: selection by list
    order (as a dictionary built from an unordered record list would decide)."""
    items = ORIGINAL["contributions"](state, document_owners)
    position = {r["constraint_id"]: n for n, r in enumerate(state.get("constraint_validations") or [])}
    drafts = {d["constraint_id"]: d for d in state.get("hitl_drafts") or [] if d.get("status") == "DRAFTED"}
    for item in items:
        cid = item["constraint_id"]
        if cid in drafts and position.get(cid, 0) % 2:
            item.update(artifact=drafts[cid]["artifact"], generation_mode=drafts[cid]["generation_mode"])
    return items


def _pointer_to_predecessor(state, document_owners=None):
    """The report points to the pre-correction artifact while the corrected one is delivered."""
    items = ORIGINAL["contributions"](state, document_owners)
    for item in items:
        lineage = (item.get("selection") or {}).get("lineage") or {}
        if lineage.get("corrected_query_sha256") and item.get("selected_version"):
            item["selected_version"]["query_sha256"] = lineage["original_query_sha256"]
            item["selection"]["lineage"]["corrected_query_sha256"] = lineage["original_query_sha256"]
    return items


def _last_wins_strict(items, what):
    return {item["constraint_id"]: item for item in items or []}


def _last_wins_index(items, what):
    return {item["constraint_id"]: item for item in items or []}


def _no_problem(artifact, constraint_id, *, rooted=False):
    return None


def _id_blind_problem(artifact, constraint_id, *, rooted=False):
    if artifact is None:
        return None
    return lineage_module.artifact_problem(artifact, artifact.get("constraint_id"), rooted=rooted)


def _undrafted_ignoring_errors(state):
    return ORIGINAL["undrafted"]({k: v for k, v in state.items() if k != "system_error"})


# -- assembly defects --------------------------------------------------------------------------------------------------

def _standardize_with(term_of=None, triple_of=None):
    """``standardize_apart`` with each term (or triple) rewritten: the blank-node scoping of the original kept unless
    ``term_of`` replaces it."""
    def standardize(artifact, constraint_id):
        scope = f"{constraint_id}\n{artifact['root_shape_iri']}\n"

        def scoped(value):
            if isinstance(value, BNode):
                return BNode("b" + hashlib.sha256((scope + str(value)).encode("utf-8")).hexdigest()[:32])
            return value
        from rdflib import Graph
        graph, source = Graph(), artifact["graph"]
        for triple in source:
            if triple_of is not None:
                triple = triple_of(triple, source)
                if triple is None:
                    continue
            s, p, o = triple
            graph.add(tuple((term_of or (lambda v, role, t, g: scoped(v)))(v, role, triple, source)
                            for v, role in ((s, "s"), (p, "p"), (o, "o"))))
        return graph
    return standardize


def _unscoped(v, role, triple, graph):
    return BNode(str(v)) if isinstance(v, BNode) else v


def _unscoped_when(predicate):
    def term(v, role, triple, graph):
        scope = "x\n"
        if isinstance(v, BNode) and predicate(v, role, triple, graph):
            return BNode(str(v))
        return BNode("b" + hashlib.sha256((scope + str(id(graph)) + str(v)).encode()).hexdigest()[:32]) \
            if isinstance(v, BNode) else v
    return term


def _list_cell(v, role, triple, graph):
    return (v, RDF.first, None) in graph


def _nested_target(v, role, triple, graph):
    return any(graph.subjects(SH.node, v))


def _path_node(v, role, triple, graph):
    return any(graph.subjects(SH.path, v)) or any(graph.subjects(RDF.rest, v)) and not any(graph.subjects(SH["in"], v))


def _merge_same_target(v, role, triple, graph):
    if isinstance(v, URIRef):
        target = graph.value(v, SH.targetClass)
        if target is not None:
            return URIRef(str(target) + "-shape")
    return _scope_default(v, graph)


def _scope_default(v, graph):
    return BNode("b" + hashlib.sha256((str(id(graph)) + str(v)).encode()).hexdigest()[:32]) if isinstance(v, BNode) else v


def _merge_same_path(v, role, triple, graph):
    path = graph.value(v, SH.path) if isinstance(v, (URIRef, BNode)) else None
    if isinstance(path, URIRef):
        return URIRef(str(path) + "-property")
    return _scope_default(v, graph)


def _sparql_whitespace(triple, graph):
    s, p, o = triple
    return (s, p, Literal(" ".join(str(o).split()))) if p == SH.select else triple


def _drop_language(triple, graph):
    s, p, o = triple
    return (s, p, Literal(str(o))) if isinstance(o, Literal) and o.language else triple


def _drop_datatype(triple, graph):
    s, p, o = triple
    return (s, p, Literal(str(o))) if isinstance(o, Literal) and o.datatype is not None and p != SH.select else triple


def _bump_min_count(triple, graph):
    s, p, o = triple
    return (s, p, Literal(int(o) + 1)) if p == SH.minCount else triple


def _drop_sparql_type(triple, graph):
    return None if triple[1] == RDF.type and triple[2] == SH.SPARQLConstraint else triple


def _integrate_then(change):
    def integrate(state):
        result = ORIGINAL["integrate"](state)
        change(state, result)
        return result
    return integrate


def _no_constraint_placeholder(state, result):
    for entry in result["report"]["entries"]:
        if entry["status"] == "NO_CONSTRAINT":
            result["graph"].add((URIRef("http://example.org/shapes/placeholder-" + entry["constraint_id"]), RDF.type,
                                 SH.NodeShape))


def _gap_placeholder_compose(items, scope_of=lambda item: item["constraint_id"]):
    graph = review_module_compose(items, scope_of)
    for item in items:
        if item["status"] == "FAILED":
            graph.add((URIRef("http://example.org/shapes/placeholder-" + item["constraint_id"]), RDF.type, SH.NodeShape))
    return graph


review_module_compose = review_module.compose


def _drop_root(state, result):
    included = [e for e in result["report"]["entries"] if e["included"]]
    if included:
        root = URIRef(included[0]["root_shape_iri"])
        for triple in list(result["graph"].triples((root, None, None))):
            result["graph"].remove(triple)


def _add_iri(state, result):
    for entry in result["report"]["entries"]:
        if entry["included"]:
            result["graph"].add((URIRef(entry["root_shape_iri"]), RDFS.seeAlso, URIRef("http://example.org/lib#Unauthorized")))


def _first_target_only(state, result):
    seen = {}
    for artifact in state.get("core_artifacts") or []:
        root = URIRef(artifact["root_shape_iri"])
        for target in list(result["graph"].objects(root, SH.targetClass)):
            if target in seen:
                result["graph"].remove((root, SH.targetClass, target))
            seen.setdefault(target, root)


def _entries(change):
    def apply(state, result):
        for entry in result["report"]["entries"]:
            change(entry)
    return apply


def _source_plus(suffix):
    def read_text(self, *args, **kwargs):
        text = ORIGINAL["read_text"](self, *args, **kwargs)
        return text + suffix if self.name == "integrator.py" else text
    return read_text


MUTATIONS = [
    ("1 latest artifact always wins", "S", attr(review_module, "contributions", _latest_wins)),
    ("2 HITL draft replaces an approved artifact", "S", attr(review_module, "approved_ids", _approved_without(
        lambda state, cid: cid in _drafted(state)))),
    ("3 failed correction replaces the accepted artifact", "S", attr(review_module, "approved_ids", _approved_without(
        _failed_correction))),
    ("4 approved corrected successor ignored", "S B", several(attr(integrator_module, "effective_artifact", _successor_ignored),
                                                             attr(review_module, "effective_artifact", _successor_ignored))),
    ("5 selection ignores approval", "S", attr(review_module, "approved_ids", _approval_ignored)),
    ("6 selection ignores lineage (a compiled artifact accepted as corrected)", "S",
     attr(integrator_module, "COMPILED_MODES", ())),
    ("7 sibling failure clears an approved sibling", "B", attr(review_module, "contributions", _sibling_clears)),
    ("8 case-level fallback replaces every sibling (incomplete integration => nothing approved)", "B",
     attr(review_module, "approved_ids", _approved_without(_incomplete))),
    ("9 NO_CONSTRAINT produces a placeholder shape", "B", attr(integrator_module, "integrate",
                                                               _integrate_then(_no_constraint_placeholder))),
    ("10 GAP produces a placeholder shape", "B", attr(review_module, "compose", _gap_placeholder_compose)),
    ("11 same-target shapes merged", "D", everywhere("standardize_apart", _standardize_with(_merge_same_target))),
    ("12 same-path property shapes merged", "D", everywhere("standardize_apart", _standardize_with(_merge_same_path))),
    ("13 root collision silently merges triples", "G", several(attr(integrator_module, "_check_collisions", lambda a: None),
                                                              attr(review_module, "owned_iris", lambda a: set()))),
    ("14 blank-node collision cross-links artifacts", "G", everywhere("standardize_apart", _standardize_with(_unscoped))),
    ("15 RDF lists share tails", "G", everywhere("standardize_apart", _standardize_with(_unscoped_when(_list_cell)))),
    ("16 nested shape reference crosses the artifact boundary", "G",
     everywhere("standardize_apart", _standardize_with(_unscoped_when(_nested_target)))),
    ("17 inverse/sequence path blank node crosses the boundary", "G",
     everywhere("standardize_apart", _standardize_with(_unscoped_when(_path_node)))),
    ("18 SPARQL text altered during integration", "G", everywhere("standardize_apart",
                                                                  _standardize_with(triple_of=_sparql_whitespace))),
    ("19 language tag lost", "G O", everywhere("standardize_apart", _standardize_with(triple_of=_drop_language))),
    ("20 datatype literal altered", "G", everywhere("standardize_apart", _standardize_with(triple_of=_drop_datatype))),
    ("21 generation_mode provenance lost", "P B", attr(integrator_module, "integrate", _integrate_then(_entries(
        lambda e: e.update(generation_mode=None))))),
    ("22 corrected flag lost", "P B", attr(integrator_module, "integrate", _integrate_then(_entries(
        lambda e: e.update(corrected=False))))),
    ("23 lineage lost", "S P", attr(integrator_module, "integrate", _integrate_then(_entries(
        lambda e: e["lineage"].update(corrected_query_sha256=None))))),
    ("24 missing selected artifact silently skipped", "S", everywhere("artifact_problem", _no_problem)),
    ("25 wrong constraint artifact accepted", "S", everywhere("artifact_problem", _id_blind_problem)),
    ("26 multiple approved/duplicate records resolved by order", "S",
     several(attr(review_module, "_strict", _last_wins_strict), attr(integrator_module, "_index", _last_wins_index))),
    ("27 dictionary/list order changes the selection", "O", attr(review_module, "contributions", _order_dependent)),
    ("28 artifact order changes the final semantics", "O D", attr(integrator_module, "integrate",
                                                                 _integrate_then(_first_target_only))),
    ("29 integration imports evaluation code", "A", attr(Path, "read_text", _source_plus(
        "\nimport evaluation.metrics.semantic_fidelity\n"))),
    ("30 gold/reference influences selection", "A", attr(Path, "read_text", _source_plus(
        "\n# selection reads the gold reference\n"))),
    ("31 final graph omits a selected root", "F D", attr(integrator_module, "integrate", _integrate_then(_drop_root))),
    ("32 final graph adds an unauthorized domain IRI", "F", attr(integrator_module, "integrate", _integrate_then(_add_iri))),
    ("33 integrated structured artifact no longer matches its IR", "F D", everywhere(
        "standardize_apart", _standardize_with(triple_of=_bump_min_count))),
    ("34 Direct artifact changes structurally", "F", everywhere("standardize_apart",
                                                               _standardize_with(triple_of=_drop_sparql_type))),
    ("35 integration error triggers Direct/recovery", "A S", attr(system_module, "_undrafted", _undrafted_ignoring_errors)),
    ("36 integration inconsistency triggers a HITL draft", "S", attr(system_module, "inconsistency", lambda item: None)),
    ("37 valid compiled artifact downgraded because a later draft exists", "S", attr(review_module, "approved_ids",
                                                                                    _approved_without(_compiled_with_draft))),
    ("38 corrected artifact without approval supersedes its predecessor", "S", attr(review_module, "approved_ids",
                                                                                   _correction_always_approved)),
    ("39 final report points to a non-selected artifact", "S P", attr(review_module, "contributions",
                                                                     _pointer_to_predecessor)),
    ("41 completion floor re-judges an approved artifact (historical BUG-1 / chemrof-73 C12)", "S",
     attr(review_module, "approved_ids", _approved_without(_floor_rejects))),
]


# -- exact artifact identity (approval bound to artifact_digest) -------------------------------------------------------

import text2shacl.generation.validation.validator as validator_module  # noqa: E402

BINDING, DIGEST = lineage_module.approval_binding, lineage_module.artifact_digest


def _binding_everywhere(value):
    return several(*(attr(module, "approval_binding", value) for module in (lineage_module, integrator_module, review_module)))


def _digest_everywhere(value):
    return several(*(attr(module, "artifact_digest", value) for module in (lineage_module, integrator_module, review_module,
                                                                          validator_module) if hasattr(module, "artifact_digest")))


def _digest_without(keep):
    """``artifact_digest`` over the artifact's graph filtered/rewritten by ``keep(triple) -> triple or None``."""
    def digest(artifact):
        from rdflib import Graph
        graph = (artifact or {}).get("graph")
        if not isinstance(graph, Graph):
            return None
        out = Graph()
        for triple in graph:
            kept = keep(triple)
            if kept is not None:
                out.add(kept)
        return lineage_module.graph_digest(out)
    return digest


def _unstable_digest(artifact):
    graph = (artifact or {}).get("graph")
    return hashlib.sha256(graph.serialize(format="nt").encode("utf-8")).hexdigest() if graph is not None else None


def _plain_literals(triple):
    s, p, o = triple
    return (s, p, Literal(str(o))) if isinstance(o, Literal) and p != SH.select else triple


IDENTITY_MUTATIONS = [
    ("43 approval ignores artifact_digest", "I", _binding_everywhere(lambda digest, artifact, corrected=False: None)),
    ("44 approval digest checked only for Direct", "I", _binding_everywhere(
        lambda digest, artifact, corrected=False: BINDING(digest, artifact, corrected=corrected)
        if (artifact or {}).get("generation_mode") == "SYNTHESIZED_FROM_REQUIREMENT" else None)),
    ("45 approval digest checked only for corrected artifacts", "I", _binding_everywhere(
        lambda digest, artifact, corrected=False: BINDING(digest, artifact, corrected=corrected) if corrected else None)),
    ("46 same input/mode treated as sufficient identity (any recorded digest accepted)", "I", _binding_everywhere(
        lambda digest, artifact, corrected=False: None if digest is not None else lineage_module.APPROVAL_NOT_BOUND)),
    ("47 digest computed from an unstable serialization", "I", _digest_everywhere(_unstable_digest)),
    ("48 digest ignores the SPARQL query literal", "I", _digest_everywhere(_digest_without(
        lambda triple: None if triple[1] == SH.select else triple))),
    ("49 digest ignores RDF list contents", "I", _digest_everywhere(_digest_without(
        lambda triple: None if triple[1] == RDF.first else triple))),
    ("50 digest ignores literal language/datatype", "I", _digest_everywhere(_digest_without(_plain_literals))),
    ("51 missing production approval digest accepted silently", "I", _binding_everywhere(
        lambda digest, artifact, corrected=False: None if digest is None else BINDING(digest, artifact, corrected=corrected))),
]
MUTATIONS += IDENTITY_MUTATIONS


def run(groups, checks, quiet):
    """Each mutation applied in turn: its groups run quietly; it is caught when one of their checks fails (or a group
    raises). The checks it adds are removed: only the verdict is reported."""
    for name, letters, factory in MUTATIONS:
        names = letters.split()
        start = len(checks)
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
        yield name, names, caught
