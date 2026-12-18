"""No silent truncation of semantic information (test-only).

Groups ``g*`` each check one part of the contract, over the REAL orchestration (E2E harness, scripted models
that read the real requests they answer) or a production function on a synthetic input. ``STRESS`` holds the synthetic
stress corpus (larger than every deterministic corpus) the census measures. No live model; no gold, no reference SHACL,
no data.
"""

from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import contextlib
import copy
import io
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))

from rdflib import BNode, Graph, Literal, RDF, SH, URIRef  # noqa: E402

from tests.support.expected_pipeline_harness import (  # noqa: E402
    CLASS, E2E, ONTOLOGY, PROPERTY, A, _text, iri, payload_of, step)
from tests.support.expected_pipeline_scenarios import (  # noqa: E402
    AGE, AUTHOR, BOOK, QVC_COUNTS_ALL, critic_cases, critic_review, direct_reply, grounded, min_count,
    qualified_count, single)


def _quiet(build):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return build()


def calls(run, role):
    """The messages of every call ``role``'s scripted model received."""
    model = run.models.get(role)
    return list(getattr(model, "calls", None) or [])


def payloads(run, role):
    return [payload_of(m) for m in calls(run, role)]


def request_texts(run, role):
    return ["\n".join(_text(x) for x in m) for m in calls(run, role)]


def strings(value):
    """Every string inside a JSON-like value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def carries(value, text) -> bool:
    """Whether some string of ``value`` holds ``text`` whole."""
    return any(text in s for s in strings(value))


# -- the long-requirement scenario (decisive content at the very end and around former cut points) -----------------------

DECISIVE = (" and it must not have a deprecatedCode, it must have at least 100 pages, except for DraftBook, its issue "
            "date must be xsd:dateTime and its ISBN must have a valid check digit.")


def filler(chars: int) -> str:
    """Irrelevant qualification of the title (no constraint of its own), ``chars`` long."""
    unit = " (the title being the name printed on the cover of the catalogued edition)"
    return (unit * (chars // len(unit) + 1))[:chars]


def long_title_text(chars: int) -> str:
    return "Every Book must have a title" + filler(chars) + DECISIVE


def long_title_run(chars: int):
    text = long_title_text(chars)
    return single(text, [("Book", CLASS, BOOK), ("title", PROPERTY, iri("title"))], BOOK, min_count("title")).run(), text


def g01_requirement_text(check):
    """raw requirement / constraint / source text reach every model-backed stage whole, whatever
    their length; the decisive suffix (negation, threshold, exception, datatype, Direct-feature wording) survives; the
    same small and large-irrelevant inputs give the same semantics."""
    small, small_text = _quiet(lambda: long_title_run(0))
    for chars in (999, 1000, 1001, 1499, 1500, 1501, 4999, 5000, 5001, 12000):
        run, text = _quiet(lambda: long_title_run(chars))
        decomposer = request_texts(run, "decomposer")
        check(f"G01 {chars}: the Decomposer request holds the whole requirement ({len(text)} chars)",
              decomposer and all(text in t for t in decomposer))
        extractor = payloads(run, "ontology_mention_extractor")
        check(f"G01 {chars}: the mention extractor's scope text is the whole constraint",
              extractor and all(p.get("scope_text") == text for p in extractor))
        linker = payloads(run, "ontology_linker")
        check(f"G01 {chars}: every Linker request carries the whole scope text",
              linker and all((p.get("mention") or {}).get("scope_text") == text for p in linker))
        selector = payloads(run, "ontology_target_selector")
        check(f"G01 {chars}: the Target Selector request carries the whole constraint",
              not selector or all(carries(p, text) for p in selector))
        grounder = payloads(run, "grounder")
        check(f"G01 {chars}: the Grounder's constraint text and source requirement are whole (decisive suffix kept)",
              grounder and all(p["constraint"]["text"] == text and p["constraint"]["source_requirement"] == text
                               and p["constraint"]["text"].endswith(DECISIVE) for p in grounder))
        state_text = run.constraints()[0]["text"] if run.constraints() else ""
        check(f"G01 {chars}: the canonical constraint text in state is whole", state_text == text)
        check(f"G01 {chars}: same semantics as the small input (IR, route, status)",
              run.expression("C1") == small.expression("C1") and run.route("C1") == small.route("C1")
              and run.status == small.status)
    from text2shacl.understanding.grounding.grounding_input import local_semantic_evidence
    constraint = {"constraint_id": "C1", "text": long_title_text(6000), "source_requirement": long_title_text(6000),
                  "logical_operator": None}
    check("G01 the Grounder's local evidence (Direct feature cues) reads the whole text: the 'check digit' wording "
          "at the end is there", any("check digit" in t for t in local_semantic_evidence(constraint)))


# -- many authorized terms; Context truncated; a wide AND ----------------------------------------------------------------

FIELDS = [f"field{n:02d}" for n in range(1, 41)]


def fields_ontology(fields=FIELDS) -> str:
    extra = "".join(f'ex:{f} a owl:DatatypeProperty ; rdfs:label "{f}" ; rdfs:domain ex:Book ; rdfs:range xsd:string .\n'
                    for f in fields)
    return ONTOLOGY + extra


def fields_text(fields=FIELDS) -> str:
    return "Every Book must have " + ", ".join(fields[:-1]) + " and " + fields[-1] + "."


def wide_and(fields=FIELDS):
    return grounded(lambda m: {"kind": "LOGICAL", "operator": "AND", "operands": [
        {"kind": "CARDINALITY", "path": [step(m, f)], "min_count": 1} for f in fields]})


def fields_run(fields=FIELDS):
    text = fields_text(fields)
    terms = [("Book", CLASS, BOOK)] + [(f, PROPERTY, iri(f)) for f in fields]
    return single(text, terms, BOOK, wide_and(fields), ontology=fields_ontology(fields)).run()


FIELDS_RUN = {}


def fields_scenario():
    if "run" not in FIELDS_RUN:
        FIELDS_RUN["run"] = _quiet(fields_run)
    return FIELDS_RUN["run"]


def g02_authorized_terms(check):
    """every authorized term reaches the Grounder (the last one too); An AND of 40 children reaches
    the Planner and the Core compiler whole, and every child is in the final document."""
    run = fields_scenario()
    check("G02 the wide scenario ran without an unexpected call", not run.strict_problems())
    sent = payloads(run, "grounder")
    uris = [{t["uri"] for t in p.get("authorized_terms") or ()} for p in sent]
    wanted = {BOOK} | {iri(f) for f in FIELDS}
    check(f"G02 every Grounder request authorizes all {len(wanted)} linked terms", sent and all(wanted <= u for u in uris))
    check("G02 the LAST authorized term (field40) is in every Grounder request",
          sent and all(iri("field40") in u for u in uris))
    linking = next((r for r in run.state.get("ontology_linking_results") or () if r.get("constraint_id") == "C1"), {})
    check("G02 every Linker decision records exactly the candidates it was offered (candidate_uris), and each "
          "of the 40 field mentions was linked to its own term (the bounded retrieval ranked it first)",
          all(d.get("candidate_uris") for d in linking.get("decisions") or ())
          and {l["uri"] for l in linking.get("links") or () if l.get("outcome") == "linked"} >= {iri(f) for f in FIELDS})
    expression = run.expression("C1") or {}
    check("G02 the grounded AND keeps its 40 children", len(expression.get("operands") or ()) == 40)
    plan = run.plan("C1") or {}
    planned = json.dumps(plan, default=str)
    check("G02 the plan names every one of the 40 properties", all(iri(f) in planned for f in FIELDS))
    graph = run.graph()
    paths = {str(o) for o in graph.objects(None, SH.path)} if graph is not None else set()
    check("G02 the final document has a property shape for each of the 40 properties",
          {iri(f) for f in FIELDS} <= paths)


def g03_context_incomplete(check):
    """A Context truncated by its explicit bound says so to the Grounder (and to every synthesizer that
    reads the context), so its absence of a fact is never read as absence of evidence."""
    from text2shacl.generation.direct_sparql.synthesis import context_payload
    run = fields_scenario()
    context = next((c for c in run.state.get("ontology_contexts") or () if c["constraint_id"] == "C1"), {})
    check(f"G03 the wide scenario's Context is truncated by its bound ({len(context.get('facts') or ())} facts kept, "
          f"{(context.get('truncation') or {}).get('omitted_facts')} omitted)", context.get("truncated") is True)
    sent = payloads(run, "grounder")
    marker = [((p.get("evidence") or {}).get("incomplete") or {}) for p in sent]
    check("G03 the Grounder is told its evidence is incomplete, with the omitted counts",
          sent and all(m.get("omitted_facts") == context["truncation"]["omitted_facts"] for m in marker))
    payload = context_payload(context)
    check("G03 the synthesizers' context payload says it is incomplete",
          (payload.get("incomplete") or {}).get("omitted_facts") == context["truncation"]["omitted_facts"])
    small = _quiet(lambda: long_title_run(0))[0]
    small_context = next(c for c in small.state["ontology_contexts"] if c["constraint_id"] == "C1")
    check("G03 an untruncated Context leaves the Grounder payload unchanged (no marker key)",
          small_context.get("truncated") is False
          and all("incomplete" not in (p.get("evidence") or {}) for p in payloads(small, "grounder"))
          and "incomplete" not in context_payload(small_context))


def _deep_restriction_graph(depth: int) -> Graph:
    """ex:Book rdfs:subClassOf a restriction nested ``depth`` levels (someValuesFrom chains)."""
    g = Graph()
    g.parse(data=ONTOLOGY, format="turtle")
    node = BNode()
    g.add((URIRef(BOOK), URIRef("http://www.w3.org/2000/01/rdf-schema#subClassOf"), node))
    OWL = "http://www.w3.org/2002/07/owl#"
    for n in range(depth):
        g.add((node, RDF.type, URIRef(OWL + "Restriction")))
        g.add((node, URIRef(OWL + "onProperty"), URIRef(iri("author"))))
        inner = BNode() if n < depth - 1 else URIRef(iri("Person"))
        g.add((node, URIRef(OWL + "someValuesFrom"), inner))
        node = inner
    return g


def _anchor_sources(run, cid="C1"):
    from text2shacl.understanding.context.initial_retrieval import source_key
    context = next(c for c in run.state["ontology_contexts"] if c["constraint_id"] == cid)
    return {a["uri"]: [source_key(s) for s in a["sources"]] for a in context["retrieval_anchors"]}


def g04_context_bounds(check):
    """A Context search stopped by its bound is distinguishable from a complete search that found
    nothing: the expansion's stop reason is SEARCH_LIMIT_REACHED, not NO_NEW_EVIDENCE; a fact left out because its
    class expression is deeper than the reader's bound counts as omitted (the Context is truncated)."""
    from text2shacl.runtime.tracing import capture as trace_capture
    request = {"requested_by": "GROUNDING", "question": None, "reason_code": "missing_path_context",
               "additional_anchor_iris": []}

    def after(truncated, new_facts):
        return {"expansions": [{"round": 1, "new_fact_ids": ["C1.F9"] if new_facts else [], "new_entity_iris": [],
                                "no_new_evidence": not new_facts, "truncated": truncated}]}
    limited = trace_capture.decision_expansion("GROUNDING", request, 0, "expanded", after(True, False), True)
    nothing = trace_capture.decision_expansion("GROUNDING", request, 0, "expanded", after(False, False), True)
    check("G04 no new evidence BECAUSE of the bound: stop reason SEARCH_LIMIT_REACHED",
          limited.get("stop_reason") == "SEARCH_LIMIT_REACHED")
    check("G04 no new evidence and nothing omitted: stop reason NO_NEW_EVIDENCE (unchanged)",
          nothing.get("stop_reason") == "NO_NEW_EVIDENCE")
    from text2shacl.understanding.context.initial_retrieval import retrieve_context
    sources = _anchor_sources(_quiet(lambda: long_title_run(0))[0])
    for depth, omitted in ((8, False), (9, False), (10, True), (12, True)):  # 9 levels read (depth 0..8)
        graph = _deep_restriction_graph(depth)
        entities, facts, truncation = retrieve_context(graph, sources, max_hops=2, max_entities=30, max_facts=60)
        kept = any(f["kind"] == "SUBCLASS_OF" and f.get("expression") for f in facts)
        check(f"G04 a restriction nested {depth} deep: {'kept' if not omitted else 'left out and COUNTED as omitted'}",
              (kept and not omitted) or (omitted and not kept and truncation["omitted_facts"] >= 1))
    from text2shacl.understanding.context import initial_retrieval as CR
    run = fields_scenario()
    graph = run.state["ontology_graph"]
    book = {BOOK: _anchor_sources(run)[BOOK]}
    _, every, _ = CR.retrieve_context(graph, book, max_hops=1, max_entities=10 ** 6, max_facts=10 ** 6)
    fields = {iri(f) for f in FIELDS}
    check(f"G04 Book's one-hop neighbourhood in the wide ontology: {len(every)} facts, one per field at least",
          len(every) >= 40 and fields <= {f["subject"] for f in every})
    total = len(every)
    for cap in (total - 1, total, total + 1):  # N-1 / N / N+1
        _, facts, truncation = CR.retrieve_context(graph, book, max_hops=1, max_entities=10 ** 6, max_facts=cap)
        check(f"G04 fact bound {cap} of {total}: {len(facts)} kept + {truncation['omitted_facts']} omitted = every "
              f"candidate; truncated exactly when one is left out",
              len(facts) == min(cap, total) and len(facts) + truncation["omitted_facts"] == total
              and (truncation["omitted_facts"] > 0) == (cap < total))
    _, anchored, truncation = CR.retrieve_context(graph, _anchor_sources(run), max_hops=2, max_entities=30, max_facts=60)
    check(f"G04 41 anchors over a 30-entity bound: no fact fits ({len(anchored)} kept), and the Context says so "
          f"({truncation['omitted_facts']} omitted) — never an empty context that looks complete",
          not anchored and truncation["omitted_facts"] > 0)


# -- the Grounder's consolidated readings -------------------------------------------------------------------------------

class _Fixed:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def invoke(self, messages, *args, **kwargs):
        from langchain_core.messages import AIMessage
        self.calls.append(messages)
        return AIMessage(content=json.dumps(self.reply(messages) if callable(self.reply) else self.reply))


def _grounding_parts(run, cid="C1"):
    from text2shacl.understanding.grounding.grounder import grounding_evidence
    gi = next(r for r in run.state["constraint_grounding_inputs"] if r["constraint"]["constraint_id"] == cid) \
        if run.state["constraint_grounding_inputs"] and "constraint" in run.state["constraint_grounding_inputs"][0] \
        else next(r for r in run.state["constraint_grounding_inputs"] if r.get("constraint_id") == cid)
    context = next(c for c in run.state["ontology_contexts"] if c["constraint_id"] == cid)
    return gi, grounding_evidence(context)


def g05_consolidated_readings(check):
    """Separately settled readings that disagree become ONE ambiguity; more than its four alternatives is an
    explicit invalid reply (format retry, then failure) — never the first four kept silently."""
    from text2shacl.understanding.grounding import grounder as G
    text = "Every Book must have 1, 2, 3, 4, 5, 6, 91, 92, 93, 94, 95 or 96 titles."
    run = _quiet(lambda: single(text, [("Book", CLASS, BOOK), ("titles", PROPERTY, iri("title"))], BOOK,
                                min_count("title")).run())
    gi, evidence = _grounding_parts(run)

    def reply_with(n):
        def build(messages):
            title = A(messages, iri("title"))
            gaps = [{"kind": "AMBIGUOUS_INTERPRETATION", "detail": f"reading {k}", "alternatives": [
                {"summary": "fits", "expression": {"kind": "CARDINALITY", "path": [{"property": title, "inverse": False}],
                                                   "min_count": k}},
                {"summary": "excluded", "expression": {"kind": "CARDINALITY",
                                                       "path": [{"property": title, "inverse": False}],
                                                       "min_count": 90 + k}}]} for k in range(1, n + 1)]
            return {"status": "SEMANTIC_GAP", "gaps": gaps}
        return build
    original = G._Reader.domain_compatible
    G._Reader.domain_compatible = lambda self, e: not (e.get("kind") == "CARDINALITY" and e.get("min_count", 0) >= 90)
    try:
        for n in (3, 4, 5, 6):
            model = _Fixed(reply_with(n))
            execution = G.ground_constraint(gi, model=model, evidence=evidence)
            outcome = execution.outcome or {}
            gaps = outcome.get("gaps") or []
            alternatives = [len(g["alternatives"]) for g in gaps if g["kind"] == "AMBIGUOUS_INTERPRETATION"]
            if n <= 4:
                check(f"G05 {n} disagreeing settled readings -> one ambiguity with all {n} alternatives",
                      alternatives == [n])
            else:
                check(f"G05 {n} disagreeing settled readings -> an explicit invalid reply after the format retry "
                      f"(never {min(n, 4)} kept silently)",
                      execution.outcome is None and (execution.error or {}).get("type") == "invalid_schema"
                      and len(model.calls) == 2)
    finally:
        G._Reader.domain_compatible = original


# -- best-effort completion candidates ----------------------------------------------------------------------------------

def _editor_graph(count):
    g = Graph()
    extra = "".join(f'ex:editorRole{n:02d} a owl:DatatypeProperty ; rdfs:label "editor role {n:02d}" ; '
                    f'rdfs:domain ex:Book ; rdfs:range xsd:string .\n' for n in range(1, count + 1))
    g.parse(data=ONTOLOGY + extra, format="turtle")
    return g


def g06_completion_candidates(check):
    """The best-effort completion offers a bounded, deterministically ranked candidate list; when the bound
    leaves candidates out, the request says how many, and the Assumption records that the choice was made from a
    bounded list (offered / total) — never as if the list were complete."""
    from text2shacl.understanding.linking import decision as L
    result = {"mentions": [{"mention_id": "C1.M2", "text": "editor", "span": {"start": 0, "end": 6},
                            "expected_kind": "PROPERTY"}],
              "decisions": [{"candidate_uris": []}], "links": [], "evidence": []}
    for count in (31, 32, 33, 40):
        graph = _editor_graph(count)
        offered, total = L.completion_candidate_set(result, graph=graph, role="property", mention_id="C1.M2",
                                                    phrase="editor")
        check(f"G06 {count} fitting terms: {min(count, 32)} offered, total {count} recorded",
              len(offered) == min(count, 32) and total == count)
        again, _ = L.completion_candidate_set(result, graph=_editor_graph(count), role="property", mention_id="C1.M2",
                                              phrase="editor")
        check(f"G06 {count}: the offered list is deterministic (same refs, same order)",
              [(c["ref"], c["uri"]) for c in again] == [(c["ref"], c["uri"]) for c in offered])
    seen = []

    class Chooser:
        def invoke(self, messages, *a, **k):
            from langchain_core.messages import AIMessage
            data = json.loads(messages[1]["content"])
            seen.append(data)
            return AIMessage(content=json.dumps({"candidate_ref": data["candidates"][-1]["ref"], "rationale": "last"}))
    search = {}
    with contextlib.suppress(Exception):  # the fixture result has no link to revise: the request is what is checked
        L.best_effort_link(result, scope_text="editor", graph=_editor_graph(40), role="property",
                           mention_id="C1.M2", phrase="editor", model=Chooser(), considered=[], search=search)
    check("G06 the choice request says 8 candidates were left out of 40",
          seen and seen[0].get("candidates_omitted") == 8 and seen[0].get("candidates_total") == 40)
    check("G06 the search record of the choice: offered 32 of 40", search == {"offered": 32, "total": 40})
    seen.clear()
    search = {}
    with contextlib.suppress(Exception):  # the fixture result has no link to revise: the request is what is checked
        L.best_effort_link(result, scope_text="editor", graph=_editor_graph(5), role="property",
                           mention_id="C1.M2", phrase="editor", model=Chooser(), considered=[], search=search)
    check("G06 a complete list: no omission key in the request (unchanged payload)",
          seen and "candidates_omitted" not in seen[0] and search == {"offered": 5, "total": 5})
    import tests.support.assumptions_reviews_checks as assumptions_reviews_checks
    from tests.support.expected_pipeline_corpus import EDITOR_TERMS, EDITOR_TEXT
    # the normal-path best effort offers only terms with evidence of meaning, so the
    # 40 candidates are terms the mention names (label "editor"); "editor role NN" is not named by "editor".
    extra = "".join(f'ex:editorRole{n:02d} a owl:DatatypeProperty ; rdfs:label "editor" ; '
                    f'rdfs:domain ex:Book ; rdfs:range xsd:string .\n' for n in range(1, 41))
    run = E2E(EDITOR_TEXT, ontology=ONTOLOGY + extra).decompose(EDITOR_TEXT).linking("C1", EDITOR_TERMS) \
        .select("C1", BOOK)
    run = _quiet(lambda: assumptions_reviews_checks._best_effort_mapping(run, nominate=()).ground("C1", min_count("editorRole01"), label="reground").run())
    assumption = next((a for a in run.state.get("semantic_assumptions") or () if a["kind"] == "TERM"), {})
    check("G06 E2E: the best-effort term Assumption records its bounded search (offered 32 of 40)",
          (assumption.get("basis") or {}).get("candidate_bound") == {"offered": 32, "total": 40})
    from text2shacl.understanding.grounding.semantic_completion import validate_semantic_assumption
    base = {"assumption_id": "SA:C1:1", "constraint_id": "C1", "gap_id": "G:C1:MISSING_TERM:C1.M2", "kind": "TERM",
            "decision": {"term": {"iri": iri("editorRole01"), "role": "property", "mention_id": "C1.M2"}},
            "source": "MODEL_INFERENCE", "basis": {"origin": "BEST_EFFORT_TERM", "candidate_bound": {"offered": 32,
                                                                                                    "total": 40}}}
    try:
        validate_semantic_assumption(base)
        ok = True
    except ValueError:
        ok = False
    check("G06 an Assumption may record its bounded candidate search (basis.candidate_bound)", ok)


# -- Direct / Critic / Corrector over a long requirement and a long query ------------------------------------------------

LONG_VAR = "author_" + "x" * 900


def long_qvc_query() -> str:
    return re.sub(r"\?a\b", "?" + LONG_VAR, QVC_COUNTS_ALL)


DIRECT_TEXT = ("Every Book must have more than one author whose age is over 18" + filler(3000)
               + ", and its ISBN must have a valid check digit.")


def direct_long_run():
    """Direct QUALIFIED_VALUE_COUNT over a 3000-char-padded requirement, its synthesized query made long (a 900-char
    variable name), critiqued, then corrected."""
    from tests.support.expected_pipeline_scenarios import corrector_reply, CORRECTOR_SEEN, QVC_QUERY
    CORRECTOR_SEEN.clear()
    run = E2E(DIRECT_TEXT).decompose(DIRECT_TEXT)
    run.linking("C1", [("Book", CLASS, BOOK), ("author", PROPERTY, AUTHOR), ("age", PROPERTY, AGE)]).select("C1", BOOK)
    run.ground("C1", qualified_count())
    run.expect("direct_synthesizer", "C1:synthesize", direct_reply(long_qvc_query()), cid="C1")
    run.expect("critic_cases", "C1:cases", critic_cases, cid="C1")
    run.expect("critic_review", "C1:review", critic_review(), cid="C1")
    run.expect("corrector", "C1:correct", corrector_reply(QVC_QUERY), cid="C1")
    return _quiet(run.run)


def g07_direct_critic_corrector(check):
    """the Direct synthesizer receives the whole constraint, target, feature and every allowed
    IRI; the Validator checks the whole query; the Critic and the Corrector receive the whole query, the whole contract
    and every frozen case — nothing clipped, however long."""
    text, query = DIRECT_TEXT, long_qvc_query()
    run = direct_long_run()
    check(f"G07 the long Direct scenario ran without an unexpected call ({run.strict_problems()[:2]})",
          not run.strict_problems())
    direct = payloads(run, "direct_synthesizer")
    check(f"G07 the Direct synthesizer was called ({len(direct)})", len(direct) >= 1)
    check("G07 Direct request: the whole constraint text (its last words included)",
          direct and all(carries(p, text) for p in direct))
    check("G07 Direct request: every allowed IRI (Book, author, age) and the target",
          direct and all(carries(p, BOOK) and carries(p, AUTHOR) and carries(p, AGE) for p in direct))
    check("G07 Direct request: the admitted feature QUALIFIED_VALUE_COUNT",
          direct and all(carries(p, "QUALIFIED_VALUE_COUNT") for p in direct))
    critic = payloads(run, "critic_cases") + payloads(run, "critic_review")
    check("G07 the Critic (it never reads the query; code runs its cases on the artifact) received the whole "
          "requirement text and the admitted contract in every call",
          critic and all(carries(p, text) and p.get("admitted_direct_contract") for p in critic))
    first = next((e.get("outcome") for e in run.state.get("execution_trace") or () if e.get("node") == "criticise"), None)
    check("G07 the Critic's cases ran on the whole long query: its defect is found (first critique REJECTED, as for "
          "the short defective query), then the corrected artifact is approved",
          first == "REJECTED" and (run.critique("C1") or {}).get("status") == "APPROVED")
    corrector = payloads(run, "corrector")
    if corrector:
        data = corrector[0]
        cases = (data.get("regression_cases") or data.get("frozen_cases") or [])
        check("G07 the Corrector received the whole current query", data.get("current_query") == query)
        check("G07 the Corrector received every frozen Critic case (7) and every issue code",
              len(cases) >= 7 and all(isinstance(c, str) for c in data.get("issue_codes") or []))
    else:
        check("G07 the Corrector was called (the long query's case results drive a correction)", False)


# -- the final document with more constraints than any collection bound ---------------------------------------------------

def g08_final_document(check):
    """33 selected constraints (more than any ordinary collection bound: 5, 8, 20, 32) are all in the
    integrated graph, the serialized document and its final validation."""
    count = 33
    texts = [f"Every Book must have {f}." for f in FIELDS[:count]] + ["Every Book is strictly closed."]
    run = E2E(" ".join(texts), ontology=fields_ontology()).decompose(*texts)
    for n, f in enumerate(FIELDS[:count], 1):
        run.linking(f"C{n}", [("Book", CLASS, BOOK), (f, PROPERTY, iri(f))]).select(f"C{n}", BOOK)
        run.ground(f"C{n}", min_count(f), key=lambda d, c=f"C{n}": (d.get("constraint") or {}).get("constraint_id") == c)
    closed = f"C{count + 1}"
    run.linking(closed, [("Book", CLASS, BOOK)]).select(closed, BOOK)
    from tests.support.expected_pipeline_corpus import _closed_reply
    run.ground(closed, lambda m, d: _closed_reply(m),
               key=lambda d: (d.get("constraint") or {}).get("constraint_id") == closed)
    run = _quiet(run.run)
    sh_closed = (run.expression(closed) or {})
    check(f'G08 CLOSED: the grounded CLOSED declares all {count} requirement properties',
          len(sh_closed.get("declared_properties") or ()) == count)
    contribution = Graph()
    for t in (_artifact_graph(run, closed) or ()):
        contribution.add(t)
    declared = {str(o) for o in contribution.objects(None, SH.path)}
    check(f'G08 CLOSED: the compiled closed shape declares a property shape for each of the {count} properties',
          {iri(f) for f in FIELDS[:count]} <= declared)
    check(f"G08 {count} constraints ran without an unexpected call", not run.strict_problems())
    graph = run.graph()
    paths = {str(o) for o in graph.objects(None, SH.path)} if graph is not None else set()
    check(f"G08 all {count} contributions are in the integrated graph", {iri(f) for f in FIELDS[:count]} <= paths)
    final = (run.state.get("final_document_validation") or {})
    check("G08 the final document validation passed over the whole document", final.get("status") == "VALID")
    turtle = getattr(run.result, "shape", None) or ""
    reparsed = Graph()
    if turtle:
        reparsed.parse(data=turtle, format="turtle")
    check(f"G08 the serialized document holds all {count} property paths",
          {iri(f) for f in FIELDS[:count]} <= {str(o) for o in reparsed.objects(None, SH.path)})


def _artifact_graph(run, cid):
    for key in ("core_artifacts", "sparql_artifacts"):
        for record in run.state.get(key) or ():
            if record.get("constraint_id") == cid and record.get("graph") is not None:
                return record["graph"]
    return None


# -- Reviews: anchors, fragments, the call limit -------------------------------------------------------------------------

def anchors_fixture(uses):
    """A TERM_MAPPING Review of ex:author over the wide scenario's real artifact, rewritten so that ``uses`` of its 40
    property shapes have the path ex:author (the item made consistent with that graph: artifact and selected digest),
    anchored by the production AnchorResolver."""
    from text2shacl.generation.artifact_lineage import artifact_digest
    from text2shacl.review.anchors import resolve_anchors
    from tests.support.review_presentation_checks import composition, fixture_review
    run = fields_scenario()
    items, graphs, prefixes = composition(run)
    item = next(i for i in items if i["constraint_id"] == "C1")
    graph = Graph()
    for t in graphs["C1"]:
        graph.add(t)
    rewritten = {URIRef(iri(f)) for f in FIELDS[:uses]}
    for s_, p_, o_ in list(graph.triples((None, SH.path, None))):
        if o_ in rewritten:
            graph.remove((s_, p_, o_))
            graph.add((s_, p_, URIRef(AUTHOR)))
    item = {**item, "artifact": {**item["artifact"], "graph": graph}}
    item["selection"] = {**(item.get("selection") or {}), "artifact_digest": artifact_digest(item["artifact"])}
    candidate = {"constraint_id": "C1", "kind": "TERM_MAPPING",
                 "params": {"selected_term": {"iri": AUTHOR, "label": "author"}, "role": "property",
                            "selection_basis": "BEST_EFFORT", "source": "MODEL_INFERENCE",
                            "mention": {"mention_id": "C1.M2", "text": "field01"}, "alternatives": []}}
    anchors, total = resolve_anchors(candidate, item, graph, prefixes=prefixes)
    return fixture_review(candidate, anchors, total, item), item, graph, prefixes


def g09_anchors(check):
    """MAX_ANCHORS (8) bounds the anchors a Review carries and the fragments offered; admission reads
    only whether there is one (never the bounded list); every kept anchor is a place of the Review's own decision (any
    subset exposes the issue), in a deterministic structural order; the total and the omission are explicit, also in
    the ReviewAgent request."""
    from text2shacl.review.anchors import MAX_ANCHORS
    from tests.support.review_presentation_checks import service_present
    for uses in (7, 8, 9, 12):
        review, item, graph, prefixes = anchors_fixture(uses)
        anchors, total = review["anchors"], review["anchors_total"]
        check(f"G09 {uses} uses of the mapped term: {min(uses, MAX_ANCHORS)} anchors kept, anchors_total {total}",
              total == uses and len(anchors) == min(uses, MAX_ANCHORS))
        check(f"G09 {uses}: every kept anchor is a property shape whose path is the Review's own term",
              all(a["kind"] in ("SHAPE", "TRIPLE") and graph.value(_node(graph, a), SH.path) == URIRef(AUTHOR)
                  for a in anchors))
        again = anchors_fixture(uses)[0]["anchors"]
        shapes = [a["shape"].get("iri") or a["shape"].get("path") for a in anchors]
        order = {str(s_): n for n, s_ in enumerate(_shape_order(graph))}
        check(f"G09 {uses}: kept anchors in canonical structural order (the artifact's shape order; the same when "
              f"computed again)", [a["anchor_id"] for a in again] == [a["anchor_id"] for a in anchors]
              and [order.get(str(x), -1) for x in shapes] == sorted(order.get(str(x), -1) for x in shapes))
        record, model, _ = service_present(review, item, graph, prefixes)
        request = model.requests[0] if model.requests else {}
        omitted = total - len(anchors)
        check(f"G09 {uses}: the ReviewAgent request offers {len(anchors)} fragments and says {omitted} more exist",
              len(request.get("fragments") or ()) == len(anchors)
              and (request.get("fragments_omitted") == omitted if omitted else "fragments_omitted" not in request))


def _shape_order(graph):
    """The property shapes of the artifact in the AnchorResolver's structural order (by IRI, as it orders them)."""
    return [s_ for s_ in sorted({str(x) for x in graph.subjects(SH.path, None)})]


def _node(graph, anchor):
    shape = anchor.get("shape") or {}
    if shape.get("iri"):
        return URIRef(shape["iri"])
    path = shape.get("path")
    return next((s for s, o in graph.subject_objects(SH.path) if f"<{o}>" == path), None)


def _huge_in_fixture(values=300):
    """A Review whose anchored property shape carries an sh:in list of ``values`` literals (its Turtle > 1500 chars)."""
    titles = [f"T{n:03d} of the catalogue" for n in range(values)]
    texts = "Every Book must have a title that is one of " + ", ".join(f"'{t}'" for t in titles) + "."
    run = E2E(texts).decompose(texts)
    run.linking("C1", [("Book", CLASS, BOOK), ("title", PROPERTY, iri("title"))]).select("C1", BOOK)
    run.ground("C1", grounded(lambda m: {"kind": "VALUE_IN", "path": [step(m, "title")], "values": [
        {"text": f"'{t}'", "datatype": "STRING"} for t in titles]}))
    return _quiet(run.run)


def huge_in_anchors(run):
    """The production AnchorResolver's anchors of a TERM_MAPPING candidate for ex:title over the 300-value artifact."""
    from text2shacl.review.anchors import resolve_anchors
    from tests.support.review_presentation_checks import composition
    items, graphs, prefixes = composition(run)
    item = next(i for i in items if i["constraint_id"] == "C1")
    candidate = {"constraint_id": "C1", "kind": "TERM_MAPPING",
                 "params": {"selected_term": {"iri": iri("title"), "label": "title"}, "role": "property",
                            "selection_basis": "BEST_EFFORT", "source": "MODEL_INFERENCE",
                            "mention": {"mention_id": "C1.M2", "text": "title"}, "alternatives": []}}
    anchors, total = resolve_anchors(candidate, item, graphs["C1"], prefixes=prefixes)
    return anchors, total, candidate, item, (graphs, prefixes)


def g10_fragments(check):
    """a fragment longer than MAX_FRAGMENT is cut only at a safe boundary (never inside a
    statement, literal or token), followed by an omission line, marked truncated with its sizes; the ReviewAgent request
    says so; every prefix the shown text uses is declared; the full artifact and every digest are unchanged."""
    from text2shacl.review.anchors import MAX_FRAGMENT
    from text2shacl.text.bounds import bounded_fragment
    run = _huge_in_fixture()
    check("G10 the 300-value VALUE_IN ran without an unexpected call", not run.strict_problems())
    graph = run.graph()
    members = []
    if graph is not None:
        head = next(graph.objects(None, SH["in"]), None)
        while head is not None and head != RDF.nil:
            members.append(next(graph.objects(head, RDF.first)))
            head = next(graph.objects(head, RDF.rest), None)
    check(f'G10 the compiled sh:in list holds all 300 values ({len(members)})', len(members) == 300)
    from tests.support.review_presentation_checks import fixture_review
    anchors, total, candidate, item, (graphs, prefixes) = huge_in_anchors(run)
    long_anchor = [a for a in anchors if (a.get("fragment") or {}).get("truncated")]
    check("G10 an anchor's Turtle fragment over MAX_FRAGMENT is marked truncated", bool(long_anchor))
    for anchor in long_anchor:
        fragment = anchor["fragment"]
        shown = fragment["turtle"]
        meta = fragment.get("truncation") or {}
        check("G10 the shown fragment fits MAX_FRAGMENT and ends with an explicit omission line",
              len(shown) <= MAX_FRAGMENT and shown.splitlines()[-1].startswith("# [fragment truncated"))
        body = "\n".join(shown.splitlines()[:-1])
        check("G10 the shown part is whole lines of the full view, ending at a complete statement or nothing",
              meta.get("boundary") in ("STATEMENT", "NONE") and (not body or body.rstrip().endswith(".")))
        check("G10 no literal is cut: every quote in the shown part is balanced",
              all(line.count('"') % 2 == 0 for line in body.splitlines()))
        check("G10 the truncation metadata gives original and displayed sizes",
              meta.get("original_chars", 0) > MAX_FRAGMENT and meta.get("displayed_chars") == len(shown))
    sample = "\n".join(f'ex:s{n} ex:p "value {n} with a long text to fill the line ......" .' for n in range(80))
    for limit in (len(sample) - 1, len(sample), len(sample) + 1):
        out = bounded_fragment(sample, limit)
        check(f"G10 boundary {limit} vs {len(sample)}: truncated exactly when longer",
              out["truncated"] == (len(sample) > limit) and len(out["text"]) <= max(limit, len(sample) if
                                                                                    not out["truncated"] else limit))
    one_line = 'ex:s ex:p "' + "z" * 3000 + '" .'
    out = bounded_fragment(one_line, MAX_FRAGMENT)
    check("G10 a single statement longer than the bound shows nothing of it (boundary NONE), only the omission line",
          out["truncated"] and out["truncation"]["boundary"] == "NONE" and out["text"].startswith("# [fragment"))
    sparql = "SELECT $this WHERE {\n" + "".join(f"  $this <{iri('title')}> ?v{n} .\n" for n in range(80)) + \
        "  FILTER NOT EXISTS { $this <" + iri("isbn") + "> ?x }\n}"
    out = bounded_fragment(sparql, MAX_FRAGMENT, syntax="SPARQL")
    check("G10 a long SPARQL view is cut at a whole line, never mid-line, with the omission line",
          out["truncated"] and all(line in sparql.split("\n") for line in out["text"].split("\n")[:-1]))
    unicode_text = "\n".join(f'ex:s{n} ex:p "naïve façade — ünïcödé {n}" .' for n in range(120))
    out = bounded_fragment(unicode_text, MAX_FRAGMENT)
    check("G10 Unicode content is cut only between whole lines (every shown line is an original line)",
          all(line in unicode_text.split("\n") for line in out["text"].split("\n")[:-1]))
    review = fixture_review(candidate, anchors, total, item)
    from tests.support.review_presentation_checks import service_present
    record, model, _ = service_present(review, item, graphs["C1"], prefixes)
    requests = model.requests
    shown = [f for r in requests for f in r.get("fragments") or ()]
    check("G10 the ReviewAgent request marks a truncated fragment as truncated",
          any(f.get("truncated") is True for f in shown) and all(
              f.get("truncated") is True for f in shown if "# [fragment truncated" in f["text"]))
    declared = set((requests[0].get("prefixes") or {}).keys()) if requests else set()
    used = {m.group(1) for f in shown for m in re.finditer(r"(?<![\w<#])([A-Za-z][\w-]*):[A-Za-z_]", f["text"])
            if not f["text"].startswith("#")}
    used |= {str(f.get("shape") or "").split(":", 1)[0] for f in shown if f.get("shape") and ":" in str(f["shape"])
             and not str(f["shape"]).startswith("<")}
    check(f'G10 every prefix the shown fragments and their shape names use is declared ({sorted(used)})',
          requests and used <= declared | {"http", "https", "urn"})
    from text2shacl.generation.artifact_lineage import artifact_digest
    check("G10 the artifact digest is the selected one (presentation bounds never touch it)",
          artifact_digest(item["artifact"]) == (item.get("selection") or {}).get("artifact_digest"))


def g11_sparql_token_line(check):
    """A SPARQL token anchor on a very long physical line shows the window around the token (the token whole),
    marked, never the first 300 characters of a line that may not even hold it."""
    from text2shacl.text.bounds import line_window
    line = "  FILTER(" + " && ".join(f"?v{n} != {n}" for n in range(200)) + " && ?age > 18)"
    token = "18"
    start = line.rindex(token)
    out = line_window(line, start, start + len(token), 300)
    check("G11 the window holds the token and fits the bound, marked truncated",
          out["truncated"] and token in out["text"] and len(out["text"]) <= 300 and out["text"].startswith("…"))
    short = line_window("$this <x> ?y .", 6, 9, 300)
    check("G11 a short line is shown whole, not truncated", short == {"text": "$this <x> ?y .", "truncated": False})


def g12_call_limit(check):
    """More admitted Reviews than MAX_REVIEW_AGENT_CALLS: every Review stays, the first 20 are presented, the
    21st is explicitly CALL_LIMIT, the Reviews' semantic fields are unchanged."""
    from text2shacl.review import presentation as RP
    from tests.support.review_presentation_checks import nested_fixture, scripted_agent
    review, item, graph, prefixes, _ = nested_fixture()
    reviews = [{**copy.deepcopy(review), "review_id": f"RV:C4:{n}"} for n in range(1, 22)]
    agent, model = scripted_agent()
    records = RP.present_reviews(reviews, [item], {"C4": graph}, agent.present, state={"constraints": []},
                                 prefixes=prefixes)
    statuses = [r["status"] for r in records]
    check("G12 21 Reviews -> 21 presentation records, one per Review, in order",
          [r["review_id"] for r in records] == [r["review_id"] for r in reviews])
    check("G12 the first 20 PRESENTED, the 21st UNAVAILABLE with CALL_LIMIT",
          statuses[:20] == ["PRESENTED"] * 20 and statuses[20] == "UNAVAILABLE"
          and records[20]["failure_reason"] == "CALL_LIMIT")
    applied = [RP.apply_presentation(r, p) for r, p in zip(reviews, records)]
    check("G12 the 21 Reviews keep their semantic fields (count and identity unchanged)",
          [RP.semantic_fields(a) for a in applied] == [RP.semantic_fields(r) for r in reviews])
    check(f"G12 exactly 20 Reviews were sent to the model ({len(model.first_requests())} first requests)",
          len(model.first_requests()) == 20)


def g13_comment_and_output(check):
    """an overlong comment is rejected and retried, never shortened; a cut-off JSON reply is
    invalid (TRUNCATED), retried once, then a failure — never accepted in part."""
    from text2shacl.inference.calls.output import decode_model_json
    from tests.support.review_presentation_checks import nested_fixture, service_present
    review, item, graph, prefixes, _ = nested_fixture()

    def long_comment(request, attempt):
        return {"review_id": request["review_id"], "fragment_ids": [request["fragments"][0]["fragment_id"]],
                "comment": "Please confirm this mapping. " + "x" * 300}
    record, model, _ = service_present(review, item, graph, prefixes, long_comment, long_comment)
    check("G13 an overlong comment twice: VALIDATION_FAILED after one retry, no comment kept (never shortened)",
          record["status"] == "UNAVAILABLE" and record["failure_reason"] == "VALIDATION_FAILED"
          and len(model.calls) == 2 and not record.get("comment"))
    value, error = decode_model_json('{"status": "GROUNDED", "expression": {"kind": "CARDINALITY", "min_count": 1')
    check("G13 a cut-off JSON reply is rejected as TRUNCATED", value is None and error["cause"] == "TRUNCATED")
    value, error = decode_model_json('```json\n{"a": [1, 2')
    check("G13 a cut-off fenced reply is rejected", value is None and error is not None)
    from text2shacl.inference.agent_io import ask_json
    from langchain_core.messages import AIMessage
    from langchain_core.prompts import ChatPromptTemplate

    class Cut:
        def __init__(self):
            self.n = 0

        def invoke(self, messages):
            self.n += 1
            return AIMessage(content='{"value": [1, 2, 3', response_metadata={"finish_reason": "length"})
    cut = Cut()
    retry = ChatPromptTemplate.from_messages([("human", "{problem}")])
    value, error = ask_json(cut, [("human", "x")], lambda c: __import__("text2shacl.inference.calls.output", fromlist=["x"])
                            .decode_model_json(c), retry, "t")
    check("G13 ask_json: a reply cut at the output limit twice -> malformed_json error naming the cut, no value",
          value is None and error["type"] == "malformed_json" and "cut off" in error["message"] and cut.n == 2)


# -- marked presentation bounds -----------------------------------------------------------------------------------------

def g14_marked_prose(check):
    """prose shown in place of something longer is visibly cut (ellipsis or "(+N more)"); codes and
    structured fields are never cut."""
    from text2shacl.composition.review_records import review_reason, _review_reasons
    reason = review_reason("VALIDATOR", "semantic_behavior_mismatch", "d" * 400)
    check("G14 a review reason's long detail ends with an ellipsis, within its bound; its code intact",
          reason["detail"].endswith("…") and len(reason["detail"]) <= 300 and reason["code"] == "semantic_behavior_mismatch")
    validation = {"status": "INVALID", "checks": [{"layer": "L", "code": f"check_{n}", "status": "FAIL", "detail": "x"}
                                                  for n in range(7)]}
    reasons = _review_reasons({}, validation, None, None)
    check("G14 seven failing validator checks -> seven review reasons (none silently dropped)",
          [r["code"] for r in reasons if r["stage"] == "VALIDATOR"] == [f"check_{n}" for n in range(7)])
    from text2shacl.shacl.profiles import fragment, with_profile_report, MAX_FRAGMENT_TRIPLES
    g = Graph()
    focus = URIRef("urn:x:focus")
    for n in range(MAX_FRAGMENT_TRIPLES + 5):
        g.add((focus, URIRef(f"urn:x:p{n:02d}"), Literal(n)))
    lines = fragment(g, focus)
    check(f"G14 a profile violation fragment over {MAX_FRAGMENT_TRIPLES} triples ends with an omission comment",
          len(lines) == MAX_FRAGMENT_TRIPLES + 1 and lines[-1].startswith("# ") and "5 more" in lines[-1])
    small = Graph()
    for n in range(MAX_FRAGMENT_TRIPLES):
        small.add((focus, URIRef(f"urn:x:p{n:02d}"), Literal(n)))
    check("G14 a fragment of exactly the bound is complete, unmarked", len(fragment(small, focus)) == MAX_FRAGMENT_TRIPLES
          and not fragment(small, focus)[-1].startswith("#"))
    violations = [{"profile_id": "P", "focus_node": f"urn:f{n}", "component": "C", "message": "m", "severity": "Violation"}
                  for n in range(7)]
    report = {"scope": "ARTIFACT", "status": "FAIL", "profile_ids": ["P"], "violations": violations, "warnings": []}
    out = with_profile_report({"status": "VALID", "checks": [], "issues": []}, report)
    detail = out["checks"][-1]["detail"]
    check("G14 seven profile violations: the summary detail says (+2 more)", detail.endswith("(+2 more)"))
    import text2shacl.runtime.human_interaction as H
    long_text = "a very long class mention " * 40
    label = H.target_choice_label(long_text, iri("Book")) if hasattr(H, "target_choice_label") else ""
    check("G14 a long target option label keeps the whole IRI and marks the cut text",
          label.endswith(f"({iri('Book')})") and "…" in label and len(label) <= 500)
    from text2shacl.understanding.linking.agent import LinkerRevisionContext
    ctx = LinkerRevisionContext("linked", iri("title"), None, "property", "objection " * 80)
    check("G14 a LinkRevision objection over 500 chars is marked cut (ellipsis), within 500",
          ctx.detail.endswith("…") and len(ctx.detail) <= 500)
    from text2shacl.text.bounds import bounded_join, clip_prose
    check("G14 clip_prose: N-1 / N / N+1", clip_prose("a" * 9, 10) == "a" * 9 and clip_prose("a" * 10, 10) == "a" * 10
          and clip_prose("a" * 11, 10) == "a" * 9 + "…")
    check("G14 bounded_join: N-1 / N / N+1", bounded_join("abcd", 5) == "a, b, c, d" and bounded_join("abcde", 5) ==
          "a, b, c, d, e" and bounded_join("abcdef", 5) == "a, b, c, d, e (+1 more)")


def g15_review_admission_complete(check):
    """Review admission never drops a source or a candidate because of a count or size cap: a
    candidate with more than eight sources is valid and keeps them all."""
    from text2shacl.review.semantic_reviews import issue_key, validate_review_candidate
    sources = [{"type": "assumption", "ref": "SA:C1:1"}] + [{"type": "review_reason", "ref": f"VALIDATOR/c{n}"}
                                                               for n in range(11)]
    params = {"selected_term": {"iri": iri("title"), "label": "title"}, "role": "property",
              "selection_basis": "BEST_EFFORT", "source": "MODEL_INFERENCE"}
    candidate = {"candidate_id": "RC:C1:1", "constraint_id": "C1", "kind": "TERM_MAPPING", "params": params,
                 "comment": None, "sources": sources, "issue_key": issue_key("C1", "TERM_MAPPING", params, sources)}
    try:
        kept = validate_review_candidate(candidate, constraint_text="Every Book must have a title.",
                                         known_terms={iri("title")})
        ok = len(kept["sources"]) == 12
    except ValueError:
        ok = False
    check("G15 a Review candidate with 12 sources is valid and keeps all 12", ok)


def g16_decomposer_limits(check):
    """Sentences beyond the Decomposer's classification bound are recorded unresolved WITH the reason
    (CLASSIFICATION_LIMIT) — distinguishable from one whose classification failed."""
    from text2shacl.understanding import requirement_decomposer as D
    from text2shacl.workflows import GenerationRequest
    requirement = "Every Book must have a title. The cover is blue. The spine is red. The back is green."

    class Model:
        def __init__(self):
            self.n = 0

        def invoke(self, messages, *a, **k):
            from langchain_core.messages import AIMessage
            self.n += 1
            if self.n == 1:
                return AIMessage(content=json.dumps({"constraints": [{"text": "Every Book must have a title.",
                                                                       "logical_operator": None}], "exclusions": []}))
            return AIMessage(content="not json")
    original = D.MAX_UNCOVERED_CLASSIFICATIONS
    D.MAX_UNCOVERED_CLASSIFICATIONS = 1
    try:
        agent = D.RequirementDecomposerAgent(Model())
        out = _quiet(lambda: agent({"request": GenerationRequest(constraint=requirement, ontology=ONTOLOGY)}))
    finally:
        D.MAX_UNCOVERED_CLASSIFICATIONS = original
    unresolved = out.get("unresolved_candidates") or []
    check(f"G16 three uncovered sentences, bound 1: all three recorded unresolved ({len(unresolved)})",
          len(unresolved) == 3)
    check("G16 the first (classification failed) has no limit reason; the two beyond the bound say CLASSIFICATION_LIMIT",
          len(unresolved) == 3 and "reason" not in unresolved[0]
          and [u.get("reason") for u in unresolved[1:]] == ["CLASSIFICATION_LIMIT"] * 2)


def g17_case_limit(check):
    """The semantic oracle's case bound (MAX_CASES) never silently narrows verification. When the bound binds,
    the generation order varies every operand once before varying any twice; the case set records that the bound was
    reached (``bounds``: non-blocking) when every operand is still exercised; and a ``case_limit`` limitation (blocking
    COMPILED_removed repair) when some operand is left with no case varying it."""
    from text2shacl.semantic_ir import semantics as V
    run = fields_scenario()
    operands = (run.expression("C1") or {}).get("operands") or []
    target = ((run.plan("C1") or {}).get("plan") or {}).get("target")
    extra = [_renamed(operands[0], iri(f"extra{n:02d}")) for n in range(10)]
    for width in (10, 23, 24, 40, 47, 48, 50):
        chosen = (operands + extra)[:width]
        props = [URIRef(o["path"]["steps"][0]["property_iri"]) for o in chosen]
        expression = {**run.expression("C1"), "operands": chosen}
        try:
            built = V.generate_semantic_cases({**run.grounding("C1")["semantic_constraint"], "expression": expression},
                                              target)
        except Exception as exc:  # noqa: BLE001 - an IR shape this fixture got wrong is reported, not hidden
            check(f"G17 width {width}: cases generated ({type(exc).__name__}: {exc})", False)
            continue
        codes = [l["code"] for l in built["limitations"]]
        bounds = built.get("bounds") or []
        alone = {n for n in range(width) for c in built["cases"] if _missing(c, props) == {props[n]}}
        capped = width + 1 > V.MAX_CASES or len(built["cases"]) >= V.MAX_CASES
        every = len(alone) == width
        check(f"G17 width {width}: {len(built['cases'])} cases, {len(alone)} operands violated alone; the bound is "
              f"recorded (bounds {bool(bounds)} / case_limit {'case_limit' in codes}) exactly when it binds ({capped})",
              (bool(bounds) or "case_limit" in codes) == capped and not (bounds and "case_limit" in codes))
        check(f"G17 width {width}: case_limit (blocking) exactly when some operand is never varied ({codes})",
              ("case_limit" in codes) == (not every))
        if width <= V.MAX_CASES - 1:
            check(f"G17 width {width}: every operand is violated alone by some case", every)


def _renamed(operand, prop):
    out = copy.deepcopy(operand)
    out["path"]["steps"][0]["property_iri"] = prop
    return out


def _missing(case, props) -> set:
    graph = case["data_graph"]
    return {p for p in props if (case["focus_node"], p, None) not in graph}


def g18_static_guard(check):
    """every bounding construct of production is classified in the allowlist (no UNKNOWN, no UNSAFE);
    a new unclassified slice is detected; an allowlisted construct that disappears is detected too."""
    import tests.support.truncation_audit as audit
    found = audit.scan()
    try:
        entries = audit.load_allowlist()
    except FileNotFoundError:
        check("G18 the allowlist exists", False)
        return
    check(f"G18 the allowlist is well-formed ({len(entries)} entries)", not audit.allowlist_problems(entries))
    unclassified, stale = audit.guard(found, entries)
    check(f"G18 every production bounding construct is classified ({len(found)} found; unclassified: "
          f"{unclassified[:3]})", not unclassified)
    check(f"G18 no allowlisted construct is stale ({stale[:3]})", not stale)
    injected = found + [{"kind": "SLICE", "module": "text2shacl.understanding.grounding.semantic_completion", "function": "validate_semantic_gap",
                         "code": "value['phrase'][:1000]", "line": 1}]
    new, _ = audit.guard(injected, entries)
    check("G18 an injected silent truncation (phrase[:1000]) is reported as unclassified", len(new) == 1)
    import tempfile
    import pathlib
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp) / "text2shacl"
        root.mkdir()
        (root / "x.py").write_text("def f(text):\n    return text[:1000]\n\n"
                                   "def g(items):\n    out = []\n    for i in items:\n"
                                   "        if len(out) >= MAX_ITEMS:\n            break\n        out.append(i)\n",
                                   encoding="utf-8")
        scanned = audit.scan(root)
    check("G18 the scanner finds a raw text[:1000] and a first-N break loop in new code",
          {e["kind"] for e in scanned} == {"SLICE", "BREAK"})
    for module in ("text2shacl.text.bounds",):
        check(f"G18 {module} imports nothing from evaluation or tests",
              "evaluation" not in open(os.path.join(str(TEST_ROOT), "src", *module.split(".")) + ".py",
                                       encoding="utf-8").read().split('"""', 2)[-1])


def g19_long_gap_phrase(check):
    """a long constraint is not a reason for a model-blamed failure: an ambiguity over a constraint longer than
    the record text bound is a valid gap (its phrase is the constraint, whole)."""
    from text2shacl.understanding.grounding.semantic_completion import gap_id, validate_semantic_gap
    text = long_title_text(1500)
    gap = {"gap_id": None, "constraint_id": "C1", "kind": "AMBIGUOUS_INTERPRETATION", "mention_id": None,
           "phrase": text, "role": None, "nominated": [], "parameter": None, "proposed_value": None,
           "alternatives": [{"alternative_id": "I1", "summary": "a", "expression": {"kind": "CARDINALITY"}},
                            {"alternative_id": "I2", "summary": "b", "expression": {"kind": "CARDINALITY", "x": 1}}],
           "detail": None}
    gap["gap_id"] = gap_id("C1", "AMBIGUOUS_INTERPRETATION", phrase=text,
                           expressions=[a["expression"] for a in gap["alternatives"]])
    try:
        validate_semantic_gap(gap, constraint_text=text)
        ok = True
    except ValueError as exc:
        ok = str(exc)
    check(f"G19 an ambiguity over a {len(text)}-char constraint is a valid gap, its phrase whole ({ok})", ok is True)
    try:
        validate_semantic_gap({**gap, "phrase": text + " extra"}, constraint_text=text)
        refused = False
    except ValueError:
        refused = True
    check("G19 a phrase NOT written in the constraint is still refused", refused)


LINKS = [f"link{n:02d}" for n in range(1, 9)]
CLASSES = [("Book", BOOK), ("Novel", iri("Novel")), ("Person", iri("Person")), ("Loan", iri("Loan")),
           ("Library", iri("Library")), ("Magazine", iri("Magazine"))]


def g20_targets_and_paths(check):
    """every target candidate reaches the Target Selector; a sequence path of eight steps reaches the
    Core compiler and the SPARQL compiler whole (every step, in order)."""
    text = "Every " + ", ".join(c for c, _ in CLASSES[:-1]) + " or " + CLASSES[-1][0] + " must have a title."
    run = E2E(text).decompose(text)
    run.linking("C1", [(c, CLASS, u) for c, u in CLASSES] + [("title", PROPERTY, iri("title"))])
    from tests.support.expected_pipeline_harness import select_uri
    run.expect("ontology_target_selector", "C1:target", select_uri(BOOK), cid="C1")
    run.ground("C1", min_count("title"))
    run = _quiet(run.run)
    offered = [{c.get("uri") for c in p.get("target_candidates") or ()} for p in payloads(run, "ontology_target_selector")]
    check(f"G20 the Target Selector is offered all {len(CLASSES)} linked classes",
          offered and all({u for _, u in CLASSES} <= o for o in offered))
    extra = "".join(f'ex:{l} a owl:ObjectProperty ; rdfs:label "{l}" .\n' for l in LINKS)
    chain = "Every Book must have a " + " ".join(LINKS) + " value."
    run = single(chain, [("Book", CLASS, BOOK)] + [(l, PROPERTY, iri(l)) for l in LINKS], BOOK,
                 grounded(lambda m: {"kind": "CARDINALITY", "path": [step(m, l) for l in LINKS], "min_count": 1}),
                 ontology=ONTOLOGY + extra)
    run = _quiet(run.run)
    graph = _artifact_graph(run, "C1") or Graph()
    head = next((o for o in graph.objects(None, SH.path) if isinstance(o, BNode)), None)
    steps = []
    while head is not None and head != RDF.nil and len(steps) < 50:
        steps.append(str(next(graph.objects(head, RDF.first), "")))
        head = next(graph.objects(head, RDF.rest), None)
    check("G20 the Core sh:path is the whole 8-step sequence, in order", steps == [iri(l) for l in LINKS])
    loan = "Every Loan must have a start date before the " + " ".join(LINKS) + " withdrawal date."
    extra_loan = extra.replace("ObjectProperty ;", "ObjectProperty ; rdfs:domain ex:Loan ;", 1)
    run = single(loan, [("Loan", CLASS, iri("Loan")), ("start date", PROPERTY, iri("startDate")),
                        ("withdrawal date", PROPERTY, iri("withdrawalDate"))] + [(l, PROPERTY, iri(l)) for l in LINKS],
                 iri("Loan"), grounded(lambda m: {"kind": "COMPARISON", "path": [step(m, "startDate")], "operator": "<",
                                                  "right_path": [step(m, l) for l in LINKS] + [step(m, "withdrawalDate")]}),
                 ontology=ONTOLOGY + extra_loan)
    run = _quiet(run.run)
    query = " ".join(str(q) for q in (_artifact_graph(run, "C1") or Graph()).objects(None, SH.select))
    chain_text = "/".join(f"<{iri(l)}>" for l in LINKS) + f"/<{iri('withdrawalDate')}>"
    check(f"G20 the compiled SPARQL holds the whole 9-step right path, in order ({run.generation_mode('C1')})",
          chain_text in query)


LFIELDS = [f"lfield{n:02d}" for n in range(1, 31)]




def _find_operands(value):
    if isinstance(value, dict):
        if value.get("kind") == "LOGICAL" and isinstance(value.get("operands"), list):
            return len(value["operands"])
        for item in value.values():
            found = _find_operands(item)
            if found:
                return found
    if isinstance(value, list):
        for item in value:
            found = _find_operands(item)
            if found:
                return found
    return 0


def g22_corrector_findings(check):
    """The Corrector receives every Validator finding (never the first few) and every failing case id."""
    from text2shacl.generation import corrector as K
    validation = {"status": "INVALID", "assurance": None, "generation_mode": "SYNTHESIZED_FROM_REQUIREMENT", "checks": [],
                  "issues": [{"layer": "SEMANTIC_CASES", "code": f"code_{n}", "severity": "ERROR", "expression_path": "$",
                              "detail": f"finding {n}"} for n in range(7)]}
    found = K._validation_findings(validation)
    check("G22 all seven Validator findings reach the Corrector payload, with all seven codes",
          len(found["validator_issues"]) == 7 and found["issue_codes"] == sorted(f"code_{n}" for n in range(7)))
    run = direct_long_run()
    data = (payloads(run, "corrector") or [{}])[0]
    regression = data.get("regression_cases") or []
    check("G22 the Corrector's failing case ids are every failing regression case",
          data.get("failing_case_ids") == [c["case_id"] for c in regression if not c.get("passed")
                                           and not c.get("known_engine_divergence")])
    allowed = json.dumps(data.get("allowed_iris") or data.get("resolved_entities") or {})
    check("G22 the Corrector's allowed IRIs hold Book, author and age", all(u in allowed for u in (BOOK, AUTHOR, AGE)))


def g23_reviews_admitted(check):
    """Admission reads every active Assumption: a run with two independent Assumptions has both Reviews."""
    import tests.support.assumptions_reviews_checks as assumptions_reviews_checks
    run = _quiet(assumptions_reviews_checks.BUILDERS["S25-INDEPENDENT"])
    kinds = sorted(r["kind"] for r in (run.details.get("reviews") or []))
    check(f"G23 two independent Assumptions -> both Reviews admitted ({kinds})",
          kinds == ["TARGET_SELECTION", "TERM_MAPPING"])


def g24_repeatable(check):
    """(in process): computing the bounded selections twice from scratch gives the same result (no set, dict or
    RDF iteration order decides what survives a cap)."""
    FIELDS_RUN.clear()
    first = projection()
    FIELDS_RUN.clear()
    second = projection()
    for part in ("anchors", "fragments", "context", "candidates", "cases"):
        check(f"G24 {part}: the same when computed twice", first.get(part) == second.get(part) and part in first)


def g25_review_regressions(check):
    """Review regressions."""
    from text2shacl.text.bounds import bounded_fragment, line_window
    from text2shacl.semantic_ir import semantics as V
    # R1: a variation that changes nothing (a duplicate operand still supplies the value) is no coverage.
    run = fields_scenario()
    operands = (run.expression("C1") or {}).get("operands") or []
    target = ((run.plan("C1") or {}).get("plan") or {}).get("target")
    duplicate = [_renamed(operands[0], iri("shared")), _renamed(operands[0], iri("shared"))]
    expression = {**run.expression("C1"), "operands": operands[:40] + [_renamed(operands[0], iri(f"extra{n:02d}"))
                                                                        for n in range(6)] + duplicate}
    built = V.generate_semantic_cases({**run.grounding("C1")["semantic_constraint"], "expression": expression}, target)
    shared = URIRef(iri("shared"))
    tested = any((c["focus_node"], shared, None) not in c["data_graph"] for c in built["cases"])
    check("R1 a duplicated operand whose variation changes nothing: either some case lacks it or the bound is a "
          "blocking case_limit (never 'every operand varied')",
          tested or "case_limit" in [l["code"] for l in built["limitations"]])
    # R2: EVERY_VALUE placements are tracked per option, never by a (shared) label.
    condition = {"kind": "LOGICAL", "operator": "AND", "operands": copy.deepcopy(operands[:16]), "mention_ids": [],
                 "supporting_fact_ids": []}
    every = {"kind": "EVERY_VALUE", "path": copy.deepcopy(operands[0]["path"]), "condition": condition,
             "mention_ids": [], "supporting_fact_ids": []}
    limits, notes = [], []
    V._every_value_fragments(every, "$", limits, notes)
    check("R2 EVERY_VALUE over an AND of 16 (options sharing labels): the options left without their own case are a "
          "case_limit, never 'every value option has a case'",
          "case_limit" in [l["code"] for l in limits]
          and not any(n["detail"].startswith("$:") and "every value option" in n["detail"] for n in notes))
    # R3: an escaped quote inside a long literal is not its end.
    s3 = '[] <urn:p> """start \\""" .\n' + "x" * 2000 + '\nend""" .'
    out = bounded_fragment(s3, 1500)
    check("R3 an escaped triple quote does not close a long literal: nothing of the statement is shown",
          out["truncated"] and out["truncation"]["boundary"] == "NONE")
    # R4: Turtle never ends on an incomplete statement.
    s4 = 'ns1:s ns1:p [ ns1:a "short" ;\n            ns1:z "' + "z" * 2000 + '" ] .'
    out = bounded_fragment(s4, 1500)
    check("R4 a Turtle view with no complete statement within the bound shows nothing of it (boundary NONE)",
          out["truncation"]["boundary"] == "NONE" and out["text"].startswith("# ["))
    # R5: long IRIs stay distinguishable.
    import text2shacl.runtime.human_interaction as H
    a, b = "urn:" + "x" * 500 + "A", "urn:" + "x" * 500 + "B"
    la, lb = H.target_choice_label("Book", a), H.target_choice_label("Book", b)
    check("R5 two options whose IRIs differ only after 500 characters keep distinct labels within the bound",
          la != lb and len(la) <= 500 and len(lb) <= 500)
    # R6: line_window never exceeds its bound.
    check("R6 line_window stays within its bound for long tokens and edge tokens",
          all(len(line_window("x" * 1000, s_, e_, 300)["text"]) <= 300 for s_, e_ in ((50, 351), (0, 301), (699, 1000),
                                                                                      (0, 5), (995, 1000), (500, 510))))
    # R7: a bound too small for the omission line is refused, never exceeded.
    try:
        out = bounded_fragment("x" * 100, 10)
        ok = len(out["text"]) <= 10
    except ValueError:
        ok = True
    check("R7 bounded_fragment never returns more than its bound (a too-small bound is refused)", ok)
    # R9: the record bound still counts the phrase up to MAX_TEXT.
    from text2shacl.understanding.grounding.semantic_completion import gap_id, validate_semantic_gap, MAX_TEXT
    phrase = "p" * MAX_TEXT
    gap = {"gap_id": None, "constraint_id": "C1", "kind": "MISSING_TERM", "mention_id": None, "phrase": phrase,
           "role": "property", "nominated": ["n" * 900] * 17, "parameter": None, "proposed_value": None,
           "alternatives": [], "detail": None}
    gap["gap_id"] = gap_id("C1", "MISSING_TERM", phrase=phrase, role="property")
    try:
        validate_semantic_gap(gap, constraint_text=phrase)
        refused = False
    except ValueError:
        refused = True
    check("R9 a gap record over its total bound (phrase within MAX_TEXT) is still refused", refused)
    # R10: a malformed validator code is a ValueError (an invalid candidate), never a TypeError.
    from text2shacl.review.semantic_reviews import issue_key, validate_review_candidate
    params = {"failed_checks": ["VALIDATOR_FAILED"], "implementation": "CORE", "generation_mode": "COMPILED_CORE",
              "validator_codes": [{}]}
    candidate = {"candidate_id": "RC:C1:1", "constraint_id": "C1", "kind": "UNVERIFIED_IMPLEMENTATION", "params": params,
                 "comment": None, "sources": [{"type": "validation", "ref": "C1"}],
                 "issue_key": issue_key("C1", "UNVERIFIED_IMPLEMENTATION", params, [{"type": "validation", "ref": "C1"}])}
    try:
        validate_review_candidate(candidate, constraint_text="x", known_terms=())
        kind = "accepted"
    except ValueError:
        kind = "ValueError"
    except TypeError:
        kind = "TypeError"
    check(f"R10 a malformed validator code is rejected with ValueError ({kind})", kind == "ValueError")


E5_PINNED = {"links": [["C1.M1", BOOK], ["C1.M2", iri("title")]], "target": BOOK, "grounding": "GROUNDED",
             "route": ["PLANNED", "CORE"],
             "artifact": "22814ed2ceb6f1f7cfb1c110075a2e32aea4d24991833f32cf8b77e357e033af", "status": "READY",
             "calls": {"decomposer": 1, "ontology_mention_extractor": 1, "ontology_linker": 2,
                       "ontology_target_selector": 1, "grounder": 1}}
EDITOR_ROLES = "".join(f'ex:editorRole{n:02d} a owl:DatatypeProperty ; rdfs:label "editor role {n:02d}" ; '
                       f'rdfs:domain ex:Book ; rdfs:range xsd:string .\n' for n in range(1, 41))


def _search(entries, method):
    return next((e for e in entries or () if e.get("method") == method), None)


def editor_bound_run():
    """"editor" against 40 equally ranked lexical terms: the Linker is offered the bounded top 5 (editorRole01..05),
    answers no_link (the intended editorRole40 is not among them), then the existing completion policy decides."""
    import tests.support.assumptions_reviews_checks as assumptions_reviews_checks
    from tests.support.expected_pipeline_corpus import EDITOR_TERMS, EDITOR_TEXT
    run = E2E(EDITOR_TEXT, ontology=ONTOLOGY + EDITOR_ROLES).decompose(EDITOR_TEXT).linking("C1", EDITOR_TERMS) \
        .select("C1", BOOK)
    # the Grounder nominates the editor-role properties its bounded evidence shows
    # (editorRole01..27 of 40); "editor role NN" is not named by "editor".
    # Nominations the Linker was not offered are new evidence: LinkRevision asks it again over them (the 27; the intended
    # editorRole40 is still not among them) and it answers no_link; then the best effort chooses among the nominated.
    roles = tuple(iri(f"editorRole{n:02d}") for n in range(1, 41))
    from tests.support.expected_pipeline_scenarios import legacy_best_effort_choice
    if not legacy_best_effort_choice():
        run.expect("ontology_linker", "C1:revision", lambda m, data: {
            "outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
            "rationale": "none of the nominated editor roles is the editor"}, key=lambda d: "revision" in d)
    return _quiet(lambda: assumptions_reviews_checks._best_effort_mapping(run, nominate=roles, visible_only=True)
                  .ground("C1", min_count("editorRole01"), label="reground").run())


def g26_linker_search_bound(check):
    """blocker A-C: the Linker's lexical top-K is explicit to the model (``candidate_search``: per method,
    complete or not, returned, limit; a rule saying a non-exhaustive list may still mean no_link and that absence from
    it is no absence from the ontology) and persisted on the LinkDecision and its trace provenance; the exact channel
    is never marked incomplete; the model still chooses only among supplied candidates or no_link."""
    from text2shacl.understanding.linking import agent as LA
    # E1: N+1 omitted
    run = editor_bound_run()
    calls = [(m, payload_of(m)) for m in calls_of(run, "ontology_linker")]
    editor = [(m, p) for m, p in calls if (p.get("mention") or {}).get("text") == "editor"]
    check(f"E1 the Linker was asked about 'editor' ({len(editor)})", bool(editor))
    for messages, data in editor[:1]:
        lexical = _search(data.get("candidate_search"), "lexical")
        offered = [c for c in data.get("candidates") or () if any(s["method"] == "lexical" for s in c["retrieval_signals"])]
        check(f"E1 40 lexical matches, limit 5: 5 supplied, the request says complete false / returned 5 / limit 5 "
              f"({lexical})", len(offered) == 5 and lexical == {"method": "lexical", "complete": False, "returned": 5,
                                                               "limit": 5})
        system = _text(messages[0])
        check("E1 the Linker instructions say a non-complete list is ranked but non-exhaustive, may mean no_link, and "
              "that absence from it is no absence from the ontology",
              "non-exhaustive" in system and "no_link" in system and "absent from the ontology" in system)
        check("E1 the supplied candidates are the five ranked first (editorRole01..05); editorRole40 is not offered",
              {c["uri"] for c in offered} == {iri(f"editorRole{n:02d}") for n in range(1, 6)})
    # E2: the correct term outside the top 5 -> no_link -> the existing completion policy
    check("E2 the scripted Linker could answer no_link over the bounded list (its first decision: no_link, "
          "no_suitable_candidate)", _first_editor_outcome(run) == ("no_link", "no_suitable_candidate"))
    assumption = next((a for a in run.state.get("semantic_assumptions") or () if a["kind"] == "TERM"), {})
    # the best effort offers only the terms with evidence (the 27 the
    # Grounder nominated, within MAX_COMPLETION_CANDIDATES), so no bound is recorded here; G06 E2E records one (40 named).
    check("E2 the existing completion policy then decides as designed: a BEST_EFFORT_TERM Assumption over the "
          "nominated terms (all offered: no candidate_bound), a TERM_MAPPING Review",
          (assumption.get("basis") or {}).get("origin") == "BEST_EFFORT_TERM"
          and "candidate_bound" not in (assumption.get("basis") or {})
          and (assumption.get("decision") or {}).get("term", {}).get("iri") == iri("editorRole01")
          and any(r["kind"] == "TERM_MAPPING" for r in run.details.get("reviews") or ()))
    # E3: exact channel
    small = _quiet(lambda: long_title_run(0))[0]
    book = [p for p in payloads(small, "ontology_linker") if (p.get("mention") or {}).get("text") == "Book"]
    exact = _search((book[0] if book else {}).get("candidate_search"), "exact")
    check(f"E3 an exact lookup is complete, never marked truncated ({exact})",
          exact is not None and exact["complete"] is True and exact["limit"] is None and exact["returned"] >= 1)
    every = [e for p in payloads(small, "ontology_linker") + payloads(run, "ontology_linker")
             for e in p.get("candidate_search") or () if e["method"] == "exact"]
    check("E3 no exact entry anywhere is incomplete", every and all(e["complete"] for e in every))
    # E4: provenance on the decision and in the trace
    persisted = [d.get("candidate_search") for d in (small.linking_result("C1") or {}).get("decisions") or ()]
    check("E4 every persisted LinkDecision records its candidate search (method, complete, returned, limit)",
          persisted and all(entries and all(set(e) == {"method", "complete", "returned", "limit"} for e in entries)
                            for entries in persisted))
    no_links = [m for e in run.state.get("execution_trace") or () for m in ((e.get("provenance") or {}).get("mentions") or ())
                if isinstance(m, dict) and m.get("mention_id") == "C1.M2" and m.get("outcome") == "no_link"]
    check("E4 the 'editor' no_link (superseded later by the completion's link) keeps its provenance in the trace: "
          "lexical complete false / limit 5 / returned 5 — a no_link after a bounded search, no discarded list",
          no_links and all(_search(m["candidate_search"], "lexical") == {"method": "lexical", "complete": False,
                                                                         "returned": 5, "limit": 5} for m in no_links)
          and all(set(e) == {"method", "complete", "returned", "limit"} for m in no_links for e in m["candidate_search"]))
    traced = [m for e in run.state.get("execution_trace") or () for m in ((e.get("provenance") or {}).get("mentions") or ())
              if isinstance(m, dict) and m.get("candidate_search")]
    check(f"E4 the LINKING trace provenance carries the candidate search of each mention ({len(traced)})", bool(traced))
    # E6 (C): over a bounded list the model still chooses only a supplied candidate, or no_link — never one outside it.
    import types
    refs = types.SimpleNamespace(refs={f"K{n}": iri(f"editorRole{n:02d}") for n in range(1, 6)})

    def reply(**fields):
        return json.dumps({"outcome": "linked", "candidate_ref": None, "no_link_reason": None, "rationale": "r",
                           **fields})
    outcomes = []
    for content in (reply(candidate_ref="K6"), reply(candidate_ref=iri("editorRole40"))):
        try:
            LA.parse_linker_response(content, refs)
            outcomes.append("accepted")
        except LA.LinkerModelOutputError:
            outcomes.append("refused")
    accepted = LA.parse_linker_response(reply(outcome="no_link", no_link_reason="no_suitable_candidate"), refs)
    check(f"E6 a reply naming K6 or the URI of the term left out is refused ({outcomes}); no_link is accepted",
          outcomes == ["refused", "refused"] and accepted.outcome == "no_link")
    # E5: semantic invariance of a normal fixture
    from text2shacl.generation.artifact_lineage import artifact_digest
    art = next(a for a in small.state["core_artifacts"] if a["constraint_id"] == "C1")
    found = {"links": sorted([l["mention_id"], l["uri"]] for l in small.linking_result("C1")["links"]),
             "target": small.target("C1"), "grounding": small.grounding_status("C1"), "route": list(small.route("C1")),
             "artifact": artifact_digest(art), "status": small.status, "calls": small.calls()}
    check("E5 a normal fixture (its term within the top 5): same links, target, grounding, route, artifact, status and "
          "model calls as before the change", found == E5_PINNED)


def calls_of(run, role):
    return calls(run, role)


def _first_editor_outcome(run):
    for messages in calls(run, "ontology_linker"):
        data = payload_of(messages)
        if (data.get("mention") or {}).get("text") == "editor" and "candidate_ref" not in data:
            linking = run.linking_result("C1") or {}
            for d in linking.get("decisions") or ():
                if d["decided_by"]["method"] == "model_selection" and d["outcome"] == "no_link":
                    return d["outcome"], d["no_link_reason"]
            break
    return _history_no_link(run)


def _history_no_link(run):
    for event in run.state.get("execution_trace") or ():
        for m in ((event.get("provenance") or {}).get("mentions") or ()):
            if isinstance(m, dict) and m.get("outcome") == "no_link" and m.get("decided_by") == "model_selection":
                return "no_link", m.get("no_link_reason")
    return None


GROUPS = [g01_requirement_text, g02_authorized_terms, g03_context_incomplete, g04_context_bounds,
          g05_consolidated_readings, g06_completion_candidates, g07_direct_critic_corrector, g08_final_document,
          g09_anchors, g10_fragments, g11_sparql_token_line, g12_call_limit, g13_comment_and_output, g14_marked_prose,
          g15_review_admission_complete, g16_decomposer_limits, g17_case_limit, g18_static_guard, g19_long_gap_phrase,
          g20_targets_and_paths, g22_corrector_findings, g23_reviews_admitted, g24_repeatable,
          g25_review_regressions, g26_linker_search_bound]

# The synthetic stress corpus the census measures (each a run larger than any deterministic corpus input).
STRESS = {"S27-LONG-REQUIREMENT": lambda: long_title_run(12000)[0], "S27-WIDE-AND-40": fields_run,
          "S27-VALUE-IN-300": _huge_in_fixture, "S27-DIRECT-LONG-QUERY": lambda: direct_long_run()}


def run_groups(check, only=None):
    for group in GROUPS:
        if only and not any(name in group.__name__ for name in only):
            continue
        try:
            group(check)
        except Exception as exc:  # noqa: BLE001 - a crashing group is a failed check, never a silent skip
            import traceback
            traceback.print_exc()
            check(f"{group.__name__} crashed: {type(exc).__name__}: {exc}", False)


def projection() -> dict:
    """What must not depend on the hash seed: anchors kept and their order, fragments shown, Context caps, the best-effort
    candidate list, the case list of a wide AND."""
    from text2shacl.understanding.linking import decision as L
    from text2shacl.semantic_ir import semantics as V
    out = {}
    review = anchors_fixture(12)[0]
    out["anchors"] = [a["anchor_id"] for a in review["anchors"]] + [review["anchors_total"]]
    anchors, _, _, _, _ = huge_in_anchors(_huge_in_fixture())
    out["fragments"] = [[a["anchor_id"], (a.get("fragment") or {}).get("turtle")] for a in anchors]
    wide = fields_scenario()
    from text2shacl.understanding.context import initial_retrieval as CR
    _, facts, truncation = CR.retrieve_context(wide.state["ontology_graph"], {BOOK: _anchor_sources(wide)[BOOK]},
                                               max_hops=2, max_entities=30, max_facts=60)
    out["context"] = [[f["subject"], f["predicate"], f.get("object")] for f in facts] + [truncation]
    result = {"mentions": [{"mention_id": "C1.M2", "text": "editor", "span": {"start": 0, "end": 6},
                            "expected_kind": "PROPERTY"}], "decisions": [{"candidate_uris": []}], "links": [],
              "evidence": []}
    offered = getattr(L, "completion_candidate_set", None)
    out["candidates"] = [c["uri"] for c in (offered(result, graph=_editor_graph(40), role="property",
                                                    mention_id="C1.M2", phrase="editor")[0] if offered else [])]
    built = V.generate_semantic_cases(wide.grounding("C1")["semantic_constraint"], wide.plan("C1")["plan"]["target"])
    out["cases"] = [c["description"] for c in built["cases"]] + [l["code"] for l in built["limitations"]]
    return out
