"""The expected-pipeline E2E harness (test-only; never imported by production code).

One scenario = raw requirement text + a synthetic ontology + configuration + the scripted replies of every
model-backed agent, run through the REAL orchestration (``FullWorkflow.generate_with_state``):
the production Ontology Linker runner (mention extractor + linker models), the production Target Selector runner,
Initial Context, the Semantic Grounder runner, the Planner (with the real Direct admission), the generators,
Validator, Critic, Corrector, HITL draft fallback, Integrator, serializer and FinalDocumentValidator.

Every model role gets a ``StrictModel``: an ordered queue of expected calls. The shared ``Ledger`` records every
call in global order (role, label, constraint id read from the payload), and every call no script expected. A
scenario passes its strictness gate only when there is no unexpected call, no unused scripted reply, and no call
for another constraint than the one scripted (``E2E.strict_problems``). An unexpected call raises inside the agent
(which may turn it into an operational failure), so the gate reads the ledger, never only the exception.

The harness duplicates no production logic: every view below reads the production state / result as it is.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any, Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import AIMessage  # noqa: E402
from rdflib import Graph, Literal, Namespace, URIRef  # noqa: E402
from rdflib.namespace import RDF, XSD  # noqa: E402

from text2shacl.workflows import GenerationRequest  # noqa: E402
from text2shacl.workflows.full import workflow as system_module# noqa: E402
from text2shacl.workflows.full.workflow import (  # noqa: E402
    HITL_DRAFT_ROLE,
    MODEL_ROLES,
    REVIEW_AGENT_ROLE,
    FullWorkflow,
    FullWorkflowConfig,
)

# -- the synthetic ontology family (no IRI, no benchmark file) -----------------------------------------------

BASE = "http://example.org/e2e#"
EX = Namespace(BASE)
SHAPES = "http://example.org/e2e-shapes/"
XSD_NS = "http://www.w3.org/2001/XMLSchema#"

PREFIXES = """@prefix ex: <http://example.org/e2e#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""
# Classes, properties with domain/range, labels and comments, a small class and property hierarchy.
TERMS = """ex:Book a owl:Class ; rdfs:label "Book" ; rdfs:comment "A published book." .
ex:Novel a owl:Class ; rdfs:label "Novel" ; rdfs:subClassOf ex:Book .
ex:Person a owl:Class ; rdfs:label "Person" ; rdfs:comment "A natural person." .
ex:Loan a owl:Class ; rdfs:label "Loan" ; rdfs:comment "A loan of a book copy." .
ex:Library a owl:Class ; rdfs:label "Library" .
ex:Magazine a owl:Class ; rdfs:label "Magazine" .
ex:title a owl:DatatypeProperty ; rdfs:label "title" ; rdfs:domain ex:Book ; rdfs:range xsd:string .
ex:isbn a owl:DatatypeProperty ; rdfs:label "isbn" ; rdfs:domain ex:Book ; rdfs:range xsd:string .
ex:pages a owl:DatatypeProperty ; rdfs:label "pages" ; rdfs:domain ex:Book ; rdfs:range xsd:integer .
ex:author a owl:ObjectProperty ; rdfs:label "author" ; rdfs:domain ex:Book ; rdfs:range ex:Person .
ex:mainAuthor a owl:ObjectProperty ; rdfs:label "main author" ; rdfs:subPropertyOf ex:author .
ex:age a owl:DatatypeProperty ; rdfs:label "age" ; rdfs:domain ex:Person ; rdfs:range xsd:integer .
ex:startDate a owl:DatatypeProperty ; rdfs:label "start date" ; rdfs:domain ex:Loan ; rdfs:range xsd:date .
ex:copy a owl:ObjectProperty ; rdfs:label "copy" ; rdfs:domain ex:Loan ; rdfs:range ex:Book .
ex:withdrawalDate a owl:DatatypeProperty ; rdfs:label "withdrawal date" ; rdfs:domain ex:Book ;
    rdfs:range xsd:date .
ex:holds a owl:ObjectProperty ; rdfs:label "holds" ; rdfs:domain ex:Library ; rdfs:range ex:Book .
ex:issue a owl:DatatypeProperty ; rdfs:label "issue" ; rdfs:domain ex:Magazine ; rdfs:range xsd:integer .
"""
ONTOLOGY = PREFIXES + TERMS

CLASS, PROPERTY = "CLASS", "PROPERTY"
# Every model role of the pipeline, the HITL draft fallback's own. The ReviewAgent (``review_agent``) gets no model, as in
# the existing system tests: its Reviews are still built, without a model's explanation (owns that agent).
STRICT_ROLES = (*MODEL_ROLES, HITL_DRAFT_ROLE)


def iri(name: str) -> str:
    return BASE + name


# -- payloads ---------------------------------------------------------------------------------------------------------

def _text(message) -> str:
    return message["content"] if isinstance(message, dict) else message.content


def payload_of(messages) -> dict:
    """The JSON payload of a model call, best effort: the last "INPUT\\n{...}" block, else the last message whose
    text after its first line is JSON. {} when none parses (never an error: the ledger is diagnostic)."""
    for message in reversed(list(messages)):
        content = _text(message)
        if "INPUT\n" in content:
            try:
                return json.loads(content[content.rindex("INPUT\n") + len("INPUT\n"):])
            except ValueError:
                pass
    for message in reversed(list(messages)):
        content = _text(message)
        if content.lstrip().startswith("{"):
            try:
                data = json.loads(content)
                if isinstance(data, dict):
                    return data
            except ValueError:
                pass
        if "\n" in content:
            try:
                data = json.loads(content.split("\n", 1)[1])
                if isinstance(data, dict):
                    return data
            except ValueError:
                continue
    return {}


def _cid_of(data: dict) -> Optional[str]:
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("constraint_id"), str):
        return data["constraint_id"]
    for key in ("constraint", "mention"):
        inner = data.get(key)
        if isinstance(inner, dict) and isinstance(inner.get("constraint_id"), str):
            return inner["constraint_id"]
    return None


# -- the strict scripted models ---------------------------------------------------------------------------------------

class UnexpectedModelCall(AssertionError):
    """A model call no scenario script expected: an E2E failure, whatever the agent does with the exception."""


class Ledger:
    """Every model call of a run in global order, and every problem the strict models saw."""

    def __init__(self):
        self.calls: List[dict] = []
        self.problems: List[str] = []

    def record(self, entry: dict) -> None:
        entry["seq"] = len(self.calls) + 1
        self.calls.append(entry)


class StrictModel:
    """One role's scripted model: its queue of expected calls, consumed in order. Each expected call is
    (label, reply, cid, retry): ``reply`` is a dict (sent as JSON), a str (sent raw: a malformed reply), an
    Exception (raised: an operational failure) or ``f(messages, payload)`` returning one of those. ``cid``: the
    constraint the call must be for (checked against the payload when it names one). ``retry``: the call is a
    retry of the previous one (a malformed-output retry), not a semantic round."""

    def __init__(self, role: str, ledger: Ledger):
        self.role, self.ledger, self.queue, self.calls = role, ledger, [], []

    def expect(self, label: str, reply: Any, *, cid: Optional[str] = None, retry: bool = False,
               key: Optional[Callable[[dict], bool]] = None) -> "StrictModel":
        """``key``: the call this reply answers, read from the payload (e.g. the Linker's mention); a keyed reply is
        consumed by the first call it matches, an unkeyed one in queue order."""
        self.queue.append((label, reply, cid, retry, key))
        return self

    def _take(self, data: dict):
        for index, entry in enumerate(self.queue):
            key = entry[4]
            if key is not None:
                try:
                    matched = bool(key(data))
                except Exception:  # noqa: BLE001 - a payload the key cannot read is no match
                    matched = False
                if matched:
                    return self.queue.pop(index)
        for index, entry in enumerate(self.queue):
            if entry[4] is None:
                return self.queue.pop(index)
        return None

    def invoke(self, messages, *args, **kwargs):
        messages = list(messages)
        self.calls.append(messages)
        data = payload_of(messages)
        seen_cid = _cid_of(data)
        taken = self._take(data)
        if taken is None:
            self.ledger.record({"role": self.role, "label": None, "cid": seen_cid, "kind": "unexpected",
                                "retry": False})
            self.ledger.problems.append(f"unexpected {self.role} call (constraint {seen_cid})")
            raise UnexpectedModelCall(f"an unexpected {self.role} call")
        label, reply, cid, retry, _ = taken
        self.ledger.record({"role": self.role, "label": label, "cid": seen_cid, "kind": "retry" if retry else "call",
                            "retry": retry})
        if cid is not None and seen_cid is not None and seen_cid != cid:
            self.ledger.problems.append(f"{self.role} call {label!r} was for {seen_cid}, scripted for {cid}")
        if callable(reply) and not isinstance(reply, Exception):
            reply = reply(messages, data)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, AIMessage):  # a provider reply as it came (e.g. finish_reason "length")
            return reply
        return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))

    def unused(self) -> List[str]:
        return [entry[0] for entry in self.queue]


# -- reply builders (each reads the real request it answers) ---------------------------------------------------------

def mentions(terms):
    """Mention extractor reply: ``terms`` [(span text, kind)], located in the call's scope text (first occurrence)."""
    def reply(messages, data):
        text = data["scope_text"]
        found = []
        for span, kind in terms:
            start = text.index(span)
            found.append({"text": span, "start": start, "end": start + len(span), "expected_kind": kind})
        return {"mentions": found}
    return reply


def link(span: str, uri: Optional[str], ledger_problems: Optional[list] = None):
    """Linker reply for the mention ``span``: the candidate whose URI is ``uri`` (linked), or no_link when ``uri`` is
    None. A scripted URI the retrieval did not offer is a fixture defect (recorded, answered no_link)."""
    def reply(messages, data):
        mention = data.get("mention") or {}
        if mention.get("text") != span:
            raise AssertionError(f"linker asked about {mention.get('text')!r}, scripted for {span!r}")
        if uri is None:
            return {"outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
                    "rationale": "no candidate fits"}
        ref = next((c["candidate_ref"] for c in data.get("candidates") or () if c["uri"] == uri), None)
        if ref is None:
            if ledger_problems is not None:
                ledger_problems.append(f"fixture: {uri} not among the candidates of {span!r}")
            return {"outcome": "no_link", "candidate_ref": None, "no_link_reason": "no_suitable_candidate",
                    "rationale": "not offered"}
        return {"outcome": "linked", "candidate_ref": ref, "no_link_reason": None, "rationale": "it fits"}
    return reply


def select_uri(uri: str):
    """Target Selector reply: the candidate whose URI is ``uri``."""
    def reply(messages, data):
        found = next(c for c in data["target_candidates"] if c.get("uri") == uri)
        return {"target_ref": found["target_ref"], "no_target_reason": None, "rationale": "the subject class"}
    return reply


def no_target(reason: str = "ambiguous_focus"):
    return lambda messages, data: {"target_ref": None, "no_target_reason": reason, "rationale": "not decidable"}


def grounder_input(messages) -> dict:
    return json.loads(_text(messages[1])[len("INPUT\n"):])


def A(messages, uri: str) -> str:
    """The ref of an AUTHORIZED term in the grounder's request (never an evidence X ref)."""
    for term in grounder_input(messages)["authorized_terms"]:
        if term["uri"] == uri:
            return term["ref"]
    raise KeyError(f"{uri} is not authorized in this grounder request")


def X(messages, uri: str) -> str:
    """The ref of an evidence entity (X<n>) — for adversarial scripts only."""
    for item in grounder_input(messages)["evidence"]["entities"]:
        if item.get("iri", item.get("uri")) == uri:
            return item["ref"]
    raise KeyError(f"{uri} is not evidence in this grounder request")


def step(messages, name: str, inverse: bool = False) -> dict:
    return {"property": A(messages, iri(name)), "inverse": inverse}


def grounded(expression: Callable[[list], dict]):
    return lambda messages, data: {"status": "GROUNDED", "expression": expression(messages)}


def _mention_key(cid: Optional[str], span: str):
    def key(data):
        mention = data.get("mention") or {}
        if mention.get("text") != span or "revision" in data:
            return False
        owner = mention.get("constraint_id") or data.get("constraint_id")
        return cid is None or owner in (None, cid) or str(mention.get("mention_id", "")).startswith(f"{cid}.")
    return key


# -- one run ----------------------------------------------------------------------------------------------------------

class E2E:
    """One scenario's run: the request, the strict models, the production system, and read-only views."""

    def __init__(self, requirement: str, *, ontology: str = ONTOLOGY, config: Optional[FullWorkflowConfig] = None,
                 number: str = "R1", run_id: str = "run-e2e", options: Optional[dict] = None, target=None,
                 system_options: Optional[dict] = None):
        self.requirement, self.ontology, self.config, self.run_id = requirement, ontology, config, run_id
        self.ledger = Ledger()
        self.models: Dict[str, StrictModel] = {role: StrictModel(role, self.ledger) for role in STRICT_ROLES}
        self.request = GenerationRequest(constraint=requirement, ontology=ontology, constraint_number=number,
                                         target=target,
                                         options=options if options is not None
                                         else {"generation": {"shape_namespace": SHAPES}})
        self.system_options = dict(system_options or {})
        self.system = self.result = self.state = None
        self.exception: Optional[BaseException] = None

    # -- scripting ------------------------------------------------------------------------------------------------

    def expect(self, role: str, label: str, reply: Any, *, cid: Optional[str] = None, retry: bool = False,
               key=None) -> "E2E":
        self.models[role].expect(label, reply, cid=cid, retry=retry, key=key)
        return self

    def decompose(self, *texts, operators=None, sources=None, excluded=None) -> "E2E":
        """The Decomposer's reply: one constraint per text (``sources``: each one's requirement substring when its
        text is not one, e.g. under an opening frame; ``excluded``: excluded statements)."""
        operators = operators or [None] * len(texts)
        sources = sources or [None] * len(texts)
        reply = {"constraints": [{"text": text, "logical_operator": op, **({"source_text": src} if src else {})}
                                 for text, op, src in zip(texts, operators, sources)]}
        if excluded:
            reply["excluded_statements"] = list(excluded)
        return self.expect("decomposer", "decompose", reply)

    def linking(self, cid: str, terms, *, scope: bool = False) -> "E2E":
        """The production Linker's calls for one constraint (or the requirement-level frame, ``scope``): one mention
        extraction, then one linker call per mention in order. ``terms``: [(span, kind, URI or None)]."""
        label = "R" if scope else cid
        if not scope:  # the requirement frame's mention is the Decomposer's deterministic frame span: no extraction
            self.expect("ontology_mention_extractor", f"{label}:mentions", mentions([(t, k) for t, k, _ in terms]),
                        cid=cid)
        for span, _, uri in terms:
            # Keyed by (scope, mention): the Linker decides mentions in text order, never in script order.
            self.expect("ontology_linker", f"{label}:link:{span}", link(span, uri, self.ledger.problems),
                        key=_mention_key(None if scope else cid, span))
        return self

    def select(self, cid: str, uri: str) -> "E2E":
        return self.expect("ontology_target_selector", f"{cid}:target", select_uri(uri), cid=cid)

    def ground(self, cid: str, reply, label: str = "ground", **kw) -> "E2E":
        return self.expect("grounder", f"{cid}:{label}", reply, cid=cid, **kw)

    # -- running --------------------------------------------------------------------------------------------------

    def build(self) -> FullWorkflow:
        # The production Linker and Target Selector factories: no runner is replaced.
        return FullWorkflow(self.config, models=self.models, run_id_factory=lambda: self.run_id,
                                                **self.system_options)

    def run(self) -> "E2E":
        self.system = self.build()
        try:
            self.result, self.state = self.system.generate_with_state(self.request)
        except BaseException as exc:  # noqa: BLE001 - a crash is reported by the scenario, never hidden
            self.exception = exc
        return self

    # -- strictness -----------------------------------------------------------------------------------------------

    def unused(self) -> Dict[str, List[str]]:
        return {role: model.unused() for role, model in self.models.items() if model.unused()}

    def strict_problems(self) -> List[str]:
        problems = list(self.ledger.problems)
        problems += [f"unused {role} replies: {labels}" for role, labels in self.unused().items()]
        if self.exception is not None:
            problems.append(f"exception: {type(self.exception).__name__}: {self.exception}")
        return problems

    def calls(self, role: Optional[str] = None):
        counted = {}
        for entry in self.ledger.calls:
            counted[entry["role"]] = counted.get(entry["role"], 0) + 1
        return counted.get(role, 0) if role else counted

    def retries(self, role: Optional[str] = None) -> int:
        return sum(1 for e in self.ledger.calls if e["retry"] and (role is None or e["role"] == role))

    def order(self, roles=None) -> List[str]:
        """The global order of model calls (roles, consecutive duplicates collapsed), optionally restricted."""
        seq = [e["role"] for e in self.ledger.calls if roles is None or e["role"] in roles]
        return [r for i, r in enumerate(seq) if i == 0 or seq[i - 1] != r]

    def labels(self) -> List[str]:
        return [f"{e['role']}:{e['label']}" for e in self.ledger.calls]

    # -- views of the production state / result (read-only) -------------------------------------------------------

    def _by(self, key: str, cid: str) -> Optional[dict]:
        return next((r for r in (self.state or {}).get(key) or [] if r.get("constraint_id") == cid), None)

    @property
    def details(self) -> dict:
        return self.result.details if self.result is not None else {}

    @property
    def status(self) -> Optional[str]:
        return self.result.status if self.result is not None else None

    def constraints(self) -> List[dict]:
        return list((self.state or {}).get("constraints") or [])

    def linking_result(self, cid: str) -> Optional[dict]:
        return self._by("ontology_linking_results", cid)

    def active_links(self, cid: str) -> Dict[str, str]:
        """mention text -> linked URI, from the production linking result (active links only)."""
        result = self.linking_result(cid) or {}
        texts = {m["mention_id"]: m["text"] for m in result.get("mentions") or ()}
        return {texts.get(l["mention_id"], l["mention_id"]): l["uri"] for l in result.get("links") or ()}

    def target_selection(self, cid: str) -> Optional[dict]:
        return self._by("ontology_target_selections", cid)

    def target(self, cid: str) -> Optional[str]:
        selection = self.target_selection(cid) or {}
        return ((selection.get("selection") or {}).get("target") or {}).get("uri")

    def grounding_input(self, cid: str) -> Optional[dict]:
        return self._by("constraint_grounding_inputs", cid)

    def authorized(self, cid: str) -> set:
        """The authorized URIs of the constraint's grounding input, by the production rule (``authorized_uris``)."""
        from text2shacl.understanding.grounding.grounding_input import authorized_uris

        gi = self.grounding_input(cid)
        return set(authorized_uris(gi)) if gi else set()

    def grounding(self, cid: str) -> Optional[dict]:
        return self._by("semantic_groundings", cid)

    def grounding_status(self, cid: str) -> Optional[str]:
        return (self.grounding(cid) or {}).get("status")

    def focus(self, cid: str) -> Optional[str]:
        return (((self.grounding(cid) or {}).get("semantic_constraint") or {}).get("focus") or {}).get("entity_iri")

    def expression(self, cid: str) -> Optional[dict]:
        return ((self.grounding(cid) or {}).get("semantic_constraint") or {}).get("expression")

    def direct_feature(self, cid: str) -> Optional[str]:
        return ((self.grounding(cid) or {}).get("reason") or {}).get("feature")

    def plan(self, cid: str) -> Optional[dict]:
        return self._by("constraint_plans", cid)

    def route(self, cid: str):
        """(plan status, the planned implementation or the skip reason)."""
        plan = self.plan(cid) or {}
        if plan.get("status") == "SKIPPED":
            return ("SKIPPED", plan.get("skip_reason"))
        return (plan.get("status"), (plan.get("plan") or {}).get("implementation"))

    def validation(self, cid: str) -> Optional[dict]:
        return self._by("constraint_validations", cid)

    def generation_mode(self, cid: str) -> Optional[str]:
        return (self.entry(cid) or {}).get("generation_mode") or (self.validation(cid) or {}).get("generation_mode")

    def critique(self, cid: str) -> Optional[dict]:
        return self._by("constraint_critiques", cid)

    def correction(self, cid: str) -> Optional[dict]:
        return self._by("constraint_corrections", cid)

    def entry(self, cid: str) -> Optional[dict]:
        report = self.details.get("integration_report") or {}
        return next((e for e in report.get("entries") or () if e["constraint_id"] == cid), None)

    def contribution(self, cid: str) -> Optional[dict]:
        return next((c for c in self.details.get("contributions") or () if c["constraint_id"] == cid), None)

    def manifest(self) -> Optional[dict]:
        return self.details.get("integration_report")

    def system_error(self) -> Optional[dict]:
        return self.details.get("system_error") or (self.state or {}).get("system_error")

    def failures(self, cid: Optional[str] = None) -> List[dict]:
        found = list((self.state or {}).get("constraint_execution_failures") or [])
        return [f for f in found if cid is None or f["constraint_id"] == cid]

    def reviews(self) -> List[dict]:
        return list(self.details.get("reviews") or [])

    def graph(self) -> Graph:
        """The final document as a graph (the accepted document for READY, the review document otherwise)."""
        graph = Graph()
        if self.result is not None and self.result.shape:
            graph.parse(data=self.result.shape, format="turtle")
        return graph

    def integrated_graph(self) -> Optional[Graph]:
        integration = (self.state or {}).get("integration_result") or {}
        graph = integration.get("graph")
        return graph

    def nodes(self) -> List[str]:
        events = (self.details.get("execution_trace") or {}).get("events") or []
        return [e["node"] for e in events]

    def events(self, node: Optional[str] = None) -> List[dict]:
        events = (self.details.get("execution_trace") or {}).get("events") or []
        return [e for e in events if node is None or e["node"] == node]

    def ran(self, node: str, cid: Optional[str] = None) -> bool:
        """Whether ``node`` did work for ``cid`` (any constraint when None) — not a no_constraints pass."""
        return any(e["outcome"] != "no_constraints" and (cid is None or cid in (e.get("constraint_ids") or ()))
                   for e in self.events(node))

    def shape_iris(self) -> Dict[str, str]:
        return dict(((self.manifest() or {}).get("shape_iris")) or {})

    def domain_iris(self) -> set:
        """Every IRI of the ontology's namespace the final document uses."""
        found = set()
        for triple in self.graph():
            for term in triple:
                if isinstance(term, URIRef) and str(term).startswith(BASE):
                    found.add(str(term))
                elif isinstance(term, Literal) and BASE in str(term):  # SPARQL text
                    for token in str(term).replace("<", " ").replace(">", " ").split():
                        if token.startswith(BASE):
                            found.add(token.rstrip(".;,)"))
        return found


# -- behavioral validation of a final document ------------------------------------------------------------------------

def conforms(shapes: Graph, data_turtle: str) -> bool:
    """pySHACL over a witness data graph (advanced: SHACL-SPARQL on). Ontology not merged: witnesses state types."""
    from pyshacl import validate

    data = Graph().parse(data=PREFIXES + data_turtle, format="turtle")
    result, _, _ = validate(data, shacl_graph=shapes, advanced=True, allow_warnings=True)
    return bool(result)


def witness_ok(shapes: Graph, conforming: List[str], violating: List[str]) -> bool:
    return all(conforms(shapes, w) for w in conforming) and not any(conforms(shapes, w) for w in violating)


def graph_digest(graph: Graph) -> str:
    from rdflib.compare import to_isomorphic

    return hashlib.sha256("\n".join(sorted(to_isomorphic(graph).serialize(format="nt").splitlines())).encode()).hexdigest()


def snapshot(run: E2E) -> dict:
    """The deterministic projection of a run compared across hash seeds: routes, statuses, selected digests, the
    call sequence and the semantic final graph (not its bytes)."""
    cids = [c["constraint_id"] for c in run.constraints()]
    return {"status": run.status,
            "routes": {cid: list(run.route(cid)) for cid in cids},
            "modes": {cid: run.generation_mode(cid) for cid in cids},
            "groundings": {cid: run.grounding_status(cid) for cid in cids},
            "digests": {cid: (run.entry(cid) or {}).get("artifact_digest") for cid in cids},
            "calls": run.labels(),
            "graph": graph_digest(run.graph()) if run.result is not None and run.result.shape else None}


__all__ = [name for name in dir() if not name.startswith("_")] + ["_cid_of"]
_ = (copy, RDF, XSD, system_module, REVIEW_AGENT_ROLE)  # re-exported for scenario modules
