"""DocumentComposerAgent: the final SHACL document organized by an LLM, under deterministic acceptance.


This is the existing Document Composer, now driven by a model. It runs after integration, on Text2SHACL's internal document
(one root shape per constraint, every generated IRI owned once), and delivers the composed ``shapes.ttl``.

* **Instructions.** It reads the request's composition guidance. Without user guidance this is the Default SHACL
  Generation Guidance text itself, read directly with no resolver call; with user guidance it is the resolver's
  COMPOSITION group together with the user's original instructions assigned to COMPOSITION, verbatim
  (``text2shacl.shacl.generation_guidance.composition_input``). Those originals are authoritative: an instruction the rewritten
  group omits or rephrases is still applied, and it wins over a conflicting default convention.
* **Input to the model.** The composition guidance, the user's composition instructions, the deterministic inventory of
  the document (``text2shacl.shacl.composition.composition_inventory``), the internal Turtle as the plan organizes it (after
  the presentation normalization of ``text2shacl.shacl.presentation``) and, when the run's ontology is given, its
  documentation of the terms the shapes use (``text2shacl.shacl.documentation``). No requirement text is sent, so nothing
  invites a semantic reinterpretation.
* **Documentation.** Without user composition instructions, a plan's labels, names, descriptions, comments and
  messages must copy the ontology's documentation of the shape's target class or path; any other annotation is
  dropped from the plan before its acceptance and reported (``unsupported_annotations``), never kept in silence.
* **Public names.** Under the default conventions no public Shape name may expose Text2SHACL's internal identifiers
  (``text2shacl.shacl.public_names``); a plan may keep such names only by quoting, in ``internal_identifiers_requested``, the
  user's composition instruction that asks for them. A violation is a rejection like any other, with its exact
  feedback.
* **What the model does.** It decides the organization, as a composition plan. It never writes Turtle.
* **Acceptance stays deterministic** (``text2shacl.shacl.composition.compose_document``). The plan is validated against the
  document, applied by code, and the result is verified by ``text2shacl.shacl.semantic_equivalence`` to have the same
  validation semantics as the input.
* **Rejected plans.** A plan the verification rejects is sent back once with the exact problems, as one decision: the
  call and its one corrective retry (``ask_json``).
* **Fallback.** If there is still no acceptable plan, or there is no model, a backend failure or an exhausted budget,
  Text2SHACL keeps the uncomposed internal document and says why. It never delivers an unchecked or unsafe document.

The model comes from Text2SHACL's normal on-demand resolution of the role ``document_composer`` (its own settings, else the
default). It is built lazily and sits behind ``BudgetedModel``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.runtime.execution_budget import BUDGET_EXHAUSTED
from text2shacl.shacl.generation_guidance import sha256_text
from text2shacl.workflows.base import Agent
from text2shacl.inference.agent_io import (
    FORMAT_ERRORS,
    PROMPTS_DIR,
    CountedModel,
    ask_json,
)
from text2shacl.inference.prompts import load_prompt_from_json
from text2shacl.shacl.composition import (
    Composition,
    CompositionError,
    Contribution,
    PlanRejected,
    compose_document,
    composition_inventory,
)
from text2shacl.shacl.documentation import documentation_sources, documentation_terms, unsupported_annotations
from text2shacl.shacl.presentation import normalize_contributions
from text2shacl.shacl.public_names import public_name_problems

DOCUMENT_COMPOSER_PROMPT_FILE = PROMPTS_DIR / "composition/document_composer.json"
# The prompt's identity (``model_call_provenance``); bump it whenever the file changes.
DOCUMENT_COMPOSER_PROMPT_VERSION = "document-composer-prompt/6"
DOCUMENT_COMPOSER_ROLE = "document_composer"
# A plan the deterministic acceptance refused: asked again once, with the exact problems.
UNSAFE_COMPOSITION = "unsafe_composition"
# Why a composition was not made (the delivered document is then the uncomposed internal one).
NO_MODEL, BACKEND, INVALID_REPLY, INPUT_DEFECT = "no_model", "backend", "invalid_reply", "input_defect"


def presentation_turtle(internal_turtle: str, contributions: Sequence[Contribution]) -> str:
    """The internal document as the plan organizes it: the contributions after the presentation normalization, with the
    internal Turtle's prefixes. The internal Turtle itself when it cannot be read."""
    from rdflib import Graph
    try:
        bindings = list(Graph().parse(data=internal_turtle, format="turtle").namespace_manager.namespaces())
    except Exception:
        return internal_turtle
    union = Graph(bind_namespaces="none")
    for contribution in normalize_contributions(list(contributions))[0]:
        union += contribution.graph
    for prefix, namespace in bindings:
        union.bind(prefix, namespace)
    return union.serialize(format="turtle")


def problems_text(problems: Iterable[dict]) -> str:
    """The rejection, as the model reads it: every problem, in full (never shortened)."""
    lines = [f"- [{p.get('code')}] {p.get('where') or 'plan'}: {p.get('message')}" for p in problems]
    return "the plan was rejected by Text2SHACL's deterministic checks:\n" + "\n".join(lines)


class DocumentComposerAgent(Agent):
    name = "document_composer"

    def __init__(self, model_factory: Callable[[], Any]):
        self._factory, self._model, self._built = model_factory, None, False
        self._prompt = load_prompt_from_json(DOCUMENT_COMPOSER_PROMPT_FILE, "compose")
        self._retry_prompt = load_prompt_from_json(DOCUMENT_COMPOSER_PROMPT_FILE, "format_retry")
        self.prompt_sha256 = hashlib.sha256(DOCUMENT_COMPOSER_PROMPT_FILE.read_bytes()).hexdigest()

    def __call__(self, state) -> dict:
        """No graph node runs this agent: the orchestrator calls ``compose`` for each delivered document."""
        return {}

    def _model_or_error(self) -> Tuple[Optional[Any], Optional[dict]]:
        if not self._built:
            self._built = True
            try:
                self._model = self._factory()
            except Exception as exc:
                return None, {"type": NO_MODEL, "message": f"no model for the role {DOCUMENT_COMPOSER_ROLE}: "
                                                           f"{type(exc).__name__}: {exc}"}
        if self._model is None:
            return None, {"type": NO_MODEL, "message": f"no model for the role {DOCUMENT_COMPOSER_ROLE}"}
        return self._model, None

    def compose(self, contributions: Sequence[Contribution], guidance: str, shape_namespace: str,
                internal_turtle: str, *, user_instructions: Sequence[str] = (), reserved: Iterable[str] = (),
                accept: Optional[Callable[[Composition], List[dict]]] = None,
                ontology=None, plans: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Composition], dict]:
        """(the accepted Composition, or None; the composer's record: model, prompt, the calls made and refused, every
        rejection and the error that kept the document uncomposed, if any). Never raises for a model's or a plan's
        failure. ``accept``: the caller's further acceptance of a composition (problems, [] to accept), such as the
        run's configured SHACL-for-SHACL profiles; its problems are a rejection like any other. ``user_instructions``: the
        user's original instructions assigned to COMPOSITION, verbatim (none without user guidance). ``ontology``: the
        run's ontology graph, the source of the documentation a plan may add (None: no documentation is offered and
        annotations are not filtered, as before). ``plans``: the run's accepted plans by request digest (the exact prompt and
        payload): an identical request reuses its accepted plan, judged again by the same deterministic acceptance, with no
        model call (the final checkpoint composes the document it asks about, and finishing with
        unchanged contributions delivers that same composition); a newly accepted plan is added to it."""
        reserved, user_instructions = list(reserved), [str(text) for text in user_instructions]
        record: Dict[str, Any] = {"component": self.name, "model_role": DOCUMENT_COMPOSER_ROLE,
                                  "prompt_version": DOCUMENT_COMPOSER_PROMPT_VERSION,
                                  "prompt_sha256": self.prompt_sha256,
                                  "composition_guidance_sha256": sha256_text(guidance),
                                  "user_composition_instructions": list(user_instructions), "attempts": 0,
                                  "refused_calls": 0, "rejections": [], "unapplied_instructions": [],
                                  "internal_identifiers_requested": None, "unsupported_annotations": [],
                                  "error": None}
        try:  # the inventory reads every contribution: an input Text2SHACL cannot compose is refused before any call
            inventory = composition_inventory(contributions, shape_namespace, reserved=reserved)
        except CompositionError as exc:
            record["error"] = {"type": INPUT_DEFECT, "message": f"{exc.code}: {exc}"}
            return None, record
        replies = 0
        message = {"composition_guidance": guidance, "user_composition_instructions": user_instructions,
                   "inventory": inventory, "internal_turtle": presentation_turtle(internal_turtle, contributions)}
        documentation = None
        if ontology is not None:
            documentation = documentation_sources(ontology, documentation_terms(inventory))
            message["documentation"] = documentation
        # Without user composition instructions, documentation comes from the ontology only.
        restricted = documentation is not None and not user_instructions
        # Compact JSON: the same value without whitespace outside strings; −9 % input in
        # a 48-call A/B replay with no loss of accepted plans.
        payload = json.dumps(message, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        accepted: List[Tuple[Composition, Optional[str], List[dict]]] = []
        accepted_plans: List[dict] = []
        request_sha256 = sha256_text(self.prompt_sha256 + "\n" + payload)

        def parse(content):
            nonlocal replies
            replies += 1
            from text2shacl.inference.calls.output import decode_model_json
            value, decode_error = decode_model_json(content, allow_fence=True)
            if decode_error is not None:
                return None, decode_error
            if not isinstance(value, dict):
                return None, {"type": "invalid_schema", "message": "the plan must be one JSON object"}
            dropped: List[dict] = []
            raw = copy.deepcopy(value)  # the plan as the model wrote it: what a reuse is judged on again
            if restricted:
                value, dropped = unsupported_annotations(value, inventory, documentation)
            # The public-name policy is judged with the plan's own problems, so one retry can fix both.
            naming = public_name_problems(contributions, value, shape_namespace, user_instructions=user_instructions)
            try:
                composition = compose_document(contributions, value, shape_namespace, reserved=reserved)
            except PlanRejected as rejection:
                problems = [*rejection.problems, *naming]
                record["rejections"].append({"attempt": replies, "problems": problems})
                return None, {"type": UNSAFE_COMPOSITION, "message": problems_text(problems)}
            if naming:
                record["rejections"].append({"attempt": replies, "problems": naming})
                return None, {"type": UNSAFE_COMPOSITION, "message": problems_text(naming)}
            problems = list(accept(composition)) if accept is not None else []
            if problems:
                record["rejections"].append({"attempt": replies, "problems": problems})
                return None, {"type": UNSAFE_COMPOSITION, "message": problems_text(problems)}
            accepted.append((composition, value.get("internal_identifiers_requested"), dropped))
            accepted_plans.append(raw)
            return composition, None
        reused = (plans or {}).get(request_sha256)
        if isinstance(reused, dict):
            rejections = len(record["rejections"])
            _, problem = parse(json.dumps(reused))
            if problem is None:  # the same plan, accepted again: the composition already delivered for this request
                composition, override, dropped = accepted[-1]
                record.update(reused_plan=request_sha256, unapplied_instructions=list(composition.unapplied_instructions),
                              internal_identifiers_requested=override, unsupported_annotations=dropped)
                return composition, record
            del record["rejections"][rejections:]  # never the case (acceptance is deterministic); then ask the model
            replies = 0
        # Use the model only when no accepted plan serves the request (a reuse needs none).
        model, error = self._model_or_error()
        if error is not None:
            record["error"] = error
            return None, record
        model = CountedModel(model)
        with call_provenance.prompt(DOCUMENT_COMPOSER_PROMPT_VERSION):
            value, error = ask_json(model, self._prompt.format_messages(payload=payload), parse, self._retry_prompt,
                                    "compose", retry_on=(*FORMAT_ERRORS, UNSAFE_COMPOSITION))
        record.update(attempts=model.calls, refused_calls=model.refused)
        if error is not None:
            kind = {BUDGET_EXHAUSTED: BUDGET_EXHAUSTED, "backend": BACKEND, UNSAFE_COMPOSITION: UNSAFE_COMPOSITION}.get(
                error["type"], INVALID_REPLY)
            record["error"] = {"type": kind, "message": error.get("message") or error["type"]}
            return None, record
        composition, override, dropped = accepted[-1]
        if plans is not None:
            plans[request_sha256] = accepted_plans[-1]
        record["unapplied_instructions"] = list(composition.unapplied_instructions)
        record["internal_identifiers_requested"] = override
        record["unsupported_annotations"] = dropped
        return composition, record


def composer_demonstration_check(user: str, assistant: str) -> None:
    """A few-shot demonstration of this agent (``text2shacl.workflows.few_shot``), judged at load by the agent's own
    acceptance; raises ``ValueError`` for one it would not accept.

    The user message is one payload of this agent (guidance, instructions, inventory, internal Turtle, documentation).
    The contributions are read back from its internal Turtle, one per inventory constraint (its root shape and every
    node it reaches, its generated IRIs owned), and used only if their inventory (``composition_inventory``) is exactly
    the message's. The reply is then judged as ``compose`` judges a plan: the annotations no documentation supports
    (a demonstration shows none the agent would drop), the public-name policy and ``compose_document`` (validation,
    application and the semantic-equivalence verification). A run's own further acceptance (its configured
    SHACL-for-SHACL profiles) belongs to that run, not to the demonstration."""
    from rdflib import BNode, Graph, URIRef
    from text2shacl.inference.calls.output import decode_model_json
    message, error = decode_model_json(user)
    if error is not None or not isinstance(message, dict) or not isinstance(message.get("inventory"), dict):
        raise ValueError("the user message is not one Document Composer payload")
    inventory, namespace = message["inventory"], message["inventory"].get("shape_namespace")
    graph = Graph()
    graph.parse(data=message["internal_turtle"], format="turtle")
    contributions, covered = [], Graph()
    for constraint in inventory["constraints"]:
        root, nodes, queue = URIRef(constraint["internal_iri"]), set(), [URIRef(constraint["internal_iri"])]
        part = Graph()
        while queue:
            node = queue.pop()
            if node in nodes:
                continue
            nodes.add(node)
            for predicate, value in graph.predicate_objects(node):
                part.add((node, predicate, value))
                if isinstance(value, (URIRef, BNode)) and (value, None, None) in graph:
                    queue.append(value)
        covered += part
        contributions.append(Contribution(constraint["key"], part, str(root), frozenset(
            str(n) for n in nodes if isinstance(n, URIRef) and str(n).startswith(namespace)), constraint["partition"]))
    reserved = [iri for iri in inventory["reserved_iris"] if not iri.startswith(namespace)]
    if set(covered) != set(graph) or composition_inventory(contributions, namespace, reserved=reserved) != inventory:
        raise ValueError("the internal Turtle and the inventory of the user message are not one document's")
    plan, error = decode_model_json(assistant)
    if error is not None or not isinstance(plan, dict):
        raise ValueError("the reply is not one composition plan")
    user_instructions = [str(text) for text in message.get("user_composition_instructions") or ()]
    if message.get("documentation") is not None and not user_instructions:
        _, dropped = unsupported_annotations(plan, inventory, message["documentation"])
        if dropped:
            raise ValueError(f"the plan has annotations no documentation supports: {dropped}")
    problems = public_name_problems(contributions, plan, namespace, user_instructions=user_instructions)
    try:
        compose_document(contributions, plan, namespace, reserved=reserved)
    except PlanRejected as rejection:
        problems = [*rejection.problems, *problems]
    if problems:
        raise ValueError(f"the plan is rejected: {problems_text(problems)}")


__all__ = ["DocumentComposerAgent", "presentation_turtle", "DOCUMENT_COMPOSER_PROMPT_FILE", "DOCUMENT_COMPOSER_PROMPT_VERSION",
           "DOCUMENT_COMPOSER_ROLE", "UNSAFE_COMPOSITION", "problems_text", "composer_demonstration_check"]
