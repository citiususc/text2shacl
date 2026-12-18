"""The few_shot workflow and its demonstration sets: loading and validation, injection per agent contract,
zero-shot records, the benchmark's per-ontology selection, and full staying zero-shot. Offline, scripted models.

    python tests/integration/workflows/test_few_shot_workflow.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import copy
import hashlib
import json
from pathlib import Path

from tests.support.workflow import CHECKS, CORE, SELECTOR_ROLE, Run, check
from text2shacl.config import RunConfigError, parse_run_config
from text2shacl.config.resolved import resolved_config
from text2shacl.composition.document_composer import DOCUMENT_COMPOSER_ROLE
from text2shacl.inference.calls import provenance as call_provenance
from text2shacl.inference.chat_template import MULTI_SYSTEM, SINGLE_SYSTEM, adapt_messages
from text2shacl.understanding.context.consultation import OFFER_INSTRUCTIONS
from text2shacl.understanding.linking.agent import LINKER_CONTEXT_PROMPT_VERSION, LINKER_PROMPT_VERSION
from text2shacl.understanding.linking.factory import LINKER_ROLE
from text2shacl.understanding.target_selection.selector import TARGET_SELECTOR_INSTRUCTIONS
from text2shacl.workflows import available_systems, create_system
from text2shacl.workflows.few_shot import (DEMONSTRABLE_AGENTS, DEMONSTRATION_HEADER, NOT_DEMONSTRABLE,
                                           FewShotWorkflow, load_demonstrations, with_demonstration)
from text2shacl.workflows.full.workflow import _MODEL_COMPONENTS

ROOT = Path(TEST_ROOT)
FILE = ROOT / "evaluation" / "nl2shacl" / "nl2shacl-demonstrations.json"
DATA = FILE.read_bytes()
DOCUMENT = json.loads(DATA)
SUBSETS = ("chemrof", "dbpedia", "dcat", "epo", "invoice", "snik")
BASE = {"input": {"constraint": "Every Book must have an author.", "ontology": "<urn:a> <urn:b> <urn:c> ."},
        "inference": {"backend": "databricks", "model": "gpt-oss-120b"}}  # never called: models are given


def load(document=None, set_key="dbpedia"):
    text = json.dumps(document) if document is not None else DATA.decode()
    return load_demonstrations(text, path=str(FILE), sha256=hashlib.sha256(text.encode()).hexdigest(),
                               set_key=set_key)


def refused(document, set_key="dbpedia"):
    return refusal(document, set_key) is not None


def refusal(document, set_key="dbpedia"):
    """The loader's refusal message for ``document`` (None: it loads)."""
    try:
        load(document, set_key)
    except RunConfigError as exc:
        return str(exc)
    return None


def content(message):
    return message["content"] if isinstance(message, dict) else message.content


def role(message):
    return message["role"] if isinstance(message, dict) else message.type


# -- the sets ------------------------------------------------------------------------------------------------

def demonstration_sets():
    check("one set per NL2SHACL ontology, every set loads and validates",
          tuple(sorted(DOCUMENT["sets"])) == SUBSETS and all(load(set_key=k).key == k for k in SUBSETS))
    check("AFC09: the file and every demonstration are scientifically approved (the approved freeze; previously "
          "PENDING_SCIENTIFIC_APPROVAL), and the file records it",
          DOCUMENT["status"] == "SCIENTIFICALLY_APPROVED"
          and all(d["status"] == "SCIENTIFICALLY_APPROVED" for k in SUBSETS for d in DOCUMENT["sets"][k]
                  ["demonstrations"])
          and "Not scientifically approved" not in DOCUMENT["description"]
          and "Scientifically approved" in DOCUMENT["description"])
    reserved = {k: DOCUMENT["sets"][k]["ontology"]["reserved_case_id"] for k in SUBSETS}
    check("each set comes from its own ontology's reserved one-shot example only",
          reserved == {"chemrof": "chemrof-74", "dbpedia": "dbpedia-10", "dcat": "dcat-20", "epo": "epo-50",
                       "invoice": "invoice-79", "snik": "snik-8"}
          and all(d["source_case_id"] == reserved[k] for k in SUBSETS
                  for d in DOCUMENT["sets"][k]["demonstrations"]))
    descriptions = ROOT / "external" / "nl2shacl" / "dataset"
    if descriptions.is_dir():  # ids only: the descriptions files' order (never a reference SHACL)
        held_out = set()
        for subset in SUBSETS:
            ids = [json.loads(line)["id"] for line in
                   (descriptions / f"{subset}-dataset" / f"{subset}-descriptions.jsonl").read_text().splitlines()
                   if line.strip()]
            held_out.add(ids[-1])
        check("the reserved examples are exactly the held-out one-shot ids (each subset's last description), so "
              "disjoint from the 234 evaluated cases", held_out == set(reserved.values()))
    else:
        print("not run: the dataset is not available; the reserved ids were not compared with the held-out ones")
    demonstrations = [d for k in SUBSETS for d in DOCUMENT["sets"][k]["demonstrations"]]
    per_agent = {agent: sorted(k for k in SUBSETS for d in DOCUMENT["sets"][k]["demonstrations"] if d["agent"] == agent)
                 for agent in DEMONSTRABLE_AGENTS}
    check(f"32 demonstrations (ABF01: the chemrof Grounder added), every one validated on loading by its agent's own "
          f"contract checks: {({a: len(v) for a, v in per_agent.items()})}",
          len(demonstrations) == 32 and {a: len(v) for a, v in per_agent.items()} == {
              "requirement_decomposer": 6, "ontology_mention_extractor": 6, "ontology_linker": 6,
              "ontology_target_selector": 6, "semantic_grounder": 5, "document_composer": 3}
          and sum(len(load(set_key=k).demonstrations) for k in SUBSETS) == 32)
    check("one demonstration per agent and call purpose in each set (no list, ranking or retrieval)",
          all(len({(d["agent"], d["purpose"]) for d in DOCUMENT["sets"][k]["demonstrations"]})
              == len(DOCUMENT["sets"][k]["demonstrations"]) for k in SUBSETS))
    understanding = [d for d in demonstrations if d["agent"] != "document_composer"]
    check("no Understanding demonstration carries SHACL or an IRI in its reply (references are the input's refs)",
          not any("sh:" in d["assistant"] or "http" in d["assistant"] for d in understanding))
    check("no Document Composer demonstration writes a shape: its reply is an organization plan (names, sources, "
          "annotations, sections), never Turtle",
          all("@prefix" not in d["assistant"] and "sh:NodeShape" not in d["assistant"]
              and set(json.loads(d["assistant"])) >= {"node_shapes", "sections"}
              for d in demonstrations if d["agent"] == "document_composer"))
    omitted = {k: set(load(set_key=k).omitted) for k in SUBSETS}
    check(f"an agent a set deliberately omits says why: {omitted}",
          omitted == {"chemrof": {"document_composer"}, "dbpedia": set(),
                      "dcat": {"document_composer"}, "epo": set(), "invoice": set(),
                      "snik": {"semantic_grounder", "document_composer"}}
          and all(reason.strip() for k in SUBSETS for reason in load(set_key=k).omitted.values()))
    check("ABF01: every demonstration was captured with the benchmark's hybrid retrieval (the file says so; every "
          "Linker input carries semantic signals)",
          "hybrid retrieval" in DOCUMENT["description"] and DOCUMENT["format"] == "text2shacl-demonstrations/2"
          and all(any(s["method"] == "semantic" for c in json.loads(d["user"][d["user"].index("INPUT\n") + 6:]
                                                                     if "INPUT\n" in d["user"] else d["user"])
                       ["candidates"] for s in c["retrieval_signals"])
                  for d in demonstrations if d["agent"] == "ontology_linker"))
    check("ABR02: the dcat-20 set has its whole decomposition (33 constraints, the exclusions with their reasons)",
          len(json.loads(next(d for d in DOCUMENT["sets"]["dcat"]["demonstrations"]
                              if d["agent"] == "requirement_decomposer")["assistant"])["constraints"]) == 33)


def loader_refusals():
    broken = {
        "another format": {**DOCUMENT, "format": "x/1"},
        "an agent without a demonstration contract": _with(lambda d: d.update(agent="corrector")),
        "another prompt version": _with(lambda d: d.update(prompt_version="requirement-decomposer-prompt/0")),
        "a reply that is not JSON": _with(lambda d: d.update(assistant="not json")),
        "a missing field": _with(lambda d: d.pop("ambiguities")),
        "two demonstrations for one agent": _with(None, duplicate=True),
        "an agent both demonstrated and omitted": _with(None, omit=True),
    }
    results = {name: refused(document) for name, document in broken.items()}
    check(f"configuration errors are refused, never a silent zero-shot: {results}", all(results.values()))
    contract = {
        "a decomposition its reader refuses (no constraint and no exclusion)":
            _with_agent("requirement_decomposer", lambda d: d.update(assistant='{"constraints": []}')),
        "a mention-extraction input its builder would not render (changed scope)":
            _with_agent("ontology_mention_extractor", lambda d: d.update(user=d["user"].replace("book", "volume", 1))),
        "a mention whose text is not in the constraint":
            _with_agent("ontology_mention_extractor", lambda d: d.update(assistant=d["assistant"].replace(
                '"text": "book"', '"text": "novel"', 1))),
        "a link to a candidate the input does not offer":
            _with_agent("ontology_linker", lambda d: d.update(assistant=json.dumps(
                {**json.loads(d["assistant"]), "candidate_ref": "K99"}))),
        "a Linker input that is not its request's message":
            _with_agent("ontology_linker", lambda d: d.update(user=d["user"].replace(
                ',"candidate_search":', ',"note":null,"candidate_search":', 1))),
        "a target the input does not offer":
            _with_agent("ontology_target_selector", lambda d: d.update(assistant=d["assistant"].replace(
                '"T1"', '"T9"'))),
        "a grounding with an unknown status":
            _with_agent("semantic_grounder", lambda d: d.update(assistant=d["assistant"].replace(
                '"GROUNDED"', '"MAYBE"'))),
    }
    results = {name: refused(document) for name, document in contract.items()}
    check(f"a demonstration its agent's own contract refuses is a configuration error: {results}",
          all(results.values()) and all(document != DOCUMENT for document in contract.values()))
    grounder_and_composer_contracts()
    check("a set the file does not hold is refused (never another ontology's set instead)",
          refused(None, set_key="wikidata"))
    check("a file of several sets needs the set named", refused(None, set_key=None))


def grounder_and_composer_contracts():
    """ABF03: the Semantic Grounder's demonstration is judged with the input its call was given (agent_input) by the
    agent's own reader, and the Document Composer's by the agent's own acceptance of a plan; each refusal for its own
    reason (the message names it), every set's demonstrations loading."""
    def ground(change):
        return _with_agent("semantic_grounder", change)

    def compose(change, set_key="dbpedia"):
        return _with_agent("document_composer", change, set_key)

    def payload(change):
        def edit(d):
            message = json.loads(d["user"][d["user"].index("INPUT\n") + 6:]) if "INPUT\n" in d["user"] \
                else json.loads(d["user"])
            change(message)
            d["user"] = json.dumps(message, ensure_ascii=False)
        return edit

    def internal_named(d):
        plan = json.loads(d["assistant"])
        plan["node_shapes"][0]["name"] = "C1"
        d["assistant"] = json.dumps(plan)

    def unsupported(d):
        plan = json.loads(d["assistant"])
        plan["node_shapes"][0].setdefault("annotations", []).append(
            {"predicate": "sh:description", "value": "A statement no documentation makes.", "language": "en"})
        d["assistant"] = json.dumps(plan)

    def property_shape_left_out(d):
        plan = json.loads(d["assistant"])
        plan["node_shapes"][0]["property_shapes"].pop()
        d["assistant"] = json.dumps(plan)

    def retrieve(d):
        d["assistant"] = json.dumps({"status": "RETRIEVE_MORE_CONTEXT", "question": "DOMAIN_RANGE",
                                     "term_refs": ["A2"], "detail": "what the title's domain is"})

    def other_constraint(d):
        d["agent_input"]["grounding_input"]["constraint"]["text"] += " Also an author."

    cases = {
        "a Grounder demonstration without the input its call was given": (
            ground(lambda d: d.pop("agent_input")), "needs agent_input"),
        "agent_input on an agent whose reader does not need it": (
            _with_agent("requirement_decomposer", lambda d: d.update(agent_input={})), "has no agent_input"),
        "an agent_input that is not the Grounder's own (an unknown field)": (
            ground(lambda d: d["agent_input"].update(note=None)), "grounding_input, evidence"),
        "an agent_input its message builder renders as another message than the demonstration's": (
            ground(other_constraint), "own rendering of its agent_input"),
        "a grounding naming a term its agent_input does not authorize": (
            ground(lambda d: d.update(assistant=d["assistant"].replace('"A2"', '"A99"'))), "reader refuses"),
        "a Grounder demonstration asking for more context instead of deciding": (
            ground(retrieve), "never a request for more context"),
        "a composition plan that leaves a property shape out": (
            compose(property_shape_left_out), "the plan is rejected"),
        "a composition plan with an annotation no documentation supports": (
            compose(unsupported), "no documentation supports"),
        "a composition plan naming a shape by an internal identifier": (compose(internal_named), "rejected"),
        "a Composer message whose inventory is not its internal Turtle's": (
            compose(payload(lambda m: m["inventory"]["constraints"].pop())), "not one document's"),
        "a Composer message whose internal Turtle has a triple no constraint reaches": (
            compose(payload(lambda m: m.update(internal_turtle=m["internal_turtle"]
                                               + "\n<urn:x:stray> <urn:x:p> <urn:x:o> ."))), "not one document's"),
    }
    reasons = {name: refusal(document) for name, (document, _) in cases.items()}
    check(f"ABF03: grounder and composer demonstrations their agents refuse are refused, each for its own reason: "
          f"{ {name: (reason or 'LOADED')[-90:] for name, reason in reasons.items()} }",
          all(reasons[name] is not None and expected in reasons[name] for name, (_, expected) in cases.items()))
    grounder_offer_contract()
    grounders = [d for k in SUBSETS for d in DOCUMENT["sets"][k]["demonstrations"] if d["agent"] == "semantic_grounder"]
    check("ABF03: every Grounder demonstration carries its call's agent_input, no other agent's does",
          all(set(d.get("agent_input") or ()) == {"grounding_input", "evidence", "domain_context", "final_attempt"}
              for d in grounders)
          and not any("agent_input" in d for k in SUBSETS for d in DOCUMENT["sets"][k]["demonstrations"]
                      if d["agent"] != "semantic_grounder"))


def grounder_offer_contract():
    """A Grounder demonstration's user message is exactly the agent's own rendering of its agent_input, or that
    rendering followed only by the Ontology Context offer the agent itself makes for that call (rebuilt by the real
    ``ground_constraint``); any other text after the rendering, or an altered offer, is refused."""
    offer_start = "\n\n" + OFFER_INSTRUCTIONS[:60]

    def rendering_only(d):
        d["user"] = d["user"][:d["user"].index(offer_start)]

    def offer_of(d):
        return d["user"][d["user"].index(offer_start):]

    loads = {}
    for set_key in SUBSETS:
        if any(d["agent"] == "semantic_grounder" for d in DOCUMENT["sets"][set_key]["demonstrations"]):
            loads[f"{set_key}: rendering and the agent's own offer (as stored)"] = refusal(None, set_key) is None
            loads[f"{set_key}: rendering only (no offer)"] = refusal(
                _with_agent("semantic_grounder", rendering_only, set_key), set_key) is None
    check(f"AFC02: a Grounder message that is exactly the rendering, or the rendering and the agent's own Ontology "
          f"Context offer, loads: {loads}", len(loads) == 10 and all(loads.values()))
    cases = {
        "an arbitrary text after the rendering instead of the offer": lambda d: d.update(
            user=d["user"][:d["user"].index(offer_start)] + "\n\nNOTE: the reference shape uses sh:BlankNode."),
        "an arbitrary text after the agent's own offer": lambda d: d.update(
            user=d["user"] + "\n\nNOTE: the reference shape uses sh:BlankNode."),
        "an offer with its instructions altered": lambda d: d.update(
            user=d["user"].replace("at most one request", "at most three requests", 1)),
        "an offer with an operation the agent does not offer": lambda d: d.update(
            user=d["user"].replace("\nCONTEXT OPERATIONS\n", "\nCONTEXT OPERATIONS\nread_gold(path!: str)\n", 1)),
        "an offer without its role note": lambda d: d.update(
            user=d["user"].replace("You decide the condition over the A<n> only.", "", 1)),
        "the offer of a final attempt (which makes none)": lambda d: d["agent_input"].update(final_attempt=True),
        "the offer twice": lambda d: d.update(user=d["user"] + offer_of(d)),
        "the offer with a single line break": lambda d: d.update(
            user=d["user"].replace(offer_start, offer_start[1:], 1)),
    }
    reasons = {name: refusal(_with_agent("semantic_grounder", change)) for name, change in cases.items()}
    check(f"AFC02: a Grounder message with anything but the agent's own offer after its rendering is refused: "
          f"{ {name: (reason or 'LOADED')[-80:] for name, reason in reasons.items()} }",
          all(reason is not None and "own rendering of its agent_input" in reason for reason in reasons.values()))
    check("AFC02: the stored Grounder demonstrations are the rendering followed by an offer (each case above changes "
          "the message or the input)",
          all(_with_agent("semantic_grounder", change) != DOCUMENT for change in cases.values()))


def _with_agent(agent, change, set_key="dbpedia"):
    document = copy.deepcopy(DOCUMENT)
    change(next(d for d in document["sets"][set_key]["demonstrations"] if d["agent"] == agent))
    return document


def _with(change, duplicate=False, omit=False):
    document = copy.deepcopy(DOCUMENT)
    demos = document["sets"]["dbpedia"]["demonstrations"]
    if change:
        change(demos[0])
    if duplicate:
        demos.append(copy.deepcopy(demos[0]))
    if omit:
        document["sets"]["dbpedia"]["omitted"] = {"requirement_decomposer": "test"}
    return document


# -- the workflow ----------------------------------------------------------------------------------------------

def injection():
    demos = load(set_key="dbpedia")
    full, few = Run(CORE), Run(CORE)
    full.go()
    system = FewShotWorkflow(None, models=few.models, run_id_factory=lambda: few.run_id,
                             ontology_linker_runner_factory=few.linker_factory)
    system.use_demonstrations(demos)
    few.result, few.state = system.generate_with_state(few.request)
    decomposer = few.models["decomposer"].calls[0]
    plain = full.models["decomposer"].calls[0]
    check("the decomposer gets its system instructions, then the demonstration exchange, then the current input "
          "unchanged and last", [role(m) for m in decomposer] == [role(m) for m in plain[:-1]] + ["human", "ai", "human"]
          and content(decomposer[-1]) == content(plain[-1])
          and content(decomposer[-3]).startswith(DEMONSTRATION_HEADER)
          and content(decomposer[-2]) == demos.demonstrations[0]["assistant"])
    selector, plain = few.models[SELECTOR_ROLE].calls[0], full.models[SELECTOR_ROLE].calls[0]
    check("the Target Selector gets its own demonstration as an earlier exchange (role/content messages)",
          [role(m) for m in selector] == ["system", "user", "assistant", "user"] and selector[-1] == plain[-1]
          and selector[0] == plain[0] and selector[0]["content"] == TARGET_SELECTOR_INSTRUCTIONS)
    grounder, plain = few.models["grounder"].calls[0], full.models["grounder"].calls[0]
    lead = sum(1 for m in plain if role(m) == "system")
    check("the Semantic Grounder gets its demonstration after its system instructions, then its own INPUT and "
          "ONTOLOGY CONTEXT messages unchanged and last",
          [content(m) for m in grounder] == [content(m) for m in plain[:lead]]
          + [DEMONSTRATION_HEADER + demo_of(demos, "semantic_grounder")["user"],
             demo_of(demos, "semantic_grounder")["assistant"]] + [content(m) for m in plain[lead:]])
    probe = object()
    check("every role without a demonstration in the set keeps its own model: its calls are exactly full's",
          all(system._role_model(r, probe, None) is probe for r in NOT_DEMONSTRABLE)
          and system._role_model(DOCUMENT_COMPOSER_ROLE, probe, None) is not probe)
    counts = {r: (len(full.models[r].calls), len(few.models[r].calls)) for r in full.models}
    check(f"no extra model call: every role is called as often as in full ({counts})",
          all(a == b for a, b in counts.values()))
    usage = few.state["budget_usage"]
    check(f"the budget accounting counts the same calls, per run and per constraint: a demonstration is part of its "
          f"call, never a call ({usage['run']})", usage == full.state["budget_usage"] and usage["run"]["model_calls"])
    check("the demonstrations change no decision here: the same document as full",
          few.result.valid and few.result.shape == full.result.shape)
    record = few.result.details["few_shot"]
    check("the result records the set, the file's hash, each agent's demonstration and prompt version",
          record["set"] == "dbpedia" and record["file_sha256"] == hashlib.sha256(DATA).hexdigest()
          and record["agents"]["requirement_decomposer"]["demonstration"] == "dbpedia.decomposer"
          and record["status"] == "SCIENTIFICALLY_APPROVED")
    check("every agent run zero-shot is recorded with its reason; the injections are counted per agent",
          "grounder" not in record["zero_shot"] and "critic_review" in record["zero_shot"]
          and all(record["zero_shot"][r] == NOT_DEMONSTRABLE[r] for r in NOT_DEMONSTRABLE)
          and record["injections"].get("requirement_decomposer") == {"dbpedia.decomposer": 1}
          and record["injections"].get("ontology_target_selector") == {"dbpedia.target_selector": 1}
          and record["injections"].get("semantic_grounder") == {"dbpedia.grounder": 1})
    dcat = FewShotWorkflow(None, models=Run(CORE).models)
    dcat.use_demonstrations(load(set_key="dcat"))
    details = dcat._workflow_details({"run_id": None})["few_shot"]
    check("an agent the set omits runs zero-shot with the set's reason",
          details["zero_shot"][DOCUMENT_COMPOSER_ROLE] == load(set_key="dcat").omitted["document_composer"])
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    demo = demos.demonstrations[1]
    check("the exchange goes after every leading system message, the input stays apart and last",
          [m["role"] for m in with_demonstration(messages, demo)] == ["system", "user", "assistant", "user"]
          and with_demonstration(messages, demo)[-1] == messages[-1])


def demo_of(demonstrations, agent):
    return next(d for d in demonstrations.demonstrations if d["agent"] == agent)


class Recording:
    """A model that records what it is sent."""

    def __init__(self):
        self.sent = []

    def invoke(self, messages, *args, **kwargs):
        self.sent.append(list(messages))
        return "{}"


def mechanism():
    """The binding by prompt version and purpose, the other purposes zero-shot and counted, the chat template
    profiles, and no demonstration outside few_shot."""
    demos = load(set_key="dbpedia")
    system = FewShotWorkflow(None, models={"default": object()})
    system.use_demonstrations(demos)
    system._current_run = "run-m"
    model = Recording()
    linker = system._role_model(LINKER_ROLE, model, None)
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "INPUT\n{}"}]
    calls = (("main call", LINKER_CONTEXT_PROMPT_VERSION, None), ("revision", LINKER_CONTEXT_PROMPT_VERSION,
             "link_revision"), ("best-effort", "best-effort-link-choice-prompt/2", "best_effort_link"),
             ("no context", LINKER_PROMPT_VERSION, None))
    for _, version, purpose in calls:
        with call_provenance.prompt(version, purpose=purpose):
            linker.invoke(messages)
    shown = [len(sent) == 4 and content(sent[1]).startswith(DEMONSTRATION_HEADER) for sent in model.sent]
    check(f"the Linker's demonstration is given to its main call only (the benchmark's context prompt): {shown}",
          shown == [True, False, False, False] and model.sent[1:] == [messages] * 3)
    log = system._log("run-m")
    check(f"the Linker's other purposes run zero-shot and are counted ({log.zero_shot_calls})",
          log.zero_shot_calls.get(LINKER_ROLE) == {f"{LINKER_CONTEXT_PROMPT_VERSION}:link_revision": 1,
                                                    "best-effort-link-choice-prompt/2:best_effort_link": 1,
                                                    f"{LINKER_PROMPT_VERSION}:None": 1}
          and log.injected.get("ontology_linker") == {"dbpedia.linker": 1})
    grounder = system._role_model("grounder", Recording(), None)
    with call_provenance.prompt(demo_of(demos, "semantic_grounder")["prompt_version"], purpose="completeness"):
        grounder.invoke(messages)
    check("the Grounder's completeness follow-up (its own purpose) runs zero-shot",
          grounder._model.sent == [messages] and log.zero_shot_calls.get("grounder"))
    decomposer = [{"role": "system", "content": f"S{n}"} for n in range(4)] + [{"role": "user", "content": "R"}]
    rendered = {}
    for agent in DEMONSTRABLE_AGENTS:
        exchange = with_demonstration(decomposer, demo_of(demos, agent))
        single = adapt_messages(exchange, SINGLE_SYSTEM)
        rendered[agent] = ([m["role"] for m in single] == ["system", "user", "assistant", "user"]
                           and single[0]["content"] == "\n\n".join(f"S{n}" for n in range(4))
                           and adapt_messages(exchange, MULTI_SYSTEM) is exchange)
    check(f"offline chat template rendering: under single_system the leading system messages merge and the "
          f"demonstration stays a user/assistant exchange before the input; multi_system sends it as built "
          f"({rendered})", all(rendered.values()))
    others = {}
    for name in available_systems():
        if name == "few_shot":
            continue
        built = create_system(name, models={"default": object()})
        probe = object()
        others[name] = (not getattr(built, "accepts_demonstrations", False)
                        and all(built._role_model(contract[0], probe, None) is probe
                                for contract in DEMONSTRABLE_AGENTS.values()))
    check(f"full and every ablation give no demonstration: each role keeps its own model ({others})",
          all(others.values()) and set(others) == set(available_systems()) - {"few_shot"})


def configuration():
    few = parse_run_config({**BASE, "system": {"name": "few_shot", "demonstrations": {
        "file": str(FILE), "set": "snik"}}}, base_dir=".")
    system = create_system("few_shot", few, models={"default": object()})
    check("system.demonstrations builds the few_shot workflow with the named set",
          isinstance(system, FewShotWorkflow) and system.demonstration_set.key == "snik"
          and few.system.demonstrations.sha256 == hashlib.sha256(DATA).hexdigest())
    check("the resolved configuration records the demonstrations file, its hash and its set",
          resolved_config(few)["system"]["demonstrations"] == {"file": str(FILE),
                                                               "sha256": hashlib.sha256(DATA).hexdigest(),
                                                               "set": "snik"})
    full = parse_run_config({**BASE}, base_dir=".")
    check("full's resolved configuration is unchanged: no demonstrations key",
          "demonstrations" not in resolved_config(full)["system"] and full.system.demonstrations is None)
    outcomes = {}
    for name in ("full", "without_decomposer"):
        try:
            create_system(name, parse_run_config({**BASE, "system": {"name": name, "demonstrations": {
                "file": str(FILE), "set": "snik"}}}, base_dir="."), models={"default": object()})
            outcomes[name] = False
        except RunConfigError:
            outcomes[name] = True
    check(f"full (zero-shot) and every other workflow refuse demonstrations: {outcomes}", all(outcomes.values()))
    try:
        create_system("few_shot", parse_run_config({**BASE, "system": {"name": "few_shot"}}, base_dir="."),
                      models={"default": object()})
        missing = False
    except RunConfigError:
        missing = True
    check("few_shot without demonstrations is refused", missing)
    try:
        parse_run_config({**BASE, "system": {"name": "few_shot", "demonstrations": {"file": "missing.json"}}},
                         base_dir=".")
        absent = False
    except RunConfigError:
        absent = True
    check("a demonstrations file that does not exist is a configuration error", absent)
    try:
        create_system("few_shot", parse_run_config({**BASE, "system": {"name": "few_shot", "interaction_mode": "hitl",
                      "demonstrations": {"file": str(FILE), "set": "snik"}}}, base_dir="."),
                      models={"default": object()})
        hitl = False
    except RunConfigError:
        hitl = True
    check("few_shot is automatic only", hitl)


def benchmark_selection():
    from evaluation.nl2shacl import runner
    from evaluation.nl2shacl.config import case_run_config, load_benchmark_config
    config = load_benchmark_config()
    few = runner._with_system(config, "few_shot", FILE)
    per_case = {subset: case_run_config(few, constraint="A book must have a title.", ontology=BASE["input"]
                                        ["ontology"], subset=subset).system.demonstrations.set for subset in SUBSETS}
    check("the benchmark gives each case its own ontology's set", per_case == {s: s for s in SUBSETS})
    identity = runner.demonstrations_identity(few)
    check("the run identity records the demonstrations file (repository-relative) and its hash",
          identity == {"file": "evaluation/nl2shacl/nl2shacl-demonstrations.json",
                       "sha256": hashlib.sha256(DATA).hexdigest(), "set": "per subset"})
    errors = []
    for system, demonstrations in (("few_shot", None), ("full", FILE)):
        try:
            runner._with_system(config, system, demonstrations)
            errors.append(False)
        except runner.RunError:
            errors.append(True)
    check("few_shot needs demonstrations, and only it takes them", all(errors))
    ablation = runner._with_system(config, "without_correction", None)
    check("an ablation is selected by --system; the frozen configuration itself is unchanged",
          ablation.system_name == "without_correction" and config.system_name == "full"
          and ablation.file_sha256 == config.file_sha256 and runner.demonstrations_identity(ablation) is None)
    labels = {name: runner._with_system(config, name, FILE if name == "few_shot" else None).system_label
              for name in ("full", "few_shot", "without_correction", "without_understanding")}
    check(f"the system label follows --system (manifest, resume identity, official evaluation files): a workflow other than full never carries full's label ({labels})",
          labels["full"] == config.system_label == runner._with_system(config, None, None).system_label
          and all(labels[n] == f"{config.system_label}-{n}" for n in labels if n != "full")
          and config.benchmark["system_label"] == config.system_label)
    import tempfile
    text = (ROOT / "evaluation" / "nl2shacl" / "nl2shacl.yaml").read_text(encoding="utf-8")
    yaml_labels = {}
    with tempfile.TemporaryDirectory() as folder:
        for name in ("without_decomposer", "without_semantic_ir"):
            path = Path(folder) / f"{name}.yaml"
            path.write_text(text.replace("  system:\n    name: full\n", f"  system:\n    name: {name}\n", 1),
                            encoding="utf-8")
            chosen = load_benchmark_config(path)
            yaml_labels[name] = (chosen.system_name, runner._with_system(chosen, None, None).system_label)
        path = Path(folder) / "labelled.yaml"
        path.write_text(text.replace("  system:\n    name: full\n", "  system:\n    name: without_correction\n", 1)
                        .replace("system_label: text2shacl-full-ontology ",
                                 "system_label: text2shacl-full-ontology-without_correction ", 1), encoding="utf-8")
        labelled = runner._with_system(load_benchmark_config(path), None, None).system_label
    check(f"ABF04: a workflow chosen by the configuration file (system.name), not --system, is labelled by its name "
          f"too, never as full; a label that already names it is kept ({yaml_labels}, {labelled})",
          all(chosen == name and label == f"{config.system_label}-{name}"
              for name, (chosen, label) in yaml_labels.items())
          and labelled == f"{config.system_label}-without_correction")
    try:
        runner.RunOptions(run_id="x", system="without_everything")
        unknown = False
    except ValueError:
        unknown = True
    check("an unknown --system is refused", unknown)


def demonstrable_contracts():
    check("demonstrations exist for the six LLM agents the reserved cases give a legitimate input (ABR01)",
          set(DEMONSTRABLE_AGENTS) == {"requirement_decomposer", "ontology_mention_extractor", "ontology_linker",
                                       "ontology_target_selector", "semantic_grounder", "document_composer"})
    roles = {contract[0] for contract in DEMONSTRABLE_AGENTS.values()}
    check("every LLM role of full has a demonstration contract or a concrete zero-shot reason, never both (AB14)",
          roles | set(NOT_DEMONSTRABLE) == set(_MODEL_COMPONENTS) and not roles & set(NOT_DEMONSTRABLE)
          and all(len(reason) > 40 for reason in NOT_DEMONSTRABLE.values()))


def main():
    demonstration_sets()
    loader_refusals()
    injection()
    mechanism()
    configuration()
    benchmark_selection()
    demonstrable_contracts()
    failed = len(CHECKS) - sum(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    assert not failed


if __name__ == "__main__":
    main()
