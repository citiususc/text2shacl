"""COMP-COMPACT: the Document Composer receives its payload as compact JSON.

    python -B tests/unit/composition/test_composer_compact_payload.py

Contract: the payload the model reads (and that ``request_sha256`` hashes) is
``json.dumps(message, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`` — the same JSON value as before
(used ``indent=1``), only without whitespace outside strings. Nothing else changes: the system prompt,
keys, values (whitespace inside strings such as ``internal_turtle`` included), the corrective retry and the plan
cache. Accepted after a 48-call A/B replay (workspace, the recorded regression fixture, review/). Scripted model: nothing
here measures a real model.
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from tests.support.composer_models import PlanComposer  # noqa: E402
from text2shacl.shacl.annotation import annotated_turtle  # noqa: E402
from text2shacl.composition.document_composer import DocumentComposerAgent  # noqa: E402
from text2shacl.generation.direct_sparql.synthesis import sha256_text  # noqa: E402
import tests.unit.composition.test_document_presentation as P  # noqa: E402

CHECKS = []


def check(name, ok):
    CHECKS.append(bool(ok))
    print(("ok   " if ok else "FAIL ") + name)


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def run(replies=(), ontology=None, plans=None):
    c = P.conjunction('C1', 'ex:isRequired', 'sh:maxCount 1', 'sh:datatype xsd:boolean', target='ex:SecurityTerm')
    model = PlanComposer(*replies)
    agent = DocumentComposerAgent(lambda: model)
    turtle = annotated_turtle([([], c.graph)], [], {'sh': str(P.SH), 'ex': str(P.EX), 'xsd': str(P.XSD),
                                                    'rdf': str(P.RDF)})
    composition, record = agent.compose([c], 'guidance  with  spaces', P.NS, turtle, ontology=ontology, plans=plans)
    return agent, model, composition, record, c


def human(messages):
    return [m.content for m in messages if isinstance(m, HumanMessage)]


def main():
    agent, model, composition, record, c = run(ontology=P.ONTOLOGY)
    sent = human(model.calls[0])
    payload = model.payloads()[0]
    check('1. one model call, one human message, the composition is delivered',
          len(model.calls) == 1 and len(sent) == 1 and composition is not None)
    text = sent[0]
    check('2. the human message is exactly the compact JSON of the payload value (no indentation, no ", " / ": ")',
          text == compact(payload) and '\n "' not in text and '\n' not in text.replace('\\n', ''))
    check('3. same JSON value as the indent=1 rendering (keys, values, inner whitespace)',
          json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1)) == json.loads(text)
          and payload['composition_guidance'] == 'guidance  with  spaces'
          and payload['internal_turtle'].count('\n') > 3 and set(payload) == {
              'composition_guidance', 'user_composition_instructions', 'inventory', 'internal_turtle', 'documentation'})
    check('4. the system prompt is unchanged (first message is the system prompt of the prompt file)',
          isinstance(model.calls[0][0], SystemMessage)
          and model.calls[0][0].content == agent._prompt.format_messages(payload='x')[0].content)

    # The corrective retry resends the same compact payload.
    agent, model, composition, record, c = run(replies=('not json',))
    first, second = human(model.calls[0]), human(model.calls[1])
    check('5. a corrective retry keeps the compact payload as its first human message',
          len(model.calls) == 2 and first[0] == second[0] == compact(model.payloads()[0]) and composition is not None)

    # The plan cache is keyed by the compact request and reuses an accepted plan without a model call.
    plans = {}
    agent, model, composition, record, c = run(plans=plans)
    key = sha256_text(agent.prompt_sha256 + "\n" + human(model.calls[0])[0])
    check('6. the accepted plan is cached under SHA(prompt identity + compact payload)', list(plans) == [key])
    agent2, model2, composition2, record2, _ = run(plans=copy.deepcopy(plans))
    check('7. the same request reuses the cached plan: no model call, reused_plan recorded',
          model2.calls == [] and record2.get('reused_plan') == key and composition2 is not None)

    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, {'all passed' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
