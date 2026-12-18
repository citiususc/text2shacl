"""Contract tests for ``Agent``/``AgentState`` — no LangGraph behaviour, just shape.

    python tests/architecture/test_agent_contracts.py
"""

import ast
import dataclasses
import sys


from text2shacl.workflows import Agent, AgentState, GenerationRequest, TranslationWorkflow  # noqa: E402
from text2shacl.workflows import SupplementaryValue  # noqa: E402
from text2shacl.workflows.base import RDF_TERM_KINDS  # noqa: E402
from text2shacl.workflows import base# noqa: E402


def check(name, condition):
    print(f"{'ok  ' if condition else 'FAIL'} {name}")
    return condition


def main():
    checks = []

    checks.append(check("Agent is abstract", _is_abstract(Agent)))
    checks.append(check("TranslationWorkflow is abstract", _is_abstract(TranslationWorkflow)))
    checks.append(check("AgentState is a TypedDict with only 'request'",
                        set(AgentState.__annotations__) == {"request"}))

    # A minimal concrete Agent must be usable exactly as a LangGraph node
    # callable: one positional argument (the state), a dict back.
    class FakeAgent(Agent):
        name = "fake"

        def __call__(self, state):
            return {"request": state["request"]}

    request = GenerationRequest(constraint="x", ontology="y")
    agent = FakeAgent()
    result = agent(AgentState(request=request))
    checks.append(check("a concrete Agent is callable and returns a partial state update",
                        result == {"request": request}))

    checks.append(check("a StateGraph accepts an Agent as a node", _langgraph_smoke_test(FakeAgent)))
    checks += _supplementary_value_checks()

    ok = all(checks)
    print(f"\n{len(checks)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def _raises(error, build):
    try:
        build()
    except error:
        return True
    return False


def _supplementary_value_checks():
    """SupplementaryValue and GenerationRequest.supplementary_values: the common contract."""
    checks = []
    old = GenerationRequest(constraint="x", ontology="y", ontology_filename="o.ttl", constraint_number="R1",
                            constraint_title="t", domain_context="d", shacl_generation_guidance="g",
                            options={"generation": {}})
    checks.append(check("a request built without supplementary values works as before; the field defaults to ()",
                        old.supplementary_values == () and old.constraint == "x" and old.options == {"generation": {}}
                        and [f.name for f in dataclasses.fields(GenerationRequest)][:9]
                        == ["constraint", "ontology", "ontology_filename", "constraint_number", "constraint_title",
                            "domain_context", "shacl_generation_guidance", "options", "supplementary_values"]))
    values = [SupplementaryValue("http://example.org/status/active", "IRI"),
              SupplementaryValue("42", "LITERAL", "INTEGER"), SupplementaryValue("A-17")]
    request = GenerationRequest(constraint="x", ontology="y", supplementary_values=values)
    checks.append(check("supplementary values are kept as a tuple, in the caller's order, and survive "
                        "dataclasses.replace",
                        isinstance(request.supplementary_values, tuple) and list(request.supplementary_values) == values
                        and dataclasses.replace(request, options={"a": 1}).supplementary_values
                        == request.supplementary_values))
    checks.append(check("immutable: neither the request nor a value can be reassigned",
                        _raises(dataclasses.FrozenInstanceError, lambda: setattr(request, "supplementary_values", ()))
                        and _raises(dataclasses.FrozenInstanceError, lambda: setattr(values[0], "value", "z"))))
    checks.append(check("stable representation: equal values are equal and hash alike; AMBIGUOUS is the default kind",
                        SupplementaryValue("A-17") == SupplementaryValue("A-17", "AMBIGUOUS", None)
                        and hash(SupplementaryValue("A-17")) == hash(SupplementaryValue("A-17"))
                        and repr(values[1]) == "SupplementaryValue(value='42', rdf_term_kind='LITERAL', "
                                               "datatype='INTEGER')"))
    checks.append(check("only SupplementaryValue objects are accepted in the request (TypeError otherwise)",
                        _raises(TypeError, lambda: GenerationRequest(constraint="x", ontology="y",
                                                                     supplementary_values=[{"value": "a"}]))))
    invalid = {
        "an empty value": lambda: SupplementaryValue(""),
        "a blank value": lambda: SupplementaryValue("   "),
        "an unknown kind": lambda: SupplementaryValue("a", "URI"),
        "an IRI with a datatype": lambda: SupplementaryValue("http://x.org/a", "IRI", "STRING"),
        "the retired kind UNKNOWN": lambda: SupplementaryValue("a", "UNKNOWN"),
        "an unknown datatype": lambda: SupplementaryValue("a", "LITERAL", "FLOAT"),
    }
    refused = [label for label, build in invalid.items() if _raises(ValueError, build)]
    checks.append(check(f"invariants: refused {refused}", refused == list(invalid)))
    checks.append(check("a LITERAL may carry a datatype or none; an AMBIGUOUS value may carry one (a datatype "
                        "presupposes a literal); an IRI carries none; the kinds are IRI, LITERAL, AMBIGUOUS",
                        SupplementaryValue("x", "LITERAL").datatype is None
                        and SupplementaryValue("2026-01-01", "LITERAL", "DATE").datatype == "DATE"
                        and SupplementaryValue("2026-01-01", "AMBIGUOUS", "DATE").datatype == "DATE"
                        and SupplementaryValue("x", "IRI").datatype is None
                        and RDF_TERM_KINDS == ("IRI", "LITERAL", "AMBIGUOUS")))
    checks.append(check("the value is kept exactly (no trimming or normalisation)",
                        SupplementaryValue(" a b ").value == " a b "))
    imported = {node.module for node in ast.walk(ast.parse(open(base.__file__).read()))
                if isinstance(node, ast.ImportFrom) and node.module}
    checks.append(check("base.py depends on no system: the datatype vocabulary is its own",
                        not any(m.startswith("text2shacl") and m != "text2shacl.config.request_sections" for m in imported)
                        and base.LITERAL_DATATYPES == ("STRING", "INTEGER", "DECIMAL", "BOOLEAN", "DATE", "DATETIME")))
    return checks


def _is_abstract(cls):
    try:
        cls()
    except TypeError:
        return True
    return False


def _langgraph_smoke_test(fake_agent_cls):
    """One tiny graph proves ``Agent`` needs no adapter to be a LangGraph node."""
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(AgentState)
    graph.add_node("fake", fake_agent_cls())
    graph.add_edge(START, "fake")
    graph.add_edge("fake", END)
    app = graph.compile()

    request = GenerationRequest(constraint="x", ontology="y")
    out = app.invoke(AgentState(request=request))
    return out.get("request") == request


if __name__ == "__main__":
    main()
