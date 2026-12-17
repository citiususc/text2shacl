"""Serializer: an IntegrationResult as deterministic UTF-8 Turtle bytes, under a closed prefix policy.

Integration results come from the integrator over real artifacts (the
integrator suite's Scenario). No model, no files.

    python tests/unit/composition/test_serializer.py
"""
from tests.support.paths import ROOT as TEST_ROOT

import ast

import copy
import hashlib
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(str(TEST_ROOT), "src")

import rdflib  # noqa: E402
from rdflib import OWL, RDF, SH, XSD, BNode, Graph, Literal, URIRef  # noqa: E402

import text2shacl.composition.serializer as serializer_agent_module  # noqa: E402
import text2shacl.composition.serialization as serialization_module  # noqa: E402
from text2shacl.shacl.constraint_registry import default_constraint_registry  # noqa: E402
from text2shacl.workflows import Agent, GenerationRequest  # noqa: E402
from text2shacl.composition.serializer import SerializerAgent  # noqa: E402
from text2shacl.generation.artifact_lineage import graph_digest  # noqa: E402
from text2shacl.composition.serialization import (  # noqa: E402
    SerializationFailure,
    closed_prefix_map,
    is_prefix_name,
    serialize_document,
)
from tests.unit.composition.test_integrator import EX, NS, Scenario, card, four, integrate, rebind  # noqa: E402

CHECKS = []
REGISTRY = default_constraint_registry().namespaces
DOMAIN = {"ex": EX}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def serialize(integration, prefix="shape", namespace=NS, domain=DOMAIN, registry=REGISTRY):
    return serialize_document(integration, namespace, prefix, registry, domain)


def failure(integration, **kwargs):
    try:
        serialize(integration, **kwargs)
    except SerializationFailure as exc:
        return exc.type
    return None


def four_routes():
    return integrate(four()[0].state)["integration_result"]


def paths():
    """Two Core artifacts whose paths are blank nodes (inverse step, then a sequence)."""
    s = Scenario()
    s.compiled("C1", card("^author", "pages", low=1))
    s.compiled("C2", card("^editor", "title", low=1))
    return integrate(rebind(s.state))["integration_result"]


def reshaped(integration, seed, relabel=False):
    """The same RDF graph as a new Graph instance: triples inserted in another
    order and, optionally, every blank node renamed."""
    rng = random.Random(seed)
    labels = {}
    triples = list(integration["graph"])
    rng.shuffle(triples)
    graph = Graph()
    for triple in triples:
        graph.add(tuple(labels.setdefault(t, BNode(f"x{seed}n{len(labels)}")) if relabel and isinstance(t, BNode)
                        else t for t in triple))
    return {**integration, "graph": graph}


def request(namespace=NS, prefix=None):
    generation = {"shape_namespace": namespace, **({"shape_prefix": prefix} if prefix is not None else {})}
    return GenerationRequest(constraint="r", ontology="", options={"generation": generation})


def byte_hashes():
    return [serialize(four_routes())["byte_sha256"], serialize(paths())["byte_sha256"],
            serialize(reshaped(paths(), 3, relabel=True))["byte_sha256"]]


def main():
    agent = SerializerAgent(preferences={"domain_prefixes": DOMAIN})
    check("SerializerAgent is an Agent named serializer", isinstance(agent, Agent) and agent.name == "serializer")

    # -- a COMPLETE document ---------------------------------------------------------------------------
    integration = four_routes()
    before = (copy.deepcopy(integration["report"]), integration["graph_digest"], len(integration["graph"]),
              sorted(integration["graph"].namespaces()), set(integration["graph"]))
    result = serialize(integration)
    data = result["turtle_bytes"]
    check("COMPLETE -> SERIALIZED, bytes (not str), no reason, document_complete carried",
          result["status"] == "SERIALIZED" and isinstance(data, bytes) and result["reason"] is None
          and result["document_complete"] is True and result["integration_status"] == "COMPLETE")
    check("UTF-8, no BOM, LF line ends only, a final newline",
          data.decode("utf-8") and not data.startswith(b"\xef\xbb\xbf") and b"\r" not in data and data.endswith(b"\n"))
    check("byte_sha256: 64 lowercase hex, the SHA-256 of the bytes",
          result["byte_sha256"] == hashlib.sha256(data).hexdigest() and len(result["byte_sha256"]) == 64
          and result["byte_sha256"] == result["byte_sha256"].lower())
    check("graph_digest is the integration's (carried, not recomputed by another formula), 64 hex",
          result["graph_digest"] == integration["graph_digest"] == graph_digest(integration["graph"])
          and len(result["graph_digest"]) == 64)
    check(f"rdflib version recorded ({rdflib.__version__})", result["rdflib_version"] == rdflib.__version__ == "7.6.0")
    check(f"prefix map = the prefixes the bytes declare: standard, domain and shape ({', '.join(result['prefix_map'])})",
          result["prefix_map"] == {"ex": EX, "sh": str(SH), "shape": NS, "xsd": str(XSD)}
          and all(f"@prefix {p}: <{n}> .".encode() in data for p, n in result["prefix_map"].items()))
    check("the shape prefix names the shapes (shape:R1-C1), the domain prefix the classes (ex:Book)",
          b"shape:R1-C1 a sh:NodeShape" in data and b"sh:targetClass ex:Book" in data)
    check("unused registry namespaces are not bound (no owl, skos, prov, geo, time...)",
          not any(f"@prefix {p}:".encode() in data for p in ("owl", "skos", "prov", "geo", "geof", "time", "dcterms")))
    parsed = Graph().parse(data=data, format="turtle")
    check("the bytes parse back into the integrated graph (same digest)", graph_digest(parsed) == integration["graph_digest"])
    check("serializing modifies nothing: report, digest, triples and namespace bindings of the integration",
          (integration["report"], integration["graph_digest"], len(integration["graph"]),
           sorted(integration["graph"].namespaces()), set(integration["graph"])) == before)

    # -- determinism -----------------------------------------------------------------------------------
    variants = [serialize(reshaped(integration, seed))["turtle_bytes"] for seed in range(5)]
    check("four routes: 5 other insertion orders / Graph instances -> the same bytes",
          all(v == data for v in variants))
    check("same input twice -> same bytes", serialize(integration)["turtle_bytes"] == data)
    bnodes = paths()
    labels = {t for triple in bnodes["graph"] for t in triple if isinstance(t, BNode)}
    reference = serialize(bnodes)
    relabelled = [serialize(reshaped(bnodes, seed, relabel=True)) for seed in range(5)]
    check(f"inverse + sequence paths ({len(labels)} blank nodes): renamed blank nodes and reordered triples -> "
          f"the same bytes (to_canonical_graph)",
          len(labels) >= 4 and all(r["turtle_bytes"] == reference["turtle_bytes"] for r in relabelled))
    check("... and the same graph digest", all(graph_digest(reshaped(bnodes, s, True)["graph"]) == bnodes["graph_digest"]
                                               for s in range(5)))
    s = Scenario()
    shared = s.compiled("C1", card("^author", "pages", low=1))
    root = shared["root_shape_iri"]
    path_node = shared["graph"].value(URIRef(root + "-prop"), SH.path)
    shared["graph"].add((URIRef(root), SH.property, URIRef(root + "-alt")))
    shared["graph"].add((URIRef(root + "-alt"), RDF.type, SH.PropertyShape))
    shared["graph"].add((URIRef(root + "-alt"), SH.path, path_node))
    labelled = integrate(rebind(s.state))["integration_result"]
    reference = serialize(labelled)
    relabelled = [serialize(reshaped(labelled, seed, relabel=True))["turtle_bytes"] for seed in range(5)]
    check("a blank node referenced twice is written with a label (_:...): renamed originals -> the same bytes, "
          "because the labels written are the canonical ones",
          b"_:" in reference["turtle_bytes"] and isinstance(path_node, BNode)
          and all(r == reference["turtle_bytes"] for r in relabelled))
    seeds = {}
    for seed in ("0", "1", "12345"):
        run = subprocess.run([sys.executable, __file__, "--byte-hashes"], capture_output=True, text=True,
                             env={**os.environ, "PYTHONHASHSEED": seed})
        seeds[seed] = run.stdout.strip().splitlines()[-1] if run.returncode == 0 and run.stdout.strip() else None
    check("PYTHONHASHSEED 0, 1, 12345: the same bytes (four routes, blank node paths, relabelled) as here",
          set(seeds.values()) == {" ".join(byte_hashes())})

    # -- unicode -----------------------------------------------------------------------------------------
    s = Scenario()
    artifact = s.compiled("C1", card("author", low=1))
    artifact["graph"].add((URIRef(artifact["root_shape_iri"]), SH.message, Literal("título ñ — 書", lang="es")))
    unicode = serialize(integrate(rebind(s.state))["integration_result"])
    back = Graph().parse(data=unicode["turtle_bytes"], format="turtle")
    check("'título ñ — 書' is written as raw UTF-8 and survives Graph -> Turtle -> Graph",
          "título ñ — 書".encode("utf-8") in unicode["turtle_bytes"]
          and back.value(URIRef(artifact["root_shape_iri"]), SH.message) == Literal("título ñ — 書", lang="es"))

    # -- eligibility --------------------------------------------------------------------------------------
    s = Scenario()
    s.compiled("C1", card("author", low=1))
    s.direct("C2", critique="REJECTED", category="SEMANTIC_MISMATCH")
    s.direct("C3")
    blocked = integrate(rebind(s.state))["integration_result"]
    result = serialize(blocked)
    check("INCOMPLETE (C1, C3 approved, C2 not) -> NOT_APPLICABLE, no bytes, reason integration_incomplete: only a "
          "complete document is ever serialized; the empty graph's digest still 64 hex",
          (result["status"], result["turtle_bytes"], result["byte_sha256"], result["reason"], result["prefix_map"])
          == ("NOT_APPLICABLE", None, None, "integration_incomplete", {}) and result["graph_digest"] == "0" * 64
          and result["document_complete"] is False)
    s = Scenario()
    s.direct("C1", critique="REJECTED", category="IMPLEMENTATION_DEFECT")
    empty = integrate(rebind(s.state))["integration_result"]
    result = serialize(empty, prefix="not a prefix")
    check("nothing approved: NOT_APPLICABLE, reason integration_incomplete (the prefix configuration is not even read)",
          (result["status"], result["turtle_bytes"], result["reason"]) == ("NOT_APPLICABLE", None,
                                                                            "integration_incomplete"))

    # -- the closed prefix policy -------------------------------------------------------------------------------
    s = Scenario()
    owl_artifact = s.compiled("C1", card("author", low=1))
    owl_artifact["graph"].add((URIRef(EX + "Book"), RDF.type, OWL.Class))
    with_owl = integrate(rebind(s.state))["integration_result"]
    result = serialize(with_owl)
    check("a registry namespace the document uses is bound with the registry's prefix (owl:Class)",
          result["prefix_map"].get("owl") == str(OWL) and b"ex:Book a owl:Class" in result["turtle_bytes"])
    check("an exact duplicate (domain owl, xsd = the registry's and standard ones) collapses into one entry",
          serialize(with_owl, domain={**DOMAIN, "owl": str(OWL), "xsd": str(XSD)})["turtle_bytes"]
          == result["turtle_bytes"])
    check("same prefix, two namespaces (domain owl -> another IRI vs registry owl) -> prefix_collision",
          failure(integration, domain={**DOMAIN, "owl": "http://example.org/owl#"}) == "prefix_collision")
    check("same namespace, two prefixes (ex and lib -> one IRI) -> prefix_collision",
          failure(integration, domain={**DOMAIN, "lib": EX}) == "prefix_collision")
    check("same namespace, two prefixes (domain 'web' -> OWL's namespace) -> prefix_collision",
          failure(integration, domain={**DOMAIN, "web": str(OWL)}) == "prefix_collision")
    check("a reserved prefix rebound by the domain (sh -> elsewhere) -> invalid_prefix_configuration",
          failure(integration, domain={**DOMAIN, "sh": "http://example.org/sh#"}) == "invalid_prefix_configuration")
    check("a reserved prefix rebound by the registry (rdf -> elsewhere) -> invalid_prefix_configuration",
          failure(integration, registry={**REGISTRY, "rdf": "http://example.org/rdf#"})
          == "invalid_prefix_configuration")
    check("a malformed domain binding (prefix with a space, relative namespace) -> invalid_prefix_configuration",
          failure(integration, domain={"my ex": EX}) == failure(integration, domain={"ex": "lib#"})
          == "invalid_prefix_configuration")
    s = Scenario()
    noted = s.compiled("C1", card("author", low=1))
    noted["graph"].add((URIRef(noted["root_shape_iri"]), URIRef(EX + "note"), Literal("x")))
    unmapped = integrate(rebind(s.state))["integration_result"]
    check("a predicate namespace no prefix covers -> invalid_prefix_configuration (rdflib would invent ns1)",
          failure(unmapped, domain={}) == "invalid_prefix_configuration"
          and serialize(unmapped)["status"] == "SERIALIZED")
    check("without a domain prefix, domain IRIs used as objects are written in full (no ns1)",
          b"<http://example.org/lib#Book>" in serialize(integration, domain={})["turtle_bytes"]
          and b"ns1" not in serialize(integration, domain={})["turtle_bytes"])
    other = serialize(integration, domain={"lib": EX})
    check("two valid prefix maps: different bytes, the same semantic digest",
          other["turtle_bytes"] != data and graph_digest(Graph().parse(data=other["turtle_bytes"], format="turtle"))
          == graph_digest(Graph().parse(data=data, format="turtle")) == integration["graph_digest"])

    # -- the shape prefix and namespace -------------------------------------------------------------------------
    valid = ["shape", "s", "my-shapes.v2", "shape_1", "forma", "Ñandú"]
    check(f"valid shape prefixes accepted ({', '.join(valid)})",
          all(is_prefix_name(p) and serialize(integration, prefix=p)["status"] == "SERIALIZED" for p in valid))
    cases = {"": "invalid_shape_prefix", "1shape": "invalid_shape_prefix", "my shape": "invalid_shape_prefix",
             "sh:x": "invalid_shape_prefix", "shape.": "invalid_shape_prefix", "_x": "invalid_shape_prefix",
             "-x": "invalid_shape_prefix", "sh": "invalid_shape_prefix", "rdf": "invalid_shape_prefix",
             "xsd": "invalid_shape_prefix", "owl": "prefix_collision", "ex": "prefix_collision"}
    found = {p: failure(integration, prefix=p) for p in cases}
    check("invalid shape prefixes: empty, leading digit, space, colon, trailing dot, leading _ or -, reserved "
          "(sh, rdf, xsd) -> invalid_shape_prefix; a registry or domain prefix (owl, ex) -> prefix_collision",
          found == cases)
    check("a configured shape namespace the roots are not in -> shape_namespace_mismatch",
          failure(integration, namespace="http://example.org/other/") == "shape_namespace_mismatch")
    check("a parent namespace of the roots (roots not directly in it) -> shape_namespace_mismatch",
          failure(integration, namespace="http://example.org/") == "shape_namespace_mismatch")
    check("the shape namespace and prefix map exactly (closed_prefix_map lists the entire policy, sorted)",
          closed_prefix_map("shape", NS, REGISTRY, DOMAIN) == dict(sorted({**REGISTRY, **DOMAIN, "shape": NS}.items())))

    # -- the agent -----------------------------------------------------------------------------------------------
    state = {"request": request(), "integration_result": integration}
    update = agent(state)
    check("the agent: a partial update holding only serialization_result; same bytes as the pure function",
          set(update) == {"serialization_result"} and update["serialization_result"]["turtle_bytes"] == data)
    check("the agent reads shape_prefix from the request (default 'shape')",
          b"@prefix forma:" in agent({"request": request(prefix="forma"), "integration_result": integration})[
              "serialization_result"]["turtle_bytes"])
    update = SerializerAgent()({"request": request(), "integration_result": blocked})
    check("INCOMPLETE through the agent: a result, not an error", set(update) == {"serialization_result"}
          and update["serialization_result"]["status"] == "NOT_APPLICABLE")
    errors = [agent({"request": request(), "integration_result": None}),
              agent({"request": request(namespace=""), "integration_result": integration}),
              agent({"request": request(prefix="1x"), "integration_result": integration})]
    check("operational errors: no integration, no shape namespace -> missing_input; a bad prefix -> its type",
          [e["serialization_error"]["type"] for e in errors] == ["missing_input", "missing_input",
                                                                 "invalid_shape_prefix"]
          and all(e["serialization_result"] is None and set(e) == {"serialization_result", "serialization_error"}
                  for e in errors))

    # -- what it never does ---------------------------------------------------------------------------------------
    for module in (serialization_module, serializer_agent_module):
        source = open(module.__file__).read()
        tree = ast.parse(source)
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        serialize_calls = [c for c in calls if getattr(c.func, "attr", None) == "serialize"]
        check(f"{os.path.basename(module.__file__)}: no model, prompt, inference, LangGraph, pySHACL; "
              f"no file writes; serialize() only to bytes",
              not any((m == "text2shacl.inference" or m.startswith(("langchain", "text2shacl.inference.prompts", "text2shacl.inference.providers", "text2shacl.inference.context", "text2shacl.inference.models", "text2shacl.inference.policy", "text2shacl.inference.rate_limit",
                                    "langgraph", "pyshacl")) or "semantic_validation" in m or "semantic_ir_semantics" in m or "critic_validation" in m)
                      for m in imported)
              and not any(getattr(c.func, "id", getattr(c.func, "attr", None)) in ("open", "write_text", "write_bytes")
                          for c in calls)
              and all(not c.args and "destination" not in {k.arg for k in c.keywords} for c in serialize_calls)
              and "invoke(" not in source)

    ok = all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--byte-hashes"]:
        print(" ".join(byte_hashes()))
    else:
        main()
