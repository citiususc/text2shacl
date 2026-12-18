"""The Validator's property-path walk (``_path_blank_nodes``) on cyclic RDF lists.

A cyclic ``rdf:rest`` (or ``rdf:first``) chain is rejected with an explicit diagnostic, and the walk always terminates.
Valid paths are unchanged: sequences, inverse paths inside them, a list shared by two property shapes (legitimate
reuse, not a cycle) and long lists (no arbitrary length limit). Every case runs in its own subprocess with a timeout,
so a regression can never hang the suite.

    python tests/unit/shacl/test_path_list_cycles.py
"""
from tests.support.paths import ROOT as TEST_ROOT
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = TEST_ROOT / "src"
TIMEOUT = 30
CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(("ok   " if condition else "FAIL ") + name, flush=True)


CASE = r'''
import json, sys
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF, SH
from text2shacl.generation.validation import validator as v

EX = "http://example.org/"
case = sys.argv[2]
g = Graph()
root, prop = URIRef(EX + "S"), URIRef(EX + "S-p")
g.add((root, RDF.type, SH.NodeShape)); g.add((root, SH.targetClass, URIRef(EX + "Book")))
g.add((root, SH.property, prop)); g.add((prop, RDF.type, SH.PropertyShape)); g.add((prop, SH.minCount, Literal(1)))
cells = [BNode(f"c{i}") for i in range(3)]
a, b = cells[0], cells[1]
if case == "valid_sequence":
    g.add((prop, SH.path, a)); g.add((a, RDF.first, URIRef(EX + "author"))); g.add((a, RDF.rest, b))
    g.add((b, RDF.first, URIRef(EX + "age"))); g.add((b, RDF.rest, RDF.nil))
elif case == "inverse_in_sequence":
    inv = BNode("inv")
    g.add((prop, SH.path, a)); g.add((a, RDF.first, inv)); g.add((inv, SH.inversePath, URIRef(EX + "wrote")))
    g.add((a, RDF.rest, b)); g.add((b, RDF.first, URIRef(EX + "age"))); g.add((b, RDF.rest, RDF.nil))
elif case == "shared_list":
    other = URIRef(EX + "S-q")
    g.add((root, SH.property, other)); g.add((other, RDF.type, SH.PropertyShape)); g.add((other, SH.maxCount, Literal(3)))
    g.add((prop, SH.path, a)); g.add((other, SH.path, a))
    g.add((a, RDF.first, URIRef(EX + "author"))); g.add((a, RDF.rest, b))
    g.add((b, RDF.first, URIRef(EX + "age"))); g.add((b, RDF.rest, RDF.nil))
elif case == "shared_tail":
    other, c = URIRef(EX + "S-q"), cells[2]
    g.add((root, SH.property, other)); g.add((other, RDF.type, SH.PropertyShape)); g.add((other, SH.maxCount, Literal(3)))
    g.add((prop, SH.path, a)); g.add((a, RDF.first, URIRef(EX + "author"))); g.add((a, RDF.rest, b))
    g.add((other, SH.path, c)); g.add((c, RDF.first, URIRef(EX + "editor"))); g.add((c, RDF.rest, b))
    g.add((b, RDF.first, URIRef(EX + "age"))); g.add((b, RDF.rest, RDF.nil))
elif case in ("long_list", "long_list_structural"):
    chain = [BNode(f"l{i}") for i in range(3000 if case == "long_list" else 200)]
    g.add((prop, SH.path, chain[0]))
    for i, cell in enumerate(chain):
        g.add((cell, RDF.first, URIRef(EX + f"p{i}")))
        g.add((cell, RDF.rest, chain[i + 1] if i + 1 < len(chain) else RDF.nil))
elif case == "malformed_tail":
    g.add((prop, SH.path, a)); g.add((a, RDF.first, URIRef(EX + "author"))); g.add((a, RDF.rest, URIRef(EX + "x")))
elif case == "self_cycle":
    g.add((prop, SH.path, a)); g.add((a, RDF.first, URIRef(EX + "author"))); g.add((a, RDF.rest, a))
elif case == "two_cell_cycle":
    g.add((prop, SH.path, a)); g.add((a, RDF.first, URIRef(EX + "author"))); g.add((a, RDF.rest, b))
    g.add((b, RDF.first, URIRef(EX + "age"))); g.add((b, RDF.rest, a))
elif case == "three_cell_cycle":
    c = cells[2]
    g.add((prop, SH.path, a)); g.add((a, RDF.first, URIRef(EX + "author"))); g.add((a, RDF.rest, b))
    g.add((b, RDF.first, URIRef(EX + "age"))); g.add((b, RDF.rest, c))
    g.add((c, RDF.first, URIRef(EX + "name"))); g.add((c, RDF.rest, b))
elif case == "first_cycle":
    g.add((prop, SH.path, a)); g.add((a, RDF.first, a)); g.add((a, RDF.rest, RDF.nil))
allowed, problems = v._path_blank_nodes(g)
artifact = {"graph": g, "root_shape_iri": str(root), "constraint_id": "C1", "generation_mode": "COMPILED_CORE",
            "implementation": "CORE"}
# The whole structural validation of a 3000-cell list is slow (rdflib's isomorphism over 3000 blank nodes in the
# Turtle round trip), not cyclic: the walk alone is checked there.
structural = v.structural_validation(artifact) if case != "long_list" else {"usable": None, "failed": None}
print(json.dumps({"allowed": sorted(str(x) for x in allowed), "problems": problems,
                  "usable": structural["usable"], "failed": structural["failed"]}))
'''


def run(case):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        done = subprocess.run([sys.executable, "-B", "-c", CASE, str(SRC), case], capture_output=True, text=True,
                              timeout=TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        return None
    if done.returncode != 0:
        print(done.stderr[-2000:])
        return {"error": done.returncode}
    return json.loads(done.stdout.strip().splitlines()[-1])


def main():
    valid = run("valid_sequence")
    check("a valid sequence path: both cells build the path, no problem, structurally usable",
          valid and valid.get("allowed") == ["c0", "c1"] and valid["problems"] == [] and valid["usable"])
    inverse = run("inverse_in_sequence")
    check("an inverse path inside a sequence: allowed, no problem, usable",
          inverse and set(inverse.get("allowed", ())) == {"c0", "c1", "inv"} and inverse["problems"] == []
          and inverse["usable"])
    shared = run("shared_list")
    check("legitimate reuse (one list shared by two property shapes) is no cycle: no problem, usable",
          shared and shared.get("problems") == [] and shared["usable"])
    tail = run("shared_tail")
    check("legitimate reuse (two lists sharing their tail cell) is no cycle for the path walk (no problem); "
          "the existing Turtle round-trip rule still decides usability (characterized, unchanged)",
          tail and tail.get("problems") == [] and tail["failed"] == ["turtle_roundtrip"])
    long = run("long_list")
    check("a long valid list (3000 cells): the walk accepts every cell, no problem (no arbitrary length limit)",
          long and long.get("problems") == [] and len(long["allowed"]) == 3000)
    structural = run("long_list_structural")
    check("a 200-cell valid list is structurally usable",
          structural and structural.get("problems") == [] and structural["usable"])
    malformed = run("malformed_tail")
    check("a list ending in a non-nil node is still refused (a path list ending in ...)",
          malformed and any(p.startswith("a path list ending in") for p in malformed.get("problems", ()))
          and not malformed["usable"] and "blank_nodes_in_paths" in malformed["failed"])
    for case in ("self_cycle", "two_cell_cycle", "three_cell_cycle", "first_cycle"):
        cyclic = run(case)
        check(f"{case}: the walk terminates (within {TIMEOUT}s)", cyclic is not None and "error" not in cyclic)
        check(f"{case}: rejected with an explicit cyclic-path diagnostic, never approved",
              bool(cyclic) and any("cyclic" in p for p in cyclic.get("problems", ()))
              and cyclic.get("usable") is False and "blank_nodes_in_paths" in cyclic.get("failed", ()))
    failed = CHECKS.count(False)
    print(f"{len(CHECKS)} checks, " + ("all passed" if not failed else f"{failed} FAILED"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
