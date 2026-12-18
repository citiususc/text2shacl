"""The head-noun rescue of truncated lexical candidate lists.

    python tests/unit/understanding/test_linker_head_noun_rescue.py

A whole-string edit distance ranks "smiles_string" above "id" for "string-based identifier" (they share the modifier
"string"), so with the configured limit of 5 the property the mention's HEAD NOUN names was cut (chemrof-73 C2
linked smiles_string). ``head_noun_rescue`` keeps, beyond the bound, at most N cut URIs whose name contains the head (or
its singular / plural) or that the head abbreviates ("id" / "identifier"); the original top-k is untouched, nothing is
selected (the Linker still decides), no model call is made. Model-free.
"""
from tests.support.paths import ROOT as TEST_ROOT

import os
import sys
import traceback
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = str(TEST_ROOT)

from rdflib import Graph  # noqa: E402

import text2shacl.ontology.retrieval.candidates as R  # noqa: E402
from text2shacl.ontology.catalog import build_ontology_catalog  # noqa: E402
from text2shacl.understanding.linking.contracts import validate_candidate_set  # noqa: E402
from text2shacl.understanding.linking.runner import RetrievalPolicy  # noqa: E402

CHECKS, FAILED = [], []
QUIET = [False]
CHEM = "https://w3id.org/chemrof/"
# The chemrof-73 case ontology's properties (the recorded regression fixture).
CHEMROF_73 = "\n".join(
    f"<{CHEM}{p}> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/1999/02/22-rdf-syntax-ns#Property> ."
    f"\n<{CHEM}{p}> <http://www.w3.org/2000/01/rdf-schema#label> \"{p}\" ."
    for p in ("id", "smiles_string", "inchi_string", "is_radical", "has_chemical_role", "empirical_formula", "type",
              "inchi_chemical_sublayer", "owl_subclass_of")) + f"\n<{CHEM}ChemicalEntity> " \
    "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#Class> ."


def check(name, condition):
    where = None
    if callable(condition):
        try:
            condition = condition()
        except Exception as exc:  # noqa: BLE001
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            where = f"{type(exc).__name__}: {exc} @ {os.path.relpath(frame.filename, REPO)}:{frame.lineno}"
            condition = False
    CHECKS.append(bool(condition))
    if not condition:
        FAILED.append((name, where))
    if not QUIET[0]:
        print(f"{'ok  ' if condition else 'FAIL'} {name}" + (f"\n     {where}" if where else ""))


INDEX = R.build_lexical_index(build_ontology_catalog(Graph().parse(data=CHEMROF_73, format="nt")))


def mention(text, kind="PROPERTY"):
    return {"mention_id": "C2.M2", "text": text, "expected_kind": kind, "text_scope": "constraint",
            "scope_ref": "C2", "span": {"start": 0, "end": len(text)}}


def uris(text, rescue=3, limit=5, kind="PROPERTY"):
    result = R.retrieve_lexical_candidates(mention(text, kind), INDEX, limit=limit, head_rescue=rescue)
    return [c["uri"][len(CHEM):] for c in result.candidate_set["candidates"]], result.candidate_set


def group_r():
    check("R1 chemrof-73 C2 'string-based identifier': without the rescue 'id' is cut (the historical defect)",
          lambda: "id" not in uris("string-based identifier", rescue=0)[0])
    check("R2 with the rescue 'id' is kept, after the untouched top 5 (same order), counted as rescued",
          lambda: (lambda got, cs, base: got[:5] == base and got[5:] == ["id"]
                   and cs["methods_run"][0].get("rescued") == 1 and validate_candidate_set(cs) is not None)(
              *uris("string-based identifier"), uris("string-based identifier", rescue=0)[0]))
    check("R3 'string identifier' and 'required string identifier' (chemrof-18/54/58) rescue 'id' too",
          lambda: all("id" in uris(t)[0] for t in ("string identifier", "required string identifier")))
    check("R4 generic mentions rescue nothing ('properties', 'record', 'data model', 'details')",
          lambda: all(uris(t)[1]["methods_run"][0].get("rescued") is None
                      for t in ("properties", "record", "data model", "details")))
    check("R5 the rescue keeps the kind filter: a CLASS mention never rescues a property",
          lambda: all(u == "ChemicalEntity" for u in uris("chemical entity identifier", kind="CLASS")[0]))
    check("R6 bounded and principled: more head matches than the bound (editorRole01..40-like) -> none rescued; a "
          "head already represented in the kept list -> none rescued",
          lambda: R.head_noun_rescue("x identifier", {f"u{n}": ["identifier"] for n in range(9)},
                                     [f"u{n}" for n in range(9)], 3) == []
          and R.head_noun_rescue("x identifier", {"k": ["identifier"], "u": ["id"]}, ["u"], 3, kept=["k"]) == []
          and len(uris("string-based identifier", rescue=1)[0]) == 6)
    check("R7 no limit (no truncation): nothing to rescue, identical to before",
          lambda: uris("string-based identifier", limit=None)[0] == uris("string-based identifier", rescue=0,
                                                                          limit=None)[0])
    check("R8 head forms: plural/singular match; an abbreviation must be a prefix of >= 2 characters",
          lambda: R.head_noun_rescue("the identifiers", {"a": ["identifier"]}, ["a"], 3) == ["a"]
          and R.head_noun_rescue("the identifier", {"a": ["i"]}, ["a"], 3) == []
          and R.head_noun_rescue("the identifier", {"a": ["ide"], "b": ["chemical identifier"]}, ["a", "b"], 3)
          == ["b", "a"])
    check("R11 (review P3) 'data model' does not rescue an abbreviation 'mo' (head under 6 characters)",
          lambda: R.head_noun_rescue("data model", {"u": ["mo"]}, ["u"], 3) == [])
    check("R9 a head of fewer than 3 characters rescues nothing (too weak a signal)",
          lambda: R.head_noun_rescue("an id", {"a": ["id x"]}, ["a"], 3) == [])
    check("R10 the run's default policy rescues 3 (system.LEXICAL_HEAD_RESCUE); RetrievalPolicy default is 0",
          lambda: __import__("text2shacl.workflows.full.workflow", fromlist=["x"]).LEXICAL_HEAD_RESCUE
          == 3 and RetrievalPolicy(5, None, None, None).lexical_head_rescue == 0)


MUTATIONS = {
    "M1 rescue disabled": (mock.patch.object(R, "head_noun_rescue", lambda *a, **k: []), ("R2", "R3")),
    "M2 rescue unbounded (ignores count)": (
        mock.patch.object(R, "head_noun_rescue", (lambda original: lambda q, n, b, c, kept=(): original(q, n, b, 99))(
            R.head_noun_rescue)), ("R6",)),
}


def main(argv):
    group_r()
    if "--no-mutations" not in argv:
        for name, (patch, expected) in MUTATIONS.items():
            checks, failed = len(CHECKS), len(FAILED)
            QUIET[0] = True
            try:
                with patch:
                    group_r()
            finally:
                QUIET[0] = False
            broken = {f.split(" ")[0] for f, _ in FAILED[failed:]}
            del CHECKS[checks:], FAILED[failed:]
            caught = sorted(set(expected) & broken)
            check(f"{name}: caught by {caught or 'nothing'}", bool(caught))
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    for name, where in FAILED:
        print(f"  FAILED: {name}" + (f" ({where})" if where else ""))
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
