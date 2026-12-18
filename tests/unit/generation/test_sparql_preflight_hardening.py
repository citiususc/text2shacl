"""Deterministic preflight regressions; no models or data benchmarks."""
from tests.support.paths import ROOT as TEST_ROOT
import subprocess
import sys
from pathlib import Path


from rdflib import BNode, Graph, Literal, RDF, SH, URIRef, XSD  # noqa: E402
from text2shacl.understanding.grounding.semantic_completion import faithfulness_floor, no_synthetic_terms, query_inert  # noqa: E402
from text2shacl.generation.sparql.inspection import (  # noqa: E402
    inspect_sparql_query, semantic_query_issues,
)
from text2shacl.generation.direct_sparql.synthesis import (  # noqa: E402
    Rejected, STANDARD_QUERY_IRIS, check_query,
)

P, C, Q = 'https://example.org/p', 'https://example.org/Class', 'https://example.org/q'
TYPE = str(RDF.type)
ROLES = {P: 'property', C: 'class', Q: 'property'}
CHECKS = []


def query(pattern, suffix='', projection='$this'):
    return f'SELECT DISTINCT {projection} WHERE {{ {pattern} }} {suffix}'


def codes(text, **kwargs):
    try:
        check_query(text, inspect_sparql_query(text)['iris'], [],
                    {P, C, Q, *STANDARD_QUERY_IRIS}, set(), **kwargs)
    except Rejected as exc:
        return {code for code, _ in exc.problems}
    return set()


def check(name, action):
    try:
        ok = bool(action())
        detail = ''
    except Exception as exc:
        ok, detail = False, f' ({type(exc).__name__}: {exc})'
    CHECKS.append(ok)
    print(f'{"PASS" if ok else "FAIL"}: {name}{detail}', flush=True)


def refused(name, pattern, code, **kwargs):
    check(name, lambda: code in codes(query(pattern), **kwargs))


def accepted(name, pattern, **kwargs):
    check(name, lambda: not codes(query(pattern), **kwargs))


def bounded_child(source):
    try:
        result = subprocess.run([sys.executable, '-B', '-c', source],
                                cwd=TEST_ROOT,
                                capture_output=True, text=True, timeout=3)
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def shape(text):
    graph, root, constraint = Graph(), URIRef('https://example.org/shape'), BNode()
    graph.add((root, RDF.type, SH.NodeShape))
    graph.add((root, SH.targetClass, URIRef(C)))
    graph.add((root, SH.sparql, constraint))
    graph.add((constraint, SH.select, Literal(text)))
    return {'graph': graph, 'root_shape_iri': str(root)}


def main():
    # B1: timeout failures are ordinary failed checks, never hung test runners.
    for builtin in ('RAND', 'UUID', 'STRUUID', 'NOW'):
        text = query(f'BIND({builtin}() AS ?x) $this <{P}> ?v')
        check(f'B1 {builtin} terminates and remains accepted', lambda text=text: bounded_child(
            "import sys; sys.path.insert(0, 'src'); "
            'from text2shacl.understanding.grounding.semantic_completion import query_inert; '
            f'assert not query_inert({text!r}); '
            f'assert query_inert({query(f"BIND({builtin}() AS ?x) $this <{P}> ?v FILTER(?x = ?x)")!r})'))
    check('B1 general fixed point is bounded and conservative', lambda: bounded_child(
        "import sys; sys.path.insert(0, 'src')\n"
        'import text2shacl.understanding.grounding.semantic_completion as s\n'
        'from rdflib import Literal\n'
        'from itertools import count\n'
        'counter = count()\n'
        's._constant_values = lambda *args: {Literal(next(counter))}\n'
        f'assert not s.query_inert({query(f"BIND(1 AS ?x) $this <{P}> ?v FILTER(?v > ?x)")!r})\n'))

    base = f'$this <{P}> ?v'
    for suffix in ('LIMIT 0', 'OFFSET 1', 'OFFSET 8'):
        check(f'A1 {suffix}', lambda suffix=suffix: 'query_inert' in codes(query(base, suffix)))
    # These check inertness only. Since (intentional contract correction, the contract) an explicit
    # LIMIT/OFFSET is a number that needs a source like any other, which query_literals_accounted reports separately.
    for suffix in ('LIMIT 1', 'LIMIT 2', 'OFFSET 0'):
        check(f'A1 accepts {suffix}', lambda suffix=suffix: 'query_inert' not in codes(query(base, suffix)))
    check('A1 another projection may survive OFFSET', lambda: not query_inert(query(base, 'OFFSET 1', '$this ?v')))
    check('A1 floor refuses LIMIT 0', lambda: not faithfulness_floor(shape(query(base, 'LIMIT 0'))))
    check('A1 floor accepts LIMIT 1', lambda: faithfulness_floor(shape(query(base, 'LIMIT 1'))))

    for expr in (f'STR(<{P}>)', '"accounted"', 'false', 'BNODE()', 'BNODE("accounted")'):
        refused(f'A2 predicate {expr}', f'BIND({expr} AS ?p) $this ?p ?v',
                'term_role_position', accounted_values=['accounted', P])
    accepted('A2 IRI property binding', f'BIND(<{P}> AS ?p) $this ?p ?v', term_roles=ROLES)
    refused('A2 IRI class binding', f'BIND(<{C}> AS ?p) $this ?p ?v', 'term_role_position', term_roles=ROLES)
    refused('A3 empty NOT EXISTS', base + ' FILTER NOT EXISTS {}', 'query_inert')
    refused('A3 empty EXISTS uses constant-filter policy', base + ' FILTER EXISTS {}', 'query_inert')
    for word in ('EXISTS', 'NOT EXISTS'):
        accepted(f'A3 nonempty {word}', base + f' FILTER {word} {{ $this <{Q}> ?x }}')
    refused('A4 joined false binding', f'BIND(false AS ?f) $this <{P}> ?f FILTER(?f)', 'query_inert')
    refused('A4 correlated false in EXISTS', f'BIND(false AS ?f) FILTER EXISTS {{ {base} FILTER(?f) }}', 'query_inert')
    accepted('A4 joined true binding', f'BIND(true AS ?f) $this <{P}> ?f FILTER(?f)')
    # Since (intentional contract correction, the contract) 0 and 1 need evidence like any number;
    # these checks are about data dependence, so the constants they use are supplied.
    accepted('A4 joined numeric binding', f'BIND(1 AS ?f) $this <{P}> ?f FILTER(?f > 0)', accounted_values=['0', '1'])
    accepted('A4 joined binding alias may hold', f'BIND(1 AS ?f) $this <{P}> ?f BIND(?f > 0 AS ?ok) FILTER(?ok)',
             accounted_values=['0', '1'])
    check('A4 joined VALUES alias may hold', lambda: not query_inert(query(
        f'VALUES ?f {{ 1 }} $this <{P}> ?f BIND(?f > 0 AS ?ok) FILTER(?ok)')))
    accepted('A4 correlated true still consults data', f'BIND(true AS ?f) FILTER EXISTS {{ {base} FILTER(?f) }}')
    check('A4 joined VALUES may hold', lambda: not query_inert(query(f'VALUES ?f {{ 1 }} $this <{P}> ?f FILTER(?f > 0)')))
    check('A4 joined VALUES false', lambda: query_inert(query(f'VALUES ?f {{ false }} $this <{P}> ?f FILTER(?f)')))

    invalid = base + f' FILTER(?v = "bad"^^<{XSD.integer}>)'
    check('B2 semantic issue for ill-typed numeric', lambda: bool(semantic_query_issues(query(invalid))))
    check('B2 check_query rejects ill-typed numeric controllably', lambda: bool(codes(query(invalid))))
    accepted('B2 valid typed numeric', base + f' FILTER(?v = "5"^^<{XSD.integer}>)', accounted_values=['5'])
    arms = f'{{ BIND(<{C}> AS ?t) $this <{TYPE}> ?t }} UNION {{ BIND(<{P}> AS ?t) $this ?t ?v }}'
    accepted('B3 independent UNION roles', arms, term_roles=ROLES)
    refused('B3 violation inside UNION', arms.replace(f'BIND(<{P}>', f'BIND(<{C}>'), 'term_role_position', term_roles=ROLES)
    refused('B3 merged roles outside UNION', arms + ' $this ?t ?z', 'term_role_position', term_roles=ROLES)
    accepted('B3 branches merge usable property', f'{{ BIND(<{P}> AS ?t) }} UNION {{ BIND(<{Q}> AS ?t) }} $this ?t ?v', term_roles=ROLES)

    for literal, evidence in (("'GRAPH'", 'GRAPH'), ('"GRAPH"', 'GRAPH'), ("'a:b'", 'a:b'),
                              ("'<https://elsewhere.org/hidden>'", '<https://elsewhere.org/hidden>'),
                              ("'''GRAPH\na:b'''", 'GRAPH\na:b'), ('"""GRAPH\na:b"""', 'GRAPH\na:b'),
                              ("'escaped\\\' GRAPH a:b'", "escaped' GRAPH a:b"),
                              ("'hash# GRAPH a:b'", 'hash# GRAPH a:b')):
        accepted(f'B4 masks {literal!r}', base + f' FILTER(?v = {literal})', accounted_values=[evidence])
    accepted('B5 a range in the requirement supplies both ends', base + ' FILTER(?v > 10 && ?v < 20)', accounted_texts=['between 10-20 pages'])
    refused('B5 but not what it does not say', base + ' FILTER(?v > 25)', 'query_literals_accounted', accounted_texts=['between 10-20 pages'])
    accepted('B4 a comment hides a prefixed name and an IRI from their scans', base + '\n# x:y <https://elsewhere.org/hidden>\n')
    refused('B4 a comment naming a forbidden form stays refused: that scan has always read comments', base + '\n# GRAPH\n', 'forbidden_query_form')
    refused('B4 real GRAPH', f'GRAPH <{Q}> {{ {base} }}', 'forbidden_query_form')
    refused('B4 real VALUES', f'VALUES ?f {{ 1 }} {base}', 'forbidden_query_form')
    refused('B4 real prefixed name', '$this rdf:type ?v', 'prefixed_name')
    refused('B4 real external IRI', '$this <https://elsewhere.org/hidden> ?v', 'unauthorized_iri')
    text = query('$this <https://example.org/p#GRAPH> ?v')
    check('B4 hash inside IRI preserved', lambda: inspect_sparql_query(text)['iris'] == ['https://example.org/p#GRAPH']
          and not inspect_sparql_query(text)['forbidden'])
    refused('B4 syntax after escaped quote', base + " FILTER(?v = 'escaped\\\' text') GRAPH ?g {}",
            'forbidden_query_form', accounted_values=["escaped' text"])

    accepted('B5 exponent evidence', base + ' FILTER(?v > 1e3)', accounted_texts=['above 1e3'])
    accepted('B5 exponent configured value', base + ' FILTER(?v > 1e3)', accounted_values=['1e3'])
    # (intentional contract correction, not a regression): negatives were exempt from evidence; magnitude and sign
    # authorize nothing now. An unwritten -5 is refused; a written one is accepted, and a written 5 never supplies -5.
    refused('unwritten negative refused', base + ' FILTER(?v < -5)', 'query_literals_accounted')
    refused('unwritten typed negative refused', base + f' FILTER(?v < "-5"^^<{XSD.integer}>)', 'query_literals_accounted')
    accepted('written negative accepted', base + ' FILTER(?v < -5)', accounted_texts=['a balance below -5'])
    accepted('written typed negative accepted', base + f' FILTER(?v < "-5"^^<{XSD.integer}>)',
             accounted_texts=['a balance below -5'])
    refused('a written 5 never supplies -5', base + ' FILTER(?v < -5)', 'query_literals_accounted',
            accounted_texts=['below 5'])
    refused('B5 negative evidence cannot account positive', base + ' FILTER(?v > 5)', 'query_literals_accounted', accounted_texts=['-5'])
    refused('B5 whole numeric tokens', base + ' FILTER(?v > 5)', 'query_literals_accounted', accounted_texts=['50 0.5 5e2'])
    accepted('B5 positive evidence', base + ' FILTER(?v > 5)', accounted_texts=['above +5'])
    for word in ('EXISTS', 'NOT EXISTS'):
        pattern = base + f' FILTER {word} {{ $this <{Q}> ?x FILTER(?x > 5) }}'
        refused(f'C1 nested literal {word}', pattern, 'query_literals_accounted')
        accepted(f'C1 nested evidence {word}', pattern, accounted_values=['5'])
    accepted('C1 nested REGEX flags exemption', base + f' FILTER EXISTS {{ $this <{Q}> ?x FILTER(REGEX(STR(?x), "foo", "im")) }}', accounted_values=['foo'])
    refused('C2 rdf:type alias property as class', f'BIND(<{TYPE}> AS ?t) $this ?t <{P}>', 'term_role_position', term_roles=ROLES)
    accepted('C2 rdf:type alias class', f'BIND(<{TYPE}> AS ?t) $this ?t <{C}>', term_roles=ROLES)
    for iri in ('urn:text2shacl:missing', 'urn:assumed:term', 'urn:temporary:term', 'urn:synthetic:term', 'https://example.org/placeholder'):
        check(f'C3 reserved query IRI {iri}', lambda iri=iri: not no_synthetic_terms(shape(query(f'$this <{iri}> ?v'))['graph']))
    check('C3 ordinary query IRI', lambda: no_synthetic_terms(shape(query(base))['graph']))
    check('C3 reserved text is not an IRI', lambda: no_synthetic_terms(shape(query(base + ' FILTER(?v = "<urn:text2shacl:missing>")'))['graph']))
    check('C4 empty VALUES controlled', lambda: isinstance(query_inert(query(f'VALUES ?f {{}} {base} FILTER(?f)')), bool))
    check('C4 empty VALUES floor controlled', lambda: isinstance(faithfulness_floor(shape(query(f'VALUES ?f {{}} {base} FILTER(?f)'))), bool))
    check('C4 populated VALUES accepted by floor', lambda: not query_inert(query(f'VALUES ?f {{ 1 }} $this <{P}> ?f FILTER(?f > 0)')))
    # Declared limits: retain data dependence and the established literal exemptions.
    accepted('limit mixed data and constant', base + ' FILTER(?v && false)')
    accepted('limit FILTER-only variable restriction', base + ' FILTER(?v = false) FILTER(?v)')
    check('limit external EXISTS term not a semantic refusal', lambda: not semantic_query_issues(query(base + ' FILTER EXISTS { <https://elsewhere.org/term> <https://elsewhere.org/p> ?x }')))
    accepted('limit boolean accounting', base + ' FILTER(?v IN (true, false))')
    # 0 and 1 are no longer exempt (intentional contract correction); with evidence they are accepted.
    refused('unwritten 0/1 refused', base + ' FILTER(?v IN (true, false, 0, 1))', 'query_literals_accounted')
    accepted('supplied 0/1 accepted', base + ' FILTER(?v IN (true, false, 0, 1))', accounted_values=['0', '1'])
    consolidation_review(base)
    print(f'{len(CHECKS)} checks, {"all passed" if all(CHECKS) else "FAILED"}')
    return 0 if all(CHECKS) else 1


def consolidation_review(base):
    """Findings of the LinkRevision consolidation review (read-only, 2026-11-03), each reproduced before its fix."""
    # R1 (MAJOR): a supplied value accounts for a number only as a whole value; digits inside an IRI value are no number.
    refused('R1 digits inside an IRI value never account a number', base + ' FILTER(?v > 19)', 'query_literals_accounted',
            accounted_values=['https://example.org/person/19'])
    refused('R1... nor inside a nested value', base + ' FILTER(?v > 19)', 'query_literals_accounted',
            accounted_values=[{'object': 'https://example.org/person/19', 'label': 'age 19 group'}])
    accepted('R1 a whole numeric value accounts for it', base + ' FILTER(?v > 19)', accounted_values=['19'])
    accepted('R1... by value, signs and exponents included', base + ' FILTER(?v > 1e3)', accounted_values=[{'lexical_form': ' 1000 '}])
    accepted('R1 the requirement text still accounts for its numbers', base + ' FILTER(?v > 19)', accounted_texts=['older than 19'])
    check('R1 end to end: an ontology IRI with 19 in it no longer makes an invented 19 READY', ontology_iri_threshold)

    # R2 (MAJOR): a pattern proven empty empties its parent only through the operators that need it.
    fixed_false = f'BIND(false AS ?f) $this <{P}> ?f FILTER(?f)'
    accepted('R2 a proven-empty UNION arm beside a live one is no inert query', f'{{ {fixed_false} }} UNION {{ $this <{Q}> ?w }}')
    refused('R2... both arms proven empty is', f'{{ {fixed_false} }} UNION {{ BIND(false AS ?g) $this <{Q}> ?g FILTER(?g) }}',
            'query_inert')
    accepted('R2 a proven-empty OPTIONAL leaves the required pattern', f'{base} OPTIONAL {{ {fixed_false} }}')
    accepted('R2 NOT EXISTS over a proven-empty pattern is true: the required pattern decides',
             f'{base} FILTER NOT EXISTS {{ {fixed_false} }}')
    refused('R2 EXISTS over a proven-empty pattern is false: nothing passes', f'{base} FILTER EXISTS {{ {fixed_false} }}', 'query_inert')
    refused('R2 a proven-empty pattern joined to the rest empties the query', f'{base} {{ {fixed_false} }}', 'query_inert')

    # MINOR: a zero-length slice inside the query is empty like an outer one, through the same operators.
    refused('R5 a required subquery with LIMIT 0', f'{{ SELECT ?v WHERE {{ {base} }} LIMIT 0 }}', 'query_inert')
    # Inertness only: since an explicit LIMIT is a number needing a source, so its 0 is supplied here.
    accepted('R5... not inside OPTIONAL', f'{base} OPTIONAL {{ SELECT ?w WHERE {{ $this <{Q}> ?w }} LIMIT 0 }}',
             accounted_values=['0'])
    accepted('R5... nor as one UNION arm', f'{{ SELECT ?v WHERE {{ {base} }} LIMIT 0 }} UNION {{ $this <{Q}> ?w }}',
             accounted_values=['0'])

    # MINOR: what RAND, NOW and STRUUID return is a literal, never a predicate.
    for builtin in ('RAND', 'NOW', 'STRUUID'):
        refused(f'R4 {builtin} as a predicate', f'BIND({builtin}() AS ?p) {base} . $this ?p ?w', 'term_role_position')
        accepted(f'R4 {builtin} as a value stays accepted', f'BIND({builtin}() AS ?x) {base}')
    accepted('R4 a variable data also binds is not that literal (an OPTIONAL BIND that cannot join)',
             f'$this <{P}> ?p . $this ?p ?v OPTIONAL {{ BIND(RAND() AS ?p) }}')
    check('R4 UUID returns an IRI: no literal in predicate position (the role check has nothing to say about it)',
          lambda: 'term_role_position' not in codes(query(f'BIND(UUID() AS ?p) {base} . $this ?p ?w')))


def ontology_iri_threshold():
    import os
    tests = str(Path(__file__).resolve().parent)
    cwd = os.getcwd()
    os.chdir(tests)
    try:
        import tests.support.workflow as s
        import tests.integration.workflows.test_semantic_completion_pipeline as p
        query = (f'SELECT DISTINCT $this WHERE {{ OPTIONAL {{ $this <{s.AUTHOR}> ?a . ?a <{s.AGE}> ?g . '
                 f'FILTER(isNumeric(?g) && ?g > "19"^^<{s.XSD}integer>) }} FILTER(!BOUND(?a)) }}')
        run = s.Run(s.DIRECT, ontology=s.ONTOLOGY + '\nex:author rdfs:range <https://example.org/person/19> .\n')
        run.script("direct_synthesizer", s.direct(query, "C1"))
        run.script("critic_cases", s.cases("C1"))
        run.script("critic_review", s.review("C1"))
        p.execute(run)
        return run.result.status != "READY" and '"19"' not in (run.result.shape or "")
    finally:
        os.chdir(cwd)


if __name__ == '__main__':
    sys.exit(main())
