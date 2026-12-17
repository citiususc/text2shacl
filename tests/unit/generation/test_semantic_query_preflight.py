"""Shared semantic safety for all query writers."""
from text2shacl.generation.direct_sparql.synthesis import check_query, Rejected, STANDARD_QUERY_IRIS
from text2shacl.generation.sparql.inspection import inspect_sparql_query
P, C, V = 'https://example.org/p', 'https://example.org/Class', 'https://example.org/value'
TYPE = 'http://www.w3.org/1999/02/22-rdf-syntax-ns#type'
CHECKS=[]
def check(name, cond):
    CHECKS.append((name,bool(cond))); print(('PASS' if cond else 'FAIL') + ': ' + name)
def codes(pattern, **kw):
    query='SELECT DISTINCT $this WHERE { ' + pattern + ' }'
    try:
        check_query(query, inspect_sparql_query(query)['iris'], [], {P,C,V,*STANDARD_QUERY_IRIS}, set(), **kw)
    except Rejected as exc:
        return {code for code,_ in exc.problems}
    return set()
def main():
    check('empty graph pattern inert', 'query_inert' in codes(''))
    check('false filter inert', 'query_inert' in codes(f'$this <{P}> ?v FILTER(false)'))
    check('true filter inert', 'query_inert' in codes(f'$this <{P}> ?v FILTER(true)'))
    check('constant expression filter inert', 'query_inert' in codes(f'$this <{P}> ?v FILTER(1 = 1)'))
    check('no application term inert', 'query_inert' in codes(f'$this <{TYPE}> ?type'))
    check('dynamic IRI refused', 'dynamic_iri' in codes(f'$this <{P}> ?v BIND(IRI(STR(?v)) AS ?x)'))
    check('dynamic URI refused', 'dynamic_iri' in codes(f'$this <{P}> ?v BIND(URI(STR(?v)) AS ?x)'))
    check('unaccounted threshold refused', 'query_literals_accounted' in codes(f'$this <{P}> ?v FILTER(?v > 18)'))
    check('threshold in text accepted', not codes(f'$this <{P}> ?v FILTER(?v > 18)', accounted_texts=['age above 18']))
    check('numeric substring not evidence', 'query_literals_accounted' in codes(f'$this <{P}> ?v FILTER(?v > 18)', accounted_texts=['180']))
    check('quoted string refused', 'query_literals_accounted' in codes(f'$this <{P}> ?v FILTER(?v = "gold")'))
    check('explicit value accepted', not codes(f'$this <{P}> ?v FILTER(?v = "gold")', accounted_values=['gold']))
    check('single quoted string refused', 'query_literals_accounted' in codes(f"$this <{P}> ?v FILTER(?v = 'gold')"))
    check('regex flag ignored', not codes(f'$this <{P}> ?v FILTER(REGEX(STR(?v), "foo", "im"))', accounted_values=['foo']))
    check('language tag ignored', not codes(f'$this <{P}> "gold"@en', accounted_values=['gold']))
    # (intentional contract correction, the contract): a count's 1 needs a source like any number —
    # the validated meaning's min_count 1 ("an author") supplies it; its magnitude does not.
    counted = f'{{ SELECT $this WHERE {{ OPTIONAL {{$this <{P}> ?v}} }} GROUP BY $this HAVING(COUNT(DISTINCT ?v) < 1) }}'
    check('count one refused without a source', 'query_literals_accounted' in codes(counted))
    check('count one accepted from the meaning\'s min_count', not codes(counted, accounted_values=[{'min_count': 1}]))
    roles={P:'property',C:'class',V:'individual'}
    check('class in predicate refused', 'term_role_position' in codes(f'$this <{C}> ?v',term_roles=roles))
    check('value in inverse path refused', 'term_role_position' in codes(f'$this ^<{V}> ?v',term_roles=roles))
    check('property as class refused', 'term_role_position' in codes(f'$this <{TYPE}> <{P}>',term_roles=roles))
    check('value as class refused', 'term_role_position' in codes(f'$this <{TYPE}> <{V}>',term_roles=roles))
    check('valid roles accepted', not codes(f'$this <{P}> ?v . ?v <{TYPE}> <{C}>',term_roles=roles))
    from text2shacl.generation.direct_sparql.synthesis import query_evidence
    evidence=query_evidence(context={'entities':[{'iri':P,'kind':'ObjectProperty'},{'iri':C,'kind':'Class'}], 'facts':[]})
    check('context roles normalized', not codes(f'$this <{P}> ?v . ?v <{TYPE}> <{C}>', **evidence))
    check('value cannot be a path property', 'term_role_position' in codes(f'$this <{V}> ?v',
          **query_evidence(value_iris=[V])))
    check('evidence object literal accounted', not codes(f'$this <{P}> ?v FILTER(?v > 18)',
          **query_evidence(context={'facts':[{'object':{'lexical_form':'18','datatype':'INTEGER'}}]})))
    check('word substring not evidence', 'query_literals_accounted' in codes(f'$this <{P}> "gold"', accounted_texts=['golden status']))
    check('value-only role overrides catalog property', 'term_role_position' in codes(f'$this <{P}> ?v',
          **query_evidence(context={'entities':[{'iri':P,'kind':'ObjectProperty'}]}, value_iris=[P])))
    assert all(ok for _,ok in CHECKS), [n for n,ok in CHECKS if not ok]
    print(f'{len(CHECKS)} checks, all passed')
if __name__=='__main__': main()
