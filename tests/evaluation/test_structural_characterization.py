"""Atoms and tuples retain distinct definitions and empty-set denominators.

One target, one path, and one changed minCount: target/path TP=1,
constraint TP=0 FP=1 FN=1. Empty atom P/R/F1 are undefined;
empty tuple P/R/F1 are 1 by that metric's original convention.
"""
from evaluation.metrics.structural.atoms.atoms import from_text
from evaluation.metrics.structural.atoms.compare import compare, scores
from evaluation.metrics.structural.tuples.metrics import counts, evaluate_case

P = '@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix ex: <urn:test:> .\n'
gold = P + 'ex:S sh:targetClass ex:C; sh:property [sh:path ex:p; sh:minCount 1] .'
pred = gold.replace('minCount 1', 'minCount 2')
a = compare(from_text(gold), from_text(pred))['families']
t = evaluate_case('synthetic-1', gold, pred)['metrics']
checks = 0
for method in (a, t):
    for key in ('target_classes', 'property_paths'):
        assert (method[key]['tp'], method[key]['fp'], method[key]['fn']) == (1, 0, 0)
        checks += 1
    assert tuple(method['value_constraints'][k] for k in ('tp','fp','fn','precision','recall','f1')) == (0,1,1,0,0,0)
    checks += 1
assert tuple(scores(0,0,0)[k] for k in ('precision','recall','f1')) == (None,None,None)
checks += 1
assert tuple(counts(set(),set())[k] for k in ('precision','recall','f1')) == (1,1,1)
checks += 1
print('atoms changed minCount: TP=0 FP=1 FN=1; empty P/R/F1=None/None/None')
print('tuples changed minCount: TP=0 FP=1 FN=1; empty P/R/F1=1/1/1')
print(f'{checks} checks, all passed')
