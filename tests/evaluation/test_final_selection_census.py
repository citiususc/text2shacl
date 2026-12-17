"""Current selection guarantees replace the retired 99-case census.

Retired: exact 99/397/204/87/11 campaign figures, historical cause tables and
cross-process reproduction of those figures. Current approval binding remains
exercised with synthetic artifacts, also covered by final_selection_integration.
"""
import ast
import copy
import inspect
from rdflib import Literal, SH
from tests.support import selection_projection as projection
from tests.integration.workflows.test_final_selection_integration import Case, assembled, entry_of, ir


def main():
    checks = 0
    def check(value):
        nonlocal checks
        assert value
        checks += 1
    case = Case()
    artifact = case.structured('C1', ir.card(1))
    full, _, _ = assembled(case.state)
    entry = entry_of(full, 'C1')
    original = copy.deepcopy(entry)
    validation = case.state['constraint_validations'][0]
    item = projection.replay('C1', entry, artifact, 'GROUNDED', None, validation=validation)
    check(item['artifact'] is artifact and item['included'] is False)
    # included is set by compose, as the current contributions contract specifies.
    projection.review.compose([item])
    check(item['included'])
    check(item['generation_mode'] == 'COMPILED_CORE' and item['status'] == 'READY')
    check(item['selection']['reason'] == 'approved_compiled_core')
    check(entry == original)
    unbound = dict(entry)
    unbound.pop('artifact_digest')
    check(projection.replay('C1', unbound, artifact, 'GROUNDED', None, validation=validation)['artifact'] is None)
    changed = copy.deepcopy(artifact)
    node = next(changed['graph'].subjects(SH.minCount, None))
    changed['graph'].set((node, SH.minCount, Literal(2)))
    check(projection.replay('C1', entry, changed, 'GROUNDED', None, validation=validation)['artifact'] is None)
    source = inspect.getsource(projection.replay)
    check(not any(word in source for word in ('gold', 'step19', 'reference', 'load_evaluation')))
    tree = ast.parse(inspect.getsource(projection))
    check([n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] == ['text2shacl.composition'])
    print(f'{checks} checks, all passed')


if __name__ == '__main__':
    main()
