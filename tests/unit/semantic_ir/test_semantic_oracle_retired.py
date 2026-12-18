"""runtime Oracle removal, retained validators and historical approval.

Offline scripted pipeline; run with scripts/run_tests.py.
"""
from __future__ import annotations
from tests.support.paths import ROOT as TEST_ROOT

import ast
import copy
import importlib
import sys
from unittest.mock import patch

ROOT = TEST_ROOT

from rdflib import Graph, Literal, SH, URIRef
from text2shacl.semantic_ir import semantics
from text2shacl.generation.validation.validator import (
    ConstraintValidatorAgent, validate_artifact,
)
from text2shacl.generation.critic.validation import (
    correction_eligibility, is_approved, not_applicable_reason,
)
from text2shacl.workflows.state import VALIDATION_LAYERS
from tests.support.expected_pipeline_scenarios import (
    BOOK, TITLE_TEXT, TITLE_TERMS, LOAN_TEXT, LOAN_TERMS, LOAN_COMPARISON,
    direct_happy, iri, min_count, single,
)
from tests.support.expected_pipeline_harness import SHAPES

CHECKS = []
LAYERS = ('RDF_STRUCTURE', 'SHACL_META', 'PLAN_CONSISTENCY', 'IRI_SAFETY', 'PROVENANCE')


def check(name, condition):
    CHECKS.append(bool(condition))
    print(f"{'ok  ' if condition else 'FAIL'} {name}")


def failures(record):
    return {(c['layer'], c['code']) for c in record['checks'] if c['status'] == 'FAIL'}


def main():
    hits = []
    for path in (ROOT / 'src' / 'text2shacl' / 'workflows').rglob('*.py'):
        for n in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                names = [n.module or '', *[a.name for a in n.names]]
            else:
                continue
            if any(set(name.split('.')) & {'semantic_validation', 'semantic_ir_semantics'} for name in names):
                hits.append((str(path.relative_to(ROOT)), n.lineno))
    check(f'workflow AST has no imports of either runtime Oracle name: {hits}', not hits)
    check('exactly the five retained validation layers, in order', VALIDATION_LAYERS == LAYERS)
    with patch.object(semantics, 'generate_semantic_cases', side_effect=AssertionError('runtime witness generation')) as gen, \
            patch.object(semantics, 'execute_semantic_cases', side_effect=AssertionError('runtime witness execution')) as exe:
        runs = [single(TITLE_TEXT, TITLE_TERMS, BOOK, min_count('title')).run(),
                single(LOAN_TEXT, LOAN_TERMS, iri('Loan'), LOAN_COMPARISON).run(),
                direct_happy().run()]
    check('Core, SPARQL and Direct complete without offline semantics calls', not gen.called and not exe.called)
    for run, mode in zip(runs, ('COMPILED_CORE', 'COMPILED_SPARQL', 'SYNTHESIZED_FROM_REQUIREMENT')):
        check(f'{mode}: strict script and READY delivery', not run.strict_problems() and run.status == 'READY')
        record = run.validation('C1')
        check(f'{mode}: complete five-layer record, no Oracle layer or case count',
              set(c['layer'] for c in record['checks']) == set(LAYERS) and 'semantic_case_count' not in record)
        check(f'{mode}: assurance matches the contract', record['assurance'] ==
              ('STRUCTURALLY_VERIFIED' if mode == 'SYNTHESIZED_FROM_REQUIREMENT' else 'COMPILED_FROM_IR'))
    core = runs[0]
    artifact = core.state['core_artifacts'][0]
    plan = core.plan('C1')['plan']
    sc = next(g['semantic_constraint'] for g in core.state['semantic_groundings'] if g['constraint_id'] == 'C1')

    def verdict(a, p=plan, meaning=sc, **kw):
        return validate_artifact(a, p, meaning, shape_namespace=SHAPES, requirement='R1', **kw)

    from text2shacl.generation.validation import validator as validator_module
    with patch.dict(validator_module._REGENERATORS, {}, clear=True):
        unregenerated = verdict(artifact)
    check('COMPILED_FROM_IR requires an exact_regeneration PASS, even on an otherwise valid artifact',
          unregenerated['status'] == 'VALID' and unregenerated['assurance'] == 'STRUCTURALLY_VERIFIED'
          and not is_approved(unregenerated))

    def altered():
        result = copy.deepcopy(artifact)
        result['graph'] = Graph() + artifact['graph']
        return result

    class MalformedTurtle(Graph):
        def serialize(self, *args, **kwargs):
            return 'this is not Turtle {'

    a = altered()
    a['graph'] = MalformedTurtle() + artifact['graph']
    r = verdict(a)
    check('malformed Turtle round trip is INVALID', ('RDF_STRUCTURE', 'turtle_roundtrip') in failures(r)
          and r['status'] == 'INVALID' and not is_approved(r))
    a = altered()
    prop = next(a['graph'].subjects(SH.minCount, None))
    a['graph'].set((prop, SH.minCount, Literal('invalid count')))
    r = verdict(a)
    check('SHACL meta violation stays rejected', ('SHACL_META', 'meta_shacl') in failures(r) and r['status'] == 'INVALID')
    a = altered()
    a['graph'].set((prop, SH.minCount, Literal(2)))
    r = verdict(a)
    check('tampered compiler output: exact_regeneration FAIL, INVALID, no assurance or approval',
          ('PLAN_CONSISTENCY', 'compiled_artifact_mismatch') in failures(r)
          and not any(c['code'] == 'exact_regeneration' and c['status'] == 'PASS' for c in r['checks']) and r['status'] == 'INVALID'
          and r['assurance'] is None and not is_approved(r))
    a = altered()
    a['graph'].set((prop, SH.path, URIRef('urn:unauthorized:property')))
    r = verdict(a)
    check('IRI authorization remains enforced', ('IRI_SAFETY', 'unauthorized_iri') in failures(r) and not is_approved(r))
    a = altered()
    a['shape_nodes'] = [n for n in a['shape_nodes'] if n['shape_iri'] != str(prop)]
    r = verdict(a)
    check('missing provenance mapping remains rejected', ('PROVENANCE', 'shapes_mapped') in failures(r)
          and r['status'] == 'INVALID')
    direct = runs[2]
    synthesis = direct.state['direct_sparql_synthesis_results'][0]
    origin = ConstraintValidatorAgent()._direct_origin(direct.state, synthesis)
    r = verdict(synthesis['artifact'], None, None, direct={**origin, 'meaning': sc})
    check('a specific IR is never admitted as Direct meaning',
          ('PLAN_CONSISTENCY', 'direct_meaning_admitted') in failures(r)
          and r['status'] == 'INVALID' and not is_approved(r, {'status': 'APPROVED'})
          and correction_eligibility(r) == (None, 'direct_not_admitted'))

    modes = ('COMPILED_CORE', 'COMPILED_SPARQL', 'SYNTHESIZED_FROM_REQUIREMENT')
    assurances = (None, 'STRUCTURALLY_VERIFIED', 'COMPILED_FROM_IR')
    for mode in modes:
        for assurance in assurances:
            for status in ('VALID', 'VALID_WITH_WARNINGS', 'INVALID', 'NOT_APPLICABLE'):
                v = {'generation_mode': mode, 'assurance': assurance, 'status': status, 'checks': []}
                valid = status in ('VALID', 'VALID_WITH_WARNINGS')
                for critique in (None, {'status': 'APPROVED'}, {'status': 'REJECTED'}):
                    approved = valid and (mode in ('COMPILED_CORE', 'COMPILED_SPARQL') and assurance == 'COMPILED_FROM_IR'
                        or mode == 'SYNTHESIZED_FROM_REQUIREMENT' and assurance == 'STRUCTURALLY_VERIFIED'
                        and (critique or {}).get('status') == 'APPROVED')
                    check(f'approval {mode}/{assurance}/{status}/{critique}', is_approved(v, critique) == approved)
                reason = ('no_artifact' if status == 'NOT_APPLICABLE' else 'artifact_not_validated' if not valid
                          else ('compiled_from_ir' if assurance == 'COMPILED_FROM_IR' else
                                'ir_route_not_semantically_verified') if mode != 'SYNTHESIZED_FROM_REQUIREMENT'
                          else None if assurance == 'STRUCTURALLY_VERIFIED' else 'artifact_not_validated')
                check(f'critic eligibility {mode}/{assurance}/{status}', not_applicable_reason(v) == reason)
                route, why = correction_eligibility(v)
                expected = ('no_artifact' if status == 'NOT_APPLICABLE' else
                            'compiled_artifact_hard_failure' if status == 'INVALID' and mode.startswith('COMPILED_') else
                            'structural_failure_requires_resynthesis' if status == 'INVALID' else
                            'no_critique' if mode == 'SYNTHESIZED_FROM_REQUIREMENT' else 'no_correction_needed')
                check(f'correction eligibility {mode}/{assurance}/{status}', route is None and why == expected)
    for mode in modes:
        check(f'revoked assurance is rejected for {mode}', not is_approved(
            {'generation_mode': mode, 'assurance': 'IR_SEMANTICALLY_VERIFIED', 'status': 'VALID'},
            {'status': 'APPROVED'}))
    for layer in (*LAYERS, 'SEMANTIC_BEHAVIOR'):
        state = {'constraint_validations': [{'constraint_id': 'C1', 'checks': [
            {'layer': layer, 'code': 'injected_failure', 'status': 'FAIL'}]}]}
        attempt = core.system._attempt(state, 'C1', 'CORRECT', 'test')
        check(f'recovery origin for {layer} is VALIDATOR, never ORACLE', attempt['originating_check'] == 'VALIDATOR')
    try:
        importlib.import_module('text2shacl.workflows.full.agents.utils.semantic_validation')
        alias_absent = False
    except ModuleNotFoundError:
        alias_absent = True
    check('the historical semantic-validation alias is absent', alias_absent)
    for name in ('semantics', 'witnesses', 'fidelity'):
        check(f'evaluation.metrics.semantic_fidelity.{name} imports', importlib.import_module('evaluation.metrics.semantic_fidelity.' + name) is not None)
    ok = bool(CHECKS) and all(CHECKS)
    print(f"\n{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
