"""Script-style contract checks; all fixtures and caches stay inside this tree."""
from tests.support.paths import ROOT as TEST_ROOT
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
import urllib.request

from rdflib import BNode, URIRef
import rdflib.parser

from text2shacl.ontology.loader import (
    OntologyDocument, OntologySpec, OntologyLoadError, detect_format,
    load_ontology, ontology_identity,
)

ROOT = TEST_ROOT
PREFIX = '@prefix ex: <http://example.org/> . @prefix owl: <http://www.w3.org/2002/07/owl#> . '
CHECKS = 0
FAILED = 0


def check(name, cond):
    global CHECKS, FAILED
    CHECKS += 1
    if not cond:
        FAILED += 1
        print('FAILED:', name, flush=True)


def raises(fn):
    try:
        fn()
    except Exception as exc:
        return exc
    return None


def real_specs():
    specs = []
    for name in ('dbpedia', 'dcat', 'epo', 'invoice', 'snik'):
        folder = ROOT / ('external/ontologies/dbpedia' if name == 'dbpedia'
                         else f'external/nl2shacl/dataset/{name}-dataset/ontology')
        paths = [folder / 'ontology.ttl'] if name == 'dbpedia' else sorted(folder.iterdir())
        paths = [p for p in paths if p.is_file() and p.stat().st_size]
        specs.append(OntologySpec(name, tuple(OntologyDocument(str(p.relative_to(ROOT))) for p in paths),
                                  base_dir=str(ROOT)))
    return specs


def offline():
    """Guard both urllib and rdflib's URL input-source entry point."""
    original = rdflib.parser.create_input_source

    def guarded(*args, **kwargs):
        if kwargs.get('location') or kwargs.get('file') or kwargs.get('source') is not None or args:
            raise AssertionError('URL/path opening forbidden')
        return original(**kwargs)

    return patch.multiple(rdflib.parser, create_input_source=guarded), patch.object(
        urllib.request, 'urlopen', side_effect=AssertionError('network forbidden'))


def synthetic(base):
    def put(name, text):
        path = base / name
        path.write_text(text, encoding='utf-8')
        return name

    def spec(*paths, **kwargs):
        return OntologySpec('fixture', tuple(OntologyDocument(p) for p in paths), str(base), **kwargs)

    table = [(b'\xef\xbb\xbf \n<?xml version="1.0"?>', 'bad.ttl', 'xml'),
             (b' <!--comment-->', 'x.ttl', 'xml'), (b'<!DOCTYPE rdf:RDF>', 'x', 'xml'),
             (b'<rdf:RDF>', 'x', 'xml'), (b'<Ontology>', 'x', 'xml'),
             (b'<http://a> <http://b> <http://c> .', 'x.ttl', 'turtle'),
             (b' {}', 'x.ttl', 'json-ld'), (b' []', 'x', 'json-ld')]
    table += [(b'x', 'x' + ext, fmt) for ext, fmt in
              [('.nt', 'nt'), ('.nq', 'nquads'), ('.trig', 'trig'), ('.n3', 'n3'),
               ('.jsonld', 'json-ld'), ('.rdf', 'turtle'), ('.ttl', 'turtle')]]
    for data, path, fmt in table:
        check('detection ' + path + repr(data), detect_format(data, path) == fmt)
    a = put('a.ttl', PREFIX + 'ex:a a owl:Ontology ; owl:imports ex:b, ex:missing . _:x ex:p ex:a .')
    b = put('b.ttl', PREFIX + 'ex:b a owl:Ontology ; owl:imports ex:a . _:x ex:p ex:b .')
    duplicate = put('copy.ttl', (base / a).read_text())
    loaded = load_ontology(spec(a, b))
    check('separate blank nodes', len({s for s in loaded.graph.subjects() if isinstance(s, BNode)}) == 2)
    check('listed imports satisfied and unresolved', {r['status'] for r in loaded.imports}
          == {'satisfied_by_document', 'unresolved'} and not loaded.complete)
    mapped = load_ontology(spec(a, import_map={'http://example.org/b': b}))
    check('mapped and cycle', len(mapped.sources) == 2 and [r['status'] for r in mapped.imports]
          == ['resolved_by_map', 'unresolved', 'satisfied_by_document'])
    same = load_ontology(spec(a, b, import_map={'http://example.org/b': b}))
    check('map to listed document no duplicate', len(same.sources) == 2)
    none = load_ontology(spec(a, imports='none', import_map={'bad': 'absent'}))
    check('none ignores map', all(r['status'] == 'not_followed' for r in none.imports))
    check('unresolved strict', isinstance(raises(lambda: load_ontology(spec(a, unresolved_imports='error'))),
                                          OntologyLoadError))
    check('identical paths recorded', len(load_ontology(spec(a, duplicate)).sources) == 2)
    put('version.ttl', PREFIX + 'ex:b a owl:Ontology ; owl:versionIRI ex:version .')
    put('use.ttl', PREFIX + 'ex:a a owl:Ontology ; owl:imports <http://example.org/version#> .')
    check('version and trailing separator', load_ontology(spec('use.ttl', 'version.ttl')).imports[0]['status']
          == 'satisfied_by_document')
    put('conflict.ttl', '@prefix ex: <http://other/> . @prefix alias: <http://example.org/> . ex:x ex:p alias:a .')
    conflict = load_ontology(spec(a, 'conflict.ttl'))
    ns = dict(conflict.graph.namespaces())
    check('first namespace wins', str(ns['ex']) == 'http://example.org/' and 'alias' not in ns
          and len(conflict.namespace_conflicts) == 1 and not any(k.startswith('ns') for k in ns))
    check('manifest JSON deterministic', json.dumps(conflict.manifest(), sort_keys=True)
          == json.dumps(conflict.manifest(), sort_keys=True) and conflict.manifest()['sources'][0]['path'] == a)
    for filename, text in [('empty.ttl', ''), ('space.ttl', ' \n\t'), ('bad.ttl', 'garbage')]:
        put(filename, text)
    for paths in [('empty.ttl',), ('space.ttl',), ('absent.ttl',), ('.',), (a, a), (a, './a.ttl'), ('bad.ttl',)]:
        exc = raises(lambda: load_ontology(spec(*paths)))
        check('file error ' + repr(paths), isinstance(exc, OntologyLoadError) and paths[-1].strip('./') in str(exc))
    with patch.object(Path, 'read_bytes', side_effect=PermissionError('denied')):
        check('unreadable', isinstance(raises(lambda: load_ontology(spec(a))), OntologyLoadError))
    declared = OntologySpec('wrong', (OntologyDocument(a, 'xml'),), str(base))
    with patch('rdflib.graph.Graph.parse', autospec=True, side_effect=ValueError('bad')) as parse:
        exc = raises(lambda: load_ontology(declared))
        check('declared never retried', isinstance(exc, OntologyLoadError) and 'xml' in str(exc)
              and a in str(exc) and parse.call_count == 1)
    for payload in [{'@context': 'https://remote/context'}, {'x': {'@context': ['http://remote/c', {}]}},
                    {'@context': {'@import': 'https://remote/c'}}]:
        put('remote.jsonld', json.dumps(payload))
        check('remote context refused', isinstance(raises(lambda: load_ontology(spec('remote.jsonld'))), OntologyLoadError))
    for fmt, text in [('nt', '<http://a> <http://b> <http://c> .'),
                      ('nquads', '<http://a> <http://b> <http://c> <http://g> .'),
                      ('trig', '<http://g> { <http://a> <http://b> <http://c> . }'),
                      ('n3', '<http://a> <http://b> <http://c> .'),
                      ('json-ld', '{"@id":"http://a","http://b":{"@id":"http://c"}}'),
                      ('xml', '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="http://a"><b xmlns="http://" rdf:resource="http://c"/></rdf:Description></rdf:RDF>')]:
        put('syntax', text)
        result = load_ontology(OntologySpec(fmt, (OntologyDocument('syntax', fmt),), str(base)))
        check('supported ' + fmt, len(result.graph) == 1)
    ident = ontology_identity(spec(a, b))
    check('name ignored', ident == ontology_identity(OntologySpec('renamed', spec(a, b).documents, str(base))))
    check('path ignored', ontology_identity(spec(a)) == ontology_identity(spec(duplicate)))
    check('order matters', ident != ontology_identity(spec(b, a)))
    check('policy matters', ident != ontology_identity(spec(a, b, imports='none')))
    check('unresolved policy matters', ident != ontology_identity(spec(a, b, unresolved_imports='error')))
    check('declared format matters', ontology_identity(spec(a)) != ontology_identity(
        OntologySpec('x', (OntologyDocument(a, 'turtle'),), str(base))))
    before = ontology_identity(spec(a, import_map={'iri': b}))
    put(b, (base / b).read_text() + '\n')
    check('mapped bytes matter', before != ontology_identity(spec(a, import_map={'iri': b})))
    check('bytes matter', ident != ontology_identity(spec(a, b)))
    check('missing map error at identity', isinstance(raises(lambda: ontology_identity(spec(a, import_map={'iri': 'absent'}))), OntologyLoadError))
    with patch('rdflib.graph.Graph.parse', side_effect=AssertionError('must not parse')):
        check('identity without parse', ontology_identity(spec(a)).startswith('ont-'))
    mapping = spec(a, b, import_map={'iri': b}).to_mapping()
    check('mapping roundtrip', OntologySpec.from_mapping(mapping, str(base)).to_mapping() == mapping)
    for value in [{}, {'name': 'x', 'documents': []}, {'name': 'x', 'documents': [3]},
                  {'name': 'x', 'documents': [{'path': a}], 'imports': 'remote'},
                  {'name': 'x', 'documents': [{'path': a}], 'unresolved_imports': 'ignore'},
                  {'name': 'x', 'documents': [{'path': a}], 'import_map': {'iri': 3}}]:
        check('invalid mapping', isinstance(raises(lambda: OntologySpec.from_mapping(value, str(base))), OntologyLoadError))
    check('URI objects present', URIRef('http://example.org/a') in set(loaded.graph.subjects()))


def review_regressions(base):
    """Review findings 2, 3 and 5."""
    trig = base / 'r2.trig'
    ttl = base / 'r2.ttl'
    data = '<https://example.org/g> { <https://example.org/s> <https://example.org/p> <https://example.org/o> . }'
    trig.write_text(data, encoding='utf-8')
    ttl.write_text(data, encoding='utf-8')
    a = OntologySpec('r2', (OntologyDocument(str(trig)),), str(base))
    b = OntologySpec('r2', (OntologyDocument(str(ttl)),), str(base))
    check('R2 identity includes the effective (detected) format', ontology_identity(a) != ontology_identity(b))
    urn = base / 'r3.ttl'
    urn.write_text('<urn:s> <urn:p> <urn:o> .', encoding='utf-8')
    try:
        loaded = load_ontology(OntologySpec('r3', (OntologyDocument(str(urn)),), str(base)))
    except OntologyLoadError:
        loaded = None
    check('R3 a .ttl document starting with <urn:...> is Turtle, not XML',
          loaded is not None and len(loaded.graph) == 1 and loaded.sources[0].format == 'turtle')
    owl = base / 'r3.owl'
    owl.write_text('<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description '
                   'rdf:about="urn:a"><rdf:type rdf:resource="urn:C"/></rdf:Description></rdf:RDF>', encoding='utf-8')
    check('R3 RDF/XML without declaration is still detected as XML by its namespace declaration',
          load_ontology(OntologySpec('r3x', (OntologyDocument(str(owl)),), str(base))).sources[0].format == 'xml')
    untyped = base / 'r5.ttl'
    untyped.write_text('@prefix owl: <http://www.w3.org/2002/07/owl#> .\n'
                       '<https://example.org/onto> owl:imports <https://example.org/missing> .', encoding='utf-8')
    strict = OntologySpec('r5', (OntologyDocument(str(untyped)),), str(base), unresolved_imports='error')
    check('R5 an owl:imports on an untyped subject is enforced (error policy refuses)',
          isinstance(raises(lambda: load_ontology(strict)), OntologyLoadError))
    lenient = load_ontology(OntologySpec('r5', (OntologyDocument(str(untyped)),), str(base)))
    check('R5 ... and recorded as unresolved (complete False) under the record policy',
          [i['status'] for i in lenient.imports] == ['unresolved'] and not lenient.complete)


def main():
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        synthetic(Path(folder))
        review_regressions(Path(folder))
    guard, urlguard = offline()
    with guard, urlguard:
        for spec in real_specs():
            then = time.perf_counter()
            loaded = load_ontology(spec)
            check('real ' + spec.name, len(loaded.graph) > 0)
            print(f'SMOKE {spec.name}: files={len(loaded.sources)} triples={len(loaded.graph)} '
                  f'imports={json.dumps(loaded.imports)} seconds={time.perf_counter()-then:.3f}', flush=True)
        empty = OntologySpec('empty', (OntologyDocument('external/nl2shacl/dataset/dcat-dataset/ontology/dct.ttl'),), str(ROOT))
        check('documented empty dct', isinstance(raises(lambda: load_ontology(empty)), OntologyLoadError))
    print(f'Loader elapsed: {time.perf_counter()-start:.3f}s')
    print(f'{CHECKS} checks, ' + ('FAILED' if FAILED else 'all passed'), flush=True)
    return bool(FAILED)


if __name__ == '__main__':
    raise SystemExit(main())
