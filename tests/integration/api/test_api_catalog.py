"""Private ontology registration, canonical store reuse, quotas and isolation; offline."""
from tests.support.api.support import Checks, Clock, scratch, settings, test_loop
import hashlib
import uuid
from text2shacl.service.catalog import Catalog
from text2shacl.service.db import Database
from text2shacl.service.errors import ServiceError
from text2shacl.service.jobs import Jobs
from text2shacl.service.settings import Quotas
from text2shacl.service.workspaces import Workspaces
from text2shacl.service.manager import Service
from text2shacl.api.app import create_app
from text2shacl.api.schemas import Ontology, Error
from fastapi.testclient import TestClient

TTL = b'''@prefix ex: <https://catalog.invalid/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Book a owl:Class; rdfs:label "Book" .
'''


def upload(catalog, workspace, data=TTL, format='turtle', name='Books'):
    staging = catalog.workspaces.root / workspace / ('upload-' + uuid.uuid4().hex)
    staging.write_bytes(data)
    try:
        return catalog.register(workspace, staging, format=format, name=name)
    finally:
        staging.unlink(missing_ok=True)


def main():
    c, clock = Checks(), Clock()
    with scratch() as directory:
        config = settings(directory, remote=True)
        db = Database(directory)
        workspaces = Workspaces(db, config, clock)
        catalog = Catalog(workspaces)
        credentials = [workspaces.create() for _ in range(2)]
        a, b = [item['workspace_id'] for item in credentials]
        first, created = upload(catalog, a, name='../../../../private/Books.ttl')
        identifier = first['ontology_id']
        c.check(created and identifier.startswith('ont_') and first['name'] == 'Books.ttl',
                'publication uses an opaque id and a safe presentation basename')
        c.check(first['content_sha256'] == hashlib.sha256(TTL).hexdigest() and first['triples'] == 2 and first['terms'] == 1,
                'catalog metadata comes from the actual canonical loader and store')
        c.check(first['preparation']['status'] == 'READY' and first['indexes'] == [],
                'lexical entry is complete without claiming an embedding index')
        c.check(catalog.get(a, identifier) == first and catalog.list(a) == [first], 'private entry is queryable by its owner')
        same, created = upload(catalog, a)
        c.check(not created and same == first and len(catalog.list(a)) == 1, 'same-workspace duplicate bytes return the original entry')
        other, created = upload(catalog, b)
        c.check(created and other['ontology_id'] != identifier and other['identity'] == first['identity'],
                'identical bytes in another workspace create its own opaque catalog entry')
        c.check(all((workspaces.root / ws / 'ontology_store' / first['identity']).is_dir() for ws in (a, b)),
                'identical ontologies are prepared under both private roots')
        c.check(catalog.content(a, identifier) == (TTL, 'turtle', first['identity']),
                'execution input retains original bytes and the canonical store identity')
        source = workspaces.root / a / 'uploads' / (identifier + '.ttl')
        source.write_bytes(b'corrupt content')
        c.raises(ServiceError, lambda: catalog.content(a, identifier),
                 'execution refuses corrupted original bytes before constructing a run', 'SERVICE_UNAVAILABLE')
        source.write_bytes(TTL)
        service = Service(config, clock)
        with TestClient(create_app(config, service), base_url='https://service.invalid',
                        backend_options={'loop_factory': test_loop}) as client:
            owner, foreign = [{'Authorization': 'Bearer ' + item['capability']} for item in credentials]
            c.check(client.get('/ontologies').status_code == 401, 'HTTP catalog requires a capability')
            response = client.get('/ontologies/' + identifier, headers=owner)
            c.check(response.status_code == 200 and Ontology.model_validate(response.json()).ontology_id == identifier,
                    'HTTP metadata is the typed projection of the real catalog record')
            c.check([entry['ontology_id'] for entry in client.get('/ontologies', headers=foreign).json()
                     if entry['origin'] == 'private'] == [other['ontology_id']],
                    'HTTP listing contains only the owning workspace entries')
            responses = [response.text]
            for method in (client.get, client.delete):
                response = method('/ontologies/' + identifier, headers=foreign)
                c.check(response.status_code == 404 and Error.model_validate(response.json()).code == 'NOT_FOUND',
                        'HTTP foreign access and mutation use the same safe 404')
                responses.append(response.text)
            for value in ('/home/', 'model_io', 'prompt-text', 'synthetic-server-token', credentials[0]['capability']):
                c.check(all(value not in response for response in responses), 'catalog HTTP response excludes private marker')
            extra, _ = upload(catalog, a, TTL + b'ex:Extra a owl:Class .')
            referenced_run = service.jobs.submit(a)['id']
            with service.db.transaction() as connection:
                service.catalog.reference(connection, a, extra['ontology_id'], referenced_run)
            response = client.delete('/ontologies/' + extra['ontology_id'], headers=owner)
            c.check(response.status_code == 409 and Error.model_validate(response.json()).code == 'ONTOLOGY_IN_USE',
                    'HTTP refuses deleting an ontology referenced by an unfinished run')
            service.jobs.transition(a, referenced_run, 'CANCELLED')
            c.check(client.delete('/ontologies/' + extra['ontology_id'], headers=owner).status_code == 204,
                    'owner may unlink a private ontology after its referenced run is terminal')
            c.check(client.get('/ontologies/' + extra['ontology_id'], headers=owner).status_code == 404,
                    'removed HTTP catalog entry is unavailable')
        c.check(all(value not in str(first) for value in ('/home/', 'model_io', 'ontology_store', 'capability')),
                'public catalog projection contains no internal paths, model IO or capability')
        for operation in (lambda: catalog.get(b, identifier), lambda: catalog.delete(b, identifier),
                          lambda: catalog.content(b, identifier)):
            c.raises(ServiceError, operation, 'foreign resource is indistinguishable from absent', 'NOT_FOUND')
        c.raises(ServiceError, lambda: upload(catalog, a, b'invalid rdf'), 'malformed RDF publishes no entry', 'VALIDATION_ERROR')
        c.raises(ServiceError, lambda: upload(catalog, a, format='pickle'), 'executable upload formats are refused', 'VALIDATION_ERROR')
        contexts = b'{"@context":"https://must-not-be-fetched.invalid/context","@id":"urn:x"}'
        c.raises(ServiceError, lambda: upload(catalog, a, contexts, 'json-ld'), 'JSON-LD remote context is refused before parser fetch', 'VALIDATION_ERROR')
        xml = '<!DOCTYPE rdf:RDF [<!ENTITY x SYSTEM "file:///must-not-be-read">]><rdf:RDF/>'
        for data in (xml.encode(), xml.encode('utf-16'), xml.encode('utf-32')):
            c.raises(ServiceError, lambda data=data: upload(catalog, a, data, 'xml'),
                     'XML external DTD/entity is refused in every tested encoding', 'VALIDATION_ERROR')
        imports = TTL + b'ex:Book owl:imports <https://must-not-be-fetched.invalid/ontology> .'
        c.raises(ServiceError, lambda: upload(catalog, a, imports), 'remote OWL imports are refused without following them', 'VALIDATION_ERROR')
        jobs = Jobs(db, config.quotas, clock)
        run = jobs.submit(a)['id']
        with db.transaction() as connection:
            catalog.reference(connection, a, identifier, run)
        c.raises(ServiceError, lambda: catalog.delete(a, identifier), 'unfinished run reference prevents deletion', 'ONTOLOGY_IN_USE')
        with db.transaction() as connection:
            c.raises(ServiceError, lambda: catalog.reference(connection, b, identifier, run),
                     'references enforce workspace scope for both run and ontology', 'NOT_FOUND')
        jobs.transition(a, run, 'CANCELLED')
        catalog.delete(a, identifier)
        c.check(catalog.list(a) == [] and (workspaces.root / a / 'ontology_store' / first['identity']).exists(),
                'unlink hides entry while terminal run retains its reproducible files')
        c.raises(ServiceError, lambda: catalog.get(a, identifier), 'deleted entry cannot be selected by id', 'NOT_FOUND')
        c.check(catalog.get(b, other['ontology_id'])['ontology_id'] == other['ontology_id'], 'deletion never affects foreign duplicate')
        catalog.delete(b, other['ontology_id'])
        c.check(not (workspaces.root / b / 'ontology_store' / first['identity']).exists(),
                'an unreferenced private store entry is removed')
        reopened, created = upload(catalog, b)
        c.check(created and reopened['ontology_id'] == other['ontology_id'] and catalog.content(b, reopened['ontology_id'])[0] == TTL,
                'a deleted byte duplicate can be prepared and registered again consistently')
        clock.advance(301)
        workspaces.sweep()
        with db.read() as connection:
            c.check(connection.execute('SELECT count(*) FROM ontologies').fetchone()[0] == 0 and
                    connection.execute('SELECT count(*) FROM ontology_references').fetchone()[0] == 0,
                    'workspace expiry cascades all private catalog entries and references')
    for quota, value in (('max_upload_bytes', 1), ('max_triples', 1), ('max_terms', 1), ('max_workspace_bytes', 1)):
        with scratch() as directory:
            config = settings(directory, remote=True)
            config = config.model_copy(update={'quotas': config.quotas.model_copy(update={quota: value})})
            workspaces = Workspaces(Database(directory), config, clock)
            catalog = Catalog(workspaces)
            workspace = workspaces.create()['workspace_id']
            data = TTL + b'ex:Author a owl:Class .'
            c.raises(ServiceError, lambda: upload(catalog, workspace, data), quota + ' is enforced before publishing READY', 'PAYLOAD_TOO_LARGE')
            c.check(catalog.list(workspace) == [], 'quota failure publishes no catalog record')
            c.check(not [path for path in (workspaces.root / workspace / 'ontology_store').rglob('*') if path.is_file()],
                    'failed registration removes new prepared artifacts and its store lock file')
    with scratch() as directory:
        quotas = Quotas(max_upload_bytes=1, max_triples=1, max_terms=1, max_workspace_bytes=1)
        workspaces = Workspaces(Database(directory), settings(directory, quotas=quotas), clock)
        catalog = Catalog(workspaces)
        workspace = workspaces.create()['workspace_id']
        c.check(upload(catalog, workspace)[1], 'local registration has no business size, triple, term or storage quotas')
    c.finish()


if __name__ == '__main__':
    main()
