"""Real multipart parser and ASGI upload, bounded bytes, rollback and disconnect cleanup; offline."""
from tests.support.api.support import Checks, Clock, scratch, settings, test_loop
import time
from fastapi.testclient import TestClient
from text2shacl.api.app import create_app
from text2shacl.api.schemas import Error, Ontology
from text2shacl.service.errors import ServiceError
from text2shacl.service.manager import Service
from tests.integration.api.test_api_catalog import TTL


def body(data=TTL, name='file', filename='Books.ttl'):
    return (b'--BOUND\r\nContent-Disposition: form-data; name="' + name.encode() + b'"; filename="' +
            filename.encode() + b'"\r\nContent-Type: text/turtle\r\n\r\n' + data + b'\r\n--BOUND--\r\n')


def feed(writer, chunks):
    deadline = time.monotonic() + 10
    for chunk in chunks:
        while not writer.feed(chunk):
            if time.monotonic() > deadline:
                raise TimeoutError('upload did not consume its bounded queue')
            time.sleep(0.001)
    return writer.future.result(timeout=10)


def main():
    c, clock = Checks(), Clock()
    with scratch() as directory:
        config = settings(directory, remote=True)
        config = config.model_copy(update={'quotas': config.quotas.model_copy(update={'max_workspace_bytes': 1000000})})
        service = Service(config, clock)
        responses = []
        with TestClient(create_app(config, service), base_url='https://service.invalid',
                        backend_options={'loop_factory': test_loop}) as client:
            a, b = [client.post('/workspaces').json() for _ in range(2)]
            owner, foreign = [{'Authorization': 'Bearer ' + entry['capability']} for entry in (a, b)]
            result = client.post('/ontologies', files={'file': ('../../private/Books.ttl', TTL, 'text/turtle')}, headers=owner)
            c.check(result.status_code == 201 and Ontology.model_validate(result.json()).name == 'Books.ttl',
                    'multipart upload streams and registers a typed lexical entry with a safe filename')
            entry = result.json()
            result = client.post('/ontologies', files={'file': ('Other.ttl', TTL)}, headers=owner)
            c.check(result.status_code == 200 and result.json()['ontology_id'] == entry['ontology_id'],
                    'duplicate upload returns 200 with the original id')
            result = client.post('/ontologies', files={'file': ('Books.ttl', TTL)}, headers=foreign)
            c.check(result.status_code == 201 and result.json()['ontology_id'] != entry['ontology_id'],
                    'identical upload in another workspace is independently registered')
            client.cookies.clear()
            c.check(client.post('/ontologies', files={'file': ('Books.ttl', TTL)}).status_code == 401,
                    'upload cannot use another workspace or bypass capability authorization')
            private = service.workspaces.root / a['workspace_id']
            for url, content, status in (
                ('/ontologies', b'not multipart', 422),
                ('/ontologies', body(name='token', filename='synthetic-server-token'), 422),
                ('/ontologies', body(data=b''), 422),
                ('/ontologies', body()[:-15], 422),
                ('/ontologies?format=pickle', body(), 422),
                ('/ontologies?token=synthetic-server-token', body(), 422),
                ('/ontologies', body(data=b'x' * 4097), 413),
            ):
                result = client.post(url, content=content, headers=dict(owner, **{
                    'Content-Type': 'multipart/form-data; boundary=BOUND', 'Content-Length': '1'}))
                c.check(result.status_code == status and Error.model_validate(result.json()).code in
                        ('VALIDATION_ERROR', 'UNKNOWN_FIELD', 'PAYLOAD_TOO_LARGE'),
                        'malformed, unsupported and oversized upload has a safe typed error')
                responses.append(result.text)
                c.check(not list(private.glob('upload-*')), 'rejected upload leaves no staging directory')
            result = client.post('/ontologies', files=[('file', ('a.ttl', TTL)), ('file', ('b.ttl', TTL))], headers=owner)
            c.check(result.status_code == 422 and len([entry for entry in client.get('/ontologies', headers=owner).json()
                                                      if entry['origin'] == 'private']) == 1,
                    'two file parts are rejected atomically without publishing either')
            xml = b'<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:owl="http://www.w3.org/2002/07/owl#"><owl:Class rdf:about="urn:XMLBook"/></rdf:RDF>'
            jsonld = b'{"@context":{"owl":"http://www.w3.org/2002/07/owl#"},"@id":"urn:JSONBook","@type":"owl:Class"}'
            for format, data in (('xml', xml), ('nt', b'<urn:NTBook> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#Class> .'),
                                 ('n3', TTL + b'# n3 upload\n'), ('json-ld', jsonld)):
                result = client.post('/ontologies?format=' + format, files={'file': ('book', data)}, headers=owner)
                c.check(result.status_code == 201 and result.json()['format'] == format,
                        'allowlisted format is parsed through the canonical loader: ' + format)
            for forbidden in ('/home/', 'model_io', 'prompt-text', 'synthetic-server-token', a['capability'], b['capability']):
                c.check(all(forbidden not in text for text in responses), 'serialized upload errors exclude private markers')
            # Feed genuinely fragmented multipart bytes to the same worker/parser;
            # TestClient may coalesce a request generator into one ASGI chunk.
            writer = service.ingest.open(a['workspace_id'], 'multipart/form-data; boundary=BOUND', 'turtle')
            payload = body(TTL + b'# fragmented upload\n')
            uploaded, created = feed(writer, [payload[i:i + 3] for i in range(0, len(payload), 3)] + [None])
            writer.thread.join()
            c.check(created and uploaded['triples'] == 2, 'arbitrary three-byte multipart chunks preserve the original RDF')
            writer = service.ingest.open(a['workspace_id'], 'multipart/form-data; boundary=BOUND', 'turtle')
            c.check(writer.feed(body()[:-15]), 'incomplete upload accepted only into bounded staging')
            writer.cancel()
            writer.thread.join(timeout=10)
            c.raises(ServiceError, lambda: writer.future.result(timeout=1), 'disconnect rejects an incomplete file', 'VALIDATION_ERROR')
            c.check(not writer.thread.is_alive() and not list(private.glob('upload-*')),
                    'disconnect releases the writer, staging and workspace lease')
            pending = service.ingest.open(a['workspace_id'], 'multipart/form-data; boundary=BOUND', 'turtle')
            c.check(pending.feed(body()[:-15]), 'shutdown probe leaves a genuine incomplete upload')
        c.check(not pending.thread.is_alive() and not list(private.glob('upload-*')),
                'service shutdown joins in-flight uploads and removes their staging files')
        c.raises(ServiceError, lambda: pending.future.result(timeout=1), 'shutdown does not publish an incomplete entry', 'VALIDATION_ERROR')
    c.finish()


if __name__ == '__main__':
    main()
