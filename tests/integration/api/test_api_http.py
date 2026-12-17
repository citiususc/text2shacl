"""Offline TestClient management contract; security greps are assertions, not manual inspection."""
from pathlib import Path
import sys
from tests.support.api.support import Checks, Clock, ROOT, scratch, settings, test_loop
import contextlib
import io
import json
import os
from unittest.mock import patch
from fastapi.testclient import TestClient
from pydantic import ValidationError
from text2shacl.api.app import create_app
from text2shacl.api.schemas import TranslationRequest, BatchRequest, Error, Workspace, WorkspaceCreated, WorkspaceCreateRequest, Health, Capabilities, Ontology
from text2shacl.cli import serve_main
from text2shacl.service.manager import Service
from text2shacl.service.settings import DeploymentSettings, HTTPRate, load_settings


def openapi_documentation_checks(c, schema):
    """Every public model has an English description, a description per field and examples that validate;
    every operation has a summary and a description, and a documented success response."""
    import inspect
    from pydantic import BaseModel
    import text2shacl.api.schemas as public
    models = [m for _, m in inspect.getmembers(public, inspect.isclass)
              if issubclass(m, BaseModel) and m.__module__ == public.__name__ and m is not public.PublicModel]
    undocumented = [m.__name__ for m in models if not (m.__doc__ or '').strip()]
    c.check(len(models) >= 20 and not undocumented, f'every public model has a description ({undocumented})')
    fields = [f'{m.__name__}.{name}' for m in models for name, field in m.model_fields.items() if not field.description]
    c.check(not fields, f'every public field has a description ({fields})')
    unexampled = [m.__name__ for m in models if not m.model_json_schema().get('examples')]
    c.check(not unexampled, f'every public model has examples ({unexampled})')
    invalid = []
    for m in models:
        for example in m.model_json_schema().get('examples', []):
            try:
                m.model_validate(example)
            except Exception:
                invalid.append(m.__name__)
    c.check(not invalid, f'every example validates against its own model ({invalid})')
    operations = [(path, method, op) for path, item in schema['paths'].items() for method, op in item.items()]
    bare = [f'{method} {path}' for path, method, op in operations
            if not op.get('summary') or not op.get('description')]
    c.check(len(operations) == 32 and not bare, f'every operation has a summary and a description ({bare})')
    text = [f'{method} {path}' for path, method, op in operations
            if not (op['summary'] + op['description']).isascii()]
    c.check(not text, f'operation documentation is plain English text ({text})')
    undescribed = []
    for path, method, op in operations:
        success = {code: response for code, response in op['responses'].items() if code.startswith('2')}
        for code, response in success.items():
            content = response.get('content', {})
            if code == '204':
                ok = not content
            elif 'application/json' in content:
                ok = bool(content['application/json'].get('schema', {}).get('$ref')
                          or content['application/json'].get('schema', {}).get('items', {}).get('$ref'))
            else:
                ok = bool(content) and bool(response.get('description'))
            if not ok or not success:
                undescribed.append(f'{method} {path} {code}')
    c.check(not undescribed, f'every success response names its public model or its media type ({undescribed})')


def main():
    c, clock = Checks(), Clock()
    with scratch() as directory:
        config = settings(directory, remote=True)
        raw = config.model_dump()
        for key in ('quotas', 'rate_limit', 'budget', 'local', 'workers', 'expose_docs', 'trusted_proxies', 'cors_origins',
                    'workspace_ttl_seconds', 'providers', 'persistence_level'):
            incomplete = dict(raw)
            incomplete.pop(key)
            c.raises(ValidationError, lambda r=incomplete: DeploymentSettings.model_validate(r), 'remote rejects missing ' + key)
        for key, value in (('workers', 2), ('workspace_ttl_seconds', float('inf')), ('cors_origins', ('*',)),
                           ('providers', ({'provider': 'huggingface', 'chat': ('x/y',), 'embedding': ('x/y',)},))):
            invalid = dict(raw, **{key: value})
            c.raises(ValidationError,
                     lambda r=invalid: DeploymentSettings.model_validate(r), 'remote rejects invalid ' + key)
        invalid = dict(raw)
        invalid['quotas'] = dict(raw['quotas']); invalid['quotas'].pop('max_terms')
        c.raises(ValidationError, lambda: DeploymentSettings.model_validate(invalid), 'remote rejects missing nested quota')
        c.raises(ValidationError, lambda: DeploymentSettings(data_root=directory, token='synthetic-server-token'), 'settings reject credentials')
        service = Service(config, clock)
        app = create_app(config, service)
        @app.post('/schema-probe')
        def schema_probe(body: TranslationRequest):
            return {'accepted': True}

        serialized = []
        with TestClient(app, backend_options={'loop_factory': test_loop}, base_url='https://service.invalid', raise_server_exceptions=True) as client:
            response = client.get('/health')
            c.check(response.status_code == 200 and Health.model_validate(response.json()).status == 'ok', 'liveness without auth')
            rejected_method = client.post('/health')
            c.check(rejected_method.status_code == 405 and Error.model_validate(rejected_method.json()).code == 'METHOD_NOT_ALLOWED'
                    and 'GET' in rejected_method.headers['Allow'], 'method errors preserve a safe Allow header and common body')
            c.check(client.get('/docs').status_code == 404 and client.get('/openapi.json').status_code == 404,
                    'docs and schema disabled by admin')
            created = client.post('/workspaces')
            c.check(created.status_code == 201, 'anonymous creation returns 201')
            rejected = client.post('/workspaces', json={'token': 'synthetic-server-token', 'deployment_mode': 'local'})
            c.check(rejected.status_code == 422 and Error.model_validate(rejected.json()).code == 'UNKNOWN_FIELD',
                    'workspace creation rejects unknown sensitive fields instead of ignoring them')
            serialized.append(rejected.text)
            first = WorkspaceCreated.model_validate(created.json())
            cookie = created.headers['set-cookie']
            c.check(all(value in cookie.lower() for value in ('httponly', 'secure', 'samesite=strict')), 'remote browser cookie hardened')
            c.check(client.get('/workspaces/current').json()['workspace_id'] == first.workspace_id, 'cookie accepted for safe methods')
            c.check(client.delete('/workspaces/current').status_code == 401, 'cookie cannot authorize mutation')
            second = client.post('/workspaces').json()
            headers = {'Authorization': 'Bearer ' + first.capability}
            c.check(client.get('/workspaces/current', headers=headers).json()['workspace_id'] == first.workspace_id,
                    'header scope takes priority over another cookie')
            c.check(client.get('/capabilities', headers=headers).status_code == 200, 'capabilities require and accept authorization')
            capability_response = client.get('/capabilities', headers=headers)
            c.check(Capabilities.model_validate(capability_response.json()).execution_available is True,
                    'configured runtime execution is available')
            client.cookies.clear()
            c.check(client.get('/capabilities').status_code == 401, 'missing bearer and cookie refused')
            c.check(client.get('/capabilities', headers={'Authorization': 'Bearer invalid'}).status_code == 401,
                    'invalid bearer refused')
            c.check(client.get('/capabilities', headers={'Authorization': 'Basic synthetic-server-token'}).status_code == 401,
                    'unsupported authorization refused')
            for body in ({'token': 'synthetic-server-token', 'model_io': 'prompt-text'},
                         {'requirement': ['/home/private'], 'ontology_id': 'invalid'}):
                result = client.post('/schema-probe', json=body, headers=headers)
                c.check(result.status_code == 422 and Error.model_validate(result.json()).code in
                        ('UNKNOWN_FIELD', 'VALIDATION_ERROR'), 'Pydantic HTTP errors use safe common schema')
                serialized.append(result.text)
            # Errors are schema checked and scanned, including a malicious path and raw exception.
            for path in ('/missing', '/home/synthetic-server-token/model_io'):
                result = client.get(path, headers=headers)
                Error.model_validate(result.json())
                serialized.append(result.text)
            with patch.object(service.workspaces, 'current', side_effect=RuntimeError('prompt-text model_io /home/private synthetic-server-token')):
                result = client.get('/workspaces/current', headers=headers)
                c.check(result.status_code == 500 and Error.model_validate(result.json()).code == 'INTERNAL_ERROR',
                        'internal exception sanitized to correlation id')
                serialized.append(result.text)
            serialized.append(capability_response.text)
            serialized.append(client.get('/workspaces/current', headers=headers).text)
            for forbidden in ('prompt-text', 'model_io', '/home/', 'synthetic-server-token', first.capability, second['capability']):
                c.check(all(forbidden not in text for text in serialized), 'serialized public responses omit ' +
                        ('capability value' if forbidden in (first.capability, second['capability']) else forbidden))
            clock.advance(301)
            result = client.get('/capabilities', headers=headers)
            c.check(result.status_code == 410 and result.json()['code'] == 'WORKSPACE_EXPIRED', 'expired capability gives 410')
            c.check(first.workspace_id not in result.text, 'expiry error contains no old resource identifiers')
            c.check(client.post('/workspaces').status_code == 201, 'new workspace after expiry')
        # Cross-process lifetime owner is enforced, even with separate Service objects.
        owner, other = Service(config, clock), Service(config, clock)
        owner.start()
        try:
            c.raises(RuntimeError, other.start, 'second process owner refused')
        finally:
            owner.stop(); other.stop()
        local = settings(directory + '/local', expose_docs=True)
        with TestClient(create_app(local), base_url='http://localhost', backend_options={'loop_factory': test_loop}, client=('127.0.0.1', 1234)) as client:
            c.check(client.get('/capabilities').status_code == 200, 'local explicit loopback bypass')
            result = client.get('/capabilities', headers={'Host': 'untrusted.invalid'})
            c.check(result.status_code == 400 and Error.model_validate(result.json()).code == 'VALIDATION_ERROR',
                    'local browser host cannot rebind a public hostname to loopback')
            with patch.object(client.app.state.service.workspaces, 'create') as create:
                result = client.post('/workspaces', headers={'Origin': 'https://untrusted.invalid'})
                c.check(result.status_code == 400 and not create.called, 'cross-origin local mutation refused before creating a workspace')
            c.check(client.post('/workspaces', headers={'Origin': 'http://localhost'}).status_code == 201,
                    'same-origin local mutation remains usable')
            schema = client.get('/openapi.json').json()
            expected_paths = {'/health', '/capabilities', '/workspaces', '/workspaces/current',
                '/ontologies', '/ontologies/{ontology_id}', '/ontologies/{ontology_id}/prepare',
                '/translations', '/batches', '/runs', '/runs/{run_id}', '/runs/{run_id}/result',
                '/runs/{run_id}/result/shacl', '/runs/{run_id}/events', '/runs/{run_id}/items',
                '/runs/{run_id}/items/{item_id}', '/runs/{run_id}/items/{item_id}/result',
                '/runs/{run_id}/items/{item_id}/result/shacl', '/runs/{run_id}/reviews',
                '/runs/{run_id}/reviews/{interaction_id}/resolve'}
            expected_paths.update('/runs/{run_id}/' + action for action in ('pause', 'resume', 'cancel', 'understanding', 'generation', 'composition'))
            expected_paths.update('/runs/{run_id}/items/{item_id}/' + phase for phase in ('understanding', 'generation', 'composition'))
            c.check(set(schema['paths']) == expected_paths,
                    'OpenAPI represents implemented management routes only')
            c.check(client.get('/docs').status_code == 200 and client.get('/redoc').status_code == 200, 'docs enabled by admin')
            c.check('HTTPBearer' in schema['components']['securitySchemes'], 'OpenAPI documents bearer security')
            original = client.get('/workspaces/current').json()['workspace_id']
            previous_capability = (Path(local.data_root) / 'local-capability').read_text()
            c.check(client.delete('/workspaces/current').status_code == 204, 'local default can be explicitly deleted')
            c.check(client.get('/workspaces/current').json()['workspace_id'] != original, 'next loopback request creates a fresh persistent default')
            c.check(client.get('/workspaces/current', headers={'Authorization': 'Bearer ' + previous_capability}).status_code == 410,
                    'deleting default revokes old local capability')
            c.check(all(secret not in json.dumps(schema) for secret in ('/home/', 'synthetic-server-token', 'model_io')),
                    'OpenAPI contains no private paths or credentials')
        for model in (Error, Workspace, WorkspaceCreated, WorkspaceCreateRequest, Health, Capabilities, Ontology):
            c.check(all(model.model_validate(example) for example in model.model_json_schema()['examples']),
                    'OpenAPI examples validate: ' + model.__name__)
        openapi_documentation_checks(c, schema)
        limited = settings(directory + '/rate-http', cors_origins=('https://synthetic-client.invalid',),
                           rate_limit=HTTPRate(enabled=True, requests_per_ip=1))
        limited_service = Service(limited, clock)
        with TestClient(create_app(limited, limited_service), base_url='http://localhost',
                        client=('127.0.0.1', 1234), backend_options={'loop_factory': test_loop}) as client:
            client.get('/health')
            result = client.get('/health', headers={'Origin': 'https://synthetic-client.invalid'})
            c.check(result.status_code == 429 and Error.model_validate(result.json()).code == 'RATE_LIMITED'
                    and int(result.headers['Retry-After']) > 0, 'HTTP quota response carries common body and retry time')
            c.check(result.headers.get('access-control-allow-origin') == 'https://synthetic-client.invalid'
                    and 'Retry-After' in result.headers.get('access-control-expose-headers', ''),
                    'allowed browser origin can read quota failures and Retry-After')
            result = client.options('/workspaces', headers={'Origin': 'https://untrusted.invalid',
                                    'Access-Control-Request-Method': 'POST'})
            c.check(result.status_code == 400 and Error.model_validate(result.json()).code == 'VALIDATION_ERROR'
                    and 'access-control-allow-origin' not in result.headers, 'disallowed CORS preflight has common safe error body')
        # Schemas have no text/batch business caps, and no policy override fields.
        body = dict(requirement='r' * 1000000, ontology_id='ont_' + 'a' * 32, domain_context='d' * 100000,
                    generation_guidance='g' * 100000)
        c.check(len(TranslationRequest.model_validate(body).requirement) == 1000000, 'long requirement preserved without truncation')
        for key in ('provider', 'endpoint', 'token', 'prompt', 'workflow', 'deployment_mode', 'quota'):
            c.raises(ValidationError, lambda k=key: TranslationRequest.model_validate(dict(body, **{k: 'forbidden'})),
                     'unknown policy field rejected: ' + key)
        batch = BatchRequest.model_validate({'mode': 'independent', 'items': [body] * 1000})
        c.check(len(batch.items) == 1000, 'no batch business item cap')
        c.raises(ValidationError, lambda: BatchRequest.model_validate({'mode': 'combined', 'items': [dict(body, interaction_mode='hitl')]}),
                 'combined HITL rejected')
        with patch('uvicorn.run') as start, contextlib.redirect_stderr(io.StringIO()):
            c.check(serve_main(['--host', '0.0.0.0']) == 2 and not start.called, 'local non-loopback bind refused without opening socket')
        local_file = Path(directory) / 'serve.yaml'
        local_file.write_text(json.dumps({'deployment_mode': 'local', 'data_root': directory + '/serve'}))
        with patch('uvicorn.run') as start, patch.dict(os.environ, {'WEB_CONCURRENCY': '1', 'UVICORN_WORKERS': '1'}), \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            c.check(serve_main(['--settings', str(local_file)]) == 0 and start.call_args.kwargs['host'] == '127.0.0.1'
                    and start.call_args.kwargs['workers'] == 1 and start.call_args.kwargs['proxy_headers'] is False
                    and start.call_args.kwargs['access_log'] is False,
                    'CLI preserves socket peer and starts one loopback process (server mocked)')
        c.check('no inference provider' in errors.getvalue() and 'REPORT.md' not in errors.getvalue(),
                'serve without a provider says translations are refused; it cites no development report')
        provided = Path(directory) / 'serve-provided.yaml'
        provided.write_text(json.dumps({'deployment_mode': 'local', 'data_root': directory + '/serve-provided',
                                        'providers': [{'provider': 'databricks', 'chat': ['gpt-oss-120b']}]}))
        with patch('uvicorn.run') as start, contextlib.redirect_stderr(io.StringIO()) as errors:
            c.check(serve_main(['--settings', str(provided)]) == 0 and start.called and not errors.getvalue(),
                    f'serve with a provider starts without any warning ({errors.getvalue().strip()[:80]})')
        invalid_file = Path(directory) / 'invalid.yaml'
        invalid_file.write_text('bogus: [synthetic-admin-marker')
        with patch('uvicorn.run') as start, contextlib.redirect_stderr(io.StringIO()) as errors:
            c.check(serve_main(['--settings', str(invalid_file)]) == 2 and not start.called
                    and 'synthetic-admin-marker' not in errors.getvalue(), 'malformed admin YAML is rejected without echoing file contents')
        # Missing extra is tested without importing/starting a provider or server.
        with patch.dict(sys.modules, {'fastapi': None}), contextlib.redirect_stderr(io.StringIO()) as errors:
            c.check(serve_main([]) == 2 and "'api' extra" in errors.getvalue(), 'serve import guard names missing api extra')
        with patch.dict(sys.modules, {'python_multipart': None}), contextlib.redirect_stderr(io.StringIO()) as errors:
            c.check(serve_main([]) == 2 and "'api' extra" in errors.getvalue(),
                    'serve refuses missing multipart dependency before starting anything')
            c.raises(RuntimeError, lambda: create_app(settings(directory)),
                     'app factory names missing api extra when multipart is unavailable')
        c.check(load_settings(ROOT / 'examples/service/local.example.yaml').deployment_mode == 'local', 'local example validates')
        c.check(load_settings(ROOT / 'examples/service/remote.example.yaml').deployment_mode == 'remote', 'synthetic remote example validates')
    c.finish()


if __name__ == '__main__':
    main()
