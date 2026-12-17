"""The HTTP adapter of the service: routes, authentication and errors. Jobs, results and
events are the service's (``text2shacl.service``); execution is the canonical runtime's."""
from contextlib import asynccontextmanager
from typing import Literal
import asyncio

from text2shacl.service.errors import ServiceError
from text2shacl.service.manager import Service
from text2shacl.service.ratelimit import client_ip
from .dependencies import workspace, check_local_browser
from .errors import install_errors, response, internal_response
from .schemas import Capabilities, Error, Health, Workspace, WorkspaceCreated, WorkspaceCreateRequest, Ontology


def create_app(settings, service=None):
    try:
        import importlib
        importlib.import_module('python_multipart')
        from fastapi import Body, Depends, FastAPI, Query, Request, Response, Security
        from fastapi.security import HTTPBearer
        from fastapi.middleware.cors import CORSMiddleware
        from starlette.concurrency import run_in_threadpool
    except ImportError as exc:
        raise RuntimeError("Serving HTTP requires the 'api' extra: install text2shacl[api].") from exc
    class PublicCORSMiddleware(CORSMiddleware):
        def preflight_response(self, request_headers):
            result = super().preflight_response(request_headers)
            if result.status_code >= 400:
                safe = response(ServiceError('VALIDATION_ERROR', 'CORS request rejected.', 400))
                for name, value in result.headers.items():
                    if name.lower() not in ('content-type', 'content-length'):
                        safe.headers[name] = value
                return safe
            return result

    bearer = HTTPBearer(auto_error=False, description='Anonymous workspace capability returned once at creation.')

    def authorized(request: Request):
        return workspace(request)

    if service is not None and service.settings != settings:
        raise ValueError('Injected service settings must match application settings.')
    service = service or Service(settings)

    @asynccontextmanager
    async def lifespan(app):
        await run_in_threadpool(service.start)
        try:
            yield
        finally:
            await run_in_threadpool(service.stop)

    app = FastAPI(title='Text2SHACL service', version='1', lifespan=lifespan,
                  description='Anonymous capability-protected workspaces. Execution is blocked pending runtime hooks.',
                  docs_url='/docs' if settings.expose_docs else None,
                  redoc_url='/redoc' if settings.expose_docs else None,
                  openapi_url='/openapi.json' if settings.expose_docs else None,
                  responses={code: {'model': Error} for code in (400, 401, 404, 405, 409, 410, 413, 422, 429, 500, 503)})
    app.state.service = service
    install_errors(app)

    @app.middleware('http')
    async def protect_ip(request, call_next):
        peer = request.client.host if request.client else 'unknown'
        try:
            await run_in_threadpool(service.rate.check, client_ip(peer, request.headers.get('x-forwarded-for'),
                                                                settings.trusted_proxies))
            check_local_browser(request, settings)
            result = await call_next(request)
        except ServiceError as exc:
            result = response(exc)
        except Exception:
            # Catch before Starlette ServerErrorMiddleware re-raises to Uvicorn:
            # raw exception messages/paths must not enter server traceback logs.
            result = internal_response()
        result.headers['Cache-Control'] = 'no-store'
        result.headers['X-Content-Type-Options'] = 'nosniff'
        return result

    @app.get('/health', response_model=Health, summary='Check liveness',
             description='Answers without a capability; says whether translations can run.')
    def health():
        return Health(execution_available=bool(settings.providers))

    @app.post('/workspaces', status_code=201, response_model=WorkspaceCreated,
              summary='Create an anonymous workspace',
              description='Returns the capability once. Use a Bearer header for mutations. Remote cookies are safe-method only.')
    def create_workspace(response: Response, payload: WorkspaceCreateRequest = Body(default_factory=WorkspaceCreateRequest)):
        created = service.workspaces.create()
        if settings.deployment_mode == 'remote':
            response.set_cookie('t2s_ws', created['capability'], httponly=True, secure=True, samesite='strict', path='/')
        return created

    @app.get('/workspaces/current', response_model=Workspace, dependencies=[Security(bearer)],
             summary='Read the current workspace', description='The workspace of the presented capability.')
    def current(identifier=Depends(authorized)):
        return service.workspaces.current(identifier)

    @app.delete('/workspaces/current', status_code=204, dependencies=[Security(bearer)],
                summary='Delete the current workspace', description='Cancel active work before deletion.')
    def delete_workspace(identifier=Depends(authorized)):
        service.workspaces.delete(identifier)
        return Response(status_code=204, headers={'Cache-Control': 'no-store'},
                        media_type=None)

    @app.get('/capabilities', response_model=Capabilities, dependencies=[Security(bearer)],
             summary='Read allowed deployment capabilities',
             description='The models, interaction modes and batch modes a request may choose.')
    def capabilities(identifier=Depends(authorized)):
        return settings.capabilities()

    @app.get('/ontologies', response_model=list[Ontology], dependencies=[Security(bearer)],
             summary='List visible ontologies',
             description='Preinstalled ontologies and the workspace\'s private ones.')
    def ontologies(identifier=Depends(authorized)):
        return service.catalog.list(identifier, include_preinstalled=True)

    @app.post('/ontologies', response_model=Ontology, status_code=201, dependencies=[Security(bearer)],
              summary='Upload one private ontology',
              description='Streams one file under the workspace byte limit. Duplicate bytes return the original entry with status 200.',
              responses={200: {'model': Ontology}},
              openapi_extra={'requestBody': {'required': True, 'content': {'multipart/form-data': {'schema': {
                  'type': 'object', 'additionalProperties': False, 'required': ['file'],
                  'properties': {'file': {'type': 'string', 'format': 'binary', 'description': 'One RDF ontology file.'}}}}}}})
    async def upload_ontology(request: Request, response: Response,
                              format: Literal['turtle', 'xml', 'nt', 'n3', 'json-ld'] = Query(default='turtle'),
                              identifier=Depends(authorized)):
        if set(request.query_params) - {'format'}:
            raise ServiceError('UNKNOWN_FIELD', 'Unknown upload query field.', 422)
        writer = service.ingest.open(identifier, request.headers.get('content-type', ''), format)
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                while not writer.feed(chunk):
                    await asyncio.sleep(0.01)
            while not writer.feed(None):
                await asyncio.sleep(0.01)
            entry, created = await asyncio.wrap_future(writer.future)
            response.status_code = 201 if created else 200
            return entry
        finally:
            writer.cancel()
            await run_in_threadpool(writer.thread.join)

    @app.get('/ontologies/{ontology_id}', response_model=Ontology, dependencies=[Security(bearer)],
             summary='Read ontology metadata',
             description='One visible ontology; another workspace\'s private ontology is 404.')
    def ontology(ontology_id: str, identifier=Depends(authorized)):
        return service.catalog.get(identifier, ontology_id)

    @app.delete('/ontologies/{ontology_id}', status_code=204, dependencies=[Security(bearer)],
                summary='Remove a private ontology',
                description='An unfinished run reference prevents removal; terminal references retain reproducible files.')
    def delete_ontology(ontology_id: str, identifier=Depends(authorized)):
        service.catalog.delete(identifier, ontology_id)
        return Response(status_code=204)

    from .run_routes import install
    install(app, service, authorized, bearer)

    # Outer CORS also covers rate-limit and sanitized failure responses.
    app.add_middleware(PublicCORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=True,
                       allow_methods=['GET', 'POST', 'DELETE'],
                       allow_headers=['Authorization', 'Content-Type', 'Last-Event-ID'], expose_headers=['Retry-After'])
    return app
