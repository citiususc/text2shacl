"""HTTP adapters for canonical runtime jobs, results, control, reviews and SSE."""
import asyncio
import json
import threading

from text2shacl.service.errors import ServiceError, not_found
from .schemas import (TranslationRequest, BatchRequest, Accepted, RunSnapshot, ResultProjection,
                      PhaseProjection, ResolveRequest, PrepareRequest, ItemState, Reviews)

TURTLE = {200: {'content': {'text/turtle': {}}, 'description': 'The SHACL document, as Turtle.'}}


def install(app, service, authorized, bearer):
    from fastapi import Depends, Request, Response, Security, Body
    from starlette.responses import StreamingResponse

    def snapshot(workspace, run):
        job = service.jobs.get(workspace, run)
        try:
            items = service.results.items(workspace, run)
        except ServiceError:
            items = []
        progress = {'total': len(items) if items else 1, 'completed': sum(item['status'] in ('READY', 'REVIEW_REQUIRED', 'FAILED') for item in items)}
        if not items and job['status'] == 'COMPLETED':
            progress['completed'] = 1
        with service.events.lock:
            incomplete = run in service.events.incomplete
        return dict(run_id=run, kind=job['kind'], status=job['status'], result_status=job['result_status'],
            pause_reason=job['pause_reason'], late_request=job['late_request'], error_code=job['error_code'],
            queue_position=job['queue_position'], workspace_queue_position=job['workspace_queue_position'],
            progress_incomplete=job['progress_incomplete'] or incomplete, progress_detail=service.progress_detail(),
            created_at=job['created'], updated_at=job['updated'],
            progress=progress, links={'self': '/runs/' + run, 'events': '/runs/' + run + '/events', 'result': '/runs/' + run + '/result'})

    def accepted(workspace, job):
        # The response reads the request it admitted: it holds the workspace's files, so a deletion meanwhile is the
        # retryable 409 of a workspace in use, never a 500.
        with service.workspaces.lease(workspace):
            value = snapshot(workspace, job['id'])
            payload, _ = service.executor.payload(workspace, job['id'])
        return dict(run_id=job['id'], status=job['status'], links=value['links'],
                    items=[{'item_id': entry['_item_id']} for entry in payload.get('items', [])])

    @app.post('/translations', status_code=202, response_model=Accepted, dependencies=[Security(bearer)],
              summary='Queue one requirement', description='Returns before inference completes. Configuration is restricted to deployment capabilities.')
    def translate(body: TranslationRequest, workspace=Depends(authorized)):
        return accepted(workspace, service.submit(workspace, body.model_dump()))

    @app.post('/batches', status_code=202, response_model=Accepted, dependencies=[Security(bearer)],
              summary='Queue an independent or combined batch',
              description='Returns before inference completes. A batch is one run: its items run in order. A '
                          'combined batch is automatic, shares one ontology and yields one SHACL document.')
    def batch(body: BatchRequest, workspace=Depends(authorized)):
        return accepted(workspace, service.submit(workspace, body.model_dump(), kind='batch'))

    @app.post('/ontologies/{ontology_id}/prepare', status_code=202, response_model=Accepted, dependencies=[Security(bearer)],
              summary='Queue private ontology indexing', description='Shared preinstalled indexes require administrator preparation.')
    def prepare(ontology_id: str, body: PrepareRequest = Body(default_factory=PrepareRequest), workspace=Depends(authorized)):
        metadata = service.catalog.get(workspace, ontology_id)
        if metadata['origin'] == 'preinstalled':
            raise ServiceError('PREINSTALLED_READ_ONLY', 'Administrator preparation is required.', 403)
        return accepted(workspace, service.submit(workspace, dict(ontology_id=ontology_id, **body.model_dump()), kind='prepare_ontology'))

    @app.get('/runs', response_model=list[RunSnapshot], dependencies=[Security(bearer)], summary='List workspace runs',
             description='Every run of the workspace, with its durable status.')
    def runs(workspace=Depends(authorized)):
        return [snapshot(workspace, job['id']) for job in service.jobs.list(workspace)]

    @app.get('/runs/{run_id}', response_model=RunSnapshot, dependencies=[Security(bearer)], summary='Read durable run status',
             description='Status, queue position, progress and links. Another workspace\'s run is 404.')
    def run(run_id: str, workspace=Depends(authorized)):
        return snapshot(workspace, run_id)

    @app.get('/runs/{run_id}/result', response_model=ResultProjection, dependencies=[Security(bearer)], summary='Read a persisted result',
             description='The public projection of the persisted result; 409 while no result is persisted.')
    def result(run_id: str, workspace=Depends(authorized)):
        return service.results.result(workspace, run_id)

    @app.get('/runs/{run_id}/result/shacl', dependencies=[Security(bearer)], summary='Download the delivered SHACL',
             description='The persisted SHACL document, as Turtle.', response_class=Response, responses=TURTLE)
    def shacl(run_id: str, workspace=Depends(authorized)):
        return Response(service.results.shacl(workspace, run_id), media_type='text/turtle',
                        headers={'Content-Disposition': 'attachment; filename="' + run_id + '.ttl"'})

    @app.get('/runs/{run_id}/items', response_model=list[ItemState], dependencies=[Security(bearer)],
             summary='Read stable batch item states', description='Every item of a batch run, in request order.')
    def items(run_id: str, workspace=Depends(authorized)):
        return service.results.items(workspace, run_id)

    @app.get('/runs/{run_id}/items/{item_id}', response_model=ItemState, dependencies=[Security(bearer)],
             summary='Read one batch item', description='One item\'s state; an unknown item is 404.')
    def item(run_id: str, item_id: str, workspace=Depends(authorized)):
        return next((entry for entry in service.results.items(workspace, run_id) if entry['item_id'] == item_id), None) or (_ for _ in ()).throw(not_found())

    @app.get('/runs/{run_id}/items/{item_id}/result', response_model=ResultProjection, dependencies=[Security(bearer)], summary='Read an item result',
             description='The public projection of one item\'s persisted result.')
    def item_result(run_id: str, item_id: str, workspace=Depends(authorized)):
        return service.results.result(workspace, run_id, item_id)

    @app.get('/runs/{run_id}/items/{item_id}/result/shacl', dependencies=[Security(bearer)], summary='Download an item SHACL document',
             description='One item\'s persisted SHACL document, as Turtle.', response_class=Response, responses=TURTLE)
    def item_shacl(run_id: str, item_id: str, workspace=Depends(authorized)):
        return Response(service.results.shacl(workspace, run_id, item_id), media_type='text/turtle',
                        headers={'Content-Disposition': 'attachment; filename="' + item_id + '.ttl"'})

    def phase_endpoint(phase, item=False):
        if item:
            def read(run_id: str, item_id: str, workspace=Depends(authorized)):
                return service.results.phase(workspace, run_id, phase, item_id)
        else:
            def read(run_id: str, workspace=Depends(authorized)):
                return service.results.phase(workspace, run_id, phase)
        return read
    for phase in ('understanding', 'generation', 'composition'):
        for is_item in (False, True):
            path = '/runs/{run_id}/' + ('items/{item_id}/' if is_item else '') + phase
            app.add_api_route(path, phase_endpoint(phase, is_item), methods=['GET'], response_model=PhaseProjection,
                              dependencies=[Security(bearer)], summary='Read persisted ' + phase + ' records',
                              description='The ' + phase + ' records the ' + ('item' if is_item else 'run')
                              + ' persisted, projected to public fields; persisted is false when there are none.',
                              operation_id=('item_' if is_item else '') + phase)

    @app.get('/runs/{run_id}/reviews', response_model=Reviews, dependencies=[Security(bearer)],
             summary='Read pending interactions and informative reviews',
             description='While the run waits for review: the interactions to answer, each with its options and '
                         'checkpoint_version. Once a result exists: its informative reviews.')
    def reviews(run_id: str, workspace=Depends(authorized)):
        return service.reviews.pending(workspace, run_id)

    @app.post('/runs/{run_id}/reviews/{interaction_id}/resolve', status_code=202, response_model=Accepted,
              dependencies=[Security(bearer)], summary='Answer one pending interaction',
              description='Exactly one option for a single interaction, with the listed checkpoint_version (another '
                          'version is 409). Other takes text: typed term/value JSON where the runtime permits '
                          'provide; otherwise it delegates automatically with a note. An accepted answer is '
                          'consumed once and requeues the run.')
    def resolve(run_id: str, interaction_id: str, body: ResolveRequest, workspace=Depends(authorized)):
        return accepted(workspace, service.reviews.resolve(workspace, run_id, interaction_id, body.model_dump()))

    def control_endpoint(action):
        def act(run_id: str, workspace=Depends(authorized)):
            return snapshot(workspace, service.control(workspace, run_id, action)['id'])
        return act
    CONTROL = {
        'pause': 'A running run stops at its next safe point with a checkpoint (PAUSE_REQUESTED, then PAUSED). '
                 'Only a running run can be paused (409 otherwise); a request after its last safe point ends it '
                 'normally, with late_request pause.',
        'resume': 'A paused run is queued again and continues from its checkpoint (409 in any other status).',
        'cancel': 'Immediate for a queued, paused or waiting run; a running run stops at its next safe point. '
                  'Terminal: a cancelled run is never resumed.'}
    for action in ('pause', 'resume', 'cancel'):
        app.add_api_route('/runs/{run_id}/' + action, control_endpoint(action), methods=['POST'],
                          response_model=RunSnapshot, dependencies=[Security(bearer)], summary=action.title() + ' a run',
                          description=CONTROL[action], operation_id=action + '_run')

    streams = {}
    stream_lock = threading.Lock()

    def loop_time():
        return asyncio.get_running_loop().time()
    @app.get('/runs/{run_id}/events', dependencies=[Security(bearer)], summary='Replay and tail public events',
             description='Server-sent events after the cursor (the after parameter or Last-Event-ID): '
                         'status_changed, queue_position, step, interaction_requested and result_ready, each with '
                         'its sequence as the event id, and heartbeat. The stream ends after the run\'s closing '
                         'event. An expired cursor receives reset with the snapshot link. Disconnecting never '
                         'cancels the run.',
             response_class=Response,
             responses={200: {'content': {'text/event-stream': {}}, 'description': 'The event stream.'}})
    async def events(request: Request, run_id: str, after: int = 0, workspace=Depends(authorized)):
        service.jobs.get(workspace, run_id)
        try:
            cursor = int(request.headers.get('last-event-id', after))
            if cursor < 0:
                raise ValueError()
        except (ValueError, TypeError):
            raise ServiceError('VALIDATION_ERROR', 'Event cursor must be a nonnegative integer.', 422) from None
        with stream_lock:
            if streams.get(workspace, 0) >= service.settings.rate_limit.max_streams_per_workspace:
                raise ServiceError('RATE_LIMITED', 'Too many open event streams.', 429, retryable=True, retry_after=1)
            streams[workspace] = streams.get(workspace, 0) + 1
        capability = request.headers.get('authorization', '')
        capability = capability[7:] if capability.startswith('Bearer ') else request.cookies.get('t2s_ws')
        async def generate():
            nonlocal cursor
            terminal_since = None
            try:
                while True:
                    if await request.is_disconnected():
                        return
                    try:
                        if capability:
                            service.workspaces.verify(capability, touch=False)
                        else:
                            service.workspaces.current(workspace)
                        job = service.jobs.get(workspace, run_id)
                    except ServiceError:
                        return
                    rows = service.events.read(workspace, run_id, cursor)
                    with service.events.lock:
                        incomplete = run_id in service.events.incomplete
                    if incomplete or job['progress_incomplete'] or rows and cursor and rows[0]['seq'] > cursor + 1:
                        yield 'event: reset\ndata: ' + json.dumps({'snapshot': '/runs/' + run_id}) + '\n\n'
                        return
                    for row in rows:
                        cursor = row['seq']
                        yield 'id: ' + str(cursor) + '\nevent: ' + row['type'] + '\ndata: ' + json.dumps(row) + '\n\n'
                    if job['status'] in ('COMPLETED', 'FAILED', 'CANCELLED'):
                        # The status is committed before the worker writes its closing event: close once that
                        # event is sent (or after a bounded grace, e.g. a job ended by restart recovery).
                        closing = service.events.terminal_seq(workspace, run_id)
                        terminal_since = terminal_since or loop_time()
                        if closing is not None and cursor >= closing or loop_time() - terminal_since > 5.0:
                            return
                    yield 'event: heartbeat\ndata: {}\n\n'
                    await asyncio.sleep(0.5)
            finally:
                with stream_lock:
                    streams[workspace] -= 1
                    if not streams[workspace]:
                        del streams[workspace]
        return StreamingResponse(generate(), media_type='text/event-stream', headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})
