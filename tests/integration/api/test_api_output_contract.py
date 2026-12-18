"""The shared disk change preserves service-owned trees and HTTP projections."""
import json
from pathlib import Path
from fastapi.testclient import TestClient
from tests.support.api.support import Checks, Clock, scratch, test_loop
from tests.integration.api.test_api_runs import service_for, Models, upload, wait, _owner
from tests.support.workflow import CORE
from text2shacl.api.app import create_app
from text2shacl.runtime.persistence.state_store import paths_for_state


def main():
    c = Checks()
    with scratch() as directory:
        for level in ('minimal', 'full'):
            config, service = service_for(str(Path(directory) / level), Clock(), Models(), persistence_level=level)
            with TestClient(create_app(config, service), base_url='http://localhost', client=('127.0.0.1', 1234),
                            backend_options={'loop_factory': test_loop}) as client:
                headers = {'Authorization': 'Bearer ' + client.post('/workspaces').json()['capability']}
                ontology = upload(client, headers)
                accepted = client.post('/translations', json={'requirement': CORE['text'], 'ontology_id': ontology}, headers=headers)
                c.check(accepted.status_code == 202, level + ': unchanged admission code')
                run = accepted.json()['run_id']
                state = wait(client, run, headers)
                private = service.executor.directory(*_owner(service, run))
                c.check(state['status'] == 'COMPLETED' and paths_for_state(private) is None,
                        level + ': managed service tree has no global runtime binding')
                c.check((private / 'resolved_config.json').is_file() and (private / 'manifest.json').is_file(),
                        level + ': existing private service evidence remains in place')
                body = client.get(f'/runs/{run}/result', headers=headers)
                c.check(body.status_code == 200 and body.json()['status'] == 'READY' and 'format' not in body.json(),
                        level + ': HTTP result remains a schema projection')
                phases = [client.get(f'/runs/{run}/{phase}', headers=headers).json() for phase in ('understanding', 'generation', 'composition')]
                c.check(all(p['persisted'] == (level == 'full') for p in phases), level + ': phase persisted availability unchanged')
                c.check(not list(private.rglob('model_io.jsonl')) and str(private) not in json.dumps(body.json()),
                        level + ': service never captures exchanges or exposes private paths')
    c.finish()


if __name__ == '__main__':
    main()
