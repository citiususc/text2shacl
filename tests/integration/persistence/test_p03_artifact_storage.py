"""Full run artifacts share content-addressed storage with canonical phase writer."""
import tempfile
import hashlib
from pathlib import Path
import shutil
from text2shacl.runtime.tracing.recorder import TraceRecorder
from text2shacl.runtime.tracing import TraceConfig
from text2shacl.runtime.persistence.records import write_case_records, artifact_path

# A fresh private directory per execution (never inside the repository: frozen trees are read-only).
ROOT = Path(tempfile.mkdtemp(prefix='text2shacl-p03-artifacts-'))
BODY = '@prefix sh: <http://www.w3.org/ns/shacl#> .\n<urn:s> a sh:NodeShape .\n'
CHECKS = []

def check(name, value):
    CHECKS.append(bool(value))
    print(('ok   ' if value else 'FAIL ') + name)

def main():
    if ROOT.exists():
        shutil.rmtree(ROOT)
    trace = ROOT / 'trace'
    recorder = TraceRecorder(TraceConfig(level='FULL', layout='run', run_directory=str(trace)), system_id='full',
        graph={'agents': []}, node_specs={}, run_id='p03', configuration={}, run_input={})
    first = recorder._artifact('S000001', {'name': 'C1-initial.ttl', 'content': BODY})
    second = recorder._artifact('S000002', {'name': 'C1-approved.ttl', 'content': BODY})
    third = recorder._artifact('S000003', {'name': 'C1-other.rq', 'content': BODY})
    recorder.finish('completed')
    recorder.persist()
    digest = hashlib.sha256(BODY.encode()).hexdigest()
    check('trace artifacts address content by hash', first['path'] == f'artifacts/{digest}.ttl')
    check('step lineage retains names but shares one physical body', first['path'] == second['path'] == third['path'] and first['name'] != second['name'])
    check('canonical artifact lookup resolves recorder body', artifact_path(str(trace), digest) == str(trace / first['path']))
    write_case_records(str(ROOT), level='full', request={}, result={'status': 'READY'}, shape=BODY,
        details={'phase_records': {'generation': {'artifact_versions': [{'turtle': BODY}]}}})
    files = list((trace / 'artifacts').iterdir())
    check('phase writer and recorder never duplicate same bytes', len(files) == 1 and files[0].read_text() == BODY)
    # Classic trace layout stays compatible; recovery state is separate.
    legacy = TraceRecorder(TraceConfig(level='FULL'), system_id='full', graph={'agents': []}, node_specs={},
        run_id='legacy', configuration={}, run_input={})
    check('classic artifact paths unchanged', legacy._artifact('S1', {'name': 'C1.ttl', 'content': BODY})['path'] == 'artifacts/S1-C1.ttl')
    print(f'{len(CHECKS)} checks, ' + ('all passed' if all(CHECKS) else 'FAILED'))
    return 0 if all(CHECKS) else 1

if __name__ == '__main__':
    raise SystemExit(main())
