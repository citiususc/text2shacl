"""Atomic queue races, fairness, transitions and restart recovery; no execution substitutes."""
from tests.support.api.support import Checks, Clock, scratch, settings
from concurrent.futures import ThreadPoolExecutor
from text2shacl.service.db import Database
from text2shacl.service.errors import ServiceError
from text2shacl.service.jobs import Jobs
from text2shacl.service.settings import Quotas
from text2shacl.service.workspaces import Workspaces


def main():
    c, clock = Checks(), Clock()
    with scratch() as directory:
        config = settings(directory)
        db = Database(directory)
        ws = Workspaces(db, config, clock)
        a, b = ws.create()['workspace_id'], ws.create()['workspace_id']
        quotas = Quotas(max_active_jobs=2, max_active_jobs_per_workspace=1, max_queued_jobs=8)
        jobs = Jobs(db, quotas, clock)
        first, blocked, other = jobs.submit(a), jobs.submit(a), jobs.submit(b)
        c.check(jobs.get(a, blocked['id'])['queue_position'] == 2, 'global FIFO position before claims')
        c.check(jobs.claim()['id'] == first['id'], 'oldest eligible job claims first')
        c.check(jobs.claim()['id'] == other['id'], 'workspace limit skips blocked head without monopolizing slots')
        c.check(jobs.claim() is None, 'global concurrency bound')
        c.check(jobs.get(a, blocked['id'])['queue_position'] == 1, 'skipped head keeps its position')
        c.raises(ServiceError, lambda: jobs.get(b, first['id']), 'foreign snapshot indistinguishable from absent', 'NOT_FOUND')
        c.raises(ServiceError, lambda: jobs.transition(b, first['id'], 'CANCEL_REQUESTED'), 'foreign control refused', 'NOT_FOUND')
        c.raises(ServiceError, lambda: jobs.transition(a, first['id'], 'RUNNING'), 'invalid transition refused', 'INVALID_TRANSITION')
        jobs.transition(a, first['id'], 'PAUSE_REQUESTED')
        jobs.transition(a, first['id'], 'PAUSED', reason='manual', checkpoint=True)
        c.check(jobs.claim()['id'] == blocked['id'], 'paused job releases active slot')
        jobs.transition(a, blocked['id'], 'COMPLETED', result_status='FAILED')
        c.check(jobs.get(a, blocked['id'])['result_status'] == 'FAILED', 'functional failure is operational completion')
        c.raises(ServiceError, lambda: jobs.transition(a, blocked['id'], 'QUEUED'), 'terminal job cannot resume', 'INVALID_TRANSITION')
        jobs.transition(a, first['id'], 'QUEUED')
        c.check(jobs.get(a, first['id'])['queue_position'] == 1, 'manual resume re-enters queue')
        c.check(jobs.get(a, first['id'])['checkpoint'] == 1, 'requeued manual resume retains its durable checkpoint marker')
        jobs.transition(a, first['id'], 'CANCELLED')
        c.check(jobs.get(a, first['id'])['status'] == 'CANCELLED', 'queued cancellation terminal')
        jobs.transition(b, other['id'], 'WAITING_FOR_REVIEW', checkpoint=True)
        c.raises(ServiceError, lambda: jobs.transition(b, other['id'], 'QUEUED'), 'resume cannot bypass review', 'INVALID_TRANSITION')
        jobs.transition(b, other['id'], 'CANCELLED')
        c.check(jobs.get(b, other['id'])['status'] == 'CANCELLED', 'waiting cancellation terminal')
        queued = jobs.submit(a)
        with ThreadPoolExecutor(12) as pool:
            claims = list(pool.map(lambda _: jobs.claim(), range(24)))
        c.check([claim['id'] for claim in claims if claim] == [queued['id']], '24 concurrent claims execute one job once')
        jobs.transition(a, queued['id'], 'CANCEL_REQUESTED')
        c.check(jobs.recover(lambda *_: True) == 1 and jobs.get(a, queued['id'])['status'] == 'CANCELLED',
                'restart honours cancellation even with checkpoint')
        checkpointed, interrupted = jobs.submit(a), jobs.submit(b)
        jobs.claim(); jobs.claim()
        # Reconstruct facade over the same durable DB: no in-memory state participates.
        restarted = Jobs(Database(directory), quotas, clock)
        c.check(restarted.recover(lambda w, r: r == checkpointed['id']) == 2, 'restart discovers both interrupted workers')
        c.check(restarted.get(a, checkpointed['id'])['pause_reason'] == 'interrupted', 'valid interrupted checkpoint paused')
        c.check(restarted.get(b, interrupted['id'])['error_code'] == 'PROCESS_INTERRUPTED', 'missing checkpoint fails clearly')
        restarted.transition(a, checkpointed['id'], 'CANCELLED')
        c.check(restarted.get(a, checkpointed['id'])['status'] == 'CANCELLED', 'paused cancellation terminal')
        budgets = []
        for reason in ('manual', 'budget', 'interrupted'):
            job = jobs.submit(a)
            jobs.claim()
            jobs.transition(a, job['id'], 'PAUSED', reason=reason, checkpoint=True)
            budgets.append(job)
        c.check(jobs.requeue_budget(ws) == [budgets[1]['id']], 'budget reset requeues only budget pause')
        c.check(jobs.requeue_budget(ws) == [], 'repeated reset does not duplicate queued job')
        c.check(jobs.get(a, budgets[0]['id'])['status'] == 'PAUSED', 'manual pause persists through budget reset')
        # Saturated queue admission is atomic under concurrent requests.
        for job in jobs.list(a):
            if job['status'] == 'QUEUED':
                jobs.transition(a, job['id'], 'CANCELLED')
        small = Jobs(db, Quotas(max_queued_jobs=1), clock)
        def admit(_):
            try:
                return small.submit(b)['id']
            except ServiceError as exc:
                return exc.code
        with ThreadPoolExecutor(10) as pool:
            admitted = list(pool.map(admit, range(10)))
        c.check(admitted.count('QUEUE_FULL') == 9, 'last queue slot race admits exactly one')
        c.check(len([j for j in small.list(b) if j['status'] == 'QUEUED']) == 1, 'queue bound survives race')
    with scratch() as directory:
        config = settings(directory)
        db = Database(directory)
        ws = Workspaces(db, config, clock)
        a, b = ws.create()['workspace_id'], ws.create()['workspace_id']
        jobs = Jobs(db, config.quotas, clock)
        original = jobs.submit(a)
        jobs.claim()
        jobs.transition(a, original['id'], 'PAUSED', reason='manual', checkpoint=True)
        later = jobs.submit(b)
        jobs.transition(a, original['id'], 'QUEUED')
        c.check(jobs.get(a, original['id'])['queue_position'] == 1 and jobs.get(b, later['id'])['queue_position'] == 2,
                'resume preserves the stable original created sequence')
        c.check(jobs.claim()['id'] == original['id'], 'claim uses original creation FIFO after resume')
    c.finish()


if __name__ == '__main__':
    main()
