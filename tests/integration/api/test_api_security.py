"""Capabilities, TTL, scoped deletion, HTTP sliding windows and proxy spoofing; fake clock."""
from pathlib import Path
from tests.support.api.support import Checks, Clock, scratch, settings
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import stat
from text2shacl.service.db import Database
from text2shacl.service.errors import ServiceError
from text2shacl.service.jobs import Jobs
from text2shacl.service.ratelimit import HTTPRateLimiter, client_ip
from text2shacl.service.settings import HTTPRate
from text2shacl.service.workspaces import Workspaces


def main():
    c, clock = Checks(), Clock()
    with scratch() as directory:
        config = settings(directory, remote=True)
        db = Database(directory)
        ws = Workspaces(db, config, clock)
        a, b = ws.create(), ws.create()
        c.check(a['capability'] != b['capability'] and len(a['capability']) >= 43, '256-bit random capabilities independent')
        c.check(ws.verify(a['capability']) == a['workspace_id'], 'bearer capability maps only to its workspace')
        with db.read() as connection:
            row = connection.execute('SELECT * FROM workspaces WHERE id=?', (a['workspace_id'],)).fetchone()
            c.check(row['capability_hash'] == hashlib.sha256(a['capability'].encode()).hexdigest()
                    and a['capability'] not in str(dict(row)), 'remote storage keeps hash only')
        for value in (None, '', 'not-a-capability', 'x' * 257):
            c.raises(ServiceError, lambda v=value: ws.verify(v), 'invalid capability gives 401', 'CAPABILITY_REQUIRED')
        clock.advance(250)
        ws.verify(a['capability'])
        clock.advance(51)
        c.check(ws.verify(a['capability'], touch=False) == a['workspace_id'], 'client activity renews inactivity TTL')
        c.raises(ServiceError, lambda: ws.verify(b['capability']), 'abandoned workspace expires at TTL', 'WORKSPACE_EXPIRED')
        private = Path(directory) / 'workspaces' / b['workspace_id']
        (private / 'private.txt').write_text('private requirement')
        ws.sweep()
        c.check(not private.exists(), 'expiry removes private files')
        c.raises(ServiceError, lambda: ws.verify(b['capability']), 'expired token remains 410 without private content', 'WORKSPACE_EXPIRED')
        clock.advance(250)
        c.raises(ServiceError, lambda: ws.verify(a['capability'], touch=False), 'no-touch heartbeat does not renew workspace', 'WORKSPACE_EXPIRED')
        for phase in ('QUEUED', 'RUNNING', 'PAUSE_REQUESTED', 'CANCEL_REQUESTED'):
            created = ws.create()
            jobs = Jobs(db, config.quotas, clock)
            job = jobs.submit(created['workspace_id'])
            if phase != 'QUEUED':
                claimed = jobs.claim()
                # Cancel earlier queued protected rows to make this iteration independent.
                while claimed['id'] != job['id']:
                    jobs.transition(claimed['workspace_id'], claimed['id'], 'CANCELLED')
                    claimed = jobs.claim()
                if phase != 'RUNNING':
                    jobs.transition(created['workspace_id'], job['id'], phase)
            clock.advance(301)
            c.check(ws.verify(created['capability'], touch=False) == created['workspace_id'], phase + ' protects workspace from expiry')
            if phase == 'PAUSE_REQUESTED':
                jobs.transition(created['workspace_id'], job['id'], 'CANCEL_REQUESTED')
            target = 'CANCELLED'
            jobs.transition(created['workspace_id'], job['id'], target)
            c.raises(ServiceError, lambda: ws.verify(created['capability'], touch=False), 'protection ends after job terminal', 'WORKSPACE_EXPIRED')
        active = ws.create()
        jobs = Jobs(db, config.quotas, clock)
        job = jobs.submit(active['workspace_id'])
        jobs.claim()
        c.raises(ServiceError, lambda: ws.delete(active['workspace_id']), 'cannot delete directory in use by worker', 'INVALID_TRANSITION')
        jobs.transition(active['workspace_id'], job['id'], 'PAUSED', reason='manual', checkpoint=True)
        clock.advance(301)
        ws.sweep()
        c.check(not (Path(directory) / 'workspaces' / active['workspace_id']).exists(), 'paused job does not prevent cleanup')
        with db.read() as connection:
            c.check(connection.execute('SELECT count(*) FROM jobs WHERE workspace_id=?', (active['workspace_id'],)).fetchone()[0] == 0,
                    'expiry removes private job records')
        spent = ws.create()
        job = jobs.submit(spent['workspace_id'])
        jobs.claim()
        jobs.transition(spent['workspace_id'], job['id'], 'PAUSED', reason='budget', checkpoint=True)
        clock.advance(301)
        c.check(jobs.requeue_budget(ws) == [], 'budget reset cannot resurrect an inactive expired workspace')
        c.raises(ServiceError, lambda: ws.verify(spent['capability']), 'reset commits expiry before queue admission', 'WORKSPACE_EXPIRED')
        c.check(stat.S_IMODE(os.stat(db.path).st_mode) == 0o600, 'database file private')
        # Per-IP rate limit is independent of workspace identities and headers.
        rate = HTTPRateLimiter(db, HTTPRate(enabled=True, requests_per_ip=2, requests_per_workspace=1), clock)
        rate.check(ip='198.51.100.1'); rate.check(ip='198.51.100.1')
        c.raises(ServiceError, lambda: rate.check(ip='198.51.100.1'), 'multiple anonymous sessions cannot evade shared IP budget', 'RATE_LIMITED')
        current = ws.create()
        rate.check(workspace=current['workspace_id'])
        c.raises(ServiceError, lambda: rate.check(workspace=current['workspace_id']), 'workspace budget independent of IP', 'RATE_LIMITED')
        HTTPRateLimiter(db, HTTPRate(), clock).check(ip='198.51.100.1')
        c.check(True, 'local rate control disabled by default')
        clock.advance(60)
        c.check(rate.prune() == 3, 'idle-window pruning removes IP history without a new client request')
        rate.check(ip='198.51.100.1')
        with db.read() as connection:
            c.check(connection.execute('SELECT count(*) FROM rate_requests').fetchone()[0] == 1, 'IP history purged at window boundary')
        c.check(client_ip('198.51.100.1', '203.0.113.8', ()) == '198.51.100.1', 'untrusted forwarded header cannot spoof IP')
        proxies = ('10.0.0.0/8',)
        c.check(client_ip('10.0.0.2', '203.0.113.8, 198.51.100.1, 10.0.0.1', proxies) == '198.51.100.1',
                'rightmost untrusted hop selected')
        c.check(client_ip('10.0.0.2', 'invalid', proxies) == '10.0.0.2', 'malformed forwarding fails closed to peer')
        # Last rate slot race across independent limiter instances.
        def limited(_):
            try:
                HTTPRateLimiter(db, HTTPRate(enabled=True, requests_per_ip=1), clock).check(ip='203.0.113.7')
                return True
            except ServiceError:
                return False
        with ThreadPoolExecutor(12) as pool:
            c.check(sum(pool.map(limited, range(12))) == 1, 'durable HTTP rate race admits one')
    with scratch() as directory:
        local = settings(directory)
        ws = Workspaces(Database(directory), local, clock)
        identifier = ws.local()
        capability = (Path(directory) / 'local-capability').read_text()
        clock.advance(10000000)
        c.check(ws.verify(capability) == identifier and Workspaces(Database(directory), local, clock).local() == identifier,
                'persistent local workspace survives facade reconstruction and has no TTL')
        c.check(stat.S_IMODE((Path(directory) / 'local-capability').stat().st_mode) == 0o600, 'local capability mode 0600')
        shared = Path(directory) / 'shared'
        shared.mkdir()
        linked = Path(directory) / 'symlink'
        linked.symlink_to(shared, target_is_directory=True)
        c.raises(ValueError, lambda: Database(linked), 'storage symlink rejected')
    c.finish()


if __name__ == '__main__':
    main()
