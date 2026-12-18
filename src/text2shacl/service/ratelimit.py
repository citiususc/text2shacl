"""Durable sliding-window HTTP admission and explicitly trusted proxy traversal."""
import ipaddress
import math
import time

from .errors import ServiceError
from .jobs import require_workspace


def client_ip(peer, forwarded, trusted_proxies):
    try:
        address = ipaddress.ip_address(peer)
    except ValueError:
        # A non-IP ASGI peer (e.g. TestClient) is never treated as a proxy.
        return peer or 'unknown'
    networks = [ipaddress.ip_network(network) for network in trusted_proxies]

    def trusted(value):
        return any(value.version == network.version and value in network for network in networks)

    if not trusted(address) or not forwarded:
        return str(address)
    hops = forwarded.split(',')
    if len(hops) > 64:
        return str(address)
    try:
        for hop in reversed(hops):
            if not trusted(address):
                break
            address = ipaddress.ip_address(hop.strip())
    except ValueError:
        return str(ipaddress.ip_address(peer))
    return str(address)


class HTTPRateLimiter:
    def __init__(self, db, settings, clock=time.time):
        self.db, self.settings, self.clock = db, settings, clock

    def prune(self):
        """Purge expired IP/workspace keys even when no new request arrives."""
        with self.db.transaction() as connection:
            return connection.execute('DELETE FROM rate_requests WHERE at<=?',
                (self.clock() - self.settings.window_seconds,)).rowcount

    def check(self, ip=None, workspace=None):
        if not self.settings.enabled:
            return
        pairs = []
        if ip is not None:
            pairs.append(('ip:' + ip, self.settings.requests_per_ip))
        if workspace is not None:
            pairs.append(('ws:' + workspace, self.settings.requests_per_workspace))
        now, window = self.clock(), self.settings.window_seconds
        refused = None
        with self.db.transaction() as connection:
            if workspace is not None:
                require_workspace(connection, workspace)
            connection.execute('DELETE FROM rate_requests WHERE at<=?', (now - window,))
            retries = []
            for key, limit in pairs:
                count, first = connection.execute('SELECT count(*),min(at) FROM rate_requests WHERE key=?',
                                                  (key,)).fetchone()
                if count >= limit:
                    retries.append(max(1, math.ceil(first + window - now)))
            refused = max(retries, default=None)
            if refused is None:
                connection.executemany('INSERT INTO rate_requests(key,at) VALUES(?,?)', [(key, now) for key, _ in pairs])
        if refused is not None:
            raise ServiceError('RATE_LIMITED', 'Request rate limit exceeded.', 429, retryable=True,
                               details={'retry_after_seconds': refused}, retry_after=refused)
