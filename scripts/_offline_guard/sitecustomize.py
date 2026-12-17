"""Process-start guard for offline tests, including their Python subprocesses."""
import ipaddress
import os
import sys


def _local(host):
    if host in (None, '', 'localhost', b'localhost'):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _audit(event, args):
    if event == 'socket.getaddrinfo' and not _local(args[0]):
        raise RuntimeError('Text2SHACL offline guard: outbound DNS denied')
    if event in ('socket.connect', 'socket.sendto'):
        address = args[1] if event == 'socket.connect' else args[-1]
        if isinstance(address, tuple) and not _local(address[0]):
            raise RuntimeError('Text2SHACL offline guard: outbound connection denied')


sys.addaudithook(_audit)
os.environ['PYTHON_DOTENV_DISABLED'] = '1'
# Do not even open a local .env. Explicit synthetic dotenv parsing remains available to tests.
try:
    import dotenv
    import dotenv.main
    dotenv.load_dotenv = dotenv.main.load_dotenv = lambda *a, **k: False
except ImportError:
    pass

# Block by HTTP request destination as well: a local HTTP proxy must not turn
# an allowed loopback connection into a real provider call. MockTransport and
# patched provider functions are untouched.
try:
    import httpx
    _sync_request = httpx.HTTPTransport.handle_request
    _async_request = httpx.AsyncHTTPTransport.handle_async_request

    def _guarded_request(self, request):
        if not _local(request.url.host):
            raise RuntimeError('Text2SHACL offline guard: outbound HTTP denied')
        return _sync_request(self, request)

    async def _guarded_async_request(self, request):
        if not _local(request.url.host):
            raise RuntimeError('Text2SHACL offline guard: outbound HTTP denied')
        return await _async_request(self, request)

    httpx.HTTPTransport.handle_request = _guarded_request
    httpx.AsyncHTTPTransport.handle_async_request = _guarded_async_request
except ImportError:
    pass
