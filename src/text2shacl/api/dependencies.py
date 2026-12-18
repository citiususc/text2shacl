"""Capability checks are central and independent of client-supplied workspace IDs."""
import ipaddress
from urllib.parse import urlsplit

from text2shacl.service.errors import ServiceError

def workspace(request):
    service = request.app.state.service
    settings = service.settings
    authorization = request.headers.get('authorization')
    if authorization is not None:
        scheme, _, capability = authorization.partition(' ')
        if scheme.lower() != 'bearer' or not capability or ' ' in capability:
            raise ServiceError('CAPABILITY_REQUIRED', 'A workspace capability is required.', 401)
        identifier = service.workspaces.verify(capability)
    elif request.method in ('GET', 'HEAD', 'OPTIONS') and settings.deployment_mode == 'remote' \
            and request.cookies.get('t2s_ws'):
        identifier = service.workspaces.verify(request.cookies['t2s_ws'])
    else:
        peer = request.client.host if request.client else ''
        try:
            loopback = ipaddress.ip_address(peer).is_loopback
        except ValueError:
            loopback = False
        if settings.deployment_mode == 'local' and settings.local.allow_loopback_without_capability and loopback:
            if service._process_fd is None:
                raise ServiceError('SERVICE_UNAVAILABLE', 'Service has not started.', 503)
            # Deleting the persistent default revokes its capability. The next
            # explicit loopback request creates a fresh default atomically.
            identifier = service.workspaces.local()
        else:
            raise ServiceError('CAPABILITY_REQUIRED', 'A workspace capability is required.', 401)
    service.rate.check(workspace=identifier)
    return identifier


def check_local_browser(request, settings):
    """Loopback binding alone does not authenticate a browser's Host/Origin."""
    if settings.deployment_mode != 'local':
        return
    try:
        host = request.url.hostname
        trusted_host = host == 'localhost' or ipaddress.ip_address(host).is_loopback
    except ValueError:
        trusted_host = False
    if not trusted_host:
        raise ServiceError('VALIDATION_ERROR', 'Local service requires a loopback host.', 400)
    origin = request.headers.get('origin')
    if not origin or request.method in ('GET', 'HEAD', 'OPTIONS') or origin in settings.cors_origins:
        return

    def identity(value, *, from_origin=False):
        try:
            parsed = urlsplit(value)
            if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
                return None
            if from_origin and (parsed.path or parsed.query or parsed.fragment):
                return None
            port = parsed.port if parsed.port is not None else (443 if parsed.scheme == 'https' else 80)
            return parsed.scheme, parsed.hostname, port
        except ValueError:
            return None

    if identity(origin, from_origin=True) is None or identity(origin, from_origin=True) != identity(str(request.base_url)):
        raise ServiceError('VALIDATION_ERROR', 'Request origin is not allowed.', 400)
