"""All HTTP failures have one shape; validation errors never echo request values."""
import uuid

from text2shacl.service.errors import ServiceError


def response(error):
    from fastapi.responses import JSONResponse
    return JSONResponse(error.public(), status_code=error.status,
                        headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
                                 **({'Retry-After': str(error.retry_after)} if error.retry_after is not None else {})})


def internal_response():
    return response(ServiceError('INTERNAL_ERROR', 'Internal service error.', 500,
                                 details={'correlation_id': uuid.uuid4().hex}))


def install_errors(app):
    from fastapi.exceptions import RequestValidationError
    from starlette.exceptions import HTTPException
    @app.exception_handler(ServiceError)
    async def service_error(request, exc):
        return response(exc)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Locations and Pydantic messages may themselves contain arbitrary input
        # keys/provider values. Public errors deliberately contain no raw details.
        unknown = any(error['type'] == 'extra_forbidden' for error in exc.errors())
        if any('COMBINED_REQUIRES_AUTOMATIC' in error.get('msg', '') for error in exc.errors()):
            return response(ServiceError('COMBINED_REQUIRES_AUTOMATIC', 'Combined batches require automatic mode.', 422))
        return response(ServiceError('UNKNOWN_FIELD' if unknown else 'VALIDATION_ERROR',
                                     'Unknown request field.' if unknown else 'Request validation failed.', 422))

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        code = 'NOT_FOUND' if exc.status_code == 404 else 'METHOD_NOT_ALLOWED' if exc.status_code == 405 else 'HTTP_ERROR'
        result = response(ServiceError(code, 'Resource not found.' if exc.status_code == 404 else 'HTTP request rejected.',
                                       exc.status_code))
        if exc.status_code == 405:
            provided = (exc.headers or {}).get('Allow', (exc.headers or {}).get('allow', ''))
            methods = {method.strip().upper() for method in provided.split(',')}
            result.headers['Allow'] = ', '.join(sorted(methods & {'GET', 'HEAD', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS'}))
        return result

    @app.exception_handler(Exception)
    async def internal_error(request, exc):
        return internal_response()
