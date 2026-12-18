"""Safe, stable service errors. Never construct messages from provider exceptions."""


class ServiceError(Exception):
    def __init__(self, code, message, status=400, *, retryable=False, details=None, retry_after=None):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status
        self.retryable, self.details, self.retry_after = retryable, details or {}, retry_after

    def public(self):
        return dict(code=self.code, message=self.message, retryable=self.retryable, details=self.details)


def not_found():
    return ServiceError('NOT_FOUND', 'Resource not found.', 404)


def unavailable():
    return ServiceError('SERVICE_UNAVAILABLE', 'Execution is unavailable pending required runtime hooks.', 503,
                        retryable=False)
