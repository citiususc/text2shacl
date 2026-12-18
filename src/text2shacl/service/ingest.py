"""Bounded multipart ingestion under a workspace's filesystem lease.

The HTTP adapter feeds bytes without reading the whole body or letting a form
parser spool to an unowned temporary directory. Each writer owns one bounded
queue and thread; disconnects and service shutdown release its files and lease.
"""
from concurrent.futures import Future
from pathlib import Path
import queue
import tempfile
import threading

from .errors import ServiceError
from .jobs import require_workspace


class Ingest:
    def __init__(self, catalog):
        self.catalog = catalog
        self.slots = threading.BoundedSemaphore(catalog.settings.quotas.max_active_jobs)
        self._active = set()
        self._lock = threading.Lock()
        self._closed = False

    def open(self, workspace, content_type, format):
        from python_multipart.multipart import parse_options_header
        if not isinstance(content_type, str) or len(content_type) > 16384:
            raise ServiceError('VALIDATION_ERROR', 'Invalid multipart content type.', 422)
        try:
            media, options = parse_options_header(content_type)
        except (ValueError, TypeError):
            raise ServiceError('VALIDATION_ERROR', 'Invalid multipart content type.', 422) from None
        boundary = options.get(b'boundary')
        if media != b'multipart/form-data' or not boundary or len(boundary) > 70:
            raise ServiceError('VALIDATION_ERROR', 'A multipart upload with one file is required.', 422)
        with self._lock:
            if self._closed or not self.slots.acquire(blocking=False):
                raise ServiceError('SERVICE_UNAVAILABLE', 'Upload capacity is busy.', 503,
                                   retryable=True, retry_after=1)
            writer = Writer(self, workspace, boundary, format)
            self._active.add(writer)
            try:
                writer.thread.start()
            except BaseException:
                self._active.discard(writer)
                self.slots.release()
                raise
        return writer

    def close(self):
        with self._lock:
            self._closed = True
            writers = list(self._active)
        for writer in writers:
            writer.cancel()
        for writer in writers:
            writer.thread.join()

    def _finished(self, writer):
        with self._lock:
            self._active.discard(writer)
            self.slots.release()


class Writer:
    def __init__(self, owner, workspace, boundary, format):
        self.owner, self.workspace, self.boundary, self.format = owner, workspace, boundary, format
        self.future = Future()
        self.queue = queue.Queue(maxsize=2)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, name='text2shacl-upload', daemon=True)

    def feed(self, chunk):
        if self.future.done():
            return self.future.result()  # raises the original safe error
        try:
            self.queue.put_nowait(chunk)
            return True
        except queue.Full:
            return False

    def cancel(self):
        self.stopped.set()

    def _run(self):
        self.future.set_running_or_notify_cancel()
        try:
            with self.owner.catalog.workspaces.lease(self.workspace):
                with self.owner.catalog.db.read() as connection:
                    require_workspace(connection, self.workspace)
                root = self.owner.catalog.workspaces.root / self.workspace
                with tempfile.TemporaryDirectory(prefix='upload-', dir=root) as temporary:
                    result = self._consume(Path(temporary) / 'data')
            self.future.set_result(result)
        except BaseException as exc:
            self.future.set_exception(exc)
        finally:
            self.owner._finished(self)

    def _consume(self, staging):
        from python_multipart import MultipartParser
        from python_multipart.multipart import parse_options_header
        catalog = self.owner.catalog
        remote = catalog.settings.deployment_mode == 'remote'
        limit = catalog.settings.quotas.max_upload_bytes
        parts, received, body_bytes, headers_size = 0, 0, 0, 0
        ended = False
        headers = {}
        field, value = bytearray(), bytearray()
        name = 'Ontology'

        def invalid():
            raise ServiceError('VALIDATION_ERROR', 'Expected exactly one complete file part named file.', 422)

        def begin():
            nonlocal parts
            parts += 1
            if parts != 1:
                invalid()

        def header(target):
            def receive(data, start, end):
                nonlocal headers_size
                headers_size += end - start
                if headers_size > 16384:  # MIME header transport bound, never a requirement/batch cap
                    invalid()
                target.extend(data[start:end])
            return receive

        def header_end():
            key = bytes(field).lower()
            if key in headers or key not in (b'content-disposition', b'content-type'):
                invalid()
            headers[key] = bytes(value)
            field.clear()
            value.clear()

        def headers_finished():
            nonlocal name
            disposition, options = parse_options_header(headers.get(b'content-disposition', b''))
            if disposition != b'form-data' or options.get(b'name') != b'file' or b'filename' not in options:
                invalid()
            name = options[b'filename'].decode('utf-8', errors='replace')

        with staging.open('xb') as handle:
            def data(data, start, end):
                nonlocal received
                received += end - start
                if remote and received > limit:
                    raise ServiceError('PAYLOAD_TOO_LARGE', 'Ontology upload exceeds the byte limit.', 413)
                handle.write(data[start:end])

            def end():
                nonlocal ended
                ended = True

            parser = MultipartParser(self.boundary, {'on_part_begin': begin, 'on_header_field': header(field),
                'on_header_value': header(value), 'on_header_end': header_end, 'on_headers_finished': headers_finished,
                'on_part_data': data, 'on_end': end})
            while not self.stopped.is_set():
                try:
                    chunk = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if chunk is None:
                    break
                body_bytes += len(chunk)
                if remote and body_bytes > limit + 65536:
                    raise ServiceError('PAYLOAD_TOO_LARGE', 'Multipart upload exceeds the transport limit.', 413)
                try:
                    parser.write(chunk)
                except ServiceError:
                    raise
                except Exception:
                    invalid()
            else:
                raise ServiceError('VALIDATION_ERROR', 'Upload was disconnected.', 400)
            try:
                parser.finalize()
            except Exception:
                invalid()
            if not ended or parts != 1 or not received:
                invalid()
        return catalog.register(self.workspace, staging, format=self.format, name=name)
