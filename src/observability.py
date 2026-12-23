"""Local, opt-in JSON traces for pipeline stages; full text is opt-in."""
import contextvars
from contextlib import contextmanager
import sys
import functools
import hashlib
import inspect
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

_active = contextvars.ContextVar('pipeline_trace', default=None)
_parent = contextvars.ContextVar('pipeline_span', default=None)
_current_entry = contextvars.ContextVar('pipeline_span_entry', default=None)


def record_span_metric(key, value):
    """Attach safe numeric or boolean telemetry (e.g., ttft_ms) to the active span."""
    entry = _current_entry.get()
    if entry is not None and (value is None or isinstance(value, (bool, int, float))):
        entry.setdefault('metrics', {})[str(key)] = value


def summarize(value, content=False):
    if isinstance(value, str):
        return value if content else {'characters': len(value), 'sha256': hashlib.sha256(value.encode('utf-8')).hexdigest()}
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value) if content else {'kind': 'path'}
    if isinstance(value, (list, tuple)):
        return [summarize(item, content) for item in value] if content else {'items': len(value)}
    if isinstance(value, dict):
        return {str(k): summarize(v, content) for k, v in value.items()} if content else {'keys': sorted(map(str, value.keys()))}
    return {'type': type(value).__name__}


class TraceSession:
    def __init__(self, enabled=False, capture_content=False, output_dir=Path(__file__).resolve().parents[1] / 'experiments' / 'traces'):
        self.enabled, self.capture_content, self.output_dir = enabled, capture_content, output_dir
        self.trace_id = uuid.uuid4().hex
        self.spans = []

    def __enter__(self):
        self.token = _active.set(self if self.enabled else None)
        return self

    def checkpoint(self, path):
        """Persist completed spans during a long run without capturing raw text by default."""
        if not self.enabled:
            return
        data = {'trace_id': self.trace_id, 'capture_content': self.capture_content,
                'status': 'running', 'error_type': None, 'spans': self.spans}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        for attempt in range(8):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(min(0.1 * (2 ** attempt), 1.5))

    def __exit__(self, typ, error, tb):
        _active.reset(self.token)
        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ_') + self.trace_id + '.json')
            data = {'trace_id': self.trace_id, 'capture_content': self.capture_content, 'status': 'error' if typ else 'ok', 'error_type': typ.__name__ if typ else None, 'spans': self.spans}
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'Trace saved: {path}')
        return False


def traced(name):
    def decorate(function):
        signature = inspect.signature(function)
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            trace = _active.get()
            if trace is None:
                return function(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            span_id = uuid.uuid4().hex[:16]
            entry = {'span_id': span_id, 'parent_span_id': _parent.get(), 'name': name,
                     'started_at_utc': datetime.now(timezone.utc).isoformat(),
                     'input': {key: summarize(value, trace.capture_content) for key, value in bound.arguments.items()}, 'status': 'running'}
            trace.spans.append(entry)
            token = _parent.set(span_id)
            entry_token = _current_entry.set(entry)
            start = time.perf_counter()
            try:
                result = function(*args, **kwargs)
                entry.update(status='ok', output=summarize(result, trace.capture_content))
                return result
            except BaseException as error:
                entry.update(status='error', error_type=type(error).__name__)
                raise
            finally:
                entry['duration_ms'] = round((time.perf_counter() - start) * 1000, 3)
                _current_entry.reset(entry_token)
                _parent.reset(token)
        return wrapped
    return decorate


@contextmanager
def cli_trace():
    """Enable local tracing for offline commands without changing their other arguments."""
    old = sys.argv[:]
    content = '--trace-content' in old
    enabled = content or '--trace' in old
    sys.argv[:] = [arg for arg in old if arg not in ('--trace', '--trace-content')]
    try:
        with TraceSession(enabled=enabled, capture_content=content):
            yield
    finally:
        sys.argv[:] = old
