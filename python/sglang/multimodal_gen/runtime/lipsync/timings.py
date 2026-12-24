"""Bounded per-attempt timing records, independent of inference and telemetry."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime, timezone
from threading import RLock
from time import monotonic_ns

MAX_NODES = 2048
_current = ContextVar('lip_timings_recorder', default=None)
_parent = ContextVar('lip_timings_parent', default=None)


def _utcnow():
    return datetime.now(timezone.utc).isoformat()


class Recorder:
    def __init__(self, initial_attempt_dict):
        self._lock = RLock()
        self._data = deepcopy(initial_attempt_dict)
        self._data.setdefault('stages', [])
        self._data.setdefault('status', 'running')
        self._data.setdefault('started_at', _utcnow())
        self._data.setdefault('queue_wait_ms', 0)
        self._data.setdefault('truncated', False)
        self._data.setdefault('dropped_nodes', 0)
        self._start = monotonic_ns()
        self._elapsed = float(self._data.get('duration_ms', 0))
        self._active = {}
        self._finished = False

    def _snapshot(self, now):
        data = deepcopy(self._data)
        if not self._finished:
            data['duration_ms'] = self._elapsed + (now - self._start) / 1_000_000
            data['snapshot_at'] = _utcnow()
        for node in data['stages']:
            started = self._active.get(node['id'])
            if started is not None:
                node['duration_ms'] = (now - started) / 1_000_000
        return data

    def snapshot(self):
        with self._lock:
            return self._snapshot(monotonic_ns())

    def finish(self, status):
        with self._lock:
            if not self._finished:
                self._data = self._snapshot(monotonic_ns())
                self._data.update(status=status, ended_at=self._data['snapshot_at'])
                for node in self._data['stages']:
                    if node['id'] in self._active:
                        node.update(status='interrupted', ended_at=None)
                self._active.clear()
                self._finished = True
            return deepcopy(self._data)

    @contextmanager
    def stage(self, name, clip_id=None, window_index=None):
        node = None
        with self._lock:
            if not self._finished and len(self._data['stages']) < MAX_NODES:
                parent = _parent.get()
                node = {'id': len(self._data['stages']) + 1,
                        'parent_id': parent[1] if parent and parent[0] is self else None,
                        'name': name, 'status': 'running', 'started_at': _utcnow(), 'duration_ms': 0}
                if clip_id is not None:
                    node['clip_id'] = clip_id
                if window_index is not None:
                    node['window_index'] = window_index
                self._data['stages'].append(node)
                self._active[node['id']] = monotonic_ns()
            elif not self._finished:
                self._data['truncated'] = True
                self._data['dropped_nodes'] += 1
        token = _parent.set((self, node['id'])) if node is not None else None
        try:
            yield node if node is not None else {}
        except BaseException:
            if node is not None:
                with self._lock:
                    node['status'] = 'failed'
            raise
        finally:
            if token is not None:
                _parent.reset(token)
            if node is not None:
                with self._lock:
                    started = self._active.pop(node['id'], None)
                    if started is not None:
                        node['duration_ms'] = (monotonic_ns() - started) / 1_000_000
                        node['ended_at'] = _utcnow()
                        if node['status'] == 'running':
                            node['status'] = 'succeeded'


@contextmanager
def bind(recorder):
    token = _current.set(recorder)
    parent_token = _parent.set(None)
    try:
        yield recorder
    finally:
        _parent.reset(parent_token)
        _current.reset(token)


@contextmanager
def stage(name, clip_id=None, window_index=None):
    recorder = _current.get()
    if recorder is None:
        yield {}
    else:
        with recorder.stage(name, clip_id, window_index) as node:
            yield node


def snapshot():
    recorder = _current.get()
    return recorder.snapshot() if recorder is not None else None


def finish(status):
    recorder = _current.get()
    return recorder.finish(status) if recorder is not None else None


def normalize(raw):
    attempts = raw.get('attempts', {}) if isinstance(raw, dict) else {}
    if isinstance(attempts, dict):
        attempts = [value for _, value in sorted(attempts.items(), key=lambda item: int(item[0]))]
    if not isinstance(attempts, list):
        attempts = []
    return {'version': 1, 'attempts': deepcopy(attempts)}
