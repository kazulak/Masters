"""Record an Eraser trace from real ``threading`` code.

Eraser itself instrumented binaries; here the program opts in by using
these wrappers instead of plain locks and variables.
"""
import threading


class Trace:
    def __init__(self):
        self.events = []
        self._guard = threading.Lock()  # internal: keeps the event list consistent

    def record(self, op, target):
        with self._guard:
            self.events.append((threading.current_thread().name, op, target))


class TracedLock:
    def __init__(self, trace, name):
        self.trace, self.name, self._lock = trace, name, threading.Lock()

    def __enter__(self):
        self._lock.acquire()
        self.trace.record("lock", self.name)  # recorded while held: trace order = real order

    def __exit__(self, *exc):
        self.trace.record("unlock", self.name)
        self._lock.release()


class TracedRWLock:
    """A small reader-preference read-write lock; ``read()`` and ``write()`` are context managers."""

    def __init__(self, trace, name):
        self.trace, self.name = trace, name
        self._cond = threading.Condition()
        self._readers, self._writer = 0, False

    def read(self):
        return _Held(self, "rlock")

    def write(self):
        return _Held(self, "lock")

    def _acquire(self, mode):
        with self._cond:
            while self._writer or (mode == "lock" and self._readers):
                self._cond.wait()
            if mode == "lock":
                self._writer = True
            else:
                self._readers += 1
            self.trace.record(mode, self.name)

    def _release(self, mode):
        with self._cond:
            self.trace.record("unlock", self.name)
            if mode == "lock":
                self._writer = False
            else:
                self._readers -= 1
            self._cond.notify_all()


class _Held:
    def __init__(self, lock, mode):
        self.lock, self.mode = lock, mode

    def __enter__(self):
        self.lock._acquire(self.mode)

    def __exit__(self, *exc):
        self.lock._release(self.mode)


class Shared:
    """A shared variable whose every read and write is recorded."""

    def __init__(self, trace, name, value=None):
        self.trace, self.name, self._value = trace, name, value

    def get(self):
        self.trace.record("read", self.name)
        return self._value

    def set(self, value):
        self.trace.record("write", self.name)
        self._value = value
