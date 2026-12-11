"""A Linda tuple space.

A tuple space is a bag of tuples that processes share. They never address each
other; they put tuples in and take out tuples that match a template:

    out(t)      add tuple t
    in_(tmpl)   remove and return a tuple matching tmpl; block until there is one
    rd(tmpl)    return a matching tuple without removing it; block until there is one
    inp(tmpl), rdp(tmpl)   the same without blocking: None if nothing matches
    eval_(f, *args)        run f(*args) in a new thread and out() its result

A template has the same number of fields as the tuples it matches. A field is
either an actual (a value, which must be equal) or a formal (a type such as
int, or ANY, which matches any value of that type):

    space.out(("task", 7, 3.5))
    space.in_(("task", int, float))        # -> ("task", 7, 3.5)

Space is the event-driven core: a request that cannot be served yet waits in
arrival order and is served by a later out(). TupleSpace wraps it for threads
in one process; server.py serves the same core to other processes.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

ANY = object
Tuple = tuple[Any, ...]


def matches(template: Tuple, t: Tuple) -> bool:
    if len(template) != len(t):
        return False
    for field, value in zip(template, t):
        if isinstance(field, type):
            # bool is a subclass of int, but True should not match int.
            if field is not object and type(value) is not field:
                return False
        elif field != value or type(field) is not type(value):
            return False
    return True


class Space:
    """Not thread-safe: the caller serializes access."""

    def __init__(self) -> None:
        self.tuples: list[Tuple] = []
        self.waiting: list[tuple[Tuple, bool, Callable[[Tuple], None]]] = []

    def out(self, t: Tuple) -> None:
        # Readers waiting for t all see it; the first taker removes it.
        still_waiting = []
        taken = False
        for template, remove, reply in self.waiting:
            if not taken and matches(template, t):
                reply(t)
                taken = remove
            else:
                still_waiting.append((template, remove, reply))
        self.waiting = still_waiting
        if not taken:
            self.tuples.append(t)

    def find(self, template: Tuple, remove: bool) -> Tuple | None:
        for i, t in enumerate(self.tuples):
            if matches(template, t):
                return self.tuples.pop(i) if remove else t
        return None

    def request(self, template: Tuple, remove: bool, reply: Callable[[Tuple], None]) -> None:
        """Call reply(t) with a match now, or later from the out() that brings one."""
        t = self.find(template, remove)
        if t is not None:
            reply(t)
        else:
            self.waiting.append((template, remove, reply))

    def __len__(self) -> int:
        return len(self.tuples)


class TupleSpace:
    """A tuple space shared by the threads of one process."""

    def __init__(self) -> None:
        self.space = Space()
        self.lock = threading.Lock()

    def out(self, t: Tuple) -> None:
        with self.lock:
            self.space.out(tuple(t))

    def _blocking(self, template: Tuple, remove: bool, timeout: float | None) -> Tuple:
        got: list[Tuple] = []
        ready = threading.Event()

        def reply(t: Tuple) -> None:
            got.append(t)
            ready.set()

        with self.lock:
            self.space.request(tuple(template), remove, reply)
        if not ready.wait(timeout):
            with self.lock:
                if not got:
                    self.space.waiting = [w for w in self.space.waiting if w[2] is not reply]
                    raise TimeoutError(f"nothing matched {template}")
        return got[0]

    def in_(self, template: Tuple, timeout: float | None = None) -> Tuple:
        return self._blocking(template, True, timeout)

    def rd(self, template: Tuple, timeout: float | None = None) -> Tuple:
        return self._blocking(template, False, timeout)

    def inp(self, template: Tuple) -> Tuple | None:
        with self.lock:
            return self.space.find(tuple(template), True)

    def rdp(self, template: Tuple) -> Tuple | None:
        with self.lock:
            return self.space.find(tuple(template), False)

    def eval_(self, f: Callable[..., Tuple], *args: Any) -> threading.Thread:
        thread = threading.Thread(target=lambda: self.out(f(*args)))
        thread.start()
        return thread

    def __len__(self) -> int:
        with self.lock:
            return len(self.space)
