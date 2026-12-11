"""The interface both distributed monitors implement.

A monitor protects one piece of shared state, a JSON-serializable dict. There
is no shared memory: the state travels to whichever process holds the monitor,
and `state` is only valid between enter() and exit().

    with monitor:                         # enter() ... exit()
        while not monitor.state["items"]:
            monitor.wait("not_empty")     # release, sleep, re-acquire
        item = monitor.state["items"].pop(0)
        monitor.signal("not_full")

Condition variables have Mesa semantics: signal() moves one waiter to the
queue for the monitor and the signaller keeps running, so a woken process must
re-check its condition in a loop.
"""
from __future__ import annotations

from typing import Any


class Monitor:
    state: dict[str, Any]
    messages: int   # messages this process caused on the wire, for the experiment

    def enter(self) -> None: ...
    def exit(self) -> None: ...
    def wait(self, cond: str) -> None: ...
    def signal(self, cond: str) -> None: ...
    def broadcast(self, cond: str) -> None: ...

    def close(self) -> None:
        """Leave the group. The token version returns only when every process has left,
        because until then another process may still need the token from this one."""

    def __enter__(self) -> Monitor:
        self.enter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.exit()
