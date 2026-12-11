"""A distributed monitor run by a central coordinator.

The coordinator keeps the shared state, the queue of processes waiting to
enter, and one queue per condition variable. It grants the monitor to one
process at a time and sends the state along with the grant; the process sends
the state back when it leaves or waits.

Messages per entry: ENTER, GRANT, EXIT (3), whoever holds the monitor before.
The coordinator is a single point of failure, and a process that dies inside
the monitor blocks everyone else.

Transport: each process has a DEALER socket; the coordinator a ROUTER, which
tags every message with the sender's identity, so it can answer later instead
of in lock-step like REQ-REP. A process blocked in enter() simply waits for its
GRANT: no polling.
"""
from __future__ import annotations

import json
from collections import deque
from typing import Any

import zmq

from monitor import Monitor


def serve(address: str, processes: int, initial_state: dict[str, Any]) -> None:
    """Run the coordinator until all `processes` have sent DONE."""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    sock.bind(address)
    state = initial_state
    holder: bytes | None = None
    entry: deque[bytes] = deque()
    conds: dict[str, deque[bytes]] = {}
    done = 0

    def grant_next() -> None:
        nonlocal holder
        if holder is None and entry:
            holder = entry.popleft()
            sock.send_multipart([holder, json.dumps({"type": "grant", "state": state}).encode()])

    while done < processes:
        who, raw = sock.recv_multipart()
        msg = json.loads(raw)
        kind = msg["type"]
        if kind == "enter":
            entry.append(who)
        elif kind in ("exit", "wait"):
            assert holder == who, f"{kind} from {who!r}, which does not hold the monitor"
            state = msg["state"]
            holder = None
            if kind == "wait":
                conds.setdefault(msg["cond"], deque()).append(who)
        elif kind == "signal":
            q = conds.get(msg["cond"])
            if q:
                entry.append(q.popleft())
        elif kind == "broadcast":
            q = conds.pop(msg["cond"], deque())
            entry.extend(q)
        elif kind == "done":
            done += 1
        grant_next()
    sock.close(linger=0)
    ctx.term()


class CentralMonitor(Monitor):
    def __init__(self, me: int, coordinator: str) -> None:
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.IDENTITY, str(me).encode())
        self.sock.connect(coordinator)
        self.state = {}
        self.messages = 0
        self.inside = False

    def _send(self, count: bool = True, **msg: Any) -> None:
        self.sock.send(json.dumps(msg).encode())
        self.messages += count

    def _await_grant(self) -> None:
        msg = json.loads(self.sock.recv())
        assert msg["type"] == "grant"
        self.messages += 1
        self.state = msg["state"]
        self.inside = True

    def enter(self) -> None:
        assert not self.inside, "already inside the monitor"
        self._send(type="enter")
        self._await_grant()

    def exit(self) -> None:
        assert self.inside, "exit() outside the monitor"
        self.inside = False
        self._send(type="exit", state=self.state)

    def wait(self, cond: str) -> None:
        assert self.inside, "wait() outside the monitor"
        self.inside = False
        self._send(type="wait", cond=cond, state=self.state)
        self._await_grant()

    def signal(self, cond: str) -> None:
        assert self.inside, "signal() outside the monitor"
        self._send(type="signal", cond=cond)

    def broadcast(self, cond: str) -> None:
        assert self.inside, "broadcast() outside the monitor"
        self._send(type="broadcast", cond=cond)

    def close(self) -> None:
        self._send(type="done", count=False)   # shutdown, not part of the protocol
        self.sock.close(linger=2000)
        self.ctx.term()
