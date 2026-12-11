"""A distributed monitor with no coordinator: the Suzuki-Kasami token algorithm.

One token exists. Whoever holds it may enter the monitor, and the token
carries everything the monitor needs: the shared state, the condition queues,
the queue of processes it goes to next, and LN, the number of the last request
of each process that has been served.

Each process keeps RN, the highest request number it has seen from every
process. To enter without the token, process i increments RN[i] and sends
REQUEST(i, RN[i]) to all others; a process holding an idle token passes it on
when RN[j] = LN[j] + 1, that is when j has a request not yet served. On
release, the holder sets LN[i] = RN[i], appends every process with an unserved
request to the token's queue, and sends the token to the head of the queue.

Messages per entry: none if the token is already here, otherwise N - 1
requests and one token message (N in all).

Condition variables live in the token. wait(c) appends the caller to the
queue of c and releases the token; signal(c) moves the first waiter of c into
the token's queue, so it gets the token after the current holder releases it
(Mesa semantics). A waiter has no request outstanding (RN = LN), so only a
signal can bring it back.

Transport: every process binds a PULL socket and connects one PUSH socket to
each other process. A background thread receives messages, so an idle holder
answers requests while the application does other work. Losing the token, or a
process that holds it, stops everyone: detecting that is a separate problem
(token-loss detection, SWN 09).
"""
from __future__ import annotations

import json
import threading
from typing import Any

import zmq

from monitor import Monitor

IDLE, REQUESTING, INSIDE, WAITING = "idle", "requesting", "inside", "waiting"


class TokenMonitor(Monitor):
    def __init__(self, me: int, addresses: list[str], initial_state: dict[str, Any]) -> None:
        self.me, self.n = me, len(addresses)
        self.ctx = zmq.Context()
        self.inbox = self.ctx.socket(zmq.PULL)
        self.inbox.bind(addresses[me])
        self.outbox: dict[int, zmq.Socket] = {}
        for j, address in enumerate(addresses):
            if j != me:
                sock = self.ctx.socket(zmq.PUSH)
                sock.connect(address)
                self.outbox[j] = sock

        self.rn = [0] * self.n
        self.token: dict[str, Any] | None = None
        if me == 0:
            self.token = {"ln": [0] * self.n, "queue": [], "conds": {}, "state": initial_state}
        self.phase = IDLE
        self.messages = 0
        self.left: set[int] = set()     # processes that called close()
        self.lock = threading.Condition()
        self.running = True
        self.receiver = threading.Thread(target=self._receive, daemon=True)
        self.receiver.start()

    @property
    def state(self) -> dict[str, Any]:
        assert self.phase == INSIDE and self.token is not None
        return self.token["state"]

    # -- sending (always with self.lock held, so sockets are used by one thread at a time)

    def _send(self, j: int, msg: dict[str, Any], count: bool = True) -> None:
        self.outbox[j].send(json.dumps(msg).encode())
        self.messages += count

    def _release(self) -> None:
        """Serve every unserved request into the token's queue; pass the token on."""
        t = self.token
        assert t is not None
        t["ln"][self.me] = self.rn[self.me]
        for k in range(1, self.n):                 # start after me, for fairness
            j = (self.me + k) % self.n
            if j not in t["queue"] and self.rn[j] == t["ln"][j] + 1:
                t["queue"].append(j)
        if t["queue"]:
            j = t["queue"].pop(0)
            self.token = None
            self._send(j, {"type": "token", "token": t})

    # -- the monitor operations

    def enter(self) -> None:
        with self.lock:
            assert self.phase == IDLE, "already inside the monitor"
            if self.token is not None:
                self.phase = INSIDE
                return
            self.phase = REQUESTING
            self.rn[self.me] += 1
            for j in self.outbox:
                self._send(j, {"type": "request", "from": self.me, "n": self.rn[self.me]})
            while self.phase != INSIDE:
                self.lock.wait()

    def exit(self) -> None:
        with self.lock:
            assert self.phase == INSIDE, "exit() outside the monitor"
            self.phase = IDLE
            self._release()

    def wait(self, cond: str) -> None:
        with self.lock:
            assert self.phase == INSIDE and self.token is not None, "wait() outside the monitor"
            self.token["conds"].setdefault(cond, []).append(self.me)
            self.phase = WAITING
            self._release()
            while self.phase != INSIDE:
                self.lock.wait()

    def signal(self, cond: str) -> None:
        with self.lock:
            assert self.phase == INSIDE and self.token is not None, "signal() outside the monitor"
            waiters = self.token["conds"].get(cond)
            if waiters:
                self.token["queue"].append(waiters.pop(0))

    def broadcast(self, cond: str) -> None:
        with self.lock:
            assert self.phase == INSIDE and self.token is not None, "broadcast() outside the monitor"
            self.token["queue"].extend(self.token["conds"].pop(cond, []))

    def close(self) -> None:
        with self.lock:
            assert self.phase == IDLE, "close() inside the monitor"
            self.left.add(self.me)
            for j in self.outbox:
                self._send(j, {"type": "left", "from": self.me}, count=False)   # not part of the algorithm
            while len(self.left) < self.n:
                self.lock.wait()
            self.running = False
        self.receiver.join()
        for sock in self.outbox.values():
            sock.close(linger=2000)
        self.inbox.close(linger=0)
        self.ctx.term()

    # -- the receiving thread

    def _receive(self) -> None:
        poller = zmq.Poller()
        poller.register(self.inbox, zmq.POLLIN)
        while self.running:
            if not poller.poll(100):
                continue
            msg = json.loads(self.inbox.recv())
            with self.lock:
                if msg["type"] == "request":
                    j = msg["from"]
                    self.rn[j] = max(self.rn[j], msg["n"])
                    idle_holder = self.token is not None and self.phase in (IDLE, WAITING)
                    if idle_holder and self.rn[j] == self.token["ln"][j] + 1:
                        self._release()
                elif msg["type"] == "token":
                    self.token = msg["token"]
                    assert self.phase in (REQUESTING, WAITING), f"token sent to a process in phase {self.phase}"
                    self.phase = INSIDE
                elif msg["type"] == "left":
                    self.left.add(msg["from"])
                self.lock.notify_all()
