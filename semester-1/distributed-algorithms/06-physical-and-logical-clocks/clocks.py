"""Lamport clocks and vector clocks over simulated executions.

Every process keeps both clocks and stamps each of its events with them. The
true happens-before relation is computed separately, from the execution graph
alone (program order + send->receive), so the clocks can be checked against it.

Run `python clocks.py` for a small annotated execution.
"""

from dataclasses import dataclass

from sim import Sim


@dataclass(frozen=True)
class Event:
    pid: int
    index: int          # position in the process's own history
    kind: str           # "local", "send" or "recv"
    time: int           # simulator time; used only to build the true relation
    lamport: int
    vector: tuple
    msg: int | None     # message id linking a send to its receive

    @property
    def name(self):
        return f"p{self.pid}.{self.index}"


class Process:
    def __init__(self, sim, pid, n, broken_lamport=False):
        self.sim, self.pid = sim, pid
        self.lamport = 0
        self.vector = [0] * n
        self.events = []
        self.broken_lamport = broken_lamport

    def _record(self, kind, msg=None):
        self.events.append(Event(self.pid, len(self.events), kind, self.sim.now,
                                 self.lamport, tuple(self.vector), msg))

    def _tick(self):
        # Rule 1: every event advances the local clock.
        self.lamport += 1
        self.vector[self.pid] += 1

    def local(self):
        self._tick()
        self._record("local")

    def send(self, dst, msg_id):
        self._tick()
        self._record("send", msg_id)
        self.sim.send(self.pid, dst, (msg_id, self.lamport, tuple(self.vector)))

    def receive(self, src, msg):
        msg_id, lamport, vector = msg
        # Rule 2: a receive must come after the send, so jump past the sender's clock.
        if self.broken_lamport:
            self.lamport += 1        # bug: ignores the timestamp carried by the message
        else:
            self.lamport = max(self.lamport, lamport) + 1
        self.vector = [max(mine, theirs) for mine, theirs in zip(self.vector, vector)]
        self.vector[self.pid] += 1
        self._record("recv", msg_id)


def run_execution(seed, n=4, steps=8, broken_lamport=False):
    """Each process performs `steps` local events or sends at random times; returns all events."""
    sim = Sim(seed)
    procs = [Process(sim, pid, n, broken_lamport) for pid in range(n)]
    sim.nodes = dict(enumerate(procs))
    msg_ids = iter(range(10**9))
    for p in procs:
        for _ in range(steps):
            when = sim.rng.randint(0, 60)
            if sim.rng.random() < 0.5:
                sim.at(when, p.local)
            else:
                dst = sim.rng.choice([q for q in range(n) if q != p.pid])
                sim.at(when, p.send, dst, next(msg_ids))
    sim.run()
    return [e for p in procs for e in p.events]


def happens_before(events):
    """The true relation as a set of (a, b) pairs with a -> b, from the execution graph only.

    Events sorted by simulator time are a topological order (a receive happens strictly
    after its send, program order follows time), so one pass collects every event's
    causal past: its local predecessor and, for a receive, the matching send, plus their pasts.
    """
    past = {}
    last_on = {}
    send_of = {}
    for e in sorted(events, key=lambda e: (e.time, e.pid, e.index)):
        p = set()
        if e.pid in last_on:
            prev = last_on[e.pid]
            p |= past[prev] | {prev}
        if e.kind == "recv":
            s = send_of[e.msg]
            p |= past[s] | {s}
        if e.kind == "send":
            send_of[e.msg] = e
        past[e] = p
        last_on[e.pid] = e
    return {(a, b) for b in events for a in past[b]}


def vc_less(u, v):
    """u < v for vector clocks: every entry <=, and not equal."""
    return all(a <= b for a, b in zip(u, v)) and u != v


def total_order_key(e):
    """Lamport timestamp, ties broken by process id: a total order that extends ->."""
    return (e.lamport, e.pid)


def main():
    events = run_execution(seed=0, n=3, steps=4)
    hb = happens_before(events)
    print(f"{'event':8} {'kind':6} {'L':>3}  vector     (in (L, pid) total order)")
    for e in sorted(events, key=total_order_key):
        print(f"{e.name:8} {e.kind:6} {e.lamport:3}  {e.vector}")
    pairs = [(a, b) for a in events for b in events if a.name < b.name]
    concurrent = [(a, b) for a, b in pairs if (a, b) not in hb and (b, a) not in hb]
    print(f"\n{len(pairs)} pairs of events: {len(pairs) - len(concurrent)} causally related,"
          f" {len(concurrent)} concurrent")
    misleading = [(a, b) for a, b in concurrent if a.lamport != b.lamport]
    for a, b in misleading[:3]:
        print(f"  {a.name} || {b.name}: Lamport {a.lamport} vs {b.lamport} suggests an order;"
              f" vectors {a.vector} and {b.vector} are incomparable")


if __name__ == "__main__":
    main()
