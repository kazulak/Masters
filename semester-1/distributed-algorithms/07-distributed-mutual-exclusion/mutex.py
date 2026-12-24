"""Distributed mutual exclusion: central coordinator, Ricart-Agrawala, token ring.

Each client repeatedly thinks, requests the critical section (CS), holds it for a
while and releases it. A global Monitor watches from outside the algorithm: it
records safety violations (two clients inside at once) and pending requests.

Run `python mutex.py` for the message-count table.
"""

from collections import deque

from sim import Sim


class Monitor:
    """An omniscient observer; the algorithms never read it."""

    def __init__(self, sim, expected_entries):
        self.sim = sim
        self.expected = expected_entries
        self.in_cs = set()
        self.pending = set()
        self.entries = 0
        self.violations = 0

    def request(self, pid):
        self.pending.add(pid)

    def enter(self, pid):
        if self.in_cs:
            self.violations += 1
        self.in_cs.add(pid)
        self.pending.discard(pid)
        self.entries += 1

    def exit(self, pid):
        self.in_cs.discard(pid)
        if self.entries == self.expected:
            self.sim.stop()       # all work done; the token ring would circulate forever


class Client:
    """The workload shared by all algorithms; subclasses implement request/receive/release."""

    def __init__(self, sim, pid, n, monitor, rounds, think):
        self.sim, self.pid, self.n, self.monitor = sim, pid, n, monitor
        self.rounds_left = rounds
        self.think = think

    def start(self):
        self.sim.at(self.sim.rng.randint(*self.think), self._want)

    def _want(self):
        self.monitor.request(self.pid)
        self.request()

    def enter(self):
        self.monitor.enter(self.pid)
        self.sim.at(self.sim.rng.randint(1, 5), self._leave)

    def _leave(self):
        self.monitor.exit(self.pid)
        self.release()
        self.rounds_left -= 1
        if self.rounds_left:
            self.sim.at(self.sim.rng.randint(*self.think), self._want)


# --- Central coordinator: 3 messages per entry (REQUEST, GRANT, RELEASE) ---

class Coordinator:
    def __init__(self, sim, pid):
        self.sim, self.pid = sim, pid
        self.holder = None
        self.queue = deque()

    def start(self):
        pass

    def receive(self, src, msg):
        if msg == "REQUEST":
            if self.holder is None:
                self.holder = src
                self.sim.send(self.pid, src, "GRANT")
            else:
                self.queue.append(src)
        elif msg == "RELEASE":
            self.holder = self.queue.popleft() if self.queue else None
            if self.holder is not None:
                self.sim.send(self.pid, self.holder, "GRANT")


class CentralClient(Client):
    def request(self):
        self.sim.send(self.pid, self.n, "REQUEST")      # the coordinator has id n

    def receive(self, src, msg):
        assert msg == "GRANT"
        self.enter()

    def release(self):
        self.sim.send(self.pid, self.n, "RELEASE")


# --- Ricart-Agrawala: 2(N-1) messages per entry (N-1 REQUESTs, N-1 REPLYs) ---

class RicartAgrawala(Client):
    tie_break = True

    def __init__(self, *args):
        super().__init__(*args)
        self.clock = 0
        self.my_ts = None          # (Lamport time, pid) of the current request, or None
        self.in_cs = False
        self.replies = 0
        self.deferred = []

    def request(self):
        self.clock += 1
        self.my_ts = (self.clock, self.pid)
        self.replies = 0
        for other in range(self.n):
            if other != self.pid:
                self.sim.send(self.pid, other, ("REQUEST", self.my_ts))

    def _has_priority(self, theirs):
        # The older request wins. Comparing (time, pid) tuples makes the order total,
        # so of two requests with equal times exactly one has priority.
        if self.tie_break:
            return self.my_ts < theirs
        return self.my_ts[0] < theirs[0]     # broken: equal times -> both reply, both enter

    def receive(self, src, msg):
        kind, ts = msg
        if kind == "REQUEST":
            self.clock = max(self.clock, ts[0]) + 1
            if self.in_cs or (self.my_ts is not None and self._has_priority(ts)):
                self.deferred.append(src)    # reply only after our own CS
            else:
                self.sim.send(self.pid, src, ("REPLY", None))
        else:
            self.replies += 1
            if self.replies == self.n - 1:  # everybody agreed: enter
                self.in_cs = True
                self.enter()

    def release(self):
        self.in_cs = False
        self.my_ts = None
        for other in self.deferred:
            self.sim.send(self.pid, other, ("REPLY", None))
        self.deferred = []


class BrokenRicartAgrawala(RicartAgrawala):
    tie_break = False


# --- Token ring: 1 message per entry under heavy load, unbounded when idle ---

class TokenRing(Client):
    def __init__(self, *args):
        super().__init__(*args)
        self.wanting = False

    def start(self):
        super().start()
        if self.pid == 0:
            self.sim.at(0, self.receive, None, "TOKEN")    # p0 holds the only token

    def request(self):
        self.wanting = True        # wait for the token to come round

    def receive(self, src, msg):
        if self.wanting:
            self.wanting = False
            self.enter()           # keep the token until release
        else:
            self._pass()

    def release(self):
        self._pass()

    def _pass(self):
        self.sim.send(self.pid, (self.pid + 1) % self.n, "TOKEN")


ALGORITHMS = {
    "central": CentralClient,
    "ricart-agrawala": RicartAgrawala,
    "token-ring": TokenRing,
    "broken-ricart-agrawala": BrokenRicartAgrawala,
}


def run(algorithm, n=5, rounds=5, seed=0, think=(0, 20)):
    """Simulate n clients doing `rounds` CS entries each; returns (monitor, messages sent)."""
    sim = Sim(seed)
    monitor = Monitor(sim, n * rounds)
    cls = ALGORITHMS[algorithm]
    sim.nodes = {pid: cls(sim, pid, n, monitor, rounds, think) for pid in range(n)}
    if cls is CentralClient:
        sim.nodes[n] = Coordinator(sim, n)
    for node in sim.nodes.values():
        node.start()
    sim.run(max_events=200_000)
    return monitor, sim.messages


def messages_per_entry(algorithm, n, think, seeds=range(20), rounds=10):
    total_messages = total_entries = 0
    for seed in seeds:
        monitor, messages = run(algorithm, n, rounds, seed, think)
        total_messages += messages
        total_entries += monitor.entries
    return total_messages / total_entries


def main():
    heavy, light = (0, 2), (0, 300)
    print(f"{'algorithm':24} {'N':>2} {'load':>5} {'msgs/entry':>10}  theory")
    for n in (3, 5, 8):
        rows = [("central", heavy, "3"),
                ("ricart-agrawala", heavy, f"2(N-1) = {2 * (n - 1)}"),
                ("token-ring", heavy, "1 when everyone waits"),
                ("token-ring", light, "unbounded: the token circulates when idle")]
        for name, think, theory in rows:
            load = "heavy" if think == heavy else "light"
            print(f"{name:24} {n:2} {load:>5} {messages_per_entry(name, n, think):10.2f}  {theory}")
    bad = sum(run("broken-ricart-agrawala", seed=s, think=heavy)[0].violations for s in range(50))
    print(f"\nRicart-Agrawala without the pid tie-break: {bad} safety violations in 50 runs")


if __name__ == "__main__":
    main()
