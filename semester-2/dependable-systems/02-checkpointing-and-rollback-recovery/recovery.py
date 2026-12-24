"""Checkpoints, recovery lines, the domino effect, and the Chandy-Lamport snapshot.

Part 1 works on recorded histories: which checkpoints can a system roll back to after a crash?
Part 2 runs a bank on FIFO channels and takes a global snapshot of it while money is in flight.

    python recovery.py
"""
import random
from collections import deque
from dataclasses import dataclass

# --------------------------------------------------------------------------------------------
# Part 1: recovery lines
#
# A process's state is named by how many events it has executed: position 0 is the initial
# state, position k the state after its k-th event. Every process keeps checkpoint 0.
# A message is sent as event `send` of process `src` and received as event `recv` of `dst`.


@dataclass(frozen=True)
class Message:
    src: int
    send: int
    dst: int
    recv: int


@dataclass
class History:
    ends: list          # number of events each process executed before the crash
    checkpoints: list   # checkpoint positions per process, always including 0
    messages: list


def record(n: int, steps: list) -> History:
    """Build a History from global steps: ("send", i, j, label), ("recv", j, label), ("ckpt", i)."""
    ends, checkpoints, sent, messages = [0] * n, [[0] for _ in range(n)], {}, []
    for step in steps:
        if step[0] == "ckpt":
            checkpoints[step[1]].append(ends[step[1]])
            continue
        p = step[1]
        ends[p] += 1
        if step[0] == "send":
            sent[step[3]] = (p, ends[p], step[2])
        else:
            src, send, dst = sent.pop(step[2])
            assert dst == p, f"message {step[2]} was sent to {dst}, not {p}"
            messages.append(Message(src, send, dst, ends[p]))
    return History(ends, checkpoints, messages)


def orphans(cut: list, messages: list) -> list:
    """Messages the cut shows as received but not as sent: the cut is inconsistent."""
    return [m for m in messages if m.recv <= cut[m.dst] and m.send > cut[m.src]]


def recovery_line(h: History, failed: int) -> list:
    """The latest consistent cut after `failed` crashes and restarts from its last checkpoint.

    Survivors keep their current state unless an orphan forces them back. Rolling a receiver back
    can orphan a message it sent, which forces its receiver back, and so on: the domino effect.
    """
    cut = list(h.ends)
    cut[failed] = max(h.checkpoints[failed])
    while bad := orphans(cut, h.messages):
        m = bad[0]
        cut[m.dst] = max(c for c in h.checkpoints[m.dst] if c < m.recv)
    return cut


def zigzag(rounds: int) -> list:
    """Two processes that checkpoint independently, each just before it sends.

    Every checkpoint of P0 follows a receive whose send comes after P1's matching checkpoint, and
    the other way round, so no pair of checkpoints is consistent except the initial states.
    """
    steps = []
    for r in range(rounds):
        steps += [("ckpt", 0), ("send", 0, 1, f"a{r}"), ("recv", 1, f"a{r}"),
                  ("ckpt", 1), ("send", 1, 0, f"b{r}"), ("recv", 0, f"b{r}")]
    return steps


def random_history(n: int, events: int, ckpt_rate: float, rng: random.Random) -> list:
    """Random sends and receives; each process checkpoints on its own with probability ckpt_rate."""
    steps, in_flight, label = [], [], 0
    for _ in range(events):
        if in_flight and rng.random() < 0.5:
            dst, lab = in_flight.pop(rng.randrange(len(in_flight)))
            steps.append(("recv", dst, lab))
        else:
            src = rng.randrange(n)
            dst = rng.choice([q for q in range(n) if q != src])
            steps.append(("send", src, dst, label))
            in_flight.append((dst, label))
            label += 1
        p = rng.randrange(n)
        if rng.random() < ckpt_rate:
            steps.append(("ckpt", p))
    steps += [("recv", dst, lab) for dst, lab in in_flight]
    return steps


# --------------------------------------------------------------------------------------------
# Part 2: a global snapshot of a running bank
#
# Each process holds a balance and sends transfers over FIFO channels. Money is never created or
# destroyed, so a correct snapshot must count exactly the initial total: balances plus money in
# transit. Chandy-Lamport gets this right with markers; recording each balance at an arbitrary
# local moment does not.


class Bank:
    def __init__(self, n: int, balance: int, rng: random.Random):
        self.n, self.rng = n, rng
        self.balance = [balance] * n
        self.chan = {(i, j): deque() for i in range(n) for j in range(n) if i != j}
        self.total = n * balance

    def send_random(self) -> None:
        src = self.rng.randrange(self.n)
        dst = self.rng.choice([q for q in range(self.n) if q != src])
        amount = self.rng.randint(1, 10)
        if self.balance[src] >= amount:
            self.balance[src] -= amount
            self.chan[(src, dst)].append(amount)

    def busy(self) -> list:
        return [c for c, q in self.chan.items() if q]

    def step(self, on_receive) -> None:
        """Either start a transfer or deliver the head of a random non-empty channel."""
        busy = self.busy()
        if busy and self.rng.random() < 0.5:
            c = self.rng.choice(busy)
            on_receive(c, self.chan[c].popleft())
        else:
            self.send_random()


MARKER = "marker"


def chandy_lamport(n: int, seed: int, start: int = 20) -> int:
    """Run the bank, start a snapshot at process 0 after `start` steps, return the counted total."""
    rng = random.Random(seed)
    bank = Bank(n, 100, rng)
    state = [None] * n        # recorded balance per process
    recording = set()         # incoming channels whose messages belong to the snapshot
    in_transit = 0            # money recorded on channels

    def take(p: int) -> None:
        # Record the local state, then send a marker on every outgoing channel. FIFO channels
        # guarantee that every transfer p sent before recording arrives before its marker.
        state[p] = bank.balance[p]
        recording.update((q, p) for q in range(n) if q != p)
        for q in range(n):
            if q != p:
                bank.chan[(p, q)].append(MARKER)

    def receive(c: tuple, item) -> None:
        nonlocal in_transit
        src, dst = c
        if item == MARKER:
            if state[dst] is None:
                take(dst)
            recording.discard(c)      # everything on c before the marker has been counted
            return
        bank.balance[dst] += item
        if state[dst] is not None and c in recording:
            in_transit += item        # sent before src recorded, received after dst recorded

    for _ in range(start):
        bank.step(receive)
    take(0)
    while recording or any(s is None for s in state):
        bank.step(receive)
    return sum(state) + in_transit


def naive_snapshot(n: int, seed: int, start: int = 20) -> int:
    """Broken: each process records its balance at its own moment, and channels are ignored."""
    rng = random.Random(seed)
    bank = Bank(n, 100, rng)
    when = [start + rng.randrange(30) for _ in range(n)]
    state = [None] * n

    def receive(c: tuple, amount: int) -> None:
        bank.balance[c[1]] += amount

    for t in range(start + 30):
        for p in range(n):
            if when[p] == t:
                state[p] = bank.balance[p]
        bank.step(receive)
    return sum(state)


def main() -> None:
    print("Domino effect: two processes checkpoint independently, each just before it sends.")
    for rounds in (3, 10):
        h = record(2, zigzag(rounds))
        cut = recovery_line(h, failed=1)
        print(f"  {rounds:2} rounds, {sum(h.ends):2} events: P1 crashes, recovery line {cut}, "
              f"{sum(h.ends) - sum(cut)} events lost")

    print("\nIndependent checkpoints, 4 processes, 200 events, P0 crashes (500 random histories):")
    for rate in (0.05, 0.2, 0.5):
        lost = []
        for seed in range(500):
            h = record(4, random_history(4, 200, rate, random.Random(seed)))
            lost.append(sum(h.ends) - sum(recovery_line(h, failed=0)))
        lost.sort()
        print(f"  checkpoint rate {rate:4}: events lost median {lost[250]:3}, worst {lost[-1]:3}")

    print("\nGlobal snapshot of a bank holding 400 (4 processes, 1000 runs):")
    for name, snap in (("Chandy-Lamport", chandy_lamport), ("naive", naive_snapshot)):
        totals = [snap(4, seed) for seed in range(1000)]
        wrong = [t for t in totals if t != 400]
        print(f"  {name:15} wrong total in {len(wrong):4} runs; range {min(totals)}..{max(totals)}")


if __name__ == "__main__":
    main()
