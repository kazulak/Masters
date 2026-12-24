"""Message logging: rebuild a crashed process by replaying its log, and what each logging policy costs.

A bank server handles deposits and withdrawals from several clients in arrival order. The order matters: a
withdrawal is refused if the money is not there yet. A withdrawal pays out cash, an output the outside world sees
and recovery cannot take back. The server checkpoints every CHECKPOINT requests and keeps a log of the requests
since then. Log entries reach stable storage only when flushed; a crash loses the rest of memory.

    python message_logging.py
"""
import random
from dataclasses import dataclass

CHECKPOINT = 20   # requests between checkpoints; a checkpoint lets the log before it be discarded
BATCH = 8         # optimistic logging flushes after this many entries


@dataclass(frozen=True)
class Request:
    client: int
    seq: int
    kind: str      # "deposit" or "withdraw"
    amount: int


def workload(n: int, rng: random.Random, clients: int = 3) -> list:
    """Requests from several clients, interleaved in a random arrival order."""
    seqs = [0] * clients
    out = []
    for _ in range(n):
        c = rng.randrange(clients)
        seqs[c] += 1
        out.append(Request(c, seqs[c], rng.choice(["deposit", "deposit", "withdraw"]), rng.randint(1, 50)))
    return out


class Server:
    def __init__(self, policy: str):
        assert policy in ("pessimistic", "optimistic", "output-commit")
        self.policy = policy
        self.balance = 0
        self.done = 0                    # requests applied to the current state
        self.outputs = []                # (position, request, paid): cash already handed out
        self.saved = (0, 0)              # stable checkpoint: (balance, requests it includes)
        self.log = []                    # stable log: requests after the checkpoint, in arrival order
        self.buffer = []                 # log entries not yet flushed: lost in a crash
        self.flushes = 0

    def flush(self) -> None:
        if self.buffer:
            self.log += self.buffer
            self.buffer = []
            self.flushes += 1

    def apply(self, r: Request) -> bool:
        """Deterministic: the same requests in the same order always give the same state."""
        if r.kind == "deposit":
            self.balance += r.amount
            return True
        if self.balance >= r.amount:
            self.balance -= r.amount
            return True
        return False

    def handle(self, r: Request) -> None:
        if self.policy == "pessimistic":
            self.log.append(r)           # on stable storage before the request is processed
            self.flushes += 1
        else:
            self.buffer.append(r)
            if self.policy == "optimistic" and len(self.buffer) >= BATCH:
                self.flush()
        paid = self.apply(r)
        self.done += 1
        if r.kind == "withdraw":
            if self.policy == "output-commit":
                self.flush()             # output commit: the state behind an output must be recoverable first
            self.outputs.append((self.done, r, paid))
        if self.done % CHECKPOINT == 0:
            self.flush()
            self.saved = (self.balance, self.done)
            self.log = []                # garbage collection: the checkpoint covers everything logged so far

    def crash_and_recover(self) -> None:
        """Lose memory, restore the checkpoint, replay the stable log. Replayed outputs are not paid again."""
        self.buffer = []
        self.balance, self.done = self.saved
        for r in self.log:
            self.apply(r)
            self.done += 1


def run(policy: str, requests: list, crash_at: int) -> dict:
    """Process requests, crash after `crash_at` of them, recover, and compare with what the world saw."""
    s = Server(policy)
    for r in requests[:crash_at]:
        s.handle(r)
    s.crash_and_recover()
    reference = Server("pessimistic")    # a failure-free run of the requests recovery kept
    for r in requests[:s.done]:
        reference.apply(r)
    return {
        "lost": crash_at - s.done,       # processed, then forgotten: their clients must resend them
        "orphans": sum(1 for pos, _, _ in s.outputs if pos > s.done),   # cash paid for a forgotten state
        "flushes": s.flushes,
        "matches": s.balance == reference.balance,
    }


def main() -> None:
    print(f"Crash at a random point in 200 requests, 2000 runs (checkpoint every {CHECKPOINT}, batch {BATCH}):")
    print(f"  {'policy':14} {'flushes':>8} {'lost requests':>14} {'runs with orphan outputs':>25}")
    for policy in ("pessimistic", "optimistic", "output-commit"):
        flushes = lost = orphaned = 0
        for seed in range(2000):
            rng = random.Random(seed)
            result = run(policy, workload(200, rng), crash_at=rng.randint(1, 200))
            assert result["matches"]
            flushes += result["flushes"]
            lost += result["lost"]
            orphaned += result["orphans"] > 0
        print(f"  {policy:14} {flushes / 2000:8.1f} {lost / 2000:14.2f} {orphaned:25}")


if __name__ == "__main__":
    main()
