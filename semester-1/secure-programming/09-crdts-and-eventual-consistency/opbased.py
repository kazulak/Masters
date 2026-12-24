"""An operation-based counter, and why it relies on the delivery layer.

Replicas broadcast operations, not states. Increments commute, so the order of delivery does
not matter for a counter. But applying an operation is not idempotent: a duplicated `inc` is
counted twice and a lost one never. Op-based CRDTs therefore need exactly-once delivery (and,
for types whose operations do not commute, such as remove after add, causal delivery too).
In practice the middleware provides it by numbering operations, as `DedupCounter` does.
"""


class OpCounter:
    def __init__(self, replica):
        self.replica = replica
        self.n = 0
        self.seq = 0

    def increment(self):
        """Apply locally and return the operation to broadcast."""
        self.seq += 1
        self.n += 1
        return (self.replica, self.seq)

    def apply(self, op):
        self.n += 1

    def value(self):
        return self.n


class DedupCounter(OpCounter):
    """Exactly-once on top of at-least-once: remember which (replica, seq) were applied."""

    def __init__(self, replica):
        super().__init__(replica)
        self.applied = set()

    def apply(self, op):
        if op not in self.applied:
            self.applied.add(op)
            self.n += 1


def broadcast(replicas, rng, ops_per_replica=20):
    """Each replica increments; every op reaches every other replica 1-3 times, in random order."""
    pending = []
    for src, r in enumerate(replicas):
        for _ in range(ops_per_replica):
            op = r.increment()
            for dst in range(len(replicas)):
                if dst != src:
                    pending += [(dst, op)] * rng.choice([1, 1, 2, 3])
    rng.shuffle(pending)
    for dst, op in pending:
        replicas[dst].apply(op)
