"""Replicated types that look reasonable and are wrong (or too weak).

The first two even converge: their merge is a join, just on the wrong lattice, one in which an
update can be "below" a concurrent one and is swallowed by it. Convergence is not enough; the
converged state must also contain every update.
"""


class MaxCounter:
    """One integer per replica, merge = max. Concurrent increments of the same value collapse:
    a and b both go 0 -> 1, and max(1, 1) = 1, not 2."""

    def __init__(self, replica, n=0):
        self.replica = replica
        self.n = n

    def increment(self):
        self.n += 1

    def value(self):
        return self.n

    def merge(self, other):
        return MaxCounter(self.replica, max(self.n, other.n))

    def __eq__(self, other):
        return self.n == other.n


class LastStateSet:
    """A plain set with a Lamport stamp; merge keeps the whole state with the later stamp.
    This is "last writer wins" applied to the entire set: a concurrent add on the other
    replica is discarded along with the rest of its state."""

    def __init__(self, replica, stamp=(0, ""), items=()):
        self.replica = replica
        self.stamp = stamp
        self.items = frozenset(items)

    def add(self, e):
        self.items |= {e}
        self.stamp = (self.stamp[0] + 1, self.replica)

    def value(self):
        return set(self.items)

    def merge(self, other):
        w = self if self.stamp >= other.stamp else other
        return LastStateSet(self.replica, w.stamp, w.items)

    def __eq__(self, other):
        return (self.stamp, self.items) == (other.stamp, other.items)


class TwoPhaseSet:
    """A correct CRDT with weak semantics: a grow-only add set and a grow-only remove set,
    value = adds - removes. Merge (union, union) is a join. But the remove set records the
    *element*, not which add it cancels, so a removed element can never come back.
    The OR-Set fixes exactly this by tombstoning tags instead of elements."""

    def __init__(self, replica, adds=(), removes=()):
        self.replica = replica
        self.adds, self.removes = set(adds), set(removes)

    def add(self, e):
        self.adds.add(e)

    def remove(self, e):
        if e in self.adds:
            self.removes.add(e)

    def value(self):
        return self.adds - self.removes

    def merge(self, other):
        return TwoPhaseSet(self.replica, self.adds | other.adds, self.removes | other.removes)
