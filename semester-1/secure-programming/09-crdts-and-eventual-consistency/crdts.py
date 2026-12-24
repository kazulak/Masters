"""State-based CRDTs (Shapiro et al., 2011): G-Counter, PN-Counter, LWW-Register, OR-Set.

Every type here is a join-semilattice. Local updates only move the state *up* in the
partial order, and `merge` returns the least upper bound (join) of two states. A join is
commutative, associative and idempotent by definition, so replicas that eventually see the
same set of updates converge to the same state, regardless of the order in which states
arrive, how often they arrive, or how they were batched. That is strong eventual consistency.

`merge` is pure: it returns a new object and leaves both arguments untouched. Equality
compares the replicated state only, never the replica id.
"""


class GCounter:
    """Grow-only counter.

    State: a map replica -> number of increments made *at that replica*.
    Lattice: the product of (N, <=), one copy per replica; join = pointwise max.
    Each replica only ever increments its own entry, so the max of two entries is simply the
    more recent knowledge about that replica; nothing is double-counted or lost.
    """

    def __init__(self, replica, counts=None):
        self.replica = replica
        self.counts = dict(counts or {})

    def increment(self, n=1):
        assert n >= 0, "a G-Counter cannot go down: that would leave the lattice"
        self.counts[self.replica] = self.counts.get(self.replica, 0) + n

    def value(self):
        return sum(self.counts.values())

    def merge(self, other):
        keys = self.counts.keys() | other.counts.keys()
        # max is commutative, associative and idempotent on each entry, hence on the map.
        return GCounter(self.replica, {k: max(self.counts.get(k, 0), other.counts.get(k, 0)) for k in keys})

    def __eq__(self, other):
        return {k: v for k, v in self.counts.items() if v} == {k: v for k, v in other.counts.items() if v}


class PNCounter:
    """Counter with increment and decrement.

    State: two G-Counters, P (increments) and N (decrements); value = P - N.
    Lattice: the product of two G-Counter lattices; join = join on each component.
    A single map with +/- entries would not work: decrementing moves an entry down, and
    max-merge would then discard the decrement.
    """

    def __init__(self, replica, p=None, n=None):
        self.replica = replica
        self.p = p or GCounter(replica)
        self.n = n or GCounter(replica)

    def increment(self, k=1):
        self.p.increment(k)

    def decrement(self, k=1):
        self.n.increment(k)

    def value(self):
        return self.p.value() - self.n.value()

    def merge(self, other):
        return PNCounter(self.replica, self.p.merge(other.p), self.n.merge(other.n))

    def __eq__(self, other):
        return self.p == other.p and self.n == other.n


class LWWRegister:
    """Last-writer-wins register.

    State: (timestamp, replica, value). The pair (timestamp, replica) is a *total* order with
    no ties, because replica ids are unique. A total order is a lattice whose join is max, so
    merge keeps the write with the larger (timestamp, replica).
    The timestamp is a Lamport clock: a new write gets 1 + the largest timestamp this replica
    has seen, so a write made after observing another write always wins over it. Concurrent
    writes are decided arbitrarily (but identically everywhere) by replica id: one is lost.
    """

    def __init__(self, replica, stamp=(0, ""), value=None):
        self.replica = replica
        self.stamp = stamp
        self.value_ = value

    def assign(self, value):
        self.stamp = (self.stamp[0] + 1, self.replica)
        self.value_ = value

    def value(self):
        return self.value_

    def merge(self, other):
        winner = self if self.stamp >= other.stamp else other
        return LWWRegister(self.replica, winner.stamp, winner.value_)

    def __eq__(self, other):
        return (self.stamp, self.value_) == (other.stamp, other.value_)


class ORSet:
    """Observed-remove set, add-wins.

    State: `adds`, a set of (element, tag), and `removed`, a set of tags (tombstones).
    Every add creates a fresh tag (replica, seq), unique across the system. remove(e) tombstones
    only the tags of e that this replica has *observed*. An add concurrent with the remove has a
    tag the remover never saw, so it survives: add wins. Re-adding after a remove works because
    the new add has a new tag.
    Lattice: the product of two grow-only sets under subset; join = union on each component.
    Union is commutative, associative and idempotent.
    """

    def __init__(self, replica, adds=(), removed=()):
        self.replica = replica
        self.adds = set(adds)
        self.removed = set(removed)

    def _fresh_tag(self):
        # The next sequence number for this replica. Our own tags are never discarded
        # (tombstoned tags stay in `adds`), so this never reuses a tag.
        seq = max((t[1] for _, t in self.adds if t[0] == self.replica), default=0)
        return (self.replica, seq + 1)

    def add(self, element):
        self.adds.add((element, self._fresh_tag()))

    def remove(self, element):
        self.removed |= {t for e, t in self.adds if e == element}

    def value(self):
        return {e for e, t in self.adds if t not in self.removed}

    def merge(self, other):
        return ORSet(self.replica, self.adds | other.adds, self.removed | other.removed)

    def __eq__(self, other):
        return (self.adds, self.removed) == (other.adds, other.removed)
