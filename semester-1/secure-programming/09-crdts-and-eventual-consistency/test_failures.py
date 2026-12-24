"""The broken variants fail for the reason the README gives; the CRDT next to them does not."""

import random

from crdts import GCounter, ORSet
from naive import LastStateSet, MaxCounter, TwoPhaseSet
from opbased import DedupCounter, OpCounter, broadcast
from simulation import Network

REPLICAS = ["a", "b", "c"]


def gossip_increments(cls, seed, steps=300):
    """Run the same gossip simulation as test_crdts; return (replicas, number of increments)."""
    rng = random.Random(seed)
    net = Network([cls(r) for r in REPLICAS], rng)
    count = 0

    def inc(i):
        nonlocal count
        net.replicas[i].increment()
        count += 1

    for _ in range(steps):
        net.random_step(inc)
    net.quiesce()
    return net.replicas, count


def test_max_counter_converges_but_loses_increments():
    a, b = MaxCounter("a"), MaxCounter("b")
    a.increment()
    b.increment()
    assert a.merge(b).value() == 1  # two increments, one survives
    for seed in range(10):
        replicas, count = gossip_increments(MaxCounter, seed)
        assert all(r == replicas[0] for r in replicas), "it does converge..."
        assert replicas[0].value() < count, "...to a value that has lost increments"


def test_g_counter_keeps_every_increment():
    for seed in range(10):
        replicas, count = gossip_increments(GCounter, seed)
        assert [r.value() for r in replicas] == [count] * 3


def test_last_state_set_loses_a_concurrent_add():
    a, b = LastStateSet("a"), LastStateSet("b")
    a.add("x")
    b.add("y")  # concurrent: neither has seen the other
    assert a.merge(b).value() == b.merge(a).value() == {"y"}  # converged, x is gone

    a, b = ORSet("a"), ORSet("b")
    a.add("x")
    b.add("y")
    assert a.merge(b).value() == b.merge(a).value() == {"x", "y"}


def test_two_phase_set_cannot_re_add():
    s = TwoPhaseSet("a")
    s.add("x")
    s.remove("x")
    s.add("x")
    assert "x" not in s.value()

    s = ORSet("a")
    s.add("x")
    s.remove("x")
    s.add("x")
    assert "x" in s.value()


def test_op_based_counter_needs_exactly_once_delivery():
    rng = random.Random(3)
    naive = [OpCounter(r) for r in REPLICAS]
    broadcast(naive, rng)
    assert all(r.value() > 60 for r in naive), "duplicated ops were counted twice"

    rng = random.Random(3)
    dedup = [DedupCounter(r) for r in REPLICAS]
    broadcast(dedup, rng)
    assert [r.value() for r in dedup] == [60] * 3
