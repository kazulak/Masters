"""Randomised (seeded) tests: semilattice laws of merge, and convergence under hostile gossip."""

import random

import pytest

from crdts import GCounter, LWWRegister, ORSet, PNCounter
from simulation import Network

REPLICAS = ["a", "b", "c"]


def random_states(cls, rng):
    """Three replica states reached by random operations and merges in *one* system.

    They must come from one history: tags and (timestamp, replica) stamps are unique only within
    a system. Two independent "replica a"s would both issue stamp (1, "a") for different values,
    and LWW merge would no longer be commutative. Uniqueness is an assumption of the CRDT.
    """
    states = [cls(r) for r in REPLICAS]
    for _ in range(rng.randrange(20)):
        i = rng.randrange(len(states))
        apply_random_op(states[i], rng)
        if rng.random() < 0.3:
            states[i] = states[i].merge(states[rng.randrange(len(states))])
    return states


def apply_random_op(state, rng):
    if isinstance(state, GCounter):
        state.increment(rng.randrange(1, 4))
    elif isinstance(state, PNCounter):
        state.increment() if rng.random() < 0.6 else state.decrement()
    elif isinstance(state, LWWRegister):
        state.assign(rng.randrange(100))
    else:
        e = rng.choice("xyz")
        state.add(e) if rng.random() < 0.6 else state.remove(e)


TYPES = [GCounter, PNCounter, LWWRegister, ORSet]


@pytest.mark.parametrize("cls", TYPES)
def test_merge_is_a_join(cls):
    rng = random.Random(9)
    for _ in range(300):
        x, y, z = random_states(cls, rng)
        assert x.merge(y) == y.merge(x), "commutative"
        assert x.merge(y).merge(z) == x.merge(y.merge(z)), "associative"
        assert x.merge(x) == x, "idempotent"
        # Updates are inflations: merging an older state back in changes nothing.
        before = x.merge(y)
        after = x.merge(y)
        apply_random_op(after, rng)
        assert after.merge(before) == after


def run(cls, seed, steps=400):
    """Random operations and gossip on 3 replicas; returns (network, log of local ops)."""
    rng = random.Random(seed)
    net = Network([cls(r) for r in REPLICAS], rng)
    log = []

    def local_op(i):
        apply_random_op(net.replicas[i], rng)
        log.append(getattr(net.replicas[i], "stamp", None))

    for _ in range(steps):
        net.random_step(local_op)
    net.quiesce()
    return net, log


@pytest.mark.parametrize("seed", range(20))
def test_counters_converge_to_the_number_of_operations(seed):
    rng = random.Random(seed)
    net = Network([PNCounter(r) for r in REPLICAS], rng)
    expected = 0

    def local_op(i):
        nonlocal expected
        if rng.random() < 0.7:
            net.replicas[i].increment()
            expected += 1
        else:
            net.replicas[i].decrement()
            expected -= 1

    for _ in range(400):
        net.random_step(local_op)
    net.quiesce()
    assert all(r == net.replicas[0] for r in net.replicas)
    assert [r.value() for r in net.replicas] == [expected] * 3


@pytest.mark.parametrize("seed", range(20))
def test_lww_register_converges_to_the_greatest_write(seed):
    net, log = run(LWWRegister, seed)
    assert all(r == net.replicas[0] for r in net.replicas)
    # No write is lost except those overtaken by a write with a larger (timestamp, replica).
    assert net.replicas[0].stamp == max(log)


@pytest.mark.parametrize("seed", range(20))
def test_or_set_converges_and_supports_re_add(seed):
    net, _ = run(ORSet, seed)
    assert all(r == net.replicas[0] for r in net.replicas)
    a, b = net.replicas[0], net.replicas[1]
    a.remove("x")
    b.add("x")  # concurrent with the remove: b's new tag is unknown to a
    merged = a.merge(b)
    assert "x" in merged.value(), "add wins over a concurrent remove"
    merged.remove("x")
    assert "x" not in merged.value()
    merged.add("x")
    assert "x" in merged.value(), "an element can be added again after removal"


def test_or_set_remove_only_affects_observed_adds():
    a, b = ORSet("a"), ORSet("b")
    a.add("x")
    b = b.merge(a)
    b.remove("x")  # b observed a's add, so this removes it
    assert a.merge(b).value() == set()
