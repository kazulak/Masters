"""Both monitors, several processes each: mutual exclusion and condition variables."""
import pytest

import bounded_buffer
import cluster
import workloads

KINDS = ["central", "token"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [2, 4])
def test_mutual_exclusion(kind, n):
    rounds = 50
    results, _ = cluster.run(kind, n, workloads.count, rounds, initial_state={"count": 0})
    intervals = sorted(iv for r in results for iv in r["intervals"])
    overlaps = [(a, b) for a, b in zip(intervals, intervals[1:]) if b[0] < a[1]]
    assert not overlaps, f"{len(overlaps)} overlapping critical sections"
    assert max(r["seen"] for r in results) == n * rounds, "lost updates"


@pytest.mark.parametrize("kind", KINDS)
def test_bounded_buffer_delivers_every_item_once(kind):
    producers, consumers, items = 2, 2, 30
    results, _ = cluster.run(kind, producers + consumers, workloads.producer_consumer,
                             producers, items, initial_state=bounded_buffer.initial_state(2))
    consumed = sorted(x for r in results for x in r)
    assert consumed == sorted(p * 1000 + i for p in range(producers) for i in range(items))


@pytest.mark.parametrize("kind", KINDS)
def test_broadcast_wakes_every_waiter(kind):
    results, _ = cluster.run(kind, 4, workloads.gather_then_go, initial_state={})
    assert results == ["through"] * 4
