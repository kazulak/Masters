import random

import pytest

from recovery import Message, chandy_lamport, naive_snapshot, orphans, random_history, record, recovery_line, zigzag


def test_record_numbers_events_per_process():
    h = record(2, [("send", 0, 1, "m"), ("ckpt", 0), ("recv", 1, "m"), ("ckpt", 1)])
    assert h.ends == [1, 1]
    assert h.checkpoints == [[0, 1], [0, 1]]
    assert h.messages == [Message(src=0, send=1, dst=1, recv=1)]


def test_a_receive_without_its_send_is_an_orphan():
    m = Message(src=0, send=1, dst=1, recv=1)
    assert orphans([0, 1], [m]) == [m]       # P1 remembers receiving, P0 forgot sending
    assert orphans([1, 0], [m]) == []        # in transit: sent, not yet received
    assert orphans([1, 1], [m]) == []


@pytest.mark.parametrize("rounds", [1, 2, 5, 20])
def test_zigzag_rolls_everything_back_to_the_start(rounds):
    h = record(2, zigzag(rounds))
    assert recovery_line(h, failed=1) == [0, 0]
    assert recovery_line(h, failed=0) == [0, 0]


def test_a_coordinated_checkpoint_stops_the_domino():
    # Both processes checkpoint at a moment with nothing in flight: a consistent cut.
    steps = zigzag(3) + [("ckpt", 0), ("ckpt", 1)] + zigzag(3)
    h = record(2, steps)
    middle = record(2, zigzag(3)).ends
    assert recovery_line(h, failed=1) == middle


@pytest.mark.parametrize("seed", range(200))
def test_recovery_line_is_consistent_and_made_of_checkpoints(seed):
    rng = random.Random(seed)
    n = rng.randint(2, 5)
    h = record(n, random_history(n, 120, rng.choice([0.05, 0.2, 0.5]), rng))
    failed = rng.randrange(n)
    cut = recovery_line(h, failed)
    assert orphans(cut, h.messages) == []
    assert cut[failed] <= max(h.checkpoints[failed])
    for p in range(n):
        assert cut[p] == h.ends[p] or cut[p] in h.checkpoints[p]


@pytest.mark.parametrize("seed", range(300))
def test_chandy_lamport_counts_all_money(seed):
    n = 2 + seed % 4
    assert chandy_lamport(n, seed) == n * 100


def test_naive_snapshot_miscounts():
    totals = [naive_snapshot(4, seed) for seed in range(100)]
    assert any(t != 400 for t in totals)
