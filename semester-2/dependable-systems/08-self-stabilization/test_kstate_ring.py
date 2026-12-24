import random

import pytest

from kstate_ring import closed, find_cycle, legitimate, move, privileged, run


@pytest.mark.parametrize("n", [3, 5, 8, 13])
@pytest.mark.parametrize("extra", [-1, 0])  # K = N - 1 and K = N
def test_random_daemon_converges_and_stays_legitimate(n, extra):
    k = n + extra
    for seed in range(300):
        steps, s = run(n, k, seed)
        assert steps is not None, f"seed {seed} did not stabilise"
        rng = random.Random(seed)
        for _ in range(200):  # closure: once one token, always one token
            s = move(s, rng.choice(privileged(s, k)), k)
            assert legitimate(s, k)


def test_every_state_has_a_privilege():
    # Otherwise "converges" would be trivially true for a deadlocked ring.
    rng = random.Random(0)
    for _ in range(2000):
        n = rng.randrange(2, 10)
        k = rng.randrange(2, 10)
        assert privileged(tuple(rng.randrange(k) for _ in range(n)), k)


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_exhaustively_no_cycle_and_closed_when_k_at_least_n_minus_1(n):
    for k in (n - 1, n):
        assert find_cycle(n, k) is None
        assert closed(n, k)


@pytest.mark.parametrize("n", [4, 5, 6])
def test_k_too_small_has_a_daemon_schedule_with_several_tokens_forever(n):
    k = n - 2
    cycle = find_cycle(n, k)
    assert cycle is not None
    # Replay the schedule for three laps: it never reaches a legitimate state.
    s = cycle[0][0]
    for _ in range(3):
        for state, machine in cycle:
            assert s == state and len(privileged(s, k)) > 1
            assert machine in privileged(s, k)
            s = move(s, machine, k)
    assert s == cycle[0][0]


def test_known_cycle_for_four_machines_and_two_states():
    cycle = find_cycle(4, 2)
    assert cycle[0] == ((0, 0, 1, 0), 0)
    assert len(cycle) == 8
    assert {machine for _, machine in cycle} == {0, 1, 2, 3}  # a fair schedule
