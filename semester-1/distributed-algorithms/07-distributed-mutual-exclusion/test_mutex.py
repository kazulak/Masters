import pytest

from mutex import messages_per_entry, run

CORRECT = ["central", "ricart-agrawala", "token-ring"]
SEEDS = range(30)
LOADS = [(0, 2), (0, 50)]


@pytest.mark.parametrize("algorithm", CORRECT)
@pytest.mark.parametrize("think", LOADS)
def test_safety_and_liveness(algorithm, think):
    for seed in SEEDS:
        monitor, _ = run(algorithm, n=5, rounds=5, seed=seed, think=think)
        assert monitor.violations == 0, f"two clients in the CS (seed {seed})"
        assert monitor.entries == 5 * 5, f"not every request was granted (seed {seed})"
        assert not monitor.pending


@pytest.mark.parametrize("n", [2, 3, 6])
def test_message_counts_match_theory(n):
    assert messages_per_entry("central", n, think=(0, 50)) == 3
    assert messages_per_entry("ricart-agrawala", n, think=(0, 50)) == 2 * (n - 1)
    # Heavy load: the token almost always finds a waiting neighbour.
    assert 1 <= messages_per_entry("token-ring", n, think=(0, 0)) < 1.2


def test_token_ring_costs_more_when_idle():
    assert messages_per_entry("token-ring", 5, think=(0, 300)) > 5


def test_broken_tie_break_is_caught_by_safety_check():
    """Equal timestamps without the pid tie-break: both sides reply, both enter."""
    violations = sum(run("broken-ricart-agrawala", seed=seed, think=(0, 2))[0].violations
                     for seed in SEEDS)
    assert violations > 0
