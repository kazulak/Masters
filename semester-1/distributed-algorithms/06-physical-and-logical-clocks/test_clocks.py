import pytest

from clocks import happens_before, run_execution, total_order_key, vc_less

SEEDS = range(40)


def pairs(events):
    return [(a, b) for a in events for b in events if a is not b]


@pytest.mark.parametrize("seed", SEEDS)
def test_clock_condition(seed):
    """a -> b implies C(a) < C(b), for both kinds of clock."""
    events = run_execution(seed)
    for a, b in happens_before(events):
        assert a.lamport < b.lamport, (a.name, b.name)
        assert vc_less(a.vector, b.vector), (a.name, b.name)


@pytest.mark.parametrize("seed", SEEDS)
def test_vector_clocks_characterise_happens_before(seed):
    """The converse holds too: V(a) < V(b) exactly when a -> b."""
    events = run_execution(seed)
    hb = happens_before(events)
    for a, b in pairs(events):
        assert vc_less(a.vector, b.vector) == ((a, b) in hb), (a.name, b.name)


def test_lamport_clocks_cannot_detect_concurrency():
    """L(a) < L(b) for concurrent a, b happens all the time: the converse fails."""
    misleading = 0
    for seed in SEEDS:
        events = run_execution(seed)
        hb = happens_before(events)
        misleading += sum(1 for a, b in pairs(events)
                          if a.lamport < b.lamport and (a, b) not in hb and (b, a) not in hb)
    assert misleading > 0


@pytest.mark.parametrize("seed", SEEDS)
def test_total_order_extends_happens_before(seed):
    events = run_execution(seed)
    keys = [total_order_key(e) for e in events]
    assert len(set(keys)) == len(keys), "(timestamp, pid) must be unique"
    position = {e: i for i, e in enumerate(sorted(events, key=total_order_key))}
    for a, b in happens_before(events):
        assert position[a] < position[b]


def test_lamport_timestamps_alone_are_not_unique():
    """Without the pid tie-break, different processes share timestamps."""
    events = run_execution(seed=0)
    stamps = [e.lamport for e in events]
    assert len(set(stamps)) < len(stamps)


def test_broken_receive_rule_violates_clock_condition():
    """A receive that ignores the message timestamp is caught by the clock-condition check."""
    violations = 0
    for seed in SEEDS:
        events = run_execution(seed, broken_lamport=True)
        violations += sum(1 for a, b in happens_before(events) if a.lamport >= b.lamport)
    assert violations > 0
