from paxos import Paxos, duel, search

SEEDS = range(1500)


def test_correct_paxos_is_safe_under_loss_duplication_reordering_and_crashes():
    decided = 0
    for seed in SEEDS:
        sim = Paxos(seed)
        assert sim.run(200), f"seed {seed}: {sim.decided()}\n" + "\n".join(sim.trace)
        decided += bool(sim.decided())
    # Not vacuous: many runs do choose a value, so the check had something to check.
    assert decided > len(SEEDS) // 4


def test_learners_agree_with_what_was_chosen():
    for seed in range(200):
        sim = Paxos(seed, n_learners=3)
        sim.run(400)
        learned = [l.learned for l in sim.learners.values() if l.learned]
        assert all(s == sim.chosen() for s in learned)


def test_safety_also_holds_with_five_acceptors_and_three_proposers():
    for seed in range(500):
        assert Paxos(seed, n_acceptors=5, n_proposers=3).run(200)


def test_proposer_ignoring_accepted_values_lets_two_values_be_chosen():
    bad = search(SEEDS, steps=200, ignore_accepted=True)
    assert bad is not None and len(bad.decided()) == 2


def test_acceptor_forgetting_its_state_lets_two_values_be_chosen():
    bad = search(SEEDS, steps=200, forget_on_recover=True)
    assert bad is not None and len(bad.decided()) == 2
    assert any("recovers" in event for event in bad.trace)


def test_duelling_proposers_never_decide():
    sim = duel(rounds=100)
    assert sim.chosen() == set()
    assert min(p.ballot for p in sim.proposers.values()) > 100
    # Nothing was lost: only the last round's accept requests are still in flight.
    assert {m.kind for m in sim.net} == {"accept"}
