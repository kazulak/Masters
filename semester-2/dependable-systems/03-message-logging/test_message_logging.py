import random

import pytest

from message_logging import CHECKPOINT, Request, Server, run, workload


def cases(n):
    for seed in range(n):
        rng = random.Random(seed)
        yield workload(120, rng), rng.randint(1, 120)


def test_order_matters():
    # The log must keep the arrival order: the same requests in another order give another state.
    a, b = Server("pessimistic"), Server("pessimistic")
    deposit, withdraw = Request(0, 1, "deposit", 10), Request(1, 1, "withdraw", 10)
    for r in (deposit, withdraw):
        a.apply(r)
    for r in (withdraw, deposit):
        b.apply(r)
    assert (a.balance, b.balance) == (0, 10)


@pytest.mark.parametrize("policy", ["pessimistic", "optimistic", "output-commit"])
def test_replay_rebuilds_exactly_the_state_it_kept(policy):
    assert all(run(policy, reqs, crash)["matches"] for reqs, crash in cases(300))


def test_pessimistic_logging_loses_nothing():
    assert all(run("pessimistic", reqs, crash)["lost"] == 0 for reqs, crash in cases(300))


def test_optimistic_logging_can_contradict_the_outside_world():
    assert any(run("optimistic", reqs, crash)["orphans"] > 0 for reqs, crash in cases(300))


def test_output_commit_never_contradicts_the_outside_world():
    assert all(run("output-commit", reqs, crash)["orphans"] == 0 for reqs, crash in cases(300))


def test_flushes_rank_the_policies():
    reqs, _ = next(cases(1))
    flushes = {p: run(p, reqs, len(reqs))["flushes"] for p in ("pessimistic", "output-commit", "optimistic")}
    assert flushes["pessimistic"] > flushes["output-commit"] > flushes["optimistic"]


def test_checkpoints_keep_the_log_short():
    s = Server("pessimistic")
    for r in workload(200, random.Random(1)):
        s.handle(r)
        assert len(s.log) < CHECKPOINT
