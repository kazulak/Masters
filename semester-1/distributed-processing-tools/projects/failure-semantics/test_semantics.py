"""Each combination of transport, server and client behaves as its failure semantics says.

The proxy is seeded, so the faults are the same from run to run; over UDP the
retransmission timing can still vary slightly.
"""
import pytest

from experiment import run

CALLS = 150


def test_udp_retransmissions_are_executed_again():
    r = run("udp", [], 0, CALLS)
    assert r["done"] == CALLS
    assert r["repeated"] > 0 and r["value"] > CALLS


@pytest.mark.parametrize("options", [["--xid-cache"], ["--dedup"]])
def test_udp_with_duplicate_filtering_is_exactly_once(options):
    r = run("udp", options, 0, CALLS)
    assert (r["done"], r["value"], r["repeated"], r["never"]) == (CALLS, CALLS, 0, 0)


def test_tcp_without_retries_is_at_most_once():
    r = run("tcp", [], 0, CALLS)
    assert r["failed"] > 0 and r["repeated"] == 0
    assert r["done"] <= r["value"] <= CALLS, "failed calls may or may not have been executed"


def test_tcp_retries_without_dedup_execute_calls_twice():
    r = run("tcp", [], 3, CALLS)
    assert r["done"] == CALLS and r["repeated"] > 0


def test_tcp_retries_with_dedup_are_exactly_once():
    r = run("tcp", ["--dedup"], 3, CALLS)
    assert (r["done"], r["value"], r["repeated"], r["never"]) == (CALLS, CALLS, 0, 0)
    assert r["replayed"] > 0, "some retries must have been answered from the table"
