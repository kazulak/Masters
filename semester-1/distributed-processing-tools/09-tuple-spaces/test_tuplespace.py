import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import primes
from client import RemoteSpace
from tuplespace import ANY, TupleSpace, matches


def test_matching():
    assert matches(("task", int, float), ("task", 7, 3.5))
    assert matches(("task", ANY), ("task", [1, 2]))
    assert not matches(("task", int), ("task", 7, 3.5)), "arity differs"
    assert not matches(("task", int), ("task", 3.5)), "formal type differs"
    assert not matches(("task", int), ("task", True)), "a bool is not an int"
    assert not matches(("n", 1), ("n", 1.0)), "actual of another type"
    assert not matches(("task", 1), ("other", 1))


def test_in_removes_rd_does_not():
    ts = TupleSpace()
    ts.out(("x", 1))
    assert ts.rd(("x", int)) == ("x", 1)
    assert ts.rdp(("x", int)) == ("x", 1)
    assert ts.in_(("x", int)) == ("x", 1)
    assert ts.inp(("x", int)) is None
    assert ts.rdp(("x", int)) is None


def test_in_blocks_until_out():
    ts = TupleSpace()
    got = []
    t = threading.Thread(target=lambda: got.append(ts.in_(("ping", int))))
    t.start()
    time.sleep(0.1)
    assert not got, "in_ returned before anything matched"
    ts.out(("pong", 1))                     # does not match
    ts.out(("ping", 2))
    t.join(timeout=2)
    assert got == [("ping", 2)]
    assert ts.inp(("pong", int)) == ("pong", 1)


def test_waiting_readers_all_see_a_tuple_and_one_taker_gets_it():
    ts = TupleSpace()
    read, taken = [], []

    def take():
        try:
            taken.append(ts.in_(("v", int), timeout=0.5))
        except TimeoutError:
            pass

    readers = [threading.Thread(target=lambda: read.append(ts.rd(("v", int)))) for _ in range(3)]
    takers = [threading.Thread(target=take) for _ in range(2)]
    for th in readers:
        th.start()
    time.sleep(0.1)
    for th in takers:
        th.start()
    time.sleep(0.1)
    ts.out(("v", 1))
    for th in readers:
        th.join(timeout=2)
    for th in takers:
        th.join(timeout=2)
    assert read == [("v", 1)] * 3
    assert taken == [("v", 1)], "exactly one taker; the other timed out"
    assert len(ts) == 0


def test_timeout_withdraws_the_request():
    ts = TupleSpace()
    with pytest.raises(TimeoutError):
        ts.in_(("never", int), timeout=0.1)
    ts.out(("never", 1))
    assert len(ts) == 1, "the timed-out request must not take the tuple"


def test_eval_puts_the_result():
    ts = TupleSpace()
    ts.eval_(lambda n: ("square", n, n * n), 12)
    assert ts.in_(("square", 12, int), timeout=2) == ("square", 12, 144)


@pytest.fixture
def server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    endpoint = f"tcp://127.0.0.1:{port}"
    proc = subprocess.Popen([sys.executable, "server.py", endpoint], cwd=Path(__file__).parent,
                            stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().startswith("tuple space on")
    yield endpoint
    RemoteSpace(endpoint).stop_server()
    proc.wait(timeout=5)


def test_remote_in_waits_for_another_clients_out(server):
    a, b = RemoteSpace(server), RemoteSpace(server)
    got = []
    t = threading.Thread(target=lambda: got.append(a.in_(("msg", str), timeout=5)))
    t.start()
    time.sleep(0.2)
    assert not got
    b.out(("msg", "hello"))
    t.join(timeout=5)
    assert got == [("msg", "hello")]
    assert b.inp(("msg", str)) is None
    a.close()
    b.close()


def test_master_and_workers(server):
    assert primes.master(server, 4, 100_000) == 9592
