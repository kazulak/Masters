"""Deterministic on any build: no result depends on how threads are scheduled."""

import dis
import sys
import threading
from contextlib import nullcontext

from counter import Counter, locked, plain, run


def test_locked_counter_is_exact():
    # A 10 us switch interval makes the GIL change hands often, so that without
    # the lock this test would fail on the GIL build too, not only free-threaded.
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        assert run(locked, threads=4, n=50_000) == 200_000
    finally:
        sys.setswitchinterval(old)


def test_increment_is_a_load_and_a_separate_store():
    ops = [i.opname for i in dis.get_instructions(plain)]
    load, store = ops.index("LOAD_ATTR"), ops.index("STORE_ATTR")
    assert load < ops.index("BINARY_OP") < store


def interleave(c: Counter, use_lock: bool) -> None:
    """Thread A loads, thread B runs a whole increment, A stores (if it can)."""
    loaded = threading.Event()

    def a() -> None:
        with c.lock if use_lock else nullcontext():
            v = c.value
            loaded.set()
            # Without the lock, wait until B has finished its increment. With it,
            # B cannot finish (it waits for the lock), so give up after 0.2 s.
            b_thread.join(timeout=0.2 if use_lock else None)
            c.value = v + 1

    def b() -> None:
        loaded.wait()
        with c.lock if use_lock else nullcontext():
            c.value += 1

    b_thread = threading.Thread(target=b)
    a_thread = threading.Thread(target=a)
    b_thread.start()
    a_thread.start()
    a_thread.join()
    b_thread.join()


def test_store_after_another_increment_loses_it():
    c = Counter()
    interleave(c, use_lock=False)
    assert c.value == 1  # B's increment was overwritten


def test_lock_prevents_the_lost_update():
    c = Counter()
    interleave(c, use_lock=True)
    assert c.value == 2
