"""The shared counter of ../c in Python, with and without the GIL.

    python counter.py        # standard build: the GIL serializes bytecodes
    python3.14t counter.py   # free-threaded build (PEP 703, PEP 779): it does not
"""

import platform
import sys
import threading

THREADS = 4
N = 200_000


def build() -> str:
    gil = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    kind = "GIL enabled" if gil else "free-threaded, GIL disabled"
    return f"Python {platform.python_version()} ({kind})"


class Counter:
    def __init__(self) -> None:
        self.value = 0
        self.lock = threading.Lock()


def plain(c: Counter, n: int) -> None:
    for _ in range(n):
        c.value += 1  # LOAD_ATTR, BINARY_OP, STORE_ATTR: three steps, not one


def inc(v: int) -> int:
    return v + 1


def with_call(c: Counter, n: int) -> None:
    for _ in range(n):
        v = c.value
        v = inc(v)  # entering a function is a point where the GIL can change hands
        c.value = v


def locked(c: Counter, n: int) -> None:
    for _ in range(n):
        with c.lock:  # acquire ... release, like the C spinlocks, but blocking
            c.value = inc(c.value)  # with_call's steps, now safe on both builds


def run(increment, threads: int = THREADS, n: int = N) -> int:
    """Runs `increment` in `threads` threads that start together; returns the count."""
    c = Counter()
    gate = threading.Barrier(threads)

    def body() -> None:
        gate.wait()
        increment(c, n)

    ts = [threading.Thread(target=body) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return c.value


if __name__ == "__main__":
    print(build())
    print(f"switch interval {sys.getswitchinterval() * 1000:.0f} ms, {THREADS} threads x {N}")
    expected = THREADS * N
    for f in (plain, with_call, locked):
        got = run(f)
        print(f"{f.__name__:10} {got:8} of {expected}: {expected - got} updates lost")
