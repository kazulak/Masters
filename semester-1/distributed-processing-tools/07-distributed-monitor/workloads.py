"""Workloads for cluster.run(): module-level functions, so "spawn" can import them.

Each takes (monitor, me, n, *args) and returns something picklable.
"""
from __future__ import annotations

import time

import bounded_buffer
from monitor import Monitor


def count(m: Monitor, me: int, n: int, rounds: int, active: int | None = None,
          think: float | None = 0.0) -> dict:
    """Increment state["count"] `rounds` times (only processes 0 .. active-1, if given).

    Between entries the process sleeps `think` seconds; sleep(0) only yields the
    CPU, which lets the monitor's receiving thread run. think=None skips even
    that, so a process holding the token re-enters before it has read the
    requests waiting for it.

    Returns the (enter, exit) time of each round and the last count seen. With
    mutual exclusion the intervals never overlap (time.monotonic is one clock
    for all processes on a Linux host) and the highest count seen by any
    process is the number of entries; a lost update makes it smaller.
    """
    intervals, seen = [], 0
    if active is not None and me >= active:
        return {"intervals": intervals, "seen": seen}
    for _ in range(rounds):
        with m:
            start = time.monotonic()
            m.state["count"] += 1
            seen = m.state["count"]
            end = time.monotonic()
        intervals.append((start, end))
        if think is not None:
            time.sleep(think)
    return {"intervals": intervals, "seen": seen}


def producer_consumer(m: Monitor, me: int, n: int, producers: int, items: int) -> list[int]:
    """Processes 0 .. producers-1 put `items` values each; the rest consume them.

    Returns what this process consumed (empty for producers). The consumers
    split the total evenly, so (n - producers) must divide producers * items.
    """
    if me < producers:
        for i in range(items):
            bounded_buffer.put(m, me * 1000 + i)
        return []
    share = producers * items // (n - producers)
    return [bounded_buffer.get(m) for _ in range(share)]


def gather_then_go(m: Monitor, me: int, n: int) -> str:
    """Everyone but process 0 waits on "go"; process 0 broadcasts once all wait."""
    with m:
        if me == 0:
            while m.state.get("waiting", 0) < n - 1:
                m.wait("all_waiting")
            m.state["go"] = True
            m.broadcast("go")
        else:
            m.state["waiting"] = m.state.get("waiting", 0) + 1
            m.signal("all_waiting")
            while not m.state.get("go"):
                m.wait("go")
            m.state["through"] = m.state.get("through", 0) + 1
        return "through"
