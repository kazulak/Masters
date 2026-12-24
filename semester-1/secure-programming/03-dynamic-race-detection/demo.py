"""Small threaded programs, traced and checked by Eraser and by happens-before.

Run:  python demo.py

The threads run one after another (start, join, start, join) so the trace,
and the happens-before verdict, is the same on every run. Eraser's verdict
would not change under any other interleaving.
"""
import threading

import eraser
import happens_before
from tracer import Shared, Trace, TracedLock, TracedRWLock


def run_threads(trace, *bodies):
    for i, body in enumerate(bodies, 1):
        t = threading.Thread(target=body, name=f"T{i}")
        trace.record("fork", t.name)
        t.start()
        t.join()
        trace.record("join", t.name)


def disciplined():
    """Every access to the counter holds m."""
    trace = Trace()
    m, counter = TracedLock(trace, "m"), Shared(trace, "counter", 0)

    def work():
        with m:
            counter.set(counter.get() + 1)
    run_threads(trace, work, work)
    return trace.events


def forgotten_lock():
    """T2 updates the counter without m."""
    trace = Trace()
    m, counter = TracedLock(trace, "m"), Shared(trace, "counter", 0)

    def careful():
        with m:
            counter.set(counter.get() + 1)

    def careless():
        counter.set(counter.get() + 1)  # bug: m is not held
    run_threads(trace, careful, careless)
    return trace.events


def init_then_read():
    """T1 builds a configuration without locks; T2 and T3 only read it."""
    trace = Trace()
    config = Shared(trace, "config")
    run_threads(trace, lambda: config.set({"retries": 3}),
                lambda: config.get()["retries"],
                lambda: config.get()["retries"])
    return trace.events


def rw_lock(writer_takes_read_lock):
    """Readers share a read lock; the writer must hold it in write mode."""
    trace = Trace()
    rw, table = TracedRWLock(trace, "rw"), Shared(trace, "table", {})

    def reader():
        with rw.read():
            table.get().get("k")

    def writer():
        with rw.read() if writer_takes_read_lock else rw.write():  # bug if True
            table.set({"k": 1})
    run_threads(trace, reader, writer, reader)
    return trace.events


def queue_handoff():
    """T1 fills a job, hands it over through a locked queue, T2 owns it after."""
    trace = Trace()
    q_lock, queue, job = TracedLock(trace, "queue"), [], Shared(trace, "job")

    def producer():
        job.set("raw")
        with q_lock:
            queue.append(job)

    def consumer():
        with q_lock:
            mine = queue.pop()
        mine.set(mine.get() + " -> done")  # correct: T2 is now the only user
    run_threads(trace, producer, consumer)
    return trace.events


SCENARIOS = {
    "disciplined": disciplined,
    "forgotten lock": forgotten_lock,
    "init, then read-only": init_then_read,
    "rw lock, writer in write mode": lambda: rw_lock(False),
    "rw lock, writer in read mode": lambda: rw_lock(True),
    "ownership via queue": queue_handoff,
}


def verdict(races):
    return ", ".join(sorted({r[0] for r in races})) or "-"


if __name__ == "__main__":
    print(f"{'scenario':32}{'basic lockset':16}{'Eraser':16}{'happens-before':16}")
    for name, scenario in SCENARIOS.items():
        trace = scenario()
        basic = eraser.find_races(trace, states=False, rw_locks=False)
        full = eraser.find_races(trace)
        hb = happens_before.find_races(trace)
        print(f"{name:32}{verdict(basic):16}{verdict(full):16}{verdict(hb):16}")
