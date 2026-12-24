"""The C programs of this folder as traces, checked by the Python detectors in ../.

Run:  python traces.py

main forks T1 and T2, they run one after the other, main joins them. Each
program is traced in both orders; "a / b" means T1 first / T2 first disagree.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eraser  # noqa: E402
import happens_before  # noqa: E402


def ops(t, *accesses):
    return [(t, op, v) for op, v in accesses]


def locked(t, lock, *accesses, mode="lock"):
    return [(t, mode, lock), *ops(t, *accesses), (t, "unlock", lock)]


def inc(v):
    return ("read", v), ("write", v)


def run(first, second):
    return ([("main", "fork", "T1"), ("main", "fork", "T2")] + first + second
            + [("main", "join", "T1"), ("main", "join", "T2")])


def both_orders(t1, t2):
    return [run(t1, t2), run(t2, t1)]


PROGRAMS = {
    "forgotten_lock": both_orders(locked("T1", "m", *inc("counter")), ops("T2", *inc("counter"))),
    "disciplined": both_orders(locked("T1", "m", *inc("counter")), locked("T2", "m", *inc("counter"))),
    "two_locks": both_orders(locked("T1", "mu1", *inc("v")), locked("T2", "mu2", *inc("v"))),
    "rwlock write": both_orders(locked("T1", "rw", ("read", "table"), mode="rlock"),
                                locked("T2", "rw", ("write", "table"))),
    "rwlock read": both_orders(locked("T1", "rw", ("read", "table"), mode="rlock"),
                               locked("T2", "rw", ("write", "table"), mode="rlock")),
    # The consumer cannot finish before the producer: one order only.
    "queue_handoff": [run(ops("T1", ("write", "job")) + locked("T1", "q", ("write", "slot")),
                          locked("T2", "q", ("read", "slot"), ("write", "slot")) + ops("T2", *inc("job")))],
    "hidden_race": both_orders(ops("T1", *inc("y")) + locked("T1", "mu", *inc("v")),
                               locked("T2", "mu", *inc("v")) + ops("T2", *inc("y"))),
}

DETECTORS = {
    "basic lockset": lambda trace: eraser.find_races(trace, states=False, rw_locks=False),
    "Eraser": eraser.find_races,
    "happens-before": happens_before.find_races,
}

if __name__ == "__main__":
    print(f"{'program':16}" + "".join(f"{name:16}" for name in DETECTORS))
    for name, traces in PROGRAMS.items():
        row = f"{name:16}"
        for detect in DETECTORS.values():
            found = [", ".join(sorted({r[0] for r in detect(t)})) or "-" for t in traces]
            row += f"{found[0] if len(set(found)) == 1 else ' / '.join(found):16}"
        print(row)
