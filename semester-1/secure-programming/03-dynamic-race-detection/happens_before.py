"""A minimal happens-before race detector, for comparison with Eraser.

Two accesses race when at least one is a write and neither happens before
the other. "Happens before" is program order, fork -> first event of the child,
last event of a thread -> join, and release -> later acquire of the same
lock, tracked with vector clocks. Unlike Eraser, the verdict
depends on the order in which the threads actually ran.
"""
from collections import defaultdict


def leq(a, b):
    return all(clock <= b.get(thread, 0) for thread, clock in a.items())


def join(a, b):
    return {t: max(a.get(t, 0), b.get(t, 0)) for t in a.keys() | b.keys()}


def find_races(trace):
    clock = {}                       # thread -> vector clock
    lock_clock = defaultdict(dict)   # lock -> clock of its last release
    writes = defaultdict(dict)       # variable -> {thread: clock of its last write}
    reads = defaultdict(dict)        # variable -> {thread: clock of its last read}
    races = []
    for index, (t, op, target) in enumerate(trace):
        now = clock.setdefault(t, {t: 1})
        if op in ("lock", "rlock"):
            clock[t] = join(now, lock_clock[target])
        elif op == "unlock":
            lock_clock[target] = dict(now)
            now[t] += 1  # later events of t are not covered by this release
        elif op == "fork":
            clock[target] = join(clock.get(target, {target: 1}), now)
            now[t] += 1
        elif op == "join":
            clock[t] = join(now, clock.get(target, {}))
        elif op in ("read", "write"):
            # A previous conflicting access races unless it happened before now.
            earlier = [writes[target]] + ([reads[target]] if op == "write" else [])
            if not all(leq(e, now) for e in earlier) and target not in {r[0] for r in races}:
                races.append((target, index))
            log = writes if op == "write" else reads
            log[target][t] = now[t]
    return races
