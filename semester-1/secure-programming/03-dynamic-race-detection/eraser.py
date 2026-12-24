"""The Eraser lockset algorithm (Savage et al., 1997) over a recorded trace.

A trace is a list of events ``(thread, op, target)``:

    ("T1", "lock", "m")     acquire m (in write mode, for a read-write lock)
    ("T1", "rlock", "m")    acquire read-write lock m in read mode
    ("T1", "unlock", "m")   release m, whichever mode it was held in
    ("T1", "read", "x")     read shared variable x
    ("T1", "write", "x")    write shared variable x
    ("T0", "fork", "T1")    T0 starts thread T1  (Eraser ignores fork and join;
    ("T0", "join", "T1")    T0 waits for T1       the happens-before detector uses them)

Eraser enforces a *locking discipline*: every shared variable is protected
by some lock that is held on every access. It never asks in which order the
threads ran, so one run is enough to find a violation, even a run in which
the accesses happened not to overlap.
"""
from collections import defaultdict
from typing import NamedTuple

VIRGIN, EXCLUSIVE, SHARED, SHARED_MODIFIED = "virgin", "exclusive", "shared", "shared-modified"


class Race(NamedTuple):
    variable: str
    index: int  # position in the trace of the access that emptied C(v)
    thread: str
    op: str


class Eraser:
    """Lockset detector. The flags switch the paper's refinements on and off.

    states=False, rw_locks=False is the basic algorithm of section 2.1:
    on every access, C(v) := C(v) ∩ locks_held(t); report when C(v) is empty.
    """

    def __init__(self, states=True, rw_locks=True):
        self.states = states
        self.rw_locks = rw_locks
        self.held = defaultdict(set)        # thread -> locks held in any mode
        self.write_held = defaultdict(set)  # thread -> locks held in write mode
        self.candidates = {}                # C(v); a missing key means "all locks"
        self.state = defaultdict(lambda: VIRGIN)
        self.owner = {}                     # first thread of an exclusive variable
        self.races = []

    def run(self, trace):
        for index, (thread, op, target) in enumerate(trace):
            self.step(index, thread, op, target)
        return self.races

    def step(self, index, thread, op, target):
        if op == "lock":
            self.held[thread].add(target)
            self.write_held[thread].add(target)
        elif op == "rlock":
            self.held[thread].add(target)
        elif op == "unlock":
            self.held[thread].discard(target)
            self.write_held[thread].discard(target)
        elif op in ("read", "write"):
            self.access(index, thread, op, target)
        elif op not in ("fork", "join"):
            raise ValueError(f"unknown operation {op!r}")

    def access(self, index, thread, op, v):
        if self.states and not self.advance_state(thread, op, v):
            return  # virgin or exclusive: one thread so far, nothing to check

        # Read-write lock refinement: a lock held only in read mode protects
        # reads, but cannot protect a write (other readers may hold it too).
        if op == "write" and self.rw_locks:
            protecting = self.write_held[thread]
        else:
            protecting = self.held[thread]
        if v in self.candidates:
            self.candidates[v] &= protecting
        else:
            self.candidates[v] = set(protecting)  # first refinement of "all locks"

        # In the Shared state the variable is read-only so far: keep refining
        # C(v) but stay silent, because read-only data needs no lock.
        reportable = not self.states or self.state[v] == SHARED_MODIFIED
        if reportable and not self.candidates[v] and v not in self.reported():
            self.races.append(Race(v, index, thread, op))

    def advance_state(self, thread, op, v):
        """Figure 4 of the paper. Returns True when C(v) must be updated."""
        state = self.state[v]
        if state == VIRGIN:
            # Initialization: the first thread may access v without locks.
            self.state[v], self.owner[v] = EXCLUSIVE, thread
            return False
        if state == EXCLUSIVE:
            if thread == self.owner[v]:
                return False
            # A second thread: from now on v is shared and C(v) starts here.
            self.state[v] = SHARED_MODIFIED if op == "write" else SHARED
            return True
        if state == SHARED and op == "write":
            self.state[v] = SHARED_MODIFIED
        return True

    def reported(self):
        return {race.variable for race in self.races}


def find_races(trace, **refinements):
    return Eraser(**refinements).run(trace)
