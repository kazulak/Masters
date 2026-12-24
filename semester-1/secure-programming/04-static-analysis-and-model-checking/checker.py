"""A tiny explicit-state model checker in the spirit of Java PathFinder.

A thread is a generator function f(s) acting on shared memory s. Each `yield` ends one atomic
step, so the code between two yields runs without interference. `yield lock("m")` asks for lock
m: the thread is not scheduled again until m is free, and its next step starts holding m.

check() tries every interleaving by depth-first search. A state is the shared memory, the lock
owners and, for every thread, its program counter and local variables (read from the paused
generator frame, as JPF reads the JVM stack). States already seen are not explored again, which
is what makes loops like a spin-wait finite.
"""

import copy
import linecache
import sys
from dataclasses import dataclass


def lock(name):
    """What a thread yields to wait for and then acquire lock `name`."""
    return ("lock", name)


class Shared:
    """Shared memory: variables indexed like a dict, plus non-reentrant locks."""

    def __init__(self, init):
        self.vars = copy.deepcopy(init)
        self.locks = {}  # lock name -> index of the owning thread
        self.current = None  # index of the thread taking the current step

    def __getitem__(self, name):
        return self.vars[name]

    def __setitem__(self, name, value):
        self.vars[name] = value

    def unlock(self, name):
        assert self.locks.get(name) == self.current, f"unlock of {name} that is not held"
        del self.locks[name]


def freeze(value):
    """A hashable copy, so a state can go into the visited set."""
    if isinstance(value, dict):
        return tuple(sorted((k, freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return value


def thread_name(f, t):
    return f"T{t}:{getattr(f, 'func', f).__name__}"  # unwraps functools.partial


class Run:
    """One execution of the program, driven one step at a time by the checker."""

    def __init__(self, threads, init):
        self.s = Shared(init)
        self.gens = [f(self.s) for f in threads]
        self.waiting = [None] * len(threads)  # lock a thread waits for before its next step
        self.done = [False] * len(threads)

    def enabled(self):
        return [t for t, g in enumerate(self.gens)
                if not self.done[t] and self.waiting[t] not in self.s.locks]

    def step(self, t):
        if self.waiting[t] is not None:
            self.s.locks[self.waiting[t]] = t
        self.s.current = t
        try:
            request = next(self.gens[t])  # assertion errors and other exceptions propagate
            self.waiting[t] = request[1] if request else None
        except StopIteration:
            self.done[t], self.waiting[t] = True, None

    def state(self):
        threads = []
        for t, g in enumerate(self.gens):
            if self.done[t]:
                threads.append("done")
                continue
            frame = g.gi_frame
            local = {k: v for k, v in frame.f_locals.items() if v is not self.s}
            threads.append((frame.f_lasti, self.waiting[t], freeze(local)))
        return freeze(self.s.vars), freeze(self.s.locks), tuple(threads)


@dataclass
class Result:
    verdict: str  # "verified", "assertion violation", "deadlock" or "error"
    states: int
    message: str = ""
    path: tuple = ()
    threads: tuple = ()
    init: dict = None

    def __str__(self):
        head = f"{self.verdict} after {self.states} states"
        if self.verdict == "verified":
            return head
        return "\n".join([f"{head}: {self.message}", *explain(self.threads, self.init, self.path)])


def check(threads, init, final=None):
    """Explore all interleavings of `threads` starting from shared variables `init`.

    `final(vars)` is asserted in every state where all threads have finished.
    """
    threads, visited, stack = tuple(threads), set(), [()]
    while stack:
        path = stack.pop()
        run = Run(threads, init)  # generators cannot be copied, so replay the path from the start
        try:
            for t in path:
                run.step(t)
            if final and all(run.done):
                assert final(run.s.vars), "final condition does not hold"
        except AssertionError as e:
            return Result("assertion violation", len(visited), str(e), path, threads, init)
        except Exception as e:
            return Result("error", len(visited), repr(e), path, threads, init)
        key = run.state()
        if key in visited:
            continue
        visited.add(key)
        enabled = run.enabled()
        if not enabled and not all(run.done):
            blocked = ", ".join(f"{thread_name(threads[t], t)} waits for {run.waiting[t]}"
                                for t in range(len(threads)) if not run.done[t])
            return Result("deadlock", len(visited), blocked, path, threads, init)
        stack.extend(path + (t,) for t in reversed(enabled))
    return Result("verified", len(visited))


def explain(threads, init, path):
    """Replay a counterexample, listing the source lines each step ran and the memory after it."""
    run, lines = Run(threads, init), []
    for i, t in enumerate(path, 1):
        code, ran = run.gens[t].gi_code, []
        acquired = run.waiting[t]

        def tracer(frame, event, arg):
            if frame.f_code is not code:
                return None
            if event == "line":
                line = linecache.getline(code.co_filename, frame.f_lineno)
                ran.append(line.split("  #")[0].strip())
            return tracer

        sys.settrace(tracer)
        try:
            run.step(t)
        except Exception:
            pass  # the last step is the failing one; its lines are already recorded
        finally:
            sys.settrace(None)
        source = " | ".join(line for line in ran if line != "yield")
        if acquired is not None:
            source = f"[acquires {acquired}] {source}"
        memory = " ".join(f"{k}={v}" for k, v in run.s.vars.items())
        lines.append(f"  {i:>3}. {thread_name(threads[t], t):<20} {source}\n{'':<26} -> {memory}")
    return lines
