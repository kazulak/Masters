# Static analysis and model checking

> Part of [Safety-Oriented Programming](../) · a small explicit-state model checker that finds lost updates, deadlocks and a high-level data race by trying every interleaving

## Why it matters

A concurrency bug may show up once in a million runs, so passing tests prove little. Java PathFinder (JPF)
runs a Java program on its own virtual machine and, at every point where a thread switch could matter,
explores *all* choices. When it finds an assertion failure, a deadlock or an uncaught exception, it prints the
exact schedule that leads there. This topic builds a toy version to see how that works and why it gets
expensive so quickly.

## Core ideas

- **Three ways to look for bugs.** *Testing* runs some schedules: no false alarms, but it misses bugs (false
  negatives). *Static analysis* (lockset checkers, type systems) reasons about the source without running
  it: it covers all executions but over-approximates, so it reports false positives (and practical tools
  also give up soundness in places, so they miss bugs too). *Model checking*
  explores every reachable state of a finite model: a reported bug is real and comes with a counterexample,
  and "verified" is a proof, but only for that model, those inputs and that number of threads.
- **State space.** A state is shared memory plus each thread's program counter and locals. A step runs one
  thread up to its next scheduling point. The checker does a depth-first search over this graph.
- **State matching.** Many schedules reach the same state; storing visited states turns an exploration of
  paths into one of states, and makes cyclic programs (spin loops) finite.
- **Properties.** Assertions (local invariants), deadlock (some thread unfinished, none can move), runtime
  errors, and a condition on the final state.
- **High-level data races** (Artho, Havelund, Biere). Eraser-style lockset checking asks "is every access to
  `x` protected by a common lock?". Code that updates `x` and `y` in two separate critical sections passes
  that check, yet another thread can observe the pair half-updated. The bug is in the *atomicity* of the
  view `{x, y}`, not in any single access. The model checker finds it because it checks the invariant
  `x == y`, not lock discipline.

```mermaid
flowchart LR
    S0["x=0 y=0"] -->|"writer: lock, x=1, unlock"| S1["x=1 y=0"]
    S1 -->|"writer: lock, y=1, unlock"| S2["x=1 y=1"]
    S1 -->|"reader: lock, read, unlock"| BAD["reader sees (1, 0)"]
```

### The state explosion

States explored for `n` counter threads (`python examples.py`, one run; the counts are deterministic):

| threads | unsafe `x += 1` | with a lock |
|---:|---:|---:|
| 1 | 3 | 4 |
| 2 | 12 | 15 |
| 3 | 59 | 54 |
| 4 | 330 | 189 |
| 5 | 2027 | 648 |

Without state matching the checker would walk schedules instead: `(2n)!/2^n` of them for `n` threads of two
steps, 113,400 for five. Locks shrink the space because they rule out interleavings. JPF fights the same
growth with **partial-order reduction**: steps that touch only thread-local data, or commute with every
other thread's next step, are not interleaved at all, so it only switches threads before a shared access
or a synchronization operation.

### What JPF does that this toy does not

- Works on real Java bytecode, finds scheduling points itself and backtracks by restoring a saved VM state.
  Here threads mark steps with `yield` by hand, and the checker replays each path from the start, because a
  Python generator cannot be copied.
- Partial-order reduction, heap symmetry reduction and state hashing that scale to millions of states.
- Nondeterministic data choices (`Verify.getInt`), symbolic execution (Symbolic PathFinder) and listeners
  such as a race detector.
- Both JPF and this toy explore sequentially consistent interleavings only: reorderings allowed by the Java
  memory model (topic 07) are not modelled, so Peterson's algorithm "verifies" here but needs `volatile` in
  Java.

## Hands-on

| Path | What it is |
|---|---|
| `checker.py` | the model checker: `Shared` memory with locks, `check()` (DFS with a visited set), `explain()` (prints a counterexample) |
| `examples.py` | lost update, dining philosophers, Peterson's algorithm, the coordinate pair and a division by zero, each broken and fixed |
| `test_examples.py` | one test per verdict |

A thread is a generator: the code between two `yield`s is one atomic step, and `yield lock("m")` waits for
and acquires `m`.

```bash
pip install -r requirements.txt
python examples.py   # verdicts, counterexamples and the growth table
pytest -q
```

A counterexample lists, for each step, the thread, the source lines it ran and the memory afterwards:

```
assertion violation after 7 states: final condition does not hold
    1. T0:unsafe_increment  t = s["x"]
                           -> x=0
    2. T1:unsafe_increment  t = s["x"]
                           -> x=0
    3. T0:unsafe_increment  s["x"] = t + 1
                           -> x=1
    4. T1:unsafe_increment  s["x"] = t + 1
                           -> x=1
```

## Check yourself

1. Run Eraser's lockset algorithm by hand on `move_split` and `read_point`. Why does it stay silent, and
   what would a detector need to know to warn about the pair?
2. Remove the `yield` between the two steps of `unsafe_increment`. The checker now verifies the counter.
   Which assumption about the real program did you just make?
3. Replace `visited` with a set that is never filled. Which example stops terminating, and why?
4. Move the `yield` in `read_point` so that `x` and `y` are read in two critical sections. Does `move_atomic`
   still verify?
5. Why does "verified" for three philosophers not prove the ordered protocol correct for a thousand?

## Further reading

- C. Artho, K. Havelund, A. Biere, *High-level Data Races*, Software Testing, Verification and Reliability,
  2003
- W. Visser, K. Havelund, G. Brat, S. Park, F. Lerda, *Model Checking Programs*, Automated Software
  Engineering, 2003 (Java PathFinder)
- S. Savage et al., *Eraser: A Dynamic Data Race Detector for Multithreaded Programs*, ACM TOCS, 1997
- G. L. Peterson, *Myths About the Mutual Exclusion Problem*, Information Processing Letters, 1981
- E. M. Clarke, O. Grumberg, D. Peled, *Model Checking*, MIT Press, 1999
