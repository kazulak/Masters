# Dynamic data-race detection

> Part of [Safety-Oriented Programming](../) · the Eraser lockset algorithm over recorded traces, compared with happens-before

## Why it matters

A data race is two threads accessing the same variable, at least one writing, with nothing ordering
the accesses. Races are timing-dependent: a test can pass a thousand times and the bug can still
hit production. Dynamic detectors watch one run and report races that run could have had. Eraser
(1997) checks a *locking discipline* instead of the actual order; its descendants live in Valgrind's
Helgrind and in ThreadSanitizer, which combines locksets with happens-before.

## Core ideas

**The basic lockset algorithm.** Assume every shared variable `v` should be protected by some lock.
Eraser keeps a candidate set `C(v)`, initially all locks. On every access by thread `t`:

```
C(v) := C(v) ∩ locks_held(t)
if C(v) = ∅: report a race on v
```

A lock that survives in `C(v)` was held on every access so far. If none survives, no single lock
protects `v`.

**Why the verdict does not depend on the interleaving.** A happens-before detector asks "did these
two accesses happen to be ordered in this run?". A release of `mu` followed by an acquire of `mu`
orders everything before it with everything after it, even accesses that `mu` never protected
(Figure 2 of the paper, `test_lockset_finds_a_race_that_this_interleaving_hides`):

```
T1: y := y+1; lock(mu); v := v+1; unlock(mu)
T2:                                           lock(mu); v := v+1; unlock(mu); y := y+1
```

Happens-before sees `y` as ordered and stays silent; swap the threads and it reports. Eraser sees
that `y` was accessed with no lock held and reports in both orders. The price is that Eraser reports
violations of its discipline, not proven races.

**The state machine (Figure 4).** The basic algorithm flags correct programs:

- *Initialization*: a thread builds an object before anyone else can see it, without locks.
- *Read-only data*: written once, then only read by many threads, without locks.

So each variable goes through states, and `C(v)` is checked only where sharing is real:

```mermaid
stateDiagram-v2
    Virgin --> Exclusive: first access
    Exclusive --> Exclusive: same thread
    Exclusive --> Shared: read by a new thread
    Exclusive --> SharedModified: write by a new thread
    Shared --> SharedModified: any write
    note right of Shared: C(v) refined, no reports
    note right of SharedModified: C(v) refined, races reported
```

`C(v)` starts from the locks held at the first access by the second thread, so locks the
initializer did not take do not count against it. The cost: if the second thread races with
the initializer itself, Eraser misses it.

**Read-write locks.** Several readers can hold a read-write lock in read mode together, so read mode
protects reads but not writes. Eraser therefore keeps two sets per thread:

```
on read:  C(v) := C(v) ∩ locks_held(t)          (any mode)
on write: C(v) := C(v) ∩ write_locks_held(t)    (write mode only)
```

**False positives and false negatives.** Eraser is neither sound nor complete:

| | Example | Test |
|---|---|---|
| False positive | ownership handed over through a queue or a `join`: correct, but no lock is held on both sides | `test_ownership_transfer_is_a_false_positive` |
| False positive | private locking schemes, e.g. synchronization through a flag variable or a custom spin lock | (paper, section 3.2) |
| False negative | a code path that did not run in this execution | — |
| False negative | an atomicity violation: every access is locked, but a read and its write are in separate critical sections | `test_atomicity_violation_is_a_false_negative` |
| False negative | the second thread races with the initializer while the variable is still Exclusive | — |

The paper's tool lets the programmer annotate known-benign cases instead of changing the algorithm.

## Hands-on

| File | What it is |
|---|---|
| `eraser.py` | the lockset detector; `states=` and `rw_locks=` switch the refinements on and off |
| `happens_before.py` | a minimal vector-clock detector, to compare verdicts on the same trace |
| `test_eraser.py` | hand-written traces for each case above, run under both detectors |
| `tracer.py` | `TracedLock`, `TracedRWLock` and `Shared`: drop-in wrappers that record a trace from `threading` code |
| `demo.py` | six small threaded programs, each checked by basic lockset, full Eraser and happens-before |
| `test_tracer.py` | real threads run concurrently 20 times: the Eraser verdict is the same in every run |

A trace is a list of `(thread, op, target)` tuples, with `op` one of `lock`, `rlock` (read mode),
`unlock`, `read`, `write`, and `fork`/`join` (used only by happens-before).

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
python demo.py
```

`demo.py` runs the threads one after another, so happens-before, which sees the order, finds nothing
in any scenario, while Eraser, which checks the discipline, still reports the forgotten lock and the
write under a read lock:

```
scenario                        basic lockset   Eraser          happens-before
disciplined                     -               -               -
forgotten lock                  counter         counter         -
init, then read-only            config          -               -
rw lock, writer in write mode   -               -               -
rw lock, writer in read mode    -               table           -
ownership via queue             job             job             -
```

## Check yourself

1. Why can Eraser report a race from a run in which the two accesses were a second apart, while a
   happens-before detector cannot? What does each answer actually claim?
2. In `test_two_different_locks_empty_the_lockset`, why does the full Eraser need T1's second access
   before it reports, while the basic algorithm reports at T2's first write?
3. Run the initialization trace with `states=False`. Which access empties `C(x)`, and why is that
   report a false positive?
4. A thread writes a variable while holding a read-write lock in read mode. Construct a schedule in
   which this loses an update, and show which line of `eraser.py` catches it.
5. Eraser is silent on `test_atomicity_violation_is_a_false_negative`, yet the program loses
   updates. Is that a bug in Eraser? What property, stronger than race freedom, is missing?
6. Propose a change that removes the queue hand-off report, for example an annotation that resets
   `job` to Exclusive. What false negative could it introduce?

## Further reading

- S. Savage, M. Burrows, G. Nelson, P. Sobalvarro, T. Anderson, *Eraser: A Dynamic Data Race
  Detector for Multithreaded Programs*, ACM TOCS 15(4), 1997
- L. Lamport, *Time, Clocks, and the Ordering of Events in a Distributed System*, CACM, 1978
- K. Serebryany, T. Iskhodzhanov, *ThreadSanitizer: data race detection in practice*, WBIA, 2009
- C. Flanagan, S. N. Freund, *FastTrack: Efficient and Precise Dynamic Race Detection*, PLDI, 2009
