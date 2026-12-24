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

### The same races in C under ThreadSanitizer

The Python detectors read a trace someone recorded. `c/` has the scenarios as C11/pthreads programs
run under ThreadSanitizer (TSan), the detector built into gcc and clang (`-fsanitize=thread`). The
compiler instruments every memory access and every pthread call, so TSan watches the real program,
on real threads, at the cost of a 5x-15x slowdown and 5x-10x memory (LLVM docs). It runs only on
64-bit targets (Linux, macOS, FreeBSD, NetBSD), not with MinGW on Windows.

TSan v1 (Serebryany and Iskhodzhanov, 2009) was a Valgrind tool with a *hybrid* mode: it combined an
Eraser-style lockset with happens-before. TSan v2, the one in today's compilers, is a pure
happens-before detector. It keeps a vector clock per thread and per lock. Each 8 bytes of program
memory have shadow memory with up to 4 cells: the thread, its clock, and whether the access was a write.
An access races with a stored cell if the two conflict and the stored one does not happen before
it. Two accesses can be seconds apart and still race, so the programs need no sleeps and no luck.
Since only 4 cells are kept, an old access can be evicted and its race missed.

| Program | What it does | Basic lockset | Eraser | Happens-before | TSan |
|---|---|---|---|---|---|
| `forgotten_lock` | T1 increments under `m`, T2 without | counter | counter / - | counter | race |
| `disciplined` | both increment under `m` | - | - | - | clean |
| `two_locks` | T1 holds `mu1`, T2 holds `mu2` (Figure 1) | v | - | v | race |
| `rwlock write` | the writer holds the write lock | - | - | - | clean |
| `rwlock read` | the writer holds only a read lock | - | table / - | - | race |
| `queue_handoff` | job handed over through a locked queue | job | job | - | clean |
| `hidden_race` | Figure 2: `y` unlocked, threads ordered by `mu` | y | y | - / y | clean / race |

The first three verdict columns come from `python c/traces.py`, which runs the detectors in `../`
on traces of the C programs with the threads in both orders. "a / b" means T1 first / T2 first. The TSan
column comes from `make test`; `hidden_race` takes the order as an argument (`t1-first`, `t2-first`).

- **TSan agrees with happens-before, not with Eraser.** It stays silent on the queue hand-off,
  which Eraser reports, and it misses `hidden_race` when T1 runs first. That is Figure 2: T1's unlock
  of `mu` orders its `y++` before T2's, so in that run there is nothing to report. To make the order
  repeatable, the program uses a relaxed atomic flag. A relaxed atomic creates no happens-before
  edge, so TSan sees only the synchronization through `mu`. The lockset reports `y` in both orders.
- **Eraser's state machine has its own blind spot.** Each thread touches the variable once, so the
  first thread's accesses happen while the variable is Exclusive. `C(v)` then starts from the
  second thread's locks: `{mu2}` in `two_locks`, `{m}` when the careful thread comes second in
  `forgotten_lock`. In a loop, the first thread would come back and empty `C(v)`.
- **Read-write locks.** `happens_before.py` treats a read-mode lock like a full lock, so the
  reader's unlock orders it before the writer, and the race is hidden. TSan models the lock
  properly: a read unlock is not ordered before another read lock, so it reports the race in
  every run.

```bash
cd c
make test          # gcc or clang; make test CC=clang
python traces.py   # the Python columns of the table
```

`make test` prints one `ok` line per program. `expect.sh` sets `TSAN_OPTIONS=exitcode=66` and
checks both the warning text and the exit code.
On kernels with `vm.mmap_rnd_bits=32` (Ubuntu 24.04, WSL2 6.6), ASLR can place libraries where TSan
expects its shadow memory. gcc 14 then fails with `FATAL: ThreadSanitizer: unexpected memory mapping`
in 10 of 20 runs here. clang 18+ re-executes itself with ASLR off. `expect.sh` runs every program
under `setarch -R` (ASLR off) when the system allows it. Docker's default seccomp profile does not
allow it: run the container with `--security-opt seccomp=unconfined`, or lower the host setting
with `sudo sysctl vm.mmap_rnd_bits=28`, the common workaround on CI runners.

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
7. In `c/rwlock.c`, which rule of `happens_before.py` hides the race that TSan reports? Change it
   so that a read unlock is not ordered before a later read lock.

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Builds on [AROZ 06 Physical and logical clocks](../../distributed-algorithms/06-physical-and-logical-clocks/): Lamport's happens-before and vector clocks, reused to order memory accesses in race detectors such as ThreadSanitizer

<!-- connections:end -->

## Further reading

- S. Savage, M. Burrows, G. Nelson, P. Sobalvarro, T. Anderson, *Eraser: A Dynamic Data Race
  Detector for Multithreaded Programs*, ACM TOCS 15(4), 1997
- L. Lamport, *Time, Clocks, and the Ordering of Events in a Distributed System*, CACM, 1978
- K. Serebryany, T. Iskhodzhanov, *ThreadSanitizer: data race detection in practice*, WBIA, 2009
- C. Flanagan, S. N. Freund, *FastTrack: Efficient and Precise Dynamic Race Detection*, PLDI, 2009
- LLVM, *ThreadSanitizer* (Clang documentation), https://clang.llvm.org/docs/ThreadSanitizer.html, and
  the algorithm description in https://github.com/google/sanitizers/wiki/ThreadSanitizerAlgorithm
