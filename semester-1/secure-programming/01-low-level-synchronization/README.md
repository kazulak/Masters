# Low-level synchronization

> Part of [Safety-Oriented Programming](../) · spinlocks and a barrier on C11 atomics, and what a lost update looks like

## Why it matters

Every lock, condition variable and barrier in a higher-level language ends in a few atomic
instructions and a rule about memory ordering. That layer explains why `counter++` is not safe, why
a correct lock can still be slow, and what a monitor or the GIL does for you.

## Core ideas

- `counter++` is a load, an add and a store. Two threads that interleave between the load and the
  store both write `old + 1`: one update is lost. Atomicity means no other thread can observe or
  write between those steps.
- Hardware gives atomic read-modify-write instructions (exchange, fetch-and-add, compare-and-swap).
  A spinlock is a loop around one of them.
- Atomicity is not enough: the compiler and the CPU reorder ordinary memory accesses. Acquiring a
  lock must be an **acquire** operation (later accesses stay after it) and releasing it a
  **release** (earlier accesses stay before it). The release by one owner *synchronizes with* the
  acquire by the next, so the critical sections are ordered by happens-before
  ([07 Memory models](../07-memory-models/)).
- Locks differ in where waiters spin:

| Lock | Waiters spin on | Cost |
|---|---|---|
| test-and-set (TAS) | an exchange on the lock word | every attempt is a write: the cache line ping-pongs between cores |
| test-and-test-and-set (TTAS) | a read of the lock word | spinning hits the local cache; a release still sends everyone to the exchange at once |
| ticket | a read of `serving` | FIFO, no starvation; all waiters share one line, invalidated on every release |
| MCS queue | a flag in their own queue node | each release touches one other line, the successor's; FIFO |

- A **barrier** is conditional synchronization: nobody continues to phase k+1 until all have
  finished phase k. A reusable barrier must tell episodes apart; the **sense-reversing** barrier
  waits for a shared flag to take this episode's value, which alternates.

## Hands-on

### C11 atomics

| Path | What it is |
|---|---|
| `c/locks.h` | TAS, TTAS, ticket and MCS locks on `<stdatomic.h>`, with the memory order of each operation explained |
| `c/barrier.h` | a centralized sense-reversing barrier |
| `c/counter.c` | the shared counter: unsynchronized (`racy`) and under each lock; the barrier phase test; the benchmark |
| `c/Makefile` | `test`, `bench`, `tsan` (ThreadSanitizer) and `tsan-broken` |

```bash
cd c                 # Linux, gcc or clang; C11 and pthreads
make test            # each lock gives exactly 4 x 100000; the racy count is only reported
make tsan            # the same under -fsanitize=thread: correct locks are race-free
make tsan-broken     # TAS with relaxed orders: passes only if TSan reports the data race
make bench           # ns per increment for 1, 2, 4 and 8 threads
```

`make test` fails if a lock loses an update or a thread reads a stale slot after the barrier. The
racy counter is a data race on purpose and never fails the test: on a multicore machine losing
updates is likely, not guaranteed. The threads wait at a start gate; without it each one can finish
its increments before the next starts, and nothing is lost.

A wrong memory order rarely shows up as a wrong count on x86, whose hardware keeps stores in order
(TSO); on ARM the counter store may become visible after a relaxed unlock. ThreadSanitizer checks
the C11 model, not the CPU, so `make tsan-broken` catches it anywhere: the relaxed exchange still
excludes, but nothing orders the counter.

The benchmark has an empty critical section, so it measures the cost of handing the lock over. One
run on one machine (16 logical cores, `gcc:14` in Docker on WSL 2, `make bench`):

```
threads         1        2        4        8
tas           2.1     10.4     19.8     70.9
ttas          2.8     18.9     27.5     78.5
ticket        2.7     35.0     85.8    362.8
mcs           5.6     60.6    107.7    234.1
```

Uncontended, every lock is a few atomics; MCS does the most work. TAS and TTAS are close, and which
one wins changes between runs: with at most 8 threads the extra writes of TAS showed no consistent
cost here. The fair locks look worst, as expected: TAS and TTAS let the releasing thread retake the
lock while the line is still in its cache, so many increments pass without a handover (and other
threads may wait arbitrarily long). Ticket and MCS hand over on every release,
a cache miss each time, and a FIFO lock stalls when its next owner is preempted. MCS pays off where
the shared line is the bottleneck: many cores, several sockets, real work inside the lock.

### Python 3.14: with and without the GIL

| Path | What it is |
|---|---|
| `python/counter.py` | the same counter: `c.value += 1`, the same steps with a function call between load and store, and both under `threading.Lock`; prints which build runs (`sys._is_gil_enabled()`) |
| `python/speedup.py` | a CPU-bound loop on 1 thread and split over 4 |
| `python/test_counter.py` | deterministic tests: the locked counter is exact; `+=` compiles to a separate load and store; a forced interleaving loses an update, and the lock prevents it |

```bash
cd python
pip install -r requirements.txt     # pytest
python -m pytest -q                 # passes on both builds
python counter.py                   # standard build
python3.14t counter.py              # free-threaded build (PEP 703; supported since PEP 779)
python speedup.py; python3.14t speedup.py
```

On the standard build a thread holds the global interpreter lock (GIL) while it runs bytecode.
Another thread asks for it after the switch interval (5 ms), and the holder gives it up only where
the interpreter checks for such requests, at function entry and loop back-edges, never between
two arbitrary instructions. `c.value += 1` is `LOAD_ATTR`, `BINARY_OP`, `STORE_ATTR` with no check
in between, so in practice no update is lost. It is still not atomic: put a call between the load
and the store (`with_call`, or a property, or an `__iadd__` written in Python) and the switch lands
inside the gap, and the thread later stores a value that is a whole switch interval old. The free-threaded build has
no GIL; objects lock internally so the interpreter stays consistent, but a statement made of
several steps is not one step, and `+=` loses updates readily. `threading.Lock` fixes all variants
on both builds. The tests stay deterministic: the lost update is forced with events, and the locked
counter runs with a 10 µs switch interval, so that removing the lock fails the test on the GIL
build too.

One run each on one machine (Windows 11, 16 logical cores; `python counter.py` and
`python speedup.py` with python.org 3.14.0, and with the free-threaded 3.14.11 from the
`python-freethreaded` package that python.org publishes on NuGet), 4 threads x 200000:

| Build | `plain` lost | `with_call` lost | `locked` lost | CPU loop, 1 thread / 4 threads |
|---|---|---|---|---|
| GIL | 0 | 94587 | 0 | 0.58 s / 0.58 s (1.0x) |
| free-threaded | 482395 | 492314 | 0 | 0.95 s / 0.26 s (3.7x) |

The single-threaded loop is slower on the free-threaded build: what replaces the GIL (per-object
locks, a different reference counting scheme) costs something on every operation.

### What each layer hides

In C the atomics, the memory orders and the place where waiters spin are all yours, and a mistake
in any of them is a silent bug that only a tool such as TSan reliably finds. A monitor in Java or
C# ([02 Monitors and read-write locks](../02-monitors-and-read-write-locks/)) hides all three:
`synchronized` or `lock` gives mutual exclusion with acquire/release semantics and a waiting queue
in the runtime, so what is left to get right is the invariant and the wake-up condition. Python
with the GIL hides even the need for a lock most of the time, which is the trap: the code that
seemed correct starts losing updates on the free-threaded build, or after a refactoring adds a
call in the middle. In every language the lost update is the same load-add-store interleaving.

## Check yourself

1. The barrier test alternates between two rows of slots. Use one row only and find the
   interleaving that makes the test fail, even with a correct barrier.
2. Replace `!*local_sense` in `barrier_wait` with a constant `true`. What goes wrong on the second
   episode?
3. In `mcs_release`, why can the CAS fail even though `me->next` was `NULL` a moment earlier, and
   why must the thread then wait instead of returning?
4. Run the threads for a fixed time instead of a fixed number of increments and print how many
   acquisitions each one got, for TAS and for ticket. Which lock is fair, and what does it cost?
5. Add exponential backoff to `ttas_acquire` (spin a random number of `cpu_relax` up to a limit
   that doubles after each failed exchange). How does the 8-thread column change?
6. Why does `plain` in `python/counter.py` lose nothing on the GIL build while `with_call` does?
   Turn `value` into a `property` and predict the result before running it.
7. The free-threaded build keeps a `dict` or `list` consistent under concurrent use. Why does that
   not make `c.value += 1` safe?

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Shared with [AROZ 07 Distributed mutual exclusion](../../distributed-algorithms/07-distributed-mutual-exclusion/): mutual exclusion with tickets: Lamport's bakery and the ticket lock in shared memory, Ricart-Agrawala's timestamps over messages
- Shared with [NPR 01 POSIX threads and monitors](../../distributed-processing-tools/01-posix-threads-and-monitors/): pthread mutexes and barriers, and the atomic instructions and spinning underneath them

<!-- connections:end -->

## Further reading

- J. M. Mellor-Crummey, M. L. Scott, *Algorithms for Scalable Synchronization on Shared-Memory
  Multiprocessors*, ACM TOCS 9(1), 1991
- T. E. Anderson, *The Performance of Spin Lock Alternatives for Shared-Memory Multiprocessors*,
  IEEE TPDS 1(1), 1990
- M. Herlihy, N. Shavit, *The Art of Multiprocessor Programming*, chapters 7 (spin locks) and 17
  (barriers)
- H.-J. Boehm, S. V. Adve, *Foundations of the C++ Concurrency Memory Model*, PLDI 2008
- [PEP 703: Making the Global Interpreter Lock Optional in CPython](https://peps.python.org/pep-0703/)
  and [PEP 779: Criteria for supported status for free-threaded Python](https://peps.python.org/pep-0779/)
- [cppreference: `memory_order`](https://en.cppreference.com/w/c/atomic/memory_order)
