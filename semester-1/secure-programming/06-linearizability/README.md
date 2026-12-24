# Linearizability

> Part of [Safety-Oriented Programming](../) · lock-free stack, queue and list-based set in Java, their linearization points, and a checker that decides whether a recorded history is linearizable

## Why it matters

A concurrent object is correct if every concurrent execution looks as if each operation took
effect instantly, at some moment between its call and its return. That is linearizability
(Herlihy and Wing, 1990). It is the contract behind `java.util.concurrent`, behind
"strongly consistent" key-value stores, and the property you must argue for whenever you replace
a lock with compare-and-set (CAS). The labs' non-blocking structures are the standard examples.

## Core ideas

- **History.** An execution as seen from outside: each operation's invocation and response,
  with times. Operation A *precedes* B if A responded before B was invoked; otherwise they are
  concurrent. A history is **linearizable** if the operations can be put in one sequence that
  (1) respects every precedes relation and (2) is a legal run of the sequential specification.
  Concurrent operations may be ordered either way; that freedom is the whole definition.

  Two alternative timings of the same two results:

  ```
  T0  |--enq(1)--|
  T1                  |--deq() -> empty--|     not linearizable: enq(1) precedes deq
  T1         |--deq() -> empty--|              linearizable: deq may go first
  ```

- **Linearization point.** For each operation, name one atomic step at which it takes effect.
  If every operation has such a point inside its call-return interval and the results agree with
  the sequential specification in the order of those points, the object is linearizable. With a
  lock, the point is anywhere inside the critical section. Without one, it is usually a
  successful CAS, and sometimes a read (a `pop` that finds the stack empty).
- **Treiber stack.** `push` reads `head`, points the new node at it, and CASes `head` from the old
  value to the new node. If the CAS fails, some other operation succeeded in between, so the
  system as a whole made progress: the stack is **lock-free**.
- **Michael–Scott queue.** A linked list with a dummy node, `head` and `tail`. Enqueue is two
  CASes: link the node after the last one (the linearization point), then swing `tail`. Between
  the two, `tail` lags; any thread that notices finishes the other thread's work (**helping**),
  so no thread ever waits for a stalled one.
- **Harris list-based set.** A sorted linked list; `add` CASes the new node in after its
  predecessor. A naive `remove` unlinks the victim with one CAS on the predecessor, but a
  concurrent `add` may at that moment CAS a new node onto the victim's `next`, and the new node
  disappears with the victim (`NaiveListSet`). Harris splits removal in two: first **mark** the
  victim's own `next` pointer (logical deletion, the linearization point), then unlink it
  (physical deletion), done by the remover or by any traversal that meets the marked node. A
  marked pointer fails every CAS, so nothing can be inserted after a dying node. Java's
  `AtomicMarkableReference` packs the reference and the mark into one CAS-able value.
  `contains` only reads, never retries, and is wait-free.
- **Broken variant.** `RacyStack` replaces the CAS with a read and a write. `volatile` makes each
  access atomic but not the pair; two pushes read the same head and one is lost.
- **Locality.** A history is linearizable iff its restriction to each object is linearizable.
  So you can verify a queue and a stack separately and compose them freely. Sequential
  consistency lacks this property.
- **Composition is not free.** Locality is about separate objects. Two linearizable operations
  on the *same* object called one after another are not one atomic operation: `BrokenQueue`
  implements `dequeue` as `peek` followed by `poll` on a correct queue, and two threads return
  the same element.
- **Progress.** *Blocking*: a stalled thread (preempted holding a lock) can stop all others.
  *Lock-free*: some thread always completes in a finite number of steps; one thread can starve
  if it keeps losing CAS races. *Wait-free*: every thread completes in a bounded number of its
  own steps. Treiber and Michael–Scott are lock-free, not wait-free. Linearizability is a
  safety property; these are liveness properties, and the two are independent.
- **Checking.** Wing and Gong's algorithm searches for a linearization: pick any remaining
  operation that no other remaining operation precedes, apply it to the sequential
  specification, compare the result with the recorded one, recurse, backtrack on mismatch.
  The search is exponential in the worst case (the problem is NP-complete), so it caches
  (linearized set, state) pairs already explored (Lowe's refinement) and is used on short
  histories. Testing this way finds bugs; it cannot prove their absence.

### ABA

CAS compares references, not histories. In C, thread 1 reads `head = A` with `A.next = B`, and
is preempted. Thread 2 pops A, pops B, frees B, and pushes A again (the allocator reused the
address). Thread 1's `CAS(head, A, B)` succeeds, because `head` is A again, and installs the freed
node B as the head. C implementations fix this with a **tagged pointer** (a version counter CASed
together with the pointer, e.g. a double-width CAS) or with **hazard pointers** / epoch-based
reclamation (a node is not freed while any thread may still hold a reference to it).

In Java the garbage collector closes the classic case: while thread 1 holds a reference to A, A
cannot be reclaimed and its address cannot be reused for a new node. Every `push` allocates a
fresh `Node`, so a reference equal to the one read earlier really is the same, unchanged node
(`next` is never modified after publication). ABA can still happen in Java if you reuse nodes
yourself (a free-list or object pool), or if you CAS on values rather than fresh objects; the
remedy is then `AtomicStampedReference`, Java's tagged pointer.

## Hands-on

| File | What it is |
|---|---|
| `TreiberStack.java` | lock-free stack, linearization points in comments |
| `MichaelScottQueue.java` | lock-free queue with helping, linearization points in comments |
| `LockedStack.java`, `LockedQueue.java` | `synchronized` baselines |
| `RacyStack.java` | broken stack: read-then-write instead of CAS |
| `StressTest.java` | 4 threads, 200 000 put/take pairs each: no value lost or duplicated, FIFO per producer for queues |
| `Throughput.java` | ops per microsecond, lock-based vs lock-free, 1 to N threads |
| `History.java` | per-thread recording of operations with invocation and response times |
| `SequentialSpec.java` | sequential specifications of a FIFO queue and of a set |
| `LinearizabilityChecker.java` | Wing and Gong backtracking search with a cache of explored states |
| `BrokenQueue.java` | correct queue, broken `dequeue`: `peek` then `poll` |
| `HarrisListSet.java` | lock-free sorted set with logical deletion via `AtomicMarkableReference` |
| `NaiveListSet.java` | broken set: unlink with one CAS, no mark, loses concurrent inserts |
| `ListSetTest.java` | single-writer-per-key stress test with known answers, and 1000 checked histories of `HarrisListSet` |
| `CheckerTest.java` | known-answer histories, 2000 recorded histories per queue, one counterexample from `BrokenQueue` |

Requires a JDK (17 or newer). From this folder:

```bash
javac -d build *.java
java -ea -cp build StressTest
java -ea -cp build CheckerTest
java -ea -cp build ListSetTest
java -cp build Throughput
```

`StressTest` exits with status 1 if a correct structure fails; the broken stack typically loses
and duplicates tens of thousands of values. One run on a 16-thread laptop (Ryzen 7 8840HS,
JDK 24), `java -cp build Throughput`:

```
ops/us, threads:         1       2       4       8      16
LockedStack           78.2    29.7    30.3    27.6    36.2
TreiberStack          77.4    53.5    24.2    15.9    10.7
LockedQueue           59.1    40.1    37.4    23.9    26.5
MichaelScottQueue     37.6    27.6    21.0    11.6     9.6
```

Lock-free is not automatically faster. Every thread hammers one `head` (or `tail`) cache line;
under heavy contention most CASes fail and are retried, while the JVM's monitor makes losing
threads back off and spin or park. What lock-freedom buys is **progress**: a thread descheduled
in the middle of an operation cannot stop the others, whereas a thread descheduled while holding
the lock stops everyone.

`CheckerTest` prints the first non-linearizable history it records from `BrokenQueue`. One run:

```
BrokenQueue: a non-linearizable history (times in microseconds):
  T2  [     0.0,    583.9]  enq(20)
  T0  [    18.1,    487.6]  enq(0)
  T1  [    27.4,    654.3]  enq(10)
  T0  [   492.1,    893.8]  deq() -> 0
  T2  [   585.5,    818.4]  deq() -> 0
  T1  [   655.1,   1228.0]  deq() -> 0
```

Three dequeues return 0, enqueued once. No order of these six operations is a legal queue run,
whatever their times. The timestamps matter in subtler counterexamples such as the
`enq(1) returns, then deq() -> empty` case in the test.

The numbers are not a rigorous benchmark: one measured run per point, no statistics, no control
of JIT tiers, garbage collection, CPU frequency scaling or thread placement, and a workload
(every thread on the same instance, no work between operations) that maximises contention. For
real measurements use JMH with forks, warm-up iterations and several workloads.

## Check yourself

1. In `TreiberStack.pop`, why is the linearization point of an empty pop the read of `head`
   and not the `return null`?
2. `MichaelScottQueue.dequeue` reads the value *before* the CAS on `head`, as the paper does.
   Why is that order necessary in C, and why would the opposite order be harmless in Java?
3. Replace `head.compareAndSet(h, node)` in `TreiberStack.push` with `head.set(node)` and run
   `StressTest`. Which check fails, and why?
4. A history contains `T0: enq(1)`, `T0: enq(2)`, and a `T1: deq() -> 2` that overlaps both.
   Is it linearizable? Check your answer by adding it to `CheckerTest`.
5. Write a `SequentialSpec` for a stack and check recorded histories of `TreiberStack` and
   `RacyStack`.
6. In `NaiveListSet`, write the interleaving of `remove(10)` and `add(15)` on the list
   5 -> 10 -> 20 that loses 15. Which CAS in `HarrisListSet` fails in the same interleaving?
7. Make `TreiberStack` reuse popped nodes from a free list. Construct the interleaving in which
   ABA corrupts the stack, then fix it with `AtomicStampedReference`.

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Builds on [AROZ 03 Data-centric consistency (DSM)](../../distributed-algorithms/): atomic consistency, stated for objects, is linearizability

<!-- connections:end -->

## Further reading

- M. Herlihy, J. Wing, *Linearizability: A Correctness Condition for Concurrent Objects*, ACM TOPLAS, 1990
- J. M. Wing, C. Gong, *Testing and Verifying Concurrent Objects*, JPDC, 1993
- G. Lowe, *Testing for Linearizability*, Concurrency and Computation: Practice and Experience, 2017
- R. K. Treiber, *Systems Programming: Coping With Parallelism*, IBM Research Report RJ 5118, 1986
- M. M. Michael, M. L. Scott, *Simple, Fast, and Practical Non-Blocking and Blocking Concurrent Queue Algorithms*, PODC 1996, and *Nonblocking Algorithms and Preemption-Safe Locking on Multiprogrammed Shared Memory Multiprocessors*, JPDC 1998
- T. L. Harris, *A Pragmatic Implementation of Non-Blocking Linked-Lists*, DISC 2001
- M. M. Michael, *High Performance Dynamic Lock-Free Hash Tables and List-Based Sets*, SPAA 2002
- M. M. Michael, *Hazard Pointers: Safe Memory Reclamation for Lock-Free Objects*, IEEE TPDS, 2004
- M. Herlihy, N. Shavit, *The Art of Multiprocessor Programming*, chapters 3, 9, 10 and 11
