# Transactional memory

> Part of [Safety-Oriented Programming](../) · a small STM in Java after Harris and Fraser: ownership records, transaction descriptors, atomic commit

## Why it matters

With locks, the programmer decides which lock protects which data and in which order locks are
taken, and every mistake is a race or a deadlock. Transactional memory lets the programmer say
only *what* must be atomic, `atomic { ... }`, and leaves *how* to a runtime. The ideas are the same
as in database concurrency control (optimistic execution, validation, commit), applied to single
memory words. Haskell's `Control.Concurrent.STM`, Clojure refs and hardware TM (Intel TSX) are
real implementations.

## Core ideas

- **Optimistic execution.** A transaction does not touch shared memory while it runs. Every read
  and write goes to its **transaction descriptor**: a read log (which version of each location it
  saw) and a write log (the tentative new values).
- **Ownership records (orecs).** Every location hashes to an orec. An orec holds either a
  **version number** or a pointer to the descriptor of the transaction that owns it right now.
  Versions only grow, so seeing the same version twice means nobody committed in between.
- **Commit** in four steps:

```mermaid
sequenceDiagram
    participant T as Transaction T
    participant O as Orecs
    participant M as Memory
    T->>O: 1. acquire orecs of the write set (CAS version -> T)
    Note over T,O: linearization point: all written orecs held
    T->>O: 2. validate read set (each orec still at the version T saw)
    T->>M: 3. write back new values
    T->>O: 4. release orecs with version + 1
```

  If an orec is owned by someone else, or a read version has changed, T releases what it holds,
  throws away its logs and runs the body again. Atomicity comes from the combination: while T owns
  its written orecs nobody else can commit to them, and validation proves that nothing T read has
  changed since it was read, so the whole transaction can be placed at the instant the last orec was
  acquired.
- **Zombies.** A running transaction may read a mix of old and new values and compute nonsense
  until commit catches it. Harris and Fraser accept this; the code here only makes sure such a
  transaction cannot throw an exception to the caller (`atomic` rethrows only if the reads are
  still valid). Later STMs (TL2, GHC with periodic validation) give stronger guarantees.
- **The cost of aborts.** Every abort throws away the work done so far. With few, hot locations
  (the tests use 4 bank accounts and 8 threads) most attempts abort: the count is printed. A
  transaction must also be safe to re-execute, so no I/O inside `atomic`.

Simplifications compared to the paper: one fixed table of 1024 orecs indexed by a variable id; a
reader that finds an orec owned spins until the owner releases it, where the paper's
implementation can help or steal from the owner to stay non-blocking; flat nesting (an inner
`atomic` joins the outer one).

### Conditional critical regions and `retry`

A conditional critical region, `atomic (count < capacity) { ... }`, runs its body atomically once
the guard holds. In an STM the guard is just the first part of the transaction: if it is false the
transaction calls `retry`, which aborts it and blocks the thread until something it read may have
changed, then runs it again. `BoundedBuffer.java` is a complete bounded buffer with no condition
variables and no `notify`: the guards are `count < capacity` and `count > 0`.

The paper (and GHC) put the waiting thread to sleep on the orecs it read and wake it only when one
of them is released with a new version. `Stm.java` takes a shortcut: every commit wakes every
waiter, and a waiter re-executes and may wait again. That is correct (no lost wake-up, see the
comment on `afterCommit`) but costs useless re-executions when many threads wait.

### Why transactions compose and locks do not

`BoundedBuffer` hides its state behind `put` and `take`. Moving an item from buffer `a` to buffer `b`
atomically with locks needs both locks, taken in a global order, so the buffer's lock must leak
into its interface, and a `take` that has to wait for `b` to have space must also give `a` back.
With transactions the caller writes `atomic { b.put(a.take()); }`: the inner `atomic` calls join
the outer transaction, and if `b` is full the `retry` in `put` undoes the `take` too. The
`composed take+put` test checks that `a` still holds its item while the move is blocked.

### The broken variant

`new Stm(false)` skips step 2. Two transfers that both read balance `a = 100` and both write
`a - x` each acquire the orec in turn and both commit: one update is lost, and the bank's total
drifts. The test runs the same transfers on both variants: the correct one keeps the total, the
broken one loses it (in practice in the first round, even pinned to one core).

## Hands-on

| Path | What it is |
|---|---|
| `java/TVar.java` | transactional variable and its orec index |
| `java/Stm.java` | `atomic`, the descriptor, the four-step commit, the broken switch |
| `java/BoundedBuffer.java` | bounded buffer from two conditional critical regions |
| `java/StmTests.java` | transfers keep the total, auditor snapshots, CCR buffer, composed move, broken commit detected |
| `java/Bench.java` | throughput of transfers: STM against one coarse lock |
| `haskell/Main.hs` | the same transfers and buffer with GHC's `Control.Concurrent.STM`, plus `orElse` |

Java 21 or later, no build tool. From this folder:

```bash
javac -d java/build java/*.java
java -cp java/build StmTests
```

Sample output (one run, 16 hardware threads):

```text
PASS transfers keep the total: total=4000, aborts=287864
PASS snapshots see a constant total: 14239 snapshots, 0 inconsistent
PASS CCR bounded buffer: consumed sum=37507500, expected=37507500, aborts=23659
PASS composed take+put: a kept 1 item while blocked, b delivered 1 then 2
PASS broken commit is detected: round 1: total=-389496 instead of 4000
ALL PASSED
```

### STM against a coarse lock

`java -cp java/build Bench` runs random transfers with one `synchronized` bank and with the STM,
on 4 accounts (every transfer conflicts with most others) and on 1024 accounts (conflicts are
rare). One run on one machine (16 hardware threads, Java 24):

```text
accounts  threads     lock ops/ms     stm ops/ms   stm aborts
4         1                  4841           1007            0
4         2                 16264           1364       133480
4         4                 13151           1036      1664997
4         8                 14088            667     11442821
1024      1                 32815           1417            0
1024      2                 18891           2169          441
1024      4                 12516           4114         2520
1024      8                 11811           6714        11834
```

What this run shows, and no more: this STM is much slower per transfer than a lock (it boxes
integers and keeps hash maps per transaction). With 4 hot accounts its aborts grow faster than its
commits and throughput falls. With 1024 accounts aborts stay rare and its throughput grows with
threads, while the single lock gets slower as threads contend for it.

### The same in Haskell: what language support adds

`haskell/Main.hs` repeats the transfers, the bounded buffer and the composed move with GHC's STM.
The algorithms are the same; the difference is what the compiler enforces:

- A `TVar` can only be read or written in the `STM` monad, and `atomically :: STM a -> IO a` is the
  only way to run one. Touching shared state outside a transaction is a type error, not a
  convention (in Java, `TVar.get` checks at run time).
- `IO` cannot appear inside `STM`, so a transaction can always be re-executed safely after an
  abort. The Java version can only ask the programmer not to print or write files in `atomic`.
- `retry` sleeps on exactly the `TVar`s the transaction read, without the wake-everyone shortcut.
- `orElse` composes alternatives: ``take' a `orElse` take' b`` takes from whichever buffer has an
  item, and blocks only if both are empty. `takeEither` is one line and needs no change to `take'`.

GHC 9.x; the `stm` package ships with GHC. From this folder:

```bash
mkdir -p haskell/build
ghc -O2 -threaded -outputdir haskell/build -o haskell/build/stm-demo haskell/Main.hs
haskell/build/stm-demo +RTS -N4
```

```text
PASS transfers keep the total: total=4000
PASS CCR bounded buffer: consumed sum=37507500, expected=37507500
PASS composed move and orElse: a kept 1, b delivered 1 then 2
ALL PASSED
```

## Check yourself

1. Why must commit acquire the written orecs *before* validating the read set? Swap steps 1 and 2
   and describe an interleaving of two transfers that loses money.
2. A transaction only reads. Does it need to acquire any orec? What does its commit do?
3. Set `OREC_COUNT` to 1 and rerun the tests. Is the result still correct? What happens to the
   number of aborts, and why?
4. In `BoundedBuffer.take`, why is it safe for the guard and the body to read `count` separately?
5. In `Main.hs`, try to call `putStrLn` inside `transfer`. What does the compiler say, and which
   Java bug does that rule out?
6. Write a transaction that loops `while (x.get() != y.get())` where every committed state has
   `x == y`. Why can it hang here, and what would fix it?

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Feeds into [RBD 05 Distributed concurrency control](../../../semester-2/distributed-databases/): serializable transactions, first over memory, then across sites
- Shared with [NPR 10 Concurrency in Ada](../../distributed-processing-tools/10-ada-concurrency/): Ada protected objects with barriers are conditional critical regions

<!-- connections:end -->

## Further reading

- T. Harris, K. Fraser, *Language Support for Lightweight Transactions*, OOPSLA 2003
- T. Harris, S. Marlow, S. Peyton Jones, M. Herlihy, *Composable Memory Transactions*, PPoPP 2005
- P. Brinch Hansen, *Structured Multiprogramming*, CACM 1972 (conditional critical regions)
- M. Herlihy, J. E. B. Moss, *Transactional Memory: Architectural Support for Lock-Free Data
  Structures*, ISCA 1993
- D. Dice, O. Shalev, N. Shavit, *Transactional Locking II*, DISC 2006
