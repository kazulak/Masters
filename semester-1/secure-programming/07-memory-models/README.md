# Memory models

> Part of [Safety-Oriented Programming](../) · litmus tests that make weak memory visible on real hardware, and the rules that make it go away

## Why it matters

A concurrent program is not executed the way it is written. The compiler reorders and caches
memory accesses, and the processor buffers stores and runs loads ahead of them. A memory model is
the contract that says which of these effects a program may observe. Without it, double-checked
locking, a hand-written spin flag or a lock-free queue can work on your laptop and fail on a
server, or after the next JIT upgrade. Java (2005, the paper below), C++11, C11 and Rust all give
the same core promise: synchronize correctly and the program behaves as if sequentially consistent.

## Core ideas

**Sequential consistency (SC)**, Lamport 1979: the result is as if all operations of all threads
ran in one total order that respects each thread's program order. It is the model everybody
imagines, and no mainstream language or processor provides it for plain accesses.

**What hardware gives you.** x86 is *TSO* (total store order): each core has a FIFO store buffer, so
a store may become visible to other cores after a later load of the same core. Only store→load
order is relaxed. ARM and POWER relax much more: two stores, or two loads, to different addresses
can also be reordered. On top of that, the compiler reorders independent accesses, keeps values in
registers and hoists loads out of loops, on every processor.

Two litmus tests capture the difference (initially everything is 0):

| Test | Thread 1 | Thread 2 | Non-SC outcome | x86 | ARM | Forbidden in Java by | Forbidden in Rust/C++ by |
|---|---|---|---|---|---|---|---|
| SB (store buffering) | `x = 1; r1 = y` | `y = 1; r2 = x` | r1 = r2 = 0 | seen | seen | `volatile` x and y | `SeqCst`, or a `SeqCst` fence |
| MP (message passing) | `data = 42; ready = 1` | `r1 = ready; r2 = data` | r1 = 1, r2 = 0 | not seen | seen | `volatile` ready | `Release` store, `Acquire` load |

**Happens-before.** The Java model (and C++/Rust) define a partial order: program order inside a
thread, plus *synchronizes-with* edges between threads (unlock → later lock of the same monitor,
volatile write → a read that sees it, `Thread.start`, `join`), closed transitively. Two accesses
to the same variable, at least one a write, not ordered by happens-before, form a **data race**.

**DRF-SC guarantee.** If every sequentially consistent execution of a program is free of data
races, every execution of it is sequentially consistent. That is the deal: the programmer removes
races with locks, `volatile` or atomics, and the compiler and hardware may optimise everything
else. In C++ and Rust a race on non-atomic data is undefined behaviour (and safe Rust rejects it at
compile time); Java must still say something about racy programs, because it promises type and
memory safety even for buggy code.

**Racy programs in Java.** Happens-before consistency alone (a read may see the last write before
it in happens-before, or any racing write) is too weak: it allows values "out of thin air", where
two racing reads justify each other's writes. The paper adds a causality requirement, checked by
committing actions step by step, that forbids such self-justification while still allowing the
reorderings real compilers perform. It also gives `final` fields special semantics: a thread that
sees a reference to an object after its constructor finished sees the final fields' values, even
through a race. That makes immutable objects safe to share without synchronization.

**Release/acquire is not SC.** In SB, a release store followed by an acquire load in the same
thread may still be reordered: release orders what comes *before* the store, acquire orders what
comes *after* the load, and nothing prevents a later load from passing an earlier store. That
store→load gap is exactly the one TSO's store buffer opens, and closing it needs a full fence
(`mfence` or a `lock`-prefixed instruction on x86), which `SeqCst` and Java `volatile` stores emit.

**Double-checked locking** is the classic victim. The fast path reads `instance` without the lock:

```java
if (instance == null)                      // racy read, no happens-before to the constructor
    synchronized (C.class) { if (instance == null) instance = new Helper(); }
return instance;                           // may point to an object whose fields still read 0
```

The writes inside `new Helper()` and the write of the reference are independent, so the compiler
or an ARM core may make the reference visible first: *unsafe publication*. Since Java 5 the fix is
a `volatile` reference (its write publishes everything before it), or the holder idiom, which lets
the JVM's synchronized class initialization do the work. On x86 the broken version almost never
fails, because stores leave the core in order; that is why it survived in production code for years.

## Hands-on

| Path | What it is |
|---|---|
| `java/Harness.java` | jcstress-style runner: two actors sweep a batch of fresh objects, released by a spin barrier |
| `java/StoreBuffering.java` | SB with plain and with volatile fields |
| `java/MessagePassing.java` | MP with a plain and with a volatile flag |
| `java/Hoisting.java` | a spin loop on a stop flag; plain flags let the JIT hoist the read, the demo times out instead of hanging |
| `java/DoubleCheckedLocking.java` | broken DCL, DCL with `volatile`, the holder idiom, and the publication race in isolation: plain, volatile and `final`-field |
| `java/Main.java` | runs every test and prints outcome counts |
| `java/Check.java` | asserts only guaranteed facts: correct variants never show the forbidden outcome |

Plain `javac`, Java 17 or newer, from this folder:

```bash
javac -d build java/*.java
java -cp build Main     # demo, about 5 s
java -cp build Check    # tests, exits 1 on failure
```

One run of `Main` on one machine (AMD Ryzen 7 8840HS, x86-64, Java 24, 2,048,000 samples per
test), abridged:

```
SB, plain fields:
    r1=0 r2=0 (non-SC)          146,036
SB, volatile fields:
    r1=0 r2=0 (non-SC)                0
MP, plain fields:
    ready=1 data=0 (broken)           0
Publication, plain reference:
    value=0 (broken)                  0
Visibility, plain flag:    worker did NOT stop within 2000 ms (the JIT hoisted the read)
```

The zeros for plain MP and plain publication are x86 keeping stores in order, not a guarantee: on
an ARM machine expect non-zero counts. The tests never assert that a weak variant fails, because the
model allows a bad outcome without requiring it.

### The same tests in Rust

| Path | What it is |
|---|---|
| `rust/src/lib.rs` | the same runner over atomics; SB and MP parameterised by `Ordering`, with tests |
| `rust/src/main.rs` | SB with `Relaxed`, `Release`/`Acquire`, `SeqCst` and a `SeqCst` fence; MP with `Relaxed` and `Release`/`Acquire` |

Safe Rust has no plain racy accesses, so the visibility and DCL bugs cannot even be written
without `unsafe` (and would be undefined behaviour); lazy initialization is `std::sync::OnceLock`.
What remains is the choice of `Ordering`, and SB shows that `Release`/`Acquire` is not enough.

```bash
cd rust
cargo run --release     # demo
cargo test --release    # tests
```

In one run on the same machine (Rust 1.92 in Docker), SB gave r1 = r2 = 0 about 160,000 times with
`Relaxed` and 300,000 times with `Release`/`Acquire`, and 0 times with `SeqCst` or the fence.

## Check yourself

1. Why can the SB outcome r1 = r2 = 0 appear on x86 while the MP outcome r1 = 1, r2 = 0 does not?
   Which of the two can a compiler produce on its own?
2. Make only `x` volatile in `StoreBuffering.Volatile`. Is 0/0 forbidden now? Argue from
   happens-before, then run it.
3. Run the visibility demo with `java -Xint -cp build Main`. Why does the plain-flag worker stop?
   Is the program correct now?
4. In `DoubleCheckedLocking.Fixed`, why is `instance` copied into the local `h`? Would the code be
   wrong without it, or only slower?
5. In the Rust SB test, put the `SeqCst` fence in only one of the two threads. Which outcome comes
   back, and why does a fence have to be paired?
6. Is a program whose every shared variable is `volatile` free of all concurrency bugs? Give a
   counter-example.

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Builds on [AROZ 03 Data-centric consistency (DSM)](../../distributed-algorithms/): sequential consistency is the model that memory models relax
- Shared with [NPR 02 Java concurrency](../../distributed-processing-tools/02-java-concurrency/): java.util.concurrent rests on the Java memory model's happens-before

<!-- connections:end -->

## Further reading

- J. Manson, W. Pugh, S. V. Adve, *The Java Memory Model*, POPL 2005
- L. Lamport, *How to Make a Multiprocessor Computer That Correctly Executes Multiprocess Programs*, IEEE Trans. Computers, 1979
- S. V. Adve, H.-J. Boehm, *Memory Models: A Case for Rethinking Parallel Languages and Hardware*, CACM, 2010
- P. Sewell et al., *x86-TSO: A Rigorous and Usable Programmer's Model for x86 Multiprocessors*, CACM, 2010
- J. Gosling et al., *The Java Language Specification*, chapter 17 (Threads and Locks)
- A. Shipilëv, *Close Encounters of The Java Memory Model Kind* and the jcstress project (OpenJDK)
- M. Batty et al., *Mathematizing C++ Concurrency*, POPL 2011
