# Fork-join parallelism

> Part of [Safety-Oriented Programming](../) · Fibonacci as the "hello world" of Cilk, and how to measure parallel work

## Why it matters

Fork-join is the model behind Cilk, Java's `ForkJoinPool`, Rust's Rayon and .NET's TPL. Its theory
(work, span, greedy scheduling) answers a practical question: how much faster can this program get
with more cores, at best?

## Core ideas

- `spawn` forks a call that may run in parallel; `sync` waits for all calls spawned so far. The
  canonical example is `fib(n) = spawn fib(n-1); fib(n-2); sync`.
- The execution is a **DAG** of strands. **Work** T₁ is the total number of nodes; **span** T∞ is the
  longest path.
- Parallelism is T₁ / T∞; no scheduler can do better than T_P ≥ max(T₁/P, T∞).
- A **greedy scheduler** achieves T_P ≤ T₁/P + T∞; **work stealing** gets close to that in practice.
- Recursive `fib` is exponential work with linear span: hugely parallel, and still the worst way to
  compute Fibonacci. The notebook's sequential algorithms are the baseline any parallel version
  has to beat.

## Hands-on

| Path | What it is |
|---|---|
| `fibonacci.ipynb` | memoization, tabulation, iterative, matrix exponentiation and closed form, benchmarked and plotted |
| `java/Frame.java` | a Cilkview-style meter: a serial run records work T₁ and span T∞ per frame |
| `java/Instrumented.java` | spawn/sync `fib` and array sum under the meter, with and without a serial cutoff |
| `java/ForkJoinBench.java` | the same `fib` on `ForkJoinPool(P)` for P = 1..cores against the bounds, and one platform thread per spawn |
| `java/Check.java` | parallel results equal serial ones; measured work, span and spawns equal the closed forms |
| `go/fib.go` | the same `fib` with one goroutine per spawn and `sync.WaitGroup`, plus the work and span formulas |
| `go/main.go` | times it for `GOMAXPROCS` = 1..NumCPU against the same bounds |
| `go/fib_test.go` | results equal serial ones for several `GOMAXPROCS` and cutoffs; the formulas equal the recurrences |

```bash
pip install numpy matplotlib jupyter
jupyter lab fibonacci.ipynb

javac -d build java/*.java          # JDK 21 or later
java -cp build Check
java -cp build Instrumented         # work, span, parallelism and spawns for several cutoffs
java -cp build ForkJoinBench 32 0   # n, cutoff
java -cp build ForkJoinBench 32 15

cd go                               # Go 1.25 or later
go test -race ./...
go run . 32 15                      # n, cutoff
go run . 27 0
```

The meter counts one unit per call (one per element in a summed leaf). A cutoff does not change that
work, it moves the bottom of the tree onto the critical path: span grows, parallelism falls, and the
number of spawns falls exponentially. Parallelism in the thousands is still far more than 16 cores
need, so the cutoff costs nothing and removes almost all spawn overhead.

`ForkJoinBench` converts T₁ and T∞ to milliseconds with the per-unit time of the serial code, and
prints the lower bound max(T₁/P, T∞) and the greedy bound T₁/P + T∞ next to the measured time. One run
on one machine (16 logical cores, JDK 24) gave, for `fib(32)`:

- cutoff 0 (3.5 million spawns): `ForkJoinPool(1)` took 170 ms against an 18 ms serial run, and 16
  workers only reached 1.2x. The bounds assume a spawn is free; here the task objects are the work.
- cutoff 15 (6764 spawns): 15 ms on one worker (0.98x), about 8x on 12 to 14 workers, and within a factor
  of two of the greedy bound for every P up to 15.
- one platform thread per spawn: 232 spawns took 54 ms, 4180 spawns took 1.9 s; `ForkJoinPool` did the
  same computations in about 2 ms. The demo refuses runs above 10 000 threads.

Go's scheduler is the other mainstream work-stealing runtime: each of the `GOMAXPROCS` Ps has a local
run queue and idle Ps steal from busy ones. A goroutine per spawn is safe where a platform thread per
spawn is not, but it is not free. One run of `go/main.go` in Docker (`golang:1.25`, WSL 2, same
machine):

- cutoff 15, `fib(32)`: 14.5 ms on one P against an 11.4 ms serial run, 4.6x at best (14 Ps).
- cutoff 0, `fib(27)` (317 810 spawns): 411 ms on one P against 1.2 ms serial, about 1.3 µs per
  spawn; `ForkJoinPool(1)` above spent about 50 ns per spawn.

Both runtimes queue the spawned child and continue with the parent. Cilk does the opposite (work
first): it runs the child at once and lets thieves steal the parent's continuation, which bounds the
memory of a P-worker run by P times that of the serial run.

### OpenCilk: the lecture's own language, a race detector and a work/span meter

| Path | What it is |
|---|---|
| `cilk/fib.c` | `fib` with `cilk_spawn`/`cilk_sync` and the same cutoff as `Fib` in Java and Go |
| `cilk/sum.c` | array sum three ways: `cilk_for` into a shared variable (broken), the same loop with a `cilk_reducer`, and spawn/sync halves |
| `cilk/Makefile` | `make test` checks the results and runs Cilksan; `make scale` runs Cilkscale |

Here the keywords are part of the compiler, not a library, and the toolchain brings two tools the Java
and Go versions do not have. **Cilksan** (`-fsanitize=cilk`) is a determinacy-race detector: it runs
the program serially and reports any two logically parallel accesses to one location, one of them a
write. Its verdict covers every schedule of that input, where `go test -race` only sees the
interleaving that happened. **Cilkscale** (`-fcilktool=cilkscale`) measures work and span of the
real DAG; `java/Frame.java` imitates it. The cost: a 1.4 GB toolchain with binaries for Linux and macOS only.

```bash
# OpenCilk 3.0 (LLVM 19), official release; the project publishes no checksums,
# the SHA-256 below is of the file as downloaded on 2026-12-24
curl -fLO https://github.com/OpenCilk/opencilk-project/releases/download/opencilk/v3.0/opencilk-3.0.0-x86_64-linux-gnu-ubuntu-24.04.tar.gz
echo "38e16208a0d086f72858c2024474a0a69c519830d3d3268a80e1ef50d6116838  opencilk-3.0.0-x86_64-linux-gnu-ubuntu-24.04.tar.gz" | sha256sum -c
mkdir -p ~/opencilk && tar xzf opencilk-3.0.0-*.tar.gz -C ~/opencilk --strip-components=1
cd cilk
make CC=~/opencilk/bin/clang test
make CC=~/opencilk/bin/clang scale
build/sum racy                      # run it a few times
```

`sum racy` is the data race of [03](../03-dynamic-race-detection/): two iterations read the same
`total` and one increment is lost. With 16 workers, 2 of 5 runs printed a wrong sum; with
`CILK_NWORKERS=1` the sum is right, because one worker executes the serial order. Cilksan needs no
lucky schedule: on a 10 000-element run it reports two races (read-write and write-write) on `total` at `sum.c:27` inside the `cilk_for`. The reducer version keeps the loop body unchanged and
Cilksan reports 0 races: each strand that may run in parallel updates its own view, and views are
merged in serial order, so the result equals the serial one on any schedule.

Cilkscale and `Instrumented` measure different things. `Instrumented` counts one unit per call, so its
numbers are exact and the same on every machine. Cilkscale times every strand of an instrumented build
(with one worker, `make scale`), in seconds. Two runs of `make scale` in Docker on WSL 2 (16 logical
cores):

| `fib(n)`, cutoff | T₁/T∞ counted (`Instrumented`, closed forms) | T₁/T∞ Cilkscale, run 1 | run 2 |
|---|---|---|---|
| 25, 0 | 9711 | 380 | 206 |
| 25, 10 | 1942 | 20.5 | 12.4 |
| 25, 15 | 197 | 23.6 | 92.9 |
| 25, 20 | 17.9 | 16.5 | 17.2 |
| 32, 0 | 220 286 | 8289 | 5542 |
| 32, 15 | 5699 | 704 | 570 |

- Work: 0.65 s for `fib(32)` cutoff 0, about 90 ns per call. The plain build ran the same program
  in 48 ms with one worker (`time`), so the instrumentation is most of that work.
- Span: the counted span of `fib(32)` is 32 calls, about 3 µs at that cost; Cilkscale reported 78 and
  114 µs. Span is a maximum over paths, so one slow strand anywhere (likely an interrupt or a page
  fault) becomes the span, while work, a sum, absorbs it. The ratio is then a lower estimate that changes
  from run to run (cutoff 15 for `fib(25)`: 23.6, then 92.9).
- Only where the span is long (cutoff 20: a serial `fib(19)` on the critical path, about 25 µs)
  do the two methods agree, at about 17.
- `burdened_parallelism` also charges an estimated steal cost for each spawn on the critical path,
  which the call-count model leaves out: 2838 instead of 8289 for `fib(32)` cutoff 0, and 7 to 9 for
  `fib(25)` with any cutoff above 0 in run 1.

## Check yourself

1. What are the work and span of naive recursive `fib(n)` in the spawn/sync version? Check your
   answer against `Check.java`.
2. Why does the closed-form version give wrong answers for large `n`?
3. With cutoff `c`, why is the span of `fib(n)` equal to `n - c + 2F(c)`? Which part of it is the
   serial leaf?
4. For the array sum with grain `g`, which `g` minimises the span? Is that the grain you would pick
   for real speed-up, and why not?
5. `ForkJoinPool(1)` with cutoff 0 is several times slower than the serial code although T₁ is the
   same. Which costs are missing from the cost model, and how does the cutoff remove them?
6. In `threadFib` a thread blocked in `join` keeps its stack. In `Fib.compute` a worker that calls
   `join` on a stolen task does not just block. What does it do, and why does that keep the pool at P
   threads?
7. Change `Fib.compute` to fork both children and join them both. Does the result change? Does the
   number of tasks, and does the time?
8. In `go/fib.go`, what would go wrong without `wg.Wait()` before `return x + y`? Run the test with
   `-race` after removing it.
9. In `cilk/sum.c`, replace the reducer with `cilk_for` over 16 blocks, each adding into its own
   slot of an array, summed after the loop. Does Cilksan stay quiet? What does the reducer give you
   that this version does not?

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Feeds into [SRDS 04 Spark and RDDs](../../../semester-2/large-scale-distributed-systems/): computation DAGs, work and span; Spark schedules a DAG of stages

<!-- connections:end -->

## Further reading

- C. E. Leiserson, H. Prokop, *A Minicourse on Multithreaded Programming*, MIT, 1998
- T. H. Cormen et al., *Introduction to Algorithms*, 3rd ed., chapter 27 (Multithreaded Algorithms)
- R. D. Blumofe, C. E. Leiserson, *Scheduling Multithreaded Computations by Work Stealing*, JACM, 1999
- T. B. Schardl, I-T. A. Lee, *OpenCilk: A Modular and Extensible Software Infrastructure for Fast
  Task-Parallel Code*, PPoPP 2023
- M. Feng, C. E. Leiserson, *Efficient Detection of Determinacy Races in Cilk Programs*, SPAA 1997
- M. Frigo, P. Halpern, C. E. Leiserson, S. Lewin-Berlin, *Reducers and Other Cilk++ Hyperobjects*,
  SPAA 2009
- Y. He, C. E. Leiserson, W. M. Leiserson, *The Cilkview Scalability Analyzer*, SPAA 2010
