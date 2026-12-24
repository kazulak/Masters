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

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Feeds into [SRDS 04 Spark and RDDs](../../../semester-2/large-scale-distributed-systems/): computation DAGs, work and span; Spark schedules a DAG of stages

<!-- connections:end -->

## Further reading

- C. E. Leiserson, H. Prokop, *A Minicourse on Multithreaded Programming*, MIT, 1998
- T. H. Cormen et al., *Introduction to Algorithms*, 3rd ed., chapter 27 (Multithreaded Algorithms)
- R. D. Blumofe, C. E. Leiserson, *Scheduling Multithreaded Computations by Work Stealing*, JACM, 1999
