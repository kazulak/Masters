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

| File | What it is |
|---|---|
| `fibonacci.ipynb` | memoization, tabulation, iterative, matrix exponentiation and closed form, benchmarked and plotted |

```bash
pip install numpy matplotlib jupyter
jupyter lab fibonacci.ipynb
```

Still to add: a fork-join version (Python `concurrent.futures` or a small C/OpenCilk program),
with measured speed-up against the work/span bound.

## Check yourself

1. What are the work and span of naive recursive `fib(n)` in the spawn/sync version?
2. Why does the closed-form version give wrong answers for large `n`?
3. Add a cutoff below which `fib` runs serially. How does it change work, span and real speed-up?

## Further reading

- C. E. Leiserson, H. Prokop, *A Minicourse on Multithreaded Programming*, MIT, 1998
- T. H. Cormen et al., *Introduction to Algorithms*, 3rd ed., chapter 27 (Multithreaded Algorithms)
- R. D. Blumofe, C. E. Leiserson, *Scheduling Multithreaded Computations by Work Stealing*, JACM, 1999
