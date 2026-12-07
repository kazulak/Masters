# Java concurrency

> Part of [Distributed Processing Tools](../) · the same bounded buffer with Java's built-in monitors, then with `java.util.concurrent`

## Why it matters

Java was the first mainstream language with monitors built in. Seeing the same producer-consumer
problem written twice, once by hand and once with library classes, shows what the library is doing
for you.

## Core ideas

- Every Java object is a monitor: `synchronized` takes its lock, `wait()` and `notify()` /
  `notifyAll()` are its single, anonymous condition variable.
- Because there is only one condition per object, producers and consumers wait on the same one, so
  `notifyAll()` is usually the safe choice.
- `java.util.concurrent` gives you the pieces separately: `ReentrantLock` with several `Condition`s,
  ready-made `BlockingQueue`s, and `ExecutorService` to run tasks on a thread pool instead of
  managing threads.

## Hands-on

| Path | What it shows |
|---|---|
| `classic/` | `CircularBuffer` with `synchronized`, `wait` and `notifyAll`; entry point `ProducerConsumerMain` |
| `util-concurrent/` | `ConcurrentBuffer` wrapping an `ArrayBlockingQueue`, tasks on an executor; entry points `ProducerConsumerApp` and `ExecutorDemo` |

```bash
cd classic && javac *.java && java ProducerConsumerMain
cd util-concurrent && javac *.java && java ProducerConsumerApp
```

## Check yourself

1. Why is `notify()` (instead of `notifyAll()`) risky in `classic/CircularBuffer`?
2. What does a `BlockingQueue` give you that the hand-written buffer does not?
3. What happens to queued tasks when an `ExecutorService` is shut down with `shutdown()` vs
   `shutdownNow()`?

## Further reading

- B. Goetz et al., *Java Concurrency in Practice*, Addison-Wesley, 2006
- The `java.util.concurrent` package documentation
