# Monitors and read-write locks

> Part of [Safety-Oriented Programming](../) · two read-write locks in C#, and what "fair" means

## Why it matters

A read-write lock is the smallest synchronization problem where correctness is not enough: both
designs below are safe, but one can starve writers and the other can starve readers. Reasoning
about who may be overtaken by whom is the core skill of the course.

## Core ideas

- Readers may share; a writer needs exclusive access. The state is the number of active readers,
  whether a writer is active, and how many writers are waiting.
- In C#, `lock (obj)` is the monitor's mutex; `Monitor.Wait`, `Monitor.Pulse` and
  `Monitor.PulseAll` are its single condition variable.
- **Reader preference** lets new readers in while others read, so a steady stream of readers starves
  writers forever.
- **Writer preference** blocks new readers as soon as a writer waits, so a steady stream of writers
  starves readers.
- A **fair** lock alternates: when a writer finishes, the readers who queued meanwhile go first, and
  then the next writer.
- With one condition variable shared by readers and writers, `Pulse` can wake the wrong kind of
  thread. That thread re-checks, goes back to sleep, and the signal is lost. `PulseAll` is the safe
  default.

## Hands-on

| File | What it is |
|---|---|
| `IReadWriteLock.cs` | the interface: `ReadLock`, `ReadUnlock`, `WriteLock`, `WriteUnlock` |
| `WriterPreferenceReadWriteLock.cs` | writers waiting block new readers |
| `FairReadWriteLock.cs` | alternates readers and writers |
| `Program.cs` | readers and writers on a shared value, with timestamps to see the interleaving |

```bash
dotnet run
```

## Check yourself

1. `FairReadWriteLock.ReadUnlock` calls `Monitor.Pulse` to wake "hopefully a writer". Construct an
   interleaving where it wakes a reader instead, and say what happens next.
2. Prove that the writer-preference lock never lets a reader and a writer in at the same time.
   Which invariant do you use?
3. How would you test fairness automatically rather than by reading timestamps?

## Further reading

- A. D. Birrell, *An Introduction to Programming with C# Threads*, Microsoft Research, 2005
- P. J. Courtois, F. Heymans, D. L. Parnas, *Concurrent Control with "Readers" and "Writers"*, CACM, 1971
- `System.Threading.ReaderWriterLockSlim`, for comparison with a production implementation
