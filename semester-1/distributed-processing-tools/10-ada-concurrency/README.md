# Concurrency in Ada

> Part of [Distributed Processing Tools](../) · binary and counting semaphores built from protected objects

## Why it matters

Ada builds concurrency into the language: tasks, rendezvous and protected objects are checked by the
compiler instead of being library calls you can misuse. It is also the language of the course's
distributed annex, and a good contrast with the hand-written monitors in C and Java.

## Core ideas

- A **task** is a thread declared in the language. Tasks synchronize by **rendezvous**: one calls an
  `entry`, the other `accept`s it, and both wait until they meet.
- A **protected object** is a monitor with compiler-enforced rules:
  - `function`s may run concurrently and only read;
  - `procedure`s run exclusively and may write;
  - `entry`s run exclusively and have a **barrier** (`when Count > 0`) that is re-evaluated
    automatically whenever the state changes. No explicit `signal` exists, so it cannot be
    forgotten.
- A semaphore falls out directly: `P` is an entry guarded by `when Count > 0`, `V` is a procedure.

```ada
protected body Counting_Semaphore is
   entry P when Count > 0 is
   begin
      Count := Count - 1;
   end P;

   procedure V is
   begin
      Count := Count + 1;
   end V;
end Counting_Semaphore;
```

## Hands-on

| File | What it is |
|---|---|
| `semafor_ogolny.ads`, `.adb` | `Binary_Semaphore` as a protected type |
| `semafor_uogolniony.ads`, `.adb` | `Counting_Semaphore(Initial_Count)` as a protected type |
| `test_semaforow.adb` | tasks competing for both semaphores |

```bash
gnatmake test_semaforow.adb && ./test_semaforow
```

Comments are in Polish.

## Check yourself

1. Why can a protected `function` run concurrently with another `function` but not with a
   `procedure`?
2. Where would a missed-signal bug hide in the C version, and why can it not happen here?
3. Write a bounded buffer as a protected object with two entries.

## Further reading

- J. Barnes, *Programming in Ada 2012*, Cambridge University Press, 2014, chapters on tasking
- A. Burns, A. Wellings, *Concurrent and Real-Time Programming in Ada*, Cambridge University Press, 2007
- learn.adacore.com, *Introduction to Ada*: Tasking
