# POSIX threads and monitors

> Part of [Distributed Processing Tools](../) · the producer-consumer problem with a mutex and condition variables

## Why it matters

Every distributed synchronization mechanism later in the course (RMI buffers, the ZeroMQ monitor,
Ada protected objects) imitates what a monitor does inside one process. Getting the local version
right first makes the distributed versions easier to reason about.

## Core ideas

A **monitor** is shared state plus a lock plus condition variables, with one rule: the state is
only touched while holding the lock. In C with pthreads you build it by hand:

- `pthread_mutex_t` guards the buffer, its indices and its counter.
- One condition variable per reason to wait: `not_full` for producers, `not_empty` for consumers.
- `pthread_cond_wait(&c, &m)` atomically releases the mutex and sleeps; it re-acquires the mutex
  before returning.
- **Always wait in a `while` loop**, never an `if`. Wake-ups can be spurious, and another thread can
  take the slot between the signal and your wake-up.
- `signal` wakes one waiter, `broadcast` wakes all. Broadcast is needed when waiters wait for
  different things on the same condition, or when shutting down.

```mermaid
stateDiagram-v2
    [*] --> Lock
    Lock --> Wait: buffer full
    Wait --> Lock: signalled (re-acquire)
    Lock --> Insert: space available
    Insert --> Signal: signal not_empty
    Signal --> Unlock
    Unlock --> [*]
```

## Hands-on

| File | What it shows |
|---|---|
| `prod_kons_1.c` | one producer, one consumer, a one-slot buffer (`data_available` flag) |
| `prod_kons_n.c` | a circular buffer of 5 slots; `broadcast` to release consumers at the end |
| `prod2_kons2_n.c` | two producers and two consumers sharing one bounded buffer |
| `prod2_kons2_n_ciag.c` | producers insert sequences of items (`LMAX`) at once |

```bash
gcc -Wall -pthread prod_kons_n.c -o prod_kons_n && ./prod_kons_n
```

Comments in the code are in Polish.

## Check yourself

1. Replace the `while` around `pthread_cond_wait` with `if` in `prod2_kons2_n.c`. Which
   interleaving breaks it?
2. Why does `prod_kons_n.c` use `broadcast` at the end instead of `signal`?
3. With a single condition variable for both producers and consumers, what goes wrong with
   `signal`?

## Further reading

- A. D. Birrell, *An Introduction to Programming with Threads*, 1989
- M. Kerrisk, *The Linux Programming Interface*, chapters 29-30
- `man pthread_cond_wait`
