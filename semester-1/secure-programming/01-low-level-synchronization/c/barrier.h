/* A centralized sense-reversing barrier.
 *
 * A naive barrier (count up, wait until count == n, reset) breaks when it is
 * reused: a fast thread can leave, re-enter and see the old count before the
 * slow threads have left. Here the threads wait for a shared `sense` flag to
 * flip instead. Each thread flips its private sense before arriving, the last
 * arriver resets the count and flips the shared sense, and the next episode
 * waits for the opposite value, so episodes k and k+1 cannot be confused.
 */
#ifndef BARRIER_H
#define BARRIER_H

#include "locks.h"

typedef struct {
    atomic_int remaining;
    atomic_bool sense;
    int n;
} barrier;

static inline void barrier_init(barrier *b, int n) {
    atomic_init(&b->remaining, n);
    atomic_init(&b->sense, false);
    b->n = n;
}

/* `local_sense` is per thread, initially false. */
static inline void barrier_wait(barrier *b, bool *local_sense) {
    bool my = !*local_sense;
    *local_sense = my;
    /* acq_rel: the release publishes this thread's phase work; the last
     * arriver's acquire collects everyone's before it flips the sense. */
    if (atomic_fetch_sub_explicit(&b->remaining, 1, memory_order_acq_rel) == 1) {
        /* Relaxed is enough: the release store below publishes the reset to
         * every thread that observes the new sense. */
        atomic_store_explicit(&b->remaining, b->n, memory_order_relaxed);
        atomic_store_explicit(&b->sense, my, memory_order_release);
    } else {
        while (atomic_load_explicit(&b->sense, memory_order_acquire) != my)
            cpu_relax();
    }
}

#endif
