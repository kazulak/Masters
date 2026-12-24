/* Four spinlocks on C11 atomics.
 *
 * The memory orders follow one rule: acquiring a lock is an acquire operation
 * and releasing it is a release operation. The release store of the old owner
 * synchronizes with the acquire load of the next owner, so everything written
 * inside one critical section happens before everything in the next one. That
 * is what makes the plain `counter++` inside the lock race-free.
 *
 * -DBROKEN_ORDER makes TAS relaxed: still exclusive, but it no longer orders
 * the data, and ThreadSanitizer reports the counter (`make tsan-broken`).
 */
#ifndef LOCKS_H
#define LOCKS_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>

/* A spin-loop hint: saves power and, on x86, a pipeline flush on exit. */
static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

#ifdef BROKEN_ORDER
#define TAS_ACQUIRE memory_order_relaxed
#define TAS_RELEASE memory_order_relaxed
#else
#define TAS_ACQUIRE memory_order_acquire
#define TAS_RELEASE memory_order_release
#endif

/* Test-and-set: every waiter writes the flag on every attempt, so the cache
 * line holding it bounces between cores ("ping-pong") even while nobody can
 * get the lock. */
typedef struct { atomic_bool held; } tas_lock;

static inline void tas_acquire(tas_lock *l) {
    while (atomic_exchange_explicit(&l->held, true, TAS_ACQUIRE))
        cpu_relax();
}

static inline void tas_release(tas_lock *l) {
    atomic_store_explicit(&l->held, false, TAS_RELEASE);
}

/* Test-and-test-and-set: spin on a read, which hits the waiter's own cached
 * copy, and only try the exchange when the lock looks free. The read can be
 * relaxed because the exchange that wins is the acquire. */
static inline void ttas_acquire(tas_lock *l) {
    for (;;) {
        while (atomic_load_explicit(&l->held, memory_order_relaxed))
            cpu_relax();
        if (!atomic_exchange_explicit(&l->held, true, memory_order_acquire))
            return;
    }
}

/* Ticket lock: take a number, wait until it is served. FIFO, so no thread
 * starves, but all waiters still spin on the same `serving` line and every
 * release invalidates it in all of their caches. */
typedef struct { atomic_uint next; atomic_uint serving; } ticket_lock;

static inline void ticket_acquire(ticket_lock *l) {
    /* Relaxed: taking a ticket orders nothing; the wait below is the acquire. */
    unsigned me = atomic_fetch_add_explicit(&l->next, 1, memory_order_relaxed);
    while (atomic_load_explicit(&l->serving, memory_order_acquire) != me)
        cpu_relax();
}

static inline void ticket_release(ticket_lock *l) {
    /* Only the holder writes `serving`, so reading it relaxed is safe. */
    unsigned s = atomic_load_explicit(&l->serving, memory_order_relaxed);
    atomic_store_explicit(&l->serving, s + 1, memory_order_release);
}

/* MCS queue lock (Mellor-Crummey and Scott, 1991): waiters form a linked list
 * and each spins on a flag in its own node, so a release touches exactly one
 * other cache line: the successor's. Each thread brings its own node. */
typedef struct mcs_node {
    _Atomic(struct mcs_node *) next;
    atomic_bool waiting;
} mcs_node;

typedef struct { _Atomic(mcs_node *) tail; } mcs_lock;

static inline void mcs_acquire(mcs_lock *l, mcs_node *me) {
    atomic_store_explicit(&me->next, NULL, memory_order_relaxed);
    atomic_store_explicit(&me->waiting, true, memory_order_relaxed);
    /* acq_rel: release publishes the node's initialisation to the successor
     * that will read it from `tail`; acquire pairs with the CAS in
     * mcs_release when we find the queue empty and take the lock at once. */
    mcs_node *pred = atomic_exchange_explicit(&l->tail, me, memory_order_acq_rel);
    if (pred == NULL)
        return;
    atomic_store_explicit(&pred->next, me, memory_order_release);
    while (atomic_load_explicit(&me->waiting, memory_order_acquire))
        cpu_relax();
}

static inline void mcs_release(mcs_lock *l, mcs_node *me) {
    mcs_node *succ = atomic_load_explicit(&me->next, memory_order_acquire);
    if (succ == NULL) {
        mcs_node *expected = me;
        /* No known successor: if we are still the tail, the queue is empty. */
        if (atomic_compare_exchange_strong_explicit(&l->tail, &expected, NULL,
                memory_order_release, memory_order_relaxed))
            return;
        /* Someone swapped the tail but has not linked itself yet: wait. */
        while ((succ = atomic_load_explicit(&me->next, memory_order_acquire)) == NULL)
            cpu_relax();
    }
    atomic_store_explicit(&succ->waiting, false, memory_order_release);
}

#endif
