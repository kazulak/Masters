/* A shared counter without a lock and under each lock, and a barrier test.
 *
 *   ./counter test [racy tas ttas ticket mcs barrier]   default: all; exit 1 on error
 *   ./counter bench                                     ns per increment, 1-8 threads
 */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "barrier.h"

#ifndef ITERS
#define ITERS 100000 /* increments per thread in `test` */
#endif
#define THREADS 4    /* in `test` */
#define PHASES 2000

enum kind { RACY, TAS, TTAS, TICKET, MCS, NKINDS };
static const char *names[NKINDS] = {"racy", "tas", "ttas", "ticket", "mcs"};

static struct {
    enum kind kind;
    long iters;
    atomic_bool go;     /* start gate, so the threads really overlap */
    tas_lock tas;       /* used by TAS and TTAS */
    ticket_lock ticket;
    mcs_lock mcs;
    long counter;       /* plain: the lock is the only thing protecting it */
    volatile long racy; /* volatile only stops the compiler from turning the loop
                           into one `+= iters`; it gives no atomicity */
} r;

static void *worker(void *arg) {
    (void)arg;
    mcs_node me; /* MCS: each thread queues its own node */
    while (!atomic_load_explicit(&r.go, memory_order_acquire))
        cpu_relax();
    for (long i = 0; i < r.iters; i++) {
        switch (r.kind) {
        case RACY: r.racy++; break; /* load, add, store: a store in between is lost */
        case TAS: tas_acquire(&r.tas); r.counter++; tas_release(&r.tas); break;
        case TTAS: ttas_acquire(&r.tas); r.counter++; tas_release(&r.tas); break;
        case TICKET: ticket_acquire(&r.ticket); r.counter++; ticket_release(&r.ticket); break;
        case MCS: mcs_acquire(&r.mcs, &me); r.counter++; mcs_release(&r.mcs, &me); break;
        default: break;
        }
    }
    return NULL;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* Runs `threads` workers; returns the final count, stores the elapsed seconds. */
static long run_counter(enum kind kind, int threads, long iters, double *secs) {
    memset(&r, 0, sizeof r); /* all-zero is the unlocked state of every lock */
    r.kind = kind;
    r.iters = iters;
    pthread_t t[8];
    for (int i = 0; i < threads; i++)
        pthread_create(&t[i], NULL, worker, NULL);
    double start = now();
    atomic_store_explicit(&r.go, true, memory_order_release);
    for (int i = 0; i < threads; i++)
        pthread_join(t[i], NULL);
    *secs = now() - start;
    return kind == RACY ? r.racy : r.counter;
}

/* Barrier test: in phase k every thread writes k into its slot, waits, then
 * reads all slots and expects k everywhere. Phases alternate between two rows:
 * the row read in phase k is next written in phase k+2, which nobody can reach
 * before every thread has arrived at the barrier of phase k+1, i.e. finished
 * reading. A barrier that let a thread through early shows up as a stale value
 * here and as a data race on the slots under ThreadSanitizer. */
static barrier bar;
static int slot[2][THREADS];
static atomic_int stale;

static void *phase_worker(void *arg) {
    int id = (int)(size_t)arg;
    bool sense = false;
    for (int k = 0; k < PHASES; k++) {
        slot[k % 2][id] = k;
        barrier_wait(&bar, &sense);
        for (int j = 0; j < THREADS; j++)
            if (slot[k % 2][j] != k)
                atomic_fetch_add_explicit(&stale, 1, memory_order_relaxed);
    }
    return NULL;
}

static int test_barrier(void) {
    barrier_init(&bar, THREADS);
    pthread_t t[THREADS];
    for (int i = 0; i < THREADS; i++)
        pthread_create(&t[i], NULL, phase_worker, (void *)(size_t)i);
    for (int i = 0; i < THREADS; i++)
        pthread_join(t[i], NULL);
    int n = atomic_load(&stale);
    printf("%-8s %d threads, %d phases: %s (%d stale reads)\n", "barrier", THREADS, PHASES,
           n ? "FAIL" : "ok", n);
    return n != 0;
}

static int wanted(const char *name, int argc, char **argv) {
    for (int i = 2; i < argc; i++)
        if (strcmp(argv[i], name) == 0)
            return 1;
    return argc <= 2;
}

static int test(int argc, char **argv) {
    int failed = 0;
    long expected = (long)THREADS * ITERS;
    double secs;
    for (enum kind k = RACY; k < NKINDS; k++) {
        if (!wanted(names[k], argc, argv))
            continue;
        long got = run_counter(k, THREADS, ITERS, &secs);
        if (k == RACY) /* reported, never failed on: losing updates is likely, not certain */
            printf("%-8s %ld of %ld: %ld updates lost (no lock, not an error)\n", names[k], got,
                   expected, expected - got);
        else
            printf("%-8s %ld of %ld: %s\n", names[k], got, expected,
                   got == expected ? "ok" : "FAIL");
        failed |= k != RACY && got != expected;
    }
    if (wanted("barrier", argc, argv))
        failed |= test_barrier();
    return failed;
}

static void bench(void) {
    const long iters = 500000;
    printf("ns per lock/increment/unlock, %ld increments per thread\n", iters);
    printf("%-8s %8s %8s %8s %8s\n", "threads", "1", "2", "4", "8");
    for (enum kind k = TAS; k < NKINDS; k++) {
        printf("%-8s", names[k]);
        for (int t = 1; t <= 8; t *= 2) {
            double secs;
            run_counter(k, t, iters, &secs);
            printf(" %8.1f", secs * 1e9 / ((double)t * iters));
            fflush(stdout);
        }
        printf("\n");
    }
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "test") == 0)
        return test(argc, argv);
    if (argc == 2 && strcmp(argv[1], "bench") == 0) {
        bench();
        return 0;
    }
    fprintf(stderr, "usage: %s test [racy tas ttas ticket mcs barrier] | bench\n", argv[0]);
    return 2;
}
