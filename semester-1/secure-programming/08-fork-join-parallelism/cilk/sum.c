// Parallel sum of 0..n-1 three ways.
//
// Usage: sum racy|reducer|spawn [N]
//   racy     cilk_for adding into one shared variable: a determinacy race
//   reducer  the same loop with the variable declared a reducer
//   spawn    divide and conquer with cilk_spawn, as java/Instrumented.java
#include <cilk/cilk.h>
#include <cilk/cilkscale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Fixed grain for all three: by default cilk_for picks one from the number of
// workers, which would make the DAG (and its span) depend on CILK_NWORKERS.
enum { GRAIN = 2048 };

static void zero(void *v) { *(long *)v = 0; }
static void plus(void *left, void *right) { *(long *)left += *(long *)right; }

// Broken: the iterations of a cilk_for are logically parallel, and every one
// reads and writes total. Two of them can read the same old value and one
// increment is lost, so the result depends on the schedule.
static long sum_racy(const long *a, long n) {
    long total = 0;
#pragma cilk grainsize 2048
    cilk_for (long i = 0; i < n; i++)
        total += a[i];
    return total;
}

// Correct: each strand that may run in parallel gets its own view of total,
// starting at zero(); views are combined with plus() in serial order. The
// loop body is unchanged, and the result is the serial one on any schedule.
static long sum_reducer(const long *a, long n) {
    long cilk_reducer(zero, plus) total = 0;
#pragma cilk grainsize 2048
    cilk_for (long i = 0; i < n; i++)
        total += a[i];
    return total;
}

// Correct without a reducer: the two halves write different variables and are
// only added after cilk_sync.
static long sum_spawn(const long *a, long lo, long hi) {
    if (hi - lo <= GRAIN) {
        long s = 0;
        for (long i = lo; i < hi; i++)
            s += a[i];
        return s;
    }
    long mid = lo + (hi - lo) / 2;
    long x = cilk_spawn sum_spawn(a, lo, mid);
    long y = sum_spawn(a, mid, hi);
    cilk_sync;
    return x + y;
}

static long sum_all(const long *a, long n) { return sum_spawn(a, 0, n); }

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "";
    long n = argc > 2 ? atol(argv[2]) : 1L << 20;
    long (*sum)(const long *, long) = strcmp(mode, "racy") == 0      ? sum_racy
                                      : strcmp(mode, "reducer") == 0 ? sum_reducer
                                      : strcmp(mode, "spawn") == 0   ? sum_all
                                                                     : NULL;
    long *a = malloc(n * sizeof *a);
    if (sum == NULL || a == NULL) {
        fprintf(stderr, "usage: %s racy|reducer|spawn [N]\n", argv[0]);
        return 2;
    }
    for (long i = 0; i < n; i++)
        a[i] = i;

    // The first parallel call starts the runtime's workers: not measured.
    volatile long warm_up = sum(a, n / 2);
    (void)warm_up;
    wsp_t start = wsp_getworkspan();
    long s = sum(a, n);
    wsp_t end = wsp_getworkspan();
    wsp_dump(wsp_sub(end, start), mode);

    long expected = n * (n - 1) / 2;
    printf("%s: sum = %ld, expected %ld%s\n", mode, s, expected, s == expected ? "" : "  WRONG");
    free(a);
    return s == expected ? 0 : 1;
}
