// fib(n) = spawn fib(n-1); fib(n-2); sync, in the lecture's own language.
//
// Usage: fib N CUTOFF...  prints fib(N) once per cutoff. Built with
// -fcilktool=cilkscale, each call is measured on its own and printed as one
// CSV row: work, span and parallelism in seconds of this machine's time.
#include <cilk/cilk.h>
#include <cilk/cilkscale.h>
#include <stdio.h>
#include <stdlib.h>

static long serial_fib(int n) {
    return n < 2 ? n : serial_fib(n - 1) + serial_fib(n - 2);
}

// Below the cutoff the recursion is plain C: the same work, a longer span,
// and no spawn overhead. Cutoff 0 spawns at every level, as in the lecture.
static long fib(int n, int cutoff) {
    if (n < 2 || n < cutoff)
        return serial_fib(n);
    // Work first: the worker runs fib(n-1) at once; a thief may steal the
    // continuation, which then runs fib(n-2) in parallel with it.
    long x = cilk_spawn fib(n - 1, cutoff);
    long y = fib(n - 2, cutoff);
    cilk_sync; // x is not ready before this point
    return x + y;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s N CUTOFF...\n", argv[0]);
        return 2;
    }
    int n = atoi(argv[1]);
    // The first parallel call starts the runtime's workers: not measured.
    volatile long warm_up = fib(20, 0);
    (void)warm_up;
    for (int i = 2; i < argc; i++) {
        int cutoff = atoi(argv[i]);
        // Without Cilkscale these calls are empty stubs from cilkscale.h.
        wsp_t start = wsp_getworkspan();
        long r = fib(n, cutoff);
        wsp_t end = wsp_getworkspan();
        char tag[64];
        snprintf(tag, sizeof tag, "fib(%d) cutoff %d", n, cutoff);
        wsp_dump(wsp_sub(end, start), tag);
        printf("fib(%d) = %ld (cutoff %d)\n", n, r, cutoff);
    }
    return 0;
}
