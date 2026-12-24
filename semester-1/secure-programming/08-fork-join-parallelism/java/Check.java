import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Correctness only, no timing: the parallel results equal the serial ones, and
 * the measured work and span equal the closed forms for small inputs.
 */
final class Check {
    static int failures;

    static void expect(boolean ok, String what) {
        if (!ok) {
            failures++;
            System.out.println("FAIL " + what);
        }
    }

    static long F(int n) { return ForkJoinBench.serialFib(n); }

    /** Spawning calls in fib(n) with a cutoff: every call with n >= max(cutoff, 2). */
    static long spawns(int n, int cutoff) {
        return n < Math.max(cutoff, 2) ? 0 : 1 + spawns(n - 1, cutoff) + spawns(n - 2, cutoff);
    }

    public static void main(String[] args) {
        for (int n = 0; n <= 20; n++) {
            Frame f = new Frame();
            expect(Instrumented.fib(n, 0, f) == F(n), "fib value " + n);
            // W(n) = W(n-1) + W(n-2) + 1 with W(0) = W(1) = 1 solves to 2F(n+1) - 1.
            expect(f.work == 2 * F(n + 1) - 1, "fib work " + n + ": " + f.work);
            // S(n) = 1 + max(S(n-1), S(n-2)) = n: one call per level down the n-1 chain.
            expect(f.span == Math.max(n, 1), "fib span " + n + ": " + f.span);
            expect(f.spawns == F(n + 1) - 1, "fib spawns " + n);

            for (int c = 2; c <= 8; c++) {
                Frame g = new Frame();
                Instrumented.fib(n, c, g);
                // A cutoff only changes which calls are spawned: the work is the same,
                long w = 2 * F(n + 1) - 1;
                // but fib(c-1) now runs serially, so its whole work lies on the critical path.
                long s = n < c - 1 ? w : n - c + 2 * F(c);
                expect(g.work == w, "cutoff work n=" + n + " c=" + c);
                expect(g.span == s, "cutoff span n=" + n + " c=" + c + ": " + g.span + " != " + s);
                expect(g.spawns == spawns(n, c), "cutoff spawns n=" + n + " c=" + c);
            }
        }

        for (int k = 0; k <= 12; k++) {
            int len = 1 << k;
            long[] a = new long[len];
            for (int i = 0; i < len; i++) a[i] = 3L * i - 7;
            long total = 0;
            for (long v : a) total += v;
            for (int gk = 0; gk <= k; gk++) {
                int grain = 1 << gk;
                Frame f = new Frame();
                expect(Instrumented.sum(a, 0, len, grain, f) == total, "sum value " + len);
                // n/g leaves of g units each, n/g - 1 internal nodes of one unit;
                expect(f.work == len + len / grain - 1, "sum work " + len + "/" + grain);
                // the path goes down log2(n/g) splits and through one leaf.
                expect(f.span == (k - gk) + grain, "sum span " + len + "/" + grain + ": " + f.span);
            }
        }

        for (int p = 1; p <= 4; p++)
            try (ForkJoinPool pool = new ForkJoinPool(p)) {
                for (int c : new int[] {0, 5, 12})
                    expect(pool.invoke(new ForkJoinBench.Fib(22, c)) == F(22), "ForkJoinPool p=" + p + " c=" + c);
            }

        AtomicInteger started = new AtomicInteger();
        expect(ForkJoinBench.threadFib(18, 8, started) == F(18), "thread per spawn value");
        expect(started.get() == spawns(18, 8), "one thread per spawn: " + started.get());

        System.out.println(failures == 0 ? "all checks passed" : failures + " checks failed");
        if (failures > 0) System.exit(1);
    }
}
