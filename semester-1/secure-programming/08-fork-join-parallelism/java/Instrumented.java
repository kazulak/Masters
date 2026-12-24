/**
 * Spawn/sync programs run serially with a {@link Frame} meter, Cilkview-style.
 *
 * Cost model: every procedure call is one unit of work; summing a leaf range
 * costs one unit per element. A serial cutoff turns the bottom of the
 * recursion into plain calls: the same work, but a longer span and far fewer
 * spawns. Parallelism T1/T∞ is the most speed-up any number of cores can give.
 */
final class Instrumented {

    /** fib(n) = spawn fib(n-1); fib(n-2); sync. Below {@code cutoff} the calls are serial. */
    static long fib(int n, int cutoff, Frame f) {
        f.strand(1);
        if (n < 2) return n;
        Frame a = new Frame(), b = new Frame();
        long x = fib(n - 1, cutoff, a);
        if (n < cutoff) f.called(a); else f.spawned(a);
        long y = fib(n - 2, cutoff, b);
        f.called(b);
        f.sync();
        return x + y;
    }

    /** Sum of a[lo, hi): split in halves and spawn the left one, until at most {@code grain} elements remain. */
    static long sum(long[] a, int lo, int hi, int grain, Frame f) {
        if (hi - lo <= grain) {
            long s = 0;
            for (int i = lo; i < hi; i++) s += a[i];
            f.strand(hi - lo);
            return s;
        }
        f.strand(1);
        int mid = (lo + hi) >>> 1;
        Frame left = new Frame(), right = new Frame();
        long x = sum(a, lo, mid, grain, left);
        f.spawned(left);
        long y = sum(a, mid, hi, grain, right);
        f.called(right);
        f.sync();
        return x + y;
    }

    static void row(String what, Frame f) {
        System.out.printf("%-26s %12d %10d %12.1f %10d%n", what, f.work, f.span, f.parallelism(), f.spawns);
    }

    public static void main(String[] args) {
        System.out.printf("%-26s %12s %10s %12s %10s%n", "computation", "work T1", "span Tinf", "T1/Tinf", "spawns");
        int n = 25;
        for (int cutoff : new int[] {0, 10, 15, 20}) {
            Frame f = new Frame();
            fib(n, cutoff, f);
            row("fib(" + n + ") cutoff " + cutoff, f);
        }
        long[] a = new long[1 << 20];
        for (int i = 0; i < a.length; i++) a[i] = i;
        for (int grain : new int[] {1, 64, 1024, 16384}) {
            Frame f = new Frame();
            sum(a, 0, a.length, grain, f);
            row("sum(2^20) grain " + grain, f);
        }
    }
}
