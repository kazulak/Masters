import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.RecursiveTask;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * The same spawn/sync fib on two runtimes:
 *  - ForkJoinPool(P): P workers, each with a deque; spawn pushes a task,
 *    idle workers steal from the other end (Cilk's work stealing).
 *  - one platform thread per spawn: correct, but every spawn pays for an OS
 *    thread, and a thread blocked in join holds its stack until the end.
 *
 * Usage: java -cp build ForkJoinBench [n] [cutoff]
 */
final class ForkJoinBench {

    static long serialFib(int n) {
        return n < 2 ? n : serialFib(n - 1) + serialFib(n - 2);
    }

    @SuppressWarnings("serial") // never serialized
    static final class Fib extends RecursiveTask<Long> {
        final int n, cutoff;

        Fib(int n, int cutoff) { this.n = n; this.cutoff = cutoff; }

        @Override
        protected Long compute() {
            if (n < 2 || n < cutoff) return serialFib(n);
            Fib left = new Fib(n - 1, cutoff);
            left.fork();                              // spawn: push onto this worker's deque
            long y = new Fib(n - 2, cutoff).compute(); // continuation runs on the same worker
            return left.join() + y;                   // sync: if left was stolen, help with other tasks while waiting
        }
    }

    /** Refuses runs that would start more threads than this, so the demo cannot exhaust the machine. */
    static final int MAX_THREADS = 10_000;

    static long threadFib(int n, int cutoff, AtomicInteger started) {
        if (n < 2 || n < cutoff) return serialFib(n);
        long[] x = new long[1];
        Thread t = new Thread(() -> x[0] = threadFib(n - 1, cutoff, started)); // spawn = new OS thread
        started.incrementAndGet();
        t.start();
        long y = threadFib(n - 2, cutoff, started);
        try {
            t.join();                                 // sync: this thread just blocks
        } catch (InterruptedException e) {
            throw new IllegalStateException(e);
        }
        return x[0] + y;
    }

    static long spawnsOf(int n, int cutoff) {
        Frame f = new Frame();
        Instrumented.fib(n, cutoff, f);
        return f.spawns;
    }

    interface Run { long run(); }

    /** Best of three timed runs after one warm-up (lets the JIT compile first); checks every result. */
    static double millis(Run r, long expected) {
        r.run();
        long best = Long.MAX_VALUE;
        for (int i = 0; i < 3; i++) {
            long t0 = System.nanoTime();
            long v = r.run();
            best = Math.min(best, System.nanoTime() - t0);
            if (v != expected) throw new AssertionError("got " + v + ", expected " + expected);
        }
        return best / 1e6;
    }

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 32;
        int cutoff = args.length > 1 ? Integer.parseInt(args[1]) : 0;
        int cores = Runtime.getRuntime().availableProcessors();
        long expected = serialFib(n);

        Frame f = new Frame();
        Instrumented.fib(n, cutoff, f);
        double serial = millis(() -> serialFib(n), expected);
        double unit = serial / f.work; // ms per unit of work, measured on the serial code
        System.out.printf("fib(%d), cutoff %d: T1 = %d units, Tinf = %d units, parallelism %.0f, %d spawns%n",
                n, cutoff, f.work, f.span, f.parallelism(), f.spawns);
        System.out.printf("serial: %.1f ms (%.2f ns per unit)%n%n", serial, unit * 1e6);

        System.out.println(" P   ForkJoinPool  speed-up   max(T1/P,Tinf) T1/P+Tinf   (bounds in ms, from the serial unit cost)");
        for (int p = 1; p <= cores; p++) {
            try (ForkJoinPool pool = new ForkJoinPool(p)) {
                double t = millis(() -> pool.invoke(new Fib(n, cutoff)), expected);
                double lower = Math.max((double) f.work / p, f.span) * unit;
                double greedy = ((double) f.work / p + f.span) * unit;
                System.out.printf("%2d %11.1f ms %8.2fx %11.1f ms %8.1f ms%n", p, t, serial / t, lower, greedy);
            }
        }

        System.out.printf("%nthread per spawn vs ForkJoinPool(%d), same n, the cutoff limits the spawns%n", cores);
        System.out.println("cutoff   spawns   threads (ms)   ForkJoinPool (ms)");
        try (ForkJoinPool pool = new ForkJoinPool(cores)) {
            for (int c = n - 10; c >= n - 16; c -= 3) {
                int cut = c;
                long spawns = spawnsOf(n, cut);
                if (spawns > MAX_THREADS) {
                    System.out.printf("%6d %8d   skipped: more than %d threads%n", cut, spawns, MAX_THREADS);
                    continue;
                }
                double threads = millis(() -> threadFib(n, cut, new AtomicInteger()), expected);
                double fj = millis(() -> pool.invoke(new Fib(n, cut)), expected);
                System.out.printf("%6d %8d %12.1f %15.1f%n", cut, spawns, threads, fj);
            }
        }
    }
}
