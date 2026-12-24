import java.util.function.Consumer;
import java.util.function.Supplier;

/**
 * Rough throughput of lock-based vs lock-free structures over 1..N threads. Each thread does
 * put+take pairs on one shared instance. Plain System.nanoTime timing, a single warm-up and
 * one measured run per point: see the README for why this is not a rigorous benchmark.
 */
public final class Throughput {
    static final int TOTAL_PAIRS = 2_000_000;

    static double opsPerMicro(int threads, Consumer<Integer> put, Supplier<Integer> take) {
        int perThread = TOTAL_PAIRS / threads;
        Thread[] ts = new Thread[threads];
        for (int t = 0; t < threads; t++) {
            ts[t] = new Thread(() -> {
                for (int i = 0; i < perThread; i++) {
                    put.accept(i);
                    take.get();
                }
            });
        }
        long start = System.nanoTime();
        for (Thread t : ts) t.start();
        for (Thread t : ts) {
            try { t.join(); } catch (InterruptedException e) { throw new RuntimeException(e); }
        }
        long elapsed = System.nanoTime() - start;
        return 2.0 * perThread * threads / (elapsed / 1000.0);
    }

    static void row(String name, Consumer<Integer> put, Supplier<Integer> take, int maxThreads) {
        opsPerMicro(maxThreads, put, take); // warm-up: let the JIT compile the hot paths
        StringBuilder line = new StringBuilder(String.format("%-18s", name));
        for (int n = 1; n <= maxThreads; n *= 2) {
            line.append(String.format("%8.1f", opsPerMicro(n, put, take)));
        }
        System.out.println(line);
    }

    public static void main(String[] args) {
        int maxThreads = Math.min(16, Runtime.getRuntime().availableProcessors());
        StringBuilder header = new StringBuilder(String.format("%-18s", "ops/us, threads:"));
        for (int n = 1; n <= maxThreads; n *= 2) header.append(String.format("%8d", n));
        System.out.println(header);
        var ls = new LockedStack<Integer>();
        row("LockedStack", ls::push, ls::pop, maxThreads);
        var ts = new TreiberStack<Integer>();
        row("TreiberStack", ts::push, ts::pop, maxThreads);
        var lq = new LockedQueue<Integer>();
        row("LockedQueue", lq::enqueue, lq::dequeue, maxThreads);
        var ms = new MichaelScottQueue<Integer>();
        row("MichaelScottQueue", ms::enqueue, ms::dequeue, maxThreads);
    }
}
