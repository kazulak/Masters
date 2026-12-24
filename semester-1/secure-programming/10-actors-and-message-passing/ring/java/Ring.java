// Armstrong's process ring with Java threads: N threads connected by
// SynchronousQueues (a rendezvous, like an unbuffered Go channel) pass a
// token around the ring M times, once with platform threads and once with
// virtual threads.
// Usage: java Ring.java 1000 10000 100000
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.SynchronousQueue;

public class Ring {
    static final int ROUNDS = 10;
    static final int STOP = -1;
    // Each platform thread is an OS thread with its own stack (1 MB reserved by
    // default) and kernel bookkeeping. 100 000 of them hit per-user and
    // container thread limits (ulimit -u, cgroup pids.max) or exhaust memory,
    // so they stop here. Past such a limit start() throws OutOfMemoryError:
    // "unable to create native thread".
    static final int PLATFORM_CAP = 10_000;

    record Result(long spawnNanos, long passNanos, int hops) {}

    static Result run(int n, int m, Thread.Builder builder) throws InterruptedException {
        int total = n * m;
        SynchronousQueue<Integer> done = new SynchronousQueue<>();
        List<SynchronousQueue<Integer>> queues = new ArrayList<>(n);
        List<Thread> threads = new ArrayList<>(n);

        long t0 = System.nanoTime();
        for (int i = 0; i < n; i++) queues.add(new SynchronousQueue<>());
        for (int i = 0; i < n; i++) {
            SynchronousQueue<Integer> in = queues.get(i), out = queues.get((i + 1) % n);
            boolean last = i == n - 1;
            threads.add(builder.start(() -> {
                try {
                    while (true) {
                        int token = in.take();
                        if (token == STOP) {
                            // Shutdown cascades; the last thread would hand STOP
                            // back to the first one, which has already left.
                            if (!last) out.put(STOP);
                            return;
                        }
                        if (token + 1 == total) done.put(token + 1);
                        else out.put(token + 1);
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }));
        }
        long t1 = System.nanoTime();
        queues.get(0).put(0);
        int hops = done.take();
        long t2 = System.nanoTime();
        queues.get(0).put(STOP);
        for (Thread t : threads) t.join();
        return new Result(t1 - t0, t2 - t1, hops);
    }

    static void report(String kind, int n, Thread.Builder builder) throws InterruptedException {
        Result r = run(n, ROUNDS, builder);
        if (r.hops() != n * ROUNDS) { // correctness check
            System.err.printf("wrong count: %d, want %d%n", r.hops(), n * ROUNDS);
            System.exit(1);
        }
        System.out.printf("java    %-10s %8d %10.1f %14.2f %12.1f%n", kind, n,
                r.spawnNanos() / 1e6, r.spawnNanos() / 1e3 / n, (double) r.passNanos() / r.hops());
    }

    // Platform threads are daemons so that an error in main ends the JVM
    // instead of leaving the started threads blocked forever (virtual threads
    // are always daemons).
    public static void main(String[] args) throws InterruptedException {
        System.out.printf("java    %-10s %8s %10s %14s %12s%n", "", "N", "spawn ms", "us/process", "ns/message");
        // Warm-up, not reported: class loading and JIT compilation would
        // otherwise be charged to the first measurement.
        run(1000, 1, Thread.ofPlatform().daemon(true));
        run(1000, 1, Thread.ofVirtual());
        for (String arg : args) {
            int n = Integer.parseInt(arg);
            if (n < 2) throw new IllegalArgumentException("N >= 2"); // N = 1 hands the token to itself
            if (n <= PLATFORM_CAP) report("platform", n, Thread.ofPlatform().daemon(true));
            else System.out.printf("java    %-10s %8d    skipped (above PLATFORM_CAP)%n", "platform", n);
            report("virtual", n, Thread.ofVirtual());
        }
    }
}
