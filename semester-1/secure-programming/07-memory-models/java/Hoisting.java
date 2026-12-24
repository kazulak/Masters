/**
 * Visibility: a worker spins until another thread sets a stop flag.
 *
 * With a plain field the loop contains no synchronization, so the JIT may read the flag once and
 * turn   while (!stop) {}   into   if (!stop) while (true) {}   (loop-invariant hoisting). That is
 * a legal transformation of a racy program, and HotSpot's C2 compiler really does it. With a
 * volatile field every iteration must perform a fresh read, and the write becomes visible.
 *
 * The demo is bounded: the main thread waits at most TIMEOUT_MS for the worker and reports instead
 * of hanging. A worker that never stops is a daemon thread, so it does not keep the JVM alive.
 */
final class Hoisting {
    static final long TIMEOUT_MS = 2000;

    static final class PlainFlag { boolean stop; }
    static final class VolatileFlag { volatile boolean stop; }

    /** Returns true if the worker noticed the flag within the timeout. */
    static boolean plainStops() throws InterruptedException {
        PlainFlag f = new PlainFlag();
        return stops(() -> { while (!f.stop) { } }, () -> f.stop = true);
    }

    static boolean volatileStops() throws InterruptedException {
        VolatileFlag f = new VolatileFlag();
        return stops(() -> { while (!f.stop) { } }, () -> f.stop = true);
    }

    private static boolean stops(Runnable spin, Runnable setFlag) throws InterruptedException {
        Thread worker = new Thread(spin);
        worker.setDaemon(true);
        worker.start();
        Thread.sleep(300); // let the loop run long enough to be JIT-compiled
        setFlag.run();
        worker.join(TIMEOUT_MS);
        return !worker.isAlive();
    }
}
