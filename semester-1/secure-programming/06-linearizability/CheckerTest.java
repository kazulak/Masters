import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CyclicBarrier;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * 1. Hand-written histories with a known answer check the checker itself.
 * 2. Histories recorded from MichaelScottQueue and LockedQueue must all be linearizable.
 * 3. Histories recorded from BrokenQueue must eventually include a non-linearizable one,
 *    which is printed. Exits with status 1 on any unexpected answer.
 */
public final class CheckerTest {
    static final int THREADS = 3, ROUNDS = 2_000;
    static int failures = 0;

    static History.Op op(int thread, String name, Integer arg, Integer result, long inv, long res) {
        return new History.Op(thread, name, arg, result, inv, res);
    }

    static void expect(String what, List<History.Op> history, boolean linearizable) {
        boolean got = LinearizabilityChecker.linearize(history, SequentialSpec.QUEUE) != null;
        System.out.printf("%-58s %s%n", what, got ? "linearizable" : "NOT linearizable");
        if (got != linearizable) failures++;
    }

    interface QueueOps { void enq(int x); Integer deq(); }

    /** Runs THREADS threads that alternate enq and deq on a fresh queue; returns the history. */
    static List<History.Op> record(QueueOps q, int pairs) throws Exception {
        CyclicBarrier start = new CyclicBarrier(THREADS); // line the threads up to overlap
        List<History.Recorder> recorders = new ArrayList<>();
        List<Thread> threads = new ArrayList<>();
        for (int t = 0; t < THREADS; t++) {
            History.Recorder r = new History.Recorder(t);
            recorders.add(r);
            int base = 10 * t;
            threads.add(new Thread(() -> {
                try { start.await(); } catch (Exception e) { throw new RuntimeException(e); }
                for (int i = 0; i < pairs; i++) {
                    int x = base + i;
                    r.call("enq", x, () -> { q.enq(x); return null; });
                    r.call("deq", null, q::deq);
                }
            }));
        }
        for (Thread th : threads) th.start();
        for (Thread th : threads) th.join();
        return History.merge(recorders);
    }

    /** Returns the first non-linearizable history among ROUNDS recorded ones, or null. */
    static List<History.Op> firstViolation(Supplier<QueueOps> fresh, int pairs) throws Exception {
        for (int round = 0; round < ROUNDS; round++) {
            List<History.Op> h = record(fresh.get(), pairs);
            if (LinearizabilityChecker.linearize(h, SequentialSpec.QUEUE) == null) return h;
        }
        return null;
    }

    static <Q> Supplier<QueueOps> adapt(Supplier<Q> make, java.util.function.BiConsumer<Q, Integer> enq,
                                        Function<Q, Integer> deq) {
        return () -> {
            Q q = make.get();
            return new QueueOps() {
                public void enq(int x) { enq.accept(q, x); }
                public Integer deq() { return deq.apply(q); }
            };
        };
    }

    static void expectAllLinearizable(String name, Supplier<QueueOps> fresh) throws Exception {
        List<History.Op> bad = firstViolation(fresh, 3);
        System.out.printf("%-58s %s%n", ROUNDS + " recorded histories of " + name,
                bad == null ? "all linearizable" : "VIOLATION");
        if (bad != null) { System.out.print(History.format(bad)); failures++; }
    }

    public static void main(String[] args) throws Exception {
        // Overlapping enq(1) and deq() -> 1: linearize enq first, inside both intervals.
        expect("enq(1) overlaps deq()->1",
                List.of(op(0, "enq", 1, null, 0, 10), op(1, "deq", null, 1, 5, 15)), true);
        // deq() starts after enq(1) returned, yet finds the queue empty.
        expect("enq(1) returns, then deq()->empty",
                List.of(op(0, "enq", 1, null, 0, 10), op(1, "deq", null, null, 20, 30)), false);
        // Same results, but the operations overlap: deq can be linearized first.
        expect("enq(1) overlaps deq()->empty",
                List.of(op(0, "enq", 1, null, 0, 10), op(1, "deq", null, null, 5, 30)), true);
        // enq(1) precedes enq(2) in real time, so FIFO forbids deq()->2 while 1 is still queued.
        expect("enq(1); enq(2); deq()->2",
                List.of(op(0, "enq", 1, null, 0, 10), op(0, "enq", 2, null, 20, 30),
                        op(1, "deq", null, 2, 40, 50)), false);
        // Concurrent enqueues have no real-time order: either may be first.
        expect("enq(1) overlaps enq(2); deq()->2",
                List.of(op(0, "enq", 1, null, 0, 30), op(1, "enq", 2, null, 10, 20),
                        op(2, "deq", null, 2, 40, 50)), true);

        var ms = adapt(MichaelScottQueue<Integer>::new, MichaelScottQueue::enqueue, MichaelScottQueue::dequeue);
        var locked = adapt(LockedQueue<Integer>::new, LockedQueue::enqueue, LockedQueue::dequeue);
        var broken = adapt(BrokenQueue<Integer>::new, BrokenQueue::enqueue, BrokenQueue::dequeue);

        expectAllLinearizable("MichaelScottQueue", ms);
        expectAllLinearizable("LockedQueue", locked);

        // One enq-deq pair per thread keeps the printed counterexample short.
        List<History.Op> bad = firstViolation(broken, 1);
        if (bad == null) {
            System.out.println("BrokenQueue: no violation in " + ROUNDS + " rounds (expected one)");
            failures++;
        } else {
            System.out.println("BrokenQueue: a non-linearizable history (times in microseconds):");
            System.out.print(History.format(bad));
        }

        if (failures > 0) {
            System.out.println("FAIL: " + failures + " unexpected answer(s)");
            System.exit(1);
        }
        System.out.println("OK");
    }
}
