import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;
import java.util.function.Supplier;

/**
 * Every thread alternates put and take on one shared structure. Afterwards the remainder is
 * drained and every value must have been taken exactly once: nothing lost, nothing duplicated.
 * For queues it also checks FIFO per producer: one consumer must see one producer's values in
 * the order they were enqueued. Exits with status 1 if a correct structure fails.
 */
public final class StressTest {
    static final int THREADS = 4;
    static final int PER_THREAD = 200_000;

    /** Returns the number of lost plus duplicated values (0 means correct). */
    static int run(String name, Consumer<Integer> put, Supplier<Integer> take, boolean fifo) {
        List<List<Integer>> taken = new ArrayList<>();
        List<Thread> threads = new ArrayList<>();
        for (int t = 0; t < THREADS; t++) {
            List<Integer> mine = new ArrayList<>();
            taken.add(mine);
            int base = t * PER_THREAD;
            threads.add(new Thread(() -> {
                for (int i = 0; i < PER_THREAD; i++) {
                    put.accept(base + i);
                    Integer v = take.get();
                    if (v != null) mine.add(v);
                }
            }));
        }
        threads.forEach(Thread::start);
        for (Thread th : threads) {
            try { th.join(); } catch (InterruptedException e) { throw new RuntimeException(e); }
        }
        List<Integer> rest = new ArrayList<>();
        for (Integer v; (v = take.get()) != null; ) rest.add(v);
        taken.add(rest);

        int[] seen = new int[THREADS * PER_THREAD];
        int fifoViolations = 0;
        for (List<Integer> list : taken) {
            int[] lastFrom = new int[THREADS];
            java.util.Arrays.fill(lastFrom, -1);
            for (int v : list) {
                seen[v]++;
                int producer = v / PER_THREAD;
                if (v <= lastFrom[producer]) fifoViolations++;
                lastFrom[producer] = v;
            }
        }
        int lost = 0, duplicated = 0;
        for (int c : seen) {
            if (c == 0) lost++;
            if (c > 1) duplicated += c - 1;
        }
        String extra = fifo ? ", FIFO violations " + fifoViolations : "";
        System.out.printf("%-20s lost %d, duplicated %d%s%n", name, lost, duplicated, extra);
        return lost + duplicated + (fifo ? fifoViolations : 0);
    }

    public static void main(String[] args) {
        int failures = 0;
        var treiber = new TreiberStack<Integer>();
        failures += run("TreiberStack", treiber::push, treiber::pop, false);
        var lockedStack = new LockedStack<Integer>();
        failures += run("LockedStack", lockedStack::push, lockedStack::pop, false);
        var ms = new MichaelScottQueue<Integer>();
        failures += run("MichaelScottQueue", ms::enqueue, ms::dequeue, true);
        var lockedQueue = new LockedQueue<Integer>();
        failures += run("LockedQueue", lockedQueue::enqueue, lockedQueue::dequeue, true);

        // The broken variant is expected to lose or duplicate values. It is a demonstration,
        // not a gate: on a single core the race may never fire.
        var racy = new RacyStack<Integer>();
        if (run("RacyStack (broken)", racy::push, racy::pop, false) == 0) {
            System.out.println("  RacyStack survived this run; with one core the window rarely opens");
        }

        if (failures > 0) {
            System.out.println("FAIL: a correct structure lost, duplicated or reordered values");
            System.exit(1);
        }
        System.out.println("OK");
    }
}
