import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CyclicBarrier;

/**
 * 1. Stress: each thread owns the keys congruent to its index mod THREADS and adds and removes
 *    them at random. Neighbouring keys belong to different threads, so CASes on adjacent nodes
 *    race, but each key has one writer, so every return value and the final contents are known.
 * 2. Recorded histories of HarrisListSet on three shared keys must all be linearizable.
 * Exits with status 1 if HarrisListSet fails. NaiveListSet is expected to fail part 1.
 */
public final class ListSetTest {
    static final int THREADS = 4, KEYS = 64, OPS = 200_000, ROUNDS = 1_000;

    /** Returns the number of wrong return values plus wrong final memberships. */
    static int stress(String name, IntSet set) throws InterruptedException {
        int[] wrong = new int[THREADS + 1];
        boolean[] present = new boolean[KEYS]; // entry k is touched only by thread k % THREADS
        List<Thread> threads = new ArrayList<>();
        for (int t = 0; t < THREADS; t++) {
            int me = t;
            threads.add(new Thread(() -> {
                Random rnd = new Random(me);
                for (int i = 0; i < OPS; i++) {
                    int key = rnd.nextInt(KEYS / THREADS) * THREADS + me;
                    boolean add = rnd.nextBoolean();
                    boolean got = add ? set.add(key) : set.remove(key);
                    boolean correct = add ? !present[key] : present[key];
                    if (got != correct) wrong[me]++;
                    present[key] = add;
                }
            }));
        }
        threads.forEach(Thread::start);
        for (Thread th : threads) th.join();
        for (int k = 0; k < KEYS; k++) if (set.contains(k) != present[k]) wrong[THREADS]++;
        int total = 0;
        for (int w : wrong) total += w;
        System.out.printf("%-30s wrong results or final memberships: %d%n", name, total);
        return total;
    }

    /** Three threads, four random operations each on keys 1..3 of a fresh HarrisListSet. */
    static List<History.Op> record(long seed) throws Exception {
        HarrisListSet set = new HarrisListSet();
        CyclicBarrier start = new CyclicBarrier(3);
        List<History.Recorder> recorders = new ArrayList<>();
        List<Thread> threads = new ArrayList<>();
        for (int t = 0; t < 3; t++) {
            History.Recorder r = new History.Recorder(t);
            recorders.add(r);
            Random rnd = new Random(seed * 3 + t);
            threads.add(new Thread(() -> {
                try { start.await(); } catch (Exception e) { throw new RuntimeException(e); }
                for (int i = 0; i < 4; i++) {
                    int key = 1 + rnd.nextInt(3);
                    switch (rnd.nextInt(3)) {
                        case 0 -> r.call("add", key, () -> set.add(key) ? 1 : 0);
                        case 1 -> r.call("remove", key, () -> set.remove(key) ? 1 : 0);
                        default -> r.call("contains", key, () -> set.contains(key) ? 1 : 0);
                    }
                }
            }));
        }
        for (Thread th : threads) th.start();
        for (Thread th : threads) th.join();
        return History.merge(recorders);
    }

    public static void main(String[] args) throws Exception {
        int failures = stress("HarrisListSet", new HarrisListSet());
        if (stress("NaiveListSet (broken)", new NaiveListSet()) == 0) {
            System.out.println("  NaiveListSet survived this run; with one core the window rarely opens");
        }
        for (int round = 0; round < ROUNDS; round++) {
            List<History.Op> h = record(round);
            if (LinearizabilityChecker.linearize(h, SequentialSpec.SET) == null) {
                System.out.println("HarrisListSet produced a non-linearizable history:");
                System.out.print(History.format(h));
                failures++;
                break;
            }
        }
        System.out.println(failures == 0 ? ROUNDS + " recorded HarrisListSet histories linearizable\nOK" : "FAIL");
        System.exit(failures > 0 ? 1 : 0);
    }
}
