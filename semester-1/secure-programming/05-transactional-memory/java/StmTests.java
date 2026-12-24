import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.atomic.AtomicLong;

/** Plain-Java tests: exit code 0 if all pass, 1 otherwise. */
public final class StmTests {
    static final int ACCOUNTS = 4;     // few accounts: many conflicts
    static final int THREADS = 8;
    static final int TRANSFERS = 20_000;
    static final int INITIAL = 1_000;
    static int failures = 0;

    public static void main(String[] args) throws Exception {
        transfersKeepTotal();
        snapshotsSeeConsistentTotal();
        boundedBufferDeliversEverything();
        transactionsCompose();
        brokenCommitLosesMoney();
        System.out.println(failures == 0 ? "ALL PASSED" : failures + " FAILED");
        System.exit(failures == 0 ? 0 : 1);
    }

    static void check(boolean ok, String name, String detail) {
        System.out.printf("%s %s: %s%n", ok ? "PASS" : "FAIL", name, detail);
        if (!ok) failures++;
    }

    static void transfer(Stm stm, List<TVar<Integer>> acc, int from, int to, int amount) {
        stm.atomic(() -> {
            acc.get(from).set(acc.get(from).get() - amount);
            acc.get(to).set(acc.get(to).get() + amount);
            return null;
        });
    }

    static int total(Stm stm, List<TVar<Integer>> acc) {
        return stm.atomic(() -> acc.stream().mapToInt(TVar::get).sum());
    }

    static List<TVar<Integer>> accounts() {
        List<TVar<Integer>> acc = new ArrayList<>();
        for (int i = 0; i < ACCOUNTS; i++) acc.add(new TVar<>(INITIAL));
        return acc;
    }

    /** Runs THREADS threads each doing TRANSFERS random transfers; returns the final total. */
    static int runTransfers(Stm stm, List<TVar<Integer>> acc) throws InterruptedException {
        runAll(THREADS, () -> {
            ThreadLocalRandom r = ThreadLocalRandom.current();
            for (int i = 0; i < TRANSFERS; i++) {
                int from = r.nextInt(ACCOUNTS), to = r.nextInt(ACCOUNTS);
                if (from != to) transfer(stm, acc, from, to, r.nextInt(1, 50));
            }
        });
        return total(stm, acc);
    }

    static void transfersKeepTotal() throws InterruptedException {
        Stm stm = new Stm();
        int total = runTransfers(stm, accounts());
        check(total == ACCOUNTS * INITIAL, "transfers keep the total",
                "total=" + total + ", aborts=" + stm.aborts());
    }

    /** A reader transaction never sees money in flight, even while transfers run. */
    static void snapshotsSeeConsistentTotal() throws InterruptedException {
        Stm stm = new Stm();
        List<TVar<Integer>> acc = accounts();
        AtomicLong bad = new AtomicLong(), samples = new AtomicLong();
        Thread auditor = new Thread(() -> {
            while (!Thread.currentThread().isInterrupted()) {
                if (total(stm, acc) != ACCOUNTS * INITIAL) bad.incrementAndGet();
                samples.incrementAndGet();
            }
        });
        auditor.start();
        runTransfers(stm, acc);
        auditor.interrupt();
        auditor.join();
        check(bad.get() == 0, "snapshots see a constant total",
                samples.get() + " snapshots, " + bad.get() + " inconsistent");
    }

    static void boundedBufferDeliversEverything() throws InterruptedException {
        Stm stm = new Stm();
        BoundedBuffer<Integer> buf = new BoundedBuffer<>(stm, 4);
        int perProducer = 5_000, producers = 3;
        AtomicLong consumed = new AtomicLong();
        List<Runnable> work = new ArrayList<>();
        for (int p = 0; p < producers; p++)
            work.add(() -> { for (int i = 1; i <= perProducer; i++) buf.put(i); });
        // Consumers take exactly as many items as are produced, so they block on an empty
        // buffer and producers block on a full one many times during the run.
        for (int c = 0; c < producers; c++)
            work.add(() -> { for (int i = 0; i < perProducer; i++) consumed.addAndGet(buf.take()); });
        runEach(work);
        long expected = (long) producers * perProducer * (perProducer + 1) / 2;
        check(consumed.get() == expected, "CCR bounded buffer",
                "consumed sum=" + consumed.get() + ", expected=" + expected + ", aborts=" + stm.aborts());
    }

    /** Two buffer operations in one atomic block: the move is all-or-nothing. */
    static void transactionsCompose() {
        Stm stm = new Stm();
        BoundedBuffer<Integer> a = new BoundedBuffer<>(stm, 2), b = new BoundedBuffer<>(stm, 1);
        a.put(1);
        a.put(2);
        stm.atomic(() -> { b.put(a.take()); return null; }); // moves 1
        // A second move would block on full b *after* taking from a. The whole transaction
        // retries instead, so whatever the timing, a still holds 2 until b is drained.
        Thread mover = new Thread(() -> stm.atomic(() -> { b.put(a.take()); return null; }));
        mover.start();
        try { Thread.sleep(100); } catch (InterruptedException e) { throw new RuntimeException(e); }
        int sizeOfAWhileBlocked = a.size();
        int firstOut = b.take();
        try { mover.join(); } catch (InterruptedException e) { throw new RuntimeException(e); }
        int secondOut = b.take();
        check(sizeOfAWhileBlocked == 1 && firstOut == 1 && secondOut == 2, "composed take+put",
                "a kept " + sizeOfAWhileBlocked + " item while blocked, b delivered "
                        + firstOut + " then " + secondOut);
    }

    /** Without read-set validation two transfers can both read a balance and both write it. */
    static void brokenCommitLosesMoney() throws InterruptedException {
        int rounds = 20;
        for (int round = 1; round <= rounds; round++) {
            int total = runTransfers(new Stm(false), accounts());
            if (total != ACCOUNTS * INITIAL) {
                check(true, "broken commit is detected", "round " + round + ": total=" + total
                        + " instead of " + ACCOUNTS * INITIAL);
                return;
            }
        }
        // Lost updates need two transactions to overlap; on a single core this may not happen.
        check(false, "broken commit is detected", "no lost update in " + rounds + " rounds");
    }

    static void runAll(int n, Runnable task) throws InterruptedException {
        List<Runnable> tasks = new ArrayList<>();
        for (int i = 0; i < n; i++) tasks.add(task);
        runEach(tasks);
    }

    static void runEach(List<Runnable> tasks) throws InterruptedException {
        List<Thread> threads = new ArrayList<>();
        for (Runnable t : tasks) threads.add(Thread.ofPlatform().start(t));
        for (Thread t : threads) t.join();
    }
}
