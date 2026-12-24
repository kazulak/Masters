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
