import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ThreadLocalRandom;

/**
 * Throughput of random transfers: the STM against one coarse lock around the whole bank.
 * Both are correct; the lock serialises every transfer, the STM runs them in parallel and
 * pays for it with logging, validation and aborts. Numbers depend on the machine: run it.
 */
public final class Bench {
    /** The comparison point: correct, simple, and one transfer at a time. */
    static final class LockBank {
        final int[] balance;
        LockBank(int n, int initial) { balance = new int[n]; java.util.Arrays.fill(balance, initial); }
        synchronized void transfer(int from, int to, int amount) {
            balance[from] -= amount;
            balance[to] += amount;
        }
        synchronized int total() { return java.util.Arrays.stream(balance).sum(); }
    }

    interface Transfer { void run(int from, int to, int amount); }

    static final int PER_THREAD = 200_000;

    public static void main(String[] args) throws InterruptedException {
        int[] threadCounts = {1, 2, 4, 8};
        System.out.printf("%d transfers per thread, %d hardware threads%n",
                PER_THREAD, Runtime.getRuntime().availableProcessors());
        System.out.printf("%-9s %-8s %14s %14s %12s%n", "accounts", "threads", "lock ops/ms", "stm ops/ms", "stm aborts");
        for (int accounts : new int[] {4, 1024}) {
            for (int threads : threadCounts) {
                LockBank bank = new LockBank(accounts, 1000);
                Stm stm = new Stm();
                List<TVar<Integer>> acc = new ArrayList<>();
                for (int i = 0; i < accounts; i++) acc.add(new TVar<>(1000));
                Transfer stmTransfer = (f, t, a) -> stm.atomic(() -> {
                    acc.get(f).set(acc.get(f).get() - a);
                    acc.get(t).set(acc.get(t).get() + a);
                    return null;
                });
                measure(accounts, threads, bank::transfer);  // warm-up, discarded
                measure(accounts, threads, stmTransfer);
                long aborts0 = stm.aborts();
                double lock = measure(accounts, threads, bank::transfer);
                double tm = measure(accounts, threads, stmTransfer);
                int stmTotal = stm.atomic(() -> acc.stream().mapToInt(TVar::get).sum());
                if (bank.total() != accounts * 1000 || stmTotal != accounts * 1000)
                    throw new AssertionError("total changed");
                System.out.printf("%-9d %-8d %14.0f %14.0f %12d%n",
                        accounts, threads, lock, tm, stm.aborts() - aborts0);
            }
        }
    }

    /** Runs PER_THREAD random transfers on each of `threads` threads; returns transfers per ms. */
    static double measure(int accounts, int threads, Transfer op) throws InterruptedException {
        List<Thread> ts = new ArrayList<>();
        long start = System.nanoTime();
        for (int i = 0; i < threads; i++) {
            ts.add(Thread.ofPlatform().start(() -> {
                ThreadLocalRandom r = ThreadLocalRandom.current();
                for (int k = 0; k < PER_THREAD; k++) {
                    int from = r.nextInt(accounts), to = r.nextInt(accounts - 1);
                    if (to >= from) to++; // distinct accounts
                    op.run(from, to, r.nextInt(1, 50));
                }
            }));
        }
        for (Thread t : ts) t.join();
        return (double) threads * PER_THREAD / ((System.nanoTime() - start) / 1e6);
    }
}
