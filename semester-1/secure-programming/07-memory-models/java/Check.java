import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Tests that assert only what the Java memory model guarantees: the correct variants never show
 * the forbidden outcome. The weak variants are allowed, not required, to misbehave, so they are
 * only demonstrated by Main. Exits with status 1 on any failure.
 */
public final class Check {
    static final int BATCHES = 1000;
    private static boolean ok = true;

    public static void main(String[] args) throws Exception {
        never("SB with volatile fields never gives r1=r2=0",
                new StoreBuffering.Volatile(), StoreBuffering.FORBIDDEN);
        never("MP with a volatile flag never sees the flag without the data",
                new MessagePassing.VolatileFlag(), MessagePassing.FORBIDDEN);
        never("a volatile reference publishes a fully constructed object",
                new DoubleCheckedLocking.VolatilePublication(), DoubleCheckedLocking.FORBIDDEN);
        never("a final field is visible through a racy reference",
                new DoubleCheckedLocking.FinalFieldPublication(), DoubleCheckedLocking.FORBIDDEN);

        report("a volatile stop flag is seen by a spinning worker", Hoisting.volatileStops());
        report("DCL with volatile returns one fully constructed instance",
                singleInstance(DoubleCheckedLocking.Fixed::get));
        report("the holder idiom returns one fully constructed instance",
                singleInstance(DoubleCheckedLocking.Holder::get));

        // Sanity check of the harness: the actors really overlap, otherwise "never" proves nothing.
        long[] sb = Harness.run(new StoreBuffering.Volatile(), BATCHES);
        report("the harness interleaves actors (SB saw both r1=1 r2=1 and a one-sided outcome)",
                sb[3] > 0 && sb[1] + sb[2] > 0);

        if (!ok) System.exit(1);
    }

    private static void never(String name, Harness.Test test, int forbidden) {
        long[] counts = Harness.run(test, BATCHES);
        report(name + " (" + counts[forbidden] + " times)", counts[forbidden] == 0);
    }

    /** Many threads race to get the singleton; all must see the same instance with value 42. */
    private static boolean singleInstance(java.util.function.Supplier<DoubleCheckedLocking.Helper> get)
            throws InterruptedException {
        Set<DoubleCheckedLocking.Helper> seen = ConcurrentHashMap.newKeySet();
        Set<Integer> values = ConcurrentHashMap.newKeySet();
        Thread[] threads = new Thread[8];
        for (int t = 0; t < threads.length; t++) {
            threads[t] = new Thread(() -> {
                DoubleCheckedLocking.Helper h = get.get();
                seen.add(h);
                values.add(h.value);
            });
            threads[t].start();
        }
        for (Thread t : threads) t.join();
        return seen.size() == 1 && values.equals(Set.of(42));
    }

    private static void report(String name, boolean passed) {
        System.out.println((passed ? "ok   " : "FAIL ") + name);
        ok &= passed;
    }
}
