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

        report("a volatile stop flag is seen by a spinning worker", Hoisting.volatileStops());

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

    private static void report(String name, boolean passed) {
        System.out.println((passed ? "ok   " : "FAIL ") + name);
        ok &= passed;
    }
}
