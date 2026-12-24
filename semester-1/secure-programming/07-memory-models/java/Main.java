/** Runs every litmus test, weak and correct variants, and prints how often each outcome appeared. */
public final class Main {
    static final int BATCHES = 2000; // x 1024 samples per test

    public static void main(String[] args) throws InterruptedException {
        show("SB, plain fields", new StoreBuffering.Plain());
        show("SB, volatile fields", new StoreBuffering.Volatile());
        show("MP, plain fields", new MessagePassing.Plain());
        show("MP, volatile flag", new MessagePassing.VolatileFlag());
        show("Publication, plain reference", new DoubleCheckedLocking.UnsafePublication());
        show("Publication, volatile reference", new DoubleCheckedLocking.VolatilePublication());
        show("Publication, final field", new DoubleCheckedLocking.FinalFieldPublication());

        System.out.println("Visibility, volatile flag: worker "
                + (Hoisting.volatileStops() ? "stopped" : "did NOT stop"));
        // Last, because a hoisted loop keeps one core busy until the JVM exits.
        System.out.println("Visibility, plain flag:    worker "
                + (Hoisting.plainStops() ? "stopped" : "did NOT stop within "
                + Hoisting.TIMEOUT_MS + " ms (the JIT hoisted the read)"));
    }

    private static void show(String title, Harness.Test test) {
        long[] counts = Harness.run(test, BATCHES);
        System.out.println(title + ":");
        System.out.print(Harness.format(test, counts));
    }
}
