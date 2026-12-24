import java.util.concurrent.atomic.AtomicInteger;

/**
 * A minimal litmus-test runner in the style of jcstress. Two actor threads run over the same batch
 * of fresh state objects, index by index, released together by a spin barrier so that actor 1 and
 * actor 2 touch the same object at roughly the same moment. One sample per index, counted by outcome.
 */
final class Harness {
    /** One litmus test: two actors on state slot i, and the observed outcome of slot i as a small int. */
    interface Test {
        void reset(int size);
        void actor1(int i);
        void actor2(int i);
        int outcome(int i);
        String[] outcomeNames();
    }

    static final int BATCH = 1024;

    /** Runs the test for the given number of batches and returns how often each outcome was seen. */
    static long[] run(Test test, int batches) {
        long[] counts = new long[test.outcomeNames().length];
        AtomicInteger arrived = new AtomicInteger();
        test.reset(BATCH);
        Thread second = new Thread(() -> {
            for (int b = 0; b < batches; b++) {
                await(arrived, 2 * b);
                for (int i = 0; i < BATCH; i++) test.actor2(i);
                await(arrived, 2 * b + 1);
            }
        });
        second.start();
        for (int b = 0; b < batches; b++) {
            await(arrived, 2 * b);
            for (int i = 0; i < BATCH; i++) test.actor1(i);
            await(arrived, 2 * b + 1);
            // Both actors are past the barrier: the barrier's atomic operations order their writes
            // before these reads, so counting here is race-free.
            for (int i = 0; i < BATCH; i++) counts[test.outcome(i)]++;
            test.reset(BATCH);
        }
        try {
            second.join();
        } catch (InterruptedException e) {
            throw new IllegalStateException(e);
        }
        return counts;
    }

    /** Spin barrier for two threads: phase p completes once 2 * (p + 1) arrivals have happened. */
    private static void await(AtomicInteger arrived, int phase) {
        arrived.incrementAndGet();
        while (arrived.get() < 2 * (phase + 1)) Thread.onSpinWait();
    }

    static String format(Test test, long[] counts) {
        StringBuilder sb = new StringBuilder();
        String[] names = test.outcomeNames();
        for (int k = 0; k < counts.length; k++)
            sb.append(String.format("    %-22s %,12d%n", names[k], counts[k]));
        return sb.toString();
    }
}
