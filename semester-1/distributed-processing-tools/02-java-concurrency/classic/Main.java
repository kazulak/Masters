import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * Producers and consumers as plain Thread objects sharing a MonitorBuffer.
 *
 * Usage: java Main [producers] [consumers] [items per producer] [capacity]
 *
 * Producer p puts p * 1_000_000 + 1 .. p * 1_000_000 + items. After the
 * producers finish, main puts one STOP value per consumer. The program checks
 * that every value was consumed exactly once and exits 1 if not.
 */
public final class Main {
    static final int STOP = -1;

    public static void main(String[] args) throws InterruptedException {
        int producers = arg(args, 0, 3), consumers = arg(args, 1, 3);
        int items = arg(args, 2, 1000), capacity = arg(args, 3, 10);
        Buffer buffer = new MonitorBuffer(capacity);
        ConcurrentLinkedQueue<Integer> consumed = new ConcurrentLinkedQueue<>();

        List<Thread> producerThreads = new ArrayList<>();
        for (int p = 1; p <= producers; p++) {
            int base = p * 1_000_000;
            producerThreads.add(Thread.ofPlatform().name("producer-" + p).start(() -> {
                try {
                    for (int i = 1; i <= items; i++) buffer.put(base + i);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }));
        }
        List<Thread> consumerThreads = new ArrayList<>();
        for (int c = 1; c <= consumers; c++) {
            consumerThreads.add(Thread.ofPlatform().name("consumer-" + c).start(() -> {
                try {
                    for (int v; (v = buffer.get()) != STOP; ) consumed.add(v);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }));
        }

        for (Thread t : producerThreads) t.join();
        for (int c = 0; c < consumers; c++) buffer.put(STOP);
        for (Thread t : consumerThreads) t.join();

        System.exit(Check.report(consumed, producers, items) ? 0 : 1);
    }

    static int arg(String[] args, int i, int fallback) {
        return args.length > i ? Integer.parseInt(args[i]) : fallback;
    }
}
