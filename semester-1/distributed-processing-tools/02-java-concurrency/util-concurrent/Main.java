import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * The same producer-consumer problem with java.util.concurrent: an
 * ArrayBlockingQueue replaces the hand-written monitor, and tasks run on an
 * ExecutorService instead of hand-made threads.
 *
 * Usage: java Main [fixed|cached|virtual] [producers] [consumers] [items] [capacity]
 *
 * A fixed pool must have a thread for every task: a consumer that is queued
 * behind blocked producers would never run, and the program would deadlock.
 */
public final class Main {
    static final int STOP = -1;

    public static void main(String[] args) throws Exception {
        String kind = args.length > 0 ? args[0] : "fixed";
        int producers = arg(args, 1, 3), consumers = arg(args, 2, 3);
        int items = arg(args, 3, 1000), capacity = arg(args, 4, 10);

        BlockingQueue<Integer> queue = new ArrayBlockingQueue<>(capacity);
        ConcurrentLinkedQueue<Integer> consumed = new ConcurrentLinkedQueue<>();

        try (ExecutorService pool = switch (kind) {
            case "fixed" -> Executors.newFixedThreadPool(producers + consumers);
            case "cached" -> Executors.newCachedThreadPool();
            case "virtual" -> Executors.newVirtualThreadPerTaskExecutor();
            default -> throw new IllegalArgumentException("unknown executor: " + kind);
        }) {
            List<Future<?>> consumerTasks = new ArrayList<>();
            for (int c = 0; c < consumers; c++) {
                consumerTasks.add(pool.submit((Callable<Void>) () -> {
                    for (int v; (v = queue.take()) != STOP; ) consumed.add(v);
                    return null;
                }));
            }
            List<Future<?>> producerTasks = new ArrayList<>();
            for (int p = 1; p <= producers; p++) {
                int base = p * 1_000_000;
                producerTasks.add(pool.submit((Callable<Void>) () -> {
                    for (int i = 1; i <= items; i++) queue.put(base + i);
                    return null;
                }));
            }
            for (Future<?> f : producerTasks) f.get();      // rethrows a task's exception
            for (int c = 0; c < consumers; c++) queue.put(STOP);
            for (Future<?> f : consumerTasks) f.get();
        }                                                   // close() shuts the pool down

        System.out.print(kind + " ");
        System.exit(Check.report(consumed, producers, items) ? 0 : 1);
    }

    static int arg(String[] args, int i, int fallback) {
        return args.length > i ? Integer.parseInt(args[i]) : fallback;
    }
}
