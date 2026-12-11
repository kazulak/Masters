import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;

/**
 * Runs the same four short tasks on each kind of executor and prints which
 * thread ran each task. The tasks only sleep, so nothing can block forever.
 */
public final class ExecutorTour {
    public static void main(String[] args) throws Exception {
        run("single thread", Executors.newSingleThreadExecutor());
        run("fixed pool of 2", Executors.newFixedThreadPool(2));
        run("cached pool", Executors.newCachedThreadPool());
        run("work-stealing pool", Executors.newWorkStealingPool());
        run("virtual thread per task", Executors.newVirtualThreadPerTaskExecutor());
        scheduled();
    }

    static void run(String name, ExecutorService pool) throws Exception {
        System.out.println(name + ":");
        try (pool) {
            List<Callable<String>> tasks = new ArrayList<>();
            for (int i = 1; i <= 4; i++) {
                int id = i;
                tasks.add(() -> {
                    Thread.sleep(50L * id);
                    return "  task " + id + " ran on " + describe(Thread.currentThread());
                });
            }
            for (var result : pool.invokeAll(tasks, 5, TimeUnit.SECONDS)) {
                System.out.println(result.get());
            }
        }
    }

    static void scheduled() throws Exception {
        System.out.println("scheduled pool:");
        try (ScheduledExecutorService pool = Executors.newScheduledThreadPool(1)) {
            long start = System.nanoTime();
            ScheduledFuture<?> tick = pool.scheduleAtFixedRate(() ->
                    System.out.printf("  tick at %d ms%n", (System.nanoTime() - start) / 1_000_000),
                    0, 100, TimeUnit.MILLISECONDS);
            pool.schedule(() -> tick.cancel(false), 350, TimeUnit.MILLISECONDS).get();
        }
    }

    static String describe(Thread t) {
        return t.isVirtual() ? "a virtual thread" : t.getName();
    }
}
