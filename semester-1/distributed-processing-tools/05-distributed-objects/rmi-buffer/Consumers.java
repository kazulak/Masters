import java.rmi.registry.LocateRegistry;
import java.util.ArrayList;
import java.util.List;

/**
 * Starts THREADS consumer threads that take ITEMS values each and print them,
 * one per line.
 *
 *   java Consumers HOST PORT [THREADS] [ITEMS]     defaults: 3 threads, 100 items
 */
public final class Consumers {
    public static void main(String[] args) throws Exception {
        RemoteBuffer buffer = (RemoteBuffer) LocateRegistry
                .getRegistry(args[0], Integer.parseInt(args[1])).lookup("Buffer");
        int threads = args.length > 2 ? Integer.parseInt(args[2]) : 3;
        int items = args.length > 3 ? Integer.parseInt(args[3]) : 100;
        List<Thread> started = new ArrayList<>();
        for (int c = 1; c <= threads; c++) {
            started.add(Thread.ofPlatform().start(() -> {
                try {
                    for (int i = 0; i < items; i++) {
                        int v = buffer.get();
                        synchronized (System.out) { System.out.println(v); }
                    }
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            }));
        }
        for (Thread t : started) t.join();
    }
}
