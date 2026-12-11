import java.rmi.registry.LocateRegistry;
import java.util.ArrayList;
import java.util.List;

/**
 * Starts THREADS producer threads; thread p puts p * 1000 + 1 .. p * 1000 + ITEMS.
 *
 *   java Producers HOST PORT [THREADS] [ITEMS]     defaults: 3 threads, 100 items
 */
public final class Producers {
    public static void main(String[] args) throws Exception {
        RemoteBuffer buffer = (RemoteBuffer) LocateRegistry
                .getRegistry(args[0], Integer.parseInt(args[1])).lookup("Buffer");
        int threads = args.length > 2 ? Integer.parseInt(args[2]) : 3;
        int items = args.length > 3 ? Integer.parseInt(args[3]) : 100;
        List<Thread> started = new ArrayList<>();
        for (int p = 1; p <= threads; p++) {
            int base = p * 1000;
            started.add(Thread.ofPlatform().start(() -> {
                try {
                    for (int i = 1; i <= items; i++) buffer.put(base + i);
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            }));
        }
        for (Thread t : started) t.join();
    }
}
