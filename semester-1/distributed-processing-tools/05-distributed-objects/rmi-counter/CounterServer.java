import java.rmi.registry.LocateRegistry;
import java.rmi.registry.Registry;
import java.rmi.server.UnicastRemoteObject;

/**
 * Exports a Counter and binds it as "Counter" in a registry this process
 * creates on PORT (default 1099).
 *
 * RMI calls arrive on several threads, so the methods are synchronized. The
 * registry and the object are kept in static fields: RMI holds exported
 * objects only weakly, and an object nothing else refers to can be collected.
 */
public final class CounterServer implements Counter {
    private static Registry registry;
    private static CounterServer counter;
    private int value;

    @Override
    public synchronized int increment(int amount) {
        return value += amount;
    }

    @Override
    public synchronized int decrement(int amount) {
        return value -= amount;
    }

    @Override
    public synchronized int value() {
        return value;
    }

    @Override
    public synchronized void reset() {
        value = 0;
    }

    public static void main(String[] args) throws Exception {
        int port = args.length > 0 ? Integer.parseInt(args[0]) : 1099;
        counter = new CounterServer();
        Counter stub = (Counter) UnicastRemoteObject.exportObject(counter, 0);
        registry = LocateRegistry.createRegistry(port);
        registry.rebind("Counter", stub);
        System.out.println("Counter bound in the registry on port " + port);
    }
}
