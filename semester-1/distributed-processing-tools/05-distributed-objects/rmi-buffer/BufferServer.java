import java.rmi.registry.LocateRegistry;
import java.rmi.registry.Registry;
import java.rmi.server.UnicastRemoteObject;

/**
 * A monitor-based ring buffer exported over RMI and bound as "Buffer" in a
 * registry this process creates on PORT (default 1099).
 *
 * A call that waits inside put() or get() holds an RMI connection thread
 * until another client makes room or adds an item; RMI starts a thread per
 * active connection, so blocked callers do not block the others.
 */
public final class BufferServer implements RemoteBuffer {
    private static Registry registry;
    private static BufferServer buffer;
    private final int[] items;
    private int in, out, count;

    BufferServer(int capacity) {
        items = new int[capacity];
    }

    @Override
    public synchronized void put(int value) throws InterruptedException {
        while (count == items.length) wait();
        items[in] = value;
        in = (in + 1) % items.length;
        count++;
        notifyAll();
    }

    @Override
    public synchronized int get() throws InterruptedException {
        while (count == 0) wait();
        int value = items[out];
        out = (out + 1) % items.length;
        count--;
        notifyAll();
        return value;
    }

    public static void main(String[] args) throws Exception {
        int port = args.length > 0 ? Integer.parseInt(args[0]) : 1099;
        int capacity = args.length > 1 ? Integer.parseInt(args[1]) : 10;
        buffer = new BufferServer(capacity);
        RemoteBuffer stub = (RemoteBuffer) UnicastRemoteObject.exportObject(buffer, 0);
        registry = LocateRegistry.createRegistry(port);
        registry.rebind("Buffer", stub);
        System.out.println("Buffer of " + capacity + " bound in the registry on port " + port);
    }
}
