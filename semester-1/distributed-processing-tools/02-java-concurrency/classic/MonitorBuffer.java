/**
 * A ring buffer guarded by the object's own monitor: synchronized methods,
 * wait() in a loop, and notifyAll().
 *
 * Producers and consumers wait on the same monitor for different reasons, so
 * notify() could wake a thread of the wrong kind and lose the wake-up;
 * notifyAll() wakes everyone and each thread re-checks its own condition.
 */
public final class MonitorBuffer implements Buffer {
    private final int[] items;
    private int in, out, count;

    public MonitorBuffer(int capacity) {
        if (capacity <= 0) throw new IllegalArgumentException("capacity must be positive");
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
}
