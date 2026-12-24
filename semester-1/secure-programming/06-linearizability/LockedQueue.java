import java.util.ArrayDeque;

/** Blocking baseline: every operation holds the object's monitor for its whole duration. */
public final class LockedQueue<T> {
    private final ArrayDeque<T> items = new ArrayDeque<>();

    public synchronized void enqueue(T value) { items.add(value); }

    public synchronized T dequeue() { return items.poll(); }
}
