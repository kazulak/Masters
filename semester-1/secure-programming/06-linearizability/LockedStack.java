import java.util.ArrayDeque;

/** Blocking baseline: every operation holds the object's monitor for its whole duration. */
public final class LockedStack<T> {
    private final ArrayDeque<T> items = new ArrayDeque<>();

    // Linearization point: anywhere inside the critical section; the lock makes it atomic.
    public synchronized void push(T value) { items.push(value); }

    public synchronized T pop() { return items.poll(); }
}
