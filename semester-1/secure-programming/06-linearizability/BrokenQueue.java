import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * Broken on purpose: built from a correct, linearizable queue, but dequeue is two operations,
 * peek then poll. Two dequeuers can peek the same head and both return it, and the element the
 * second poll removes is lost. Each step is linearizable; their composition is not.
 * The yield widens the window so the bug shows up in short test runs.
 */
public final class BrokenQueue<T> {
    private final ConcurrentLinkedQueue<T> items = new ConcurrentLinkedQueue<>();

    public void enqueue(T value) { items.add(value); }

    public T dequeue() {
        T head = items.peek();
        if (head == null) return null;
        Thread.yield();
        items.poll();
        return head;
    }
}
