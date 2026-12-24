import java.util.concurrent.atomic.AtomicReference;

/**
 * Michael and Scott's lock-free FIFO queue (PODC 1996). The list always starts with a dummy
 * node; head points at it and the first real element is head.next. tail points at the last
 * node or, briefly, at the one before it: enqueue links the node first and swings tail second,
 * and any thread that finds tail lagging swings it forward (helping).
 * dequeue() returns null when the queue is empty.
 */
public final class MichaelScottQueue<T> {
    private static final class Node<T> {
        final T value;
        final AtomicReference<Node<T>> next = new AtomicReference<>();

        Node(T value) { this.value = value; }
    }

    private final AtomicReference<Node<T>> head;
    private final AtomicReference<Node<T>> tail;

    public MichaelScottQueue() {
        Node<T> dummy = new Node<>(null);
        head = new AtomicReference<>(dummy);
        tail = new AtomicReference<>(dummy);
    }

    public void enqueue(T value) {
        Node<T> node = new Node<>(value);
        while (true) {
            Node<T> last = tail.get();
            Node<T> next = last.next.get();
            if (last != tail.get()) continue; // tail moved under us: the snapshot is stale
            if (next == null) {
                // Linearization point: the CAS that links the node after the last one.
                if (last.next.compareAndSet(null, node)) {
                    tail.compareAndSet(last, node); // may fail if someone helped already
                    return;
                }
            } else {
                tail.compareAndSet(last, next); // help a lagging enqueuer, then retry
            }
        }
    }

    public T dequeue() {
        while (true) {
            Node<T> first = head.get();
            Node<T> last = tail.get();
            Node<T> next = first.next.get();
            if (first != head.get()) continue;
            if (first == last) {
                // Linearization point of a dequeue on an empty queue: the read of first.next
                // that returned null (head was still first, confirmed just above).
                if (next == null) return null;
                tail.compareAndSet(last, next); // tail lags behind a linked node: help
            } else {
                // Read before the CAS as in the paper: in C another dequeuer may free next right after it.
                T value = next.value;
                // Linearization point: the CAS that makes next the new dummy.
                if (head.compareAndSet(first, next)) return value;
            }
        }
    }
}
