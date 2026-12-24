import java.util.concurrent.atomic.AtomicReference;

/**
 * Treiber's lock-free stack (IBM, 1986): a singly linked list whose head is swung with CAS.
 * pop() returns null when the stack is empty.
 */
public final class TreiberStack<T> {
    private static final class Node<T> {
        final T value;
        Node<T> next; // set before the publishing CAS, never changed afterwards

        Node(T value) { this.value = value; }
    }

    private final AtomicReference<Node<T>> head = new AtomicReference<>();

    public void push(T value) {
        Node<T> node = new Node<>(value);
        while (true) {
            Node<T> h = head.get();
            node.next = h;
            // Linearization point: the successful CAS. Before it no thread can see the node,
            // after it every pop sees it on top. A failed CAS means another operation took
            // effect in between, so we retry: that thread made progress (lock-freedom).
            if (head.compareAndSet(h, node)) return;
        }
    }

    public T pop() {
        while (true) {
            Node<T> h = head.get();
            // Linearization point of a pop on an empty stack: this read of head returning null.
            if (h == null) return null;
            // Linearization point of a successful pop: the successful CAS.
            if (head.compareAndSet(h, h.next)) return h.value;
        }
    }
}
