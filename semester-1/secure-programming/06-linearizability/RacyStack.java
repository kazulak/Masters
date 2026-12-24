/**
 * Broken on purpose: Treiber's stack with the CAS replaced by a read followed by a write.
 * Two threads can read the same head; one write overwrites the other, losing a push or
 * returning the same node from two pops. StressTest shows how often this happens.
 */
public final class RacyStack<T> {
    private static final class Node<T> {
        final T value;
        Node<T> next;

        Node(T value) { this.value = value; }
    }

    private volatile Node<T> head; // volatile makes each access atomic, not the read-then-write

    public void push(T value) {
        Node<T> node = new Node<>(value);
        node.next = head;
        head = node;
    }

    public T pop() {
        Node<T> h = head;
        if (h == null) return null;
        head = h.next;
        return h.value;
    }
}
