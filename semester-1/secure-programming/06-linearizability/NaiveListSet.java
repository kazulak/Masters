import java.util.concurrent.atomic.AtomicReference;

/**
 * Broken on purpose: the same sorted list with plain CAS and no mark bit. remove unlinks with
 * one CAS on pred.next. If another thread concurrently inserts after the victim (CAS on
 * victim.next), the new node hangs off an unlinked node: add returned true, the key is gone.
 * Removing two adjacent nodes at once brings one of them back the same way.
 */
public final class NaiveListSet implements IntSet {
    private static final class Node {
        final int key;
        final AtomicReference<Node> next;

        Node(int key, Node next) {
            this.key = key;
            this.next = new AtomicReference<>(next);
        }
    }

    private final Node head = new Node(Integer.MIN_VALUE, new Node(Integer.MAX_VALUE, null));

    /** Returns {pred, curr} with pred.key < key <= curr.key. */
    private Node[] find(int key) {
        Node pred = head, curr = head.next.get();
        while (curr.key < key) {
            pred = curr;
            curr = curr.next.get();
        }
        return new Node[] {pred, curr};
    }

    public boolean add(int key) {
        while (true) {
            Node[] w = find(key);
            if (w[1].key == key) return false;
            if (w[0].next.compareAndSet(w[1], new Node(key, w[1]))) return true;
        }
    }

    public boolean remove(int key) {
        while (true) {
            Node[] w = find(key);
            if (w[1].key != key) return false;
            if (w[0].next.compareAndSet(w[1], w[1].next.get())) return true;
        }
    }

    public boolean contains(int key) { return find(key)[1].key == key; }
}
