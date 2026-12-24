import java.util.concurrent.atomic.AtomicMarkableReference;

/**
 * Harris's lock-free sorted linked list (2001), in the form used by Michael (2002) and by
 * Herlihy and Shavit. Each next pointer carries a mark bit. remove first marks the victim's
 * own next pointer (logical deletion), then unlinks it (physical deletion). Because a marked
 * pointer can no longer be CASed, nobody can insert after a node that is being removed.
 */
public final class HarrisListSet implements IntSet {
    private static final class Node {
        final int key;
        final AtomicMarkableReference<Node> next;

        Node(int key, Node next) {
            this.key = key;
            this.next = new AtomicMarkableReference<>(next, false);
        }
    }

    private final Node head = new Node(Integer.MIN_VALUE, new Node(Integer.MAX_VALUE, null));

    private record Window(Node pred, Node curr) {}

    /**
     * Returns adjacent unmarked nodes pred, curr with pred.key < key <= curr.key, unlinking
     * every marked node met on the way. Restarts from head if an unlink CAS fails, because
     * then pred itself was changed or marked.
     */
    private Window find(int key) {
        retry:
        while (true) {
            Node pred = head;
            Node curr = pred.next.getReference();
            boolean[] marked = {false};
            while (true) {
                Node succ = curr.next.get(marked);
                while (marked[0]) { // curr is logically deleted: help unlink it
                    if (!pred.next.compareAndSet(curr, succ, false, false)) continue retry;
                    curr = succ;
                    succ = curr.next.get(marked);
                }
                if (curr.key >= key) return new Window(pred, curr);
                pred = curr;
                curr = succ;
            }
        }
    }

    public boolean add(int key) {
        while (true) {
            Window w = find(key);
            // Linearization point of a failed add: find reading curr's next pointer unmarked.
            if (w.curr.key == key) return false;
            Node node = new Node(key, w.curr);
            // Linearization point: the CAS that links node, which also checks pred is unmarked.
            if (w.pred.next.compareAndSet(w.curr, node, false, false)) return true;
        }
    }

    public boolean remove(int key) {
        while (true) {
            Window w = find(key);
            if (w.curr.key != key) return false;
            Node succ = w.curr.next.getReference();
            // Linearization point: setting the mark. From here on contains() reports false.
            if (!w.curr.next.compareAndSet(succ, succ, false, true)) continue;
            w.pred.next.compareAndSet(w.curr, succ, false, false); // best effort; find() helps
            return true;
        }
    }

    /** Wait-free: one pass, no CAS, no restarts; marked nodes count as absent. */
    public boolean contains(int key) {
        Node curr = head;
        while (curr.key < key) curr = curr.next.getReference();
        return curr.key == key && !curr.next.isMarked();
    }
}
