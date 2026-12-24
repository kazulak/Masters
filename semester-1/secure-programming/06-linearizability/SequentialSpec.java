import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * A sequential specification: what one operation returns, and the next state, when applied
 * alone to a state. States must be immutable values with equals/hashCode (the checker caches
 * them).
 */
public interface SequentialSpec<S> {
    record Step<S>(Integer result, S next) {}

    S initial();

    Step<S> apply(S state, String name, Integer arg);

    /** FIFO queue: enq(x) returns nothing; deq() returns the oldest element, or empty. */
    SequentialSpec<List<Integer>> QUEUE = new SequentialSpec<>() {
        public List<Integer> initial() { return List.of(); }

        public Step<List<Integer>> apply(List<Integer> q, String name, Integer arg) {
            switch (name) {
                case "enq": {
                    List<Integer> next = new ArrayList<>(q);
                    next.add(arg);
                    return new Step<>(null, List.copyOf(next));
                }
                case "deq":
                    if (q.isEmpty()) return new Step<>(null, q);
                    return new Step<>(q.get(0), q.subList(1, q.size()));
                default:
                    throw new IllegalArgumentException(name);
            }
        }
    };

    /** Set of ints: add, remove and contains return 1 for true and 0 for false. */
    SequentialSpec<Set<Integer>> SET = new SequentialSpec<>() {
        public Set<Integer> initial() { return Set.of(); }

        public Step<Set<Integer>> apply(Set<Integer> s, String name, Integer key) {
            boolean present = s.contains(key);
            Set<Integer> next = new HashSet<>(s);
            switch (name) {
                case "add": next.add(key); return new Step<>(present ? 0 : 1, Set.copyOf(next));
                case "remove": next.remove(key); return new Step<>(present ? 1 : 0, Set.copyOf(next));
                case "contains": return new Step<>(present ? 1 : 0, s);
                default: throw new IllegalArgumentException(name);
            }
        }
    };
}
