import java.util.ArrayList;
import java.util.List;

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
}
