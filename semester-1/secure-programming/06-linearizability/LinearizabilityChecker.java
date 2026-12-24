import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Deque;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Wing and Gong's algorithm (1993): search for a linearization by repeatedly choosing an
 * operation that may go next, applying it to the sequential specification, and backtracking
 * when its recorded result disagrees. An operation may go next iff no other remaining
 * operation finished before it started (real-time order must be preserved).
 * Lowe's refinement caches (set of linearized operations, state) pairs already explored, which
 * turns the worst-case factorial search into something fast for small histories.
 */
public final class LinearizabilityChecker<S> {
    private final List<History.Op> ops;
    private final SequentialSpec<S> spec;
    private final Set<Object> explored = new HashSet<>();
    private final Deque<History.Op> order = new ArrayDeque<>();

    private LinearizabilityChecker(List<History.Op> ops, SequentialSpec<S> spec) {
        this.ops = ops;
        this.spec = spec;
    }

    /** Returns a linearization (operations in order), or null if the history has none. */
    public static <S> List<History.Op> linearize(List<History.Op> history, SequentialSpec<S> spec) {
        var checker = new LinearizabilityChecker<>(history, spec);
        return checker.search(new BitSet(), spec.initial()) ? new ArrayList<>(checker.order) : null;
    }

    private boolean search(BitSet done, S state) {
        if (done.cardinality() == ops.size()) return true;
        if (!explored.add(List.of(done.clone(), state))) return false;
        for (int i = done.nextClearBit(0); i < ops.size(); i = done.nextClearBit(i + 1)) {
            History.Op op = ops.get(i);
            if (!minimal(i, done)) continue;
            SequentialSpec.Step<S> step = spec.apply(state, op.name(), op.arg());
            if (!Objects.equals(step.result(), op.result())) continue;
            done.set(i);
            order.addLast(op);
            if (search(done, step.next())) return true;
            order.removeLast();
            done.clear(i);
        }
        return false;
    }

    /** True if no remaining operation responded before ops[i] was invoked. */
    private boolean minimal(int i, BitSet done) {
        for (int j = done.nextClearBit(0); j < ops.size(); j = done.nextClearBit(j + 1)) {
            if (j != i && ops.get(j).precedes(ops.get(i))) return false;
        }
        return true;
    }
}
