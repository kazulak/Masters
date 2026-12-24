import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;

/**
 * A history: completed operations with their invocation and response times. Each thread
 * records into its own list (no shared state while the test runs); the lists are merged after.
 * Timestamps are taken just before the call and just after the return, so the recorded
 * interval contains the real one. That can only make the checker more permissive, never make
 * it reject a linearizable execution.
 */
public final class History {
    public record Op(int thread, String name, Integer arg, Integer result, long invoke, long response) {
        boolean precedes(Op other) { return response < other.invoke; }

        @Override public String toString() {
            if (arg != null) return name + "(" + arg + ")";
            return name + "() -> " + (result == null ? "empty" : result);
        }
    }

    /** One thread's view: records the operations that thread performs. */
    public static final class Recorder {
        private final int thread;
        private final List<Op> ops = new ArrayList<>();

        public Recorder(int thread) { this.thread = thread; }

        public Integer call(String name, Integer arg, Supplier<Integer> operation) {
            long invoke = System.nanoTime();
            Integer result = operation.get();
            long response = System.nanoTime();
            ops.add(new Op(thread, name, arg, result, invoke, response));
            return result;
        }
    }

    public static List<Op> merge(List<Recorder> recorders) {
        List<Op> all = new ArrayList<>();
        for (Recorder r : recorders) all.addAll(r.ops);
        all.sort((a, b) -> Long.compare(a.invoke(), b.invoke()));
        return all;
    }

    /** One line per operation, times in microseconds from the first invocation. */
    public static String format(List<Op> history) {
        long t0 = history.get(0).invoke();
        StringBuilder sb = new StringBuilder();
        for (Op op : history) {
            sb.append(String.format("  T%d  [%8.1f, %8.1f]  %s%n", op.thread(),
                    (op.invoke() - t0) / 1000.0, (op.response() - t0) / 1000.0, op));
        }
        return sb.toString();
    }
}
