/**
 * Work/span meter for one procedure instance, in the style of Cilkview.
 *
 * The program runs serially; each frame records how much work it did and the
 * length of the longest path through its part of the DAG. Composition rules:
 *   called child  - runs after this strand:      work += w, span += s
 *   spawned child - runs beside the continuation: work += w, span of the
 *                   branch is (span at spawn time) + s, joined at sync
 *   sync          - the continuation waits for the longest spawned branch
 */
final class Frame {
    long work;          // T1 of everything this frame did so far
    long span;          // T∞ of the path ending at the current strand
    long spawns;        // how many spawns happened (a proxy for scheduling overhead)
    private long branch; // longest path through a spawned, not yet synced child

    /** The current strand executes {@code cost} units of serial work. */
    void strand(long cost) {
        work += cost;
        span += cost;
    }

    void called(Frame child) {
        work += child.work;
        span += child.span;
        spawns += child.spawns;
    }

    void spawned(Frame child) {
        work += child.work;
        spawns += child.spawns + 1;
        branch = Math.max(branch, span + child.span);
    }

    void sync() {
        span = Math.max(span, branch);
        branch = 0;
    }

    double parallelism() {
        return (double) work / span;
    }
}
