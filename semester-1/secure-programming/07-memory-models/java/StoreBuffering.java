/**
 * Store buffering (SB), also the core of Dekker's mutual exclusion:
 *
 *   actor 1: x = 1; r1 = y;        actor 2: y = 1; r2 = x;
 *
 * Under sequential consistency one of the stores comes first in a single total order, so at least
 * one load sees 1 and r1 = r2 = 0 is impossible. On x86 (TSO) each core parks its store in a store
 * buffer and its load runs ahead of it, so both loads can read the old 0. The JIT may also reorder
 * the independent store and load itself. Java forbids 0/0 only when x and y are volatile: volatile
 * accesses are synchronization actions, totally ordered and consistent with program order.
 */
final class StoreBuffering {
    static final String[] OUTCOMES = {"r1=0 r2=0 (non-SC)", "r1=0 r2=1", "r1=1 r2=0", "r1=1 r2=1"};

    static final class Plain implements Harness.Test {
        static final class State { int x, y, r1, r2; }
        private State[] s;

        public void reset(int size) {
            s = new State[size];
            for (int i = 0; i < size; i++) s[i] = new State();
        }
        public void actor1(int i) { State st = s[i]; st.x = 1; st.r1 = st.y; }
        public void actor2(int i) { State st = s[i]; st.y = 1; st.r2 = st.x; }
        public int outcome(int i) { return 2 * s[i].r1 + s[i].r2; }
        public String[] outcomeNames() { return OUTCOMES; }
    }

    static final class Volatile implements Harness.Test {
        static final class State { volatile int x, y; int r1, r2; }
        private State[] s;

        public void reset(int size) {
            s = new State[size];
            for (int i = 0; i < size; i++) s[i] = new State();
        }
        public void actor1(int i) { State st = s[i]; st.x = 1; st.r1 = st.y; }
        public void actor2(int i) { State st = s[i]; st.y = 1; st.r2 = st.x; }
        public int outcome(int i) { return 2 * s[i].r1 + s[i].r2; }
        public String[] outcomeNames() { return OUTCOMES; }
    }

    static final int FORBIDDEN = 0;
}
