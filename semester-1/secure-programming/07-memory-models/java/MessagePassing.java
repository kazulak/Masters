/**
 * Message passing (MP): publish data, then raise a flag.
 *
 *   actor 1: data = 42; ready = 1;      actor 2: r1 = ready; r2 = data;
 *
 * The bad outcome is r1 = 1, r2 = 0: the reader saw the flag but not the data. x86 (TSO) never
 * reorders two stores or two loads, so the hardware will not show it there; ARM and POWER can.
 * But with plain fields the program has a data race and the Java model allows the outcome anyway:
 * the JIT may reorder the two independent stores or the two independent loads. Correctness must
 * come from the language model, not from the processor you happen to test on.
 *
 * With a volatile flag, the write of ready synchronizes-with the read that sees it, so
 * data = 42 happens-before r2 = data and the reader must see 42.
 */
final class MessagePassing {
    static final String[] OUTCOMES = {"ready=0 data=0", "ready=0 data=42", "ready=1 data=0 (broken)", "ready=1 data=42"};
    static final int FORBIDDEN = 2;

    static final class Plain implements Harness.Test {
        static final class State { int data, ready, r1, r2; }
        private State[] s;

        public void reset(int size) {
            s = new State[size];
            for (int i = 0; i < size; i++) s[i] = new State();
        }
        public void actor1(int i) { State st = s[i]; st.data = 42; st.ready = 1; }
        public void actor2(int i) { State st = s[i]; st.r1 = st.ready; st.r2 = st.data; }
        public int outcome(int i) { return 2 * s[i].r1 + (s[i].r2 == 42 ? 1 : 0); }
        public String[] outcomeNames() { return OUTCOMES; }
    }

    static final class VolatileFlag implements Harness.Test {
        static final class State { int data, r1, r2; volatile int ready; }
        private State[] s;

        public void reset(int size) {
            s = new State[size];
            for (int i = 0; i < size; i++) s[i] = new State();
        }
        public void actor1(int i) { State st = s[i]; st.data = 42; st.ready = 1; }
        public void actor2(int i) { State st = s[i]; st.r1 = st.ready; st.r2 = st.data; }
        public int outcome(int i) { return 2 * s[i].r1 + (s[i].r2 == 42 ? 1 : 0); }
        public String[] outcomeNames() { return OUTCOMES; }
    }
}
