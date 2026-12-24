/**
 * Double-checked locking, broken and fixed, and the unsafe-publication litmus test behind it.
 *
 * In the broken version a thread can take the fast path (instance != null, no lock) and read the
 * fields of an object whose construction it has no happens-before edge to. The compiler or an ARM
 * core may make the reference visible before the constructor's writes, so the reader sees value = 0.
 * On x86 stores stay in order, so the failure is rarely if ever reproduced there: the bug is real
 * in the model even when the tests pass.
 */
final class DoubleCheckedLocking {
    static final class Helper {
        int value;
        Helper() { value = 42; }
    }

    /** Broken: the unsynchronized first read races with the publishing write. */
    static final class Broken {
        private static Helper instance;
        static Helper get() {
            if (instance == null) {
                synchronized (Broken.class) {
                    if (instance == null) instance = new Helper();
                }
            }
            return instance;
        }
    }

    /** Fixed since Java 5: the volatile write publishes the constructor's writes to every reader. */
    static final class Fixed {
        private static volatile Helper instance;
        static Helper get() {
            Helper h = instance; // read the volatile once on the fast path
            if (h == null) {
                synchronized (Fixed.class) {
                    h = instance;
                    if (h == null) instance = h = new Helper();
                }
            }
            return h;
        }
    }

    /** Holder idiom: class initialization is lazy and the JVM synchronizes it for us. */
    static final class Holder {
        private static final class Lazy { static final Helper INSTANCE = new Helper(); }
        static Helper get() { return Lazy.INSTANCE; }
    }

    // The publication race in isolation: actor 1 creates and publishes, actor 2 reads through the
    // reference. Outcome 2 (saw the object, but value = 0) is the DCL failure.
    static final String[] OUTCOMES = {"null", "value=42", "value=0 (broken)"};
    static final int FORBIDDEN = 2;

    static final class FinalBox { final int value; FinalBox() { value = 42; } }

    /** Plain field, plain reference: a data race, the outcome value=0 is allowed. */
    static final class UnsafePublication implements Harness.Test {
        static final class State { Helper ref; int seen = -1; }
        private State[] s;

        public void reset(int size) {
            s = new State[size];
            for (int i = 0; i < size; i++) s[i] = new State();
        }
        public void actor1(int i) { s[i].ref = new Helper(); }
        public void actor2(int i) { Helper h = s[i].ref; s[i].seen = h == null ? -1 : h.value; }
        public int outcome(int i) { return code(s[i].seen); }
        public String[] outcomeNames() { return OUTCOMES; }
    }

    /** Volatile reference: safe publication. */
    static final class VolatilePublication implements Harness.Test {
        static final class State { volatile Helper ref; int seen = -1; }
        private State[] s;

        public void reset(int size) {
            s = new State[size];
            for (int i = 0; i < size; i++) s[i] = new State();
        }
        public void actor1(int i) { s[i].ref = new Helper(); }
        public void actor2(int i) { Helper h = s[i].ref; s[i].seen = h == null ? -1 : h.value; }
        public int outcome(int i) { return code(s[i].seen); }
        public String[] outcomeNames() { return OUTCOMES; }
    }

    /**
     * Plain reference to an object with a final field: still a race on the reference, but the
     * final-field semantics of the Java model guarantee the reader sees 42.
     */
    static final class FinalFieldPublication implements Harness.Test {
        static final class State { FinalBox ref; int seen = -1; }
        private State[] s;

        public void reset(int size) {
            s = new State[size];
            for (int i = 0; i < size; i++) s[i] = new State();
        }
        public void actor1(int i) { s[i].ref = new FinalBox(); }
        public void actor2(int i) { FinalBox b = s[i].ref; s[i].seen = b == null ? -1 : b.value; }
        public int outcome(int i) { return code(s[i].seen); }
        public String[] outcomeNames() { return OUTCOMES; }
    }

    private static int code(int seen) {
        return seen == -1 ? 0 : seen == 42 ? 1 : 2;
    }
}
