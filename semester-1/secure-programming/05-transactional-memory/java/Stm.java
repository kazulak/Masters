import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReferenceArray;
import java.util.function.BooleanSupplier;
import java.util.function.Supplier;

/**
 * A small word-based software transactional memory after Harris and Fraser,
 * "Language Support for Lightweight Transactions" (OOPSLA 2003).
 *
 * A transaction runs optimistically: reads and writes go to a private descriptor, shared memory
 * is untouched until commit. Commit (1) acquires the ownership records of the write set,
 * (2) validates the read set, (3) writes back, (4) releases the orecs with new versions.
 * If anything fails the transaction is discarded and re-executed.
 */
public final class Stm {
    static final int OREC_COUNT = 1024;

    /** Ownership records. Each slot holds either a Long version (unowned) or the Transaction
     *  descriptor that owns it while committing. Versions only grow, so a version seen twice
     *  means nobody committed to that orec in between. */
    static final AtomicReferenceArray<Object> orecs = new AtomicReferenceArray<>(OREC_COUNT);
    static {
        for (int i = 0; i < OREC_COUNT; i++) orecs.set(i, 0L);
    }

    private static final ThreadLocal<Transaction> CURRENT = new ThreadLocal<>();

    private final boolean validateReads;
    private final AtomicLong commits = new AtomicLong();
    private final AtomicLong aborts = new AtomicLong();
    private final Object monitor = new Object();
    private volatile int waiters; // changed only while holding monitor

    /** The correct STM. */
    public Stm() {
        this(true);
    }

    /** {@code validateReads = false} is the deliberately broken variant: commit skips step 2. */
    public Stm(boolean validateReads) {
        this.validateReads = validateReads;
    }

    public long aborts() {
        return aborts.get();
    }

    static Transaction current() {
        Transaction tx = CURRENT.get();
        if (tx == null) throw new IllegalStateException("TVar used outside atomic");
        return tx;
    }

    /** Abandon the transaction and block until some variable it read may have changed. */
    public static void retry() {
        throw Retry.INSTANCE;
    }

    /** Conditional critical region: {@code atomic (condition) { body }}. A false condition retries. */
    public <T> T atomic(BooleanSupplier condition, Supplier<T> body) {
        return atomic(() -> {
            if (!condition.getAsBoolean()) retry();
            return body.get();
        });
    }

    public <T> T atomic(Supplier<T> body) {
        // Flat nesting: an inner atomic joins the outer transaction. This is why transactions
        // compose: transfer(a,b) inside atomic { transfer(a,b); transfer(b,c); } is one commit.
        if (CURRENT.get() != null) return body.get();
        while (true) {
            Transaction tx = new Transaction();
            long commitsAtStart = commits.get();
            CURRENT.set(tx);
            try {
                T result = body.get();
                if (tx.commit(validateReads)) {
                    afterCommit();
                    return result;
                }
            } catch (Retry r) {
                awaitCommitSince(commitsAtStart);
            } catch (Conflict c) {
                // detected early during a read; fall through and re-execute
            } catch (RuntimeException e) {
                // A transaction may run on an inconsistent snapshot ("zombie") until commit
                // validates it. Only rethrow if the state it saw was consistent.
                if (tx.readsStillValid()) throw e;
            } finally {
                CURRENT.remove();
            }
            aborts.incrementAndGet();
        }
    }

    // Shortcut for retry: the paper (and GHC) put the thread to sleep on the orecs it read and
    // wake it only when one of those changes. Here any commit wakes every waiter, which then
    // re-executes and maybe waits again: correct, simpler, wasteful under many waiters.
    private void afterCommit() {
        commits.incrementAndGet();
        // Dekker-style handshake with awaitCommitSince: we write commits then read waiters, the
        // waiter writes waiters then reads commits. Both are volatile, so at least one of us sees
        // the other's write, and a wake-up cannot be lost. Skipping the lock when nobody waits
        // keeps it off the fast path.
        if (waiters > 0) {
            synchronized (monitor) {
                monitor.notifyAll();
            }
        }
    }

    private void awaitCommitSince(long seen) {
        synchronized (monitor) {
            waiters++;
            try {
                // Any commit since the transaction started may have changed what it read.
                while (commits.get() == seen) monitor.wait();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("interrupted in retry", e);
            } finally {
                waiters--;
            }
        }
    }

    /** The transaction descriptor: read log, write log, and the orecs held during commit. */
    static final class Transaction {
        final Map<Integer, Long> reads = new HashMap<>();          // orec -> version seen
        final Map<TVar<?>, Object> writes = new LinkedHashMap<>(); // tentative new values
        final Map<Integer, Long> owned = new HashMap<>();          // orec -> version displaced

        Object read(TVar<?> v) {
            if (writes.containsKey(v)) return writes.get(v); // read your own writes
            while (true) {
                Object before = orecs.get(v.orec);
                if (before instanceof Transaction) {
                    // Another transaction is between acquire and release. That window has no
                    // blocking calls, so wait for it (the paper can also help or steal).
                    Thread.onSpinWait();
                    continue;
                }
                Object value = v.value;
                if (orecs.get(v.orec) != before) continue; // a commit raced with the read
                Long seen = reads.putIfAbsent(v.orec, (Long) before);
                // Same orec seen at two versions: this snapshot can never validate.
                if (seen != null && !seen.equals(before)) throw Conflict.INSTANCE;
                return value;
            }
        }

        void write(TVar<?> v, Object value) {
            writes.put(v, value);
        }

        boolean commit(boolean validateReads) {
            // 1. Acquire the orec of every written variable by swapping its version for this
            //    descriptor. If someone else owns one, give up rather than wait: no deadlock.
            for (TVar<?> v : writes.keySet()) {
                if (owned.containsKey(v.orec)) continue; // two variables, one orec
                Object state = orecs.get(v.orec);
                if (!(state instanceof Long version) || !orecs.compareAndSet(v.orec, state, this)) {
                    release(false);
                    return false;
                }
                owned.put(v.orec, version);
            }
            // Linearization point: all written orecs are now held. Each read that validates
            // below was unchanged from the moment it was read to the moment it is checked, an
            // interval that contains this instant, so all reads and writes appear to happen here.

            // 2. Validate the read set. Without this, a write based on a stale read commits
            //    anyway: the lost update the broken variant shows.
            if (validateReads && !readsStillValid()) {
                release(false);
                return false;
            }
            // 3. Write back. Readers of these variables spin or see a changed version.
            for (Map.Entry<TVar<?>, Object> e : writes.entrySet()) e.getKey().value = e.getValue();
            // 4. Release with new versions.
            release(true);
            return true;
        }

        boolean readsStillValid() {
            for (Map.Entry<Integer, Long> e : reads.entrySet()) {
                Long displaced = owned.get(e.getKey());
                Object now = displaced != null ? displaced : orecs.get(e.getKey());
                if (!e.getValue().equals(now)) return false;
            }
            return true;
        }

        private void release(boolean committed) {
            for (Map.Entry<Integer, Long> e : owned.entrySet()) {
                // Abort puts back the very object displaced, so a concurrent reader's identity
                // check (before == after) still holds: nothing was written.
                orecs.set(e.getKey(), committed ? Long.valueOf(e.getValue() + 1) : e.getValue());
            }
            owned.clear();
        }
    }

    /** Control-flow signals; no stack trace, they are not errors. */
    static final class Retry extends RuntimeException {
        static final Retry INSTANCE = new Retry();
        private Retry() { super(null, null, false, false); }
    }

    static final class Conflict extends RuntimeException {
        static final Conflict INSTANCE = new Conflict();
        private Conflict() { super(null, null, false, false); }
    }
}
