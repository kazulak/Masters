import java.util.concurrent.atomic.AtomicInteger;

/**
 * A transactional variable. It may only be read or written inside {@code Stm.atomic}.
 *
 * Invariant: {@code value} is only written by a committing transaction that currently owns
 * this variable's ownership record, so a reader that sees the same orec version before and
 * after reading {@code value} has read a committed value.
 */
public final class TVar<T> {
    private static final AtomicInteger ids = new AtomicInteger();

    /** Index of the ownership record covering this variable. The paper hashes the address;
     *  sequential ids modulo the table size do the same job here. Two variables may share an
     *  orec: that gives false conflicts, never wrong results. */
    final int orec = ids.getAndIncrement() % Stm.OREC_COUNT;

    volatile Object value;

    public TVar(T initial) {
        value = initial;
    }

    @SuppressWarnings("unchecked")
    public T get() {
        return (T) Stm.current().read(this);
    }

    public void set(T newValue) {
        Stm.current().write(this, newValue);
    }
}
