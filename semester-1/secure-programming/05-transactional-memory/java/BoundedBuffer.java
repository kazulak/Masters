/**
 * A bounded FIFO buffer built from conditional critical regions. There is no condition variable
 * and no notify: "wait until not full" is just the guard of the region, and the STM blocks the
 * caller until a commit may have made the guard true.
 */
public final class BoundedBuffer<T> {
    private final Stm stm;
    private final TVar<T>[] slots;
    private final TVar<Integer> head = new TVar<>(0);  // index of the oldest item
    private final TVar<Integer> count = new TVar<>(0);

    @SuppressWarnings("unchecked")
    public BoundedBuffer(Stm stm, int capacity) {
        this.stm = stm;
        slots = new TVar[capacity];
        for (int i = 0; i < capacity; i++) slots[i] = new TVar<>(null);
    }

    public void put(T item) {
        stm.atomic(() -> count.get() < slots.length, () -> {
            slots[(head.get() + count.get()) % slots.length].set(item);
            count.set(count.get() + 1);
            return null;
        });
    }

    public int size() {
        return stm.atomic(count::get);
    }

    public T take() {
        return stm.atomic(() -> count.get() > 0, () -> {
            T item = slots[head.get()].get();
            head.set((head.get() + 1) % slots.length);
            count.set(count.get() - 1);
            return item;
        });
    }
}
