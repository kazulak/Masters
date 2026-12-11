/** A bounded buffer of ints. Both operations block until they can proceed. */
public interface Buffer {
    void put(int value) throws InterruptedException;

    int get() throws InterruptedException;
}
