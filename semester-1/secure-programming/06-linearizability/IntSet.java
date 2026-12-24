/** A set of ints, Integer.MIN_VALUE and MAX_VALUE excluded (they are the list's sentinels). */
public interface IntSet {
    boolean add(int key);

    boolean remove(int key);

    boolean contains(int key);
}
