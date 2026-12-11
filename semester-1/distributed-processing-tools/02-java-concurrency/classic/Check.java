import java.util.Collection;
import java.util.HashSet;
import java.util.Set;

/** Checks that each producer's values were consumed exactly once. */
final class Check {
    static boolean report(Collection<Integer> consumed, int producers, int items) {
        Set<Integer> seen = new HashSet<>();
        int duplicates = 0;
        for (int v : consumed) if (!seen.add(v)) duplicates++;
        int missing = 0;
        for (int p = 1; p <= producers; p++)
            for (int i = 1; i <= items; i++)
                if (!seen.contains(p * 1_000_000 + i)) missing++;
        boolean ok = duplicates == 0 && missing == 0 && seen.size() == producers * items;
        System.out.printf("%s: %d consumed, %d missing, %d duplicated%n",
                ok ? "ok" : "FAIL", consumed.size(), missing, duplicates);
        return ok;
    }
}
