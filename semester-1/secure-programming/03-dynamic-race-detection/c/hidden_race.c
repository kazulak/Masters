/* Figure 2 of the Eraser paper: y is never locked, so this is a race,
 * but whether a happens-before detector sees it depends on the schedule.
 *
 *   T1: y++; lock(mu); v++; unlock(mu)
 *   T2:                                  lock(mu); v++; unlock(mu); y++
 *
 *   ./hidden_race t1-first   T1's unlock orders its y++ before T2's: silent
 *   ./hidden_race t2-first   nothing orders T2's y++ before T1's: race
 *
 * The relaxed atomic `turn` only forces the schedule: it creates no
 * happens-before edge, so ThreadSanitizer sees only the synchronization via mu. */
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <string.h>

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static atomic_int turn = 1; /* which thread may run: 1 or 2 */
long v, y;

static void wait_for(int me) {
    while (atomic_load_explicit(&turn, memory_order_relaxed) != me)
        sched_yield();
}

static void *t1(void *done) {
    wait_for(1);
    y++;
    pthread_mutex_lock(&mu);
    v++;
    pthread_mutex_unlock(&mu);
    atomic_store_explicit(&turn, *(int *)done, memory_order_relaxed);
    return NULL;
}

static void *t2(void *done) {
    wait_for(2);
    pthread_mutex_lock(&mu);
    v++;
    pthread_mutex_unlock(&mu);
    y++;
    atomic_store_explicit(&turn, *(int *)done, memory_order_relaxed);
    return NULL;
}

int main(int argc, char **argv) {
    int t2_first = argc > 1 && strcmp(argv[1], "t2-first") == 0;
    int after_t1 = t2_first ? 0 : 2, after_t2 = t2_first ? 1 : 0;
    atomic_store(&turn, t2_first ? 2 : 1);
    pthread_t a, b;
    pthread_create(&a, NULL, t1, &after_t1);
    pthread_create(&b, NULL, t2, &after_t2);
    pthread_join(a, NULL);
    pthread_join(b, NULL);
    return 0;
}
